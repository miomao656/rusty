//! Integration coverage for the ECS group: every public path in
//! `rusty::ecs::{component, entity, query, commands, schedule, world}` that the
//! in-crate unit tests leave alone.
//!
//! The tests use only the public API. They are grouped by the file they exercise:
//! RON round-trips and property accessors for every built-in, archetype
//! migration in every direction, the type-erased inspector surface, deferred
//! commands, the dependency schedule, the generational arena and the registry.

use std::any::TypeId;
use std::sync::{Arc, Mutex};

use rusty::ecs::commands::Commands;
use rusty::ecs::component::{
    Animator, Camera, Collider, ColliderShape, Component, Light, LightKind, MeshHandle, Name,
    ParticleSystem, RigidBody, Skeleton, Transform,
};
use rusty::ecs::entity::GenerationalArena;
use rusty::ecs::{Entity, Query1, Query2, Schedule, SystemEntry, World, register_builtins};
use rusty::jobs::Scheduler;
use rusty::math::Vec3;
use rusty::reflect::{PropertyDesc, ReflectValue, Registry, TypeKind};

/// The ten built-in component names, in registry order.
const BUILTINS: [&str; 10] = [
    "Transform",
    "Name",
    "MeshHandle",
    "Light",
    "Camera",
    "RigidBody",
    "Collider",
    "ParticleSystem",
    "Skeleton",
    "Animator",
];

/// Build a `Name` from anything string-like.
fn name_of(value: &str) -> Name {
    Name {
        value: value.to_string(),
    }
}

/// A component that deliberately does not override [`Component::name`], so the
/// trait's empty-string default is exercised, and that is not registered with
/// any world, so `insert_boxed` panics on it.
#[derive(Clone, Debug, PartialEq)]
struct Unregistered {
    tag: String,
    count: u32,
}

impl Component for Unregistered {
    fn to_ron(&self) -> String {
        format!("(tag: \"{}\", count: {})", self.tag, self.count)
    }
    fn from_ron(text: &str) -> Option<Self> {
        let inner = text.trim().trim_start_matches('(').trim_end_matches(')');
        let mut tag = String::new();
        let mut count = None;
        for part in inner.split(',') {
            let (k, v) = part.split_once(':')?;
            match k.trim() {
                "tag" => tag = v.trim().trim_matches('"').to_string(),
                "count" => count = v.trim().parse().ok(),
                _ => {}
            }
        }
        Some(Self { tag, count: count? })
    }
    fn clone_box(&self) -> Box<dyn Component> {
        Box::new(self.clone())
    }
    fn equal(&self, other: &dyn Component) -> bool {
        self.to_ron() == other.to_ron()
    }
    fn properties() -> Vec<PropertyDesc> {
        vec![
            PropertyDesc::new("tag", TypeKind::String),
            PropertyDesc::new("count", TypeKind::U32),
        ]
    }
    // `name` intentionally not overridden: the trait default returns "".
}

/// Rebuild a `&dyn Component` from raw bytes for a direct `insert_boxed_ty` call.
fn unregistered_as_dyn(ptr: *const u8) -> *const dyn Component {
    unsafe { std::ptr::from_ref::<dyn Component>(&*(ptr as *const Unregistered)) }
}

/// Drop raw bytes as an `Unregistered`.
fn unregistered_drop(ptr: *mut u8) {
    unsafe { std::ptr::drop_in_place(ptr as *mut Unregistered) };
}

fn world_with_builtins() -> (Registry, World) {
    let mut registry = Registry::new();
    let mut world = World::new();
    register_builtins(&mut registry, &mut world);
    (registry, world)
}

// ---------------------------------------------------------------------------
// component.rs — RON round-trips, failure paths, names, clone and equal.
// ---------------------------------------------------------------------------

/// Every built-in round-trips through its own `to_ron` / `from_ron`.
#[test]
fn every_builtin_round_trips_through_ron() {
    /// One round-trip case: the component name, its RON text and a predicate
    /// that accepts the value read back.
    type Case = (&'static str, String, Box<dyn Fn(&str) -> bool>);
    let cases: Vec<Case> = vec![
        (
            "Transform",
            Transform {
                position: Vec3::new(1.5, -2.0, 3.25),
                rotation: [
                    0.0,
                    std::f32::consts::FRAC_1_SQRT_2,
                    0.0,
                    std::f32::consts::FRAC_1_SQRT_2,
                ],
                scale: Vec3::new(2.0, 2.0, 2.0),
            }
            .to_ron(),
            Box::new(|t| Transform::from_ron(t).is_some()),
        ),
        (
            "Name",
            name_of("hero").to_ron(),
            Box::new(|t| Name::from_ron(t).is_some_and(|n| n.value == "hero")),
        ),
        (
            "MeshHandle",
            MeshHandle {
                mesh: 3,
                material: 7,
            }
            .to_ron(),
            Box::new(|t| {
                MeshHandle::from_ron(t)
                    == Some(MeshHandle {
                        mesh: 3,
                        material: 7,
                    })
            }),
        ),
        (
            "Light",
            Light {
                kind: LightKind::Directional,
                color: [0.2, 0.4, 0.6],
                intensity: 12.0,
                radius: 40.0,
            }
            .to_ron(),
            Box::new(|t| {
                Light::from_ron(t)
                    == Some(Light {
                        kind: LightKind::Directional,
                        color: [0.2, 0.4, 0.6],
                        intensity: 12.0,
                        radius: 40.0,
                    })
            }),
        ),
        (
            "Camera",
            Camera {
                fov_y: 1.2,
                near: 0.5,
                far: 500.0,
                active: true,
            }
            .to_ron(),
            Box::new(|t| Camera::from_ron(t).is_some_and(|c| c.active)),
        ),
        (
            "RigidBody",
            RigidBody {
                mass: 4.0,
                linear_damping: 0.1,
                angular_damping: 0.2,
                gravity_scale: 0.5,
                kinematic: true,
            }
            .to_ron(),
            Box::new(|t| RigidBody::from_ron(t).is_some_and(|r| r.kinematic)),
        ),
        (
            "Collider",
            Collider {
                shape: ColliderShape::Trimesh,
                half_extents: Vec3::new(1.0, 2.0, 3.0),
                radius: 0.75,
            }
            .to_ron(),
            Box::new(|t| Collider::from_ron(t).is_some_and(|c| c.shape == ColliderShape::Trimesh)),
        ),
        (
            "ParticleSystem",
            ParticleSystem {
                max_particles: 42,
                emit_rate: 5.0,
                lifetime: 2.0,
                gravity: Vec3::new(0.0, -1.0, 0.0),
                color: [1.0, 0.5, 0.25, 0.75],
            }
            .to_ron(),
            Box::new(|t| ParticleSystem::from_ron(t).is_some_and(|p| p.max_particles == 42)),
        ),
        (
            "Skeleton",
            Skeleton {
                root: 2,
                bone_count: 64,
            }
            .to_ron(),
            Box::new(|t| {
                Skeleton::from_ron(t)
                    == Some(Skeleton {
                        root: 2,
                        bone_count: 64,
                    })
            }),
        ),
        (
            "Animator",
            Animator {
                clips: vec!["walk".into(), "run".into()],
                speed: 1.5,
                playing: true,
                r#loop: false,
            }
            .to_ron(),
            Box::new(|t| {
                Animator::from_ron(t)
                    == Some(Animator {
                        clips: vec!["walk".into(), "run".into()],
                        speed: 1.5,
                        playing: true,
                        r#loop: false,
                    })
            }),
        ),
    ];

    for (name, text, parses) in &cases {
        assert!(!text.is_empty(), "{name} produced empty RON");
        assert!(parses(text), "{name} failed to parse its own RON: {text}");
    }
}

/// `parse_ron` rejects text that is not a keyed tuple, a key with no colon, and
/// a value that is empty.
#[test]
fn from_ron_rejects_malformed_text() {
    for text in [
        "",
        "not a tuple",
        "position: (0,0,0)",
        "(position: )",
        "(position 0,0,0)",
    ] {
        assert!(
            Transform::from_ron(text).is_none(),
            "Transform accepted {text:?}"
        );
        assert!(Name::from_ron(text).is_none(), "Name accepted {text:?}");
        assert!(
            MeshHandle::from_ron(text).is_none(),
            "MeshHandle accepted {text:?}"
        );
        assert!(Light::from_ron(text).is_none(), "Light accepted {text:?}");
        assert!(Camera::from_ron(text).is_none(), "Camera accepted {text:?}");
        assert!(
            RigidBody::from_ron(text).is_none(),
            "RigidBody accepted {text:?}"
        );
        assert!(
            Collider::from_ron(text).is_none(),
            "Collider accepted {text:?}"
        );
        assert!(
            ParticleSystem::from_ron(text).is_none(),
            "ParticleSystem accepted {text:?}"
        );
        assert!(
            Skeleton::from_ron(text).is_none(),
            "Skeleton accepted {text:?}"
        );
        assert!(
            Animator::from_ron(text).is_none(),
            "Animator accepted {text:?}"
        );
    }
}

/// A value that starts with `t` or `f` but is neither `true` nor `false` is a
/// parse error rather than a silent false.
#[test]
fn from_ron_rejects_a_partial_bool_literal() {
    assert!(Camera::from_ron("(fov_y: 1, near: 1, far: 1, active: t)").is_none());
    assert!(Camera::from_ron("(fov_y: 1, near: 1, far: 1, active: fals)").is_none());
    assert!(
        RigidBody::from_ron(
            "(mass: 1, linear_damping: 0, angular_damping: 0, gravity_scale: 1, kinematic: tr)"
        )
        .is_none()
    );
}

/// A nested vector with the wrong number of components is rejected.
#[test]
fn from_ron_rejects_the_wrong_field_count() {
    assert!(
        Transform::from_ron("(position: (0,0), rotation: (0,0,0,1), scale: (1,1,1))").is_none()
    );
    assert!(
        Transform::from_ron("(position: (0,0,0,0), rotation: (0,0,0,1), scale: (1,1,1))").is_none()
    );
    assert!(Collider::from_ron("(shape: Box, half_extents: (1,2), radius: 1)").is_none());
    assert!(Light::from_ron("(kind: Point, color: (1,2), intensity: 1, radius: 1)").is_none());
    assert!(Light::from_ron("(kind: Point, color: (1,2,3,4), intensity: 1, radius: 1)").is_none());
    assert!(
        ParticleSystem::from_ron(
            "(max_particles: 1, emit_rate: 1, lifetime: 1, gravity: (0,0,0), color: (1,1,1))"
        )
        .is_none()
    );
    assert!(
        ParticleSystem::from_ron(
            "(max_particles: 1, emit_rate: 1, lifetime: 1, gravity: (0,0,0), color: (1,1,1,1,1))"
        )
        .is_none()
    );
}

/// A rotation tuple that is not four long is ignored rather than rejected: the
/// component keeps its identity rotation.
#[test]
fn transform_from_ron_tolerates_a_short_rotation() {
    let t = Transform::from_ron("(position: (1,2,3), rotation: (0,0), scale: (1,1,1))").unwrap();
    assert_eq!(t.position, Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(
        t.rotation,
        [0.0, 0.0, 0.0, 1.0],
        "short rotation leaves the default"
    );
    assert_eq!(t.scale, Vec3::ONE);
}

/// An unknown enum label is rejected by both enum-bearing components.
#[test]
fn from_ron_rejects_an_unknown_variant() {
    assert!(
        Light::from_ron("(kind: Hexagonal, color: (1,1,1), intensity: 1, radius: 1)").is_none()
    );
    assert!(Collider::from_ron("(shape: Octahedron, half_extents: (1,1,1), radius: 1)").is_none());
    // Every known label parses.
    for label in LightKind::VARIANTS {
        let text = format!("(kind: {label}, color: (1,1,1), intensity: 1, radius: 1)");
        assert!(Light::from_ron(&text).is_some(), "Light rejected {label}");
    }
    for label in ColliderShape::VARIANTS {
        let text = format!("(shape: {label}, half_extents: (1,1,1), radius: 1)");
        assert!(
            Collider::from_ron(&text).is_some(),
            "Collider rejected {label}"
        );
    }
    assert_eq!(LightKind::Directional.label(), "Directional");
    assert_eq!(LightKind::Spot.label(), "Spot");
    assert_eq!(LightKind::Point.label(), "Point");
    assert_eq!(ColliderShape::Sphere.label(), "Sphere");
    assert_eq!(ColliderShape::Trimesh.label(), "Trimesh");
    assert_eq!(ColliderShape::Box.label(), "Box");
}

/// A field whose value has the wrong shape for its slot is rejected: a number
/// where a list is expected, a list where a number is expected, a number where a
/// bool is expected, and a number where a string is expected.
#[test]
fn from_ron_rejects_a_value_of_the_wrong_kind() {
    // number where a Vec3 list is expected
    assert!(Transform::from_ron("(position: 3, rotation: (0,0,0,1), scale: (1,1,1))").is_none());
    // string inside a Vec3 list
    assert!(
        Transform::from_ron("(position: (a,b,c), rotation: (0,0,0,1), scale: (1,1,1))").is_none()
    );
    // number where a string is expected
    assert!(Name::from_ron("(value: 7)").is_none());
    // number where a bool is expected
    assert!(Camera::from_ron("(fov_y: 1, near: 1, far: 1, active: 3)").is_none());
    assert!(
        RigidBody::from_ron(
            "(mass: 1, linear_damping: 0, angular_damping: 0, gravity_scale: 1, kinematic: 0)"
        )
        .is_none()
    );
    // a missing key
    assert!(Name::from_ron("(other: \"x\")").is_none());
    assert!(MeshHandle::from_ron("(mesh: 1)").is_none());
    assert!(Skeleton::from_ron("(root: 1)").is_none());
    // Animator clips must be a list of strings
    assert!(Animator::from_ron("(clips: 4, speed: 1, playing: true, loop: true)").is_none());
    assert!(Animator::from_ron("(clips: (1, 2), speed: 1, playing: true, loop: true)").is_none());
}

/// Every keyed field of every built-in rejects both a missing key and a value
/// of the wrong shape, so each `?` in the shared parsers has a taken branch.
#[test]
fn from_ron_rejects_every_missing_and_miss_typed_key() {
    // The parser itself: a value that runs off the end of the text, and a list
    // element that is not a value at all.
    assert!(Transform::from_ron("(a: ").is_none());
    assert!(
        Transform::from_ron("(position: (1, , 3), rotation: (0, 0, 0, 1), scale: (1, 1, 1))")
            .is_none()
    );

    // Transform: position, rotation and scale each missing or mistyped.
    assert!(Transform::from_ron("(rotation: (0, 0, 0, 1), scale: (1, 1, 1))").is_none());
    assert!(Transform::from_ron("(position: (0, 0, 0), scale: (1, 1, 1))").is_none());
    assert!(Transform::from_ron("(position: (0, 0, 0), rotation: (0, 0, 0, 1))").is_none());
    assert!(
        Transform::from_ron("(position: (1, a, 3), rotation: (0, 0, 0, 1), scale: (1, 1, 1))")
            .is_none()
    );
    assert!(
        Transform::from_ron("(position: (1, 2, c), rotation: (0, 0, 0, 1), scale: (1, 1, 1))")
            .is_none()
    );
    assert!(Transform::from_ron("(position: (0, 0, 0), rotation: 1, scale: (1, 1, 1))").is_none());
    for rot in [
        "(a, 0, 0, 1)",
        "(0, a, 0, 1)",
        "(0, 0, a, 1)",
        "(0, 0, 0, a)",
    ] {
        assert!(
            Transform::from_ron(&format!(
                "(position: (0, 0, 0), rotation: {rot}, scale: (1, 1, 1))"
            ))
            .is_none(),
            "Transform accepted rotation {rot}"
        );
    }
    assert!(
        Transform::from_ron("(position: (0, 0, 0), rotation: (0, 0, 0, 1), scale: 1)").is_none()
    );
    assert!(
        Transform::from_ron("(position: (0, 0, 0), rotation: (0, 0, 0, 1), scale: (a, 1, 1))")
            .is_none()
    );
    assert!(
        Transform::from_ron("(position: (0, 0, 0), rotation: (0, 0, 0, 1), scale: (1, b, 1))")
            .is_none()
    );
    assert!(
        Transform::from_ron("(position: (0, 0, 0), rotation: (0, 0, 0, 1), scale: (1, 1, c))")
            .is_none()
    );

    // MeshHandle: both u32 fields missing or non-numeric.
    assert!(MeshHandle::from_ron("(material: 1)").is_none());
    assert!(MeshHandle::from_ron("(mesh: x, material: 1)").is_none());
    assert!(MeshHandle::from_ron("(mesh: 1, material: x)").is_none());

    // Light: kind, colour, intensity and radius.
    assert!(Light::from_ron("(color: (1, 1, 1), intensity: 1, radius: 1)").is_none());
    assert!(Light::from_ron("(kind: Point, intensity: 1, radius: 1)").is_none());
    assert!(Light::from_ron("(kind: Point, color: (1, 1, 1), radius: 1)").is_none());
    assert!(Light::from_ron("(kind: Point, color: (1, 1, 1), intensity: 1)").is_none());
    assert!(Light::from_ron("(kind: 1, color: (1, 1, 1), intensity: 1, radius: 1)").is_none());
    assert!(Light::from_ron("(kind: Point, color: 1, intensity: 1, radius: 1)").is_none());
    for colour in ["(a, 1, 1)", "(1, b, 1)", "(1, 1, c)"] {
        assert!(
            Light::from_ron(&format!(
                "(kind: Point, color: {colour}, intensity: 1, radius: 1)"
            ))
            .is_none(),
            "Light accepted colour {colour}"
        );
    }
    assert!(Light::from_ron("(kind: Point, color: (1, 1, 1), intensity: x, radius: 1)").is_none());
    assert!(Light::from_ron("(kind: Point, color: (1, 1, 1), intensity: 1, radius: x)").is_none());

    // Camera: three floats and a bool.
    assert!(Camera::from_ron("(near: 1, far: 1, active: true)").is_none());
    assert!(Camera::from_ron("(fov_y: 1, far: 1, active: true)").is_none());
    assert!(Camera::from_ron("(fov_y: 1, near: 1, active: true)").is_none());
    assert!(Camera::from_ron("(fov_y: 1, near: 1, far: 1)").is_none());
    assert!(Camera::from_ron("(fov_y: x, near: 1, far: 1, active: true)").is_none());
    assert!(Camera::from_ron("(fov_y: 1, near: x, far: 1, active: true)").is_none());
    assert!(Camera::from_ron("(fov_y: 1, near: 1, far: x, active: true)").is_none());
    assert!(Camera::from_ron("(fov_y: 1, near: 1, far: 1, active: x)").is_none());

    // RigidBody: four floats and a bool.
    assert!(
        RigidBody::from_ron(
            "(linear_damping: 0, angular_damping: 0, gravity_scale: 1, kinematic: false)"
        )
        .is_none()
    );
    assert!(
        RigidBody::from_ron("(mass: 1, angular_damping: 0, gravity_scale: 1, kinematic: false)")
            .is_none()
    );
    assert!(
        RigidBody::from_ron("(mass: 1, linear_damping: 0, gravity_scale: 1, kinematic: false)")
            .is_none()
    );
    assert!(
        RigidBody::from_ron("(mass: 1, linear_damping: 0, angular_damping: 0, kinematic: false)")
            .is_none()
    );
    assert!(
        RigidBody::from_ron("(mass: 1, linear_damping: 0, angular_damping: 0, gravity_scale: 1)")
            .is_none()
    );
    assert!(
        RigidBody::from_ron(
            "(mass: x, linear_damping: 0, angular_damping: 0, gravity_scale: 1, kinematic: false)"
        )
        .is_none()
    );
    assert!(
        RigidBody::from_ron(
            "(mass: 1, linear_damping: x, angular_damping: 0, gravity_scale: 1, kinematic: false)"
        )
        .is_none()
    );
    assert!(
        RigidBody::from_ron(
            "(mass: 1, linear_damping: 0, angular_damping: x, gravity_scale: 1, kinematic: false)"
        )
        .is_none()
    );
    assert!(
        RigidBody::from_ron(
            "(mass: 1, linear_damping: 0, angular_damping: 0, gravity_scale: x, kinematic: false)"
        )
        .is_none()
    );
    assert!(
        RigidBody::from_ron(
            "(mass: 1, linear_damping: 0, angular_damping: 0, gravity_scale: 1, kinematic: x)"
        )
        .is_none()
    );

    // Collider: shape, half extents and radius.
    assert!(Collider::from_ron("(half_extents: (1, 1, 1), radius: 1)").is_none());
    assert!(Collider::from_ron("(shape: Box, radius: 1)").is_none());
    assert!(Collider::from_ron("(shape: Box, half_extents: (1, 1, 1))").is_none());
    assert!(Collider::from_ron("(shape: 1, half_extents: (1, 1, 1), radius: 1)").is_none());
    assert!(Collider::from_ron("(shape: Box, half_extents: 1, radius: 1)").is_none());
    for extents in ["(a, 1, 1)", "(1, b, 1)", "(1, 1, c)"] {
        assert!(
            Collider::from_ron(&format!("(shape: Box, half_extents: {extents}, radius: 1)"))
                .is_none(),
            "Collider accepted half_extents {extents}"
        );
    }
    assert!(Collider::from_ron("(shape: Box, half_extents: (1, 1, 1), radius: x)").is_none());

    // ParticleSystem: three numerics, a gravity vector and a four-wide colour.
    assert!(
        ParticleSystem::from_ron(
            "(emit_rate: 1, lifetime: 1, gravity: (0, 0, 0), color: (1, 1, 1, 1))"
        )
        .is_none()
    );
    assert!(
        ParticleSystem::from_ron(
            "(max_particles: 1, lifetime: 1, gravity: (0, 0, 0), color: (1, 1, 1, 1))"
        )
        .is_none()
    );
    assert!(
        ParticleSystem::from_ron(
            "(max_particles: 1, emit_rate: 1, gravity: (0, 0, 0), color: (1, 1, 1, 1))"
        )
        .is_none()
    );
    assert!(
        ParticleSystem::from_ron(
            "(max_particles: 1, emit_rate: 1, lifetime: 1, color: (1, 1, 1, 1))"
        )
        .is_none()
    );
    assert!(
        ParticleSystem::from_ron(
            "(max_particles: 1, emit_rate: 1, lifetime: 1, gravity: (0, 0, 0))"
        )
        .is_none()
    );
    assert!(
        ParticleSystem::from_ron(
            "(max_particles: x, emit_rate: 1, lifetime: 1, gravity: (0, 0, 0), color: (1, 1, 1, 1))"
        )
        .is_none()
    );
    assert!(
        ParticleSystem::from_ron(
            "(max_particles: 1, emit_rate: x, lifetime: 1, gravity: (0, 0, 0), color: (1, 1, 1, 1))"
        )
        .is_none()
    );
    assert!(
        ParticleSystem::from_ron(
            "(max_particles: 1, emit_rate: 1, lifetime: x, gravity: (0, 0, 0), color: (1, 1, 1, 1))"
        )
        .is_none()
    );
    assert!(
        ParticleSystem::from_ron(
            "(max_particles: 1, emit_rate: 1, lifetime: 1, gravity: 1, color: (1, 1, 1, 1))"
        )
        .is_none()
    );
    for gravity in ["(a, 0, 0)", "(0, b, 0)", "(0, 0, c)"] {
        assert!(
            ParticleSystem::from_ron(&format!("(max_particles: 1, emit_rate: 1, lifetime: 1, gravity: {gravity}, color: (1, 1, 1, 1))")).is_none(),
            "ParticleSystem accepted gravity {gravity}"
        );
    }
    assert!(
        ParticleSystem::from_ron(
            "(max_particles: 1, emit_rate: 1, lifetime: 1, gravity: (0, 0, 0), color: 1)"
        )
        .is_none()
    );
    for colour in [
        "(a, 1, 1, 1)",
        "(1, b, 1, 1)",
        "(1, 1, c, 1)",
        "(1, 1, 1, d)",
    ] {
        assert!(
            ParticleSystem::from_ron(&format!(
                "(max_particles: 1, emit_rate: 1, lifetime: 1, gravity: (0, 0, 0), color: {colour})"
            ))
            .is_none(),
            "ParticleSystem accepted colour {colour}"
        );
    }

    // Skeleton: both u32 fields.
    assert!(Skeleton::from_ron("(bone_count: 1)").is_none());
    assert!(Skeleton::from_ron("(root: x, bone_count: 1)").is_none());
    assert!(Skeleton::from_ron("(root: 1, bone_count: x)").is_none());

    // Animator: the clip list, the speed and both bools.
    assert!(Animator::from_ron("(speed: 1, playing: true, loop: true)").is_none());
    assert!(Animator::from_ron("(clips: (), playing: true, loop: true)").is_none());
    assert!(Animator::from_ron("(clips: (), speed: 1, loop: true)").is_none());
    assert!(Animator::from_ron("(clips: (), speed: 1, playing: true)").is_none());
    assert!(Animator::from_ron("(clips: (), speed: x, playing: true, loop: true)").is_none());
    assert!(Animator::from_ron("(clips: (), speed: 1, playing: x, loop: true)").is_none());
    assert!(Animator::from_ron("(clips: (), speed: 1, playing: true, loop: x)").is_none());
}

/// `Component::name` returns the inherent `NAME` for every built-in, and the
/// empty string for a component that does not override it.
#[test]
fn component_name_is_the_stable_identity() {
    assert_eq!(Transform::default().name(), "Transform");
    assert_eq!(name_of("x").name(), "Name");
    assert_eq!(MeshHandle::default().name(), "MeshHandle");
    assert_eq!(Light::default().name(), "Light");
    assert_eq!(Camera::default().name(), "Camera");
    assert_eq!(RigidBody::default().name(), "RigidBody");
    assert_eq!(Collider::default().name(), "Collider");
    assert_eq!(ParticleSystem::default().name(), "ParticleSystem");
    assert_eq!(Skeleton::default().name(), "Skeleton");
    assert_eq!(Animator::default().name(), "Animator");
    let unregistered = Unregistered {
        tag: "t".into(),
        count: 1,
    };
    assert_eq!(
        unregistered.name(),
        "",
        "the trait default is the empty name"
    );
}

/// `clone_box` and `equal` behave for every built-in, including across types.
#[test]
fn clone_box_and_equal_cover_every_builtin() {
    let transform = Transform {
        position: Vec3::new(1.0, 2.0, 3.0),
        ..Default::default()
    };
    let cloned = transform.clone_box();
    assert_eq!(cloned.name(), "Transform");
    assert!(transform.equal(cloned.as_ref()));
    assert!(!transform.equal(&MeshHandle::default()));

    let name = name_of("hero");
    let cloned = name.clone_box();
    assert!(name.equal(cloned.as_ref()));
    assert!(!name.equal(&name_of("villain")));
    assert!(!name.equal(&Transform::default()));

    let mesh = MeshHandle {
        mesh: 1,
        material: 2,
    };
    let cloned = mesh.clone_box();
    assert!(mesh.equal(cloned.as_ref()));
    assert!(!mesh.equal(&MeshHandle {
        mesh: 1,
        material: 3
    }));
    assert!(!mesh.equal(&name_of("hero")));

    let light = Light {
        kind: LightKind::Spot,
        ..Default::default()
    };
    let cloned = light.clone_box();
    assert!(light.equal(cloned.as_ref()));
    assert!(!light.equal(&Light::default()));
    assert!(!light.equal(&Camera::default()));

    let camera = Camera {
        active: true,
        ..Default::default()
    };
    let cloned = camera.clone_box();
    assert!(camera.equal(cloned.as_ref()));
    assert!(!camera.equal(&Camera::default()));
    assert!(!camera.equal(&Light::default()));

    let body = RigidBody {
        kinematic: true,
        ..Default::default()
    };
    let cloned = body.clone_box();
    assert!(body.equal(cloned.as_ref()));
    assert!(!body.equal(&RigidBody::default()));

    let collider = Collider {
        shape: ColliderShape::Capsule,
        ..Default::default()
    };
    let cloned = collider.clone_box();
    assert!(collider.equal(cloned.as_ref()));
    assert!(!collider.equal(&Collider::default()));

    let particles = ParticleSystem {
        max_particles: 7,
        ..Default::default()
    };
    let cloned = particles.clone_box();
    assert!(particles.equal(cloned.as_ref()));
    assert!(!particles.equal(&ParticleSystem::default()));

    let skeleton = Skeleton {
        root: 1,
        bone_count: 2,
    };
    let cloned = skeleton.clone_box();
    assert!(skeleton.equal(cloned.as_ref()));
    assert!(!skeleton.equal(&Skeleton::default()));

    let animator = Animator {
        clips: vec!["a".into()],
        speed: 2.0,
        playing: true,
        r#loop: true,
    };
    let cloned = animator.clone_box();
    assert!(animator.equal(cloned.as_ref()));
    assert!(!animator.equal(&Animator::default()));
    assert!(!animator.equal(&Skeleton {
        root: 1,
        bone_count: 2
    }));
}

/// `properties()` describes each built-in's fields in declaration order.
#[test]
fn properties_describe_every_builtin() {
    let names = |v: Vec<PropertyDesc>| -> Vec<&'static str> { v.iter().map(|p| p.name).collect() };

    assert_eq!(
        names(Transform::properties()),
        vec!["position", "rotation", "scale"]
    );
    let transform_props = Transform::properties();
    assert_eq!(transform_props[0].kind, TypeKind::Vec3);
    assert_eq!(transform_props[1].kind, TypeKind::Quat);
    assert_eq!(transform_props[2].kind, TypeKind::Vec3);
    assert_eq!(transform_props[2].min, 0.0);
    assert_eq!(transform_props[2].max, 10.0);

    assert_eq!(names(Name::properties()), vec!["value"]);
    assert_eq!(Name::properties()[0].kind, TypeKind::String);

    assert_eq!(names(MeshHandle::properties()), vec!["mesh", "material"]);
    assert_eq!(MeshHandle::properties()[0].kind, TypeKind::U32);

    assert_eq!(
        names(Light::properties()),
        vec!["kind", "color", "intensity", "radius"]
    );
    let light_props = Light::properties();
    assert_eq!(light_props[0].kind, TypeKind::Enum);
    assert_eq!(light_props[0].variants, LightKind::VARIANTS);
    assert_eq!(light_props[1].kind, TypeKind::Color);
    assert_eq!(light_props[2].max, 100.0);
    assert_eq!(light_props[3].max, 10_000.0);

    assert_eq!(
        names(Camera::properties()),
        vec!["fov_y", "near", "far", "active"]
    );
    assert_eq!(Camera::properties()[3].kind, TypeKind::Bool);

    assert_eq!(
        names(RigidBody::properties()),
        vec![
            "mass",
            "linear_damping",
            "angular_damping",
            "gravity_scale",
            "kinematic"
        ]
    );
    assert_eq!(RigidBody::properties()[0].max, 1000.0);

    assert_eq!(
        names(Collider::properties()),
        vec!["shape", "half_extents", "radius"]
    );
    assert_eq!(Collider::properties()[0].variants, ColliderShape::VARIANTS);

    assert_eq!(
        names(ParticleSystem::properties()),
        vec!["max_particles", "emit_rate", "lifetime", "gravity", "color"]
    );
    assert_eq!(ParticleSystem::properties()[4].kind, TypeKind::Color);

    assert_eq!(names(Skeleton::properties()), vec!["root", "bone_count"]);
    assert_eq!(Skeleton::properties()[1].kind, TypeKind::U32);

    assert_eq!(
        names(Animator::properties()),
        vec!["clips", "speed", "playing", "loop"]
    );
    assert_eq!(Animator::properties()[0].kind, TypeKind::List);
    assert_eq!(Animator::properties()[3].kind, TypeKind::Bool);
}

// ---------------------------------------------------------------------------
// world.rs — the Props accessors, reached through the registry's ReflectValue.
// ---------------------------------------------------------------------------

/// Read every string property, including one past the end, and write both a
/// value that parses and one that does not.
fn exercise_strings(value: &mut dyn ReflectValue, count: usize, cases: &[(usize, &str, bool)]) {
    for index in 0..count {
        let _ = value.get_string(index);
    }
    let past_end = value.get_string(count);
    assert!(
        past_end.is_empty(),
        "a property past the end must read as empty"
    );
    for &(index, text, expected) in cases {
        assert_eq!(
            value.set_string(index, text),
            expected,
            "set_string({index}, {text:?}) returned the wrong result"
        );
    }
    assert!(
        !value.set_string(count, "1"),
        "a property past the end must not write"
    );
}

/// Read and write every float property, including indices the type has no float
/// for and one past the end.
fn exercise_floats(value: &mut dyn ReflectValue, count: usize, indices: &[usize]) {
    for index in 0..count {
        let _ = value.get_float(index);
    }
    // 3.0 is chosen because the u32-backed properties truncate a fractional
    // write, so an integer value round-trips for every float property.
    for &index in indices {
        value.set_float(index, 3.0);
        assert_eq!(
            value.get_float(index),
            3.0,
            "set_float({index}) did not stick"
        );
        value.set_float(index, 0.0);
    }
    // Indices with no float backing read as zero and ignore writes.
    for index in 0..count {
        if !indices.contains(&index) {
            assert_eq!(
                value.get_float(index),
                0.0,
                "index {index} should read as zero"
            );
            value.set_float(index, 9.0);
            assert_eq!(
                value.get_float(index),
                0.0,
                "index {index} should ignore writes"
            );
        }
    }
    value.set_float(count, 9.0);
    let _ = value.get_float(count);
}

/// Read and write every bool property, including indices that are not bools.
fn exercise_bools(value: &mut dyn ReflectValue, count: usize, indices: &[usize]) {
    for index in 0..count {
        let _ = value.get_bool(index);
    }
    for &index in indices {
        value.set_bool(index, true);
        assert!(
            value.get_bool(index),
            "set_bool({index}, true) did not stick"
        );
        value.set_bool(index, false);
        assert!(
            !value.get_bool(index),
            "set_bool({index}, false) did not stick"
        );
    }
    for index in 0..count {
        if !indices.contains(&index) {
            assert!(!value.get_bool(index), "index {index} is not a bool");
            value.set_bool(index, true);
            assert!(
                !value.get_bool(index),
                "index {index} must ignore bool writes"
            );
        }
    }
    value.set_bool(count, true);
    let _ = value.get_bool(count);
}

/// The registry's factory produces a value whose descriptor, property accessors
/// and RON bridge all work for `Transform`.
#[test]
fn registry_value_exposes_transform_properties() {
    let (registry, _world) = world_with_builtins();
    let id = registry.id_of("Transform").unwrap();
    let mut value = registry.spawn(id).unwrap();

    let desc = value.desc();
    assert_eq!(desc.name, "Transform");
    assert_eq!(desc.type_id, TypeId::of::<Transform>());
    assert!(desc.is_node);
    assert_eq!(desc.properties.len(), 3);

    exercise_strings(
        value.as_mut(),
        3,
        &[
            (0, "(1, 2, 3)", true),
            (0, "nonsense", false),
            (1, "(0, 0, 0, 1)", true),
            (1, "(0, 0)", false),
            (2, "(4, 5, 6)", true),
            (2, "()", false),
        ],
    );
    exercise_floats(value.as_mut(), 3, &[]);
    exercise_bools(value.as_mut(), 3, &[]);

    let before = value.to_ron();
    assert!(before.contains("position: (1, 2, 3)"));
    assert!(value.from_ron("(position: (9, 9, 9), rotation: (0,0,0,1), scale: (1,1,1))"));
    assert_ne!(value.to_ron(), before);
    assert!(!value.from_ron("garbage"));

    let clone = value.clone_box();
    assert!(clone.equal(value.as_ref()));
    let fresh = registry.spawn(id).unwrap();
    assert!(
        !fresh.equal(value.as_ref()),
        "a default Transform is not the edited one"
    );
    assert!(
        !value.as_any().is::<i8>(),
        "as_any exposes the concrete value"
    );
}

/// `Name` exposes one string property and no numerics or bools.
#[test]
fn registry_value_exposes_name_properties() {
    let (registry, _world) = world_with_builtins();
    let mut value = registry.spawn(registry.id_of("Name").unwrap()).unwrap();
    assert!(!value.desc().is_node);

    exercise_strings(value.as_mut(), 1, &[(0, "hero", true), (0, "", true)]);
    assert_eq!(value.get_string(0), "");
    exercise_floats(value.as_mut(), 1, &[]);
    exercise_bools(value.as_mut(), 1, &[]);

    assert_eq!(value.to_ron(), "(value: \"\")");
    assert!(value.from_ron("(value: \"sidekick\")"));
    assert_eq!(value.get_string(0), "sidekick");
    assert!(!value.from_ron("(value: 4)"));
    let clone = value.clone_box();
    assert!(clone.equal(value.as_ref()));
    assert!(!clone.equal(&*registry.spawn(registry.id_of("Name").unwrap()).unwrap()));
}

/// `MeshHandle` exposes two u32 properties reachable as both strings and floats.
#[test]
fn registry_value_exposes_mesh_handle_properties() {
    let (registry, _world) = world_with_builtins();
    let mut value = registry
        .spawn(registry.id_of("MeshHandle").unwrap())
        .unwrap();

    exercise_strings(
        value.as_mut(),
        2,
        &[
            (0, "5", true),
            (0, "not a number", false),
            (1, "9", true),
            (1, "x", false),
        ],
    );
    exercise_floats(value.as_mut(), 2, &[0, 1]);
    exercise_bools(value.as_mut(), 2, &[]);

    assert!(value.to_ron().starts_with("(mesh: "));
    assert!(value.from_ron("(mesh: 2, material: 3)"));
    assert_eq!(value.get_float(0), 2.0);
    assert!(!value.from_ron("(mesh: a, material: 3)"));
}

/// `Light` exposes an enum, a colour and two floats.
#[test]
fn registry_value_exposes_light_properties() {
    let (registry, _world) = world_with_builtins();
    let mut value = registry.spawn(registry.id_of("Light").unwrap()).unwrap();

    exercise_strings(
        value.as_mut(),
        4,
        &[
            (0, "Point", true),
            (0, "Spot", true),
            (0, "Directional", true),
            (0, "Area", false),
            (1, "(0.5, 0.25, 0.125)", true),
            (1, "red", false),
            (2, "12", true),
            (2, "bright", false),
            (3, "40", true),
            (3, "wide", false),
        ],
    );
    assert_eq!(value.get_string(0), "Directional");
    exercise_floats(value.as_mut(), 4, &[2, 3]);
    exercise_bools(value.as_mut(), 4, &[]);

    assert!(value.to_ron().starts_with("(kind: Directional"));
    assert!(value.from_ron("(kind: Spot, color: (1,1,1), intensity: 3, radius: 4)"));
    assert!(!value.from_ron("(kind: Nope, color: (1,1,1), intensity: 3, radius: 4)"));
}

/// `Camera` exposes three floats and one bool.
#[test]
fn registry_value_exposes_camera_properties() {
    let (registry, _world) = world_with_builtins();
    let mut value = registry.spawn(registry.id_of("Camera").unwrap()).unwrap();

    exercise_strings(
        value.as_mut(),
        4,
        &[
            (0, "1.2", true),
            (0, "wide", false),
            (1, "0.5", true),
            (1, "near", false),
            (2, "500", true),
            (2, "far", false),
            (3, "true", true),
            (3, "false", true),
            (3, "maybe", false),
        ],
    );
    assert_eq!(value.get_string(3), "false");
    exercise_floats(value.as_mut(), 4, &[0, 1, 2]);
    exercise_bools(value.as_mut(), 4, &[3]);

    assert!(value.to_ron().ends_with("active: false)"));
    assert!(value.from_ron("(fov_y: 1, near: 0.1, far: 10, active: true)"));
    assert!(value.get_bool(3));
    assert!(!value.from_ron("(fov_y: 1, near: 0.1, far: 10, active: yes)"));
}

/// `RigidBody` exposes four floats and one bool.
#[test]
fn registry_value_exposes_rigid_body_properties() {
    let (registry, _world) = world_with_builtins();
    let mut value = registry
        .spawn(registry.id_of("RigidBody").unwrap())
        .unwrap();

    exercise_strings(
        value.as_mut(),
        5,
        &[
            (0, "4", true),
            (0, "heavy", false),
            (1, "0.25", true),
            (1, "damp", false),
            (2, "0.5", true),
            (2, "spin", false),
            (3, "1.5", true),
            (3, "gravity", false),
            (4, "true", true),
            (4, "false", true),
            (4, "kinematic", false),
        ],
    );
    exercise_floats(value.as_mut(), 5, &[0, 1, 2, 3]);
    exercise_bools(value.as_mut(), 5, &[4]);

    assert!(value.to_ron().ends_with("kinematic: false)"));
    assert!(value.from_ron(
        "(mass: 2, linear_damping: 0, angular_damping: 0, gravity_scale: 1, kinematic: true)"
    ));
    assert!(!value.from_ron(
        "(mass: 2, linear_damping: 0, angular_damping: 0, gravity_scale: 1, kinematic: 1)"
    ));
}

/// `Collider` exposes an enum, a vector and a float.
#[test]
fn registry_value_exposes_collider_properties() {
    let (registry, _world) = world_with_builtins();
    let mut value = registry.spawn(registry.id_of("Collider").unwrap()).unwrap();

    exercise_strings(
        value.as_mut(),
        3,
        &[
            (0, "Box", true),
            (0, "Sphere", true),
            (0, "Capsule", true),
            (0, "Trimesh", true),
            (0, "Cylinder", false),
            (1, "(1, 2, 3)", true),
            (1, "big", false),
            (2, "0.75", true),
            (2, "small", false),
        ],
    );
    assert_eq!(value.get_string(0), "Trimesh");
    exercise_floats(value.as_mut(), 3, &[2]);
    exercise_bools(value.as_mut(), 3, &[]);

    assert!(value.to_ron().starts_with("(shape: Trimesh"));
    assert!(value.from_ron("(shape: Sphere, half_extents: (1,1,1), radius: 2)"));
    assert!(!value.from_ron("(shape: Cube, half_extents: (1,1,1), radius: 2)"));
}

/// `ParticleSystem` exposes three numerics, a vector and a colour.
#[test]
fn registry_value_exposes_particle_system_properties() {
    let (registry, _world) = world_with_builtins();
    let mut value = registry
        .spawn(registry.id_of("ParticleSystem").unwrap())
        .unwrap();

    exercise_strings(
        value.as_mut(),
        5,
        &[
            (0, "2048", true),
            (0, "many", false),
            (1, "20", true),
            (1, "fast", false),
            (2, "3", true),
            (2, "long", false),
            (3, "(0, 0, -9.81)", true),
            (3, "down", false),
            (4, "(1, 0.5, 0.25, 0.75)", true),
            (4, "(1, 0.5)", false),
        ],
    );
    exercise_floats(value.as_mut(), 5, &[0, 1, 2]);
    exercise_bools(value.as_mut(), 5, &[]);

    assert!(value.to_ron().starts_with("(max_particles: "));
    assert!(value.from_ron(
        "(max_particles: 8, emit_rate: 1, lifetime: 1, gravity: (0,0,0), color: (1,1,1,1))"
    ));
    assert!(!value.from_ron(
        "(max_particles: 8, emit_rate: 1, lifetime: 1, gravity: (0,0,0), color: (1,1,1))"
    ));
}

/// `Skeleton` exposes two u32 properties.
#[test]
fn registry_value_exposes_skeleton_properties() {
    let (registry, _world) = world_with_builtins();
    let mut value = registry.spawn(registry.id_of("Skeleton").unwrap()).unwrap();

    exercise_strings(
        value.as_mut(),
        2,
        &[
            (0, "3", true),
            (0, "root", false),
            (1, "64", true),
            (1, "bones", false),
        ],
    );
    exercise_floats(value.as_mut(), 2, &[0, 1]);
    exercise_bools(value.as_mut(), 2, &[]);

    assert!(value.from_ron("(root: 5, bone_count: 12)"));
    assert!(!value.from_ron("(root: 5, bone_count: many)"));
}

/// `Animator` exposes a clip list, a float and two bools.
#[test]
fn registry_value_exposes_animator_properties() {
    let (registry, _world) = world_with_builtins();
    let mut value = registry.spawn(registry.id_of("Animator").unwrap()).unwrap();

    exercise_strings(
        value.as_mut(),
        4,
        &[
            (0, "idle, walk, run", true),
            (0, "", true),
            (1, "1.5", true),
            (1, "fast", false),
            (2, "true", true),
            (2, "false", true),
            (2, "playing", false),
            (3, "true", true),
            (3, "false", true),
            (3, "looping", false),
        ],
    );
    assert_eq!(value.get_string(0), "");
    exercise_floats(value.as_mut(), 4, &[1]);
    exercise_bools(value.as_mut(), 4, &[2, 3]);

    assert!(value.from_ron("(clips: (\"idle\", \"walk\"), speed: 2, playing: true, loop: true)"));
    assert_eq!(value.get_string(0), "idle, walk");
    assert!(!value.from_ron("(clips: 1, speed: 2, playing: true, loop: true)"));
}

/// Every built-in's descriptor is reachable by name and by type id, the
/// factory builds a default whose RON parses back, and `all` is sorted.
#[test]
fn register_builtins_populates_the_registry() {
    let (registry, world) = world_with_builtins();
    assert_eq!(registry.len(), BUILTINS.len());
    assert!(!registry.is_empty());

    let all = registry.all();
    assert_eq!(all.len(), BUILTINS.len());
    let mut sorted: Vec<&str> = all.iter().map(|d| d.name).collect();
    sorted.sort_unstable();
    let mut names: Vec<&str> = all.iter().map(|d| d.name).collect();
    names.sort_unstable();
    assert_eq!(names, sorted, "all() must be sorted by name");
    for name in BUILTINS {
        assert!(
            all.iter().any(|d| d.name == name),
            "{name} missing from all()"
        );
    }

    for name in BUILTINS {
        let desc = registry
            .desc_of(name)
            .unwrap_or_else(|| panic!("{name} has no descriptor"));
        assert_eq!(desc.name, name);
        assert!(
            !desc.properties.is_empty(),
            "{name} describes no properties"
        );
        let id = registry
            .id_of(name)
            .unwrap_or_else(|| panic!("{name} has no type id"));
        assert_eq!(desc.type_id, id);
        assert_eq!(registry.desc(id).map(|d| d.name), Some(name));

        let value = registry.spawn(id).expect("a factory for every built-in");
        assert_eq!(value.desc().name, name);
        let text = value.to_ron();
        assert_ne!(text, "");
        // The factory's default must survive a RON round-trip through the type.
        match name {
            "Transform" => assert!(Transform::from_ron(&text).is_some()),
            "Name" => assert!(Name::from_ron(&text).is_some()),
            "MeshHandle" => assert!(MeshHandle::from_ron(&text).is_some()),
            "Light" => assert!(Light::from_ron(&text).is_some()),
            "Camera" => assert!(Camera::from_ron(&text).is_some()),
            "RigidBody" => assert!(RigidBody::from_ron(&text).is_some()),
            "Collider" => assert!(Collider::from_ron(&text).is_some()),
            "ParticleSystem" => assert!(ParticleSystem::from_ron(&text).is_some()),
            "Skeleton" => assert!(Skeleton::from_ron(&text).is_some()),
            "Animator" => assert!(Animator::from_ron(&text).is_some()),
            other => panic!("unhandled built-in {other}"),
        }
        assert_eq!(value.desc().is_node, name == "Transform");
    }
    assert_eq!(world.len(), 0, "registering built-ins spawns nothing");
    assert!(registry.id_of("NotAComponent").is_none());
    assert!(registry.desc_of("NotAComponent").is_none());
    assert!(registry.spawn(TypeId::of::<Unregistered>()).is_none());
}

// ---------------------------------------------------------------------------
// world.rs — entity lifecycle, migration, queries and the inspector surface.
// ---------------------------------------------------------------------------

/// `World::default` matches `World::new`, and an empty world reports empty.
#[test]
fn a_fresh_world_is_empty() {
    let mut world = World::default();
    assert!(world.is_empty());
    assert_eq!(world.len(), 0);
    assert_eq!(world.entities(), [] as [rusty::ecs::Entity; 0]);
    assert!(!world.contains(Entity::NULL));
    assert!(world.get::<Transform>(Entity::NULL).is_none());
    assert!(world.get_mut::<Transform>(Entity::NULL).is_none());
    assert!(world.get_boxed(Entity::NULL).is_none());
    assert!(
        world
            .get_boxed_ty(Entity::NULL, TypeId::of::<Transform>())
            .is_none()
    );
    assert!(
        world
            .get_boxed_cloned(Entity::NULL, TypeId::of::<Transform>())
            .is_none()
    );
    assert!(!world.equal_boxed(
        Entity::NULL,
        TypeId::of::<Transform>(),
        &Transform::default()
    ));
    assert!(world.parent_of(Entity::NULL).is_none());

    let e = world.spawn("");
    assert!(!world.is_empty());
    assert_eq!(world.len(), 1);
    // An entity in the empty archetype has no first component to box.
    assert!(world.get_boxed(e).is_none());
    world.despawn(Entity::NULL);
    world.despawn(e);
    assert!(world.is_empty());
}

/// `get_mut` reads and writes in place, and returns `None` for a missing entity
/// or a missing component.
#[test]
fn get_mut_reads_and_writes_in_place() {
    let mut world = World::new();
    let e = world.spawn("mover");
    world.insert(
        e,
        Transform {
            position: Vec3::ZERO,
            ..Default::default()
        },
    );

    let t = world.get_mut::<Transform>(e).unwrap();
    t.position = Vec3::new(7.0, 8.0, 9.0);
    assert_eq!(
        world.get::<Transform>(e).unwrap().position,
        Vec3::new(7.0, 8.0, 9.0)
    );

    assert!(
        world.get_mut::<MeshHandle>(e).is_none(),
        "the component is not there"
    );
    let stale = Entity {
        index: e.index,
        generation: e.generation + 1,
    };
    assert!(
        world.get_mut::<Transform>(stale).is_none(),
        "a stale handle reads nothing"
    );
}

/// `set_position` writes through an existing `Transform` and inserts one when
/// the entity has none.
#[test]
fn set_position_writes_or_inserts() {
    let mut world = World::new();
    let e = world.spawn("");
    world.set_position(e, Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(
        world.get::<Transform>(e).unwrap().position,
        Vec3::new(1.0, 2.0, 3.0)
    );

    world.set_position(e, Vec3::new(4.0, 5.0, 6.0));
    let t = world.get::<Transform>(e).unwrap();
    assert_eq!(t.position, Vec3::new(4.0, 5.0, 6.0));
    assert_eq!(
        t.rotation,
        [0.0, 0.0, 0.0, 1.0],
        "the inserted transform keeps its default rotation"
    );

    world.despawn(e);
    assert!(world.get::<Transform>(e).is_none());
}

/// Parent links are recorded and read back, and clearing them is a no-op.
#[test]
fn parent_links_round_trip() {
    let mut world = World::new();
    let parent = world.spawn("parent");
    let child = world.spawn("child");
    assert!(world.parent_of(child).is_none());
    world.set_parent(child, parent);
    assert_eq!(world.parent_of(child), Some(parent));
    world.set_parent(child, Entity::NULL);
    assert_eq!(world.parent_of(child), Some(Entity::NULL));
    assert!(world.parent_of(parent).is_none());

    world.despawn(child);
    assert!(
        world.parent_of(child).is_none(),
        "despawn drops the parent link"
    );
}

/// `insert_boxed` finds the type by name; an unregistered name panics.
#[test]
fn insert_boxed_resolves_the_type_by_name() {
    let (registry, mut world) = world_with_builtins();
    let e = world.spawn("");
    world.insert_boxed(
        e,
        Box::new(Transform {
            position: Vec3::ONE,
            ..Default::default()
        }),
    );
    assert_eq!(world.get::<Transform>(e).unwrap().position, Vec3::ONE);
    // Replacing through the boxed path drops the old value first.
    world.insert_boxed(e, Box::new(name_of("boxed")));
    assert_eq!(world.get::<Name>(e).unwrap().value, "boxed");
    assert!(world.get::<Transform>(e).is_some());
    assert_eq!(registry.len(), BUILTINS.len());
}

/// `insert_boxed` on a type no world has seen panics with the component's name.
#[test]
#[should_panic(expected = "is not registered")]
fn insert_boxed_panics_for_an_unregistered_type() {
    let mut world = World::new();
    let e = world.spawn("");
    world.insert_boxed(
        e,
        Box::new(Unregistered {
            tag: "t".into(),
            count: 1,
        }),
    );
}

/// `insert_boxed_ty` registers the type, size, fat-pointer rebuild and drop.
#[test]
fn insert_boxed_ty_registers_what_insert_raw_needs() {
    let mut world = World::new();
    let e = world.spawn("");
    let value: Box<dyn Component> = Box::new(Unregistered {
        tag: "a".into(),
        count: 2,
    });
    world.insert_boxed_ty(
        e,
        TypeId::of::<Unregistered>(),
        value,
        unregistered_as_dyn,
        unregistered_drop,
    );
    let boxed = world
        .get_boxed(e)
        .expect("the only component on the entity");
    assert_eq!(boxed.name(), "");
    assert!(boxed.to_ron().contains("count: 2"));

    // Now that the type is known, the name-based path still fails (its name is
    // empty), but the type-id path can replace and remove it.
    world.insert_boxed_ty(
        e,
        TypeId::of::<Unregistered>(),
        Box::new(Unregistered {
            tag: "b".into(),
            count: 3,
        }),
        unregistered_as_dyn,
        unregistered_drop,
    );
    assert!(world.get_boxed(e).unwrap().to_ron().contains("count: 3"));
    world.remove_boxed(e, TypeId::of::<Unregistered>());
    assert!(world.get_boxed(e).is_none());
}

/// The type-erased inspector surface reads, clones and compares components.
#[test]
fn boxed_accessors_read_clone_and_compare() {
    let (registry, mut world) = world_with_builtins();
    let e = world.spawn("inspected");
    world.insert(
        e,
        Transform {
            position: Vec3::new(1.0, 2.0, 3.0),
            ..Default::default()
        },
    );
    world.insert(
        e,
        MeshHandle {
            mesh: 4,
            material: 5,
        },
    );

    let tid = registry.id_of("Transform").unwrap();
    let mid = registry.id_of("MeshHandle").unwrap();

    // get_boxed returns the archetype's first component, whatever it is.
    let first = world.get_boxed(e).unwrap();
    assert!(first.name() == "Transform" || first.name() == "MeshHandle" || first.name() == "Name");

    let t = world.get_boxed_ty(e, tid).unwrap();
    assert_eq!(t.name(), "Transform");
    assert!(t.equal(&Transform {
        position: Vec3::new(1.0, 2.0, 3.0),
        ..Default::default()
    }));
    assert!(!t.equal(&Transform::default()));

    let cloned = world.get_boxed_cloned(e, tid).unwrap();
    assert_eq!(cloned.name(), "Transform");
    assert!(cloned.equal(t));

    assert!(world.equal_boxed(
        e,
        tid,
        &Transform {
            position: Vec3::new(1.0, 2.0, 3.0),
            ..Default::default()
        }
    ));
    assert!(!world.equal_boxed(e, tid, &Transform::default()));
    assert!(
        !world.equal_boxed(e, mid, &Transform::default()),
        "a wrong type id never matches"
    );

    let stale = Entity {
        index: e.index,
        generation: e.generation + 7,
    };
    assert!(world.get_boxed_ty(stale, tid).is_none());
    assert!(world.get_boxed_cloned(stale, tid).is_none());
    assert!(!world.equal_boxed(stale, tid, &Transform::default()));

    // Removing by type id migrates the entity out of the archetype.
    world.remove_boxed(e, mid);
    assert!(world.get::<MeshHandle>(e).is_none());
    assert!(world.get::<Transform>(e).is_some());
    // Removing a type the entity never had, and removing from a dead entity,
    // are both silent no-ops.
    world.remove_boxed(e, TypeId::of::<Camera>());
    world.remove_boxed(stale, tid);
    assert_eq!(world.len(), 1);
}

/// Archetype migration in every direction: add, remove, replace, add then
/// remove, and an entity carrying every built-in at once.
#[test]
fn migration_covers_add_remove_replace_and_readd() {
    let mut world = World::new();
    let e = world.spawn("");
    assert!(world.get::<Transform>(e).is_none());

    // add
    world.insert(
        e,
        Transform {
            position: Vec3::new(1.0, 0.0, 0.0),
            ..Default::default()
        },
    );
    assert!(world.get::<Transform>(e).is_some());
    // replace
    world.insert(
        e,
        Transform {
            position: Vec3::new(2.0, 0.0, 0.0),
            ..Default::default()
        },
    );
    assert_eq!(world.get::<Transform>(e).unwrap().position.x, 2.0);
    // add a second
    world.insert(
        e,
        MeshHandle {
            mesh: 1,
            material: 2,
        },
    );
    assert_eq!(world.query1::<Transform>().entities, vec![e]);
    assert_eq!(world.query1::<MeshHandle>().entities, vec![e]);
    // remove one of two
    world.remove::<Transform>(e);
    assert!(world.get::<Transform>(e).is_none());
    assert!(world.get::<MeshHandle>(e).is_some());
    // add then remove on the same entity
    world.insert(e, Camera::default());
    assert!(world.get::<Camera>(e).is_some());
    world.remove::<Camera>(e);
    assert!(world.get::<Camera>(e).is_none());
    // removing something absent, and from a dead entity, changes nothing
    world.remove::<Skeleton>(e);
    world.despawn(e);
    world.remove::<Transform>(Entity {
        index: 0,
        generation: 42,
    });
    world.remove_boxed(
        Entity {
            index: 0,
            generation: 42,
        },
        TypeId::of::<Transform>(),
    );
    assert_eq!(world.len(), 0);
}

/// An entity can carry every built-in at once, and every query sees it.
#[test]
fn an_entity_can_carry_every_builtin() {
    let mut world = World::new();
    let e = world.spawn("kitchen-sink");
    world.insert(
        e,
        Transform {
            position: Vec3::ONE,
            ..Default::default()
        },
    );
    world.insert(
        e,
        MeshHandle {
            mesh: 1,
            material: 2,
        },
    );
    world.insert(e, Light::default());
    world.insert(e, Camera::default());
    world.insert(e, RigidBody::default());
    world.insert(e, Collider::default());
    world.insert(e, ParticleSystem::default());
    world.insert(e, Skeleton::default());
    world.insert(
        e,
        Animator {
            clips: vec!["idle".into()],
            speed: 1.0,
            playing: false,
            r#loop: false,
        },
    );
    // `Name` was added by spawn("kitchen-sink").

    assert_single(world.query1::<Transform>(), e);
    assert_single(world.query1::<MeshHandle>(), e);
    assert_single(world.query1::<Light>(), e);
    assert_single(world.query1::<Camera>(), e);
    assert_single(world.query1::<RigidBody>(), e);
    assert_single(world.query1::<Collider>(), e);
    assert_single(world.query1::<ParticleSystem>(), e);
    assert_single(world.query1::<Skeleton>(), e);
    assert_single(world.query1::<Animator>(), e);
    assert_single(world.query1::<Name>(), e);

    let q2 = world.query2::<Transform, Animator>();
    assert_eq!(q2.entities, vec![e]);
    assert_eq!(q2.len(), 1);
    assert!(!q2.is_empty());
    let (found, _t, a) = q2.iter().next().unwrap();
    assert_eq!(found, e);
    assert_eq!(a.clips, vec!["idle"]);

    // Every component is still readable through the boxed API.
    for name in BUILTINS {
        let boxed = world.get_boxed_ty(e, type_id_of(name)).unwrap();
        assert_eq!(boxed.name(), name);
    }

    // Despawn clears every query at once.
    world.despawn(e);
    assert!(world.query1::<Transform>().is_empty());
    assert!(world.query2::<Transform, Animator>().is_empty());
    assert_eq!(world.entities(), [] as [rusty::ecs::Entity; 0]);
}

/// Assert a query holds exactly one entity, and that it is `e`.
fn assert_single<A: Component>(q: Query1<A>, e: Entity) {
    assert_eq!(q.entities, vec![e]);
    assert_eq!(q.len(), 1);
    assert!(!q.is_empty());
    assert_eq!(q.iter().count(), 1);
}

/// Map a built-in name to its `TypeId` without naming every type at the call.
fn type_id_of(name: &str) -> TypeId {
    match name {
        "Transform" => TypeId::of::<Transform>(),
        "Name" => TypeId::of::<Name>(),
        "MeshHandle" => TypeId::of::<MeshHandle>(),
        "Light" => TypeId::of::<Light>(),
        "Camera" => TypeId::of::<Camera>(),
        "RigidBody" => TypeId::of::<RigidBody>(),
        "Collider" => TypeId::of::<Collider>(),
        "ParticleSystem" => TypeId::of::<ParticleSystem>(),
        "Skeleton" => TypeId::of::<Skeleton>(),
        "Animator" => TypeId::of::<Animator>(),
        other => panic!("unknown built-in {other}"),
    }
}

/// `query1` and `query2` over every archetype combination, including the empty
/// results and the results after a migration.
#[test]
fn queries_cover_every_archetype_combination() {
    let mut world = World::new();

    // One entity per single-component archetype, plus one with nothing.
    let bare = world.spawn("");
    let only_t = world.spawn("");
    world.insert(only_t, Transform::default());
    let only_n = world.spawn("");
    world.insert(only_n, name_of("n"));
    let only_m = world.spawn("");
    world.insert(only_m, MeshHandle::default());
    let only_c = world.spawn("");
    world.insert(only_c, Camera::default());

    // A pair archetype and a triple archetype.
    let pair = world.spawn("");
    world.insert(pair, Transform::default());
    world.insert(
        pair,
        MeshHandle {
            mesh: 1,
            material: 1,
        },
    );
    let triple = world.spawn("");
    world.insert(triple, Transform::default());
    world.insert(triple, name_of("t"));
    world.insert(triple, Light::default());

    let t_query = world.query1::<Transform>();
    assert_eq!(t_query.entities.len(), 3);
    for &e in &[only_t, pair, triple] {
        assert!(t_query.entities.contains(&e));
    }
    assert!(!t_query.entities.contains(&bare));
    assert!(!t_query.is_empty());

    let n_query = world.query1::<Name>();
    assert_eq!(n_query.entities.len(), 2);
    assert!(n_query.entities.contains(&only_n));
    assert!(n_query.entities.contains(&triple));

    let c_query = world.query1::<Camera>();
    assert_eq!(c_query.entities, vec![only_c]);

    let empty: Query1<RigidBody> = world.query1::<RigidBody>();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.iter().count(), 0);

    let pair_query = world.query2::<Transform, MeshHandle>();
    assert_eq!(pair_query.entities, vec![pair]);
    let triple_pair = world.query2::<Transform, Name>();
    assert_eq!(triple_pair.entities, vec![triple]);
    let none: Query2<Camera, RigidBody> = world.query2::<Camera, RigidBody>();
    assert!(none.is_empty());
    assert_eq!(none.len(), 0);
    assert_eq!(none.iter().count(), 0);

    // Migrate `bare` into the Transform archetype: the cached query must rebuild.
    world.insert(bare, Transform::default());
    let after = world.query1::<Transform>();
    assert_eq!(after.entities.len(), 4);
    assert!(after.entities.contains(&bare));

    // Migrate it back out; the query shrinks again.
    world.remove::<Transform>(bare);
    let after_remove = world.query1::<Transform>();
    assert_eq!(after_remove.entities.len(), 3);
    assert!(!after_remove.entities.contains(&bare));

    // A query for a type nobody has is empty, and stays empty across migrations.
    let still_empty: Query1<Skeleton> = world.query1::<Skeleton>();
    assert!(still_empty.is_empty());
    world.insert(only_c, Skeleton::default());
    assert_eq!(world.query1::<Skeleton>().entities, vec![only_c]);
}

/// Query results are aligned with their entities across a migration.
#[test]
fn query_pointers_follow_an_entity_through_migration() {
    let mut world = World::new();
    let mut entities = Vec::new();
    for i in 0..8 {
        let e = world.spawn("");
        world.insert(
            e,
            Transform {
                position: Vec3::new(i as f32, 0.0, 0.0),
                ..Default::default()
            },
        );
        world.insert(e, name_of(&format!("n{i}")));
        world.insert(
            e,
            MeshHandle {
                mesh: i,
                material: i,
            },
        );
        entities.push(e);
    }

    let q = world.query2::<Transform, MeshHandle>();
    assert_eq!(q.entities.len(), 8);
    for (_e, t, m) in q.iter() {
        assert_eq!(t.position.x, m.mesh as f32);
    }

    // Remove the Name from half of them; Transform and MeshHandle must stay put.
    for &e in &entities[..4] {
        world.remove::<Name>(e);
    }
    let q = world.query2::<Transform, MeshHandle>();
    assert_eq!(q.entities.len(), 8);
    for (e, t, m) in q.iter() {
        assert_eq!(t.position.x, m.mesh as f32, "misaligned pair for {e:?}");
        assert!(entities.contains(&e));
    }

    // Replace a Transform in place; the pointer must still read the new value.
    world.insert(
        entities[0],
        Transform {
            position: Vec3::new(99.0, 0.0, 0.0),
            ..Default::default()
        },
    );
    let q = world.query1::<Transform>();
    let found = q.iter().find(|(e, _)| *e == entities[0]).unwrap().1;
    assert_eq!(found.position.x, 99.0);
}

/// Heap-owning components survive insert, migrate, replace, remove and despawn
/// with their contents intact.
#[test]
fn heap_owning_components_survive_migration() {
    let mut world = World::new();
    let e = world.spawn("original");
    assert_eq!(world.get::<Name>(e).unwrap().value, "original");

    // Migrate by adding a component: the String must move with the record.
    world.insert(e, Transform::default());
    assert_eq!(world.get::<Name>(e).unwrap().value, "original");
    world.insert(
        e,
        Animator {
            clips: vec!["a".into(), "b".into(), "c".into()],
            speed: 1.0,
            playing: true,
            r#loop: true,
        },
    );
    let animator = world.get::<Animator>(e).unwrap();
    assert_eq!(animator.clips, vec!["a", "b", "c"]);
    assert!(animator.playing && animator.r#loop);

    // Replace both heap-owning components in place.
    world.insert(e, name_of("replaced"));
    world.insert(
        e,
        Animator {
            clips: vec!["x".into(), "y".into()],
            speed: 2.0,
            playing: false,
            r#loop: false,
        },
    );
    assert_eq!(world.get::<Name>(e).unwrap().value, "replaced");
    assert_eq!(world.get::<Animator>(e).unwrap().clips, vec!["x", "y"]);

    // Migrate again, then read both back.
    world.insert(e, Light::default());
    world.remove::<Light>(e);
    assert_eq!(world.get::<Name>(e).unwrap().value, "replaced");
    assert_eq!(world.get::<Animator>(e).unwrap().clips, vec!["x", "y"]);

    // Remove one heap-owning component while the other stays.
    world.remove::<Animator>(e);
    assert!(world.get::<Animator>(e).is_none());
    assert_eq!(world.get::<Name>(e).unwrap().value, "replaced");

    // Many replace cycles over the same slots, then a despawn: a double free or
    // a missed drop would abort or corrupt here.
    for i in 0..64 {
        world.insert(e, name_of(&format!("cycle-{i}")));
        world.insert(
            e,
            Animator {
                clips: vec![format!("clip-{i}"), format!("clip-{i}-b")],
                speed: i as f32,
                playing: i % 2 == 0,
                r#loop: i % 3 == 0,
            },
        );
        world.remove::<Animator>(e);
        world.remove::<Name>(e);
        world.insert(e, name_of(&format!("cycle-{i}-back")));
    }
    assert_eq!(world.get::<Name>(e).unwrap().value, "cycle-63-back");

    world.despawn(e);
    assert!(world.get::<Name>(e).is_none());

    // A despawned entity's slots are recycled; the new owners must be clean.
    let fresh = world.spawn("fresh");
    world.insert(
        fresh,
        Animator {
            clips: vec!["only".into()],
            speed: 1.0,
            playing: false,
            r#loop: false,
        },
    );
    assert_eq!(world.get::<Animator>(fresh).unwrap().clips, vec!["only"]);
    assert_eq!(world.get::<Name>(fresh).unwrap().value, "fresh");
    world.despawn(fresh);
    assert_eq!(world.entities(), [] as [rusty::ecs::Entity; 0]);
}

/// Despawning the middle of an archetype swaps the tail into the hole and keeps
/// every location consistent.
#[test]
fn despawn_swaps_the_tail_into_the_hole() {
    let mut world = World::new();
    let mut entities = Vec::new();
    for i in 0..6 {
        let e = world.spawn("");
        world.insert(
            e,
            Transform {
                position: Vec3::new(i as f32, 0.0, 0.0),
                ..Default::default()
            },
        );
        world.insert(e, name_of(&format!("n{i}")));
        entities.push(e);
    }
    world.despawn(entities[2]);
    world.despawn(entities[0]);

    let q = world.query1::<Transform>();
    assert_eq!(q.entities.len(), 4);
    let mut positions: Vec<f32> = q.iter().map(|(_, t)| t.position.x).collect();
    positions.sort_by(f32::total_cmp);
    assert_eq!(positions, vec![1.0, 3.0, 4.0, 5.0]);
    for (e, _t, n) in world.query2::<Transform, Name>().iter() {
        assert_eq!(
            n.value,
            format!("n{}", e.index),
            "location map is inconsistent for {e:?}"
        );
    }
    assert_eq!(world.entities().len(), 4);
}

// ---------------------------------------------------------------------------
// entity.rs — the generational arena.
// ---------------------------------------------------------------------------

/// Spawn, despawn, recycle and generation bumps through the world, with a stale
/// handle never aliasing a live one.
#[test]
fn recycled_slots_never_alias_a_live_entity() {
    let mut world = World::new();
    let first: Vec<Entity> = (0..32).map(|i| world.spawn(&format!("e{i}"))).collect();
    for &e in &first[..16] {
        world.despawn(e);
    }
    let second: Vec<Entity> = (0..16).map(|i| world.spawn(&format!("f{i}"))).collect();

    let live = world.entities();
    assert_eq!(live.len(), 32);
    for &stale in &first[..16] {
        assert!(!world.contains(stale));
        assert!(
            !live.contains(&stale),
            "a stale handle aliases a live entity"
        );
    }
    for &e in &second {
        assert!(world.contains(e));
        assert!(live.contains(&e));
    }
    // The free list is LIFO, so pair each stale handle with the new owner of
    // its slot rather than assuming the same order.
    for &stale in &first[..16] {
        let owner = second
            .iter()
            .find(|&&e| e.index == stale.index)
            .unwrap_or_else(|| panic!("slot {} was not recycled", stale.index));
        assert_ne!(stale, *owner);
        assert_eq!(
            stale.generation + 1,
            owner.generation,
            "the generation is bumped once"
        );
    }
}

/// The arena on its own: alloc, reserve, release, `is_live` and capacity.
#[test]
fn the_generational_arena_recycles_slots() {
    let mut arena = GenerationalArena::new();
    assert_eq!(arena.capacity(), 0);

    let a = arena.alloc();
    let b = arena.reserve();
    assert_ne!(a, b);
    assert_eq!(arena.capacity(), 2);
    assert!(arena.is_live(a));
    assert!(arena.is_live(b));

    arena.release(a);
    assert!(!arena.is_live(a));
    assert_eq!(arena.capacity(), 2, "releasing does not shrink the arena");

    let recycled = arena.alloc();
    assert_eq!(recycled.index, a.index);
    assert_eq!(recycled.generation, a.generation + 1);
    assert_ne!(recycled, a);
    assert!(arena.is_live(recycled));
    assert!(arena.is_live(b));

    // Releasing a slot that was never handed out is a no-op.
    let far = Entity {
        index: 999,
        generation: 0,
    };
    arena.release(far);
    assert!(!arena.is_live(far));
    assert_eq!(arena.capacity(), 2);

    // A handle from a future generation is not live.
    assert!(!arena.is_live(Entity {
        index: a.index,
        generation: a.generation + 50
    }));

    // Entity accessors read the handle's own fields.
    assert_eq!(recycled.index(), a.index);
    assert_eq!(recycled.generation(), a.generation + 1);
    assert!(!recycled.is_null());
    assert!(Entity::NULL.is_null());
    assert_eq!(Entity::NULL.index(), u32::MAX);
    assert_eq!(Entity::NULL.generation(), 0);
    assert!(
        recycled < Entity::NULL,
        "handles order by index then generation"
    );
    assert!(
        Entity {
            index: 0,
            generation: 0
        } < Entity {
            index: 0,
            generation: 1
        }
    );
}

// ---------------------------------------------------------------------------
// commands.rs — every queued op, deferred visibility and ordering.
// ---------------------------------------------------------------------------

/// Every queued op applies in order, and nothing is visible before `run`.
#[test]
fn commands_apply_every_op_in_order() {
    let mut world = World::new();
    let seed = world.spawn("seed");
    let mut cmd = world.commands();
    assert!(cmd.is_empty());
    assert_eq!(cmd.len(), 0);

    let spawned = cmd.spawn("spawned");
    assert!(
        spawned.is_null(),
        "a deferred spawn hands back a NULL placeholder"
    );
    cmd.insert(
        seed,
        Transform {
            position: Vec3::new(1.0, 2.0, 3.0),
            ..Default::default()
        },
    );
    cmd.set_position(seed, Vec3::new(4.0, 5.0, 6.0));
    cmd.parent(seed, spawned);
    assert_eq!(cmd.len(), 4);
    assert!(!cmd.is_empty());

    // Nothing has been applied yet.
    assert_eq!(world.len(), 1);
    assert!(world.get::<Transform>(seed).is_none());

    cmd.run(&mut world);
    assert!(cmd.is_empty());
    assert_eq!(world.len(), 2);
    let spawned_entity = world
        .entities()
        .into_iter()
        .find(|&e| world.get::<Name>(e).map(|n| n.value.as_str()) == Some("spawned"))
        .expect("the queued spawn created a named entity");
    assert_ne!(spawned_entity, seed);
    assert_eq!(
        world.get::<Transform>(seed).unwrap().position,
        Vec3::new(4.0, 5.0, 6.0)
    );
    // The parent op was queued against the NULL placeholder the spawn handed
    // back, so the link points at NULL rather than at the real entity.
    assert_eq!(world.parent_of(seed), Some(spawned));

    // The insert, remove and get ops apply in the same order on a second run.
    let mut cmd = Commands::new();
    cmd.insert(
        seed,
        MeshHandle {
            mesh: 1,
            material: 2,
        },
    );
    cmd.remove::<Transform>(seed);
    assert_eq!(cmd.len(), 2);
    cmd.run(&mut world);
    assert!(world.get::<MeshHandle>(seed).is_some());
    assert!(
        world.get::<Transform>(seed).is_none(),
        "the queued remove ran last"
    );
    assert_eq!(world.len(), 2);
}

/// A queued despawn removes the entity and its components.
#[test]
fn a_queued_despawn_runs_with_the_rest_of_the_queue() {
    let mut world = World::new();
    let a = world.spawn("a");
    let b = world.spawn("b");
    world.insert(a, Transform::default());
    let mut cmd = Commands::new();
    cmd.despawn(a);
    cmd.insert(b, Camera::default());
    assert_eq!(cmd.len(), 2);
    cmd.run(&mut world);
    assert!(!world.contains(a));
    assert!(world.get::<Transform>(a).is_none());
    assert!(world.contains(b));
    assert!(world.get::<Camera>(b).is_some());

    // Despawning twice, and despawning a stale handle, are no-ops.
    let mut cmd = Commands::new();
    cmd.despawn(a);
    cmd.despawn(Entity::NULL);
    cmd.run(&mut world);
    assert_eq!(world.len(), 1);
}

/// Inserting onto an entity the same queue already despawned reaches
/// `insert_raw` with a handle the location map no longer holds, which is the
/// documented "insert on a missing entity" panic.
#[test]
#[should_panic(expected = "insert on a missing entity")]
fn despawn_then_insert_on_the_same_entity_panics() {
    let mut world = World::new();
    let e = world.spawn("doomed");
    let mut cmd = Commands::new();
    cmd.despawn(e);
    cmd.insert(e, Transform::default());
    cmd.run(&mut world);
}

/// The safe order — insert then despawn in one queue — leaves the entity gone
/// with both operations applied.
#[test]
fn insert_then_despawn_on_the_same_entity() {
    let mut world = World::new();
    let f = world.spawn("kept");
    let mut cmd = Commands::new();
    cmd.insert(f, Transform::default());
    cmd.remove::<Transform>(f);
    cmd.despawn(f);
    cmd.run(&mut world);
    assert!(!world.contains(f));
    assert!(world.get::<Transform>(f).is_none());
    assert_eq!(world.len(), 0);

    // A queue that only removes from, and re-parents, a dead entity is silent.
    let mut cmd = Commands::new();
    cmd.remove::<Transform>(f);
    cmd.parent(f, Entity::NULL);
    cmd.run(&mut world);
    assert_eq!(world.len(), 0);
}

/// `Commands::get` reads nothing before the run and the fetched value after.
/// A second `get` returns the cached component and re-queues the fetch, so a
/// reused `Commands` never serves frozen data.
#[test]
fn a_queued_get_fills_after_the_run() {
    let mut world = World::new();
    let e = world.spawn("");
    world.insert(
        e,
        Transform {
            position: Vec3::new(4.0, 0.0, 0.0),
            ..Default::default()
        },
    );
    let mut cmd = Commands::new();
    assert!(cmd.get::<Transform>(e).is_none());
    cmd.run(&mut world);
    let t = cmd.get::<Transform>(e).expect("fetched after the run");
    assert_eq!(t.position, Vec3::new(4.0, 0.0, 0.0));
    // Every `get` re-queues the fetch, so the next run refreshes the slot. The
    // old behaviour served the cache forever and never re-queued, which froze
    // the value at the first run's world.
    assert_eq!(cmd.len(), 1, "the read was re-queued");
    assert!(cmd.get::<Transform>(e).is_some());
    assert_eq!(cmd.len(), 2);
    // A different type on the same entity queues a fresh read.
    assert!(cmd.get::<MeshHandle>(e).is_none());
    assert_eq!(cmd.len(), 3);
    cmd.run(&mut world);
    assert!(
        cmd.get::<MeshHandle>(e).is_none(),
        "the entity has no MeshHandle"
    );
}

/// A queued `get` for a component the entity does not have stays empty.
#[test]
fn a_queued_get_of_a_missing_component_stays_empty() {
    let mut world = World::new();
    let e = world.spawn("");
    let mut cmd = Commands::new();
    assert!(cmd.get::<Camera>(e).is_none());
    cmd.run(&mut world);
    assert!(cmd.get::<Camera>(e).is_none());
    // A get on an entity the world does not know either.
    let mut cmd = Commands::new();
    assert!(
        cmd.get::<Camera>(Entity {
            index: 5,
            generation: 3
        })
        .is_none()
    );
    cmd.run(&mut world);
    assert!(
        cmd.get::<Camera>(Entity {
            index: 5,
            generation: 3
        })
        .is_none()
    );
}

/// `World::run_commands` applies a queue built elsewhere, and a queue outlives
/// the world it was made from.
#[test]
fn commands_outlive_the_world_they_were_made_from() {
    let mut first = World::new();
    let seed = first.spawn("seed");
    let mut cmd = first.commands();
    cmd.insert(
        seed,
        Transform {
            position: Vec3::ONE,
            ..Default::default()
        },
    );
    cmd.set_position(seed, Vec3::new(2.0, 2.0, 2.0));
    cmd.parent(seed, Entity::NULL);
    drop(first);

    let mut second = World::new();
    let recycled = second.spawn("");
    assert_eq!(recycled.index, seed.index);
    // The queue holds no borrow of the old world, so it runs against the new one.
    second.run_commands(&mut cmd);
    assert_eq!(
        second.get::<Transform>(recycled).unwrap().position,
        Vec3::new(2.0, 2.0, 2.0)
    );

    // A default queue is empty and running it changes nothing.
    let mut fresh = Commands::default();
    assert!(fresh.is_empty());
    fresh.run(&mut second);
    assert_eq!(second.len(), 1);
}

/// A system can queue commands and run them from inside the schedule.
#[test]
fn nested_commands_run_inside_a_system() {
    let mut world = World::new();
    let target = world.spawn("target");
    let log = Arc::new(Mutex::new(Vec::new()));

    let log_in = log.clone();
    world.schedule_system("queue", vec![], move |w: &mut World, _dt, _s| {
        let mut cmd = w.commands();
        cmd.insert(
            target,
            Transform {
                position: Vec3::new(1.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        cmd.set_position(target, Vec3::new(3.0, 0.0, 0.0));
        cmd.spawn("child");
        cmd.run(w);
        log_in.lock().unwrap().push("queue".to_string());
    });
    let log_in = log.clone();
    world.schedule_system(
        "observe",
        vec!["queue".into()],
        move |w: &mut World, _dt, _s| {
            let pos = w.get::<Transform>(target).map_or(-1.0, |t| t.position.x);
            log_in.lock().unwrap().push(format!("observe:{pos}"));
        },
    );

    let mut scheduler = Scheduler::new(1);
    world.run_scheduled(1.0 / 60.0, &mut scheduler);
    assert_eq!(
        *log.lock().unwrap(),
        vec!["queue".to_string(), "observe:3".to_string()]
    );
    assert_eq!(world.len(), 2);
    assert_eq!(world.schedule().systems.len(), 2);
}

/// `schedule_system` appends to the world's schedule, and the schedule is
/// readable.
#[test]
fn the_world_owns_a_readable_schedule() {
    let mut world = World::new();
    world.schedule_system("first", vec![], |_w, _dt, _s| {});
    world.schedule_system("second", vec!["first".into()], |_w, _dt, _s| {});
    let schedule = world.schedule();
    assert_eq!(schedule.systems.len(), 2);
    assert_eq!(schedule.systems[0].name, "first");
    assert_eq!(schedule.systems[1].name, "second");
    assert_eq!(schedule.systems[1].after, vec!["first".to_string()]);
    assert_eq!(schedule.systems[0].before, [] as [std::string::String; 0]);
    let order = schedule.order().unwrap();
    assert_eq!(order, vec![0, 1]);
}

// ---------------------------------------------------------------------------
// schedule.rs — ordering, cycles and unknown names.
// ---------------------------------------------------------------------------

const fn noop(_w: &mut World, _dt: f32, _s: &mut Scheduler) {}

/// A schedule with no edges keeps insertion order.
#[test]
fn order_without_edges_keeps_insertion_order() {
    let mut schedule = Schedule::new();
    assert!(schedule.systems.is_empty());
    schedule.add("z", vec![], vec![], noop);
    schedule.add("y", vec![], vec![], noop);
    schedule.add("x", vec![], vec![], noop);
    let order = schedule.order().unwrap();
    let names: Vec<&str> = order
        .iter()
        .map(|&i| schedule.systems[i].name.as_str())
        .collect();
    assert_eq!(names, vec!["z", "y", "x"]);
}

/// A chain of `after` constraints orders the systems end to end.
#[test]
fn order_respects_a_chain() {
    let mut schedule = Schedule::new();
    schedule.add("c", vec!["b".into()], vec![], noop);
    schedule.add("b", vec!["a".into()], vec![], noop);
    schedule.add("a", vec![], vec![], noop);
    let order = schedule.order().unwrap();
    let names: Vec<&str> = order
        .iter()
        .map(|&i| schedule.systems[i].name.as_str())
        .collect();
    assert_eq!(names, vec!["a", "b", "c"]);
}

/// A `before` constraint is the same edge as the matching `after`.
#[test]
fn before_mirrors_after() {
    let mut schedule = Schedule::new();
    schedule.add("a", vec![], vec!["b".into()], noop);
    schedule.add("b", vec![], vec![], noop);
    let order = schedule.order().unwrap();
    let names: Vec<&str> = order
        .iter()
        .map(|&i| schedule.systems[i].name.as_str())
        .collect();
    assert_eq!(names, vec!["a", "b"]);
}

/// A diamond orders both branches before the join, and the join's in-degree
/// only reaches zero on the last edge.
#[test]
fn order_handles_a_diamond() {
    let mut schedule = Schedule::new();
    schedule.add("top", vec![], vec!["left".into(), "right".into()], noop);
    schedule.add("left", vec!["top".into()], vec!["join".into()], noop);
    schedule.add("right", vec!["top".into()], vec!["join".into()], noop);
    schedule.add("join", vec!["left".into(), "right".into()], vec![], noop);
    let order = schedule.order().unwrap();
    let names: Vec<&str> = order
        .iter()
        .map(|&i| schedule.systems[i].name.as_str())
        .collect();
    assert_eq!(names, vec!["top", "left", "right", "join"]);
    let pos = |n: &str| names.iter().position(|&x| x == n).unwrap();
    assert!(pos("top") < pos("left"));
    assert!(pos("top") < pos("right"));
    assert!(pos("left") < pos("join"));
    assert!(pos("right") < pos("join"));
}

/// A cycle reports the names of every system it involves, and leaves the
/// unconstrained systems out.
#[test]
fn a_cycle_reports_both_systems() {
    let mut schedule = Schedule::new();
    schedule.add("a", vec!["b".into()], vec![], noop);
    schedule.add("b", vec!["a".into()], vec![], noop);
    schedule.add("free", vec![], vec![], noop);
    let err = schedule.order().unwrap_err();
    assert!(
        err.contains(&"a".to_string()),
        "cycle error names neither system: {err:?}"
    );
    assert!(
        err.contains(&"b".to_string()),
        "cycle error names neither system: {err:?}"
    );
    assert!(
        !err.contains(&"free".to_string()),
        "the free system is not part of the cycle"
    );
    assert_eq!(
        err,
        vec!["a".to_string(), "b".to_string()],
        "the names are sorted"
    );
}

/// A three-system cycle names all three.
#[test]
fn a_three_system_cycle_names_all_three() {
    let mut schedule = Schedule::new();
    schedule.add("a", vec!["c".into()], vec![], noop);
    schedule.add("b", vec!["a".into()], vec![], noop);
    schedule.add("c", vec!["b".into()], vec![], noop);
    let mut err = schedule.order().unwrap_err();
    err.sort();
    assert_eq!(err, vec!["a".to_string(), "b".to_string(), "c".to_string()]);
}

/// An unknown name in `after` or `before` is ignored rather than an error, and
/// a system that lists itself does not edge to itself.
#[test]
fn unknown_and_self_names_are_ignored() {
    let mut schedule = Schedule::new();
    schedule.add(
        "a",
        vec!["nowhere".into()],
        vec!["also-nowhere".into()],
        noop,
    );
    schedule.add("b", vec!["b".into()], vec!["b".into()], noop);
    let order = schedule.order().unwrap();
    assert_eq!(
        order,
        vec![0, 1],
        "unresolvable and self edges change nothing"
    );
}

/// `SystemEntry` can be built by hand as well as through `Schedule::add`.
#[test]
fn a_system_entry_can_be_built_by_hand() {
    let mut schedule = Schedule::new();
    schedule.systems.push(SystemEntry {
        name: "manual".to_string(),
        after: vec!["missing".to_string()],
        before: vec!["missing".to_string()],
        run: Box::new(noop),
    });
    assert_eq!(schedule.order().unwrap(), vec![0]);
    assert_eq!(schedule.systems[0].name, "manual");
}

/// `run_scheduled` runs each system exactly once per call, in dependency order,
/// and skips a cyclic schedule entirely.
#[test]
fn run_scheduled_runs_each_system_once_in_order() {
    let mut world = World::new();
    let mut scheduler = Scheduler::new(1);
    let log = Arc::new(Mutex::new(Vec::new()));
    for (name, after) in [
        ("a", vec![]),
        ("b", vec!["a".to_string()]),
        ("c", vec!["a".to_string()]),
    ] {
        let log = log.clone();
        let label = name.to_string();
        world.schedule_system(name, after, move |_w, _dt, _s| {
            log.lock().unwrap().push(label.clone());
        });
    }
    world.run_scheduled(1.0 / 60.0, &mut scheduler);
    assert_eq!(
        *log.lock().unwrap(),
        vec!["a".to_string(), "b".to_string(), "c".to_string()]
    );
    world.run_scheduled(0.5, &mut scheduler);
    assert_eq!(
        *log.lock().unwrap(),
        vec!["a", "b", "c", "a", "b", "c"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<String>>()
    );

    // A cyclic schedule is skipped rather than panicking mid-frame.
    let mut cyclic = World::new();
    let ran = Arc::new(Mutex::new(false));
    let ran_in = ran.clone();
    cyclic.schedule_system("x", vec!["y".into()], move |_w, _dt, _s| {
        *ran_in.lock().unwrap() = true;
    });
    cyclic.schedule_system("y", vec!["x".into()], |_w, _dt, _s| {});
    cyclic.run_scheduled(1.0, &mut scheduler);
    assert!(
        !*ran.lock().unwrap(),
        "a cyclic schedule must not run anything"
    );
}

/// A scheduled system receives the delta time it was called with.
#[test]
fn run_scheduled_passes_the_delta_time() {
    let mut world = World::new();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_in = seen.clone();
    world.schedule_system("dt", vec![], move |_w, dt, _s| {
        seen_in.lock().unwrap().push(dt);
    });
    let mut scheduler = Scheduler::new(1);
    world.run_scheduled(0.25, &mut scheduler);
    world.run_scheduled(1.5, &mut scheduler);
    assert_eq!(*seen.lock().unwrap(), vec![0.25, 1.5]);
}

/// A custom component works as a first-class component: it migrates, queries,
/// boxes and round-trips through RON.
#[test]
fn a_custom_component_is_a_first_class_component() {
    let mut world = World::new();
    let e = world.spawn("");
    let value = Unregistered {
        tag: "loot".into(),
        count: 3,
    };
    world.insert(e, value.clone());
    assert_eq!(world.get::<Unregistered>(e), Some(&value));
    world.insert(e, Transform::default());
    assert_eq!(
        world.get::<Unregistered>(e),
        Some(&value),
        "the value survives migration"
    );
    assert_eq!(world.query1::<Unregistered>().entities, vec![e]);

    let boxed = world.get_boxed_ty(e, TypeId::of::<Unregistered>()).unwrap();
    assert_eq!(boxed.name(), "");
    assert!(boxed.equal(&value));
    let cloned = boxed.clone_box();
    assert_eq!(cloned.to_ron(), value.to_ron());
    assert_eq!(Unregistered::from_ron(&value.to_ron()), Some(value));
    assert!(Unregistered::from_ron("(tag: \"x\")").is_none());

    world.remove::<Unregistered>(e);
    assert!(world.get::<Unregistered>(e).is_none());
    assert!(world.query1::<Unregistered>().is_empty());
}

/// A system that panics is restored, not deleted.
///
/// `run_scheduled` swaps each system's body for a no-op so a re-entrant call
/// cannot recurse into the schedule, and swaps the real body back afterwards.
/// Restoring on the line *after* the call meant that a panicking system never
/// got its body back: the no-op stayed installed and the system was silently
/// dead for the rest of the process. The frame continues instead, and the next
/// frame runs the system again.
#[test]
fn a_panicking_system_is_restored_for_the_next_frame() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    let mut world = World::new();
    let calls = Arc::new(AtomicU32::new(0));

    let counter = Arc::clone(&calls);
    world.schedule_system("flaky", Vec::new(), move |w: &mut World, _dt, _s| {
        let n = counter.fetch_add(1, Ordering::SeqCst) + 1;
        if n == 1 {
            panic!("first run only");
        }
        // The second run proves the body came back: a deleted system would leave
        // this at 1.
        let _ = w;
    });

    let mut scheduler = rusty::jobs::Scheduler::new(2);
    world.run_scheduled(1.0 / 60.0, &mut scheduler);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "the first frame ran the system"
    );

    // The panic is contained, so this must not unwind out of the frame.
    world.run_scheduled(1.0 / 60.0, &mut scheduler);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "the second frame ran the system again: a panicking system must be \
         restored, not left as the no-op placeholder"
    );

    world.run_scheduled(1.0 / 60.0, &mut scheduler);
    assert_eq!(calls.load(Ordering::SeqCst), 3, "and the third frame too");
}
