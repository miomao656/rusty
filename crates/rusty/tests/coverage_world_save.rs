//! Integration coverage for the ECS world snapshot seam (plan §A5 part 2):
//! `World::to_ron` / `World::from_ron` / `World::from_ron_with`,
//! `World::register_component` and `World::component_names`.
//!
//! The tests use only the public API, with the same world setup as
//! `coverage_ecs.rs`. A snapshot covers components + parent links;
//! restored entity handles are fresh, so entities are resolved again by
//! their `Name` component.

use rusty::ecs::component::{
    Camera, Component, Light, LightKind, MeshHandle, Name, RigidBody, Transform,
};
use rusty::ecs::{Entity, World, register_builtins};
use rusty::math::Vec3;
use rusty::reflect::{PropertyDesc, Registry};

/// A world with every built-in component type registered, as in
/// `coverage_ecs.rs`.
fn world_with_builtins() -> (Registry, World) {
    let mut registry = Registry::new();
    let mut world = World::new();
    register_builtins(&mut registry, &mut world);
    (registry, world)
}

/// The error of a failed snapshot load (a `World` has no `Debug`, so
/// `Result::unwrap_err` is unavailable).
fn load_err(result: Result<World, String>) -> String {
    match result {
        Ok(_) => panic!("snapshot unexpectedly loaded"),
        Err(e) => e,
    }
}

/// Find the live entity carrying `Name { value }` — how an application
/// re-resolves restored handles after a snapshot load.
fn find_by_name(world: &World, value: &str) -> Entity {
    world
        .entities()
        .into_iter()
        .find(|e| world.get::<Name>(*e).is_some_and(|n| n.value == value))
        .unwrap_or_else(|| panic!("no entity named {value}"))
}

/// The name of `entity`'s parent, when it has a live named parent.
fn parent_name(world: &World, entity: Entity) -> Option<String> {
    let parent = world.parent_of(entity)?;
    world.get::<Name>(parent).map(|n| n.value.clone())
}

/// A game component: registers under the snapshot name "Health" and
/// round-trips through its own simple `(hp: .., label: "..")` RON.
#[derive(Clone, Debug, PartialEq)]
struct Health {
    hp: i32,
    label: String,
}

impl Component for Health {
    fn to_ron(&self) -> String {
        format!("(hp: {}, label: \"{}\")", self.hp, self.label)
    }
    fn from_ron(text: &str) -> Option<Self> {
        let inner = text.trim().trim_start_matches('(').trim_end_matches(')');
        let mut hp = None;
        let mut label = None;
        for part in inner.split(',') {
            let (k, v) = part.split_once(':')?;
            match k.trim() {
                "hp" => hp = v.trim().parse().ok(),
                "label" => label = Some(v.trim().trim_matches('"').to_string()),
                _ => {}
            }
        }
        Some(Health {
            hp: hp?,
            label: label?,
        })
    }
    fn clone_box(&self) -> Box<dyn Component> {
        Box::new(self.clone())
    }
    fn equal(&self, other: &dyn Component) -> bool {
        self.to_ron() == other.to_ron()
    }
    fn properties() -> Vec<PropertyDesc> {
        vec![]
    }
    fn name(&self) -> &'static str {
        "Health"
    }
}

/// A component that keeps the trait's empty-name default: it has no
/// snapshot identity, so `to_ron` skips it and `component_names` omits it.
#[derive(Clone, Debug, PartialEq)]
struct Ghost;

impl Component for Ghost {
    fn to_ron(&self) -> String {
        "()".to_string()
    }
    fn from_ron(_text: &str) -> Option<Self> {
        Some(Ghost)
    }
    fn clone_box(&self) -> Box<dyn Component> {
        Box::new(Ghost)
    }
    fn equal(&self, _other: &dyn Component) -> bool {
        true
    }
    fn properties() -> Vec<PropertyDesc> {
        vec![]
    }
    // `name` intentionally not overridden: the trait default returns "".
}

fn hero_transform() -> Transform {
    Transform {
        position: Vec3::new(1.5, -2.0, 3.25),
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: Vec3::new(2.0, 2.0, 2.0),
    }
}

/// Built-in component rows, a blob, a bare entity and a parent chain all
/// survive a snapshot round-trip byte-identically.
#[test]
fn builtin_rows_round_trip() {
    let (_registry, mut world) = world_with_builtins();
    let root = world.spawn("root");
    world.insert(
        root,
        Transform {
            position: Vec3::new(0.5, 0.5, 0.5),
            ..Transform::default()
        },
    );
    let hero = world.spawn("hero");
    let hero_light = Light {
        kind: LightKind::Spot,
        color: [1.0, 0.5, 0.25],
        intensity: 3.0,
        radius: 42.0,
    };
    let hero_mesh = MeshHandle {
        mesh: 7,
        material: 9,
    };
    world.insert(hero, hero_transform());
    world.insert(hero, hero_light);
    world.insert(hero, hero_mesh);
    let enemy = world.spawn("enemy");
    world.insert(enemy, RigidBody::default());
    world.insert(
        enemy,
        Camera {
            fov_y: 1.0,
            near: 0.5,
            far: 100.0,
            active: true,
        },
    );
    world.insert(
        enemy,
        Transform {
            position: Vec3::new(-4.0, 8.0, 0.25),
            ..Transform::default()
        },
    );
    let blob = world.spawn("");
    let blob_transform = Transform {
        position: Vec3::new(-7.5, 0.25, 100.0),
        ..Transform::default()
    };
    world.insert(blob, blob_transform);
    let _bare = world.spawn("");
    world.set_parent(hero, root);
    world.set_parent(enemy, hero);

    let ron = world.to_ron();
    assert!(ron.contains("version: 1"), "snapshot header: {ron}");
    let restored = World::from_ron(&ron).expect("snapshot restores");
    // Byte-identical second snapshot, same entity count.
    assert_eq!(restored.to_ron(), ron);
    assert_eq!(restored.len(), world.len());

    let hero2 = find_by_name(&restored, "hero");
    assert_eq!(restored.get::<Transform>(hero2), Some(&hero_transform()));
    assert_eq!(restored.get::<Light>(hero2), Some(&hero_light));
    assert_eq!(restored.get::<MeshHandle>(hero2), Some(&hero_mesh));
    assert_eq!(restored.component_names(hero2), world.component_names(hero));

    let enemy2 = find_by_name(&restored, "enemy");
    assert_eq!(
        restored.get::<RigidBody>(enemy2).map(|c| c.to_ron()),
        world.get::<RigidBody>(enemy).map(|c| c.to_ron())
    );
    assert_eq!(restored.get::<Camera>(enemy2), world.get::<Camera>(enemy));
    assert_eq!(parent_name(&restored, enemy2).as_deref(), Some("hero"));
    assert_eq!(parent_name(&restored, hero2).as_deref(), Some("root"));

    // The nameless blob keeps its transform; the bare entity stays bare.
    let blobs: Vec<Entity> = restored
        .entities()
        .into_iter()
        .filter(|e| restored.get::<Name>(*e).is_none())
        .collect();
    assert_eq!(blobs.len(), 2);
    assert!(
        blobs
            .iter()
            .any(|e| restored.component_names(*e).is_empty())
    );
    assert!(
        blobs
            .iter()
            .any(|e| restored.get::<Transform>(*e) == Some(&blob_transform))
    );
}

/// An empty world snapshots and restores as an empty world.
#[test]
fn empty_world_round_trips() {
    let world = World::new();
    let ron = world.to_ron();
    let restored = World::from_ron(&ron).expect("empty snapshot restores");
    assert_eq!(restored.len(), 0);
    assert!(restored.is_empty());
    assert_eq!(restored.to_ron(), ron);
}

/// Parent chains survive by Name; a dangling parent (despawned) is
/// written as no parent rather than restored as a dead link.
#[test]
fn parent_chain_survives() {
    let (_registry, mut world) = world_with_builtins();
    let grandparent = world.spawn("grandparent");
    let parent = world.spawn("parent");
    let child = world.spawn("child");
    world.set_parent(parent, grandparent);
    world.set_parent(child, parent);

    let restored = World::from_ron(&world.to_ron()).expect("chain restores");
    let child2 = find_by_name(&restored, "child");
    assert_eq!(parent_name(&restored, child2).as_deref(), Some("parent"));
    let parent2 = find_by_name(&restored, "parent");
    assert_eq!(
        parent_name(&restored, parent2).as_deref(),
        Some("grandparent")
    );
    let grandparent2 = find_by_name(&restored, "grandparent");
    assert_eq!(restored.parent_of(grandparent2), None);

    // Dangling: the parent entity is gone before the snapshot.
    let (_r, mut dangling) = world_with_builtins();
    let gone = dangling.spawn("gone");
    let kid = dangling.spawn("kid");
    dangling.set_parent(kid, gone);
    dangling.despawn(gone);
    assert_eq!(dangling.parent_of(kid), Some(gone));
    let restored = World::from_ron(&dangling.to_ron()).expect("dangling restores");
    let kid2 = find_by_name(&restored, "kid");
    assert_eq!(restored.parent_of(kid2), None);
}

/// Two worlds with the same entities — spawned in different orders, with
/// components inserted in different orders — serialise identically, and
/// serialising twice is deterministic.
#[test]
fn canonical_order_is_stable() {
    fn build(reverse: bool) -> World {
        let (_registry, mut world) = world_with_builtins();
        let specs: [(&str, Vec3, u32); 3] = [
            ("alpha", Vec3::new(1.0, 0.0, 0.0), 1),
            ("beta", Vec3::new(2.0, 0.0, 0.0), 2),
            ("gamma", Vec3::new(3.0, 0.0, 0.0), 3),
        ];
        let order: Vec<usize> = if reverse {
            vec![2, 1, 0]
        } else {
            vec![0, 1, 2]
        };
        let mut by_name = Vec::new();
        for &i in &order {
            let (name, position, mesh) = specs[i];
            let e = world.spawn(name);
            by_name.push((name, e));
            let transform = Transform {
                position,
                ..Transform::default()
            };
            let mesh_handle = MeshHandle {
                mesh,
                material: mesh,
            };
            if reverse {
                world.insert(e, mesh_handle);
                world.insert(e, transform);
            } else {
                world.insert(e, transform);
                world.insert(e, mesh_handle);
            }
        }
        let alpha = by_name.iter().find(|(n, _)| *n == "alpha").unwrap().1;
        let beta = by_name.iter().find(|(n, _)| *n == "beta").unwrap().1;
        world.set_parent(beta, alpha);
        world
    }

    let a = build(false);
    let b = build(true);
    assert_eq!(a.to_ron(), b.to_ron());
    assert_eq!(a.to_ron(), a.to_ron());
}

/// Malformed RON is rejected by name; a snapshot that omits `version`
/// defaults to version 1 and loads.
#[test]
fn malformed_ron_is_rejected_and_missing_version_defaults() {
    let err = load_err(World::from_ron("this is not ron"));
    assert!(err.contains("not valid RON"), "{err}");
    let err = load_err(World::from_ron("(version: 1, entities: ["));
    assert!(err.contains("not valid RON"), "{err}");

    let text = r#"(entities: [(components: [("Name", "(value: \"solo\")")], parent: None)])"#;
    let world = World::from_ron(text).expect("missing version defaults to 1");
    assert_eq!(world.len(), 1);
    assert_eq!(find_by_name(&world, "solo").index, 0);
    let ron = world.to_ron();
    assert_eq!(World::from_ron(&ron).expect("round-trips").to_ron(), ron);
}

/// Version 0 and versions newer than supported are rejected by name.
#[test]
fn unsupported_versions_are_rejected_by_name() {
    let err = load_err(World::from_ron("(version: 999, entities: [])"));
    assert!(err.contains("999"), "{err}");
    let err = load_err(World::from_ron("(version: 0, entities: [])"));
    assert!(err.contains("version 0"), "{err}");
}

/// An unknown component name fails naming the snapshot entity index and
/// the component.
#[test]
fn unknown_component_is_rejected_naming_entity_and_component() {
    let text = concat!(
        "(version: 1, entities: [",
        "(components: [(\"Name\", \"(value: \\\"ok\\\")\")], parent: None), ",
        "(components: [(\"Nope\", \"anything\")], parent: None)",
        "])"
    );
    let err = load_err(World::from_ron(text));
    assert!(err.contains("entity 1"), "{err}");
    assert!(err.contains("Nope"), "{err}");
}

/// Component RON its parser rejects fails naming the entity and the
/// component.
#[test]
fn unparsable_component_ron_is_rejected_naming_entity_and_component() {
    let text =
        "(version: 1, entities: [(components: [(\"Transform\", \"garbage\")], parent: None)])";
    let err = load_err(World::from_ron(text));
    assert!(err.contains("entity 0"), "{err}");
    assert!(err.contains("Transform"), "{err}");
}

/// Parent indices are range- and self-checked, naming the entity index.
#[test]
fn bad_parent_indices_are_rejected() {
    let text = "(version: 1, entities: [(components: [], parent: Some(4))])";
    let err = load_err(World::from_ron(text));
    assert!(err.contains("entity 0"), "{err}");
    assert!(err.contains("out of range"), "{err}");

    let text = concat!(
        "(version: 1, entities: [",
        "(components: [], parent: None), ",
        "(components: [], parent: Some(1))",
        "])"
    );
    let err = load_err(World::from_ron(text));
    assert!(err.contains("entity 1"), "{err}");
    assert!(err.contains("itself"), "{err}");
}

/// Duplicate component entries on one entity are an error (the chosen
/// rule), naming the entity index and the component.
#[test]
fn duplicate_component_entries_are_rejected() {
    let transform = "(position: (0, 0, 0), rotation: (0, 0, 0, 1), scale: (1, 1, 1))";
    let text = format!(
        "(version: 1, entities: [(components: [(\"Transform\", \"{transform}\"), (\"Transform\", \"{transform}\")], parent: None)])"
    );
    let err = load_err(World::from_ron(&text));
    assert!(err.contains("entity 0"), "{err}");
    assert!(err.contains("duplicate"), "{err}");
    assert!(err.contains("Transform"), "{err}");
}

/// A custom component registered on both worlds round-trips; loading
/// without registering it fails naming it.
#[test]
fn custom_component_round_trips() {
    let (_registry, mut world) = world_with_builtins();
    world.register_component::<Health>("Health");
    let hero = world.spawn("hero");
    let health = Health {
        hp: 17,
        label: "boss".to_string(),
    };
    world.insert(hero, health.clone());
    world.insert(hero, hero_transform());

    let ron = world.to_ron();
    let restored = World::from_ron_with(&ron, |w| w.register_component::<Health>("Health"))
        .expect("registered custom component restores");
    let hero2 = find_by_name(&restored, "hero");
    assert_eq!(restored.get::<Health>(hero2), Some(&health));
    assert_eq!(restored.get::<Transform>(hero2), Some(&hero_transform()));
    assert_eq!(restored.to_ron(), ron);

    let err = load_err(World::from_ron(&ron));
    assert!(err.contains("entity 0"), "{err}");
    assert!(err.contains("Health"), "{err}");
}

/// `component_names` is sorted and includes custom components; a bare
/// entity, a dead entity and `Entity::NULL` all yield an empty list. An
/// unnamed component is omitted from names and from the snapshot.
#[test]
fn component_names_sorted_incl_custom_and_dead_is_empty() {
    let (_registry, mut world) = world_with_builtins();
    world.register_component::<Health>("Health");
    let hero = world.spawn("hero");
    world.insert(
        hero,
        Health {
            hp: 3,
            label: "imp".to_string(),
        },
    );
    world.insert(hero, hero_transform());
    assert_eq!(
        world.component_names(hero),
        vec!["Health", "Name", "Transform"]
    );

    // The unnamed Ghost never enters the snapshot identity.
    world.insert(hero, Ghost);
    assert_eq!(
        world.component_names(hero),
        vec!["Health", "Name", "Transform"]
    );
    let ron = world.to_ron();
    let restored = World::from_ron_with(&ron, |w| w.register_component::<Health>("Health"))
        .expect("snapshot without Ghost restores");
    let hero2 = find_by_name(&restored, "hero");
    assert_eq!(restored.get::<Ghost>(hero2), None);
    assert_eq!(restored.to_ron(), ron);

    let bare = world.spawn("");
    assert!(world.component_names(bare).is_empty());
    let dead = world.spawn("dead");
    world.despawn(dead);
    assert!(world.component_names(dead).is_empty());
    assert!(world.component_names(Entity::NULL).is_empty());
}
