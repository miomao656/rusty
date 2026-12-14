//! Physics backends: the seam that lets a different physics engine replace
//! rapier without the rest of the engine knowing.
//!
//! The engine talks to physics only through [`PhysicsBackend`]. Rapier is the
//! built-in implementation; a game can swap in another, or run two and blend,
//! by calling `Engine::physics.set_backend`.

use crate::ecs::World;
use crate::math::Vec3;

/// A collider shape, backend-agnostic.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Box {
        half: Vec3,
    },
    Sphere {
        radius: f32,
    },
    Capsule {
        half_height: f32,
        radius: f32,
    },
    Trimesh {
        vertices: Vec<[f32; 3]>,
        indices: Vec<u32>,
    },
}

/// How a body reacts to forces.
#[derive(Clone, Debug, PartialEq)]
pub enum BodyKind {
    Dynamic,
    Kinematic,
    Static,
}

/// A handle a backend gives out for a body or collider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BodyHandle(pub u32);

/// What a ray hit.
#[derive(Clone, Debug)]
pub struct RayHit {
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
    pub body: BodyHandle,
}

/// What a shape cast hit.
#[derive(Clone, Debug)]
pub struct ShapeHit {
    pub fraction: f32,
    pub normal: Vec3,
    pub body: BodyHandle,
}

/// One collision that started or stopped during the most recent step, in
/// engine handles. `started` is true when the pair began touching this step
/// and false when it separated. Order is backend-defined; consumers should
/// treat `{a, b}` as an unordered pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CollisionEvent {
    pub a: BodyHandle,
    pub b: BodyHandle,
    pub started: bool,
}

/// The contract every physics backend implements.
pub trait PhysicsBackend: Send + std::any::Any {
    /// Stable name, for logs and the editor.
    fn name(&self) -> &'static str;
    /// Gravity, Z-up, units per second squared.
    fn gravity(&self) -> Vec3;
    fn set_gravity(&mut self, gravity: Vec3);
    /// Add a static collider from a shape at a transform.
    fn add_static(&mut self, shape: Shape, center: Vec3, rotation: [f32; 4]) -> BodyHandle;
    /// Add a sensor: a collider that reports collisions without blocking
    /// them (bodies pass through). Default for backends without sensors:
    /// degrades to a solid static collider via [`PhysicsBackend::add_static`],
    /// so callers never panic and the returned handle stays valid.
    fn add_sensor(&mut self, shape: Shape, center: Vec3, rotation: [f32; 4]) -> BodyHandle {
        self.add_static(shape, center, rotation)
    }
    /// Add a dynamic or kinematic body.
    fn add_body(&mut self, shape: Shape, center: Vec3, mass: f32, kind: BodyKind) -> BodyHandle;
    /// Remove a body and its colliders.
    fn remove(&mut self, handle: BodyHandle);
    /// True when the handle is live.
    fn contains(&self, handle: BodyHandle) -> bool;
    /// Read a body's position.
    fn position(&self, handle: BodyHandle) -> Option<Vec3>;
    /// Read a body's velocity.
    fn velocity(&self, handle: BodyHandle) -> Option<Vec3>;
    /// Read a body's rotation as a w-first quaternion.
    fn rotation(&self, handle: BodyHandle) -> Option<[f32; 4]>;
    /// Write a body's transform, zeroing its velocity.
    fn set_transform(&mut self, handle: BodyHandle, position: Vec3, rotation: [f32; 4]);
    /// Change a body's kind at runtime.
    fn set_kind(&mut self, handle: BodyHandle, kind: BodyKind);
    /// Apply an impulse.
    fn apply_impulse(&mut self, handle: BodyHandle, impulse: Vec3);
    /// Apply a force at a point.
    fn apply_force(&mut self, handle: BodyHandle, force: Vec3, at: Vec3);
    /// Step the world and sync every entity that carries a rigid body.
    fn step(&mut self, dt: f32, world: &mut World);
    /// Take the collision events produced by the most recent [`PhysicsBackend::step`].
    ///
    /// Events describe only that step: each step clears the pending list, so
    /// an app that never drains loses the previous step's events (memory stays
    /// bounded). Backends without event reporting return an empty vec.
    fn drain_collision_events(&mut self) -> Vec<CollisionEvent> {
        Vec::new()
    }
    /// Ray cast against everything.
    fn ray_cast(&self, origin: Vec3, dir: Vec3, max_t: f32) -> Option<RayHit>;
    /// Shape cast, used by character controllers.
    fn shape_cast(&self, shape: &Shape, origin: Vec3, delta: Vec3, max_t: f32) -> Option<ShapeHit>;
    /// Move a capsule character along the ground, sliding and stepping.
    fn move_character(
        &mut self,
        handle: BodyHandle,
        velocity: Vec3,
        dt: f32,
        step_size: f32,
        slide: bool,
    ) -> Vec3;
    /// True when a character body is resting on something.
    fn grounded(&self, handle: BodyHandle) -> bool;
    /// Body and collider counts, for the HUD and the tests.
    fn body_count(&self) -> usize;
    fn collider_count(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.body_count() == 0
    }
    /// Bind an ECS entity to a body handle. Built-in RapierWorld uses this for
    /// its step's transform sync; other backends can ignore it (default no-op).
    fn bind(&mut self, _entity: crate::ecs::Entity, _handle: usize) {}
}

/// A backend that does nothing, used when physics is switched off and as the
/// test double.
pub struct NullPhysics {
    pub gravity: Vec3,
    pub bodies: Vec<(BodyHandle, Shape, Vec3, BodyKind)>,
    pub next: u32,
}

impl Default for NullPhysics {
    fn default() -> Self {
        Self::new()
    }
}

impl NullPhysics {
    pub fn new() -> NullPhysics {
        NullPhysics {
            gravity: Vec3::new(0.0, 0.0, -800.0),
            bodies: Vec::new(),
            next: 0,
        }
    }
}

impl PhysicsBackend for NullPhysics {
    fn name(&self) -> &'static str {
        "null"
    }
    fn gravity(&self) -> Vec3 {
        self.gravity
    }
    fn set_gravity(&mut self, gravity: Vec3) {
        self.gravity = gravity;
    }
    fn add_static(&mut self, shape: Shape, center: Vec3, _rotation: [f32; 4]) -> BodyHandle {
        let h = BodyHandle(self.next);
        self.next += 1;
        self.bodies.push((h, shape, center, BodyKind::Static));
        h
    }
    fn add_body(&mut self, shape: Shape, center: Vec3, _mass: f32, kind: BodyKind) -> BodyHandle {
        let h = BodyHandle(self.next);
        self.next += 1;
        self.bodies.push((h, shape, center, kind));
        h
    }
    fn remove(&mut self, handle: BodyHandle) {
        self.bodies.retain(|(h, _, _, _)| *h != handle);
    }
    fn contains(&self, handle: BodyHandle) -> bool {
        self.bodies.iter().any(|(h, _, _, _)| *h == handle)
    }
    fn position(&self, handle: BodyHandle) -> Option<Vec3> {
        self.bodies
            .iter()
            .find(|(h, _, _, _)| *h == handle)
            .map(|(_, _, p, _)| *p)
    }
    fn velocity(&self, _handle: BodyHandle) -> Option<Vec3> {
        Some(Vec3::ZERO)
    }
    fn rotation(&self, _handle: BodyHandle) -> Option<[f32; 4]> {
        Some([0.0, 0.0, 0.0, 1.0])
    }
    fn set_transform(&mut self, handle: BodyHandle, position: Vec3, _rotation: [f32; 4]) {
        if let Some((_, _, p, _)) = self.bodies.iter_mut().find(|(h, _, _, _)| *h == handle) {
            *p = position;
        }
    }
    fn set_kind(&mut self, handle: BodyHandle, kind: BodyKind) {
        if let Some((_, _, _, k)) = self.bodies.iter_mut().find(|(h, _, _, _)| *h == handle) {
            *k = kind;
        }
    }
    fn apply_impulse(&mut self, _handle: BodyHandle, _impulse: Vec3) {}
    fn apply_force(&mut self, _handle: BodyHandle, _force: Vec3, _at: Vec3) {}
    fn step(&mut self, _dt: f32, _world: &mut World) {}
    fn ray_cast(&self, _origin: Vec3, _dir: Vec3, _max_t: f32) -> Option<RayHit> {
        None
    }
    fn shape_cast(
        &self,
        _shape: &Shape,
        _origin: Vec3,
        _delta: Vec3,
        _max_t: f32,
    ) -> Option<ShapeHit> {
        None
    }
    fn move_character(
        &mut self,
        handle: BodyHandle,
        velocity: Vec3,
        dt: f32,
        _step_size: f32,
        _slide: bool,
    ) -> Vec3 {
        if let Some(p) = self.position(handle) {
            let next = p + velocity * dt;
            self.set_transform(handle, next, [0.0, 0.0, 0.0, 1.0]);
        }
        velocity
    }
    fn grounded(&self, _handle: BodyHandle) -> bool {
        false
    }
    fn body_count(&self) -> usize {
        self.bodies.len()
    }
    fn collider_count(&self) -> usize {
        self.bodies.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_backend_tracks_bodies() {
        let mut p = NullPhysics::new();
        assert!(p.is_empty());
        let a = p.add_static(
            Shape::Box { half: Vec3::ONE },
            Vec3::ZERO,
            [0.0, 0.0, 0.0, 1.0],
        );
        let b = p.add_body(
            Shape::Sphere { radius: 1.0 },
            Vec3::X,
            1.0,
            BodyKind::Dynamic,
        );
        assert_eq!(p.body_count(), 2);
        assert_eq!(p.collider_count(), 2);
        assert!(p.contains(a));
        assert!(p.contains(b));
        assert_eq!(p.position(b), Some(Vec3::X));
        p.set_transform(b, Vec3::Y, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(p.position(b), Some(Vec3::Y));
        p.set_kind(b, BodyKind::Kinematic);
        p.remove(b);
        assert!(!p.contains(b));
        assert_eq!(p.body_count(), 1);
    }

    #[test]
    fn null_backend_gravity_and_queries() {
        let mut p = NullPhysics::new();
        assert_eq!(p.gravity(), Vec3::new(0.0, 0.0, -800.0));
        p.set_gravity(Vec3::Z * -9.81);
        assert_eq!(p.gravity(), Vec3::new(0.0, 0.0, -9.81));
        assert!(p.ray_cast(Vec3::ZERO, Vec3::X, 10.0).is_none());
        assert!(
            p.shape_cast(&Shape::Sphere { radius: 1.0 }, Vec3::ZERO, Vec3::X, 10.0)
                .is_none()
        );
        assert!(!p.grounded(BodyHandle(0)));
        assert_eq!(p.velocity(BodyHandle(0)), Some(Vec3::ZERO));
        assert_eq!(p.rotation(BodyHandle(0)), Some([0.0, 0.0, 0.0, 1.0]));
        assert_eq!(p.name(), "null");
    }

    #[test]
    fn null_backend_moves_characters() {
        let mut p = NullPhysics::new();
        let h = p.add_body(
            Shape::Capsule {
                half_height: 18.0,
                radius: 10.0,
            },
            Vec3::ZERO,
            1.0,
            BodyKind::Kinematic,
        );
        let out = p.move_character(h, Vec3::X * 100.0, 0.5, 18.0, true);
        assert_eq!(out, Vec3::X * 100.0);
        assert_eq!(p.position(h), Some(Vec3::X * 50.0));
    }

    #[test]
    fn shapes_and_kinds_are_comparable() {
        assert_eq!(
            Shape::Box { half: Vec3::ONE },
            Shape::Box { half: Vec3::ONE }
        );
        assert_ne!(
            Shape::Box { half: Vec3::ONE },
            Shape::Sphere { radius: 1.0 }
        );
        assert_eq!(BodyKind::Dynamic, BodyKind::Dynamic);
        assert_ne!(BodyKind::Dynamic, BodyKind::Static);
        assert_eq!(BodyHandle(3), BodyHandle(3));
    }

    #[test]
    fn plane_import_is_used_by_callers() {
        // The backend trait does not need planes, but the module re-exports the
        // type so a backend can describe static geometry in terms of them.
        let p = crate::math::Plane::new(Vec3::Z, -10.0);
        assert_eq!(p.side(Vec3::new(0.0, 0.0, 12.0), 1e-4), 1);
    }

    #[test]
    fn entity_import_is_used_by_the_sync() {
        // The step signature takes a World; make sure the import resolves.
        let mut w = World::new();
        let e = w.spawn("body");
        assert!(!e.is_null());
        let mut p = NullPhysics::new();
        p.step(1.0 / 60.0, &mut w);
    }
}
