//! Rapier rigid bodies, the kinematic character controller, and the ray and
//! shape casts the gameplay systems trace with.
//!
//! # Coordinate convention
//!
//! The engine is right-handed and **Z-up**: +X forward, +Y left, +Z up, yaw
//! turns about +Z. Rapier is right-handed, **Y-up and Z-forward**. Every value
//! that crosses the boundary is permuted by the same axis swap, so both frames
//! stay right-handed and the determinant of the map is +1:
//!
//! ```text
//! engine (x, y, z)  ->  rapier (x, z, -y)
//! rapier (x, y, z)  ->  engine (x, -z, y)
//! ```
//!
//! A quaternion permutes the same way: the engine rotation `[w, x, y, z]`
//! becomes the rapier rotation `[w, x, z, -y]`, because the vector part is
//! rotated by the very same linear map. Directions (velocities, forces,
//! impulses, normals) use the identical permutation — no transpose is needed
//! because the map is orthogonal.
//!
//! Yaw is the exception that proves the rule: an engine yaw about +Z is a
//! rapier rotation about +Y with the *same* sign, since engine +Y maps to
//! rapier -Z.
//!
//! Handles are engine-side indices. One [`RapierWorld::add_body`] or
//! [`RapierWorld::add_box`] call reserves one handle, and that handle addresses
//! whatever the call created: a body for the dynamic and capsule constructors,
//! a standalone collider for the static ones. [`RapierWorld::remove`] takes the
//! same handle and drops whichever half exists.
//!
//! Every collider the world creates carries `ActiveEvents::COLLISION_EVENTS`,
//! so [`RapierWorld::step`] reports started/stopped touching pairs through
//! [`RapierWorld::drain_collision_events`] (engine handles, order-agnostic).
//! [`RapierWorld::add_sensor`] builds a standalone sensor collider: events
//! fire for bodies passing through, but no contact response blocks them.
//! [`RapierWorld::add_trimesh`] builds a static trimesh collider from
//! engine-space triangles (e.g. [`crate::terrain::Heightfield`] strips);
//! a mesh rapier rejects degrades to an empty ball that blocks nothing.

use crate::ecs::{Entity, RigidBody as RigidBodyComponent, Transform};
use crate::math::Vec3;
use crate::physics::backend::{
    BodyHandle, BodyKind, CollisionEvent, PhysicsBackend, RayHit, Shape, ShapeHit,
};
use crate::physics::brush::Brush;
use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController};
use rapier3d::parry::query::ShapeCastOptions;
use rapier3d::prelude::CollisionEvent as RapierCollisionEvent;
use rapier3d::prelude::*;
use std::collections::HashMap;

/// Engine gravity in units per second squared, Z-up. The engine works at
/// roughly 100 units per metre, so Earth gravity is 981.
const DEFAULT_GRAVITY: Vec3 = Vec3::new(0.0, 0.0, -981.0);

/// The steepest surface the character controller may treat as walkable, in
/// radians. Rapier's 45-degree default stalls the character on thin geometry:
/// a capsule whose bottom cap rests one controller-offset away from a thin
/// slab's top edge (or a trimesh triangle edge) takes contact normals tilted
/// up to ~55-59 degrees off vertical — the autostep slope check then rejects
/// the step as "too steep" and the slope handler zeroes the frame's motion,
/// freezing the character partway up. 60 degrees covers that band while
/// keeping near-vertical walls (90 degrees) walls.
const MAX_SLOPE_CLIMB_ANGLE: f32 = 60.0_f32.to_radians();

/// Tolerance for "this vertex lies on this plane" when triangulating a brush.
const PLANE_EPSILON: f32 = 1e-3;

/// Engine Z-up position to rapier Y-up Z-forward position.
fn to_rapier(p: Vec3) -> Vector {
    Vector::new(p.x, p.z, -p.y)
}

/// Rapier position to engine Z-up position.
fn from_rapier(v: Vector) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}

/// Engine direction to rapier direction: the same permutation as a position
/// delta, without the translation.
fn to_rapier_dir(d: Vec3) -> Vector {
    Vector::new(d.x, d.z, -d.y)
}

/// Rapier direction to engine direction.
fn from_rapier_dir(v: Vector) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}

/// Engine quaternion `[w, x, y, z]` to a rapier quaternion.
fn to_rapier_rot(rot: [f32; 4]) -> Rotation {
    Rotation::from_xyzw(rot[1], rot[3], -rot[2], rot[0])
}

/// Rapier quaternion to an engine quaternion `[w, x, y, z]`.
fn from_rapier_rot(rot: &Rotation) -> [f32; 4] {
    let xyzw = rot.to_array();
    [xyzw[3], xyzw[0], xyzw[1], -xyzw[2]]
}

/// One engine handle: at most a body, at most a collider, plus the character
/// state the controller keeps between calls.
#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    body: Option<RigidBodyHandle>,
    collider: Option<ColliderHandle>,
    /// Half height and radius of a capsule, kept so [`RapierWorld::move_character`]
    /// can size the autostep without re-reading the collider.
    capsule: Option<(f32, f32)>,
    /// Last grounded result from [`RapierWorld::move_character`].
    grounded: bool,
}

/// The rapier simulation: gravity, bodies, colliders, and the engine-handle
/// table that maps them back to the ECS.
pub struct RapierWorld {
    world: PhysicsWorld,
    /// Gravity in engine units per second squared, Z-up.
    gravity: Vec3,
    /// Engine handle to rapier handles.
    entries: Vec<Entry>,
    /// ECS entity to engine handle, filled by [`RapierWorld::bind`] so `step`
    /// knows which Transform drives which body.
    bound: HashMap<Entity, usize>,
    /// Collision-event channel: the senders are handed (cloned) to a
    /// `ChannelEventCollector` on every step; the receiver is drained right
    /// after the step into `pending_events`. The contact-force and tear
    /// receivers are dropped at construction, so those kinds are discarded.
    collision_tx: std::sync::mpsc::Sender<RapierCollisionEvent>,
    contact_force_tx: std::sync::mpsc::Sender<rapier3d::geometry::ContactForceEvent>,
    soft_body_tear_tx: std::sync::mpsc::Sender<rapier3d::dynamics::SoftBodyTearEvent>,
    collision_rx: std::sync::mpsc::Receiver<RapierCollisionEvent>,
    /// Events from the most recent step, until drained.
    pending_events: Vec<CollisionEvent>,
}

impl Default for RapierWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl RapierWorld {
    /// An empty world with engine gravity pointing down -Z.
    pub fn new() -> RapierWorld {
        let mut world = PhysicsWorld::new();
        world.gravity = to_rapier_dir(DEFAULT_GRAVITY);
        let (collision_tx, collision_rx) = std::sync::mpsc::channel();
        let (contact_force_tx, _contact_force_rx) = std::sync::mpsc::channel();
        let (soft_body_tear_tx, _soft_body_tear_rx) = std::sync::mpsc::channel();
        // The contact-force and tear receivers drop at the end of this scope:
        // only collision events are surfaced to the engine.
        RapierWorld {
            world,
            gravity: DEFAULT_GRAVITY,
            entries: Vec::new(),
            bound: HashMap::new(),
            collision_tx,
            contact_force_tx,
            soft_body_tear_tx,
            collision_rx,
            pending_events: Vec::new(),
        }
    }

    /// Set gravity in units per second squared, Z-up.
    pub fn set_gravity(&mut self, g: Vec3) {
        self.gravity = g;
        self.world.gravity = to_rapier_dir(g);
    }

    /// Add a static convex brush from the engine's brush world, so level
    /// geometry becomes a trimesh collider.
    pub fn add_brush(&mut self, brush: &Brush) -> usize {
        let (verts, indices) = brush_trimesh(brush);
        // A degenerate brush (no usable triangle) still gets a collider so
        // the handle stays valid; an empty ball never blocks anything.
        let builder =
            ColliderBuilder::trimesh(verts, indices).unwrap_or_else(|_| ColliderBuilder::ball(0.0));
        self.insert_static_collider(builder)
    }

    /// Add a static trimesh collider from engine-space vertices and triangle
    /// indices (world positions, e.g. a [`crate::terrain::Heightfield`] strip
    /// from `collider_strips`), so arbitrary triangle soup becomes collision
    /// geometry. Positions cross the boundary through the same axis swap as
    /// every body; winding is preserved (the swap is a proper rotation).
    ///
    /// Degrade rule: a mesh rapier rejects (empty indices, no usable
    /// triangle) still gets a collider — an empty ball — so the handle stays
    /// valid and never blocks anything; nothing panics.
    pub fn add_trimesh(&mut self, vertices: &[[f32; 3]], indices: &[u32]) -> usize {
        self.insert_static_collider(trimesh_builder(vertices, indices))
    }

    /// Insert a standalone (body-less) collider with collision events,
    /// refresh the queries and return the engine handle.
    fn insert_static_collider(&mut self, builder: ColliderBuilder) -> usize {
        let collider = builder
            .active_events(ActiveEvents::COLLISION_EVENTS)
            .build();
        let handle = self.world.insert_collider(collider, None);
        self.refresh_queries();
        self.push_entry(Entry {
            collider: Some(handle),
            ..Entry::default()
        })
    }

    /// Add a static box collider. `half` is the engine-space half extent and
    /// `yaw` rotates it about the engine Z axis.
    pub fn add_box(&mut self, center: Vec3, half: Vec3, yaw: f32) -> usize {
        // Engine half extents (x, y, z) become rapier (x, z, y): rapier's Y is
        // the engine Z and rapier's Z is the negated engine Y, and a box is
        // symmetric so the sign does not matter.
        let collider = ColliderBuilder::cuboid(half.x, half.z, half.y)
            .translation(to_rapier(center))
            .rotation(Vector::Y * yaw)
            .active_events(ActiveEvents::COLLISION_EVENTS)
            .build();
        let handle = self.world.insert_collider(collider, None);
        self.refresh_queries();
        self.push_entry(Entry {
            collider: Some(handle),
            ..Entry::default()
        })
    }

    /// Add a dynamic rigid body with a box collider of the given mass.
    pub fn add_body(&mut self, center: Vec3, half: Vec3, mass: f32) -> usize {
        let body = self
            .world
            .insert_body(RigidBodyBuilder::dynamic().translation(to_rapier(center)));
        let collider = ColliderBuilder::cuboid(half.x, half.z, half.y)
            .mass(mass)
            .active_events(ActiveEvents::COLLISION_EVENTS)
            .build();
        let handle = self.world.insert_collider(collider, Some(body));
        self.refresh_queries();
        self.push_entry(Entry {
            body: Some(body),
            collider: Some(handle),
            ..Entry::default()
        })
    }

    /// Add a dynamic rigid body with a sphere collider of the given mass.
    pub fn add_sphere(&mut self, center: Vec3, radius: f32, mass: f32) -> usize {
        let body = self
            .world
            .insert_body(RigidBodyBuilder::dynamic().translation(to_rapier(center)));
        let collider = ColliderBuilder::ball(radius)
            .mass(mass)
            .active_events(ActiveEvents::COLLISION_EVENTS)
            .build();
        let handle = self.world.insert_collider(collider, Some(body));
        self.refresh_queries();
        self.push_entry(Entry {
            body: Some(body),
            collider: Some(handle),
            ..Entry::default()
        })
    }

    /// Add a capsule body, the character-controller shape. `half_height` is the
    /// half length of the cylindrical section, so the full height is
    /// `2.0 * (half_height + radius)` along the engine Z axis.
    pub fn add_capsule(&mut self, center: Vec3, half_height: f32, radius: f32, mass: f32) -> usize {
        let body = self
            .world
            .insert_body(RigidBodyBuilder::dynamic().translation(to_rapier(center)));
        // The rapier capsule runs along its Y axis, which is the engine Z axis.
        let collider = ColliderBuilder::capsule_y(half_height, radius)
            .mass(mass)
            .active_events(ActiveEvents::COLLISION_EVENTS)
            .build();
        let handle = self.world.insert_collider(collider, Some(body));
        self.refresh_queries();
        self.push_entry(Entry {
            body: Some(body),
            collider: Some(handle),
            capsule: Some((half_height, radius)),
            grounded: false,
        })
    }

    /// Add a sensor collider (no body): `sensor(true)` plus collision events,
    /// so bodies passing through report started/stopped events without being
    /// blocked. The handle has the same index semantics as [`RapierWorld::add_box`].
    pub fn add_sensor(&mut self, shape: Shape, center: Vec3, rotation: [f32; 4]) -> usize {
        let builder = match shape {
            Shape::Box { half } => ColliderBuilder::cuboid(half.x, half.z, half.y),
            Shape::Sphere { radius } => ColliderBuilder::ball(radius),
            Shape::Capsule {
                half_height,
                radius,
            } => ColliderBuilder::capsule_y(half_height, radius),
            // A degenerate mesh degrades inside `trimesh_builder` to an
            // empty ball, which never senses or blocks anything.
            Shape::Trimesh { vertices, indices } => trimesh_builder(&vertices, &indices),
        };
        // `ColliderBuilder::rotation` takes an axis-angle, not a quaternion.
        let (axis, angle) = to_rapier_rot(rotation).to_axis_angle();
        let collider = builder
            .sensor(true)
            .active_events(ActiveEvents::COLLISION_EVENTS)
            .translation(to_rapier(center))
            .rotation(axis * angle)
            .build();
        let handle = self.world.insert_collider(collider, None);
        self.refresh_queries();
        self.push_entry(Entry {
            collider: Some(handle),
            ..Entry::default()
        })
    }

    /// Associate an ECS entity with a body handle, so [`RapierWorld::step`]
    /// knows which [`Transform`] and [`RigidBodyComponent`] drive which body.
    /// Call it right after the constructor that returned `handle`.
    pub fn bind(&mut self, entity: Entity, handle: usize) {
        self.bound.insert(entity, handle);
    }

    /// Make a body kinematic so systems drive it directly.
    pub fn set_kinematic(&mut self, handle: usize, kinematic: bool) {
        let Some(body) = self.body_of(handle) else {
            return;
        };
        let kind = if kinematic {
            RigidBodyType::KinematicPositionBased
        } else {
            RigidBodyType::Dynamic
        };
        if let Some(rigid) = self.world.bodies.get_mut(body) {
            rigid.set_body_type(kind, true);
            if !kinematic {
                rigid.wake_up(true);
            }
        }
        self.refresh_queries();
    }

    /// Set a body's position and zero its velocity.
    pub fn set_transform(&mut self, handle: usize, pos: Vec3, rot: [f32; 4]) {
        let Some(body) = self.body_of(handle) else {
            return;
        };
        if let Some(rigid) = self.world.bodies.get_mut(body) {
            rigid.set_position(Pose::from_parts(to_rapier(pos), to_rapier_rot(rot)), true);
            rigid.set_linvel(Vector::ZERO, true);
            rigid.set_angvel(Vector::ZERO, true);
        }
        self.sync_body_colliders(body);
        self.refresh_queries();
    }

    /// Read a body's position.
    pub fn position(&self, handle: usize) -> Option<Vec3> {
        self.world
            .bodies
            .get(self.body_of(handle)?)
            .map(|body| from_rapier(body.translation()))
    }

    /// Read a body's velocity.
    pub fn velocity(&self, handle: usize) -> Option<Vec3> {
        self.world
            .bodies
            .get(self.body_of(handle)?)
            .map(|body| from_rapier_dir(body.linvel()))
    }

    /// Read a body's rotation as a quaternion.
    pub fn rotation(&self, handle: usize) -> Option<[f32; 4]> {
        self.world
            .bodies
            .get(self.body_of(handle)?)
            .map(|body| from_rapier_rot(body.rotation()))
    }

    /// Apply an impulse.
    pub fn apply_impulse(&mut self, handle: usize, impulse: Vec3) {
        if let Some(rigid) = self.body_mut(handle) {
            rigid.apply_impulse(to_rapier_dir(impulse), true);
        }
    }

    /// Apply a force at a point.
    pub fn apply_force(&mut self, handle: usize, force: Vec3, at: Vec3) {
        if let Some(rigid) = self.body_mut(handle) {
            rigid.add_force_at_point(to_rapier_dir(force), to_rapier(at), true);
        }
    }

    /// Remove a body or collider.
    pub fn remove(&mut self, handle: usize) {
        let Some(entry) = self.entries.get(handle).copied() else {
            return;
        };
        if let Some(body) = entry.body {
            self.world.remove_body(body);
        }
        if let Some(collider) = entry.collider {
            self.world.remove_collider(collider);
        }
        if let Some(slot) = self.entries.get_mut(handle) {
            *slot = Entry::default();
        }
        self.bound.retain(|_, bound| *bound != handle);
        self.refresh_queries();
    }

    /// Step the world by `dt`, syncing rapier's Y-up Z-forward convention with
    /// the engine's Z-up right-handed convention. Collision events from this
    /// step replace the pending list; read them with
    /// [`RapierWorld::drain_collision_events`] before the next step.
    pub fn step(&mut self, dt: f32, world: &mut crate::ecs::World) {
        if dt <= 0.0 {
            return;
        }
        self.pending_events.clear();
        self.world.integration_parameters.dt = dt;
        self.sync_kinematic_from_ecs(world);
        self.world.step_with_events(
            &(),
            &ChannelEventCollector::new(
                self.collision_tx.clone(),
                self.contact_force_tx.clone(),
                self.soft_body_tear_tx.clone(),
            ),
        );
        while let Ok(event) = self.collision_rx.try_recv() {
            let (h1, h2, started) = match event {
                RapierCollisionEvent::Started(a, b, _) => (a, b, true),
                RapierCollisionEvent::Stopped(a, b, _) => (a, b, false),
            };
            let (Some(a), Some(b)) = (
                self.engine_handle_of_collider(h1),
                self.engine_handle_of_collider(h2),
            ) else {
                continue;
            };
            self.pending_events.push(CollisionEvent {
                a: BodyHandle(a as u32),
                b: BodyHandle(b as u32),
                started,
            });
        }
        self.sync_transform_to_ecs(world);
    }

    /// Take the collision events from the most recent [`RapierWorld::step`]:
    /// started/stopped pairs in engine handles. They describe only that step —
    /// the next step clears the list, so drain after stepping (an app that
    /// never drains loses them, and memory stays bounded).
    pub fn drain_collision_events(&mut self) -> Vec<CollisionEvent> {
        std::mem::take(&mut self.pending_events)
    }

    /// Ray cast against everything; returns the hit distance, point and normal
    /// in engine coordinates, the normal pointing back out of the surface.
    pub fn ray_cast(&self, origin: Vec3, dir: Vec3, max_t: f32) -> Option<(f32, Vec3, Vec3)> {
        let ray = Ray::new(to_rapier(origin), to_rapier_dir(dir).normalize());
        let (_, hit) =
            self.world
                .cast_ray_and_get_normal(&ray, max_t, true, QueryFilter::default())?;
        let point = from_rapier(ray.origin + ray.dir * hit.time_of_impact);
        Some((hit.time_of_impact, point, from_rapier_dir(hit.normal)))
    }

    /// Shape cast, used by the character controller to find a slide.
    ///
    /// Casts `shape` from `pos` along the direction of `move_delta`, at most
    /// `max_len` units, and returns the fraction of that length at which the
    /// shape first touches something — 0 when it already overlaps, below 1 when
    /// it hits before the limit. `None` when the path is clear.
    pub fn shape_cast(
        &self,
        shape: &Collider,
        pos: Vec3,
        move_delta: Vec3,
        max_len: f32,
    ) -> Option<f32> {
        let dir = to_rapier_dir(move_delta).normalize();
        if max_len <= 0.0 || dir.length_squared() == 0.0 {
            return None;
        }
        let pose = Pose::from_parts(to_rapier(pos), shape.rotation());
        let options = ShapeCastOptions::with_max_time_of_impact(max_len);
        let (_, hit) =
            self.world
                .cast_shape(&pose, dir, shape.shape(), options, QueryFilter::default())?;
        Some((hit.time_of_impact / max_len).clamp(0.0, 1.0))
    }

    /// A character controller: move a capsule along the ground, slide along
    /// walls, step up lips, and apply gravity.
    ///
    /// `velocity` is the desired engine-space velocity, `step_size` the highest
    /// lip the capsule may step over (0 disables autostepping) and `slide`
    /// whether to slide along surfaces instead of stopping on them. Returns the
    /// velocity actually achieved, that is the displacement divided by `dt`, so
    /// a wall that ate the normal component shows up as a smaller vector.
    ///
    /// Surfaces up to [`MAX_SLOPE_CLIMB_ANGLE`] off vertical count as walkable
    /// slope; steeper faces are walls. The limit sits above rapier's 45-degree
    /// default so thin colliders do not stall the character — see the constant.
    pub fn move_character(
        &mut self,
        handle: usize,
        velocity: Vec3,
        dt: f32,
        step_size: f32,
        slide: bool,
    ) -> Vec3 {
        let Some(entry) = self.entries.get(handle).copied() else {
            return Vec3::ZERO;
        };
        let (Some(collider), Some(body)) = (entry.collider, entry.body) else {
            return Vec3::ZERO;
        };
        if dt <= 0.0 {
            return Vec3::ZERO;
        }
        let Some(shape) = self
            .world
            .colliders
            .get(collider)
            .map(|collider| collider.shared_shape().clone())
        else {
            return Vec3::ZERO;
        };
        let Some(pos) = self.world.bodies.get(body).map(|rigid| rigid.translation()) else {
            return Vec3::ZERO;
        };

        self.refresh_queries();
        let radius = entry.capsule.map_or(0.0, |(_, r)| r);
        let controller = KinematicCharacterController {
            slide,
            autostep: (step_size > 0.0).then(|| CharacterAutostep {
                max_height: CharacterLength::Absolute(step_size),
                min_width: CharacterLength::Absolute(radius.max(1.0)),
                include_dynamic_bodies: true,
            }),
            max_slope_climb_angle: MAX_SLOPE_CLIMB_ANGLE,
            ..KinematicCharacterController::default()
        };

        // Gravity is part of the desired motion: the controller resolves the
        // whole displacement, so a fall onto a floor lands instead of sinking.
        let desired = (velocity + self.gravity * dt) * dt;
        // The character's own collider must not answer its own casts, or every
        // cast reports a hit at time zero and the controller never moves.
        let queries = self
            .world
            .query_pipeline_with_filter(QueryFilter::new().exclude_rigid_body(body));
        let movement = controller.move_shape(
            dt,
            &queries,
            &*shape,
            &Pose::from_parts(pos, Rotation::IDENTITY),
            to_rapier_dir(desired),
            |_| {},
        );

        let moved = pos + movement.translation;
        if let Some(rigid) = self.world.bodies.get_mut(body) {
            rigid.set_translation(moved, true);
            rigid.set_next_kinematic_position(Pose::from_parts(moved, Rotation::IDENTITY));
        }
        self.sync_body_colliders(body);

        if let Some(slot) = self.entries.get_mut(handle) {
            slot.grounded = movement.grounded;
        }
        from_rapier_dir(movement.translation / dt)
    }

    /// True when the body is resting on something.
    pub fn grounded(&self, handle: usize) -> bool {
        self.entries.get(handle).is_some_and(|entry| entry.grounded)
    }

    /// Number of bodies and colliders.
    pub fn body_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.body.is_some())
            .count()
    }

    pub fn collider_count(&self) -> usize {
        self.world.colliders.len()
    }

    pub fn is_empty(&self) -> bool {
        self.world.bodies.len() == 0 && self.world.colliders.len() == 0
    }

    /// Push an entry and return the engine handle that addresses it.
    fn push_entry(&mut self, entry: Entry) -> usize {
        self.entries.push(entry);
        self.entries.len() - 1
    }

    /// Push a body's new pose into its colliders and mark them modified, so the
    /// broad phase picks the move up. Rapier only does this propagation inside a
    /// pipeline step, and the hand-driven refresh below reads collider flags.
    fn sync_body_colliders(&mut self, body: RigidBodyHandle) {
        let Some(rigid) = self.world.bodies.get(body) else {
            return;
        };
        let pose = *rigid.position();
        let attached: Vec<ColliderHandle> = rigid.colliders().to_vec();
        for handle in attached {
            if let Some(collider) = self.world.colliders.get_mut(handle) {
                collider.set_position(pose);
            }
        }
    }

    /// Rebuild the broad phase so scene queries see everything added, removed or
    /// moved since the last step. Rapier only does this inside a step, and the
    /// query entry points take `&self`, so every mutation pushes the change here.
    /// The narrow phase is left to the next step: queries only read the tree.
    fn refresh_queries(&mut self) {
        let mut events = Vec::new();
        let modified = self.world.colliders.take_modified();
        let removed = self.world.colliders.take_removed();
        self.world.broad_phase.update(
            &self.world.integration_parameters,
            &self.world.colliders,
            &self.world.bodies,
            &modified,
            &removed,
            &mut events,
        );
    }

    /// The rapier body behind an engine handle, if the handle holds one.
    fn body_of(&self, handle: usize) -> Option<RigidBodyHandle> {
        self.entries.get(handle).and_then(|entry| entry.body)
    }

    /// Mutable access to the rapier body behind an engine handle.
    fn body_mut(&mut self, handle: usize) -> Option<&mut rapier3d::dynamics::RigidBody> {
        let body = self.body_of(handle)?;
        self.world.bodies.get_mut(body)
    }

    /// The engine handle an ECS entity drives, if [`RapierWorld::bind`] linked it.
    fn handle_of(&self, entity: Entity) -> Option<usize> {
        self.bound.get(&entity).copied()
    }

    /// The engine handle behind a rapier collider, if an entry still holds it
    /// (a removed entry holds none, so its events are skipped).
    fn engine_handle_of_collider(&self, collider: ColliderHandle) -> Option<usize> {
        self.entries
            .iter()
            .position(|entry| entry.collider == Some(collider))
    }

    /// Push the ECS body state into rapier before stepping: the kinematic flag,
    /// the mass, the damping and the gravity scale, and for a kinematic body the
    /// Transform position and rotation it is about to be driven to.
    ///
    /// The query hands out raw pointers into archetype storage; they are only
    /// good for the duration of the query, so nothing here stores one.
    fn sync_kinematic_from_ecs(&mut self, world: &mut crate::ecs::World) {
        let query = world.query2::<RigidBodyComponent, Transform>();
        for i in 0..query.entities.len() {
            let Some(handle) = self.handle_of(query.entities[i]) else {
                continue;
            };
            let Some(rapier_body) = self.body_of(handle) else {
                continue;
            };
            let Some(rigid) = self.world.bodies.get_mut(rapier_body) else {
                continue;
            };
            // SAFETY: `a[i]` and `b[i]` point at the components of
            // `entities[i]`, which lives as long as this query.
            let body = unsafe { &*query.a[i] };
            let transform = unsafe { &*query.b[i] };

            let kind = if body.kinematic {
                RigidBodyType::KinematicPositionBased
            } else {
                RigidBodyType::Dynamic
            };
            if rigid.body_type() != kind {
                rigid.set_body_type(kind, true);
            }
            let current = rigid.mass();
            if (body.mass - current).abs() > 1.0e-4 * current.max(1.0) {
                rigid.set_additional_mass(body.mass - current, true);
            }
            rigid.set_linear_damping(body.linear_damping);
            rigid.set_angular_damping(body.angular_damping);
            rigid.set_gravity_scale(body.gravity_scale, true);

            if body.kinematic {
                let pose = Pose::from_parts(
                    to_rapier(transform.position),
                    to_rapier_rot(transform.rotation),
                );
                rigid.set_next_kinematic_position(pose);
                rigid.set_translation(pose.translation, true);
                self.sync_body_colliders(rapier_body);
            }
        }
    }

    /// Write every simulated body's rapier pose back into its Transform, leaving
    /// the scale alone.
    fn sync_transform_to_ecs(&mut self, world: &mut crate::ecs::World) {
        let mut query = world.query2::<RigidBodyComponent, Transform>();
        for i in 0..query.entities.len() {
            let Some(handle) = self.handle_of(query.entities[i]) else {
                continue;
            };
            let Some(rapier_body) = self.body_of(handle) else {
                continue;
            };
            let Some(rigid) = self.world.bodies.get(rapier_body) else {
                continue;
            };
            let position = from_rapier(rigid.translation());
            let rotation = from_rapier_rot(rigid.rotation());
            // SAFETY: `b[i]` points at the Transform of `entities[i]`, which
            // lives as long as this query.
            let transform = unsafe { &mut *query.b[i] };
            transform.position = position;
            transform.rotation = rotation;
        }
    }
}

/// A rapier trimesh builder from engine-space vertices and flat triangle
/// indices (a trailing partial triangle is dropped, as in the sensor path).
/// Triangles rapier must never see are dropped first: an index outside the
/// vertex slice, or a zero-area triangle (repeated/coincident/collinear
/// vertices — rapier would otherwise accept the last as a point contact).
/// A mesh with nothing left degrades to an empty ball, which never blocks
/// or senses anything — the caller still gets a valid collider to insert.
fn trimesh_builder(vertices: &[[f32; 3]], indices: &[u32]) -> ColliderBuilder {
    let verts: Vec<Vector> = vertices
        .iter()
        .map(|v| to_rapier(Vec3::new(v[0], v[1], v[2])))
        .collect();
    let tris: Vec<[u32; 3]> = indices
        .as_chunks::<3>()
        .0
        .iter()
        .copied()
        .filter(|t| {
            t.iter().all(|&i| (i as usize) < verts.len()) && {
                let (p0, p1, p2) = (
                    verts[t[0] as usize],
                    verts[t[1] as usize],
                    verts[t[2] as usize],
                );
                (p1 - p0).cross(p2 - p0).length_squared() > 0.0
            }
        })
        .collect();
    ColliderBuilder::trimesh(verts, tris).unwrap_or_else(|_| ColliderBuilder::ball(0.0))
}

/// Triangulate a convex brush into a trimesh: every plane contributes the
/// vertices lying on it, ordered counter-clockwise about the outward normal and
/// fanned into triangles.
fn brush_trimesh(brush: &Brush) -> (Vec<Vector>, Vec<[u32; 3]>) {
    let mut verts: Vec<Vector> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();

    for plane in &brush.planes {
        let normal = plane.normal;
        if normal.length_sq() < 1e-12 {
            continue;
        }
        let mut ring: Vec<u32> = Vec::new();
        for vertex in &brush.verts {
            if plane.signed_distance(*vertex).abs() < PLANE_EPSILON {
                let rapier = to_rapier(*vertex);
                match verts.iter().position(|v| *v == rapier) {
                    Some(at) => ring.push(at as u32),
                    None => {
                        verts.push(rapier);
                        ring.push((verts.len() - 1) as u32);
                    }
                }
            }
        }
        if ring.len() < 3 {
            continue;
        }
        // Order the ring counter-clockwise seen from outside, so the fan's
        // winding matches the outward normal.
        let basis_u = if normal.abs().x < 0.9 {
            normal.cross(Vec3::X).normalized()
        } else {
            normal.cross(Vec3::Y).normalized()
        };
        let basis_v = normal.cross(basis_u);
        let engine_of = |v: Vector| Vec3::new(v.x, -v.z, v.y);
        let mut center = Vec3::ZERO;
        for i in &ring {
            center += engine_of(verts[*i as usize]);
        }
        center = center / ring.len() as f32;
        ring.sort_by(|a, b| {
            let pa = engine_of(verts[*a as usize]) - center;
            let pb = engine_of(verts[*b as usize]) - center;
            pa.dot(basis_v)
                .atan2(pa.dot(basis_u))
                .total_cmp(&pb.dot(basis_v).atan2(pb.dot(basis_u)))
        });
        for k in 1..(ring.len() - 1) {
            indices.push([ring[0], ring[k], ring[k + 1]]);
        }
    }
    (verts, indices)
}

impl PhysicsBackend for RapierWorld {
    fn name(&self) -> &'static str {
        "rapier"
    }

    fn gravity(&self) -> Vec3 {
        self.gravity
    }

    fn set_gravity(&mut self, gravity: Vec3) {
        self.set_gravity(gravity);
    }

    fn add_static(&mut self, shape: Shape, center: Vec3, rotation: [f32; 4]) -> BodyHandle {
        match shape {
            Shape::Box { half } => {
                // Extract yaw from the rotation quaternion.
                let yaw = 2.0
                    * (rotation[0] * rotation[3] + rotation[1] * rotation[2])
                        .atan2(1.0 - 2.0 * (rotation[1] * rotation[1] + rotation[2] * rotation[2]));
                BodyHandle(self.add_box(center, half, yaw) as u32)
            }
            // Trimesh vertices are world-baked engine positions (see
            // `Engine::add_trimesh`, which dispatches with a zero centre and
            // identity rotation), so `center`/`rotation` do not apply here.
            Shape::Trimesh { vertices, indices } => {
                BodyHandle(self.add_trimesh(&vertices, &indices) as u32)
            }
            _ => panic!("RapierWorld::add_static only supports Box and Trimesh shapes"),
        }
    }

    fn add_sensor(&mut self, shape: Shape, center: Vec3, rotation: [f32; 4]) -> BodyHandle {
        BodyHandle(self.add_sensor(shape, center, rotation) as u32)
    }

    fn add_body(&mut self, shape: Shape, center: Vec3, mass: f32, kind: BodyKind) -> BodyHandle {
        match (shape, kind) {
            (Shape::Box { half }, BodyKind::Dynamic) => {
                BodyHandle(self.add_body(center, half, mass) as u32)
            }
            (Shape::Sphere { radius }, BodyKind::Dynamic) => {
                BodyHandle(self.add_sphere(center, radius, mass) as u32)
            }
            _ => panic!("RapierWorld::add_body only supports Box/Sphere with Dynamic kind"),
        }
    }

    fn remove(&mut self, handle: BodyHandle) {
        self.remove(handle.0 as usize);
    }

    fn contains(&self, handle: BodyHandle) -> bool {
        (handle.0 as usize) < self.entries.len()
    }

    fn position(&self, handle: BodyHandle) -> Option<Vec3> {
        self.position(handle.0 as usize)
    }

    fn velocity(&self, handle: BodyHandle) -> Option<Vec3> {
        self.velocity(handle.0 as usize)
    }

    fn rotation(&self, handle: BodyHandle) -> Option<[f32; 4]> {
        self.rotation(handle.0 as usize)
    }

    fn set_transform(&mut self, handle: BodyHandle, position: Vec3, rotation: [f32; 4]) {
        self.set_transform(handle.0 as usize, position, rotation);
    }

    fn set_kind(&mut self, handle: BodyHandle, kind: BodyKind) {
        let kinematic = matches!(kind, BodyKind::Kinematic);
        self.set_kinematic(handle.0 as usize, kinematic);
    }

    fn apply_impulse(&mut self, handle: BodyHandle, impulse: Vec3) {
        self.apply_impulse(handle.0 as usize, impulse);
    }

    fn apply_force(&mut self, handle: BodyHandle, force: Vec3, at: Vec3) {
        self.apply_force(handle.0 as usize, force, at);
    }

    fn step(&mut self, dt: f32, world: &mut crate::ecs::World) {
        self.step(dt, world);
    }

    fn drain_collision_events(&mut self) -> Vec<CollisionEvent> {
        self.drain_collision_events()
    }

    fn ray_cast(&self, origin: Vec3, dir: Vec3, max_t: f32) -> Option<RayHit> {
        let (distance, point, normal) = self.ray_cast(origin, dir, max_t)?;
        // RapierWorld::ray_cast doesn't return a body handle, so we return a dummy.
        // This is a limitation of the current RapierWorld API.
        Some(RayHit {
            distance,
            point,
            normal,
            body: BodyHandle(0),
        })
    }

    fn shape_cast(&self, shape: &Shape, origin: Vec3, delta: Vec3, max_t: f32) -> Option<ShapeHit> {
        // Convert Shape to rapier shape for casting.
        let fraction = match shape {
            Shape::Sphere { radius } => {
                let collider = rapier3d::prelude::ColliderBuilder::ball(*radius).build();
                self.shape_cast(&collider, origin, delta, max_t)?
            }
            _ => panic!("RapierWorld::shape_cast only supports Sphere shapes"),
        };
        // We don't have normal or body info from the current API.
        Some(ShapeHit {
            fraction,
            normal: Vec3::Z,     // Default normal
            body: BodyHandle(0), // Dummy body
        })
    }

    fn move_character(
        &mut self,
        handle: BodyHandle,
        velocity: Vec3,
        dt: f32,
        step_size: f32,
        slide: bool,
    ) -> Vec3 {
        self.move_character(handle.0 as usize, velocity, dt, step_size, slide)
    }

    fn grounded(&self, handle: BodyHandle) -> bool {
        self.grounded(handle.0 as usize)
    }

    fn body_count(&self) -> usize {
        self.body_count()
    }

    fn collider_count(&self) -> usize {
        self.collider_count()
    }

    fn bind(&mut self, entity: crate::ecs::Entity, handle: usize) {
        self.bind(entity, handle);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::TexId;
    use crate::physics::brush::{box_brush, wedge};

    /// A world with a floor whose top surface is at z = 0.
    fn floor() -> RapierWorld {
        let mut world = RapierWorld::new();
        world.add_box(Vec3::new(0.0, 0.0, -5.0), Vec3::new(500.0, 500.0, 5.0), 0.0);
        world
    }

    /// Run `steps` fixed substeps of `sub` seconds against a scratch ECS world.
    fn run(world: &mut RapierWorld, sub: f32, steps: usize) {
        let mut ecs = crate::ecs::World::new();
        run_with(world, &mut ecs, sub, steps);
    }

    /// Run `steps` fixed substeps of `sub` seconds against a given ECS world.
    fn run_with(world: &mut RapierWorld, ecs: &mut crate::ecs::World, sub: f32, steps: usize) {
        for _ in 0..steps {
            world.step(sub, ecs);
        }
    }

    #[test]
    fn coordinate_conversion_round_trips() {
        let p = Vec3::new(10.0, 20.0, 30.0);
        let rapier = to_rapier(p);
        assert_eq!((rapier.x, rapier.y, rapier.z), (10.0, 30.0, -20.0));
        assert_eq!(from_rapier(rapier), p);
        let d = Vec3::new(-1.0, 2.0, -3.0);
        assert_eq!(from_rapier_dir(to_rapier_dir(d)), d);
        // Engine +Z (up) lands on rapier +Y (up), engine +Y on rapier -Z.
        assert_eq!(to_rapier(Vec3::Z), Vector::Y);
        assert_eq!(to_rapier(Vec3::Y), -Vector::Z);
        // A quaternion permutes the same way and round trips.
        let rot = [0.5_f32, 0.5, 0.5, 0.5];
        assert_eq!(from_rapier_rot(&to_rapier_rot(rot)), rot);
        // A yaw about engine +Z is a rotation about rapier +Y with the same sign.
        let yawed = Vec3::X.rotated_around_z(std::f32::consts::FRAC_PI_2);
        let spin = Rotation::from_axis_angle(Vector::Y, std::f32::consts::FRAC_PI_2)
            * to_rapier_dir(Vec3::X);
        assert!((yawed - from_rapier_dir(spin)).length() < 1e-5);
    }

    #[test]
    fn gravity_falls_and_settles_on_the_floor() {
        let mut world = floor();
        let body = world.add_body(Vec3::new(0.0, 0.0, 100.0), Vec3::ONE, 1.0);
        // Quarter of a second in, the body is still in free fall.
        run(&mut world, 1.0 / 60.0, 15);
        let falling = world.position(body).unwrap();
        let velocity = world.velocity(body).unwrap();
        assert!(
            falling.z < 100.0,
            "dropped body did not fall: {:?}",
            falling.z
        );
        assert!(
            velocity.z < -100.0,
            "should be falling fast, got {:?}",
            velocity.z
        );

        // Three seconds in it has landed on the floor, whose top face is z = 0.
        run(&mut world, 1.0 / 60.0, 165);
        let settled = world.position(body).unwrap();
        assert!(
            settled.z > 0.5 && settled.z < 2.0,
            "settled at {:?}",
            settled.z
        );
        assert!(settled.x.abs() < 1.0 && settled.y.abs() < 1.0);
        assert!(world.velocity(body).unwrap().z.abs() < 1.0);
    }

    #[test]
    fn position_reports_engine_coordinates() {
        let mut world = RapierWorld::new();
        let body = world.add_sphere(Vec3::new(10.0, 20.0, 30.0), 1.0, 1.0);
        let p = world.position(body).unwrap();
        assert!(
            (p - Vec3::new(10.0, 20.0, 30.0)).length() < 1e-4,
            "got {:?}",
            p
        );
        let rot = world.rotation(body).unwrap();
        assert!(
            (rot[0] - 1.0).abs() < 1e-5,
            "identity rotation, got {:?}",
            rot
        );
    }

    #[test]
    fn boxes_and_brushes_create_and_drop_colliders() {
        let mut world = RapierWorld::new();
        assert_eq!(world.collider_count(), 0);
        world.add_box(Vec3::ZERO, Vec3::ONE, 0.0);
        assert_eq!(world.collider_count(), 1);
        let brush = box_brush(
            Vec3::new(-8.0, -8.0, 0.0),
            Vec3::new(8.0, 8.0, 16.0),
            TexId::ConcreteWall,
            7,
        );
        world.add_brush(&brush);
        assert_eq!(world.collider_count(), 2);
        world.add_brush(&wedge(
            Vec3::new(0.0, 0.0, 8.0),
            Vec3::new(8.0, 8.0, 8.0),
            0.0,
            Vec3::X,
            TexId::Rock,
            8,
        ));
        assert_eq!(world.collider_count(), 3);
        world.remove(1);
        world.remove(2);
        assert_eq!(world.collider_count(), 1);
    }

    #[test]
    fn ray_cast_hits_a_box_and_misses_empty_space() {
        let mut world = RapierWorld::new();
        world.add_box(Vec3::new(0.0, 0.0, 5.0), Vec3::new(2.0, 2.0, 5.0), 0.0);
        let (dist, point, normal) = world
            .ray_cast(Vec3::new(0.0, 0.0, 20.0), Vec3::new(0.0, 0.0, -1.0), 100.0)
            .expect("a box straight below");
        assert!((dist - 10.0).abs() < 1e-3, "distance {:?}", dist);
        assert!(
            (point - Vec3::new(0.0, 0.0, 10.0)).length() < 1e-3,
            "point {:?}",
            point
        );
        assert!(
            normal.dot(Vec3::Z) > 0.9,
            "normal should point back up: {:?}",
            normal
        );
        assert!(
            world
                .ray_cast(
                    Vec3::new(50.0, 50.0, 50.0),
                    Vec3::new(0.0, 0.0, -1.0),
                    100.0
                )
                .is_none()
        );
    }

    #[test]
    fn shape_cast_stops_at_a_wall_and_passes_open_space() {
        let mut world = RapierWorld::new();
        world.add_box(Vec3::new(10.0, 0.0, 0.0), Vec3::new(1.0, 10.0, 10.0), 0.0);
        let shape = ColliderBuilder::ball(1.0).build();
        let hit = world
            .shape_cast(&shape, Vec3::ZERO, Vec3::X * 100.0, 100.0)
            .expect("a wall ahead");
        assert!(hit > 0.0 && hit < 1.0, "fraction {:?}", hit);
        assert!(
            world
                .shape_cast(&shape, Vec3::new(0.0, 0.0, 60.0), Vec3::X * 100.0, 100.0)
                .is_none()
        );
    }

    #[test]
    fn character_slides_along_a_wall() {
        let mut world = RapierWorld::new();
        world.add_box(Vec3::new(0.0, 0.0, -5.0), Vec3::new(200.0, 200.0, 5.0), 0.0);
        world.add_box(Vec3::new(40.0, 0.0, 20.0), Vec3::new(1.0, 500.0, 20.0), 0.0);
        let character = world.add_capsule(Vec3::new(0.0, 0.0, 28.0), 18.0, 10.0, 1.0);
        world.set_kinematic(character, true);
        let mut pos = Vec3::new(0.0, 0.0, 28.0);
        let mut achieved = Vec3::ZERO;
        for _ in 0..60 {
            achieved = world.move_character(
                character,
                Vec3::new(300.0, 300.0, 0.0),
                1.0 / 60.0,
                0.0,
                true,
            );
            pos += achieved * (1.0 / 60.0);
        }
        // The wall face is at x = 39 and runs the whole way in +Y, so the
        // character can only slide along it.
        assert!(pos.x < 39.0, "walked through the wall: {:?}", pos);
        assert!(pos.y > 100.0, "lost the tangential slide: {:?}", pos);
        assert!(achieved.y > 100.0, "tangential velocity {:?}", achieved.y);
        assert!(
            achieved.x.abs() < achieved.y,
            "the normal component should be eaten"
        );
    }

    #[test]
    fn character_steps_up_a_lip_when_it_can() {
        let mut world = RapierWorld::new();
        world.add_box(Vec3::new(0.0, 0.0, -5.0), Vec3::new(200.0, 200.0, 5.0), 0.0);
        // A 16-unit lip: it spans x 30..50 with its top face at z = 16.
        world.add_box(Vec3::new(40.0, 0.0, 8.0), Vec3::new(10.0, 50.0, 8.0), 0.0);
        let climber = world.add_capsule(Vec3::new(0.0, 0.0, 28.0), 18.0, 10.0, 1.0);
        world.set_kinematic(climber, true);
        // Enough steps to reach the lip and get on top of it.
        for _ in 0..24 {
            world.move_character(climber, Vec3::new(300.0, 0.0, 0.0), 1.0 / 60.0, 18.0, true);
        }
        let climbed = world.position(climber).unwrap();
        // On top of the lip the capsule centre sits 28 units above its top face.
        assert!(
            climbed.z > 40.0,
            "did not step up the 16-unit lip: {:?}",
            climbed
        );

        let blocker = world.add_capsule(Vec3::new(0.0, 0.0, 28.0), 18.0, 10.0, 1.0);
        world.set_kinematic(blocker, true);
        for _ in 0..120 {
            world.move_character(blocker, Vec3::new(300.0, 0.0, 0.0), 1.0 / 60.0, 10.0, true);
        }
        let blocked = world.position(blocker).unwrap();
        // Still on the floor, pressed against the lip's x = 30 face.
        assert!(
            blocked.z < 30.0,
            "stepped up with too small a step: {:?}",
            blocked
        );
        assert!(blocked.x < 30.0, "walked into the lip: {:?}", blocked);
    }

    #[test]
    fn grounded_tracks_the_floor() {
        let mut world = RapierWorld::new();
        world.add_box(Vec3::new(0.0, 0.0, -5.0), Vec3::new(200.0, 200.0, 5.0), 0.0);
        let character = world.add_capsule(Vec3::new(0.0, 0.0, 60.0), 18.0, 10.0, 1.0);
        world.set_kinematic(character, true);
        assert!(
            !world.grounded(character),
            "an airborne character reads grounded"
        );
        for _ in 0..120 {
            world.move_character(character, Vec3::ZERO, 1.0 / 60.0, 18.0, true);
        }
        assert!(
            world.grounded(character),
            "a settled character is not grounded"
        );
        world.move_character(character, Vec3::Z * 400.0, 1.0 / 60.0, 18.0, true);
        assert!(
            !world.grounded(character),
            "a launched character is still grounded"
        );
    }

    #[test]
    fn impulse_changes_velocity_by_impulse_over_mass() {
        let mut world = RapierWorld::new();
        let body = world.add_sphere(Vec3::ZERO, 1.0, 4.0);
        world.set_gravity(Vec3::ZERO);
        world.apply_impulse(body, Vec3::new(8.0, 0.0, 0.0));
        let v = world.velocity(body).unwrap();
        assert!(
            (v - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-4,
            "velocity {:?}",
            v
        );
    }

    #[test]
    fn kinematic_bodies_ignore_gravity_and_take_transforms() {
        let mut world = floor();
        let body = world.add_body(Vec3::new(0.0, 0.0, 50.0), Vec3::ONE, 2.0);
        world.set_kinematic(body, true);
        run(&mut world, 1.0 / 60.0, 120);
        let held = world.position(body).unwrap();
        assert!(
            (held.z - 50.0).abs() < 1e-3,
            "kinematic body fell to {:?}",
            held.z
        );
        world.set_transform(body, Vec3::new(3.0, -4.0, 12.0), [1.0, 0.0, 0.0, 0.0]);
        let moved = world.position(body).unwrap();
        assert!(
            (moved - Vec3::new(3.0, -4.0, 12.0)).length() < 1e-4,
            "got {:?}",
            moved
        );
        assert_eq!(world.velocity(body).unwrap(), Vec3::ZERO);
    }

    #[test]
    fn counts_and_emptiness_track_the_adds() {
        let mut world = RapierWorld::new();
        assert!(world.is_empty());
        assert_eq!(world.body_count(), 0);
        assert_eq!(world.collider_count(), 0);
        world.add_box(Vec3::ZERO, Vec3::ONE, 0.0);
        assert!(!world.is_empty());
        let sphere = world.add_sphere(Vec3::new(0.0, 0.0, 10.0), 1.0, 1.0);
        let capsule = world.add_capsule(Vec3::new(0.0, 0.0, 40.0), 18.0, 10.0, 1.0);
        assert_eq!(world.body_count(), 2);
        assert_eq!(world.collider_count(), 3);
        assert!(world.position(sphere).is_some());
        assert!(world.position(capsule).is_some());
        world.remove(sphere);
        assert_eq!(world.body_count(), 1);
        assert_eq!(world.collider_count(), 2);
    }

    #[test]
    fn step_writes_the_rapier_pose_back_into_the_transform() {
        let mut world = floor();
        let body = world.add_body(Vec3::new(0.0, 0.0, 40.0), Vec3::ONE, 2.0);
        let mut ecs = crate::ecs::World::new();
        let entity = ecs.spawn("body");
        ecs.insert(
            entity,
            Transform {
                position: Vec3::new(0.0, 0.0, 40.0),
                rotation: [1.0, 0.0, 0.0, 0.0],
                scale: Vec3::ONE,
            },
        );
        ecs.insert(
            entity,
            RigidBodyComponent {
                mass: 2.0,
                linear_damping: 0.0,
                angular_damping: 0.0,
                gravity_scale: 1.0,
                kinematic: false,
            },
        );
        world.bind(entity, body);
        run_with(&mut world, &mut ecs, 1.0 / 60.0, 30);
        let transform = *ecs
            .get::<Transform>(entity)
            .expect("the Transform survived");
        assert!(
            transform.position.z < 40.0,
            "the Transform was not written back: {:?}",
            transform.position
        );
        assert!(
            (transform.position - world.position(body).expect("the body survived")).length() < 1e-4,
            "Transform {:?} disagrees with rapier {:?}",
            transform.position,
            world.position(body)
        );
    }

    #[test]
    fn step_drives_a_kinematic_body_from_its_transform() {
        let mut world = floor();
        let body = world.add_body(Vec3::ZERO, Vec3::ONE, 1.0);
        let mut ecs = crate::ecs::World::new();
        let entity = ecs.spawn("body");
        ecs.insert(
            entity,
            Transform {
                position: Vec3::new(5.0, -6.0, 12.0),
                rotation: [1.0, 0.0, 0.0, 0.0],
                scale: Vec3::ONE,
            },
        );
        ecs.insert(
            entity,
            RigidBodyComponent {
                mass: 1.0,
                linear_damping: 0.0,
                angular_damping: 0.0,
                gravity_scale: 1.0,
                kinematic: true,
            },
        );
        world.bind(entity, body);
        run_with(&mut world, &mut ecs, 1.0 / 60.0, 10);
        let held = world.position(body).expect("the body survived");
        assert!(
            (held - Vec3::new(5.0, -6.0, 12.0)).length() < 1e-3,
            "kinematic body drifted to {:?}",
            held
        );
    }

    #[test]
    fn brush_trimesh_covers_every_face() {
        let brush = box_brush(
            Vec3::new(-4.0, -4.0, 0.0),
            Vec3::new(4.0, 4.0, 8.0),
            TexId::ConcreteFloor,
            3,
        );
        let (verts, indices) = brush_trimesh(&brush);
        assert_eq!(verts.len(), 8);
        // Six quad faces, two triangles each.
        assert_eq!(indices.len(), 12);
        assert!(indices.iter().all(|t| t.iter().all(|i| *i < 8)));
    }

    /// A flat quad floor at z = 0 spanning ±50 ups, wound CCW from above.
    fn quad_floor() -> (Vec<[f32; 3]>, Vec<u32>) {
        (
            vec![
                [-50.0, -50.0, 0.0],
                [50.0, -50.0, 0.0],
                [50.0, 50.0, 0.0],
                [-50.0, 50.0, 0.0],
            ],
            vec![0, 1, 2, 0, 2, 3],
        )
    }

    #[test]
    fn add_trimesh_creates_a_collider_and_lands_a_falling_sphere() {
        let mut world = RapierWorld::new();
        let (verts, indices) = quad_floor();
        let handle = world.add_trimesh(&verts, &indices);
        assert_eq!(world.collider_count(), 1);
        // A standalone collider is not a body.
        assert_eq!(world.body_count(), 0);
        assert!(world.position(handle).is_none());

        let ball = world.add_sphere(Vec3::new(0.0, 0.0, 60.0), 5.0, 1.0);
        run(&mut world, 1.0 / 60.0, 240);
        let settled = world.position(ball).unwrap();
        // The quad's top surface is z = 0, so the r=5 sphere centres at z=5.
        assert!(
            (settled.z - 5.0).abs() < 1.0,
            "sphere did not land on the trimesh: {:?}",
            settled
        );
        assert!(world.velocity(ball).unwrap().length() < 1.0);
    }

    #[test]
    fn add_static_trimesh_returns_a_working_handle() {
        let (verts, indices) = quad_floor();
        let mut world = RapierWorld::new();
        let handle = world.add_static(
            Shape::Trimesh {
                vertices: verts,
                indices,
            },
            Vec3::ZERO,
            [1.0, 0.0, 0.0, 0.0],
        );
        assert_eq!(world.collider_count(), 1);
        assert_eq!(world.body_count(), 0);
        assert_eq!(
            world.position(handle.0 as usize),
            None,
            "a collider-only handle must not report a body position"
        );
        // The handle is live enough to remove through the seam.
        world.remove(handle.0 as usize);
        assert_eq!(world.collider_count(), 0);
    }

    #[test]
    fn degenerate_trimesh_degrades_to_a_valid_nonblocking_handle() {
        let mut world = RapierWorld::new();
        // Empty indices.
        let empty = world.add_trimesh(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], &[]);
        // A zero-area triangle (all three vertices at one point).
        let zero = world.add_trimesh(
            &[[0.0, 0.0, 10.0], [0.0, 0.0, 10.0], [0.0, 0.0, 10.0]],
            &[0, 1, 2],
        );
        assert_eq!(
            world.collider_count(),
            2,
            "both degenerate meshes got colliders"
        );
        assert_ne!(empty, zero);

        // Neither blocks: a sphere dropped beside the degenerate points
        // (offset so the empty-ball fallback point at the origin is not
        // itself the obstacle) falls straight past where the facets sat.
        let ball = world.add_sphere(Vec3::new(25.0, 0.0, 40.0), 5.0, 1.0);
        run(&mut world, 1.0 / 60.0, 120);
        let fallen = world.position(ball).unwrap();
        assert!(
            fallen.z < 0.0,
            "a degenerate trimesh blocked the falling sphere: {:?}",
            fallen
        );
    }

    #[test]
    fn trimesh_builder_drops_a_trailing_partial_triangle() {
        // The flat index list's trailing remainder is ignored (the sensor
        // path's `as_chunks` contract), and the remaining quad still builds.
        let (verts, mut indices) = quad_floor();
        indices.push(2);
        let mut world = RapierWorld::new();
        world.add_trimesh(&verts, &indices);
        let ball = world.add_sphere(Vec3::new(0.0, 0.0, 40.0), 5.0, 1.0);
        run(&mut world, 1.0 / 60.0, 180);
        let settled = world.position(ball).unwrap();
        assert!(
            (settled.z - 5.0).abs() < 1.0,
            "sphere did not land on the quad: {:?}",
            settled
        );
    }
}
