//! Integration coverage for physics collision events and sensors/triggers on
//! the physics seam (plan B3): `PhysicsBackend::drain_collision_events` /
//! `add_sensor`, the built-in `RapierWorld` event reporting, and the
//! `NullPhysics` degrade defaults.
//!
//! The tests use only the public API. Events are asserted order-agnostically:
//! `{a, b}` is an unordered pair and `started` distinguishes beginning from
//! separation.

use rusty::ecs::World as EcsWorld;
use rusty::math::Vec3;
use rusty::physics::backend::{
    BodyHandle, BodyKind, CollisionEvent, NullPhysics, PhysicsBackend, Shape,
};
use rusty::physics::rapier::RapierWorld;

/// W-first identity quaternion.
const IDENTITY: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

/// True when `event` is the started/stopped transition of the unordered pair.
fn pair(event: &CollisionEvent, a: BodyHandle, b: BodyHandle, started: bool) -> bool {
    event.started == started && ((event.a == a && event.b == b) || (event.a == b && event.b == a))
}

#[test]
fn collision_events_report_started_and_stopped_between_handles() {
    let mut world = RapierWorld::new();
    let mut ecs = EcsWorld::new();
    // Static floor whose top face is at z = 0, and a unit box dropped on it.
    let floor = world.add_box(Vec3::new(0.0, 0.0, -5.0), Vec3::new(500.0, 500.0, 5.0), 0.0);
    let body = world.add_body(Vec3::new(0.0, 0.0, 100.0), Vec3::ONE, 1.0);
    let (floor, body) = (BodyHandle(floor as u32), BodyHandle(body as u32));

    let mut seen: Vec<CollisionEvent> = Vec::new();
    for _ in 0..300 {
        world.step(1.0 / 60.0, &mut ecs);
        seen.extend(world.drain_collision_events());
        if seen.iter().any(|e| pair(e, floor, body, true)) {
            break;
        }
    }
    assert!(
        seen.iter().any(|e| pair(e, floor, body, true)),
        "no Started event for the floor/body pair: {seen:?}"
    );
    // Draining takes the events: a second drain with no step in between is empty.
    assert!(
        world.drain_collision_events().is_empty(),
        "events were not drained by the first call"
    );

    // Move the body away through the step (a hard upward impulse): the pair
    // separates during the next step and reports Stopped.
    world.apply_impulse(body.0 as usize, Vec3::Z * 10_000.0);
    let mut separated: Vec<CollisionEvent> = Vec::new();
    for _ in 0..10 {
        world.step(1.0 / 60.0, &mut ecs);
        separated.extend(world.drain_collision_events());
        if separated.iter().any(|e| pair(e, floor, body, false)) {
            break;
        }
    }
    assert!(
        separated.iter().any(|e| pair(e, floor, body, false)),
        "no Stopped event for the floor/body pair: {separated:?}"
    );
    assert!(world.drain_collision_events().is_empty());
}

#[test]
fn sensor_reports_the_passing_body_without_blocking_it() {
    // Driven through the trait object, so this also covers the
    // `PhysicsBackend` delegations on `RapierWorld`.
    let mut backend: Box<dyn PhysicsBackend> = Box::new(RapierWorld::new());
    let mut ecs = EcsWorld::new();
    let floor = backend.add_static(
        Shape::Box {
            half: Vec3::new(500.0, 500.0, 5.0),
        },
        Vec3::new(0.0, 0.0, -5.0),
        IDENTITY,
    );
    // A sensor slab spanning z = 45..55, hanging in the air above the floor.
    let sensor = backend.add_sensor(
        Shape::Box {
            half: Vec3::new(50.0, 50.0, 5.0),
        },
        Vec3::new(0.0, 0.0, 50.0),
        IDENTITY,
    );
    let body = backend.add_body(
        Shape::Box { half: Vec3::ONE },
        Vec3::new(0.0, 0.0, 100.0),
        1.0,
        BodyKind::Dynamic,
    );
    assert_ne!(sensor, body);
    assert_ne!(sensor, floor);

    let mut seen: Vec<CollisionEvent> = Vec::new();
    for _ in 0..400 {
        backend.step(1.0 / 60.0, &mut ecs);
        seen.extend(backend.drain_collision_events());
    }

    // The body passed through the sensor and settled on the floor below it:
    // a solid collider would have stopped it on top of the slab (z ≈ 56).
    let settled = backend.position(body).expect("body position");
    assert!(
        settled.z < 45.0,
        "the sensor blocked the body instead of sensing it: settled at {settled:?}"
    );
    assert!(
        seen.iter().any(|e| pair(e, sensor, body, true)),
        "no Started event for the sensor/body pair: {seen:?}"
    );
    assert!(
        seen.iter().any(|e| pair(e, sensor, body, false)),
        "no Stopped event for the sensor/body pair: {seen:?}"
    );
}

#[test]
fn no_contact_means_no_events() {
    let mut world = RapierWorld::new();
    world.set_gravity(Vec3::ZERO);
    let mut ecs = EcsWorld::new();
    let _a = world.add_body(Vec3::ZERO, Vec3::ONE, 1.0);
    let _b = world.add_body(Vec3::new(1000.0, 0.0, 0.0), Vec3::ONE, 1.0);

    for _ in 0..10 {
        world.step(1.0 / 60.0, &mut ecs);
        assert!(
            world.drain_collision_events().is_empty(),
            "far-apart bodies produced events"
        );
    }
}

#[test]
fn events_describe_only_the_latest_step() {
    let mut world = RapierWorld::new();
    world.set_gravity(Vec3::ZERO);
    let mut ecs = EcsWorld::new();
    // A body drifts at 120 ups/s (2 ups per step) into a sensor slab spanning
    // z = -10..10. It begins touching in one step; while it stays inside, the
    // following steps have no contact transition to report.
    let sensor = world.add_sensor(
        Shape::Box {
            half: Vec3::new(10.0, 10.0, 10.0),
        },
        Vec3::ZERO,
        IDENTITY,
    );
    let body = world.add_body(Vec3::new(0.0, 0.0, 20.0), Vec3::ONE, 1.0);
    let (sensor, body) = (BodyHandle(sensor as u32), BodyHandle(body as u32));
    world.apply_impulse(body.0 as usize, Vec3::Z * -120.0);

    // Step until the step that starts the contact, and drain that step.
    let mut started = false;
    for _ in 0..60 {
        world.step(1.0 / 60.0, &mut ecs);
        let events = world.drain_collision_events();
        if events.iter().any(|e| pair(e, sensor, body, true)) {
            started = true;
            break;
        }
    }
    assert!(started, "the body entering the sensor never started");
    assert!(world.drain_collision_events().is_empty());

    // The next step has no new contact transition, so it reports nothing:
    // the pending list is cleared per step, not accumulated.
    world.step(1.0 / 60.0, &mut ecs);
    assert!(
        world.drain_collision_events().is_empty(),
        "a steady overlapping pair re-reported events on the next step"
    );
}

#[test]
fn null_backend_drains_empty_and_degrades_sensors() {
    let mut backend: Box<dyn PhysicsBackend> = Box::new(NullPhysics::new());
    assert!(backend.drain_collision_events().is_empty());

    // The default `add_sensor` degrades to a solid static collider: the
    // handle is live and counted, nothing panics.
    let sensor = backend.add_sensor(Shape::Box { half: Vec3::ONE }, Vec3::ZERO, IDENTITY);
    assert!(backend.contains(sensor));
    assert_eq!(backend.body_count(), 1);
    assert_eq!(backend.collider_count(), 1);

    let mut ecs = EcsWorld::new();
    backend.step(1.0 / 60.0, &mut ecs);
    assert!(backend.drain_collision_events().is_empty());
    backend.remove(sensor);
    assert!(!backend.contains(sensor));
}

#[test]
fn sensor_accepts_every_shape_and_removes() {
    let mut world = RapierWorld::new();
    let handles = [
        world.add_sensor(
            Shape::Box { half: Vec3::ONE },
            Vec3::new(100.0, 0.0, 0.0),
            IDENTITY,
        ),
        world.add_sensor(
            Shape::Sphere { radius: 5.0 },
            Vec3::new(200.0, 0.0, 0.0),
            IDENTITY,
        ),
        world.add_sensor(
            Shape::Capsule {
                half_height: 10.0,
                radius: 5.0,
            },
            Vec3::new(300.0, 0.0, 0.0),
            IDENTITY,
        ),
        world.add_sensor(
            Shape::Trimesh {
                vertices: vec![
                    [-5.0, -5.0, 0.0],
                    [5.0, -5.0, 0.0],
                    [5.0, 5.0, 0.0],
                    [-5.0, 5.0, 0.0],
                ],
                indices: vec![0, 1, 2, 0, 2, 3],
            },
            Vec3::new(400.0, 0.0, 0.0),
            IDENTITY,
        ),
        // A degenerate mesh still gets a collider so its handle stays valid.
        world.add_sensor(
            Shape::Trimesh {
                vertices: Vec::new(),
                indices: Vec::new(),
            },
            Vec3::new(500.0, 0.0, 0.0),
            IDENTITY,
        ),
    ];
    assert_eq!(world.collider_count(), handles.len());
    for (i, a) in handles.iter().enumerate() {
        for b in handles.iter().skip(i + 1) {
            assert_ne!(a, b, "sensor handles must stay distinct");
        }
    }

    world.remove(handles[0]);
    assert_eq!(world.collider_count(), handles.len() - 1);
}

#[test]
fn default_rapier_world_is_usable_and_event_free() {
    let mut world = RapierWorld::default();
    assert!(world.is_empty());
    assert!(world.drain_collision_events().is_empty());
    let mut ecs = EcsWorld::new();
    world.step(1.0 / 60.0, &mut ecs);
    assert!(world.drain_collision_events().is_empty());
}
