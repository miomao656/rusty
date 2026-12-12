//! Integration coverage for `rusty::player`: the CPU-only first-person
//! controller driven entirely through its public API.
//!
//! The tests are grouped by the file they exercise, one test per behaviour
//! that file is contracted on: spawning and walking across a generated
//! floor, staying inside an enclosed room under scripted input, and the
//! first-person camera the controller feeds the renderer.

use rusty::input::{InputState, Key};
use rusty::math::Vec3;
use rusty::physics::rapier::RapierWorld;
use rusty::player::{PlayerConfig, PlayerController};
use rusty::rng::Rng;

const DT: f32 = 1.0 / 60.0;

/// A floor whose top face is at z = 0, spanning ±2000.
fn floor(world: &mut RapierWorld) {
    world.add_box(
        Vec3::new(0.0, 0.0, -50.0),
        Vec3::new(2000.0, 2000.0, 50.0),
        0.0,
    );
}

#[test]
fn controller_moves_a_player_across_a_generated_floor() {
    let mut world = RapierWorld::new();
    floor(&mut world);
    let mut player = PlayerController::new(
        &mut world,
        Vec3::new(0.0, 0.0, 0.0),
        PlayerConfig::default(),
    );
    let start = player.position();
    let eye_z0 = player.eye.z;
    let walk = InputState {
        down: vec![Key::W],
        ..InputState::default()
    };
    let mut grounded_throughout = true;
    for _ in 0..120 {
        player.update(&walk, &mut world, DT);
        grounded_throughout &= player.grounded;
    }
    let moved = (player.position() - start).length();
    assert!(grounded_throughout, "player left the floor");
    assert!(moved > 400.0, "only moved {moved} ups in 2 s of W held");
    assert!(
        (player.eye.z - eye_z0).abs() < 2.0,
        "eye height drifted to {}",
        player.eye.z
    );
}

#[test]
fn player_stays_inside_an_enclosed_room() {
    let mut world = RapierWorld::new();
    floor(&mut world);
    // Walls whose inner faces bound a 600 x 600 room, 200 ups tall.
    world.add_box(
        Vec3::new(310.0, 0.0, 100.0),
        Vec3::new(10.0, 320.0, 100.0),
        0.0,
    );
    world.add_box(
        Vec3::new(-310.0, 0.0, 100.0),
        Vec3::new(10.0, 320.0, 100.0),
        0.0,
    );
    world.add_box(
        Vec3::new(0.0, 310.0, 100.0),
        Vec3::new(320.0, 10.0, 100.0),
        0.0,
    );
    world.add_box(
        Vec3::new(0.0, -310.0, 100.0),
        Vec3::new(320.0, 10.0, 100.0),
        0.0,
    );
    let cfg = PlayerConfig::default();
    let mut player = PlayerController::new(&mut world, Vec3::ZERO, cfg.clone());
    // Seeded random stick input through the gamepad seam, plus an occasional
    // jump edge — reproducible, no external rand.
    let mut rng = Rng::new(42);
    for step in 0..300 {
        let mut input = InputState {
            gamepad_axes: [rng.signed(), rng.signed(), 0.0, 0.0, 0.0, 0.0],
            ..InputState::default()
        };
        if step % 50 == 0 {
            input.pressed.push(Key::Space);
        }
        player.update(&input, &mut world, DT);
        let pos = player.position();
        // The capsule radius keeps the center 16 ups off every inner face.
        let margin = cfg.hull_radius + 2.0;
        assert!(pos.x.abs() < 300.0 - margin, "x escaped the room: {pos:?}");
        assert!(pos.y.abs() < 300.0 - margin, "y escaped the room: {pos:?}");
        assert!(
            player.feet().z > -5.0,
            "sank through the floor: {:?}",
            player.feet()
        );
        assert!(pos.is_finite(), "position went non-finite: {pos:?}");
    }
}

#[test]
fn player_camera_is_a_valid_first_person_camera() {
    let mut world = RapierWorld::new();
    floor(&mut world);
    let mut player = PlayerController::new(&mut world, Vec3::ZERO, PlayerConfig::default());
    let walk = InputState {
        down: vec![Key::W],
        ..InputState::default()
    };
    for _ in 0..60 {
        player.update(&walk, &mut world, DT);
    }
    let look = InputState {
        mouse_delta: (5.0, -2.0),
        ..InputState::default()
    };
    player.update(&look, &mut world, DT);
    let camera = player.camera(16.0 / 9.0);
    // Every matrix element is finite.
    let view_proj = camera.view_proj();
    for r in 0..4 {
        for c in 0..4 {
            assert!(
                view_proj.at(r, c).is_finite(),
                "view_proj[{r}][{c}] is not finite"
            );
        }
    }
    // The camera sits at the controller's eye and looks where yaw/pitch point.
    assert!(
        (camera.eye - player.eye).length() < 1e-6,
        "camera eye {:?} is not the controller eye {:?}",
        camera.eye,
        player.eye
    );
    let want = Vec3::from_angles(player.yaw, player.pitch);
    assert!(
        (camera.dir() - want).length() < 1e-6,
        "dir {:?} does not match from_angles({},{})",
        camera.dir(),
        player.yaw,
        player.pitch
    );
    let (yaw, pitch) = camera.dir().to_angles();
    assert!(
        (yaw - player.yaw).abs() < 1e-4 && (pitch - player.pitch).abs() < 1e-4,
        "angles round-tripped to ({yaw}, {pitch}), want ({}, {})",
        player.yaw,
        player.pitch
    );
}
