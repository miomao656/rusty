//! Integration coverage for the terrain collider helper (plan §B7):
//! `Heightfield` strips go through `Engine::add_trimesh` (the `Shape::Trimesh`
//! physics seam) and catch a body dropped above the surface, while the same
//! drop with no colliders falls straight through.
//!
//! The GPU-backed tests build a real device through `Engine::new`, serialised
//! by the same local lock the other coverage files keep (the crate's own lock
//! is `#[cfg(test)]` and an integration test cannot reach it).

use rusty::engine::Engine;
use rusty::math::Vec3;
use rusty::terrain::{Heightfield, TerrainConfig};

/// Serialise GPU device creation across this test binary (lavapipe faults on
/// concurrent device creation; see `coverage_seams.rs`).
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A small real-relief heightfield: 33² samples over ±200 ups.
fn test_heightfield() -> Heightfield {
    Heightfield::new(TerrainConfig {
        seed: 7,
        grid: 33,
        extent: 200.0,
        amplitude: 80.0,
        ..Default::default()
    })
}

#[test]
fn terrain_strips_via_add_trimesh_catch_a_dropped_sphere() {
    let _gpu = gpu_lock();
    let hf = test_heightfield();
    let (drop_x, drop_y) = (30.0, -15.0);
    let drop_z = hf.height(drop_x, drop_y) + 80.0;
    let radius = 6.0f32;

    // With the terrain colliders added through the seam, the sphere lands
    // on the surface and stays there.
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    let strips = hf.collider_strips(4);
    for (verts, indices) in &strips {
        engine.add_trimesh(verts, indices);
    }
    assert_eq!(
        engine.collider_count(),
        strips.len(),
        "every strip must become one collider"
    );
    let ball = engine.add_sphere(Vec3::new(drop_x, drop_y, drop_z), radius, 1.0);
    for _ in 0..300 {
        engine.simulate(1.0 / 60.0);
    }
    let settled = engine
        .body_position(ball)
        .expect("the sphere body must survive the run");
    let surface = hf.height(settled.x, settled.y);
    assert!(
        settled.z > surface,
        "the sphere sank through the terrain: z={} surface={surface}",
        settled.z
    );
    assert!(
        (settled.z - (surface + radius)).abs() < 6.0,
        "rest z {} is not within a few ups of surface {surface} + radius {radius}",
        settled.z
    );
    assert!(
        settled.x.abs() < 200.0 && settled.y.abs() < 200.0,
        "the sphere rolled off the terrain: {settled:?}"
    );

    // Control: the identical drop with no terrain colliders falls far below
    // the surface it would have landed on.
    let mut bare = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    let free_ball = bare.add_sphere(Vec3::new(drop_x, drop_y, drop_z), radius, 1.0);
    for _ in 0..300 {
        bare.simulate(1.0 / 60.0);
    }
    let fallen = bare
        .body_position(free_ball)
        .expect("the control sphere body must survive the run");
    assert!(
        fallen.z < hf.height(drop_x, drop_y) - 100.0,
        "the no-collider control did not fall through: {fallen:?}"
    );
    assert!(
        fallen.z < settled.z - 100.0,
        "the collider run did not hold the sphere far above the free fall"
    );
}
