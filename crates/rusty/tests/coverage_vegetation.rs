//! Integration coverage for `rusty::vegetation` and the flag-gated wind
//! sway in the scene shader: plan determinism, the terrain scatter rules on
//! a real heightfield, and the wind control pair — flag off is byte-identical
//! (deterministic, and a zero-amplitude flag-on adds nothing), flag on moves
//! pixels.
//!
//! Same ground rules as the other coverage files: the public API only, a
//! real wgpu device behind the local GPU lock, pixels read back to prove the
//! draws landed.

use rusty::asset::texture::TexId;
use rusty::math::{Mat4, Vec2, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::renderer::{Draw, Material, Renderer, SceneView};
use rusty::terrain::{Heightfield, TerrainConfig};
use rusty::vegetation::{LakeExclusion, VegetationConfig, VegetationPlan};

/// Serialise GPU device creation across this test binary (the crate's own
/// lock is `#[cfg(test)]`, so an integration test keeps its own).
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A heightfield with a lake basin: flatten 1.0 makes the plaza a disk at
/// sea level, so `water_line` 45.0 has real terrain below and above it.
fn test_heightfield() -> Heightfield {
    Heightfield::new(TerrainConfig {
        seed: 11,
        extent: 800.0,
        grid: 129,
        amplitude: 300.0,
        flatten: 1.0,
        ..Default::default()
    })
}

fn test_config() -> VegetationConfig {
    VegetationConfig {
        seed: 7,
        water_line: 45.0,
        plaza_clear: 150.0,
        lake: Some(LakeExclusion {
            center: Vec2::ZERO,
            half: Vec2::new(250.0, 250.0),
            margin: 40.0,
        }),
        limit: 750.0,
        ..Default::default()
    }
}

/// The plan is pure: two generations of one seed are bit-equal, a different
/// seed scatters differently.
#[test]
fn vegetation_plan_is_deterministic() {
    let hf = test_heightfield();
    let cfg = test_config();
    let a = VegetationPlan::generate(&hf, &cfg);
    let b = VegetationPlan::generate(&hf, &cfg);
    assert_eq!(a.trees, b.trees, "tree lists differ for one seed");
    assert_eq!(a.grass, b.grass, "grass lists differ for one seed");
    assert_eq!(a.rocks, b.rocks, "rock lists differ for one seed");
    let mut other = cfg.clone();
    other.seed = 8;
    let c = VegetationPlan::generate(&hf, &other);
    assert_ne!(
        (a.trees.as_slice(), a.grass.as_slice(), a.rocks.as_slice()),
        (c.trees.as_slice(), c.grass.as_slice(), c.rocks.as_slice()),
        "a different seed reused the scatter"
    );
    // Meshes bake from the plan: two builds are bit-equal too.
    let m1 = a.build_meshes();
    let m2 = a.build_meshes();
    assert_eq!(m1.trees.vertices, m2.trees.vertices);
    assert_eq!(m1.grass.vertices, m2.grass.vertices);
    assert_eq!(m1.rocks.vertices, m2.rocks.vertices);
}

/// Every instance obeys its kind's rule on a real heightfield: trees above
/// the water line and under the slope threshold, grass on gentle ground,
/// rocks above the water line, all clear of the exclusions, and the counts
/// never exceed their targets.
#[test]
fn vegetation_scatter_respects_terrain_rules() {
    let hf = test_heightfield();
    let cfg = test_config();
    let plan = VegetationPlan::generate(&hf, &cfg);
    assert!(
        !plan.trees.is_empty() && plan.trees.len() <= cfg.trees,
        "tree count {}: target {}",
        plan.trees.len(),
        cfg.trees
    );
    assert!(!plan.grass.is_empty() && plan.grass.len() <= cfg.grass);
    assert!(!plan.rocks.is_empty() && plan.rocks.len() <= cfg.rocks);
    let in_exclusion = |x: f32, y: f32| {
        (x * x + y * y).sqrt() < cfg.plaza_clear
            || ((x - cfg.lake.as_ref().unwrap().center.x).abs()
                < cfg.lake.as_ref().unwrap().half.x + cfg.lake.as_ref().unwrap().margin
                && (y - cfg.lake.as_ref().unwrap().center.y).abs()
                    < cfg.lake.as_ref().unwrap().half.y + cfg.lake.as_ref().unwrap().margin)
    };
    for inst in &plan.trees {
        let h = hf.height(inst.pos.x, inst.pos.y);
        assert!((inst.pos.z - h).abs() < 1e-3, "tree off the surface");
        assert!(
            h > cfg.water_line,
            "tree below the water line at {:?}",
            inst.pos
        );
        assert!(
            hf.slope(inst.pos.x, inst.pos.y) < cfg.tree_slope_max,
            "tree on slope > {} at {:?}",
            cfg.tree_slope_max,
            inst.pos
        );
        assert!(
            !in_exclusion(inst.pos.x, inst.pos.y),
            "tree inside an exclusion"
        );
    }
    for inst in &plan.grass {
        let h = hf.height(inst.pos.x, inst.pos.y);
        assert!(h > cfg.water_line, "grass below the water line");
        assert!(
            hf.slope(inst.pos.x, inst.pos.y) < cfg.grass_slope_max,
            "grass on steep slope at {:?}",
            inst.pos
        );
        assert!(
            !in_exclusion(inst.pos.x, inst.pos.y),
            "grass inside an exclusion"
        );
    }
    for inst in &plan.rocks {
        let h = hf.height(inst.pos.x, inst.pos.y);
        assert!(h > cfg.water_line, "rock below the water line");
        assert!(
            !in_exclusion(inst.pos.x, inst.pos.y),
            "rock inside an exclusion"
        );
    }
}

// ---- the wind control pair -------------------------------------------------

/// An offscreen renderer at `width` x `height` with the offscreen target
/// created (the `coverage_offscreen.rs` pattern).
fn offscreen_renderer(width: u32, height: u32) -> Renderer {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, width, height);
    let mut renderer = Renderer::new(gpu, 64);
    renderer.ensure_offscreen();
    renderer
}

/// A tall box the size of a tree trunk — the sway subject — and a scene view
/// at `time` drawing it with `material`.
fn sway_scene(renderer: &mut Renderer, w: u32, h: u32, material: u32, time: f32) -> SceneView {
    let mut mb = rusty::render::mesh::MeshBuilder::new();
    mb.box_at(Vec3::ZERO, Vec3::new(10.0, 10.0, 120.0));
    let mesh = renderer.add_mesh(rusty::render::mesh::GpuMesh::new(&renderer.gpu.device, &mb));
    let eye = Vec3::new(260.0, 0.0, 120.0);
    let (yaw, pitch) = (Vec3::ZERO - eye).normalized().to_angles();
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(
        &mut world,
        &scene,
        &Camera::new(eye, yaw, pitch, w as f32 / h as f32),
    );
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });
    view.time = time;
    view
}

fn mean_byte(bytes: &[u8]) -> f64 {
    bytes.iter().map(|b| *b as f64).sum::<f64>() / bytes.len() as f64
}

/// Wind off is the untouched path: the same scene renders byte-identically
/// twice, and a flag-on material with zero amplitude — sway exactly 0.0 —
/// is byte-identical to the off frame. (The pre-change control — a courtyard
/// frame unchanged by the shader edit — is the session-local baseline check
/// the task reports; baselines are never committed.)
#[test]
fn wind_off_is_byte_identical() {
    let mut renderer = offscreen_renderer(320, 240);
    let mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([1.0, 0.5, 0.2, 1.0])
            .rough(0.5),
    );
    let view = sway_scene(&mut renderer, 320, 240, mat, 0.9);
    let off1 = renderer.render_offscreen(&view, (320, 240));
    assert!(mean_byte(&off1) > 8.0, "the control frame is black");
    let off2 = renderer.render_offscreen(&view, (320, 240));
    assert_eq!(off1, off2, "wind-off frames are not deterministic");
    // Flag on, amplitude 0: sway contributes exactly nothing.
    let zero = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([1.0, 0.5, 0.2, 1.0])
            .rough(0.5)
            .wind(0.0, 2.0),
    );
    let view_zero = sway_scene(&mut renderer, 320, 240, zero, 0.9);
    let on_zero = renderer.render_offscreen(&view_zero, (320, 240));
    assert_eq!(
        off1, on_zero,
        "a zero-amplitude wind frame differs from the off frame"
    );
}

/// Wind on moves pixels: the same scene and time with a real amplitude
/// differs from the off frame, and stays deterministic.
#[test]
fn wind_on_changes_the_frame() {
    let mut renderer = offscreen_renderer(320, 240);
    let mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([1.0, 0.5, 0.2, 1.0])
            .rough(0.5),
    );
    let view = sway_scene(&mut renderer, 320, 240, mat, 0.9);
    let off = renderer.render_offscreen(&view, (320, 240));
    assert!(mean_byte(&off) > 8.0, "the control frame is black");
    // Same tint reuses the slot and writes the wind parameters in place.
    let windy = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([1.0, 0.5, 0.2, 1.0])
            .rough(0.5)
            .wind(60.0, 2.0),
    );
    let view_on = sway_scene(&mut renderer, 320, 240, windy, 0.9);
    let on1 = renderer.render_offscreen(&view_on, (320, 240));
    let on2 = renderer.render_offscreen(&view_on, (320, 240));
    assert_eq!(on1, on2, "wind-on frames are not deterministic");
    assert_ne!(off, on1, "wind on did not move a single pixel");
    let diff = off.iter().zip(on1.iter()).filter(|(a, b)| a != b).count();
    assert!(diff > 16, "only {diff} byte diffs — the sway is invisible");
}
