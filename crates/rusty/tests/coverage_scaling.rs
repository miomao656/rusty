//! Integration coverage for performance scaling: resolution scale, the pure
//! dynamic-resolution controller, quality presets, and the invariant that the
//! default scaling leaves frames byte-identical to the pre-change renderer.
//!
//! The GPU tests use the same offscreen pattern as `coverage_render.rs` (a
//! `gpu_lock` around device creation, `Renderer::new` + `ensure_offscreen`,
//! readback via `readback_offscreen`); the controller test is pure CPU.

use rusty::asset::texture::TexId;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::Camera;
use rusty::render::renderer::{
    DYN_SCALE_MAX, DYN_SCALE_MIN, Draw, DynamicRes, Material, PointLightGpu, QualityPreset,
    Renderer,
};
use std::sync::MutexGuard;

/// Serialise GPU device creation across this test binary (lavapipe segfaults
/// on concurrent device creation — same guard as `coverage_render.rs`).
fn gpu_lock() -> MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A renderer with no swapchain: offscreen at `width` x `height`, offscreen
/// colour target already created.
fn offscreen_renderer(width: u32, height: u32) -> Renderer {
    let _gpu = gpu_lock();
    let gpu = rusty::render::backend::Gpu::new(None, None, width, height);
    let mut renderer = Renderer::new(gpu, 64);
    renderer.ensure_offscreen();
    renderer
}

/// A cube draw with a glowing, textured material — the subject of the generic
/// cube scene the scale tests render.
fn cube_draw(renderer: &mut Renderer) -> (u32, u32) {
    let mut builder = rusty::render::mesh::MeshBuilder::new();
    builder.cube(Vec3::ZERO, Vec3::new(16.0, 16.0, 16.0));
    let mesh = rusty::render::mesh::GpuMesh::new(&renderer.gpu.device, &builder);
    let mesh_index = renderer.add_mesh(mesh);
    let material = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([1.0, 0.6, 0.2, 1.0])
            .rough(0.4)
            .metal(0.8)
            .glow(3.0),
    );
    (mesh_index, material)
}

/// A camera looking back at the origin from +X, so the cube is in frame.
fn facing_camera(width: f32, height: f32) -> Camera {
    Camera::new(
        Vec3::new(60.0, 0.0, 0.0),
        std::f32::consts::PI,
        0.0,
        width / height,
    )
}

/// Render `view` into the offscreen target and read the full surface back.
fn render_readback(renderer: &mut Renderer, view: &rusty::render::renderer::SceneView) -> Vec<u8> {
    let target = renderer.offscreen_view();
    renderer.render(view, Some(&target));
    renderer.readback_offscreen().expect("offscreen target")
}

/// The high-frequency measure: the mean absolute horizontal first difference
/// of the frame's mean-channel value. Sharp edges and texture detail contribute
/// a full step per pixel; a bilinear upscale splits every step over more
/// pixels, so the measure falls when the internal resolution does.
fn high_frequency_energy(bytes: &[u8], w: u32) -> f64 {
    let mut sum = 0f64;
    let mut n = 0u64;
    for y in 0..(bytes.len() as u32 / w / 4) {
        for x in 1..w {
            let i = ((y * w + x) * 4) as usize;
            let j = i - 4;
            let g = |k: usize| (bytes[k] as f64 + bytes[k + 1] as f64 + bytes[k + 2] as f64) / 3.0;
            sum += (g(i) - g(j)).abs();
            n += 1;
        }
    }
    sum / n.max(1) as f64
}

/// A cube scene view for the pixel tests: one draw, one light, fixed time.
fn cube_scene(renderer: &mut Renderer, w: u32, h: u32) -> rusty::render::renderer::SceneView {
    let (mesh, material) = cube_draw(renderer);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });
    view.lights.push(PointLightGpu {
        position: Vec3::new(0.0, 0.0, 40.0),
        radius: 200.0,
        color: [1.0, 0.5, 0.2],
        intensity: 4000.0,
    });
    view.time = 2.5;
    view
}

// ---- resolution scale ------------------------------------------------------

/// At scale 0.5 the internal scene target is half the surface in both axes;
/// the surface size and the offscreen (output) target stay at the window size,
/// and a rendered frame still reads back at the full output dimensions.
#[test]
fn resolution_scale_halves_the_internal_targets() {
    let (w, h) = (320u32, 240u32);
    let mut renderer = offscreen_renderer(w, h);
    assert_eq!(
        renderer.internal_size(),
        (w, h),
        "the default scale is the surface size"
    );

    renderer.set_resolution_scale(0.5);
    assert_eq!(renderer.internal_size(), (w / 2, h / 2), "internal halved");
    assert_eq!(renderer.resolution_scale(), 0.5);
    // The surface size and the output target are the window's, unchanged.
    assert_eq!(renderer.size.width, w);
    assert_eq!(renderer.size.height, h);
    let offscreen = renderer.offscreen_texture().expect("offscreen");
    assert_eq!(
        (offscreen.size().width, offscreen.size().height),
        (w, h),
        "the output target stays at the window size"
    );

    // A frame still renders and reads back at the full output size.
    let view = cube_scene(&mut renderer, w, h);
    let pixels = render_readback(&mut renderer, &view);
    assert_eq!(pixels.len(), (w * h * 4) as usize);
    assert!(pixels.iter().any(|&b| b != 0), "the frame is black");
}

/// The upscale is measurable: the same cube scene at scale 0.5 is softer than
/// at scale 1.0 — the high-frequency energy (mean absolute horizontal first
/// difference of the frame) falls, because the bilinear composite upscale
/// spreads every edge and texture step over more output pixels.
#[test]
fn resolution_scale_softens_high_frequency_detail() {
    let (w, h) = (320u32, 240u32);
    let mut renderer = offscreen_renderer(w, h);
    // A cube of fine grate grid, close enough that the pattern — not the sky —
    // dominates the frame's high-frequency content.
    let mut builder = rusty::render::mesh::MeshBuilder::new();
    builder.cube(Vec3::ZERO, Vec3::new(16.0, 16.0, 16.0));
    let mesh = renderer.add_mesh(rusty::render::mesh::GpuMesh::new(
        &renderer.gpu.device,
        &builder,
    ));
    let material = renderer.add_material(Material::new(TexId::Grate).rough(0.5).metal(0.5));
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    // Camera at 30 units: the 16-unit cube fills a large part of the frame.
    let mut view = renderer.scene_view(
        &mut world,
        &scene,
        &Camera::new(
            Vec3::new(30.0, 0.0, 0.0),
            std::f32::consts::PI,
            0.0,
            w as f32 / h as f32,
        ),
    );
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });
    view.time = 2.5;

    let full = render_readback(&mut renderer, &view);
    renderer.set_resolution_scale(0.5);
    let half = render_readback(&mut renderer, &view);

    assert_eq!(full.len(), half.len(), "both frames are surface-sized");
    let e_full = high_frequency_energy(&full, w);
    let e_half = high_frequency_energy(&half, w);
    assert!(e_full > 0.0, "the full-res frame has no measurable detail");
    assert!(
        e_half < e_full,
        "scale 0.5 was not softer: {e_half} vs {e_full}"
    );
}

/// The scale setter clamps to the controller's range and only recreates the
/// internal targets when the scaled size actually moves.
#[test]
fn set_resolution_scale_clamps_and_recreates() {
    let (w, h) = (320u32, 240u32);
    let mut renderer = offscreen_renderer(w, h);

    renderer.set_resolution_scale(0.2);
    assert_eq!(renderer.resolution_scale(), DYN_SCALE_MIN);
    assert_eq!(renderer.internal_size(), (160, 120));

    renderer.set_resolution_scale(1.7);
    assert_eq!(renderer.resolution_scale(), DYN_SCALE_MAX);
    assert_eq!(renderer.internal_size(), (w, h));

    renderer.set_resolution_scale(0.75);
    assert_eq!(renderer.internal_size(), (240, 180));
}

// ---- dynamic resolution ----------------------------------------------------

/// The controller is pure and converges: a too-slow sequence walks the scale
/// down to the floor and holds (never back up), a too-fast sequence walks it
/// back up to the ceiling and holds (never down), and the hysteresis gap moves
/// nothing — a frame between an exit threshold and its entry threshold is
/// ignored in both directions.
#[test]
fn dynamic_resolution_converges_with_hysteresis() {
    let mut c = DynamicRes::default();
    assert_eq!((c.scale, c.min, c.max), (1.0, 0.5, 1.0));
    // The 60 fps budget.
    assert!((c.target_ms - 1000.0 / 60.0).abs() < 1e-3);

    // Too slow: 33 ms frames (double the budget). The scale steps down by 0.1
    // per frame until the 0.5 floor, then holds — and never rises.
    let mut prev = c.scale;
    for _ in 0..30 {
        if let Some(s) = c.update(33.0) {
            assert!(s <= prev + 1e-6, "the scale rose during a slow run");
            prev = s;
        }
    }
    assert!(
        (c.scale - 0.5).abs() < 1e-3,
        "the slow run did not reach the floor: {}",
        c.scale
    );
    // Stable at the floor: further slow frames move nothing.
    assert!(c.update(33.0).is_none(), "the floor is not stable");

    // Too fast: 8 ms frames. The scale steps back up to 1.0 and holds, never
    // falling on the way.
    prev = c.scale;
    for _ in 0..30 {
        if let Some(s) = c.update(8.0) {
            assert!(s >= prev - 1e-6, "the scale fell during a fast run");
            prev = s;
        }
    }
    assert!(
        (c.scale - 1.0).abs() < 1e-3,
        "the fast run did not reach the ceiling: {}",
        c.scale
    );
    assert!(c.update(8.0).is_none(), "the ceiling is not stable");

    // Hysteresis: from a slow state, a frame inside the gap (between the
    // 1.05x exit and the 1.2x entry of the 16.67 ms budget) leaves the slow
    // state without moving; from band, the same frame enters nothing.
    // (Tolerant compares: the 0.1 step accumulates in f32.)
    let close = |a: f32, b: f32| (a - b).abs() < 1e-3;
    let mut c = DynamicRes::default();
    assert!(c.update(33.0).is_some()); // enter TooSlow, 1.0 -> 0.9
    assert!(close(c.scale, 0.9), "scale {}", c.scale);
    // 18 ms > 1.05 * 16.67 = 17.5: still slow, keeps stepping down.
    assert!(c.update(18.0).is_some());
    assert!(close(c.scale, 0.8), "scale {}", c.scale);
    // 17.4 ms <= 17.5: exits the slow state, moves nothing.
    assert!(c.update(17.4).is_none(), "the exit moved the scale");
    // 19 ms < 20 (= 1.2 * 16.67): in band, enters nothing.
    assert!(c.update(19.0).is_none(), "the gap entered TooSlow");
    // 13.0 ms < 13.3 (= 0.8 * 16.67): enters TooFast from band, steps up.
    assert!(c.update(13.0).is_some());
    assert!(close(c.scale, 0.9), "scale {}", c.scale);
    // 15.0 ms < 15.83 (= 0.95 * 16.67): still fast, keeps stepping up.
    assert!(c.update(15.0).is_some());
    assert!(close(c.scale, 1.0), "scale {}", c.scale);
    // 15.5 ms < 15.83: still fast, but clamped at the ceiling — nothing moves.
    assert!(c.update(15.5).is_none());

    // Index helpers wrap, for the menu's cycle.
    assert_eq!(QualityPreset::from_index(0), QualityPreset::Low);
    assert_eq!(QualityPreset::from_index(7), QualityPreset::Ultra);
    assert_eq!(QualityPreset::Low.index(), 0);
    assert_eq!(QualityPreset::Ultra.index(), 3);
}

/// The renderer-side controller: off by default, and while on it resizes the
/// internal targets on the frames the scale moves.
#[test]
fn dynamic_res_update_resizes_the_internal_targets() {
    let (w, h) = (320u32, 240u32);
    let mut renderer = offscreen_renderer(w, h);

    // Off: even a hopeless frame time changes nothing.
    assert!(!renderer.update_dynamic_res(100.0));
    assert_eq!(renderer.internal_size(), (w, h));

    renderer.dynamic_resolution = true;
    // 40 ms > 1.2 * 16.67: TooSlow, 1.0 -> 0.9, targets recreated.
    assert!(renderer.update_dynamic_res(40.0));
    assert_eq!(renderer.internal_size(), (288, 216));
    // In band: nothing moves.
    assert!(!renderer.update_dynamic_res(16.7));
    assert_eq!(renderer.internal_size(), (288, 216));
    // 8 ms: exits slow, enters fast, 0.9 -> 1.0.
    assert!(renderer.update_dynamic_res(8.0));
    assert_eq!(renderer.internal_size(), (w, h));
}

/// The engine's frame hook feeds the clock's frame time; with dynamic
/// resolution on, a frame renders at a scaled size and stays in range.
#[test]
fn engine_frame_feeds_dynamic_resolution() {
    let _gpu = gpu_lock();
    let mut engine = rusty::Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
    engine.renderer.dynamic_resolution = true;
    // Wall-frame times on the test environment are whatever they are; the invariant
    // is that the scale stays inside the clamp and the frame renders.
    engine.frame();
    engine.frame();
    let (iw, ih) = engine.renderer.internal_size();
    assert!(
        (160..=320).contains(&iw),
        "internal width {iw} out of range"
    );
    assert!(
        (120..=240).contains(&ih),
        "internal height {ih} out of range"
    );
    assert_eq!(
        (engine.width, engine.height),
        (320, 240),
        "the surface never moves"
    );
}

// ---- quality presets -------------------------------------------------------

/// Every preset writes its documented knob set, and the shadow map itself
/// resizes with the preset. High is the renderer's shipped default exactly.
#[test]
fn quality_presets_apply_their_knob_sets() {
    let mut renderer = offscreen_renderer(160, 120);

    // High is a no-op on the defaults: the shipped renderer *is* High.
    let defaults = (
        renderer.resolution_scale(),
        renderer.bloom_iterations,
        renderer.ssr_steps,
        renderer.taa_enabled,
        renderer.ssao_enabled,
        renderer.shadow_size(),
    );
    renderer.set_quality(QualityPreset::High);
    assert_eq!(
        (
            renderer.resolution_scale(),
            renderer.bloom_iterations,
            renderer.ssr_steps,
            renderer.taa_enabled,
            renderer.ssao_enabled,
            renderer.shadow_size(),
        ),
        defaults,
        "High changed the shipped defaults"
    );

    for preset in QualityPreset::ALL {
        renderer.set_quality(preset);
        let k = preset.knobs();
        assert_eq!(renderer.quality(), preset, "{preset:?} not recorded");
        assert_eq!(
            renderer.resolution_scale(),
            k.resolution_scale,
            "{preset:?} scale"
        );
        assert_eq!(
            renderer.bloom_iterations, k.bloom_iterations,
            "{preset:?} bloom"
        );
        assert_eq!(renderer.ssr_steps, k.ssr_steps, "{preset:?} ssr steps");
        assert_eq!(renderer.taa_enabled, k.taa_enabled, "{preset:?} taa");
        assert_eq!(renderer.ssao_enabled, k.ssao_enabled, "{preset:?} ssao");
        assert_eq!(
            renderer.shadow_size(),
            k.shadow_size,
            "{preset:?} shadow knob"
        );
        let shadow = renderer.shadow_texture.size();
        assert_eq!(
            (shadow.width, shadow.height),
            (k.shadow_size, k.shadow_size),
            "{preset:?} shadow map size"
        );
        // The internal targets followed the preset's scale.
        assert_eq!(
            renderer.internal_size(),
            (
                (160.0 * k.resolution_scale).round() as u32,
                (120.0 * k.resolution_scale).round() as u32
            ),
            "{preset:?} internal size"
        );
        // Applying twice is idempotent.
        renderer.set_quality(preset);
        assert_eq!(renderer.resolution_scale(), k.resolution_scale);
    }
}

/// The byte-identity control: the default renderer and the renderer after an
/// explicit `set_resolution_scale(1.0)` + `set_quality(High)` produce the same
/// frame, byte for byte. (The pre-change control is the manual BMP comparison
/// against the pre-change baseline, reported with the validation run.)
#[test]
fn default_scaling_is_pixel_identical_to_pre_change() {
    let (w, h) = (160u32, 120u32);
    let mut renderer = offscreen_renderer(w, h);
    let view = cube_scene(&mut renderer, w, h);

    let baseline = render_readback(&mut renderer, &view);
    assert!(baseline.iter().any(|&b| b != 0), "the frame is black");

    // The no-op path: scale 1.0 is already set (the setter returns early),
    // High is already the preset (apply writes the same values).
    renderer.set_resolution_scale(1.0);
    renderer.set_quality(QualityPreset::High);
    assert_eq!(renderer.internal_size(), (w, h));
    let after = render_readback(&mut renderer, &view);
    assert_eq!(baseline, after, "the default scaling changed the frame");
}
