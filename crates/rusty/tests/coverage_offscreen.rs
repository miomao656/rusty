//! Integration coverage for the public offscreen render + capture API:
//! `Renderer::render_offscreen`, `Engine::capture_offscreen` and the
//! `write_png` writer — a frame at an arbitrary size without a surface, its
//! determinism, its PNG output, and its parity with the headless frame path.
//!
//! Same ground rules as the other coverage files: the public API only, a
//! real wgpu device, and pixels read back to prove the draws landed.

use rusty::asset::texture::TexId;
use rusty::engine::{Engine, write_png};
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::renderer::{Draw, Material, PointLightGpu, Renderer, SceneView};

/// Serialise GPU device creation across this test binary. The crate's own
/// lock is `#[cfg(test)]`, so an integration test keeps its own — the same
/// reason `coverage_render.rs` does.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A renderer with no swapchain: offscreen at `width` x `height`, with the
/// offscreen colour target already created. Built at the size the backend
/// reports; `render_offscreen` resizes it internally (recreating the
/// targets and rebuilding the post bind groups), which is exactly the path
/// under test.
fn offscreen_renderer(width: u32, height: u32) -> Renderer {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, width, height);
    let mut renderer = Renderer::new(gpu, 64);
    renderer.ensure_offscreen();
    renderer
}

/// A cube draw with a glowing, textured material — the subject of the
/// static scene the parity tests render (same construction as
/// `coverage_scaling.rs`).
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

/// A cube scene view: one draw, one light, fixed time. One view instance is
/// shared by both paths a parity test compares, so the scene state is
/// identical by construction.
fn cube_scene(renderer: &mut Renderer, w: u32, h: u32) -> SceneView {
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

/// Mean byte value of a readback buffer — the "is anything on screen"
/// measure (same as `coverage_render.rs`).
fn mean_byte(bytes: &[u8]) -> f64 {
    bytes.iter().map(|b| *b as f64).sum::<f64>() / bytes.len() as f64
}

/// The headless readback is BGRA8 (the swapchain format); the public API
/// hands out RGBA8. Swap the channels so the two compare directly.
fn bgra_to_rgba(bgra: &[u8]) -> Vec<u8> {
    let mut v = bgra.to_vec();
    v.as_chunks_mut::<4>()
        .0
        .iter_mut()
        .for_each(|px| px.swap(0, 2));
    v
}

/// A render at a size the renderer was not built for comes back at that
/// size, non-black, and repeats exactly; the renderer is left at its own
/// size afterwards.
#[test]
fn render_offscreen_at_arbitrary_size_is_nonblack_and_deterministic() {
    let mut renderer = offscreen_renderer(320, 240);
    // The camera is built for 640x360: `render_offscreen` does not touch
    // the aspect, so the scene is framed for the size it is rendered at.
    let view = cube_scene(&mut renderer, 640, 360);

    let first = renderer.render_offscreen(&view, (640, 360));
    assert_eq!(first.len(), 640 * 360 * 4, "RGBA bytes for 640x360");
    let mean = mean_byte(&first);
    assert!(mean > 8.0, "frame is non-black: mean byte {mean}");

    let second = renderer.render_offscreen(&view, (640, 360));
    assert_eq!(
        first, second,
        "two renders of a static scene are byte-identical"
    );

    assert_eq!(
        (renderer.size.width, renderer.size.height),
        (320, 240),
        "the renderer's own size is restored"
    );
}

/// The capture seam writes a real PNG: magic, IHDR dimensions, and decoded
/// pixels equal to the RGBA bytes the renderer handed the writer.
#[test]
fn capture_offscreen_writes_a_png_with_right_dims() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
    let path = std::env::temp_dir().join("engine_capture_offscreen.png");
    let path_str = path.to_str().unwrap();
    engine
        .capture_offscreen(path_str)
        .expect("capture writes the png");

    let data = std::fs::read(&path).expect("the file exists");
    assert_eq!(
        &data[0..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "png magic"
    );
    let width = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
    let height = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
    assert_eq!((width, height), (320, 240), "ihdr dimensions");

    // PNG is lossless: the decoded image equals what the same path renders.
    let view = engine.build_scene_view();
    let rgba = engine.renderer.render_offscreen(&view, (320, 240));
    let decoded = image::open(&path).expect("png decodes").to_rgba8();
    assert_eq!(
        decoded.as_raw(),
        &rgba[..],
        "decoded png equals the rendered rgba"
    );
    let _ = std::fs::remove_file(&path);
}

/// `write_png` refuses a buffer that does not match its dimensions instead
/// of encoding garbage.
#[test]
fn write_png_rejects_a_buffer_that_does_not_match() {
    let path = std::env::temp_dir().join("engine_write_png_bad.png");
    let err = write_png(path.to_str().unwrap(), 2, 2, &[0u8; 4]).unwrap_err();
    assert!(
        err.to_string().contains("width * height * 4"),
        "the error names the problem: {err}"
    );
}

/// The parity the card asks for, at both levels: an offscreen render at the
/// current size is pixel-identical to the headless frame path.
///
/// Renderer level: the headless path is `render` into the offscreen view +
/// `readback_offscreen` — exactly what `Engine::render_view` does when
/// there is no surface. Engine level: the public `render`/`read_pixels`
/// path over the engine's scene view. Both compare first-frame states —
/// `render_offscreen` restarts the TAA ramp on every call, which is what
/// makes the match exact.
#[test]
fn offscreen_matches_headless_path() {
    // Renderer level, with a real cube scene.
    let mut renderer = offscreen_renderer(640, 360);
    let view = cube_scene(&mut renderer, 640, 360);
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let headless = bgra_to_rgba(&renderer.readback_offscreen().expect("offscreen"));
    let offscreen = renderer.render_offscreen(&view, (640, 360));
    assert_eq!(headless, offscreen, "renderer-level parity");

    // Engine level, over the public stub scene path.
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 640, 360, 1.0 / 60.0, 1);
    engine.render();
    let headless = bgra_to_rgba(&engine.read_pixels().expect("offscreen readback"));
    let view = engine.build_scene_view();
    let offscreen = engine
        .renderer
        .render_offscreen(&view, (engine.width, engine.height));
    assert_eq!(headless, offscreen, "engine-level parity");
}
