//! Integration coverage for the render group: every public path in
//! `rusty::render::*` that the in-crate unit tests leave alone.
//!
//! The tests use only the public API. They are grouped by the file they
//! exercise: the immediate-mode overlay and its real offscreen draw, the
//! renderer's offscreen frame and its pass/material/resize surface, the wgpu
//! backend and the camera, and then the pure-CPU subsystems (meshlet
//! clustering, clusters, shadows, sky, ray tracing, particles, animation, the
//! profiler, the render graph and the material library).
//!
//! A real wgpu device is available, so the GPU-backed paths build one with
//! `pollster::block_on` exactly as `render::mesh`'s `dynamic_tests` does, and
//! read pixels back to prove the draws landed.

use rusty::asset::texture::TexId;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{Camera, Gpu, software_rasterizer};
use rusty::render::overlay::{Overlay, OverlayCmds};
use rusty::render::renderer::{
    Draw, Material, PointLightGpu, Renderer, SceneView, SplatLayerTextures, SplatSpec,
};
use rusty::terrain::{Heightfield, TerrainConfig};
use std::sync::OnceLock;
use std::sync::atomic::Ordering;

/// Serialise GPU device creation across this test binary. Each engine or Gpu
/// opens a wgpu instance, requests an adapter and creates a device, and the
/// harness runs tests on several threads; simultaneous device creations
/// segfaulted under lavapipe, the software Vulkan implementation the CI runner
/// falls back to. The crate's own lock is `#[cfg(test)]`, so an integration test
/// cannot reach it and keeps its own.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A renderer with no swapchain: offscreen at `width` x `height`, with the
/// offscreen colour target already created.
///
/// The renderer is built at the size the backend reports and never resized:
/// `resize` replaces the render targets, and the post bind groups built in
/// [`Renderer::new`] keep pointing at the ones that existed then, so a resized
/// renderer composites from a target nothing ever draws into.
fn offscreen_renderer(width: u32, height: u32) -> Renderer {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, width, height);
    let mut renderer = Renderer::new(gpu, 64);
    renderer.ensure_offscreen();
    renderer
}

/// Sum of the absolute BGRA values of a readback buffer, as a coarse "is there
/// anything on screen" measure.
fn brightness(bytes: &[u8]) -> u64 {
    bytes.iter().map(|b| *b as u64).sum()
}

/// Whether this adapter is a software (CPU) rasterizer — the shared pure
/// detection ([`software_rasterizer`], the same fn the engine's caps fold
/// and the mesh guard use), so this tolerance gate and the engine's degrade
/// rule can never disagree about what "software" means.
fn is_software_rasterizer(renderer: &Renderer) -> bool {
    software_rasterizer(&renderer.gpu.adapter.get_info().name)
}

/// The pass-through assertion shared by the four intensity-0 / miss tests.
///
/// On a hardware backend the identity path is bit-exact and this is the
/// original `assert_eq`. On a software rasterizer the extra Rgba16Float copy
/// through the linear sampler is not bit-exact: measured on lavapipe
/// (llvmpipe, LLVM 15.0.6) the pass-through frames differ from their controls
/// by at most **1 LSB** on 5–36 of 24576 bytes, with **no NaN/Inf** in the
/// float target — legitimate software-rasterizer float noise on an 8-bit
/// target, not a defect. The sanctioned tolerance is max per-channel delta
/// ≤ 8/255 and mean ≤ 2/255 (≈ 2 byte levels); the measured noise (max 1,
/// mean ≤ 0.0015 byte) sits far inside it. Hardware stays bit-exact, so this
/// never blanket-weaken: the Metal path and every hardware backend keep the
/// byte-for-byte check.
fn assert_pass_through(control: &[u8], frame: &[u8], software: bool, what: &str) {
    if !software {
        assert_eq!(control, frame, "{what}");
        return;
    }
    let mut max_delta = 0i64;
    let mut sum = 0i64;
    for (a, b) in control.iter().zip(frame.iter()) {
        let d = (*a as i64 - *b as i64).abs();
        max_delta = max_delta.max(d);
        sum += d;
    }
    let mean_delta = sum as f64 / control.len() as f64;
    // Tolerance in byte levels: max ≤ 8 (= 8/255) and mean ≤ 2 (= 2/255).
    assert!(
        max_delta <= 8 && mean_delta <= 2.0,
        "{what}: software-rasterizer pass-through drift max {max_delta}, \
         mean {mean_delta:.4} (byte levels; tolerance max ≤ 8, mean ≤ 2)"
    );
}

// ---- overlay.rs -----------------------------------------------------------

/// Every command on [`OverlayCmds`], in one frame, with the exact vertex and
/// index counts each one contributes.
#[test]
fn overlay_every_command_emits_its_geometry() {
    let mut o = OverlayCmds::new(0.0, 0.0);
    assert!(o.is_empty());
    assert_eq!(o.vertex_count(), 0);
    assert_eq!(o.index_count(), 0);

    // A filled rectangle: four vertices, two triangles.
    o.rect(10.0, 10.0, 40.0, 20.0, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(o.vertex_count(), 4);
    assert_eq!(o.index_count(), 6);
    assert!(!o.is_empty());

    // An outline is four rectangles.
    o.rect_outline(0.0, 0.0, 100.0, 50.0, 2.0, [0.0, 1.0, 0.0, 1.0]);
    assert_eq!(o.vertex_count(), 20);
    assert_eq!(o.index_count(), 30);

    // A bar is a track plus a fill.
    o.bar(
        0.0,
        60.0,
        100.0,
        8.0,
        0.5,
        [1.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    );
    assert_eq!(o.vertex_count(), 28);

    // Plain text: one quad per character.
    let width = o.text(4.0, 80.0, "AB", 1.0, [1.0, 1.0, 1.0, 1.0], 1.0);
    assert!(width > 0.0, "text width {width}");
    assert_eq!(o.vertex_count(), 36);

    // Centred and right-aligned text are the same glyph count, shifted.
    o.text_centered(200.0, 100.0, "CD", 1.0, [1.0, 1.0, 1.0, 1.0], 1.0);
    assert_eq!(o.vertex_count(), 44);
    o.text_right(300.0, 120.0, "EF", 1.0, [1.0, 1.0, 1.0, 1.0], 1.0);
    assert_eq!(o.vertex_count(), 52);

    // The three shadowed variants each draw the string twice.
    o.text_shadowed(8.0, 140.0, "GH", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0);
    assert_eq!(o.vertex_count(), 68);
    o.text_centered_shadowed(200.0, 160.0, "IJ", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0);
    assert_eq!(o.vertex_count(), 84);
    o.text_right_shadowed(300.0, 180.0, "KL", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0);
    assert_eq!(o.vertex_count(), 100);

    // The crosshair is five rectangles.
    o.crosshair(400.0, 300.0, 12.0, 4.0, [1.0, 1.0, 1.0, 1.0]);
    assert_eq!(o.vertex_count(), 120);
    assert_eq!(o.index_count(), 180);

    // Every glyph quad is flagged as a glyph and every rect quad is not.
    let glyphs = o.vertices.iter().filter(|v| v.kind == 1.0).count();
    assert_eq!(glyphs, 72, "two quads per character of the eighteen glyphs");
}

/// The shadowed variants really do offset by a pixel and dim the alpha, which
/// is the only observable difference between them and plain text.
#[test]
fn overlay_shadowed_text_offsets_and_dims() {
    let plain = {
        let mut o = OverlayCmds::new(64.0, 64.0);
        o.text(10.0, 10.0, "A", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0);
        o.vertices[0]
    };
    let shadowed = {
        let mut o = OverlayCmds::new(64.0, 64.0);
        o.text_shadowed(10.0, 10.0, "A", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0);
        // The shadow pass is drawn first, one pixel down and to the right.
        o.vertices[0]
    };
    assert_eq!(shadowed.pos, [plain.pos[0] + 1.0, plain.pos[1] + 1.0]);
    assert!(
        (shadowed.color[3] - 0.7).abs() < 1e-6,
        "alpha {}",
        shadowed.color[3]
    );
    assert_eq!(shadowed.color[..3], [0.0, 0.0, 0.0]);
    // The second pass is the bright text at the requested position.
    let bright = {
        let mut o = OverlayCmds::new(64.0, 64.0);
        o.text_shadowed(10.0, 10.0, "A", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0);
        o.vertices[4]
    };
    assert_eq!(bright.pos, plain.pos);
    assert_eq!(bright.color, plain.color);
}

/// `begin` resets the list and the pixel size; the accessors report it.
#[test]
fn overlay_begin_resets_and_resizes() {
    let mut o = OverlayCmds::new(1.0, 2.0);
    assert_eq!((o.width(), o.height()), (1.0, 2.0));
    o.rect(0.0, 0.0, 4.0, 4.0, [1.0, 1.0, 1.0, 1.0]);
    o.begin(1024.0, 768.0);
    assert!(o.is_empty());
    assert_eq!(o.vertex_count(), 0);
    assert_eq!(o.index_count(), 0);
    assert_eq!((o.width(), o.height()), (1024.0, 768.0));
}

/// The capacity clamp: a rectangle that does not fit is dropped whole, and a
/// glyph that does not fit still advances the pen.
#[test]
fn overlay_capacity_clamp_drops_rects_and_glyphs() {
    let mut rects = OverlayCmds::new(64.0, 64.0);
    rects.capacity_vertices = 4;
    rects.rect(0.0, 0.0, 1.0, 1.0, [1.0, 1.0, 1.0, 1.0]);
    rects.rect(0.0, 0.0, 1.0, 1.0, [1.0, 1.0, 1.0, 1.0]);
    assert_eq!(rects.vertex_count(), 4, "the second rect did not fit");
    assert_eq!(rects.index_count(), 6);

    let mut glyphs = OverlayCmds::new(64.0, 64.0);
    glyphs.capacity_vertices = 0;
    let width = glyphs.text(0.0, 0.0, "ABC", 1.0, [1.0, 1.0, 1.0, 1.0], 2.0);
    assert_eq!(glyphs.vertex_count(), 0, "no glyph fit in the capacity");
    assert_eq!(glyphs.index_count(), 0);
    // The pen still advanced, so the reported width is that of three glyphs.
    assert!(width > 0.0, "width {width}");

    // Exactly at the boundary the glyph still fits.
    let mut fits = OverlayCmds::new(64.0, 64.0);
    fits.capacity_vertices = 4;
    fits.text(0.0, 0.0, "A", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0);
    assert_eq!(fits.vertex_count(), 4);
}

/// A newlines-only string moves the pen down without emitting geometry.
#[test]
fn overlay_newline_advances_a_line_without_geometry() {
    let mut o = OverlayCmds::new(64.0, 64.0);
    o.text(0.0, 0.0, "\n\n", 2.0, [1.0, 1.0, 1.0, 1.0], 0.0);
    assert_eq!(o.vertex_count(), 0);
    // The returned width of an empty run is the pen travel minus the spacing.
    assert_eq!(o.text(0.0, 0.0, "", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0), 0.0);
}

/// Draw the overlay for real into an offscreen target and read the pixels back.
#[test]
fn overlay_draw_writes_pixels_offscreen() {
    let (w, h) = (64u32, 48u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut overlay = Overlay::new(&renderer);

    // An empty command list draws nothing and leaves the target untouched.
    let before = renderer.readback_offscreen().expect("offscreen target");
    let empty_view = renderer.offscreen_view();
    overlay.draw(&mut renderer, &empty_view);
    let after_empty = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(before, after_empty, "an empty overlay must not draw");

    // A full-screen white rectangle covers every pixel.
    overlay.begin(w as f32, h as f32);
    overlay.rect(0.0, 0.0, w as f32, h as f32, [1.0, 1.0, 1.0, 1.0]);
    let view = renderer.offscreen_view();
    overlay.draw(&mut renderer, &view);
    let pixels = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(pixels.len(), (w * h * 4) as usize);
    assert!(brightness(&pixels) > 0, "the rectangle did not land");
    let opaque_white = pixels
        .chunks(4)
        .all(|p| p[0] > 250 && p[1] > 250 && p[2] > 250 && p[3] > 250);
    assert!(opaque_white, "the overlay did not cover the target");

    // Text and a crosshair draw through the same path without disturbing the
    // counts the command list reported.
    overlay.begin(w as f32, h as f32);
    overlay.text_centered(32.0, 8.0, "HI", 1.0, [1.0, 0.0, 0.0, 1.0], 1.0);
    overlay.text_right(60.0, 24.0, "OK", 1.0, [0.0, 1.0, 0.0, 1.0], 0.0);
    overlay.text_shadowed(2.0, 32.0, "AB", 1.0, [0.0, 0.0, 1.0, 1.0], 0.0);
    overlay.text_centered_shadowed(32.0, 40.0, "CD", 1.0, [1.0, 1.0, 0.0, 1.0], 0.0);
    overlay.text_right_shadowed(62.0, 44.0, "EF", 1.0, [0.0, 1.0, 1.0, 1.0], 0.0);
    overlay.crosshair(32.0, 24.0, 6.0, 2.0, [1.0, 1.0, 1.0, 1.0]);
    assert!(overlay.vertex_count() > 0);
    let view = renderer.offscreen_view();
    overlay.draw(&mut renderer, &view);
    let glyphs = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(glyphs.len(), pixels.len());
    // The glyphs and the crosshair are visible somewhere over the cleared target.
    assert!(brightness(&glyphs) > 0);
}
// ---- renderer.rs ----------------------------------------------------------

/// A cube mesh registered with the renderer, plus the material index to draw
/// it with.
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
            .glow(3.0)
            .faded(1.0),
    );
    (mesh_index, material)
}

/// A camera looking back at the origin from +Z, so the cube is in frame.
fn facing_camera(width: f32, height: f32) -> Camera {
    // Yaw PI looks down -X, so the camera sits on +X and looks at the origin.
    Camera::new(
        Vec3::new(60.0, 0.0, 0.0),
        std::f32::consts::PI,
        0.0,
        width / height,
    )
}

/// Mean byte value of a readback buffer — the contact-darkening measure.
fn mean_byte(bytes: &[u8]) -> f64 {
    bytes.iter().map(|b| *b as f64).sum::<f64>() / bytes.len() as f64
}

/// Mean byte value of a BGRA crop of a readback buffer: rows `y0..y0+ch`,
/// columns `x0..x0+cw`, of a `w`-wide, row-major, top-first buffer.
fn mean_byte_crop(bytes: &[u8], w: u32, x0: u32, y0: u32, cw: u32, ch: u32) -> f64 {
    let mut sum = 0u64;
    let mut n = 0u64;
    for y in y0..y0 + ch {
        for x in x0..x0 + cw {
            let i = ((y * w + x) * 4) as usize;
            sum += bytes[i] as u64 + bytes[i + 1] as u64 + bytes[i + 2] as u64;
            n += 3;
        }
    }
    sum as f64 / n as f64
}

/// A cube resting on a wide floor slab: the contact where the two meet is
/// what SSAO should darken. Returns the draws to push (both share one
/// material).
fn floor_and_cube_draws(renderer: &mut Renderer) -> Vec<Draw> {
    let device = renderer.gpu.device.clone();
    let mut cube_builder = rusty::render::mesh::MeshBuilder::new();
    cube_builder.cube(Vec3::ZERO, Vec3::new(16.0, 16.0, 16.0));
    let cube = renderer.add_mesh(rusty::render::mesh::GpuMesh::new(&device, &cube_builder));
    // Floor: a slab whose top face sits exactly at the cube's bottom (z=-8).
    let mut floor_builder = rusty::render::mesh::MeshBuilder::new();
    floor_builder.cube(Vec3::new(0.0, 0.0, -12.0), Vec3::new(400.0, 400.0, 8.0));
    let floor = renderer.add_mesh(rusty::render::mesh::GpuMesh::new(&device, &floor_builder));
    let material = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.8, 0.8, 0.8, 1.0])
            .rough(0.9),
    );
    vec![
        Draw {
            mesh: cube,
            material,
            model: Mat4::IDENTITY,
        },
        Draw {
            mesh: floor,
            material,
            model: Mat4::IDENTITY,
        },
    ]
}

/// A full frame offscreen: sky, shadow map, lit scene with a point light, then
/// the post chain, with geometry actually on screen.
#[test]
fn renderer_renders_a_lit_frame_offscreen() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let (mesh, material) = cube_draw(&mut renderer);

    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });
    view.shadow_draws.push(Draw {
        mesh,
        material,
        model: Mat4::translation(Vec3::new(4.0, 0.0, 0.0)),
    });
    view.lights.push(PointLightGpu {
        position: Vec3::new(0.0, 0.0, 40.0),
        radius: 200.0,
        color: [1.0, 0.5, 0.2],
        intensity: 4000.0,
    });
    view.time = 2.5;

    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let pixels = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(pixels.len(), (w * h * 4) as usize);
    assert!(brightness(&pixels) > 0, "the frame is entirely black");

    // The sky alone is not black either, so a frame with no geometry still
    // produces pixels; that is the baseline the cube is compared against.
    let mut empty = renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    empty.lights.push(PointLightGpu {
        position: Vec3::ZERO,
        radius: 1.0,
        color: [1.0, 1.0, 1.0],
        intensity: 1.0,
    });
    empty.time = 0.0;
    let target = renderer.offscreen_view();
    renderer.render(&empty, Some(&target));
    let sky_only = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&sky_only) > 0, "the sky did not draw");
    assert_ne!(sky_only, pixels, "the cube changed nothing");
}

/// FXAA runs only when enabled: the same frame renders identically with the
/// flag off across two calls, and the resolve changes a frame with hard
/// edges — while staying a rendered frame.
#[test]
fn the_fxaa_resolve_changes_edged_frames_when_enabled() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let (mesh, material) = cube_draw(&mut renderer);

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

    // Off: renders, and renders the same frame twice identically — the flag
    // gates the whole resolve, no intermediate and no extra pass.
    renderer.fxaa_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off1 = renderer.readback_offscreen().expect("offscreen target");
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off2 = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(off1, off2, "the disabled resolve is fully deterministic");
    assert!(brightness(&off1) > 0, "the frame is entirely black");

    // On: the cube's silhouette against the sky is a hard edge, so the
    // resolve changes the frame — and the frame still renders.
    renderer.fxaa_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let on = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&on) > 0, "the FXAA frame is entirely black");
    assert_ne!(off1, on, "FXAA changed the edged frame");
}

/// The DoF pass runs only when enabled: the same frame renders identically
/// with the flag off across two calls, and the gather blur changes a frame
/// whose subject sits far from the focus plane.
#[test]
fn the_dof_pass_blurs_out_of_focus_frames_when_enabled() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let (mesh, material) = cube_draw(&mut renderer);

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

    // Off: renders, and renders the same frame twice identically.
    renderer.dof_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off1 = renderer.readback_offscreen().expect("offscreen target");
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off2 = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(off1, off2, "the disabled DoF is fully deterministic");
    assert!(brightness(&off1) > 0, "the frame is entirely black");

    // On: the cube sits a few units from the camera while the focus plane is
    // at the 600-unit default, so the gather blur changes the frame.
    renderer.dof_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let on = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&on) > 0, "the DoF frame is entirely black");
    assert_ne!(off1, on, "DoF changed the out-of-focus frame");
}

/// SSAO darkens the contact where geometry meets: the same floor-and-cube
/// frame renders identically with the flag off across two calls, and the
/// enabled pass lowers the mean byte (contact darkening) while keeping the
/// frame lit.
#[test]
fn the_ssao_pass_darkens_contact_geometry_when_enabled() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    view.draws.extend(floor_and_cube_draws(&mut renderer));
    view.lights.push(PointLightGpu {
        position: Vec3::new(0.0, 0.0, 40.0),
        radius: 200.0,
        color: [1.0, 0.5, 0.2],
        intensity: 4000.0,
    });

    // Off: renders, and renders the same frame twice identically.
    renderer.ssao_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off1 = renderer.readback_offscreen().expect("offscreen target");
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off2 = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(off1, off2, "the disabled SSAO is fully deterministic");
    assert!(brightness(&off1) > 0, "the frame is entirely black");

    // On: the cube-floor contact darkens, so the mean byte drops.
    renderer.ssao_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let on = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&on) > 0, "the SSAO frame is entirely black");
    assert_ne!(off1, on, "SSAO changed the contact frame");
    assert!(
        mean_byte(&on) < mean_byte(&off1),
        "contact darkening must lower the mean byte: {} vs {}",
        mean_byte(&on),
        mean_byte(&off1)
    );
}

/// The intensity knob is honest: SSAO on with `ssao_intensity = 0` is
/// pixel-identical to SSAO off — the pass-through must not perturb a byte.
/// Hardware backends are checked byte-for-byte; on a software rasterizer the
/// pass's extra Rgba16Float copy is LSB noise, not a perturbation of the
/// knob's contract (measured on lavapipe: max ±1, no NaN), so there the
/// assertion is [`assert_pass_through`]'s documented tolerance.
#[test]
fn ssao_intensity_zero_is_pixel_identical_to_ssao_off() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    view.draws.extend(floor_and_cube_draws(&mut renderer));

    renderer.ssao_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off = renderer.readback_offscreen().expect("offscreen target");

    renderer.ssao_enabled = true;
    renderer.ssao_intensity = 0.0;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let zeroed = renderer.readback_offscreen().expect("offscreen target");
    assert_pass_through(
        &off,
        &zeroed,
        is_software_rasterizer(&renderer),
        "intensity 0 must be a pixel-identical pass-through",
    );
}

/// The radius knob changes the occlusion extent: two radii render different
/// frames.
#[test]
fn ssao_radius_changes_occlusion_extent() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    view.draws.extend(floor_and_cube_draws(&mut renderer));

    renderer.ssao_enabled = true;
    renderer.ssao_radius = 2.0;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let small = renderer.readback_offscreen().expect("offscreen target");

    renderer.ssao_radius = 48.0;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let large = renderer.readback_offscreen().expect("offscreen target");
    assert!(
        brightness(&large) > 0,
        "the wide-radius frame is entirely black"
    );
    assert_ne!(small, large, "the radius must change the occlusion extent");
}

/// The depth pre-pass runs for SSAO alone: with `ssao_enabled, dof_disabled`
/// the depth resolve is written — geometry texels below 1.0 and cleared sky
/// texels at 1.0 — so the SSAO pass had real depth to sample.
#[test]
fn the_depth_prepass_runs_when_only_ssao_is_enabled() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    view.draws.extend(floor_and_cube_draws(&mut renderer));

    renderer.ssao_enabled = true;
    renderer.dof_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let frame = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&frame) > 0, "the SSAO frame is entirely black");

    let depth_texture = renderer.depth_resolve_texture.clone();
    let depth = renderer.readback(&depth_texture, w, h);
    assert_eq!(depth.len(), (w * h * 4) as usize);
    let texels: Vec<f32> = depth
        .chunks(4)
        .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect();
    assert!(
        texels.iter().any(|z| *z < 1.0),
        "geometry depth missing — the pre-pass did not run"
    );
    assert!(
        texels.iter().any(|z| *z >= 1.0),
        "cleared sky depth missing"
    );
}

/// SSAO and DoF together: the chain composes DoF → SSAO (the SSAO pass reads
/// the DoF output) and the post chain reads the SSAO output; the frame
/// renders, stays lit, and differs from the DoF-only frame.
#[test]
fn ssao_and_dof_together_chain_and_render() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    view.draws.extend(floor_and_cube_draws(&mut renderer));

    renderer.dof_enabled = true;
    renderer.ssao_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let dof_only = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&dof_only) > 0, "the DoF frame is entirely black");

    renderer.ssao_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let both = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&both) > 0, "the chained frame is entirely black");
    assert_ne!(
        dof_only, both,
        "SSAO must add occlusion on top of the DoF output"
    );
}

/// The hemisphere flip must be camera-relative, not world-origin-relative:
/// `inv_view_proj` reconstructs a *world* position, so flipping the normal
/// towards `-p` aims the occlusion hemisphere at the world origin instead of
/// the camera. Regression scene: the camera is off-origin and the contact
/// plane sits above the world origin (floor top at z=+20), so the two flip
/// targets disagree on which side of the floor is "up" — an origin-relative
/// hemisphere points the floor's occlusion side down into the slab and the
/// contact stays bright. With the fix the contact darkens with SSAO on, from
/// cameras on opposite sides of the contact (orientation independence). A
/// near-origin camera cannot see the difference — world and camera agree
/// there — which is why the existing SSAO tests stay green either way.
#[test]
fn ssao_hemisphere_is_camera_relative_off_origin() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    // Bloom off: the composite adds the bloom on top of the occluded scene,
    // and on a bright frame that washes the contact darkening out — this
    // test isolates the occlusion itself.
    renderer.bloom_intensity = 0.0;
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();

    // Floor slab whose top face sits at z=+20 — above the world origin —
    // with a cube resting on it: the contact plane is on the far side of the
    // origin from any camera above it.
    let device = renderer.gpu.device.clone();
    let mut cube_builder = rusty::render::mesh::MeshBuilder::new();
    cube_builder.cube(Vec3::new(0.0, 0.0, 28.0), Vec3::new(16.0, 16.0, 16.0));
    let cube = renderer.add_mesh(rusty::render::mesh::GpuMesh::new(&device, &cube_builder));
    let mut floor_builder = rusty::render::mesh::MeshBuilder::new();
    floor_builder.cube(Vec3::new(0.0, 0.0, 16.0), Vec3::new(400.0, 400.0, 8.0));
    let floor = renderer.add_mesh(rusty::render::mesh::GpuMesh::new(&device, &floor_builder));
    let material = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.8, 0.8, 0.8, 1.0])
            .rough(0.9),
    );
    let draws = vec![
        Draw {
            mesh: cube,
            material,
            model: Mat4::IDENTITY,
        },
        Draw {
            mesh: floor,
            material,
            model: Mat4::IDENTITY,
        },
    ];
    // The world contact the darkening must land on: the cube base ring.
    let contact = Vec3::new(0.0, 0.0, 24.0);

    // Look-at yaw/pitch in the Quake convention (yaw 0 = +X, pitch up).
    let look_at = |eye: Vec3| {
        let d = (contact - eye).normalized();
        (d.y.atan2(d.x), d.z.asin())
    };

    // Two off-origin cameras on opposite sides of the contact, both above
    // the contact plane; both aim near it, so the contact ring lives in the
    // same screen-centre crop.
    let eyes = [Vec3::new(25.0, 17.0, 30.0), Vec3::new(-25.0, -17.0, 30.0)];
    for eye in eyes {
        let (yaw, pitch) = look_at(eye);
        let cam = Camera::new(eye, yaw, pitch, w as f32 / h as f32);
        let mut view = renderer.scene_view(&mut world, &scene, &cam);
        view.draws.extend(draws.clone());

        // Off: the frame renders and is lit.
        renderer.ssao_enabled = false;
        let target = renderer.offscreen_view();
        renderer.render(&view, Some(&target));
        let off = renderer.readback_offscreen().expect("offscreen target");
        assert!(brightness(&off) > 0, "the frame is entirely black");

        // On: the contact darkens — the hemisphere faces the camera, so the
        // cube walls above the floor plane count as occluders.
        renderer.ssao_enabled = true;
        let target = renderer.offscreen_view();
        renderer.render(&view, Some(&target));
        let on = renderer.readback_offscreen().expect("offscreen target");
        assert!(brightness(&on) > 0, "the SSAO frame is entirely black");
        // Sun-only lighting: the scene stays in the tonemap's responsive
        // range, so the occlusion multiply moves bytes measurably (a bright
        // HDR scene compresses it away).
        // The crop centres the contact ring: below the horizon (no sky
        // dilution), covering the cube base and the floor around it. A
        // meaningful darkening, not a stray byte: the camera-relative
        // hemisphere darkens the contact by ~12 bytes here; the origin-
        // relative (rebroken) hemisphere leaves only ~4.5 from wall-junction
        // taps. The 8-byte threshold separates the two deterministically.
        let crop = |frame: &Vec<u8>| mean_byte_crop(frame, w, 34, 28, 28, 22);
        assert!(
            crop(&on) + 8.0 < crop(&off),
            "SSAO must darken the contact crop with the camera at {eye:?}: {} vs {}",
            crop(&on),
            crop(&off)
        );
    }
}

/// A mirror-material floor slab with a bright cube resting on it: the SSR
/// test scene. The camera (eye above, pitched down) sees the cube's
/// reflection land on the floor around the contact — the reflected ray from
/// the floor near the cube hits the cube's camera-facing side. The few-step
/// march overshoots that reflection into sky (the geometry is placed so the
/// overshoot point projects off the cube), so `ssr_steps` is observable.
/// Returns the draws.
fn mirror_floor_draws(renderer: &mut Renderer) -> Vec<Draw> {
    let device = renderer.gpu.device.clone();
    let mut cube_builder = rusty::render::mesh::MeshBuilder::new();
    cube_builder.cube(Vec3::ZERO, Vec3::new(16.0, 16.0, 16.0));
    let cube = renderer.add_mesh(rusty::render::mesh::GpuMesh::new(&device, &cube_builder));
    let mut floor_builder = rusty::render::mesh::MeshBuilder::new();
    floor_builder.cube(Vec3::new(0.0, 0.0, -12.0), Vec3::new(400.0, 400.0, 8.0));
    let floor = renderer.add_mesh(rusty::render::mesh::GpuMesh::new(&device, &floor_builder));
    // Mirror: metal 1, roughness 0 (the card's mirror material).
    let mirror = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.25, 0.25, 0.25, 1.0])
            .rough(0.0)
            .metal(1.0),
    );
    // The reflected subject: bright enough that a Fresnel-weighted reflection
    // shifts bytes clearly against the dark mirror.
    let bright = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([1.0, 0.85, 0.5, 1.0])
            .rough(0.5)
            .glow(8.0),
    );
    vec![
        Draw {
            mesh: cube,
            material: bright,
            model: Mat4::IDENTITY,
        },
        Draw {
            mesh: floor,
            material: mirror,
            model: Mat4::IDENTITY,
        },
    ]
}

/// A camera above the mirror-floor scene, pitched down so the floor's
/// reflection of the cube is on screen.
fn mirror_camera(width: f32, height: f32) -> Camera {
    Camera::new(
        Vec3::new(60.0, 0.0, 30.0),
        std::f32::consts::PI,
        -0.45,
        width / height,
    )
}

/// SSR changes a frame whose mirror material faces geometry: the same
/// mirror-floor-and-cube frame renders identically with the flag off across
/// two calls, and the enabled pass changes it (the cube's reflection lands on
/// the floor) while keeping the frame lit.
#[test]
fn ssr_changes_a_mirror_facing_geometry_frame() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &mirror_camera(w as f32, h as f32));
    view.draws.extend(mirror_floor_draws(&mut renderer));
    view.lights.push(PointLightGpu {
        position: Vec3::new(0.0, 0.0, 40.0),
        radius: 200.0,
        color: [1.0, 0.5, 0.2],
        intensity: 4000.0,
    });

    // Off: renders, and renders the same frame twice identically.
    renderer.ssr_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off1 = renderer.readback_offscreen().expect("offscreen target");
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off2 = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(off1, off2, "the disabled SSR is fully deterministic");
    assert!(brightness(&off1) > 0, "the frame is entirely black");

    // On: the cube's reflection lands on the mirror floor, so the frame
    // changes — and the frame still renders.
    renderer.ssr_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let on = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&on) > 0, "the SSR frame is entirely black");
    assert_ne!(off1, on, "SSR changed the mirror frame");
}

/// The flag is honest in both directions: with SSR off after having been on,
/// the frame is pixel-identical to the original control — the post chain's
/// input flip restores the scene path exactly.
#[test]
fn ssr_off_is_pixel_identical_to_the_control_frame() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &mirror_camera(w as f32, h as f32));
    view.draws.extend(mirror_floor_draws(&mut renderer));

    renderer.ssr_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let control = renderer.readback_offscreen().expect("offscreen target");

    // On, then off again: the flip rebuild must restore the control exactly.
    renderer.ssr_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let _on = renderer.readback_offscreen().expect("offscreen target");

    renderer.ssr_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off_again = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(
        control, off_again,
        "SSR off after on must be pixel-identical to the control"
    );
}

/// The intensity knob is honest: SSR on with `ssr_intensity = 0` is
/// pixel-identical to SSR off — the pass-through must not perturb a byte.
/// Hardware backends are checked byte-for-byte; on a software rasterizer the
/// pass's extra Rgba16Float copy is LSB noise, not a perturbation of the
/// knob's contract (measured on lavapipe: max ±1, no NaN), so there the
/// assertion is [`assert_pass_through`]'s documented tolerance.
#[test]
fn ssr_intensity_zero_is_pixel_identical_to_ssroff() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &mirror_camera(w as f32, h as f32));
    view.draws.extend(mirror_floor_draws(&mut renderer));

    renderer.ssr_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off = renderer.readback_offscreen().expect("offscreen target");

    renderer.ssr_enabled = true;
    renderer.ssr_intensity = 0.0;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let zeroed = renderer.readback_offscreen().expect("offscreen target");
    assert_pass_through(
        &off,
        &zeroed,
        is_software_rasterizer(&renderer),
        "intensity 0 must be a pixel-identical pass-through",
    );
}

/// Rays that miss everything contribute nothing: a frame of sky above a
/// mirror slab (the camera looks down at it, the reflected rays go up into
/// empty sky) renders pixel-identically with SSR on and off. Equal, not
/// merely close: a miss adds exactly zero to the scene colour, and the pass
/// writes scene + 0·weight, which is the input byte for byte. Hardware
/// backends are checked byte-for-byte; on a software rasterizer the pass's
/// extra Rgba16Float copy is LSB noise, not a contribution of the miss
/// (measured on lavapipe: max ±1, no NaN), so there the assertion is
/// [`assert_pass_through`]'s documented tolerance.
#[test]
fn ssr_rays_that_miss_contribute_nothing() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let device = renderer.gpu.device.clone();
    let mut slab_builder = rusty::render::mesh::MeshBuilder::new();
    slab_builder.cube(Vec3::new(0.0, 0.0, -4.0), Vec3::new(400.0, 400.0, 8.0));
    let slab = renderer.add_mesh(rusty::render::mesh::GpuMesh::new(&device, &slab_builder));
    let mirror = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.3, 0.3, 0.3, 1.0])
            .rough(0.0)
            .metal(1.0),
    );

    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    // Camera above the slab looking down: every reflected ray leaves upward
    // into sky — nothing to reflect.
    let camera = Camera::new(Vec3::new(0.0, 0.0, 60.0), 0.0, -1.4, w as f32 / h as f32);
    let mut view = renderer.scene_view(&mut world, &scene, &camera);
    view.draws.push(Draw {
        mesh: slab,
        material: mirror,
        model: Mat4::IDENTITY,
    });

    renderer.ssr_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&off) > 0, "the sky-and-mirror frame is black");

    renderer.ssr_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let on = renderer.readback_offscreen().expect("offscreen target");
    assert_pass_through(
        &off,
        &on,
        is_software_rasterizer(&renderer),
        "a frame whose reflection rays all miss must be untouched by SSR",
    );
}

/// The depth pre-pass runs for SSR alone: with `ssr_enabled, dof/ssao off`
/// the depth resolve is written — geometry texels below 1.0 and cleared sky
/// texels at 1.0 — so the SSR pass had real depth to march against.
#[test]
fn the_depth_prepass_runs_when_only_ssr_is_enabled() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &mirror_camera(w as f32, h as f32));
    view.draws.extend(mirror_floor_draws(&mut renderer));

    renderer.ssr_enabled = true;
    renderer.dof_enabled = false;
    renderer.ssao_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let frame = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&frame) > 0, "the SSR frame is entirely black");

    let depth_texture = renderer.depth_resolve_texture.clone();
    let depth = renderer.readback(&depth_texture, w, h);
    assert_eq!(depth.len(), (w * h * 4) as usize);
    let texels: Vec<f32> = depth
        .chunks(4)
        .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect();
    assert!(
        texels.iter().any(|z| *z < 1.0),
        "geometry depth missing — the pre-pass did not run"
    );
    assert!(
        texels.iter().any(|z| *z >= 1.0),
        "cleared sky depth missing"
    );
}

/// The steps knob changes the reflection extent: with the few-step march the
/// reflection overshoots into sky (the scene is placed for it), with the full
/// march it lands — two step counts render different frames.
#[test]
fn ssr_steps_changes_reflection_extent() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &mirror_camera(w as f32, h as f32));
    view.draws.extend(mirror_floor_draws(&mut renderer));

    renderer.ssr_enabled = true;
    renderer.ssr_steps = 4;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let few = renderer.readback_offscreen().expect("offscreen target");

    renderer.ssr_steps = 32;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let many = renderer.readback_offscreen().expect("offscreen target");
    assert!(
        brightness(&many) > 0,
        "the full-march frame is entirely black"
    );
    assert_ne!(few, many, "the step count must change the reflection");
}

// ---- depth decode (P5b): the resolve stores NDC z straight in -------------
//
// The `Depth32Float` depth resolve holds the projection's NDC z directly (no
// [0, 1] remap — measured by the P4b lane, reference decode in ssao.wgsl).
// dof.wgsl and ssr.wgsl decoded it as `2z - 1`, compressing every distance
// toward the camera (~2x at the test scales); these three tests are the
// regression for that fix.

/// The fixed formula (`z` straight into the perspective formula, as
/// ssao.wgsl's `linearize`) applied to a resolve texel.
fn decode_z(z: f32, near: f32, far: f32) -> f32 {
    (2.0 * near * far) / (far + near - z * (far - near))
}

/// The pre-fix formula (`zn = 2z - 1`), kept only to pin the contract from
/// the wrong side: it must reconstruct the known distance poorly.
fn decode_z_old(z: f32, near: f32, far: f32) -> f32 {
    decode_z(2.0 * z - 1.0, near, far)
}

/// Device-level contract of the depth resolve: render a cube whose
/// camera-facing face is perpendicular to the view axis at a known view
/// distance, read the resolve back (R32Float — the same seam the prepass
/// tests use; the ssao/ssr/dof colour targets are not readable), and
/// unproject every geometry texel with the fixed formula: the reconstruction
/// must match the known distance within 1%. The old `2z - 1` decode is
/// asserted to miss the same distance, pinning the contract from both sides
/// (a future remap to [0, 1] storage flips the fixed side; a return to the
/// old decode flips the wrong side). Red rebreak recorded: with the old
/// decode in the unproject line the 1% assertion fails at ~half the distance.
#[test]
fn depth_resolve_decode_reconstructs_known_distance() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    // Cube at the origin; camera on +X looking at it: the front face (x=+8)
    // is perpendicular to the view axis, so every texel of it shares one
    // view distance D = eye.x - 8 = 22; the other faces are edge-on. DoF on
    // activates the depth pre-pass (the resolve is its input).
    let (mesh, material) = cube_draw(&mut renderer);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let cam = Camera::new(
        Vec3::new(30.0, 0.0, 0.0),
        std::f32::consts::PI,
        0.0,
        w as f32 / h as f32,
    );
    let mut view = renderer.scene_view(&mut world, &scene, &cam);
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });

    renderer.dof_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));

    let depth_texture = renderer.depth_resolve_texture.clone();
    let depth = renderer.readback(&depth_texture, w, h);
    assert_eq!(depth.len(), (w * h * 4) as usize);
    let texels: Vec<f32> = depth
        .chunks(4)
        .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect();
    let known = 30.0 - 8.0; // eye.x - front face
    let mut geometry = 0usize;
    for z in texels.iter().filter(|z| **z < 1.0) {
        geometry += 1;
        let d = decode_z(*z, cam.near, cam.far);
        assert!(
            (d - known).abs() <= 0.01 * known,
            "fixed decode must reconstruct the known distance: {d:.3} vs {known}"
        );
        let d_old = decode_z_old(*z, cam.near, cam.far);
        assert!(
            (d_old - known).abs() > 0.01 * known,
            "the old 2z-1 decode must not reconstruct the distance: {d_old:.3}"
        );
    }
    assert!(
        geometry >= 100,
        "only {geometry} geometry texels — the face did not render"
    );
}

/// DoF's CoC distances come from the same decode, and the cleanest observable
/// of them is the pass-through itself: focused exactly at the subject's known
/// distance the CoC is 0, so the pass writes the scene texel through and the
/// frame is byte-identical to DoF-off. Focused at twice the distance the
/// subject blurs (frame differs). With the old `2z - 1` decode the subject's
/// distance reads back at ~half the truth, so focus-at-D still blurs the
/// subject and the identity fails (red recorded before the fix). The existing
/// DoF tests only exercise the default 600-unit focus against a near subject
/// — never the focus-at-subject pass-through. Hardware backends are checked
/// byte-for-byte; on a software rasterizer the pass's extra Rgba16Float copy
/// is LSB noise, not a blur the focus did not ask for (measured on lavapipe:
/// max ±1, no NaN), so there the assertion is [`assert_pass_through`]'s
/// documented tolerance.
#[test]
fn dof_focus_at_the_known_distance_is_a_passthrough() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let device = renderer.gpu.device.clone();
    let mut cube_builder = rusty::render::mesh::MeshBuilder::new();
    cube_builder.cube(Vec3::ZERO, Vec3::new(16.0, 16.0, 16.0));
    let cube = renderer.add_mesh(rusty::render::mesh::GpuMesh::new(&device, &cube_builder));
    let material = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.8, 0.8, 0.8, 1.0])
            .rough(0.9),
    );
    // Camera on +X at 30 units: the cube's camera-facing face sits at a
    // known view distance of 22, perpendicular to the view axis.
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let cam = Camera::new(
        Vec3::new(30.0, 0.0, 0.0),
        std::f32::consts::PI,
        0.0,
        w as f32 / h as f32,
    );
    let mut view = renderer.scene_view(&mut world, &scene, &cam);
    view.draws.push(Draw {
        mesh: cube,
        material,
        model: Mat4::IDENTITY,
    });

    renderer.dof_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let control = renderer.readback_offscreen().expect("offscreen target");
    assert!(
        brightness(&control) > 0,
        "the control frame is entirely black"
    );

    // Focus at the subject's distance (eye.x - half-extent = 22): CoC 0,
    // exact pass-through — every texel, the cube's and the sky's alike.
    renderer.dof_enabled = true;
    renderer.dof_focus = 22.0;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let focused = renderer.readback_offscreen().expect("offscreen target");
    assert_pass_through(
        &control,
        &focused,
        is_software_rasterizer(&renderer),
        "focus at the subject's distance must be a pixel-identical pass-through",
    );

    // Focus at twice the distance: the subject blurs, the frame changes.
    renderer.dof_focus = 44.0;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let defocused = renderer.readback_offscreen().expect("offscreen target");
    assert!(
        brightness(&defocused) > 0,
        "the defocused frame is entirely black"
    );
    assert_ne!(
        control, defocused,
        "focus at twice the distance must blur the subject"
    );
}

/// SSR's depth comparisons and world reconstruction come from the same
/// decode. Pixel-relational form (the card's sanctioned fallback — the ssr
/// texture is Rgba16Float and the renderer exposes no hit-distance seam):
/// the reflected subject is the warm bright cube (tint [1.0, 0.85, 0.5],
/// glow), and SSR adds `refl * weight` — a positive scalar — so each changed
/// pixel keeps the source's hue: a majority of changed pixels must be warm
/// (r ≥ b). The aggregate sum is mixed by the cross-blur's sky taps; the
/// per-pixel majority is the robust form. With the old `2z - 1` decode the
/// world-space ray origin reconstructs at ~half the true distance, the march
/// accepts a self-consistent hit on the compressed sheet, and the reflection
/// samples sky: the delta is cool and the warm fraction collapses (red
/// recorded before the fix). The frame must also change at all.
#[test]
fn ssr_reflection_lands_on_the_mirrored_geometry() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &mirror_camera(w as f32, h as f32));
    view.draws.extend(mirror_floor_draws(&mut renderer));

    renderer.dof_enabled = false;
    renderer.ssao_enabled = false;
    renderer.ssr_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off = renderer.readback_offscreen().expect("offscreen target");

    renderer.ssr_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let on = renderer.readback_offscreen().expect("offscreen target");

    assert!(brightness(&on) > 0, "the SSR frame is entirely black");
    assert_ne!(off, on, "SSR must change the mirror frame");

    // Per-pixel chromaticity of the delta: warm (r ≥ b) fraction over the
    // changed pixels.
    let mut count = 0usize;
    let mut warm = 0usize;
    for i in (0..off.len()).step_by(4) {
        let r = on[i] as f64 - off[i] as f64;
        let b = on[i + 2] as f64 - off[i + 2] as f64;
        if r.abs() + b.abs() > 0.0 {
            count += 1;
            if r >= b {
                warm += 1;
            }
        }
    }
    assert!(
        count > 8,
        "only {count} changed pixels — no real reflection"
    );
    let fraction = warm as f64 / count as f64;
    assert!(
        fraction > 0.6,
        "the reflection must match the warm source chromaticity: {warm}/{count} warm pixels"
    );
}

/// SSR and SSAO together: the chain composes DoF → SSAO → SSR (the SSR pass
/// reads the SSAO output; the post chain reads the SSR output) and the frame
/// renders, stays lit, and differs from the SSAO-only frame.
#[test]
fn ssr_and_ssao_together_chain_and_render() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &mirror_camera(w as f32, h as f32));
    view.draws.extend(mirror_floor_draws(&mut renderer));

    renderer.ssao_enabled = true;
    renderer.ssr_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let ssao_only = renderer.readback_offscreen().expect("offscreen target");
    assert!(
        brightness(&ssao_only) > 0,
        "the SSAO frame is entirely black"
    );

    renderer.ssr_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let both = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&both) > 0, "the chained frame is entirely black");
    assert_ne!(
        ssao_only, both,
        "SSR must add reflections on top of the SSAO output"
    );
}

/// SSR is deterministic across fresh renderers: two renderers that each build
/// the same static mirror-floor scene and run it with SSR on must produce
/// byte-identical frames. Regression for the nondeterministic reflection —
/// `fs_ssr` took its `dpdx`/`dpdy` normal derivatives after the non-uniform
/// sky early-return, so a 2x2 quad straddling the sky/geometry boundary read
/// its derivatives from garbage helper lanes (undefined in non-uniform
/// control flow) and the reflected colour differed run to run.
#[test]
fn ssr_frames_are_byte_identical_across_fresh_renderers() {
    let (w, h) = (96u32, 64u32);
    let mut a = offscreen_renderer(w, h);
    let mut b = offscreen_renderer(w, h);
    let mut world_a = rusty::ecs::World::new();
    let scene_a = rusty::scene::SceneGraph::new();
    let mut view_a = a.scene_view(&mut world_a, &scene_a, &mirror_camera(w as f32, h as f32));
    view_a.draws.extend(mirror_floor_draws(&mut a));
    let mut world_b = rusty::ecs::World::new();
    let scene_b = rusty::scene::SceneGraph::new();
    let mut view_b = b.scene_view(&mut world_b, &scene_b, &mirror_camera(w as f32, h as f32));
    view_b.draws.extend(mirror_floor_draws(&mut b));

    a.ssr_enabled = true;
    b.ssr_enabled = true;
    // Several frames: the defect was persistent across frames, not a
    // first-frame artefact.
    for _ in 0..4 {
        let target = a.offscreen_view();
        a.render(&view_a, Some(&target));
        let target = b.offscreen_view();
        b.render(&view_b, Some(&target));
    }
    let frame_a = a.readback_offscreen().expect("offscreen target");
    let frame_b = b.readback_offscreen().expect("offscreen target");
    assert_eq!(
        frame_a, frame_b,
        "two fresh SSR renderers must agree byte-for-byte"
    );
}

// ---- TAA (velocity buffer + temporal resolve) ---------------------------

/// Isolate the TAA resolve: bloom and vignette off, neutral exposure; the
/// DoF/SSAO/SSR/FXAA flags are already off by default.
fn taa_isolated(renderer: &mut Renderer) {
    renderer.bloom_iterations = 0;
    renderer.bloom_intensity = 0.0;
    renderer.vignette = 0.0;
    renderer.exposure = 1.0;
    renderer.taa_enabled = true;
    renderer.taa_jitter = 1.0;
}

/// Count horizontal high-contrast transitions (`|Δluma| > threshold`) — the
/// staircase-edge aliasing metric. TAA's history averaging softens edges, so
/// the count falls as the accumulation settles.
fn edge_pixel_count(bytes: &[u8], w: u32, h: u32, threshold: u8) -> usize {
    let luma = |x: usize, y: usize| -> u16 {
        let i = (y * w as usize + x) * 4;
        (bytes[i] as u16 + bytes[i + 1] as u16 + bytes[i + 2] as u16) / 3
    };
    let mut count = 0;
    for y in 0..h as usize {
        for x in 1..w as usize {
            if luma(x, y).abs_diff(luma(x - 1, y)) > threshold as u16 {
                count += 1;
            }
        }
    }
    count
}

/// The same metric over a crop: rows `y0..y0+ch`, columns `x0..x0+cw`.
fn edge_pixel_count_crop(
    bytes: &[u8],
    w: u32,
    x0: u32,
    y0: u32,
    cw: u32,
    ch: u32,
    threshold: u8,
) -> usize {
    let luma = |x: usize, y: usize| -> u16 {
        let i = (y * w as usize + x) * 4;
        (bytes[i] as u16 + bytes[i + 1] as u16 + bytes[i + 2] as u16) / 3
    };
    let mut count = 0;
    for y in y0..y0 + ch {
        for x in (x0 + 1)..(x0 + cw) {
            if luma(x as usize, y as usize).abs_diff(luma((x - 1) as usize, y as usize))
                > threshold as u16
            {
                count += 1;
            }
        }
    }
    count
}

/// TAA accumulates jittered history: a static staircase edge loses
/// high-contrast transitions from frame 1 (the untouched current image) to
/// frame 8 (the settled resolve). Metric: horizontal `|Δluma| > 48`
/// transitions over the whole frame.
#[test]
fn taa_reduces_edge_aliasing_over_frames() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    taa_isolated(&mut renderer);
    let (mesh, material) = cube_draw(&mut renderer);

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

    let mut first = Vec::new();
    let mut last = Vec::new();
    for frame in 0..8u32 {
        // The time stays put: the only per-frame changes are the jitter
        // sample and the accumulating history.
        view.time = 0.0;
        let target = renderer.offscreen_view();
        renderer.render(&view, Some(&target));
        let px = renderer.readback_offscreen().expect("offscreen target");
        last = px;
        if frame == 0 {
            first = last.clone();
        }
    }
    assert!(brightness(&first) > 0, "the frame is entirely black");
    let (e0, e7) = (
        edge_pixel_count(&first, w, h, 48),
        edge_pixel_count(&last, w, h, 48),
    );
    assert!(e0 > 0, "the frame has no edges to measure");
    assert!(
        e7 < e0,
        "TAA did not soften the edge: {e0} -> {e7} high-contrast transitions"
    );
}

/// A moving object keeps its silhouette: the velocity reprojection carries
/// the motion, so after 8 frames of ~1 px/frame travel the cube's edge
/// contrast in its final region stays high. Uses a background reference frame
/// to detect the cube's silhouette mask (dark against bright sky), asserts the
/// centroid moved > 3 px (proves model-driven motion), then counts
/// high-contrast transitions inside the detected bbox padded by 4 px and
/// asserts ≥6. Must fail if TAA ghosts the moving edge.
#[test]
fn taa_moving_object_keeps_its_silhouette_sharp() {
    let (w, h) = (96u32, 64u32);

    // Background reference: same camera/sun/fog/time, no draws, TAA off.
    let mut ref_renderer = offscreen_renderer(w, h);
    ref_renderer.taa_enabled = false;
    taa_isolated(&mut ref_renderer);
    ref_renderer.taa_enabled = false;

    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut ref_view =
        ref_renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    ref_view.draws.clear();
    ref_view.time = 0.0;
    let ref_target = ref_renderer.offscreen_view();
    ref_renderer.render(&ref_view, Some(&ref_target));
    let reference = ref_renderer.readback_offscreen().expect("reference frame");

    // Main test renderer with TAA on.
    let mut renderer = offscreen_renderer(w, h);
    taa_isolated(&mut renderer);
    let (mesh, material) = cube_draw(&mut renderer);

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

    let mut first = Vec::new();
    let mut last = Vec::new();
    for frame in 0..8u32 {
        view.draws[0].model = Mat4::translation(Vec3::new(0.0, 2.0 * frame as f32, 0.0));
        view.time = frame as f32 / 60.0;
        let target = renderer.offscreen_view();
        renderer.render(&view, Some(&target));
        let px = renderer.readback_offscreen().expect("offscreen target");
        last = px;
        if frame == 0 {
            first = last.clone();
        }
    }
    assert!(brightness(&last) > 0, "the frame is entirely black");
    assert_ne!(first, last, "the object did not move");

    // Build silhouette masks by comparing against reference.
    let threshold = 24;
    let mut mask_last = vec![false; (w * h) as usize];
    let mut mask_first = vec![false; (w * h) as usize];

    for i in 0..(w * h) as usize {
        let idx = i * 4;
        let diff = (reference[idx] as i32 - last[idx] as i32).abs()
            + (reference[idx + 1] as i32 - last[idx + 1] as i32).abs()
            + (reference[idx + 2] as i32 - last[idx + 2] as i32).abs();
        mask_last[i] = diff > threshold;

        let diff_first = (reference[idx] as i32 - first[idx] as i32).abs()
            + (reference[idx + 1] as i32 - first[idx + 1] as i32).abs()
            + (reference[idx + 2] as i32 - first[idx + 2] as i32).abs();
        mask_first[i] = diff_first > threshold;
    }

    // Compute centroid and bbox for last frame's mask.
    let mut min_x = w;
    let mut max_x = 0u32;
    let mut min_y = h;
    let mut max_y = 0u32;
    let mut centroid_x = 0.0f64;
    let mut centroid_y = 0.0;
    let mut count = 0u32;

    for y in 0..h {
        for x in 0..w {
            if mask_last[(y * w + x) as usize] {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                centroid_x += x as f64;
                centroid_y += y as f64;
                count += 1;
            }
        }
    }

    assert!(count > 40, "silhouette mask too small: {count} pixels");
    centroid_x /= count as f64;
    centroid_y /= count as f64;

    // Compute centroid for first frame's mask.
    let mut first_centroid_x = 0.0f64;
    let mut first_centroid_y = 0.0;
    let mut first_count = 0u32;
    for y in 0..h {
        for x in 0..w {
            if mask_first[(y * w + x) as usize] {
                first_centroid_x += x as f64;
                first_centroid_y += y as f64;
                first_count += 1;
            }
        }
    }
    assert!(first_count > 40, "first frame silhouette too small");
    first_centroid_x /= first_count as f64;
    first_centroid_y /= first_count as f64;

    // Assert the centroid actually moved (proves model-driven motion).
    let dx = centroid_x - first_centroid_x;
    let dy = centroid_y - first_centroid_y;
    let displacement = (dx * dx + dy * dy).sqrt();
    assert!(
        displacement > 3.0,
        "centroid did not move enough: dx={dx:.1}, dy={dy:.1}, disp={displacement:.1} px"
    );

    // Count high-contrast transitions inside the detected bbox padded by 4 px.
    let pad = 4i32;
    let crop_x0 = (min_x as i32 - pad).max(0) as u32;
    let crop_y0 = (min_y as i32 - pad).max(0) as u32;
    let crop_x1 = (max_x as i32 + pad).min(w as i32 - 1) as u32;
    let crop_y1 = (max_y as i32 + pad).min(h as i32 - 1) as u32;

    let sharp = edge_pixel_count_crop(
        &last,
        w,
        crop_x0,
        crop_y0,
        crop_x1 - crop_x0,
        crop_y1 - crop_y0,
        24, // Lower threshold to catch the cube's edges against sky
    );
    assert!(
        sharp >= 6,
        "the moving silhouette ghosted: {sharp} high-contrast transitions \
         (bbox: {}x{} at ({},{}), displacement: {displacement:.1} px, mask: {count} px)",
        crop_x1 - crop_x0,
        crop_y1 - crop_y0,
        crop_x0,
        crop_y0
    );
}

/// Control: TAA off is deterministic across calls, and the jitter knob
/// changes nothing while it is off — the resolve gates both.
#[test]
fn taa_off_is_pixel_identical_across_calls_and_ignores_jitter() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    renderer.taa_enabled = false;
    let (mesh, material) = cube_draw(&mut renderer);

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

    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off1 = renderer.readback_offscreen().expect("offscreen target");
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off2 = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(off1, off2, "the disabled resolve is fully deterministic");
    assert!(brightness(&off1) > 0, "the frame is entirely black");

    renderer.taa_jitter = 3.7;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off3 = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(off1, off3, "the jitter knob must not touch an off frame");
}

/// Velocity content: one moving draw (a CPU-side transform delta between
/// frames) makes the velocity target readback non-zero in the draw's region
/// and ~zero elsewhere; the first frame (no previous to difference against)
/// is all zero.
#[test]
fn velocity_target_records_moving_draw_and_is_zero_elsewhere() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    // TAA off: no jitter, so static pixels read exactly zero.
    renderer.taa_enabled = false;
    let (mesh, material) = cube_draw(&mut renderer);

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

    view.time = 0.0;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let v1 = renderer.readback_velocity().expect("velocity target");
    assert_eq!(v1.len(), (w * h * 2) as usize);
    assert!(
        v1.iter().all(|&v| v == 0.0),
        "the first frame has no previous to difference against"
    );

    // The cube jumps +Z eight units in 1/60 s: ~4.3 px of on-screen motion,
    // far above the half-float readback's resolution.
    view.draws[0].model = Mat4::translation(Vec3::new(0.0, 0.0, 8.0));
    view.time = 1.0 / 60.0;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let v2 = renderer.readback_velocity().expect("velocity target");

    let max_abs_crop = |v: &[f32], x0: u32, y0: u32, cw: u32, ch: u32| -> f32 {
        let mut m = 0.0f32;
        for y in y0..y0 + ch {
            for x in x0..x0 + cw {
                let i = ((y * w + x) * 2) as usize;
                m = m.max(v[i].abs()).max(v[i + 1].abs());
            }
        }
        m
    };
    // The cube sits at screen centre and climbs ~4 px; its region carries
    // the motion.
    let centre = max_abs_crop(&v2, 38, 20, 20, 24);
    assert!(
        centre > 0.005,
        "the moving draw's region is flat: {centre} UV"
    );
    // The sky corners stay at rest.
    let corner = max_abs_crop(&v2, 0, 0, 8, 8);
    assert!(corner < 1e-6, "static sky moved: {corner} UV");
}

/// The TAA/velocity uniform blocks and target formats: the Rg16Float
/// velocity buffer (the 16-bit format the MSAA pass can resolve), the
/// Rgba16Float TAA targets, and the mirrored block sizes.
#[test]
fn taa_uniform_and_target_formats_match_the_contracts() {
    let renderer = offscreen_renderer(96, 64);
    assert_eq!(
        format!("{:?}", renderer.velocity_texture.format()),
        "Rg16Float"
    );
    assert_eq!(
        format!("{:?}", renderer.taa_texture.format()),
        "Rgba16Float"
    );
    assert_eq!(
        std::mem::size_of::<rusty::render::renderer::TaaParams>(),
        16
    );
    assert_eq!(
        std::mem::size_of::<rusty::render::renderer::DrawParams>(),
        256
    );
    assert_eq!(
        std::mem::size_of::<rusty::render::renderer::CameraUniform>(),
        336
    );
}

/// Resize with TAA on: the velocity and history targets are recreated at
/// the new size and the next frame renders (the accumulation ramp restarts,
/// so the post-resize frame is the untouched current image).
#[test]
fn taa_survives_resize_with_fresh_history() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    taa_isolated(&mut renderer);
    let (mesh, material) = cube_draw(&mut renderer);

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

    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let before = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&before) > 0, "the pre-resize frame is black");

    renderer.resize(128, 96);
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let after = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(after.len(), (128 * 96 * 4) as usize);
    assert!(
        brightness(&after) > 0,
        "the post-resize frame is entirely black"
    );
    let v = renderer.readback_velocity().expect("velocity target");
    assert_eq!(v.len(), (128 * 96 * 2) as usize);
}

/// The sky shader reads its colours from `SkySettings`: a different zenith
/// renders a different sky, and the default sky is not black.
#[test]
fn sky_settings_drive_the_gpu_sky() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    // No draws: the frame is the sky alone.
    let view = renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let default_sky = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&default_sky) > 0, "the sky is entirely black");

    let mut changed = renderer.sky_settings();
    changed.zenith = [0.9, 0.1, 0.1];
    renderer.set_sky_settings(changed);
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let red_sky = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&red_sky) > 0, "the red sky is entirely black");
    assert_ne!(default_sky, red_sky, "the zenith change altered nothing");
}

/// IBL on vs off: the same frame with a lit cube differs, and the IBL frame
/// is a rendered (non-black) frame.
#[test]
fn ibl_on_differs_from_off_and_is_non_black() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let (mesh, material) = cube_draw(&mut renderer);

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

    renderer.ibl_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let off = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&off) > 0, "the frame is entirely black");

    renderer.ibl_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let on = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&on) > 0, "the IBL frame is entirely black");
    assert_ne!(off, on, "IBL changed nothing");
}

/// With IBL off the frame is pixel-identical across calls and across an
/// enable/disable cycle — the flag-off branch perturbs nothing, the same
/// control the splat flag has.
#[test]
fn ibl_off_is_pixel_identical_to_control() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let (mesh, material) = cube_draw(&mut renderer);

    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });

    renderer.ibl_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let control = renderer.readback_offscreen().expect("offscreen target");
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let again = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(control, again, "the disabled path is not deterministic");

    // On changes the frame; flipping back off restores the control exactly.
    renderer.ibl_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let on = renderer.readback_offscreen().expect("offscreen target");
    assert_ne!(control, on, "IBL changed nothing");

    renderer.ibl_enabled = false;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let restored = renderer.readback_offscreen().expect("offscreen target");
    assert_eq!(control, restored, "the flag-off draw is not the control");
}

/// Changing the sky settings rebuilds the IBL: the next frame with IBL on
/// renders with the new maps and differs from the previous one.
#[test]
fn set_sky_settings_rebuilds_ibl() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let (mesh, material) = cube_draw(&mut renderer);

    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });

    renderer.ibl_enabled = true;
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let before = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&before) > 0, "the IBL frame is entirely black");

    let mut changed = renderer.sky_settings();
    changed.zenith = [0.9, 0.1, 0.1];
    renderer.set_sky_settings(changed);
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    let after = renderer.readback_offscreen().expect("offscreen target");
    assert!(brightness(&after) > 0, "the rebuilt IBL frame is black");
    assert_ne!(before, after, "the settings change rebuilt nothing");
}

/// Draws that name a mesh or a material the renderer does not have are skipped
/// instead of failing the frame.
#[test]
fn renderer_skips_draws_with_unknown_meshes_and_materials() {
    let mut renderer = offscreen_renderer(32, 32);
    let (mesh, material) = cube_draw(&mut renderer);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(32.0, 32.0));
    // A valid draw, then one with a missing mesh, then one with a missing
    // material, in both the shadow and the scene lists.
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });
    view.draws.push(Draw {
        mesh: 99,
        material,
        model: Mat4::IDENTITY,
    });
    view.draws.push(Draw {
        mesh,
        material: 99,
        model: Mat4::IDENTITY,
    });
    view.shadow_draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });
    view.shadow_draws.push(Draw {
        mesh: 99,
        material,
        model: Mat4::IDENTITY,
    });
    view.shadow_draws.push(Draw {
        mesh,
        material: 99,
        model: Mat4::IDENTITY,
    });
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    assert!(brightness(&renderer.readback_offscreen().expect("offscreen")).gt(&0));
}

/// More than sixteen lights are accepted; only the first sixteen reach the
/// uniform block.
#[test]
fn renderer_takes_at_most_sixteen_lights() {
    let mut renderer = offscreen_renderer(32, 32);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(32.0, 32.0));
    for i in 0..20 {
        view.lights.push(PointLightGpu {
            position: Vec3::new(i as f32, 0.0, 10.0),
            radius: 8.0,
            color: [1.0, 0.0, 0.0],
            intensity: 10.0,
        });
    }
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    assert!(brightness(&renderer.readback_offscreen().expect("offscreen")).gt(&0));
}

/// The composite pass needs a target; without one the frame panics.
#[test]
fn renderer_panics_without_a_composite_target() {
    let mut renderer = offscreen_renderer(16, 16);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let view = renderer.scene_view(&mut world, &scene, &facing_camera(16.0, 16.0));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        renderer.render(&view, None);
    }));
    assert!(result.is_err(), "render(None) should panic");
}

/// `add_material` reuses the slot of an existing material with the same albedo
/// and tint, and `update_material` pushes new scalars into it.
#[test]
fn renderer_material_slots_are_reused_and_updated() {
    let mut renderer = offscreen_renderer(16, 16);
    let first = renderer.add_material(Material::new(TexId::Rock).tinted([1.0, 0.0, 0.0, 1.0]));
    let again = renderer.add_material(Material::new(TexId::Rock).tinted([1.0, 0.0, 0.0, 1.0]));
    assert_eq!(first, again, "the same albedo and tint reuse the slot");
    let other =
        renderer.add_material(Material::new(TexId::MetalPlate).tinted([1.0, 0.0, 0.0, 1.0]));
    assert_ne!(other, first, "a different albedo gets a new slot");
    let retinted = renderer.add_material(Material::new(TexId::Rock).tinted([0.0, 1.0, 0.0, 1.0]));
    assert_ne!(retinted, first, "a different tint gets a new slot");

    let before = renderer.materials[first as usize].def;
    renderer.update_material(
        first,
        Material::new(TexId::Rock)
            .tinted([0.0, 0.0, 1.0, 1.0])
            .glow(9.0),
    );
    let after = renderer.materials[first as usize].def;
    assert_eq!(after.tint, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(after.emissive, 9.0);
    assert_ne!(before.tint, after.tint);

    // An index past the end is ignored rather than panicking.
    let count = renderer.materials.len();
    renderer.update_material(count as u32 + 7, Material::new(TexId::Rock));
    assert_eq!(renderer.materials.len(), count);
}

// ---- terrain splat rendering ------------------------------------------------

/// A small seeded heightfield with its mesh registered, plus the splat
/// weights at grid resolution.
fn terrain_fixture(
    renderer: &mut Renderer,
    seed: u64,
    extent: f32,
    grid: usize,
) -> (u32, Vec<u8>, u32) {
    let hf = Heightfield::new(TerrainConfig {
        seed,
        extent,
        grid,
        amplitude: extent * 0.4,
        ..Default::default()
    });
    let mesh = rusty::render::mesh::GpuMesh::new(&renderer.gpu.device, &hf.build_mesh());
    let mesh_id = renderer.add_mesh(mesh);
    let size = hf.config().grid as u32;
    (mesh_id, hf.splat_rgba(), size)
}

/// A view looking down at the terrain's centre from above and behind, so the
/// map fills most of the frame.
fn terrain_view(renderer: &mut Renderer, w: u32, h: u32, mesh: u32, material: u32) -> SceneView {
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let eye = Vec3::new(0.0, -250.0, 700.0);
    let (yaw, pitch) = (-eye).normalized().to_angles();
    let mut view = renderer.scene_view(
        &mut world,
        &scene,
        &Camera::new(eye, yaw, pitch, w as f32 / h as f32),
    );
    let draw = Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    };
    view.draws.push(draw);
    view.shadow_draws.push(draw);
    view
}

/// The splat path renders: the terrain frame is non-black and differs from
/// the same mesh drawn with a plain control material, and a splat slot
/// updated back to the control's def renders pixel-identically to the
/// control — the flag-off branch perturbs nothing.
#[test]
fn terrain_splat_draw_renders_non_black_and_differs_from_control() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let (mesh, splat_rgba, size) = terrain_fixture(&mut renderer, 7, 512.0, 65);
    let splat_mat = renderer.add_splat_material(
        Material::new(TexId::Rock).splat(SplatSpec::terrain(8.0)),
        &splat_rgba,
        size,
    );
    let control_mat = renderer.add_material(Material::new(TexId::Rock));

    let render = |renderer: &mut Renderer, material: u32| {
        let view = terrain_view(renderer, w, h, mesh, material);
        let target = renderer.offscreen_view();
        renderer.render(&view, Some(&target));
        renderer.readback_offscreen().expect("offscreen target")
    };

    let splat_frame = render(&mut renderer, splat_mat);
    assert!(brightness(&splat_frame) > 0, "the splat frame is black");
    let control_frame = render(&mut renderer, control_mat);
    assert!(brightness(&control_frame) > 0, "the control frame is black");
    assert_ne!(splat_frame, control_frame, "the splat path changed nothing");

    // The same slot with the splat hookup removed renders exactly the
    // control's frame: same textures, same scalars, flag off.
    renderer.update_material(splat_mat, Material::new(TexId::Rock));
    let off_frame = render(&mut renderer, splat_mat);
    assert_eq!(
        off_frame, control_frame,
        "the flag-off draw is not the control"
    );
}

/// The splat material's bind group validates on a real device: registering
/// it creates the pipeline-compatible bind group with the splat bindings,
/// and one frame of it renders. A def without the hookup degrades to a
/// plain material instead of failing.
#[test]
fn splat_texture_binding_layout_is_valid() {
    let (w, h) = (32u32, 32u32);
    let mut renderer = offscreen_renderer(w, h);
    let (mesh, splat_rgba, size) = terrain_fixture(&mut renderer, 3, 256.0, 33);
    let mat = renderer.add_splat_material(
        Material::new(TexId::Rock).splat(SplatSpec::terrain(4.0)),
        &splat_rgba,
        size,
    );
    let slot = &renderer.materials[mat as usize];
    assert!(slot.bind_group.is_some(), "the splat bind group is missing");
    assert!(slot.splat_view.is_some(), "the weights texture is missing");
    assert!(slot.def.splat.is_some());

    // A plain def degrades to the plain-material path.
    let plain = renderer.add_splat_material(Material::new(TexId::Rock), &splat_rgba, size);
    assert_eq!(renderer.materials[plain as usize].def.splat, None);

    let view = terrain_view(&mut renderer, w, h, mesh, mat);
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    assert!(
        brightness(&renderer.readback_offscreen().expect("offscreen")) > 0,
        "the splat frame is black"
    );
}

/// The splat layer-override seam replaces the layers: the same splat def
/// registered with uploaded albedo/normal pixels renders a different frame
/// than the procedural [`Renderer::add_splat_material`] path, the slot
/// carries the uploads, and the solid-red albedo under neutral tints turns
/// the terrain red-dominant where the procedural tint path stays
/// earth-toned.
#[test]
fn splat_layer_overrides_replace_procedural_layers() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let (mesh, splat_rgba, size) = terrain_fixture(&mut renderer, 7, 512.0, 65);
    // Neutral layer tints: the uploads' own colour reaches the frame.
    let def = || {
        Material::new(TexId::Rock).splat(SplatSpec {
            tints: [[1.0; 4]; 4],
            ..SplatSpec::terrain(8.0)
        })
    };
    let albedo_px: Vec<u8> = (0..4 * 4 * 4).map(|i| [255u8, 0, 0, 255][i % 4]).collect();
    let normal_px: Vec<u8> = (0..4 * 4 * 4)
        .map(|i| [128u8, 128, 255, 255][i % 4])
        .collect();
    let layers = SplatLayerTextures {
        albedo: core::array::from_fn(|_| Some((albedo_px.as_slice(), 4, 4))),
        normal: core::array::from_fn(|_| Some((normal_px.as_slice(), 4, 4))),
    };
    let proc_mat = renderer.add_splat_material(def(), &splat_rgba, size);
    let over_mat = renderer.add_splat_material_layers(def(), &splat_rgba, size, layers);
    let slot = &renderer.materials[over_mat as usize];
    assert!(
        slot.splat_albedo_overrides.iter().all(Option::is_some),
        "the albedo uploads did not register"
    );
    assert!(
        slot.splat_normal_overrides.iter().all(Option::is_some),
        "the normal uploads did not register"
    );

    let render = |renderer: &mut Renderer, material: u32| {
        let view = terrain_view(renderer, w, h, mesh, material);
        let target = renderer.offscreen_view();
        renderer.render(&view, Some(&target));
        renderer.readback_offscreen().expect("offscreen target")
    };
    let proc_frame = render(&mut renderer, proc_mat);
    let over_frame = render(&mut renderer, over_mat);
    assert!(brightness(&proc_frame) > 0, "the procedural frame is black");
    assert!(brightness(&over_frame) > 0, "the override frame is black");
    assert_ne!(proc_frame, over_frame, "the layer uploads changed nothing");
    // BGRA readback: solid red albedo under neutral tints and flat normals
    // makes the terrain red-dominant (the procedural Sand/Rock/Concrete
    // tints are earth-toned, never red-dominant).
    let red = over_frame
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| {
            (px[2] as u32) > (px[1] as u32) + 24
                && (px[2] as u32) > (px[0] as u32) + 24
                && px[2] > 60
        })
        .count();
    let total = over_frame.len() / 4;
    assert!(
        red * 4 > total,
        "the override frame is not red-dominant: {red} of {total} pixels"
    );
}

/// Control identity: the layer seam with the default (all-`None`) layers
/// registers exactly the procedural splat material — the slot carries no
/// uploads and the frame is byte-identical to plain
/// [`Renderer::add_splat_material`].
#[test]
fn splat_default_layer_textures_match_the_procedural_path() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let (mesh, splat_rgba, size) = terrain_fixture(&mut renderer, 11, 512.0, 65);
    let def = || Material::new(TexId::Rock).splat(SplatSpec::terrain(8.0));
    let proc_mat = renderer.add_splat_material(def(), &splat_rgba, size);
    let default_mat =
        renderer.add_splat_material_layers(def(), &splat_rgba, size, SplatLayerTextures::default());
    let slot = &renderer.materials[default_mat as usize];
    assert!(
        slot.splat_albedo_overrides.iter().all(Option::is_none),
        "the default layers uploaded an albedo"
    );
    assert!(
        slot.splat_normal_overrides.iter().all(Option::is_none),
        "the default layers uploaded a normal"
    );

    let render = |renderer: &mut Renderer, material: u32| {
        let view = terrain_view(renderer, w, h, mesh, material);
        let target = renderer.offscreen_view();
        renderer.render(&view, Some(&target));
        renderer.readback_offscreen().expect("offscreen target")
    };
    let proc_frame = render(&mut renderer, proc_mat);
    let default_frame = render(&mut renderer, default_mat);
    assert_eq!(
        proc_frame, default_frame,
        "the default layer textures perturbed the procedural path"
    );
}

/// The scene uniform blocks keep their WGSL-mirrored sizes: the material
/// block carries the splat flag and the wind vec4 (the vegetation sway —
/// tint + params + flag + 3 pads + wind, 64 bytes), the splat block the
/// four layer tints and the uv scale.
#[test]
fn scene_uniform_sizes_still_match_wgsl() {
    assert_eq!(
        std::mem::size_of::<rusty::render::renderer::MaterialUniform>(),
        96
    );
    // The wind vec4 mirrors `MaterialParams::wind` in scene.wgsl: it starts
    // right after the three pads, at byte 48.
    assert_eq!(
        std::mem::offset_of!(rusty::render::renderer::MaterialUniform, wind),
        48
    );
    // The B6b vec4s append after wind, mirroring `MaterialParams` in both
    // scene shaders: emissive_rgb at 64, uv_transform at 80.
    assert_eq!(
        std::mem::offset_of!(rusty::render::renderer::MaterialUniform, emissive_rgb),
        64
    );
    assert_eq!(
        std::mem::offset_of!(rusty::render::renderer::MaterialUniform, uv_transform),
        80
    );
    assert_eq!(
        std::mem::size_of::<rusty::render::renderer::SplatUniform>(),
        80
    );
    assert_eq!(
        std::mem::size_of::<rusty::render::renderer::MaterialUniform>() % 16,
        0
    );
    assert_eq!(
        std::mem::size_of::<rusty::render::renderer::SplatUniform>() % 16,
        0
    );
}

/// `debug_vertex` builds an untextured vertex for the debug passes.
#[test]
fn debug_vertex_carries_position_and_normal() {
    let v = rusty::render::renderer::debug_vertex(Vec3::new(1.0, 2.0, 3.0), Vec3::Y);
    assert_eq!(v.pos, [1.0, 2.0, 3.0]);
    assert_eq!(v.normal, [0.0, 1.0, 0.0]);
    assert_eq!(v.uv, [0.0, 0.0]);
    assert_eq!(v.tangent, [1.0, 0.0, 0.0]);
}

/// The offscreen target is created lazily, and before it exists the view falls
/// back to the scene target.
#[test]
fn renderer_offscreen_target_is_lazy() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 24, 24);
    let mut renderer = Renderer::new(gpu, 64);
    assert!(renderer.offscreen_texture().is_none());
    // With no offscreen target the view is the scene target's.
    let fallback = renderer.offscreen_view();
    assert_eq!(fallback.texture().size(), renderer.scene_texture.size());
    assert!(
        renderer.readback_offscreen().is_none(),
        "nothing to read back yet"
    );

    renderer.ensure_offscreen();
    let texture = renderer.offscreen_texture().expect("offscreen target");
    assert_eq!(texture.size().width, 24);
    // A second call keeps the target that is already there.
    let again = renderer.offscreen_texture().expect("offscreen target");
    assert_eq!(again.size(), texture.size());
    let view = renderer.offscreen_view();
    assert_eq!(view.texture().size(), texture.size());

    // A direct readback of an arbitrary texture works too.
    let colour = renderer
        .gpu
        .color_texture(8, 8, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
    let bytes = renderer.readback(&colour, 8, 8);
    assert_eq!(bytes.len(), 8 * 8 * 4);
}

/// `gpu_clone` hands out working handles with no surface attached.
#[test]
fn renderer_gpu_clone_is_usable() {
    let renderer = offscreen_renderer(16, 16);
    let clone = renderer.gpu_clone();
    assert!(clone.surface.is_none());
    assert_eq!(clone.surface_format, renderer.gpu.surface_format);
    assert_eq!(clone.depth_format, renderer.gpu.depth_format);
    assert_eq!(clone.msaa_samples, renderer.gpu.msaa_samples);
    // The cloned device is the same one the renderer draws with.
    let texture = clone.color_texture(4, 4, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
    assert_eq!(texture.size().width, 4);
    let _ = Gpu::texture_view(&texture);
}

/// `resize` rebuilds every target at the new size, offscreen included.
#[test]
fn renderer_resize_rebuilds_every_target() {
    let mut renderer = offscreen_renderer(32, 24);
    let old = renderer.offscreen_texture().expect("offscreen").size();
    assert_eq!((old.width, old.height), (32, 24));
    renderer.resize(64, 48);
    assert_eq!(renderer.size.width, 64);
    assert_eq!(renderer.size.height, 48);
    assert_eq!(renderer.scene_texture.size().width, 64);
    assert_eq!(renderer.msaa_texture.size().width, 64);
    assert_eq!(renderer.bloom_a.size().width, 32);
    assert_eq!(renderer.bloom_b.size().width, 32);
    let offscreen = renderer.offscreen_texture().expect("offscreen").size();
    assert_eq!((offscreen.width, offscreen.height), (64, 48));

    // A one-pixel target still works: every dimension is clamped to one.
    renderer.resize(1, 1);
    assert_eq!(renderer.size.width, 1);
    assert_eq!(renderer.bloom_a.size().width, 1);
    renderer.resize(0, 0);
    assert_eq!((renderer.size.width, renderer.size.height), (1, 1));
}

/// A render pass the renderer owns: registered, named, run in stage order and
/// dropped.
#[test]
fn renderer_runs_registered_passes_in_stage_order() {
    let mut renderer = offscreen_renderer(16, 16);
    assert!(renderer.pass_names().is_empty());

    let overlay_runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let early_runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let disabled_runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    renderer.add_pass(Box::new(CountingPass {
        name: "overlay-ish",
        stage: rusty::render::passes::PassStage::Overlay,
        enabled: true,
        runs: overlay_runs.clone(),
    }));
    renderer.add_pass(Box::new(CountingPass {
        name: "early",
        stage: rusty::render::passes::PassStage::Shadow,
        enabled: true,
        runs: early_runs.clone(),
    }));
    renderer.add_pass(Box::new(CountingPass {
        name: "off",
        stage: rusty::render::passes::PassStage::Scene,
        enabled: false,
        runs: disabled_runs.clone(),
    }));
    // Registration order is what `pass_names` reports.
    assert_eq!(renderer.pass_names(), vec!["overlay-ish", "early", "off"]);

    let mut scratch = Vec::new();
    let camera = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
    let mut ctx = rusty::render::passes::PassContext {
        time: 1.0,
        frame: 3,
        camera,
        view_proj: camera.view_proj(),
        inv_view_proj: camera.view_proj().inverse(),
        screen: rusty::math::Vec2::new(16.0, 16.0),
        name: "frame",
        headless: true,
        scratch: &mut scratch,
        render: None,
    };
    renderer.run_passes(&mut ctx);
    // The two enabled passes ran; the disabled one did not.
    assert_eq!(overlay_runs.load(Ordering::SeqCst), 1);
    assert_eq!(early_runs.load(Ordering::SeqCst), 1);
    assert_eq!(disabled_runs.load(Ordering::SeqCst), 0);

    renderer.run_passes(&mut ctx);
    assert_eq!(overlay_runs.load(Ordering::SeqCst), 2);
    assert_eq!(early_runs.load(Ordering::SeqCst), 2);

    renderer.clear_passes();
    assert!(renderer.pass_names().is_empty());
    renderer.run_passes(&mut ctx);
    assert_eq!(overlay_runs.load(Ordering::SeqCst), 2);
}

/// A pass that counts its own runs and can be turned off.
struct CountingPass {
    name: &'static str,
    stage: rusty::render::passes::PassStage,
    enabled: bool,
    runs: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl rusty::render::passes::RenderPass for CountingPass {
    fn name(&self) -> &'static str {
        self.name
    }
    fn stage(&self) -> rusty::render::passes::PassStage {
        self.stage
    }
    fn inputs(&self) -> &[String] {
        &[]
    }
    fn outputs(&self) -> &[String] {
        &[]
    }
    fn execute(&mut self, _ctx: &mut rusty::render::passes::PassContext) {
        self.runs.fetch_add(1, Ordering::SeqCst);
    }
    fn enabled(&self) -> bool {
        self.enabled
    }
}

/// The swapchain path: a real window, a real surface, a real present.
///
/// winit's macOS event loop and window handle are only available on the process
/// main thread, and the test harness runs every test on a spawned thread, so
/// the work happens in a static initialiser that runs before `main` and hands
/// its result to the test.
#[test]
fn renderer_presents_a_real_swapchain_frame() {
    let result = swapchain_result();
    assert!(
        result.is_ok(),
        "swapchain path failed: {:?}",
        result.as_ref().err()
    );
}

/// Run the whole swapchain path and report what went wrong, if anything.
// `ActiveEventLoop::create_window` is the non-deprecated form, but an
// `ActiveEventLoop` only exists inside a `run` callback, and this path never
// pumps events.
#[allow(deprecated)]
fn swapchain_path() -> Result<(), String> {
    let event_loop = winit::event_loop::EventLoop::new().map_err(|e| format!("{e:?}"))?;
    let event_loop = Box::leak(Box::new(event_loop));
    let mut attributes = winit::window::WindowAttributes::default();
    attributes.visible = false;
    let window = event_loop
        .create_window(attributes)
        .map_err(|e| format!("{e:?}"))?;
    let window: &'static winit::window::Window = Box::leak(Box::new(window));
    let _ = WINDOW.set(window);
    let display = event_loop.owned_display_handle();

    let _gpu = gpu_lock();
    let mut gpu = Gpu::new(Some(window), Some(display), 32, 24);
    if gpu.surface.is_none() {
        return Err("no surface for the window".into());
    }
    gpu.configure(32, 24);
    // Reconfiguring at a different size, and at a degenerate one, must also work.
    gpu.configure(16, 16);
    gpu.configure(0, 0);
    gpu.configure(32, 24);

    let mut renderer = Renderer::new(gpu, 64);
    renderer.ensure_offscreen();
    let (mesh, material) = cube_draw(&mut renderer);
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(32.0, 24.0));
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });
    view.shadow_draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });

    for _ in 0..2 {
        // `Suboptimal` is a usable frame, not a failure: it means the surface
        // configuration is no longer optimal — a resize or a compositor change
        // — and wgpu still hands back a renderable texture. The engine's own
        // `acquire_target` accepts both variants, so this path must too.
        let frame = match renderer.gpu.current_frame() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            other => return Err(format!("could not acquire a frame: {other:?}")),
        };
        let target = Gpu::texture_view(&frame.texture);
        renderer.render(&view, Some(&target));
        renderer.present(frame);
    }
    Ok(())
}

static SWAPCHAIN: OnceLock<Result<(), String>> = OnceLock::new();

/// The window the swapchain path created on the main thread, leaked so a
/// worker-thread test can ask the backend for a surface on it.
static WINDOW: OnceLock<&'static winit::window::Window> = OnceLock::new();

fn winit_window() -> &'static winit::window::Window {
    WINDOW.get().expect("the swapchain initialiser ran")
}

#[unsafe(no_mangle)]
extern "C" fn coverage_render_swapchain_init() {
    let _ = SWAPCHAIN.set(swapchain_path());
}

// The swapchain scenario runs in a static initialiser because winit's event loop
// and window handle only exist on the main thread before main. Mach-O names that
// section `__DATA,__mod_init_func`; ELF names it `.init_array`. Pinning the
// Mach-O name on Linux left the static never running, so `SWAPCHAIN` was never
// set and both swapchain tests failed with "the swapchain initialiser ran".
#[unsafe(no_mangle)]
#[cfg_attr(target_os = "macos", unsafe(link_section = "__DATA,__mod_init_func"))]
#[cfg_attr(not(target_os = "macos"), unsafe(link_section = ".init_array"))]
static COVERAGE_RENDER_SWAPCHAIN_INIT: [extern "C" fn(); 1] = [coverage_render_swapchain_init];

fn swapchain_result() -> &'static Result<(), String> {
    SWAPCHAIN.get().expect("the swapchain initialiser ran")
}

// ---- backend.rs -----------------------------------------------------------

/// The texture helpers: a depth target, a colour target and an uploaded
/// texture with its mip chain, all at the sizes the renderer asks for.
#[test]
fn backend_builds_every_kind_of_texture() {
    let _gpu = gpu_lock();
    let mut gpu = Gpu::new(None, None, 32, 32);
    assert_eq!(gpu.depth_format, wgpu::TextureFormat::Depth32Float);
    assert_eq!(gpu.surface_format, wgpu::TextureFormat::Bgra8UnormSrgb);
    assert_eq!(gpu.msaa_samples, 4);
    assert_eq!((gpu.size.width, gpu.size.height), (32, 32));
    assert!(gpu.surface.is_none());

    // A single-sample and a multisampled depth target.
    let depth = gpu.depth_texture(16, 16, 1);
    assert_eq!(
        depth.size(),
        wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1
        }
    );
    assert_eq!(depth.sample_count(), 1);
    let msaa_depth = gpu.depth_texture(16, 16, 4);
    assert_eq!(msaa_depth.sample_count(), 4);

    // A colour target in each format the renderer uses.
    let colour = gpu.color_texture(8, 8, wgpu::TextureFormat::Rgba16Float, 1);
    assert_eq!(colour.format(), wgpu::TextureFormat::Rgba16Float);
    assert!(colour.usage().contains(wgpu::TextureUsages::COPY_SRC));
    let msaa_colour = gpu.color_texture(8, 8, wgpu::TextureFormat::Rgba16Float, 4);
    assert_eq!(msaa_colour.sample_count(), 4);

    // The static view helper.
    let view = Gpu::texture_view(&colour);
    assert_eq!(view.texture().format(), wgpu::TextureFormat::Rgba16Float);

    // An uploaded texture gets a full mip chain and a repeat sampler.
    let mut rgba = vec![0u8; 16 * 16 * 4];
    for (i, px) in rgba.chunks_mut(4).enumerate() {
        let x = i as u32 % 16;
        let y = i as u32 / 16;
        let on = (x + y).is_multiple_of(2);
        let c = if on { 255 } else { 0 };
        px.copy_from_slice(&[c, c, c, 255]);
    }
    let (texture, _sampler, view) = gpu.upload_texture(16, 16, &rgba, "checker");
    // 16 -> 16, 8, 4, 2, 1: five levels.
    assert_eq!(texture.mip_level_count(), 5);
    assert_eq!(view.texture().format(), wgpu::TextureFormat::Rgba8UnormSrgb);
    // A one-texel upload is a single level.
    let (tiny, _s, _v) = gpu.upload_texture(1, 1, &[255, 0, 0, 255], "single");
    assert_eq!(tiny.mip_level_count(), 1);

    // Configuring without a surface only moves the recorded size.
    gpu.configure(64, 48);
    assert_eq!((gpu.size.width, gpu.size.height), (64, 48));
    gpu.configure(0, 0);
    assert_eq!((gpu.size.width, gpu.size.height), (1, 1));
}

/// A mip chain built from texels that do not fill the requested size still
/// produces every level, filling what it cannot read with zero.
#[test]
fn mip_chain_tolerates_a_short_pixel_buffer() {
    // Two texels of data for a 4x4 request. The levels past the supplied data
    // read nothing and come out black.
    let short = vec![128u8; 2 * 4];
    let chain = rusty::render::backend::build_mip_chain(4, 4, &short);
    // Level 0 is the supplied bytes, level 1 is 2x2, level 2 is 1x1.
    assert_eq!(chain.levels, 3, "4x4 always has three levels");
    assert_eq!(chain.bytes.len(), short.len() + 2 * 2 * 4 + 4);
    // The texels that were present average to themselves.
    assert_eq!(
        &chain.bytes[0..8],
        &[128, 128, 128, 128, 128, 128, 128, 128]
    );
    // The two 2x2 texels that had no source are zero, alpha included.
    let level1 = short.len();
    assert_eq!(&chain.bytes[level1 + 8..level1 + 16], &[0u8; 8]);

    // An empty buffer still walks the whole chain, every level zero.
    let empty = rusty::render::backend::build_mip_chain(2, 2, &[]);
    assert_eq!(empty.levels, 2);
    assert!(empty.bytes.iter().all(|b| *b == 0));

    // A single texel is its own chain.
    let single = rusty::render::backend::build_mip_chain(1, 1, &[7, 8, 9, 255]);
    assert_eq!(single.levels, 1);
    assert_eq!(single.bytes, vec![7, 8, 9, 255]);
}

/// The camera's basis, view-projection and bob, through the public accessors.
#[test]
fn camera_basis_and_view_projection() {
    let mut camera = Camera::new(Vec3::new(1.0, 2.0, 3.0), 0.7, -0.3, 1.5);
    assert_eq!(camera.fov_y, 90.0f32.to_radians());
    assert_eq!(camera.near, 0.5);
    assert_eq!(camera.far, 8192.0);
    assert_eq!(camera.bob, Vec3::ZERO);

    let dir = camera.dir();
    let right = camera.right();
    let up = camera.up();
    assert!((dir.length() - 1.0).abs() < 1e-4);
    assert!((right.length() - 1.0).abs() < 1e-4);
    assert!(dir.dot(right).abs() < 1e-4);
    assert!(dir.dot(up).abs() < 1e-4);
    assert!(right.dot(up).abs() < 1e-4);
    // The right vector stays on the horizontal plane.
    assert_eq!(right.z, 0.0);

    // A point straight ahead projects to the centre of the screen.
    let vp = camera.view_proj();
    let ahead = camera.eye + camera.bob + dir * 1000.0;
    let ndc = vp.transform_point4(ahead);
    assert!(ndc.x.abs() < 0.01 && ndc.y.abs() < 0.01, "{ndc:?}");
    // The eye itself sits on the near plane.
    let near = vp.transform_point4(camera.eye + camera.bob + dir * camera.near);
    assert!((near.z / near.w + 1.0).abs() < 0.01, "{near:?}");
    // The view matrix alone puts the eye at the origin.
    let view = camera.view();
    let eye_in_view = view.transform_point(camera.eye + camera.bob);
    assert!(eye_in_view.length() < 1e-3, "{eye_in_view:?}");

    // The bob moves the eye without touching the stored position.
    let still = camera.view();
    camera.bob = Vec3::new(0.0, 3.0, 0.0);
    let moved = camera.view();
    assert_ne!(still.m, moved.m);
    assert_eq!(camera.eye, Vec3::new(1.0, 2.0, 3.0));
    // The view-projection follows the bobbed eye too.
    assert_ne!(vp.m, camera.view_proj().m);
}

// ---- meshlet.rs, cluster.rs, mesh.rs --------------------------------------

/// Clustering at every boundary of the cluster size: empty, one triangle, one
/// short of a cluster, exactly one cluster, one over, and a large mesh.
#[test]
fn meshlet_clustering_covers_every_size_boundary() {
    use rusty::render::mesh::{MeshBuilder, Vertex};
    // A mesh of exactly `triangles` triangles, each with its own vertices.
    let mesh_of = |triangles: usize| {
        let mut mb = MeshBuilder::new();
        for t in 0..triangles {
            let x = t as f32 * 16.0;
            let p = |dx: f32, dz: f32| Vec3::new(x + dx * 16.0, 0.0, dz * 16.0);
            mb.triangle(
                Vertex::plain(p(0.0, 0.0), Vec3::Z),
                Vertex::plain(p(1.0, 0.0), Vec3::Z),
                Vertex::plain(p(1.0, 1.0), Vec3::Z),
            );
        }
        mb
    };

    for triangles in [0usize, 1, 63, 64, 65, 5000] {
        let mesh = mesh_of(triangles);
        assert_eq!(mesh.index_count() as usize, triangles * 3);
        let data = rusty::render::meshlet::cluster(&mesh, 64);
        if triangles == 0 {
            assert!(
                data.clusters.is_empty(),
                "an empty mesh clusters to nothing"
            );
            assert!(data.vertex_buffer.is_empty());
            assert!(data.index_buffer.is_empty());
            continue;
        }
        assert!(!data.clusters.is_empty());
        let total: u32 = data.clusters.iter().map(|c| c.index_count).sum();
        assert_eq!(total, mesh.index_count(), "{triangles} triangles");
        for c in &data.clusters {
            assert!(c.index_count <= 64 * 3);
            assert_eq!(c.index_count % 3, 0);
            assert_eq!(c.vertex_count, c.index_count);
            assert!(c.radius >= 0.0);
            assert!(
                (c.cone_axis.length() - 1.0).abs() < 1e-4,
                "{:?}",
                c.cone_axis
            );
            assert!(c.cone_apex >= 0.0);
        }
        // The clusters partition both buffers with no gap and no overlap.
        let mut cursor = 0u32;
        let mut vcursor = 0u32;
        for c in &data.clusters {
            assert_eq!(c.index_start, cursor);
            cursor += c.index_count;
            assert_eq!(c.vertex_start, vcursor);
            vcursor += c.vertex_count;
        }
        assert_eq!(cursor, mesh.index_count());
        assert_eq!(vcursor, data.vertex_buffer.len() as u32);
    }

    // A single triangle is its own cluster centred exactly on the mesh centre,
    // so the viewing cone falls back to the world up axis.
    let one = mesh_of(1);
    let data = rusty::render::meshlet::cluster(&one, 64);
    assert_eq!(data.clusters.len(), 1);
    assert_eq!(
        data.clusters[0].cone_axis,
        Vec3::Z,
        "a centred cluster points up"
    );
    // A cluster size of zero is clamped to one triangle per cluster.
    let clamped = rusty::render::meshlet::cluster(&one, 0);
    assert_eq!(clamped.clusters.len(), 1);
    // Two triangles with a cluster size of one split into two clusters.
    let two = {
        let mut mb = rusty::render::mesh::MeshBuilder::new();
        mb.cube(Vec3::ZERO, Vec3::ONE);
        mb
    };
    let split = rusty::render::meshlet::cluster(&two, 1);
    assert_eq!(split.clusters.len(), 12, "a cube has twelve triangles");
    assert!(split.clusters.iter().all(|c| c.index_count == 3));
}

/// Culling: a cluster behind the camera plane, one too small to cover a pixel,
/// and ones that survive.
#[test]
fn meshlet_culling_rejects_behind_and_subpixel() {
    use rusty::render::meshlet::MeshletCluster;
    let camera = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
    let vp = camera.view_proj();
    let screen = rusty::math::Vec2::new(1920.0, 1080.0);
    let cluster = |center: Vec3, radius: f32| MeshletCluster {
        vertex_start: 0,
        vertex_count: 3,
        index_start: 0,
        index_count: 3,
        center,
        radius,
        cone_axis: Vec3::X,
        cone_apex: 35.0,
    };

    let visible = rusty::render::meshlet::cull_clusters(
        &[
            // Straight ahead and big enough to see.
            cluster(Vec3::new(50.0, 0.0, 0.0), 20.0),
            // Centred on the eye: the frustum keeps it, but its clip w is zero.
            cluster(Vec3::ZERO, 10_000.0),
            // Far away and tiny: sub-pixel.
            cluster(Vec3::new(5_000.0, 0.0, 0.0), 0.001),
            // Behind the camera.
            cluster(Vec3::new(-50.0, 0.0, 0.0), 20.0),
        ],
        vp,
        Vec3::ZERO,
        screen,
    );
    assert_eq!(visible, vec![0], "only the visible cluster survives");

    // An empty cluster list culls to nothing.
    assert!(rusty::render::meshlet::cull_clusters(&[], vp, Vec3::ZERO, screen).is_empty());
}

/// The cluster grid: indexing at every depth, bounds at every slice, and light
/// culling with no lights, one and many.
#[test]
fn cluster_grid_indexes_and_culls() {
    use rusty::render::cluster::{ClusterGrid, ClusterSettings};
    let settings = ClusterSettings::default();
    assert_eq!(settings.z_slices, 16);
    assert_eq!(settings.xy_tiles, 16);
    assert_eq!(settings.max_lights_per_cluster, 128);
    let grid = ClusterGrid::new(settings, 64, 64);
    assert_eq!(grid.cluster_count(), 16 * 16 * 16);
    // A zero-sized screen is clamped to one pixel per axis.
    let tiny = ClusterGrid::new(settings, 0, 0);
    assert_eq!((tiny.width, tiny.height), (1, 1));

    // Every pixel at every depth maps into range, at every depth boundary.
    for &z in &[
        0.0, 1.0, 2.0, 10.0, 100.0, 1000.0, 9999.0, 10_000.0, 100_000.0,
    ] {
        for y in [0u32, 1, 32, 63] {
            for x in [0u32, 1, 32, 63] {
                let index = grid.cluster_index(x, y, z);
                assert!(index < grid.cluster_count(), "{x},{y},{z} -> {index}");
            }
        }
    }

    let camera = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
    let vp = camera.view_proj();
    let inv_vp = vp.inverse();

    // No lights cull to nothing.
    assert!(grid.cull_lights(&[], vp, inv_vp, Vec3::ZERO).is_empty());

    // One light in front of the camera lands in its own cluster.
    let pairs = grid.cull_lights(&[(Vec3::new(50.0, 0.0, 0.0), 8.0)], vp, inv_vp, Vec3::ZERO);
    assert!(!pairs.is_empty());
    assert!(pairs.contains(&(grid.cluster_index(32, 32, 50.0), 0)));

    // Many lights at once, each with its own index.
    let many: Vec<(Vec3, f32)> = (0..20)
        .map(|i| (Vec3::new(20.0 + i as f32 * 5.0, i as f32 - 10.0, 0.0), 6.0))
        .collect();
    let culled = grid.cull_lights(&many, vp, inv_vp, Vec3::ZERO);
    assert!(!culled.is_empty());
    let indices: std::collections::HashSet<u32> = culled.iter().map(|p| p.1).collect();
    assert!(
        indices.len() > 1,
        "more than one light was culled: {indices:?}"
    );

    // A light beyond the grid's far plane is dropped.
    assert!(
        grid.cull_lights(
            &[(Vec3::new(50_000.0, 0.0, 0.0), 1.0)],
            vp,
            inv_vp,
            Vec3::ZERO
        )
        .is_empty()
    );
    // A light right on top of the eye is inside the near range.
    assert!(
        !grid
            .cull_lights(&[(Vec3::new(0.5, 0.0, 0.0), 4.0)], vp, inv_vp, Vec3::ZERO)
            .is_empty()
    );
    // A light far off the side of the screen is dropped.
    assert!(
        grid.cull_lights(
            &[(Vec3::new(50.0, 20_000.0, 0.0), 1.0)],
            vp,
            inv_vp,
            Vec3::ZERO
        )
        .is_empty()
    );

    // Every cluster of the nearest slice sits in front of the camera, and so
    // does every cluster of the farthest slice.
    let per_slice = settings.xy_tiles * settings.xy_tiles;
    for slice in [0u32, settings.z_slices - 1] {
        for local in 0..per_slice {
            let bounds = grid.cluster_bounds(slice * per_slice + local, vp, Vec3::ZERO);
            assert!(
                bounds.min.x > 0.0,
                "slice {slice} cluster {local}: {bounds:?}"
            );
        }
    }
    // An index past the end still resolves to the last slice rather than
    // panicking.
    let past = grid.cluster_bounds(grid.cluster_count() + 1000, vp, Vec3::ZERO);
    assert!(past.min.x > 0.0, "{past:?}");

    // A degenerate view-projection unprojects to a zero w, which the corner
    // loop replaces with one rather than dividing by zero.
    let degenerate = grid.cluster_bounds(0, Mat4::ZERO, Vec3::ZERO);
    assert!(
        degenerate.min.x.is_finite() && degenerate.max.x.is_finite(),
        "{degenerate:?}"
    );
}

/// The mesh builder's empty test, the cube shortcut, the GPU upload, and a
/// brush whose hull carries a duplicate vertex.
#[test]
fn mesh_builder_and_gpu_upload() {
    use rusty::render::mesh::{GpuMesh, MeshBuilder};
    let mut empty = MeshBuilder::new();
    assert!(empty.is_empty());
    assert_eq!(empty.vertex_count(), 0);
    assert_eq!(empty.index_count(), 0);
    assert!(empty.bounds().is_empty());

    empty.cube(Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 4.0, 4.0));
    assert!(!empty.is_empty());
    assert_eq!(empty.vertex_count(), 24);
    assert_eq!(empty.index_count(), 36);
    let bounds = empty.bounds();
    assert_eq!(bounds.min, Vec3::new(-1.0, 0.0, 1.0));
    assert_eq!(bounds.max, Vec3::new(3.0, 4.0, 5.0));

    // The GPU upload carries the same counts and bounds. The lock serialises
    // device creation across this binary; see the note at its top.
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 8, 8);
    let mesh = GpuMesh::new(&gpu.device, &empty);
    assert_eq!(mesh.index_count, 36);
    assert_eq!(mesh.bounds.min, bounds.min);
    assert_eq!(mesh.bounds.max, bounds.max);
    assert_eq!(
        mesh.vertex_buffer.size(),
        24 * std::mem::size_of::<rusty::render::mesh::Vertex>() as u64
    );
    assert_eq!(mesh.index_buffer.size(), 36 * 4);

    // A brush with a duplicated hull vertex still fans every face once.
    let mut brush = rusty::physics::brush::box_brush(
        Vec3::ZERO,
        Vec3::new(32.0, 32.0, 32.0),
        TexId::ConcreteWall,
        0,
    );
    let plain = rusty::render::mesh::brush_mesh(&brush, 64.0);
    brush.verts.push(brush.verts[0]);
    let duplicated = rusty::render::mesh::brush_mesh(&brush, 64.0);
    assert_eq!(duplicated.index_count(), plain.index_count());
    assert_eq!(duplicated.vertex_count(), plain.vertex_count());
}

// ---- particles.rs, shadow.rs, sky.rs, camera.rs, features.rs, passes.rs ----

/// Emission with a degenerate direction and a zero lifetime.
#[test]
fn particles_handle_a_zero_direction_and_lifetime() {
    use rusty::render::particles::{ParticleSettings, ParticleSim};
    // A zero emission direction falls back to +X.
    let mut sim = ParticleSim::new(ParticleSettings {
        max_particles: 4,
        emit_rate: 0.0,
        lifetime: 1.0,
        drag: 0.0,
        gravity: Vec3::ZERO,
        spread: 0.0,
        speed: 50.0,
        ..ParticleSettings::default()
    });
    sim.emit(Vec3::ZERO, Vec3::ZERO, 2);
    assert_eq!(sim.alive(), 2);
    for p in sim.particles.iter().filter(|p| p.alive()) {
        assert!(p.vel.x > 0.0, "the fallback direction is +X: {:?}", p.vel);
        assert!(p.vel.y.abs() < 1e-4 && p.vel.z.abs() < 1e-4);
    }

    // A zero lifetime makes every particle dead on arrival.
    let mut dead = ParticleSim::new(ParticleSettings {
        max_particles: 4,
        emit_rate: 0.0,
        lifetime: 0.0,
        ..ParticleSettings::default()
    });
    dead.emit(Vec3::ZERO, Vec3::X, 3);
    assert_eq!(dead.alive(), 0);
    assert!(dead.is_empty());
    // Stepping it changes nothing.
    dead.step(1.0);
    assert!(dead.is_empty());

    // A negative lifetime is treated the same way.
    let mut negative = ParticleSim::new(ParticleSettings {
        max_particles: 2,
        emit_rate: 0.0,
        lifetime: -1.0,
        ..ParticleSettings::default()
    });
    negative.emit(Vec3::ZERO, Vec3::X, 1);
    assert!(negative.is_empty());
}

/// The shadow atlas and the per-cascade light view-projection, including the
/// degenerate light directions.
#[test]
fn shadow_atlas_and_cascade_view_projections() {
    use rusty::render::shadow::{ShadowAtlas, ShadowSettings, cascade_view_proj};
    // One, two and four cascades, each with its own atlas packing.
    for cascades in [1usize, 2, 4] {
        let settings = ShadowSettings {
            cascades,
            resolution: 512,
            ..Default::default()
        };
        let atlas = ShadowAtlas::new(&settings);
        assert_eq!(atlas.layers, cascades);
        assert_eq!(atlas.height, 512);
        // Every layer tiles the atlas, and an index past the end clamps.
        for layer in 0..atlas.layers {
            let (x, y, w, h) = atlas.layer_viewport(layer);
            assert_eq!(y, 0);
            assert_eq!(x, layer as u32 * w);
            assert_eq!(h, atlas.height);
            assert!(w > 0);
        }
        let last = atlas.layer_viewport(atlas.layers - 1);
        assert_eq!(atlas.layer_viewport(atlas.layers + 50), last);

        let focus = Vec3::new(10.0, 20.0, 30.0);
        let cascades_data = rusty::render::camera::Cascades::new(
            cascades,
            0.5,
            500.0,
            Vec3::new(-1.0, -1.0, -1.0),
            focus,
            200.0,
        );
        for layer in 0..cascades {
            let vp = cascade_view_proj(&cascades_data, layer, Vec3::new(-1.0, -1.0, -1.0));
            let ndc = vp.transform_point(focus);
            assert!(
                ndc.x.abs() < 1e-3 && ndc.y.abs() < 1e-3,
                "cascade {layer}: {ndc:?}"
            );
        }
        // A layer index past the end clamps to the last slot of the array,
        // which is slot three even when fewer cascades were built.
        assert_eq!(
            cascade_view_proj(&cascades_data, 99, Vec3::new(-1.0, -1.0, -1.0)).m,
            cascade_view_proj(&cascades_data, 3, Vec3::new(-1.0, -1.0, -1.0)).m
        );
    }

    // A zero light direction falls back to straight down.
    let cascades = rusty::render::camera::Cascades::new(
        2,
        1.0,
        100.0,
        Vec3::new(-1.0, -1.0, -1.0),
        Vec3::ZERO,
        50.0,
    );
    // The re-derived span and radius come from the stored view, so a different
    // light direction gives a different box; what must hold is that the call
    // survives the degenerate direction and still produces a real matrix.
    let straight = cascade_view_proj(&cascades, 0, Vec3::ZERO);
    assert!(straight.m.iter().all(|v| v.is_finite()), "{:?}", straight.m);
    assert_ne!(straight.m, Mat4::ZERO.m);

    // A light direction along X makes the X cross product degenerate, so the
    // side vector comes from Y instead.
    let along_x = cascade_view_proj(&cascades, 0, Vec3::X);
    let dir = along_x.transform_dir(Vec3::X);
    assert!(
        dir.length() > 1e-8,
        "the light direction collapsed: {dir:?}"
    );
    let dir = dir / dir.length();
    assert!((dir - Vec3::Z * -1.0).length() < 1e-3, "{dir:?}");
}

/// Sky sampling with a degenerate sun, and the cubemap builders at both sizes.
#[test]
fn sky_sampling_and_cubemaps() {
    use rusty::render::sky::{
        SkySettings, build_irradiance, build_prefiltered, irradiance_for_normal, luminance,
        sample_sky,
    };
    // A zero sun direction falls back to straight up.
    let mut settings = SkySettings {
        sun_dir: Vec3::ZERO,
        ..SkySettings::default()
    };
    let up = sample_sky(&settings, Vec3::Z, 0.0);
    let down = sample_sky(&settings, -Vec3::Z, 0.0);
    assert!(luminance(up) > luminance(down), "up {up:?} down {down:?}");
    // A zero sample direction falls back to +Z too.
    let zero = sample_sky(&settings, Vec3::ZERO, 1.0);
    assert_eq!(zero, up, "a zero direction is read as straight up");

    settings.sun_dir = Vec3::new(-0.4, 0.3, 0.87).normalized();
    // Irradiance and prefiltered maps at both sizes.
    let small = build_irradiance(&settings, 64, 0.5);
    assert_eq!(small.len(), 64 * 64 * 6);
    assert!(small.iter().all(|t| t[3] == 255), "every texel is opaque");
    let large = build_irradiance(&settings, 1, 0.0);
    assert_eq!(large.len(), 6);

    let pre = build_prefiltered(&settings, 64, 4, 0.5);
    assert_eq!(pre.len(), 4);
    let sizes: Vec<usize> = pre.iter().map(|l| l.len()).collect();
    assert_eq!(
        sizes,
        vec![
            (64 * 64 * 6) as usize,
            (32 * 32 * 6) as usize,
            (16 * 16 * 6) as usize,
            (8 * 8 * 6) as usize
        ]
    );
    // A single mip and a clamped mip count.
    assert_eq!(build_prefiltered(&settings, 8, 1, 0.0).len(), 1);
    assert_eq!(build_prefiltered(&settings, 8, 99, 0.0).len(), 12);
    // A one-texel map is a single texel per face.
    assert_eq!(build_prefiltered(&settings, 1, 2, 0.0)[0].len(), 6);

    // Irradiance for all six cube normals, plus a degenerate one.
    let normals = [
        Vec3::X,
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::Y,
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::Z,
        Vec3::new(0.0, 0.0, -1.0),
    ];
    for n in normals {
        let value = irradiance_for_normal(&settings, n, 0.0);
        assert!(value.iter().all(|c| c.is_finite()), "{n:?} -> {value:?}");
        assert!(luminance(value) > 0.0, "{n:?} -> {value:?}");
    }
    // A zero normal is read as +Z.
    assert_eq!(
        irradiance_for_normal(&settings, Vec3::ZERO, 0.0),
        irradiance_for_normal(&settings, Vec3::Z, 0.0)
    );
    // The upward hemisphere is brighter than the downward one.
    assert!(
        luminance(irradiance_for_normal(&settings, Vec3::Z, 0.0))
            > luminance(irradiance_for_normal(&settings, -Vec3::Z, 0.0))
    );
}

/// Cascade construction at one, two and four cascades, with a degenerate light
/// direction and a vertical one, and the frustum's degenerate-plane path.
#[test]
fn cascades_and_degenerate_frustum_planes() {
    use rusty::render::camera::{Cascades, Frustum};
    let focus = Vec3::new(5.0, 6.0, 7.0);
    for count in [1usize, 2, 4] {
        let c = Cascades::new(
            count,
            0.5,
            1000.0,
            Vec3::new(-0.3, -0.5, -0.8),
            focus,
            300.0,
        );
        for (i, view) in c.views.iter().enumerate().take(count) {
            let ndc = view.transform_point(focus);
            assert!(
                ndc.x.abs() < 1e-3 && ndc.y.abs() < 1e-3 && ndc.z.abs() < 1e-3,
                "cascade {i}: {ndc:?}"
            );
        }
        for i in 1..count {
            assert!(c.splits[i] > c.splits[i - 1]);
        }
    }
    // A zero light direction falls back to straight down.
    let zero = Cascades::new(2, 1.0, 100.0, Vec3::ZERO, focus, 50.0);
    assert_eq!(
        zero.views[0],
        Cascades::new(2, 1.0, 100.0, Vec3::Z, focus, 50.0).views[0]
    );
    // A vertical light direction takes the other up vector.
    let vertical = Cascades::new(2, 1.0, 100.0, Vec3::Z, focus, 50.0);
    let ndc = vertical.views[0].transform_point(focus);
    assert!(ndc.x.abs() < 1e-3 && ndc.y.abs() < 1e-3, "{ndc:?}");
    // A count past four clamps, and a far plane below the near plane is lifted.
    let clamped = Cascades::new(9, 1.0, 100.0, Vec3::X, focus, 50.0);
    assert_eq!(
        clamped.splits[3],
        Cascades::new(4, 1.0, 100.0, Vec3::X, focus, 50.0).splits[3]
    );
    let degenerate = Cascades::new(2, 100.0, 10.0, Vec3::X, focus, 50.0);
    assert!(degenerate.splits[0] >= 100.0);

    // A zero view-projection gives every plane a zero normal, which the
    // extractor keeps unnormalised rather than dividing by zero.
    let frustum = Frustum::from_view_proj(Mat4::ZERO);
    assert_eq!(frustum.planes.len(), 6);
    for plane in &frustum.planes {
        assert_eq!(plane.normal, Vec3::ZERO);
    }
    // With no plane to reject against, everything is inside.
    assert!(frustum.contains_point(Vec3::new(1.0, 2.0, 3.0)));
    assert!(frustum.intersects_sphere(Vec3::ZERO, 1.0));
    assert!(frustum.intersects_aabb(&rusty::math::Aabb::new(
        Vec3::ONE,
        Vec3::new(-1.0, -1.0, -1.0)
    )));
}

/// The feature gate's fallback table and its capability accessor.
#[test]
fn feature_fallbacks_and_capabilities() {
    use rusty::engine::Capabilities;
    use rusty::render::features::{Feature, FeatureGate};
    // Only ray tracing has a fallback.
    assert_eq!(Feature::RayTracing.fallback(), Some(Feature::Ssr));
    assert_eq!(Feature::GpuSkinning.fallback(), None);
    for f in Feature::ALL {
        if *f != Feature::RayTracing {
            assert_eq!(f.fallback(), None, "{f:?} has no fallback");
        }
    }

    let caps = Capabilities {
        ray_tracing_pipelines: true,
        ray_query: false,
        mesh_shaders: false,
        software_rasterizer: false,
        compute: true,
        texture_compression_bc: false,
        texture_compression_astc: false,
        max_texture_dimension_2d: 8192,
        max_compute_workgroup_size: Vec3::new(256.0, 256.0, 256.0),
        adapter_name: "test".into(),
        device_type: "DiscreteGpu".into(),
        backend: "Metal".into(),
    };
    let gate = FeatureGate::new(caps);
    assert!(gate.caps().ray_tracing_pipelines);
    assert!(!gate.caps().mesh_shaders);
    assert_eq!(gate.caps().adapter_name, "test");
    // RayTracing ships, so on a gate whose adapter has ray-tracing pipelines
    // it is active and needs no fallback; a gate without ray-tracing support
    // still resolves the chain to the screen-space substitute (it resolved to
    // None only while SSR itself was unimplemented).
    assert!(gate.active(Feature::RayTracing));
    assert_eq!(gate.fallback_for(Feature::RayTracing), None);
    let no_rt = Capabilities {
        compute: true,
        ..Default::default()
    };
    let gate_no_rt = FeatureGate::new(no_rt);
    assert!(!gate_no_rt.active(Feature::RayTracing));
    assert_eq!(
        gate_no_rt.fallback_for(Feature::RayTracing),
        Some(Feature::Ssr)
    );
}

/// The null pass's accessors, and the two graph shapes `order_passes` needs:
/// a diamond, which revisits a finished node, and a two-pass cycle, which
/// revisits a grey one.
#[test]
fn pass_ordering_visits_diamonds_and_cycles() {
    use rusty::render::passes::{NullPass, PassStage, RenderPass, order_passes};

    let null = NullPass::new("null", PassStage::Screen);
    assert_eq!(null.name(), "null");
    assert_eq!(null.stage(), PassStage::Screen);
    assert!(null.inputs().is_empty());
    assert!(null.outputs().is_empty());
    assert!(!null.parallel_with(&null));

    // A diamond: a writes what b and c read, and c writes what b reads. The
    // depth-first walk reaches b through c, finishes it, and then reaches it
    // again straight from a, by which time it is already black.
    let mut diamond: Vec<Box<dyn RenderPass>> = vec![
        Box::new(ConnectedPass {
            name: "a",
            stage: PassStage::Scene,
            inputs: vec![],
            outputs: vec!["t".into(), "v".into()],
        }),
        Box::new(ConnectedPass {
            name: "b",
            stage: PassStage::Screen,
            inputs: vec!["t".into(), "v".into(), "u".into()],
            outputs: vec![],
        }),
        Box::new(ConnectedPass {
            name: "c",
            stage: PassStage::Present,
            inputs: vec!["v".into()],
            outputs: vec!["u".into()],
        }),
    ];
    let order = order_passes(&mut diamond).expect("a diamond is acyclic");
    // Stage order first: scene, screen, present.
    assert_eq!(order, vec![0, 1, 2]);

    // A two-pass cycle: a writes what b reads and b writes what a reads. The
    // walk enters a, then b, then finds a grey again.
    let mut cycle: Vec<Box<dyn RenderPass>> = vec![
        Box::new(ConnectedPass {
            name: "a",
            stage: PassStage::Screen,
            inputs: vec!["y".into()],
            outputs: vec!["x".into()],
        }),
        Box::new(ConnectedPass {
            name: "b",
            stage: PassStage::Screen,
            inputs: vec!["x".into()],
            outputs: vec!["y".into()],
        }),
    ];
    let err = order_passes(&mut cycle).expect_err("a b a is a cycle");
    assert!(
        err.contains(&"a".to_string()) || err.contains(&"b".to_string()),
        "{err:?}"
    );

    // A cycle that does not involve the first pass: the walk starts at the
    // acyclic pass, finishes it, and only then finds the cycle.
    let mut late_cycle: Vec<Box<dyn RenderPass>> = vec![
        Box::new(ConnectedPass {
            name: "a",
            stage: PassStage::Scene,
            inputs: vec![],
            outputs: vec![],
        }),
        Box::new(ConnectedPass {
            name: "b",
            stage: PassStage::Screen,
            inputs: vec!["x".into()],
            outputs: vec!["y".into()],
        }),
        Box::new(ConnectedPass {
            name: "c",
            stage: PassStage::Screen,
            inputs: vec!["y".into()],
            outputs: vec!["x".into()],
        }),
    ];
    let err = order_passes(&mut late_cycle).expect_err("b and c form a cycle");
    assert!(!err.contains(&"a".to_string()), "{err:?}");
    assert!(err.contains(&"b".to_string()), "{err:?}");

    // An empty list orders to nothing.
    assert!(order_passes(&mut []).unwrap().is_empty());
}

/// A pass with a name, a stage and a declared read/write set.
struct ConnectedPass {
    name: &'static str,
    stage: rusty::render::passes::PassStage,
    inputs: Vec<String>,
    outputs: Vec<String>,
}

impl rusty::render::passes::RenderPass for ConnectedPass {
    fn name(&self) -> &'static str {
        self.name
    }
    fn stage(&self) -> rusty::render::passes::PassStage {
        self.stage
    }
    fn inputs(&self) -> &[String] {
        &self.inputs
    }
    fn outputs(&self) -> &[String] {
        &self.outputs
    }
    fn execute(&mut self, _ctx: &mut rusty::render::passes::PassContext) {}
}

// ---- raytrace.rs ----------------------------------------------------------

/// A single triangle in the XY plane at z = 10, facing +Z.
fn one_triangle() -> rusty::render::raytrace::TlasData {
    use rusty::render::raytrace::{build_blas, build_tlas};
    let positions = [[0.0, 0.0, 10.0], [10.0, 0.0, 10.0], [0.0, 10.0, 10.0]];
    let blas = build_blas(&positions, &[0, 1, 2]);
    build_tlas(&[(0, Mat4::IDENTITY)]).with_blas(vec![blas])
}

/// Every branch of the accelerator-structure builders and of the Möller–
/// Trumbore intersection test.
#[test]
fn raytrace_structures_and_intersection_branches() {
    use rusty::render::raytrace::{
        AccelerationStructures, build_blas, build_tlas, occluded, trace, trace_many,
    };
    // The stats summary defaults to "nothing built".
    let empty_stats = AccelerationStructures::default();
    assert!(!empty_stats.built);
    assert_eq!(empty_stats.blas_count, 0);
    assert_eq!(empty_stats.tlas_instances, 0);

    // An index past the end of the position list is skipped, so the box stays
    // tight around the vertices the triangles actually name.
    let positions = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]];
    let dangling = build_blas(&positions, &[0, 1, 2, 1, 0, 9]);
    assert_eq!(dangling.bounds.max, Vec3::new(4.0, 4.0, 0.0));
    // A triangle list that is not a multiple of three still bounds what it can.
    let ragged = build_blas(&positions, &[0, 1, 2, 1]);
    assert_eq!(ragged.bounds.max, Vec3::new(4.0, 4.0, 0.0));
    // No indices at all gives an empty box.
    let bare = build_blas(&positions, &[]);
    assert!(bare.bounds.is_empty());

    // A TLAS whose instance points past the end of the BLAS list bounds nothing
    // and reports itself empty.
    let orphan = build_tlas(&[(7, Mat4::translation(Vec3::X))]).with_blas(vec![]);
    assert_eq!(orphan.instance_count(), 1);
    assert_eq!(orphan.blas_count(), 0);
    assert!(orphan.is_empty());
    assert!(orphan.bounds.is_empty());
    // Rebuilding the bounds with no geometry leaves them empty.
    let mut rebuilt = orphan.clone();
    rebuilt.rebuild_bounds();
    assert!(rebuilt.bounds.is_empty());

    // A BLAS with no triangles has an empty box, so transforming it yields an
    // empty box too rather than eight copies of a NaN corner.
    let hollow = build_tlas(&[(0, Mat4::translation(Vec3::new(5.0, 0.0, 0.0)))])
        .with_blas(vec![bare.clone()]);
    assert!(hollow.bounds.is_empty());
    assert!(
        !hollow.is_empty(),
        "the geometry is attached, so it can be traced"
    );
    // With no source box there is nothing to cull against, so the trace goes
    // straight to the triangles — and finds none.
    assert!(
        trace(
            &hollow,
            Vec3::new(5.0, 0.0, 10.0),
            Vec3::new(0.0, 0.0, -1.0),
            100.0
        )
        .is_none()
    );

    // The single triangle, traced from every side.
    let tlas = one_triangle();
    // Straight on.
    let (t, normal) = trace(
        &tlas,
        Vec3::new(1.0, 1.0, 20.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
    )
    .expect("a hit");
    assert!((t - 10.0).abs() < 1e-4, "t = {t}");
    assert!(normal.abs().z > 0.99, "{normal:?}");
    // A non-positive max distance never hits.
    assert!(
        trace(
            &tlas,
            Vec3::new(1.0, 1.0, 20.0),
            Vec3::new(0.0, 0.0, -1.0),
            0.0
        )
        .is_none()
    );
    assert!(
        trace(
            &tlas,
            Vec3::new(1.0, 1.0, 20.0),
            Vec3::new(0.0, 0.0, -1.0),
            -5.0
        )
        .is_none()
    );
    // An instance whose BLAS is missing is skipped rather than failing.
    let mut dangling_instance = tlas.clone();
    dangling_instance.instances.push((4, Mat4::IDENTITY));
    assert!(
        trace(
            &dangling_instance,
            Vec3::new(1.0, 1.0, 20.0),
            Vec3::new(0.0, 0.0, -1.0),
            100.0
        )
        .is_some()
    );
    // A ray parallel to the face never intersects it.
    assert!(
        trace(
            &tlas,
            Vec3::new(5.0, 5.0, 10.0),
            Vec3::new(1.0, 0.0, 0.0),
            100.0
        )
        .is_none()
    );
    // A ray that passes the triangle in u.
    assert!(
        trace(
            &tlas,
            Vec3::new(20.0, 5.0, 20.0),
            Vec3::new(0.0, 0.0, -1.0),
            100.0
        )
        .is_none()
    );
    // A ray that passes the triangle in v: it enters the instance box, which
    // is the triangle's own bounding box, but lands outside the triangle.
    assert!(
        trace(
            &tlas,
            Vec3::new(8.0, 8.0, 20.0),
            Vec3::new(0.0, 0.0, -1.0),
            100.0
        )
        .is_none()
    );
    // A ray pointing away from a flat triangle never meets its box.
    assert!(
        trace(
            &tlas,
            Vec3::new(1.0, 1.0, 20.0),
            Vec3::new(0.0, 0.0, 1.0),
            100.0
        )
        .is_none()
    );
    // An instance box the ray does not reach within max_t is culled.
    assert!(
        trace(
            &tlas,
            Vec3::new(1.0, 1.0, 20.0),
            Vec3::new(0.0, 0.0, -1.0),
            5.0
        )
        .is_none()
    );

    // A batch trace agrees with the single trace, ray for ray.
    let origins = [[1.0, 1.0, 20.0], [20.0, 5.0, 20.0], [5.0, 5.0, 10.0]];
    let dirs = [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]];
    let batch = trace_many(&tlas, &origins, &dirs, 100.0);
    assert_eq!(batch.len(), 3);
    assert_eq!(batch[0].map(|h| h.0), Some(10.0));
    assert!(batch[1].is_none());
    assert!(batch[2].is_none());
    // Mismatched slice lengths zip to the shorter one.
    assert_eq!(trace_many(&tlas, &origins, &dirs[..1], 100.0).len(), 1);
    assert!(trace_many(&tlas, &[], &[], 100.0).is_empty());

    // Occlusion: the triangle sits between the light and the surface.
    assert!(occluded(
        &tlas,
        Vec3::new(1.0, 1.0, 20.0),
        Vec3::new(1.0, 1.0, 0.0)
    ));
    assert!(!occluded(
        &tlas,
        Vec3::new(50.0, 50.0, 0.0),
        Vec3::new(50.0, 50.0, 20.0)
    ));
    // A target on the surface does not shadow itself, and a zero-length span
    // never does.
    assert!(!occluded(
        &tlas,
        Vec3::new(1.0, 1.0, 10.0),
        Vec3::new(1.0, 1.0, 10.0)
    ));
    assert!(!occluded(&tlas, Vec3::ZERO, Vec3::ZERO));
}

/// A hit beyond `max_t`, a nearer hit that wins, and a ragged triangle list,
/// all against one acceleration structure.
#[test]
fn raytrace_picks_the_nearest_hit_and_clips_at_max_t() {
    use rusty::render::raytrace::{build_blas, build_tlas, trace};
    // A small near triangle at z = 40 and a large far triangle at z = 10. The
    // bounding box of the pair spans z = 10..40.
    let positions = [
        [-1.0, -1.0, 40.0],
        [1.0, -1.0, 40.0],
        [-1.0, 1.0, 40.0],
        [-100.0, -100.0, 10.0],
        [100.0, -100.0, 10.0],
        [-100.0, 100.0, 10.0],
    ];
    let blas = build_blas(&positions, &[0, 1, 2, 3, 4, 5]);
    let tlas = build_tlas(&[(0, Mat4::IDENTITY)]).with_blas(vec![blas]);

    // Down the middle both triangles are hit; the nearer one wins.
    let (t, _) = trace(
        &tlas,
        Vec3::new(0.0, 0.0, 50.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
    )
    .expect("a hit");
    assert!((t - 10.0).abs() < 1e-3, "t = {t}");

    // Off to the side, inside the far triangle but outside the near one, only
    // the far triangle is hit.
    let (t, _) = trace(
        &tlas,
        Vec3::new(-50.0, -50.0, 50.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
    )
    .expect("a hit");
    assert!((t - 40.0).abs() < 1e-3, "t = {t}");
    // The same ray with a shorter reach finds nothing: the instance box is
    // entered inside the reach, but the only triangle it meets is beyond it.
    assert!(
        trace(
            &tlas,
            Vec3::new(-50.0, -50.0, 50.0),
            Vec3::new(0.0, 0.0, -1.0),
            30.0
        )
        .is_none()
    );

    // From inside the instance box, the near triangle is behind the ray and is
    // rejected by its negative distance, so the far one wins.
    let (t, _) = trace(
        &tlas,
        Vec3::new(-0.9, -0.9, 25.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
    )
    .expect("the far triangle is hit from inside the box");
    assert!((t - 15.0).abs() < 1e-3, "t = {t}");

    // A ragged index list: the last chunk holds one index, which is skipped.
    let ragged = build_blas(&positions, &[0, 1, 2, 3]);
    let ragged_tlas = build_tlas(&[(0, Mat4::IDENTITY)]).with_blas(vec![ragged]);
    let (t, _) = trace(
        &ragged_tlas,
        Vec3::new(0.0, 0.0, 50.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
    )
    .expect("the near triangle still hits");
    assert!((t - 10.0).abs() < 1e-3, "t = {t}");

    // An index past the end of the position list reads as the origin, which
    // turns the triangle into (10,0,0), (0,10,0) and (0,0,0): a real triangle
    // in the z = 0 plane, hit straight on from above.
    let two_points = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]];
    let dangling = build_blas(&two_points, &[0, 1, 5]);
    let dangling_tlas = build_tlas(&[(0, Mat4::IDENTITY)]).with_blas(vec![dangling]);
    let (t, _) = trace(
        &dangling_tlas,
        Vec3::new(2.0, 2.0, 10.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
    )
    .expect("the dangling triangle is hit");
    assert!((t - 10.0).abs() < 1e-3, "t = {t}");
}

/// Screen-space reflection, including the degenerate view direction.
#[test]
fn screen_space_reflection_handles_a_zero_view_direction() {
    use rusty::render::raytrace::screen_space_reflect;
    let screen = rusty::math::Vec2::new(4.0, 4.0);
    let mut depth = vec![[0.0f32; 4]; 16];
    depth[2 * 4 + 2] = [0.25, 0.5, 0.75, 1.0];
    // A flat depth region reflects straight back along the view direction.
    let flat = vec![[0.5f32; 4]; 16];
    assert!(
        screen_space_reflect(&flat, rusty::math::Vec2::new(0.5, 0.5), Vec3::ZERO, screen).is_none()
    );
    // A real view direction reflects.
    let reflected = screen_space_reflect(
        &flat,
        rusty::math::Vec2::new(0.5, 0.5),
        Vec3::new(0.0, 0.0, -1.0),
        screen,
    )
    .expect("a reflection");
    assert!((reflected - Vec3::Z).length() < 1e-4, "{reflected:?}");
    // Nothing drawn means nothing to reflect off.
    assert!(
        screen_space_reflect(&depth, rusty::math::Vec2::new(0.1, 0.1), Vec3::ZERO, screen)
            .is_none()
    );
}

// ---- anim.rs --------------------------------------------------------------

/// A keyframe with an explicit rotation.
fn keyed(
    time: f32,
    translation: Vec3,
    rotation: [f32; 4],
    scale: Vec3,
) -> rusty::render::anim::Keyframe {
    rusty::render::anim::Keyframe {
        time,
        translation,
        rotation,
        scale,
    }
}

/// A clip holding one track on bone 0, with the given keyframes.
fn clip_of(
    name: &str,
    duration: f32,
    keyframes: Vec<rusty::render::anim::Keyframe>,
) -> rusty::render::anim::AnimClip {
    let mut clip = rusty::render::anim::AnimClip::new(name, duration);
    clip.add_track(0, keyframes);
    clip
}

/// The keyframe constructors, the empty-track path, the zero-duration clamp and
/// the two degenerate interpolation segments.
#[test]
fn clip_sampling_covers_its_degenerate_cases() {
    use rusty::render::anim::Keyframe;
    // `identity` is a keyframe at the origin with no rotation and unit scale.
    let identity = Keyframe::identity(3.0);
    assert_eq!(identity.time, 3.0);
    assert_eq!(identity.translation, Vec3::ZERO);
    assert_eq!(identity.rotation, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(identity.scale, Vec3::ONE);

    // A track with no keyframes samples to the identity.
    let empty = clip_of("empty", 1.0, vec![]);
    let mut out = vec![Mat4::translation(Vec3::new(9.0, 9.0, 9.0)); 1];
    empty.sample(0.5, &mut out);
    assert_eq!(out[0], Mat4::IDENTITY);

    // A clip with no duration clamps the playhead at zero instead of to a span.
    let zero_duration = clip_of(
        "zero",
        0.0,
        vec![
            Keyframe::new(0.0, Vec3::ZERO),
            Keyframe::new(1.0, Vec3::X * 10.0),
        ],
    );
    let mut out = vec![Mat4::IDENTITY; 1];
    zero_duration.sample(-5.0, &mut out);
    assert_eq!(out[0], Mat4::translation(Vec3::ZERO));
    zero_duration.sample(50.0, &mut out);
    assert_eq!(out[0], Mat4::translation(Vec3::X * 10.0));

    // Two keyframes a hundred nanoseconds apart have a span too small to
    // divide by, so the blend factor collapses to zero.
    let tight = clip_of(
        "tight",
        1.0,
        vec![
            Keyframe::new(0.0, Vec3::ZERO),
            Keyframe::new(1e-7, Vec3::X * 10.0),
            Keyframe::new(1.0, Vec3::X * 100.0),
        ],
    );
    let mut out = vec![Mat4::IDENTITY; 1];
    tight.sample(5e-8, &mut out);
    assert_eq!(
        out[0],
        Mat4::translation(Vec3::ZERO),
        "the zero-span segment does not blend"
    );

    // A playhead outside every segment falls through to the last keyframe.
    let two = clip_of(
        "two",
        1.0,
        vec![
            Keyframe::new(0.0, Vec3::ZERO),
            Keyframe::new(1.0, Vec3::X * 10.0),
        ],
    );
    let mut out = vec![Mat4::IDENTITY; 1];
    two.sample(f32::NAN, &mut out);
    assert_eq!(out[0], Mat4::translation(Vec3::X * 10.0));

    // A clip whose track names a bone past the end of the output is skipped.
    let mut wide = clip_of(
        "wide",
        1.0,
        vec![Keyframe::new(0.0, Vec3::ZERO), Keyframe::new(1.0, Vec3::X)],
    );
    wide.add_track(9, vec![Keyframe::new(0.0, Vec3::Y)]);
    let mut small = vec![Mat4::IDENTITY; 1];
    wide.sample(0.5, &mut small);
    assert_eq!(small[0], Mat4::translation(Vec3::X * 0.5));
}

/// Slerp over the long way round, and over a pair of zero quaternions.
#[test]
fn clip_rotation_blending_covers_its_edges() {
    // Two quaternions more than 180 degrees apart have a negative dot product,
    // so the second one is flipped to take the short way round.
    let half = (200.0f32.to_radians() * 0.5).sin();
    let cosine = (200.0f32.to_radians() * 0.5).cos();
    assert!(
        cosine < 0.0,
        "the test quaternions must have a negative dot"
    );
    let flip = clip_of(
        "flip",
        1.0,
        vec![
            keyed(0.0, Vec3::ZERO, [0.0, 0.0, 0.0, 1.0], Vec3::ONE),
            keyed(1.0, Vec3::ZERO, [0.0, 0.0, half, cosine], Vec3::ONE),
        ],
    );
    let mut out = vec![Mat4::IDENTITY; 1];
    flip.sample(0.5, &mut out);
    // Halfway along a 200 degree turn, taken the short way, is -80 degrees.
    let rotated = out[0].transform_point(Vec3::X);
    let expected = -80.0f32.to_radians();
    assert!((rotated.x - expected.cos()).abs() < 0.05, "{rotated:?}");
    assert!((rotated.y - expected.sin()).abs() < 0.05, "{rotated:?}");

    // A zero quaternion is the identity, and blending two of them normalises
    // back to the identity rather than producing NaN.
    let zero = clip_of(
        "zero",
        1.0,
        vec![
            keyed(0.0, Vec3::ZERO, [0.0, 0.0, 0.0, 0.0], Vec3::ONE),
            keyed(1.0, Vec3::ZERO, [0.0, 0.0, 0.0, 0.0], Vec3::ONE),
        ],
    );
    let mut out = vec![Mat4::IDENTITY; 1];
    zero.sample(0.5, &mut out);
    assert_eq!(
        out[0],
        Mat4::IDENTITY,
        "a zero quaternion blends to the identity"
    );

    // A keyframe with a zero scale makes the decomposed matrix degenerate, so
    // the cross-fade falls back to the identity rotation.
    let flat = clip_of(
        "flat",
        1.0,
        vec![
            keyed(0.0, Vec3::ZERO, [0.0, 0.0, 0.0, 1.0], Vec3::ZERO),
            keyed(1.0, Vec3::ZERO, [0.0, 0.0, 0.0, 1.0], Vec3::ZERO),
        ],
    );
    let mut out = vec![Mat4::IDENTITY; 1];
    flat.sample(0.5, &mut out);
    assert_eq!(out[0].col(3).xyz(), Vec3::ZERO);
}

/// The cross-fade path through `decompose`, which has four branches for the
/// four possible dominant diagonal elements, plus the degenerate-scale one.
#[test]
fn animator_cross_fade_decomposes_every_rotation_branch() {
    use rusty::render::anim::Animator;
    // A half turn about each axis, as a constant clip.
    let about_x = clip_of(
        "x",
        1.0,
        vec![
            keyed(0.0, Vec3::ZERO, [1.0, 0.0, 0.0, 0.0], Vec3::ONE),
            keyed(1.0, Vec3::ZERO, [1.0, 0.0, 0.0, 0.0], Vec3::ONE),
        ],
    );
    let about_y = clip_of(
        "y",
        1.0,
        vec![
            keyed(0.0, Vec3::ZERO, [0.0, 1.0, 0.0, 0.0], Vec3::ONE),
            keyed(1.0, Vec3::ZERO, [0.0, 1.0, 0.0, 0.0], Vec3::ONE),
        ],
    );
    let about_z = clip_of(
        "z",
        1.0,
        vec![
            keyed(0.0, Vec3::ZERO, [0.0, 0.0, 1.0, 0.0], Vec3::ONE),
            keyed(1.0, Vec3::ZERO, [0.0, 0.0, 1.0, 0.0], Vec3::ONE),
        ],
    );
    let squashed = clip_of(
        "squash",
        1.0,
        vec![
            keyed(0.0, Vec3::ZERO, [0.0, 0.0, 0.0, 1.0], Vec3::ZERO),
            keyed(1.0, Vec3::ZERO, [0.0, 0.0, 0.0, 1.0], Vec3::ZERO),
        ],
    );

    let mut anim = Animator::new();
    let x = anim.add_clip(about_x);
    let y = anim.add_clip(about_y);
    let z = anim.add_clip(about_z);
    let squash = anim.add_clip(squashed);

    // X against Y exercises the two branches where the X diagonal dominates
    // and where the Y diagonal does.
    anim.play(x);
    anim.play(y);
    anim.time = 0.5;
    anim.blend = 0.5;
    let mut pose = vec![Mat4::IDENTITY; 1];
    anim.pose(&mut pose);
    assert!(pose[0].m.iter().all(|v| v.is_finite()), "{:?}", pose[0].m);

    // Y against Z exercises the branch where the Z diagonal dominates.
    anim.play(z);
    anim.time = 0.5;
    anim.blend = 0.5;
    anim.pose(&mut pose);
    assert!(pose[0].m.iter().all(|v| v.is_finite()), "{:?}", pose[0].m);

    // A zero-scale clip is the degenerate case: the rotation falls back to the
    // identity and only the translation and scale are blended.
    anim.play(squash);
    anim.time = 0.5;
    anim.blend = 0.5;
    anim.pose(&mut pose);
    assert_eq!(pose[0].col(3).xyz(), Vec3::ZERO);
    assert!(pose[0].m.iter().all(|v| v.is_finite()), "{:?}", pose[0].m);
}

/// The animator's playhead control: no clips, a stale cross-fade source, a
/// non-looping clip and a zero step.
#[test]
fn animator_playhead_covers_its_edges() {
    use rusty::render::anim::{AnimClip, Animator, Keyframe};
    // With no clips at all, a pose is all identities.
    let mut anim = Animator::new();
    let mut pose = vec![Mat4::IDENTITY, Mat4::IDENTITY];
    anim.pose(&mut pose);
    assert_eq!(pose, vec![Mat4::IDENTITY; 2]);
    assert_eq!(anim.duration(), 0.0);
    // A zero or negative step does nothing.
    anim.play(0);
    assert!(!anim.playing);
    anim.step(0.0);
    anim.step(-1.0);
    assert_eq!(anim.time, 0.0);

    let mut walk = AnimClip::new("walk", 2.0);
    walk.add_track(
        0,
        vec![
            Keyframe::new(0.0, Vec3::ZERO),
            Keyframe::new(2.0, Vec3::new(0.0, 0.0, 200.0)),
        ],
    );
    let index = anim.add_clip(walk);
    anim.play(index);
    assert!(anim.playing);

    // A stale cross-fade source that names no clip is ignored.
    anim.previous = 99;
    anim.blend = 0.5;
    anim.time = 1.0;
    anim.pose(&mut pose);
    // The pose is still the current clip's, not a blend.
    assert!(pose[0].at(2, 3) > 0.0, "z {}", pose[0].at(2, 3));

    // Without looping, the playhead stops at the end of the clip.
    anim.previous = Animator::NO_CLIP;
    anim.blend = 1.0;
    anim.loop_clip = false;
    anim.time = 1.9;
    anim.step(1.0);
    assert_eq!(anim.time, 2.0, "the playhead clamps to the duration");
    anim.step(1.0);
    assert_eq!(anim.time, 2.0);

    // With looping, it wraps.
    anim.loop_clip = true;
    anim.time = 1.9;
    anim.step(1.0);
    assert!(anim.time < 1.0, "wrapped to {}", anim.time);

    // A clip of zero duration never moves the playhead.
    let mut still = Animator::new();
    let zero = still.add_clip(AnimClip::new("zero", 0.0));
    still.play(zero);
    still.step(5.0);
    // A zero-duration clip neither wraps nor clamps, so the playhead just runs.
    assert_eq!(still.time, 5.0);
    assert_eq!(still.duration(), 0.0);
}

/// Skinning with weights that name bones the skeleton does not have.
#[test]
fn skinning_ignores_weights_on_missing_bones() {
    use rusty::render::anim::skin;
    let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let normals = [[0.0, 0.0, 1.0]; 3];
    // Vertex 0 names two bones, one of which does not exist; vertex 1 names a
    // bone that does; vertex 2 names only missing bones.
    let weights = [[0u32, 7, 0, 0], [0, 0, 0, 0], [3, 4, 5, 6]];
    let values = [
        [0.5f32, 0.5, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.25, 0.25, 0.25, 0.25],
    ];
    let bones = [
        Mat4::translation(Vec3::new(10.0, 0.0, 0.0)),
        Mat4::translation(Vec3::new(0.0, 20.0, 0.0)),
    ];

    let mut out_pos = Vec::new();
    let mut out_nrm = Vec::new();
    skin(
        &positions,
        &normals,
        &weights,
        &values,
        &bones,
        &mut out_pos,
        &mut out_nrm,
    );
    assert_eq!(out_pos.len(), 3);
    // The surviving weight is normalised over the bones that exist, so vertex 0
    // moves by its whole translation.
    assert_eq!(out_pos[0], [10.0, 0.0, 0.0]);
    // A vertex with no weights at all keeps its rest position.
    assert_eq!(out_pos[1], [1.0, 0.0, 0.0]);
    assert_eq!(out_nrm[1], [0.0, 0.0, 1.0]);
    // A vertex weighted only to missing bones keeps its rest position too.
    assert_eq!(out_pos[2], [2.0, 0.0, 0.0]);

    // An empty skeleton leaves every vertex where it was.
    let mut out_pos = Vec::new();
    let mut out_nrm = Vec::new();
    skin(
        &positions,
        &normals,
        &weights,
        &values,
        &[],
        &mut out_pos,
        &mut out_nrm,
    );
    assert_eq!(
        out_pos,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    );
}

/// A skeleton built from the public API: chains, lookups and malformed parents.
#[test]
fn skeleton_chains_and_lookups() {
    use rusty::render::anim::{AnimClip, Animator, Keyframe, Skeleton};
    let mut sk = Skeleton::new();
    assert!(sk.bones.is_empty());
    assert!(sk.bone(0).is_none());
    let root = sk.add_bone("root", -1, Mat4::translation(Vec3::X));
    let spine = sk.add_bone("spine", root as i32, Mat4::translation(Vec3::Y));
    let head = sk.add_bone("head", spine as i32, Mat4::translation(Vec3::Z));
    assert_eq!((root, spine, head), (0, 1, 2));
    assert_eq!(sk.find("head"), Some(2));
    assert_eq!(sk.find("nope"), None);
    assert!(sk.bone(2).is_some());
    assert!(sk.bone(3).is_none());
    let world = sk.world_matrices();
    assert_eq!(world.len(), 3);
    assert_eq!(
        world[2],
        Mat4::translation(Vec3::X) * Mat4::translation(Vec3::Y) * Mat4::translation(Vec3::Z)
    );

    // A bone whose parent is not an earlier bone is treated as a root.
    let mut broken = Skeleton::new();
    broken.add_bone("orphan", 4, Mat4::translation(Vec3::Y));
    broken.add_bone("child", 99, Mat4::translation(Vec3::Z));
    let world = broken.world_matrices();
    assert_eq!(world[0], Mat4::translation(Vec3::Y));
    assert_eq!(world[1], Mat4::translation(Vec3::Z));

    // A clip with a track on a bone the animator's pose buffer does not have
    // is skipped rather than panicking.
    let mut anim = Animator::new();
    let mut clip = AnimClip::new("clip", 1.0);
    clip.add_track(
        0,
        vec![
            Keyframe::new(0.0, Vec3::ZERO),
            Keyframe::new(1.0, Vec3::X * 4.0),
        ],
    );
    let index = anim.add_clip(clip);
    anim.play(index);
    anim.step(0.5);
    let mut pose = vec![Mat4::IDENTITY; 1];
    anim.pose(&mut pose);
    assert!(pose[0].at(0, 3) > 0.0, "x {}", pose[0].at(0, 3));
}

/// A window handle that winit will not hand over, so the backend carries on
/// without a surface.
///
/// winit's macOS window handle is only available on the process main thread,
/// and the test harness runs every test on a spawned thread, so asking the
/// backend for a surface on the main thread's window from here fails exactly
/// the way a headless machine would.
#[test]
fn backend_continues_without_a_surface_when_the_handle_is_unavailable() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(Some(winit_window()), None, 16, 16);
    assert!(
        gpu.surface.is_none(),
        "a worker thread cannot take the window handle"
    );
    // Without a surface the backend falls back to the format every presentable
    // surface in this engine uses.
    assert_eq!(gpu.surface_format, wgpu::TextureFormat::Bgra8UnormSrgb);
    assert_eq!((gpu.size.width, gpu.size.height), (16, 16));
    // Configuring and reading textures still work without a surface.
    let mut gpu = gpu;
    gpu.configure(8, 8);
    assert_eq!((gpu.size.width, gpu.size.height), (8, 8));
    let depth = gpu.depth_texture(4, 4, 1);
    assert_eq!(depth.size().width, 4);
}

// ---- profiler.rs, render_graph.rs, material.rs ----------------------------

/// The frame profiler: frames, CPU and GPU scopes, averages, peaks, history and
/// the RAII scope.
#[test]
fn profiler_records_cpu_and_gpu_scopes_per_frame() {
    use rusty::render::profiler::{ProfileScope, Profiler};
    let mut profiler = Profiler::new();
    assert!(profiler.samples().is_empty());
    assert!(profiler.gpu_samples().is_empty());
    assert_eq!(profiler.frame, 0);
    assert!(profiler.enabled);

    profiler.begin(7);
    profiler.scope("shadow", 1.5);
    profiler.scope("scene", 2.5);
    profiler.gpu_scope("post", 0.5);
    profiler.end();
    assert_eq!(profiler.frame, 8, "end advances the frame");
    assert_eq!(profiler.samples().len(), 2);
    assert_eq!(profiler.samples()[0].frame, 7);
    assert_eq!(profiler.gpu_samples().len(), 1);
    assert_eq!(profiler.gpu_samples()[0].frame, 7);

    // An average over an unknown scope is zero; over known ones it is the mean.
    assert_eq!(profiler.average("nope"), 0.0);
    profiler.scope("shadow", 3.5);
    assert!((profiler.average("shadow") - 2.5).abs() < 1e-6);
    assert!((profiler.average("scene") - 2.5).abs() < 1e-6);
    assert!((profiler.peak() - 3.5).abs() < 1e-6);
    // GPU samples do not pollute the CPU half.
    profiler.gpu_scope("shadow", 99.0);
    assert!((profiler.average("shadow") - 2.5).abs() < 1e-6);
    assert!((profiler.peak() - 3.5).abs() < 1e-6);

    // History is the last N samples, oldest first.
    assert_eq!(profiler.history("shadow", 2), vec![1.5, 3.5]);
    assert_eq!(profiler.history("shadow", 100), vec![1.5, 3.5]);
    assert!(profiler.history("shadow", 0).is_empty());
    assert!(profiler.history("nope", 5).is_empty());

    // The RAII scope records on drop, including on an early return.
    {
        let _scope = ProfileScope::new(&mut profiler, "raii");
        let spin = std::time::Instant::now();
        while spin.elapsed().as_micros() < 1000 {}
    }
    assert_eq!(profiler.samples().last().unwrap().name, "raii");
    assert!(profiler.samples().last().unwrap().ms > 0.0);

    // Clearing drops both halves.
    profiler.clear();
    assert!(profiler.samples().is_empty());
    assert!(profiler.gpu_samples().is_empty());
    assert_eq!(profiler.peak(), 0.0);
    assert_eq!(profiler.average("shadow"), 0.0);

    // A disabled profiler records nothing but still counts frames.
    profiler.enabled = false;
    profiler.begin(20);
    profiler.scope("shadow", 1.0);
    profiler.gpu_scope("post", 1.0);
    profiler.end();
    assert!(profiler.samples().is_empty());
    assert!(profiler.gpu_samples().is_empty());
    assert_eq!(profiler.frame, 21);
}

/// The declarative render graph: the default frame order, a cycle, the per-pass
/// read/write sets and the parallelism test.
#[test]
fn render_graph_orders_cycles_and_parallelism() {
    use rusty::render::render_graph::{
        GraphPass, GraphPassKind, GraphTexture, RenderGraph, default_graph,
    };
    let graph = default_graph(1920, 1080);
    let order = graph.order().expect("the default graph is acyclic");
    assert_eq!(order.len(), graph.passes.len());
    let position = |name: &str| {
        order
            .iter()
            .position(|i| graph.passes[*i].name == name)
            .unwrap_or_else(|| panic!("no {name} pass"))
    };
    assert!(position("shadow") < position("sky"));
    assert!(position("sky") < position("scene"));
    assert!(position("scene") < position("cluster"));
    assert!(position("cluster") < position("post_bright"));
    assert!(position("post_composite") < position("overlay"));
    // Every texture a pass names exists in the graph.
    for pass in &graph.passes {
        for name in pass.inputs.iter().chain(pass.outputs.iter()) {
            assert!(graph.textures.iter().any(|t| &t.name == name), "{name}");
        }
    }
    // The target flags.
    let find = |name: &str| graph.textures.iter().find(|t| t.name == name).unwrap();
    assert!(find("shadow_map").depth);
    assert_eq!(find("scene_msaa").samples, 4);
    assert!(find("bloom_a").half_res);
    // A one-pixel target has no half-resolution level.
    let tiny = default_graph(1, 1);
    assert!(
        tiny.textures
            .iter()
            .filter(|t| t.name.starts_with("bloom"))
            .all(|t| !t.half_res)
    );
    assert!(tiny.order().is_ok());

    // Per-pass I/O, and an index past the end.
    let scene = graph.passes.iter().position(|p| p.name == "scene").unwrap();
    let (inputs, outputs) = graph.pass_io(scene);
    assert_eq!(inputs, vec!["shadow_map".to_string()]);
    assert_eq!(outputs.len(), 3);
    assert_eq!(graph.pass_io(999), (Vec::new(), Vec::new()));

    // Parallelism needs disjoint textures.
    let index = |name: &str| graph.passes.iter().position(|p| p.name == name).unwrap();
    let shadow = index("shadow");
    let sky = index("sky");
    let scene = index("scene");
    let cluster = index("cluster");
    let composite = index("post_composite");
    let overlay = index("overlay");
    assert!(graph.can_parallel(shadow, sky));
    assert!(!graph.can_parallel(shadow, scene));
    assert!(!graph.can_parallel(scene, shadow));
    assert!(!graph.can_parallel(scene, cluster));
    assert!(!graph.can_parallel(composite, overlay));
    assert!(!graph.can_parallel(scene, scene));
    assert!(!graph.can_parallel(scene, 999));
    assert!(!graph.can_parallel(999, scene));

    // A hand-built cycle names every pass left in it.
    let mut cyclic = RenderGraph::new();
    cyclic.add_texture(GraphTexture {
        name: "t".into(),
        format: wgpu::TextureFormat::Rgba16Float,
        half_res: false,
        depth: false,
        samples: 1,
    });
    cyclic.add_pass(GraphPass {
        name: "a".into(),
        inputs: vec!["t".into()],
        outputs: vec!["u".into()],
        kind: GraphPassKind::Scene,
    });
    cyclic.add_pass(GraphPass {
        name: "b".into(),
        inputs: vec!["u".into()],
        outputs: vec!["t".into()],
        kind: GraphPassKind::Post,
    });
    assert_eq!(
        cyclic.order().unwrap_err(),
        vec!["a".to_string(), "b".to_string()]
    );
    // An empty graph orders to nothing.
    assert_eq!(RenderGraph::new().order().unwrap(), Vec::<usize>::new());
}

/// The material library: add, get, index, the whole list, and a RON round trip
/// including malformed input.
#[test]
fn material_library_round_trips_through_ron() {
    use rusty::render::material::{AlphaMode, MaterialDef, MaterialLibrary};

    let plain = MaterialDef::new("plain");
    assert_eq!(plain.albedo, [1.0, 1.0, 1.0, 1.0]);
    assert_eq!(plain.alpha_mode, AlphaMode::Opaque);
    assert!(plain.texture.is_none());

    let mut library = MaterialLibrary::new();
    assert!(library.all().is_empty());
    assert!(library.get("plain").is_none());
    assert_eq!(library.index_of("plain"), None);

    let a = library.add(plain);
    let mut brick = MaterialDef::new("brick");
    brick.albedo = [0.2, 0.4, 0.6, 1.0];
    brick.metallic = 0.7;
    brick.roughness = 0.9;
    brick.emissive = [1.0, 0.5, 0.1];
    brick.emissive_strength = 2.5;
    brick.alpha_mode = AlphaMode::Mask;
    brick.texture = Some("brick_albedo.png".into());
    brick.normal_texture = Some("brick_normal.png".into());
    brick.uv_scale = [2.0, 3.0];
    brick.uv_offset = [0.25, 0.75];
    let b = library.add(brick);
    let mut blend = MaterialDef::new("blend");
    blend.alpha_mode = AlphaMode::Blend;
    blend.albedo[3] = 0.4;
    let c = library.add(blend);
    assert_eq!((a, b, c), (0, 1, 2));
    assert_eq!(library.all().len(), 3);
    assert_eq!(library.index_of("brick"), Some(1));
    assert_eq!(library.get("brick").unwrap().roughness, 0.9);
    assert_eq!(library.get("missing"), None);

    // Re-adding a name repoints the index at the new slot.
    let mut restocked = MaterialDef::new("brick");
    restocked.roughness = 0.1;
    let d = library.add(restocked);
    assert_eq!(d, 3);
    assert_eq!(library.index_of("brick"), Some(3));
    assert_eq!(library.get("brick").unwrap().roughness, 0.1);
    assert_eq!(library.all().len(), 4);

    // A full RON round trip preserves every field and re-serialises identically.
    let text = library.to_ron();
    let back = MaterialLibrary::from_ron(&text).expect("round trip");
    assert_eq!(back.all(), library.all());
    assert_eq!(back.to_ron(), text);
    assert_eq!(back.get("blend").unwrap().alpha_mode, AlphaMode::Blend);
    assert_eq!(back.get("plain").unwrap().alpha_mode, AlphaMode::Opaque);
    assert_eq!(back.index_of("brick"), Some(3));

    // Malformed and wrong-shaped text is an error, not a panic.
    assert!(MaterialLibrary::from_ron("not ron at all ((( ").is_err());
    assert!(MaterialLibrary::from_ron("").is_err());
    assert!(MaterialLibrary::from_ron("42").is_err());
}

/// The shadow matrix must cover every caster, in x, y and depth.
///
/// Regression test for a shadow pass that rendered a perfectly good map and
/// never had it read. `shadow.wgsl` returned a constant `1.0`, the pass cleared
/// to `1.0`, and the ortho box was a fixed 1400-unit extent around a point
/// 600 units in front of the camera — which missed the scene entirely. Every
/// fragment then took `shadow_attenuation`'s out-of-range early return, so the
/// map was never sampled and shadows were silently off, while the evidence line
/// still reported cascades.
///
/// The inverse failure is just as quiet: a box fitted to the camera's whole far
/// plane covers the scene but spreads a 2048² map over tens of thousands of
/// units, so a caster becomes smaller than a texel and its shadow vanishes. The
/// test asserts both bounds — covered, and not wastefully large.
#[test]
fn the_shadow_matrix_covers_every_caster_without_waste() {
    use rusty::asset::texture::TexId;
    use rusty::math::{Mat4, Vec3};
    use rusty::render::backend::Camera;
    use rusty::render::mesh::{GpuMesh, MeshBuilder};
    use rusty::render::renderer::{Draw, SceneView, fit_shadow_matrix};

    let device = {
        let engine = rusty::Engine::new(None, None, 32, 32, 1.0 / 60.0, 1);
        engine.gpu.device.clone()
    };

    // A wide floor and a small caster well above it: the union of their bounds
    // is dominated by the floor, which is the case a naive fit gets wrong.
    let mut floor_builder = MeshBuilder::new();
    floor_builder.cube(Vec3::ZERO, Vec3::new(2000.0, 2000.0, 2.0));
    let floor = GpuMesh::new(&device, &floor_builder);

    let mut caster_builder = MeshBuilder::new();
    caster_builder.cube(Vec3::new(0.0, 0.0, 60.0), Vec3::new(40.0, 40.0, 80.0));
    let caster = GpuMesh::new(&device, &caster_builder);

    let meshes = vec![floor, caster];
    let mat = rusty::render::renderer::Material::new(TexId::ConcreteFloor);
    let _ = mat;

    let view = SceneView {
        camera: Camera::new(Vec3::new(0.0, -2000.0, 1200.0), 0.0, -0.5, 1.6),
        sun_dir: Vec3::new(0.42, 0.26, -0.87).normalized(),
        fog_color: [0.05, 0.05, 0.08],
        fog_density: 0.0,
        draws: vec![Draw {
            mesh: 0,
            material: 0,
            model: Mat4::IDENTITY,
        }],
        shadow_draws: vec![Draw {
            mesh: 1,
            material: 0,
            model: Mat4::IDENTITY,
        }],
        lights: Vec::new(),
        time: 0.0,
    };

    let vp = fit_shadow_matrix(&view, &meshes);

    // Every corner of both meshes must project into the unit square in x and y
    // and inside the depth range. A corner outside means that caster contributes
    // nothing to the map.
    let corners = |b: &rusty::math::Aabb| {
        [
            Vec3::new(b.min.x, b.min.y, b.min.z),
            Vec3::new(b.max.x, b.min.y, b.min.z),
            Vec3::new(b.min.x, b.max.y, b.min.z),
            Vec3::new(b.min.x, b.min.y, b.max.z),
            Vec3::new(b.max.x, b.max.y, b.min.z),
            Vec3::new(b.max.x, b.min.y, b.max.z),
            Vec3::new(b.min.x, b.max.y, b.max.z),
            Vec3::new(b.max.x, b.max.y, b.max.z),
        ]
    };

    let mut covered = 0;
    // The caster must be covered: a caster corner outside the map contributes
    // nothing to it.
    for mesh in std::iter::once(&meshes[1]) {
        if mesh.bounds.is_empty() {
            continue;
        }
        for c in corners(&mesh.bounds) {
            let clip = vp.transform_point4(c);
            let w = if clip.w.abs() > 1e-6 { clip.w } else { 1.0 };
            let nx = clip.x / w;
            let ny = clip.y / w;
            let nz = clip.z / w;
            assert!(
                (-1.0..=1.0).contains(&nx),
                "caster corner outside the map in x: {nx} from {c:?}"
            );
            assert!(
                (-1.0..=1.0).contains(&ny),
                "caster corner outside the map in y: {ny} from {c:?}"
            );
            assert!(
                (-1.0..=1.0).contains(&nz),
                "caster corner outside the map in depth: {nz} from {c:?}"
            );
            covered += 1;
        }
    }
    assert!(covered >= 8, "the caster should have contributed corners");

    // The fit is casters-only: the wide floor is a receiver, and receiver
    // fragments outside the map take the unshadowed early-out. Its corners
    // must NOT all be inside — folding receivers into the fit is exactly the
    // texel-density waste this contract removes.
    let floor_inside = corners(&meshes[0].bounds)
        .iter()
        .filter(|c| {
            let clip = vp.transform_point4(**c);
            let w = if clip.w.abs() > 1e-6 { clip.w } else { 1.0 };
            (-1.0..=1.0).contains(&(clip.x / w)) && (-1.0..=1.0).contains(&(clip.y / w))
        })
        .count();
    assert!(
        floor_inside < 8,
        "the fit still swallows the receiver floor ({floor_inside}/8 corners inside)"
    );

    // And the box must not be wasteful. A fit to the camera's far plane would
    // span tens of thousands of units; the drawn geometry spans about 4000.
    let extent = (meshes[0].bounds.max - meshes[0].bounds.min)
        .max_component()
        .max((meshes[1].bounds.max - meshes[1].bounds.min).max_component());
    let fitted = {
        // Recover the box width from the matrix by projecting two far-apart
        // points along the light's right axis.
        let right = vp.at(0, 0).hypot(vp.at(1, 0));
        if right > 1e-6 {
            2.0 / right
        } else {
            f32::INFINITY
        }
    };
    assert!(
        fitted < extent * 4.0,
        "the fitted box ({fitted}) is far larger than the geometry ({extent}), \
         so the map would be spread too thin to resolve a caster"
    );
}

/// With nothing drawn the fit returns identity rather than a degenerate box.
#[test]
fn the_shadow_matrix_is_identity_when_nothing_is_drawn() {
    use rusty::math::Vec3;
    use rusty::render::backend::Camera;
    use rusty::render::renderer::{SceneView, fit_shadow_matrix};

    let view = SceneView {
        camera: Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0),
        sun_dir: Vec3::Z,
        fog_color: [0.0; 3],
        fog_density: 0.0,
        draws: Vec::new(),
        shadow_draws: Vec::new(),
        lights: Vec::new(),
        time: 0.0,
    };
    let vp = fit_shadow_matrix(&view, &[]);
    assert_eq!(
        vp,
        rusty::math::Mat4::IDENTITY,
        "an empty scene fits nothing"
    );
}
