//! Custom shader materials (plan §A2): a shader registered by name through
//! the renderer/engine seam draws through its own pipeline, selected by
//! `Material::custom_shader`; unknown handles degrade to the forward path
//! and invalid WGSL degrades to an `Err`, never a panic.
//!
//! Geometry mirrors `coverage_transparency.rs`: the camera sits on +X
//! looking down -X at boxes centred on the X axis, the post chain is
//! isolated, and readback is BGRA (un-swizzled in the helpers below).

use rusty::Engine;
use rusty::asset::texture::TexId;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::custom_shader::PRELUDE;
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::renderer::{Draw, Material, Renderer, is_transparent};

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn offscreen_renderer(width: u32, height: u32) -> Renderer {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, width, height);
    let mut renderer = Renderer::new(gpu, 64);
    renderer.ensure_offscreen();
    renderer
}

fn render(renderer: &mut Renderer, view: &rusty::render::renderer::SceneView) -> Vec<u8> {
    let target = renderer.offscreen_view();
    renderer.render(view, Some(&target));
    renderer.readback_offscreen().expect("offscreen target")
}

fn isolated(renderer: &mut Renderer) {
    renderer.taa_enabled = false;
    renderer.fxaa_enabled = false;
    renderer.dof_enabled = false;
    renderer.ssao_enabled = false;
    renderer.ssr_enabled = false;
    renderer.bloom_iterations = 0;
    renderer.bloom_intensity = 0.0;
    renderer.vignette = 0.0;
    renderer.exposure = 1.0;
}

fn view_for(renderer: &mut Renderer, w: u32, h: u32) -> rusty::render::renderer::SceneView {
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(
        &mut world,
        &scene,
        &Camera::new(
            Vec3::new(80.0, 0.0, 0.0),
            std::f32::consts::PI,
            0.0,
            w as f32 / h as f32,
        ),
    );
    view.time = 0.0;
    view
}

fn add_box(renderer: &mut Renderer, half: Vec3) -> u32 {
    let mut builder = MeshBuilder::new();
    builder.box_at(Vec3::ZERO, half);
    let mesh = GpuMesh::new(&renderer.gpu.device, &builder);
    renderer.add_mesh(mesh)
}

/// One RGBA pixel (BGRA readback un-swizzled) at `(x, y)`.
fn pixel(frame: &[u8], w: u32, x: u32, y: u32) -> [f32; 4] {
    let idx = ((y * w + x) * 4) as usize;
    [
        frame[idx + 2] as f32,
        frame[idx + 1] as f32,
        frame[idx] as f32,
        frame[idx + 3] as f32,
    ]
}

/// Mean RGBA over the rectangle of half-extents around the frame centre.
fn centre_mean(frame: &[u8], w: u32, h: u32, half_x: u32, half_y: u32) -> [f32; 4] {
    let (cx, cy) = (w as i32 / 2, h as i32 / 2);
    let mut sum = [0f64; 4];
    let mut n = 0f64;
    for y in cy - half_y as i32..=cy + half_y as i32 {
        for x in cx - half_x as i32..=cx + half_x as i32 {
            let p = pixel(frame, w, x as u32, y as u32);
            for c in 0..4 {
                sum[c] += p[c] as f64;
            }
            n += 1.0;
        }
    }
    [sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n].map(|v| v as f32)
}

fn is_magenta(c: [f32; 4]) -> bool {
    c[0] > 120.0 && c[2] > 120.0 && c[1] < c[0] - 60.0
}

/// Differing byte count between two frames inside the centred rectangle of
/// half-extents `half`, excluding the inner rectangle (zero disables it).
fn rect_diff_count(
    a: &[u8],
    b: &[u8],
    w: u32,
    h: u32,
    half: (i32, i32),
    excl: (i32, i32),
) -> usize {
    let (half_x, half_y) = half;
    let (excl_x, excl_y) = excl;
    let (cx, cy) = (w as i32 / 2, h as i32 / 2);
    let mut diffs = 0usize;
    for y in cy - half_y..=cy + half_y {
        for x in cx - half_x..=cx + half_x {
            if excl_x > 0 && (x - cx).abs() <= excl_x && (y - cy).abs() <= excl_y {
                continue;
            }
            let idx = ((y as u32 * w + x as u32) * 4) as usize;
            for c in 0..4 {
                if a[idx + c] != b[idx + c] {
                    diffs += 1;
                }
            }
        }
    }
    diffs
}

const MAGENTA_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  var out: FragmentOutput;
  out.color = vec4<f32>(1.0, 0.0, 1.0, 1.0);
  out.velocity = motion_vector(input.world);
  return out;
}
"#;

const TINT_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  var out: FragmentOutput;
  out.color = material.tint * input.color;
  out.velocity = motion_vector(input.world);
  return out;
}
"#;

fn custom_wgsl(body: &str) -> String {
    format!("{PRELUDE}\n{body}")
}

fn register(renderer: &mut Renderer, name: &str, body: &str) -> u32 {
    renderer
        .register_custom_shader(name, &custom_wgsl(body))
        .unwrap_or_else(|e| panic!("register '{name}': {e}"))
}

/// A custom shader renders its own colour (constant magenta), where the
/// same geometry with a plain material shows the lit forward path instead.
#[test]
fn custom_shader_renders_its_own_colour() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = register(&mut renderer, "magenta_test", MAGENTA_BODY);
    let custom_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([1.0, 1.0, 1.0, 1.0])
            .custom_shader(handle),
    );
    let plain_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([0.25, 0.85, 0.3, 1.0])
            .rough(0.9),
    );
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh,
        material: custom_mat,
        model: Mat4::IDENTITY,
    });

    let custom_centre = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);
    assert!(
        is_magenta(custom_centre),
        "custom draw is not magenta: {custom_centre:?}"
    );

    view.draws[0].material = plain_mat;
    let plain_frame = render(&mut renderer, &view);
    let plain_centre = centre_mean(&plain_frame, w, h, 3, 2);
    assert!(
        !is_magenta(plain_centre),
        "control draw unexpectedly magenta: {plain_centre:?}"
    );
}

/// The custom fragment stage reads the draw's material (`material.tint`
/// changes the colour) and the custom vertex stage runs the standard
/// path (the draw's `model` moves the rendered box).
#[test]
fn custom_shader_uses_material_tint_and_std_vertex() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = register(&mut renderer, "tint_test", TINT_BODY);
    let red_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([1.0, 0.15, 0.1, 1.0])
            .custom_shader(handle),
    );
    let green_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([0.15, 1.0, 0.2, 1.0])
            .custom_shader(handle),
    );
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh,
        material: red_mat,
        model: Mat4::IDENTITY,
    });

    let red_centre = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);
    assert!(
        red_centre[0] > red_centre[1] + 60.0,
        "tint red not red-dominant: {red_centre:?}"
    );

    view.draws[0].material = green_mat;
    let green_centre = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);
    assert!(
        green_centre[1] > green_centre[0] + 60.0,
        "tint green not green-dominant: {green_centre:?}"
    );

    // std_vertex/draw_params path: the same draw translated by `model`
    // leaves the centre (it renders off-centre instead).
    view.draws[0].material = red_mat;
    view.draws[0].model = Mat4::translation(Vec3::new(0.0, 35.0, 0.0));
    let moved_centre = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);
    assert!(
        moved_centre[0] < moved_centre[1] + 10.0,
        "translated custom draw still covers the centre: moved {moved_centre:?} vs centred {red_centre:?}"
    );
}

/// A custom draw depth-tests like any opaque draw: behind a nearer
/// opaque box it is hidden where the box covers and visible beside it.
#[test]
fn custom_shader_depth_tests_against_opaque() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = register(&mut renderer, "magenta_depth", MAGENTA_BODY);
    let custom_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([1.0, 1.0, 1.0, 1.0])
            .custom_shader(handle),
    );
    let opaque_mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.9, 0.2, 0.1, 1.0])
            .rough(0.9),
    );
    let big = add_box(&mut renderer, Vec3::new(8.0, 32.0, 32.0));
    let small = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh: big,
        material: custom_mat,
        model: Mat4::IDENTITY,
    });
    view.draws.push(Draw {
        mesh: small,
        material: opaque_mat,
        model: Mat4::translation(Vec3::new(40.0, 0.0, 0.0)),
    });
    let frame = render(&mut renderer, &view);
    let centre = pixel(&frame, w, w / 2, h / 2);
    assert!(
        !is_magenta(centre),
        "far custom box drew over the near opaque box at the centre: {centre:?}"
    );
    let beside = pixel(&frame, w, w / 2 + 15, h / 2);
    assert!(
        is_magenta(beside),
        "far custom box not visible beside the opaque box: {beside:?}"
    );

    // Control: without the occluder the centre is the custom colour, so
    // the centre above was hidden by depth, not by a missing draw.
    view.draws.retain(|d| d.mesh == big);
    let control = pixel(&render(&mut renderer, &view), w, w / 2, h / 2);
    assert!(
        is_magenta(control),
        "custom box alone is not magenta at the centre: {control:?}"
    );
}

/// Invalid WGSL (syntax error, and valid WGSL with a missing entry point)
/// returns an `Err` naming the shader, registers nothing, and leaves the
/// renderer rendering the next frame unchanged — no panic.
#[test]
fn invalid_custom_shader_returns_err_and_leaves_renderer_usable() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let red_mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.9, 0.2, 0.1, 1.0])
            .rough(0.9),
    );
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh,
        material: red_mat,
        model: Mat4::IDENTITY,
    });
    let before = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);
    assert!(
        before[0] > before[1] + 20.0,
        "control frame is not the red box: {before:?}"
    );

    let syntax_err = renderer
        .register_custom_shader("broken_syntax", &custom_wgsl("this is {{{ not wgsl"))
        .expect_err("syntax-error WGSL must be rejected");
    assert!(
        syntax_err.contains("broken_syntax"),
        "error does not name the shader: {syntax_err}"
    );

    let no_vertex = r#"
@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  var out: FragmentOutput;
  out.color = vec4<f32>(1.0);
  out.velocity = vec2<f32>(0.0);
  return out;
}
"#;
    let entry_err = renderer
        .register_custom_shader("missing_entry", &custom_wgsl(no_vertex))
        .expect_err("a missing vs_main entry point must be rejected");
    assert!(
        entry_err.contains("missing_entry"),
        "error does not name the shader: {entry_err}"
    );

    assert!(renderer.custom_shaders.is_empty());
    assert_eq!(renderer.custom_shader_handle("broken_syntax"), None);
    assert_eq!(renderer.custom_shader_handle("missing_entry"), None);

    let after = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);
    for c in 0..3 {
        assert!(
            (after[c] - before[c]).abs() <= 3.0,
            "frame changed after failed registrations: {before:?} -> {after:?}"
        );
    }
}

/// An out-of-range custom handle degrades to the forward path: the frame
/// is byte-identical to the same material without a custom handle.
#[test]
fn unknown_custom_handle_forwards_to_the_scene_pipeline() {
    fn frame(with_unknown_handle: bool) -> Vec<u8> {
        let (w, h) = (128u32, 96u32);
        let mut renderer = offscreen_renderer(w, h);
        isolated(&mut renderer);
        let mut def = Material::new(TexId::Rock)
            .tinted([0.85, 0.3, 0.15, 1.0])
            .rough(0.9);
        if with_unknown_handle {
            def = def.custom_shader(999);
        }
        let mat = renderer.add_material(def);
        let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
        let mut view = view_for(&mut renderer, w, h);
        view.draws.push(Draw {
            mesh,
            material: mat,
            model: Mat4::IDENTITY,
        });
        render(&mut renderer, &view)
    }

    assert_eq!(
        frame(true),
        frame(false),
        "unknown custom handle changed the frame"
    );
}

/// A transparent material (tint alpha < 1) with a valid custom handle
/// joins the transparent pass (§A2-blend, replacing the old A2
/// opaque-only routing): `is_transparent` reports it transparent (the
/// predicate is unchanged) and the draw is skipped in the depth resolve,
/// so with SSAO on it leaves the wall around its footprint untouched —
/// while an opaque custom ghost (differential control) writes the
/// resolve and darkens the annulus exactly like an opaque box.
#[test]
fn transparent_custom_draw_is_skipped_by_the_depth_pre_pass() {
    let faded_custom = Material::new(TexId::Flat)
        .tinted([1.0, 0.0, 1.0, 0.5])
        .custom_shader(0);
    assert!(
        is_transparent(&faded_custom),
        "is_transparent predicate changed for a tint-alpha material"
    );
    assert!(
        is_transparent(&faded_custom.blended()),
        "is_transparent predicate changed for a blended material"
    );

    fn wall_frame(with_ghost: bool, ghost_opaque: bool) -> Vec<u8> {
        let (w, h) = (128u32, 96u32);
        let mut renderer = offscreen_renderer(w, h);
        isolated(&mut renderer);
        renderer.ssao_enabled = true;
        renderer.ssao_radius = 48.0;
        renderer.ssao_intensity = 1.0;
        let handle = register(&mut renderer, "tint_wall", TINT_BODY);
        let wall_mat = renderer.add_material(
            Material::new(TexId::Rock)
                .tinted([0.7, 0.7, 0.72, 1.0])
                .rough(0.9),
        );
        let wall = add_box(&mut renderer, Vec3::new(5.0, 60.0, 40.0));
        let mut view = view_for(&mut renderer, w, h);
        view.draws.push(Draw {
            mesh: wall,
            material: wall_mat,
            model: Mat4::IDENTITY,
        });
        if with_ghost {
            // Opaque control: tint alpha 1 (not transparent). Transparent
            // case: tint alpha 0.5, which the TINT_BODY fragment outputs
            // as its blend alpha.
            let ghost_tint = if ghost_opaque {
                [1.0, 0.0, 1.0, 1.0]
            } else {
                [1.0, 0.0, 1.0, 0.5]
            };
            let ghost_mat = renderer.add_material(
                Material::new(TexId::Flat)
                    .tinted(ghost_tint)
                    .custom_shader(handle),
            );
            let ghost = add_box(&mut renderer, Vec3::new(5.0, 5.0, 5.0));
            view.draws.push(Draw {
                mesh: ghost,
                material: ghost_mat,
                model: Mat4::translation(Vec3::new(55.0, 0.0, 0.0)),
            });
        }
        render(&mut renderer, &view)
    }

    let (w, h) = (128u32, 96u32);
    let wall_only = wall_frame(false, false);
    let with_ghost = wall_frame(true, false);
    let with_opaque_ghost = wall_frame(true, true);
    // Control: an opaque custom ghost writes the depth resolve, so it
    // darkens the wall annulus via SSAO.
    let control = rect_diff_count(&with_opaque_ghost, &wall_only, w, h, (34, 26), (16, 16));
    assert!(
        control > 0,
        "opaque custom control box made no SSAO annulus change \
         (test would be vacuous)"
    );
    // The transparent custom box blends over the wall inside its
    // footprint...
    let footprint = rect_diff_count(&with_ghost, &wall_only, w, h, (8, 8), (0, 0));
    assert!(
        footprint > 0,
        "the transparent custom box did not render over the wall"
    );
    // ...but the wall around it is pixel-identical: skipped in the
    // depth pre-pass, exactly like an ordinary transparent draw.
    let annulus = rect_diff_count(&with_ghost, &wall_only, w, h, (34, 26), (16, 16));
    assert_eq!(
        annulus, 0,
        "transparent custom box changed SSAO wall pixels outside its \
         footprint: it wrote the depth resolve instead of being \
         skipped in the pre-pass"
    );
}

/// The engine wrapper registers by name, looks up by handle, replaces a
/// same-name registration in place (same handle, still one entry), and a
/// failed re-registration keeps the previous pipeline.
#[test]
fn engine_register_custom_shader_and_handle_lookup() {
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    let first = engine
        .register_custom_shader("engine_tint", &custom_wgsl(TINT_BODY))
        .expect("engine registration failed");
    assert_eq!(first, 0);
    assert_eq!(engine.custom_shader_handle("engine_tint"), Some(0));
    assert_eq!(engine.custom_shader_handle("not_registered"), None);

    let again = engine
        .register_custom_shader("engine_tint", &custom_wgsl(MAGENTA_BODY))
        .expect("engine re-registration failed");
    assert_eq!(
        again, 0,
        "re-registering a name must return the same handle"
    );
    assert_eq!(engine.renderer.custom_shaders.len(), 1);
    assert_eq!(engine.renderer.custom_shaders[0].name, "engine_tint");

    let err = engine
        .register_custom_shader("engine_tint", "definitely not wgsl {{{")
        .expect_err("invalid re-registration must fail");
    assert!(
        err.contains("engine_tint"),
        "error does not name the shader: {err}"
    );
    assert_eq!(engine.renderer.custom_shaders.len(), 1);
    assert_eq!(
        engine.custom_shader_handle("engine_tint"),
        Some(0),
        "failed re-registration dropped the existing pipeline"
    );
}

/// Instanced draws use `custom_shader`: the same material through the
/// instanced queue renders the custom colour, byte-identical to the
/// direct custom draw at the same transform (the deeper parity suites
/// live in `coverage_custom_shader_instancing.rs`).
#[test]
fn instanced_draws_use_custom_shader() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = register(&mut renderer, "magenta_instanced", MAGENTA_BODY);
    let mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.9, 0.9, 0.9, 1.0])
            .rough(0.9)
            .custom_shader(handle),
    );
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));

    // Direct control: the custom pipeline really is magenta.
    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh,
        material: mat,
        model: Mat4::translation(Vec3::new(40.0, 0.0, 0.0)),
    });
    let direct_frame = render(&mut renderer, &view);
    let direct = centre_mean(&direct_frame, w, h, 3, 2);
    assert!(
        is_magenta(direct),
        "direct custom draw is not magenta: {direct:?}"
    );

    // The same material instanced at the same transform: the custom
    // pipeline, magenta centre, byte-identical to the direct draw.
    let instanced_view = view_for(&mut renderer, w, h);
    let instances =
        renderer.add_instance_transforms(&[Mat4::translation(Vec3::new(40.0, 0.0, 0.0))]);
    renderer.queue_instanced_draw(mesh, mat, instances);
    let instanced_frame = render(&mut renderer, &instanced_view);
    let instanced = centre_mean(&instanced_frame, w, h, 3, 2);
    assert!(
        is_magenta(instanced),
        "instanced draw did not use the custom shader: {instanced:?}"
    );
    assert_eq!(
        instanced_frame, direct_frame,
        "instanced custom frame differs from the direct custom draw at the same transform"
    );
}

/// The prelude's motion-vector formula is the scene fragment stage's,
/// line for line — the pin that keeps TAA reprojection honest for custom
/// draws if either shader drifts.
#[test]
fn prelude_motion_vector_formula_matches_scene_shader() {
    let scene = include_str!("../src/render/shaders/scene.wgsl");
    for needle in [
        "draw_params.velocity.xyz * draw_params.velocity.w",
        "camera.prev_view_proj",
        "screen_uv(cur_clip) - screen_uv(prev_clip)",
    ] {
        assert!(scene.contains(needle), "scene.wgsl lost `{needle}`");
        assert!(PRELUDE.contains(needle), "PRELUDE lost `{needle}`");
    }
    assert!(PRELUDE.contains("fn std_vertex"));
    assert!(PRELUDE.contains("fn motion_vector(world : vec3<f32>) -> vec2<f32>"));
    assert!(PRELUDE.contains("@group(2) @binding(0) var<uniform> draw_params"));
    assert!(PRELUDE.contains("@group(1) @binding(3) var<uniform> material"));
}

/// Two overlapping transparent custom draws (fragment outputs
/// `material.tint`, tint alpha 0.5) blend back-to-front in any
/// submission order (§A2-blend): the frames are byte-identical, the
/// overlap shows both colours, and a near transparent custom draw does
/// not depth-occlude the far one (depth writes are off).
#[test]
fn transparent_custom_draws_blend_back_to_front_in_any_order() {
    #[derive(Clone, Copy)]
    enum Layer {
        NearRed,
        FarBlue,
    }

    fn layered_frame(layers: &[Layer]) -> Vec<u8> {
        let (w, h) = (128u32, 96u32);
        let mut renderer = offscreen_renderer(w, h);
        isolated(&mut renderer);
        let handle = register(&mut renderer, "tint_blend_test", TINT_BODY);
        let red = renderer.add_material(
            Material::new(TexId::Flat)
                .tinted([1.0, 0.1, 0.1, 0.5])
                .custom_shader(handle),
        );
        let blue = renderer.add_material(
            Material::new(TexId::Flat)
                .tinted([0.1, 0.2, 1.0, 0.5])
                .custom_shader(handle),
        );
        let backdrop_mat = renderer.add_material(
            Material::new(TexId::Rock)
                .tinted([0.08, 0.08, 0.08, 1.0])
                .rough(0.9),
        );
        let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
        let backdrop = add_box(&mut renderer, Vec3::new(16.0, 16.0, 16.0));
        let mut view = view_for(&mut renderer, w, h);
        view.draws.push(Draw {
            mesh: backdrop,
            material: backdrop_mat,
            model: Mat4::translation(Vec3::new(-30.0, 0.0, 0.0)),
        });
        for layer in layers {
            let (material, x) = match layer {
                Layer::NearRed => (red, 40.0),
                Layer::FarBlue => (blue, 0.0),
            };
            view.draws.push(Draw {
                mesh,
                material,
                model: Mat4::translation(Vec3::new(x, 0.0, 0.0)),
            });
        }
        render(&mut renderer, &view)
    }

    let (w, h) = (128u32, 96u32);
    let near_first = layered_frame(&[Layer::NearRed, Layer::FarBlue]);
    let far_first = layered_frame(&[Layer::FarBlue, Layer::NearRed]);
    assert_eq!(
        near_first, far_first,
        "submission order changed the transparent custom frame"
    );

    let near_only = centre_mean(&layered_frame(&[Layer::NearRed]), w, h, 4, 3);
    let far_only = centre_mean(&layered_frame(&[Layer::FarBlue]), w, h, 4, 3);
    let overlap = centre_mean(&far_first, w, h, 4, 3);
    assert!(
        near_only[0] > near_only[2] + 4.0,
        "near-only is not red-dominant: {near_only:?}"
    );
    assert!(
        far_only[2] > far_only[0] + 4.0,
        "far-only is not blue-dominant: {far_only:?}"
    );
    assert!(
        overlap[0] > far_only[0] + 6.0,
        "near red missing from overlap: overlap {overlap:?} vs far-only {far_only:?}"
    );
    assert!(
        overlap[2] > near_only[2] + 6.0,
        "far blue missing from overlap (depth-occluded by the near \
         transparent custom draw): overlap {overlap:?} vs near-only {near_only:?}"
    );
}

/// An opaque custom material still renders in the opaque phase: it
/// hides/overwrites what is behind it, and a nearer transparent custom
/// draw blends over it (the opaque draw writes depth in the opaque
/// phase; the transparent draw sorts after it).
#[test]
fn opaque_custom_material_still_renders_in_the_opaque_phase() {
    fn hides_backdrop() -> [f32; 4] {
        let (w, h) = (128u32, 96u32);
        let mut renderer = offscreen_renderer(w, h);
        isolated(&mut renderer);
        let handle = register(&mut renderer, "magenta_opaque_phase", MAGENTA_BODY);
        let custom_mat = renderer.add_material(
            Material::new(TexId::Flat)
                .tinted([1.0, 1.0, 1.0, 1.0])
                .custom_shader(handle),
        );
        let backdrop_mat = renderer.add_material(
            Material::new(TexId::Rock)
                .tinted([0.08, 0.08, 0.08, 1.0])
                .rough(0.9),
        );
        let custom_mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
        let backdrop = add_box(&mut renderer, Vec3::new(16.0, 16.0, 16.0));
        let mut view = view_for(&mut renderer, w, h);
        view.draws.push(Draw {
            mesh: backdrop,
            material: backdrop_mat,
            model: Mat4::translation(Vec3::new(-30.0, 0.0, 0.0)),
        });
        view.draws.push(Draw {
            mesh: custom_mesh,
            material: custom_mat,
            model: Mat4::IDENTITY,
        });
        centre_mean(&render(&mut renderer, &view), w, h, 3, 2)
    }

    let centre = hides_backdrop();
    assert!(
        is_magenta(centre),
        "opaque custom box did not hide the backdrop behind it: {centre:?}"
    );

    // Far opaque custom (green) + near transparent custom (blue),
    // submitted near-first (the worst order for the opaque phase): the
    // centre is the blend of the two — green and blue both well above
    // red — not blue-over-sky and not the far green alone.
    fn blended_centre(with_transparent: bool) -> [f32; 4] {
        let (w, h) = (128u32, 96u32);
        let mut renderer = offscreen_renderer(w, h);
        isolated(&mut renderer);
        let handle = register(&mut renderer, "tint_opaque_phase", TINT_BODY);
        let green = renderer.add_material(
            Material::new(TexId::Flat)
                .tinted([0.1, 1.0, 0.2, 1.0])
                .custom_shader(handle),
        );
        let blue = renderer.add_material(
            Material::new(TexId::Flat)
                .tinted([0.1, 0.2, 1.0, 0.5])
                .custom_shader(handle),
        );
        let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
        let big_mesh = add_box(&mut renderer, Vec3::new(8.0, 12.0, 12.0));
        let mut view = view_for(&mut renderer, w, h);
        if with_transparent {
            view.draws.push(Draw {
                mesh,
                material: blue,
                model: Mat4::translation(Vec3::new(40.0, 0.0, 0.0)),
            });
        }
        view.draws.push(Draw {
            mesh: big_mesh,
            material: green,
            model: Mat4::IDENTITY,
        });
        centre_mean(&render(&mut renderer, &view), w, h, 3, 2)
    }

    let opaque_only = blended_centre(false);
    assert!(
        opaque_only[1] > opaque_only[2] + 40.0,
        "opaque custom control is not green-dominant: {opaque_only:?}"
    );
    let blended = blended_centre(true);
    assert!(
        blended[1] > blended[0] + 30.0 && blended[2] > blended[0] + 30.0,
        "transparent custom did not blend over the opaque custom box \
         (phase order wrong): blended {blended:?} vs opaque-only {opaque_only:?}"
    );
}

/// A custom transparent draw and an ordinary transparent draw share one
/// back-to-front sort (§A2-blend): both submission orders render
/// byte-identical frames with both colours in the overlap.
#[test]
fn custom_transparent_draw_sorts_with_ordinary_transparent_draws() {
    #[derive(Clone, Copy)]
    enum Layer {
        CustomNearRed,
        OrdinaryFarBlue,
    }

    fn layered_frame(layers: &[Layer]) -> Vec<u8> {
        let (w, h) = (128u32, 96u32);
        let mut renderer = offscreen_renderer(w, h);
        isolated(&mut renderer);
        let handle = register(&mut renderer, "tint_mixed_sort_test", TINT_BODY);
        let red = renderer.add_material(
            Material::new(TexId::Flat)
                .tinted([1.0, 0.1, 0.1, 0.5])
                .custom_shader(handle),
        );
        let blue = renderer.add_material(
            Material::new(TexId::Rock)
                .tinted([0.15, 0.2, 0.9, 1.0])
                .rough(0.9)
                .faded(0.5),
        );
        let backdrop_mat = renderer.add_material(
            Material::new(TexId::Rock)
                .tinted([0.08, 0.08, 0.08, 1.0])
                .rough(0.9),
        );
        let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
        let backdrop = add_box(&mut renderer, Vec3::new(16.0, 16.0, 16.0));
        let mut view = view_for(&mut renderer, w, h);
        view.draws.push(Draw {
            mesh: backdrop,
            material: backdrop_mat,
            model: Mat4::translation(Vec3::new(-30.0, 0.0, 0.0)),
        });
        for layer in layers {
            let (material, x) = match layer {
                Layer::CustomNearRed => (red, 40.0),
                Layer::OrdinaryFarBlue => (blue, 0.0),
            };
            view.draws.push(Draw {
                mesh,
                material,
                model: Mat4::translation(Vec3::new(x, 0.0, 0.0)),
            });
        }
        render(&mut renderer, &view)
    }

    let (w, h) = (128u32, 96u32);
    let custom_first = layered_frame(&[Layer::CustomNearRed, Layer::OrdinaryFarBlue]);
    let ordinary_first = layered_frame(&[Layer::OrdinaryFarBlue, Layer::CustomNearRed]);
    assert_eq!(
        custom_first, ordinary_first,
        "submission order changed the mixed transparent frame"
    );

    let near_only = centre_mean(&layered_frame(&[Layer::CustomNearRed]), w, h, 4, 3);
    let far_only = centre_mean(&layered_frame(&[Layer::OrdinaryFarBlue]), w, h, 4, 3);
    let overlap = centre_mean(&custom_first, w, h, 4, 3);
    assert!(
        overlap[0] > far_only[0] + 6.0,
        "custom near red missing from overlap: overlap {overlap:?} vs far-only {far_only:?}"
    );
    assert!(
        overlap[2] > near_only[2] + 6.0,
        "ordinary far blue missing from overlap: overlap {overlap:?} vs near-only {near_only:?}"
    );
}

/// An unknown custom handle on a transparent material still routes to
/// the ordinary scene transparent pipeline (§A2-blend): byte-identical
/// to the same material without a handle, and transparent (the far
/// layer blends through the near one instead of being occluded).
#[test]
fn unknown_custom_handle_transparent_material_still_uses_the_scene_transparent_pipeline() {
    fn frame(with_unknown_handle: bool, with_far: bool) -> Vec<u8> {
        let (w, h) = (128u32, 96u32);
        let mut renderer = offscreen_renderer(w, h);
        isolated(&mut renderer);
        let mut red_def = Material::new(TexId::Rock)
            .tinted([0.9, 0.15, 0.1, 1.0])
            .rough(0.9)
            .faded(0.5);
        if with_unknown_handle {
            red_def = red_def.custom_shader(999);
        }
        let red = renderer.add_material(red_def);
        let blue = renderer.add_material(
            Material::new(TexId::Rock)
                .tinted([0.15, 0.2, 0.9, 1.0])
                .rough(0.9)
                .faded(0.5),
        );
        let backdrop_mat = renderer.add_material(
            Material::new(TexId::Rock)
                .tinted([0.08, 0.08, 0.08, 1.0])
                .rough(0.9),
        );
        let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
        let backdrop = add_box(&mut renderer, Vec3::new(16.0, 16.0, 16.0));
        let mut view = view_for(&mut renderer, w, h);
        view.draws.push(Draw {
            mesh: backdrop,
            material: backdrop_mat,
            model: Mat4::translation(Vec3::new(-30.0, 0.0, 0.0)),
        });
        // Near red first: the worst order if the near layer wrote depth.
        view.draws.push(Draw {
            mesh,
            material: red,
            model: Mat4::translation(Vec3::new(40.0, 0.0, 0.0)),
        });
        if with_far {
            view.draws.push(Draw {
                mesh,
                material: blue,
                model: Mat4::IDENTITY,
            });
        }
        render(&mut renderer, &view)
    }

    let (w, h) = (128u32, 96u32);
    let plain = frame(false, true);
    assert_eq!(
        frame(true, true),
        plain,
        "unknown custom handle changed the transparent frame"
    );
    let near_only = centre_mean(&frame(false, false), w, h, 4, 3);
    let overlap = centre_mean(&plain, w, h, 4, 3);
    assert!(
        overlap[2] > near_only[2] + 6.0,
        "far blue did not blend through the near layer (not routed to \
         the transparent pipeline): overlap {overlap:?} vs near-only {near_only:?}"
    );
}

/// With the two-pipeline build (§A2-blend), a failed registration still
/// registers nothing and leaves an existing same-name pair untouched:
/// the old shader keeps rendering after a broken re-registration.
#[test]
fn invalid_shader_still_errors_and_registers_nothing() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = register(&mut renderer, "still_valid", MAGENTA_BODY);
    assert_eq!(handle, 0, "first registration is not handle 0");
    let mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([1.0, 1.0, 1.0, 1.0])
            .custom_shader(handle),
    );
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let before = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);
    assert!(is_magenta(before), "valid shader not magenta: {before:?}");

    let err = renderer
        .register_custom_shader("still_valid", &custom_wgsl("this is {{{ not wgsl"))
        .expect_err("broken re-registration must fail");
    assert!(
        err.contains("still_valid"),
        "error does not name the shader: {err}"
    );
    let err = renderer
        .register_custom_shader("never_registered", "definitely not wgsl {{{")
        .expect_err("broken new registration must fail");
    assert!(
        err.contains("never_registered"),
        "error does not name the shader: {err}"
    );

    assert_eq!(renderer.custom_shaders.len(), 1);
    assert_eq!(renderer.custom_shader_handle("still_valid"), Some(0));
    assert_eq!(renderer.custom_shader_handle("never_registered"), None);

    let after = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);
    assert!(
        is_magenta(after),
        "failed re-registration replaced the working pipeline: {after:?}"
    );
}
