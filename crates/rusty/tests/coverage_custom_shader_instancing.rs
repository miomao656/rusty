//! Custom shader materials on the instanced draw path (A2 follow-up): an
//! instanced entry whose material carries a valid `custom_shader` handle
//! draws through that shader's pipeline with its per-instance matrices
//! (group 3 = the entry's instance group, so a `std_vertex(inst, input)`
//! vertex stage gets the instance transform), instead of ignoring the
//! handle. Opaque materials use the opaque custom pipeline; transparent
//! ones use the transparent variant (depth writes off) while staying
//! unsorted in the instanced phase. Unknown handles keep degrading to the
//! scene pipeline. A non-wind opaque custom instanced entry rides the
//! mesh-shader path through its per-shader mesh variant when the path is
//! armed and the adapter's task-grid limit fits (transparent/wind-flagged
//! entries stay raster).
//!
//! Patterns mirror `coverage_instancing.rs` (offscreen renderer, baked
//! geometry controls), `coverage_custom_shader_lit.rs` /
//! `coverage_custom_shader_textures.rs` (bit-identical plain-branch
//! reproduction) and `coverage_custom_shader_wind.rs` (sway geometry).

use rusty::Engine;
use rusty::asset::texture::TexId;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{Camera, Gpu, software_rasterizer};
use rusty::render::custom_shader::{PRELUDE, PRELUDE_TEXTURED};
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::renderer::{Draw, Material, PointLightGpu, Renderer, SceneView};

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

fn render(renderer: &mut Renderer, view: &SceneView) -> Vec<u8> {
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

/// A yaw-PI view from `eye` (looking down -X at the origin axis), no draws.
fn view_from(eye: Vec3, w: u32, h: u32, time: f32) -> SceneView {
    SceneView {
        camera: Camera::new(eye, std::f32::consts::PI, 0.0, w as f32 / h as f32),
        sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
        fog_color: [0.42, 0.46, 0.52],
        fog_density: 0.00011,
        draws: Vec::new(),
        shadow_draws: Vec::new(),
        lights: Vec::new(),
        time,
    }
}

fn add_box(renderer: &mut Renderer, half: Vec3) -> u32 {
    let mut builder = MeshBuilder::new();
    builder.box_at(Vec3::ZERO, half);
    let mesh = GpuMesh::new(&renderer.gpu.device, &builder);
    renderer.add_mesh(mesh)
}

fn register(renderer: &mut Renderer, name: &str, wgsl: &str) -> u32 {
    renderer
        .register_custom_shader(name, wgsl)
        .unwrap_or_else(|e| panic!("register '{name}': {e}"))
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

/// Mean RGBA over a rectangle.
fn rect_mean(frame: &[u8], w: u32, x0: u32, x1: u32, y0: u32, y1: u32) -> [f32; 4] {
    let mut sum = [0f64; 4];
    let mut n = 0f64;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = pixel(frame, w, x, y);
            for c in 0..4 {
                sum[c] += p[c] as f64;
            }
            n += 1.0;
        }
    }
    [sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n].map(|v| v as f32)
}

/// Mean RGBA over a small rectangle at the frame centre.
fn centre_mean(frame: &[u8], w: u32, h: u32) -> [f32; 4] {
    rect_mean(frame, w, w / 2 - 3, w / 2 + 4, h / 2 - 2, h / 2 + 3)
}

/// (differing bytes, differing pixels, max byte diff, mean abs diff).
fn diff_stats(a: &[u8], b: &[u8]) -> (usize, usize, u8, f64) {
    assert_eq!(a.len(), b.len(), "frame sizes differ");
    let mut bytes = 0usize;
    let mut pixels = 0usize;
    let mut max = 0u8;
    let mut sum = 0u64;
    for (pa, pb) in a.chunks(4).zip(b.chunks(4)) {
        let mut differs = false;
        for c in 0..4 {
            let d = pa[c].abs_diff(pb[c]);
            if d > 0 {
                bytes += 1;
                differs = true;
            }
            max = max.max(d);
            sum += d as u64;
        }
        if differs {
            pixels += 1;
        }
    }
    (bytes, pixels, max, sum as f64 / a.len() as f64)
}

/// RGB-only equality (per-pixel bytes 0..3 of the BGRA readback): the
/// legacy opaque-pipeline check ignores the written alpha channel.
fn rgb_equal(a: &[u8], b: &[u8]) -> bool {
    assert_eq!(a.len(), b.len(), "frame sizes differ");
    a.chunks(4)
        .zip(b.chunks(4))
        .all(|(pa, pb)| pa[..3] == pb[..3])
}

/// The fragment half shared by the textured-lit bodies below: the exact
/// plain-branch reproduction (the textures suite's bit-identical pattern).
const TEXTURED_FRAGMENT: &str = r#"
@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  var albedo = material_albedo(input.uv);
  var nm = material_normal(input.uv);
  albedo *= input.color;
  if albedo.a * material.alpha < 0.02 {
    discard;
  }
  var n = normalize(input.normal);
  let t = normalize(input.tangent - n * dot(n, input.tangent));
  let b = cross(n, t);
  let tbn = mat3x3<f32>(t, b, n);
  n = normalize(tbn * nm);
  let color = shade_lit(albedo, input.world, n, input.light_uv, material.roughness, material.metallic,
      (albedo.rgb * material.emissive_rgb.w + material.emissive_rgb.rgb) * material.emissive);
  var velocity = motion_vector(input.world);
  return FragmentOutput(vec4<f32>(color, albedo.a * material.alpha), velocity);
}
"#;

fn textured_wgsl(vertex_body: &str) -> String {
    format!("{PRELUDE_TEXTURED}\n{vertex_body}\n{TEXTURED_FRAGMENT}")
}

/// The standard vertex path: instance branch included.
const STD_VERTEX_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}
"#;

/// Distinctness control: a hand-written vertex stage that ignores the
/// instance index and the per-draw model alike (identity world). Instanced
/// through the queue it collapses every instance onto the origin mesh.
const NO_INSTANCE_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) _inst: u32, input: VertexInput) -> VertexOutput {
  var out : VertexOutput;
  out.world = input.pos;
  out.normal = input.normal;
  out.uv = input.uv;
  out.tangent = input.tangent;
  out.color = input.color;
  out.clip = camera.view_proj * vec4<f32>(input.pos, 1.0);
  let lp = light_block.shadow_view_proj * vec4<f32>(input.pos, 1.0);
  out.light_uv = vec4<f32>(lp.xyz * 0.5 + vec3<f32>(0.5), lp.w);
  return out;
}
"#;

/// The four instance transforms of the match test: pure translation, and
/// translation∘rotation∘scale mixes (uniform and non-uniform).
fn match_transforms() -> [Mat4; 4] {
    [
        Mat4::translation(Vec3::new(0.0, -27.0, 0.0)),
        Mat4::translation(Vec3::new(0.0, -9.0, 1.0))
            * Mat4::rotation_z(0.5)
            * Mat4::scaling(Vec3::new(0.85, 0.85, 0.85)),
        Mat4::translation(Vec3::new(0.0, 9.0, -1.0))
            * Mat4::rotation_z(-0.35)
            * Mat4::scaling(Vec3::new(1.05, 0.9, 1.0)),
        Mat4::translation(Vec3::new(0.0, 27.0, 0.0))
            * Mat4::rotation_z(0.9)
            * Mat4::scaling(Vec3::new(0.95, 0.95, 0.95)),
    ]
}

fn sand() -> Material {
    Material::new(TexId::Sand)
        .tinted([0.85, 0.65, 0.4, 1.0])
        .rough(0.45)
        .metal(0.25)
        .glow(0.3)
}

/// A lit textured custom shader through the instanced queue is
/// byte-identical to the standard instanced material; a vertex stage that
/// ignores the instance index changes the frame (the instance-matrix path
/// is really exercised); and the same custom material through four
/// ordinary `Draw::model` draws matches the instanced frame.
#[test]
fn instanced_custom_shader_matches_the_standard_instanced_material() {
    let (w, h) = (160u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    renderer.ibl_enabled = true;
    let handle = register(
        &mut renderer,
        "instanced_lit_exact",
        &textured_wgsl(STD_VERTEX_BODY),
    );
    let blind_handle = register(
        &mut renderer,
        "instanced_lit_no_instance",
        &textured_wgsl(NO_INSTANCE_BODY),
    );
    let standard_mat = renderer.add_material(sand());
    let custom_mat = renderer.add_material(sand().custom_shader(handle));
    let blind_mat = renderer.add_material(sand().custom_shader(blind_handle));
    let mesh = add_box(&mut renderer, Vec3::new(6.0, 6.0, 6.0));
    let transforms = match_transforms();
    let instances = renderer.add_instance_transforms(&transforms);

    let mut view = view_from(Vec3::new(60.0, 0.0, 0.0), w, h, 0.0);
    view.lights.push(PointLightGpu {
        position: Vec3::new(40.0, 15.0, 25.0),
        radius: 250.0,
        color: [1.0, 0.7, 0.35],
        intensity: 1.5,
    });

    // Custom through the instanced queue.
    renderer.queue_instanced_draw(mesh, custom_mat, instances);
    let custom_instanced = render(&mut renderer, &view);

    // The same mesh/material (no custom handle) through the standard
    // instanced scene pipeline.
    renderer.queue_instanced_draw(mesh, standard_mat, instances);
    let standard_instanced = render(&mut renderer, &view);

    // Sanity: geometry really drew (not the sky-only frame).
    let sky = render(&mut renderer, &view);
    assert_ne!(
        custom_instanced, sky,
        "the instanced custom draw drew nothing"
    );

    let (bytes, pixels, max, mean) = diff_stats(&standard_instanced, &custom_instanced);
    eprintln!(
        "instanced textured custom vs standard instanced: {bytes} differing bytes, \
         {pixels} differing pixels (of {}), max byte diff {max}, mean abs diff {mean:.6}",
        w * h
    );
    assert_eq!(
        bytes, 0,
        "instanced custom frame differs from the standard instanced material: \
         {bytes} bytes / {pixels} pixels, max {max}, mean {mean:.6}"
    );

    // Distinctness control: the no-instance vertex stage collapses the
    // instances, so its frame must differ substantially.
    renderer.queue_instanced_draw(mesh, blind_mat, instances);
    let blind = render(&mut renderer, &view);
    let (bbytes, bpixels, bmax, bmean) = diff_stats(&custom_instanced, &blind);
    eprintln!(
        "instanced custom vs no-instance-vertex custom: {bbytes} bytes, {bpixels} pixels, \
         max {bmax}, mean {bmean:.6}"
    );
    assert!(
        bbytes > 500 && bpixels > 100,
        "no-instance control changed too few pixels ({bbytes} bytes / {bpixels} pixels, \
         max {bmax}) — the instance-matrix path may not be exercised"
    );

    // Second control: four ordinary draws of the same custom material with
    // `Draw::model` = the instance matrices.
    let mut ordinary_view = view_from(Vec3::new(60.0, 0.0, 0.0), w, h, 0.0);
    ordinary_view.lights = view.lights.clone();
    ordinary_view.draws = transforms
        .iter()
        .map(|m| Draw {
            mesh,
            material: custom_mat,
            model: *m,
        })
        .collect();
    let ordinary = render(&mut renderer, &ordinary_view);
    let (obytes, opixels, omax, omean) = diff_stats(&custom_instanced, &ordinary);
    eprintln!(
        "instanced custom vs ordinary model draws: {obytes} bytes, {opixels} pixels, \
         max {omax}, mean {omean:.6}"
    );
    assert_eq!(
        obytes, 0,
        "instanced custom frame differs from four ordinary model draws: \
         {obytes} bytes / {opixels} pixels, max {omax}, mean {omean:.6}"
    );
}

/// An unlit world-space striped custom shader (the plugin_demo shape)
/// instanced: its own effect shows across every instance and differs from
/// the standard lit instanced material.
#[test]
fn instanced_custom_shader_uses_its_own_effect() {
    const STRIPES_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  var out: FragmentOutput;
  let s = step(0.5, fract(input.world.y * 0.12 + input.world.z * 0.05));
  let c = mix(vec3<f32>(1.0, 0.0, 1.0) * 0.9, vec3<f32>(0.0, 1.0, 1.0) * 0.9, s);
  out.color = vec4<f32>(c, 1.0);
  out.velocity = motion_vector(input.world);
  return out;
}
"#;
    let (w, h) = (160u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = register(
        &mut renderer,
        "instanced_stripes",
        &format!("{PRELUDE}\n{STRIPES_BODY}"),
    );
    let custom_mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.9, 0.9, 0.9, 1.0])
            .rough(0.9)
            .custom_shader(handle),
    );
    let standard_mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.9, 0.9, 0.9, 1.0])
            .rough(0.9),
    );
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    let transforms: Vec<Mat4> = [-20.0, 0.0, 20.0]
        .iter()
        .map(|y| Mat4::translation(Vec3::new(20.0, *y, 0.0)))
        .collect();
    let instances = renderer.add_instance_transforms(&transforms);
    let view = view_from(Vec3::new(80.0, 0.0, 0.0), w, h, 0.0);

    renderer.queue_instanced_draw(mesh, custom_mat, instances);
    let custom = render(&mut renderer, &view);
    renderer.queue_instanced_draw(mesh, standard_mat, instances);
    let standard = render(&mut renderer, &view);

    let (bytes, pixels, max, mean) = diff_stats(&standard, &custom);
    eprintln!(
        "instanced stripes custom vs standard instanced: {bytes} bytes, {pixels} pixels, \
         max {max}, mean {mean:.6}"
    );
    assert!(
        bytes > 1000 && pixels > 300,
        "striped custom instanced frame too close to the standard frame \
         ({bytes} bytes / {pixels} pixels)"
    );

    // Both stripe colours appear in the left and right screen halves (the
    // effect runs across all instances, not just one).
    let count_colour = |frame: &[u8], x0: u32, x1: u32, pred: &dyn Fn([f32; 4]) -> bool| -> usize {
        let mut n = 0;
        for y in 0..h {
            for x in x0..x1 {
                if pred(pixel(frame, w, x, y)) {
                    n += 1;
                }
            }
        }
        n
    };
    let magenta = |c: [f32; 4]| c[0] > 120.0 && c[2] > 120.0 && c[1] < c[0] - 50.0;
    let cyan = |c: [f32; 4]| c[1] > 100.0 && c[2] > 100.0 && c[0] < c[1] - 40.0;
    for (label, pred) in [
        ("magenta", &magenta as &dyn Fn([f32; 4]) -> bool),
        ("cyan", &cyan as &dyn Fn([f32; 4]) -> bool),
    ] {
        let left = count_colour(&custom, 0, w / 2, pred);
        let right = count_colour(&custom, w / 2, w, pred);
        eprintln!("stripe colour {label}: left half {left} px, right half {right} px");
        assert!(
            left > 30 && right > 30,
            "{label} stripes missing from a screen half (left {left}, right {right})"
        );
    }
}

/// A transparent custom material instanced: the custom transparent
/// pipeline blends (the centre sits between the backdrop-only and the
/// opaque control) and writes no depth (a farther opaque instanced draw
/// queued after it still paints over the centre).
#[test]
fn transparent_instanced_custom_draw_blends() {
    const BLEND_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  var out: FragmentOutput;
  out.color = vec4<f32>(material.tint.rgb, material.tint.a * material.alpha);
  out.velocity = motion_vector(input.world);
  return out;
}
"#;
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = register(
        &mut renderer,
        "instanced_blend",
        &format!("{PRELUDE}\n{BLEND_BODY}"),
    );
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    let backdrop_mesh = add_box(&mut renderer, Vec3::new(5.0, 60.0, 60.0));
    let backdrop_mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.2, 0.35, 0.7, 1.0])
            .rough(0.9),
    );
    let transparent_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([1.0, 0.2, 0.0, 0.35])
            .custom_shader(handle),
    );
    let opaque_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([1.0, 0.2, 0.0, 1.0])
            .custom_shader(handle),
    );
    let standard_mat =
        renderer.add_material(Material::new(TexId::Rock).tinted([0.3, 0.8, 0.3, 1.0]));

    let near = renderer.add_instance_transforms(&[Mat4::translation(Vec3::new(40.0, 0.0, 0.0))]);
    let far = renderer.add_instance_transforms(&[Mat4::translation(Vec3::new(-10.0, 0.0, 0.0))]);

    let mut view = view_from(Vec3::new(80.0, 0.0, 0.0), w, h, 0.0);
    view.draws.push(Draw {
        mesh: backdrop_mesh,
        material: backdrop_mat,
        model: Mat4::translation(Vec3::new(-30.0, 0.0, 0.0)),
    });

    // Backdrop only, then the transparent blend over it, then the opaque
    // control at the same place.
    let backdrop_only = centre_mean(&render(&mut renderer, &view), w, h);
    renderer.queue_instanced_draw(mesh, transparent_mat, near);
    let blended = centre_mean(&render(&mut renderer, &view), w, h);
    renderer.queue_instanced_draw(mesh, opaque_mat, near);
    let opaque = centre_mean(&render(&mut renderer, &view), w, h);
    eprintln!(
        "centre backdrop-only {backdrop_only:?} blended {blended:?} opaque-control {opaque:?}"
    );
    assert!(
        blended[0] > backdrop_only[0] + 5.0 && blended[0] < opaque[0] - 5.0,
        "transparent instanced custom did not blend between backdrop and opaque: \
         backdrop {backdrop_only:?} blended {blended:?} opaque {opaque:?}"
    );
    assert!(
        blended[2] < backdrop_only[2] - 2.0 && blended[2] > opaque[2],
        "transparent instanced custom blue channel not blended: \
         backdrop {backdrop_only:?} blended {blended:?} opaque {opaque:?}"
    );

    // Depth writes off: a farther opaque instanced draw queued *after* the
    // transparent one still paints the centre (had the transparent draw
    // written depth, the farther cube would fail the depth test there).
    renderer.queue_instanced_draw(mesh, transparent_mat, near);
    renderer.queue_instanced_draw(mesh, standard_mat, far);
    let over = centre_mean(&render(&mut renderer, &view), w, h);
    renderer.queue_instanced_draw(mesh, standard_mat, far);
    let far_only = centre_mean(&render(&mut renderer, &view), w, h);
    eprintln!("centre transparent-then-far {over:?} far-only {far_only:?}");
    for c in 0..3 {
        assert!(
            (over[c] - far_only[c]).abs() <= 1.5,
            "farther opaque draw did not paint over the transparent centre \
             (channel {c}: {over:?} vs far-only {far_only:?}) — depth was written?"
        );
    }
    assert!(
        (over[0] - blended[0]).abs() > 5.0,
        "centre did not change when the far cube painted over: {over:?} vs {blended:?}"
    );
}

/// Legacy rule kept: an ordinary (non-custom) transparent material through
/// the instanced queue still draws unsorted through the scene pipeline —
/// the pipeline blends on the fragment alpha, but depth writes stay ON
/// (the distinctive legacy trait: a farther opaque draw queued after it
/// is occluded at the centre, where the transparent custom variant lets
/// it paint over). Its centre also differs from its opaque-alpha twin
/// (which replaces) and from the transparent custom blend.
#[test]
fn ordinary_instanced_transparent_keeps_legacy_opaque_behaviour() {
    const BLEND_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  var out: FragmentOutput;
  out.color = vec4<f32>(material.tint.rgb, material.tint.a * material.alpha);
  out.velocity = motion_vector(input.world);
  return out;
}
"#;
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = register(
        &mut renderer,
        "legacy_blend",
        &format!("{PRELUDE}\n{BLEND_BODY}"),
    );
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    let backdrop_mesh = add_box(&mut renderer, Vec3::new(5.0, 60.0, 60.0));
    let backdrop_mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.2, 0.35, 0.7, 1.0])
            .rough(0.9),
    );
    let legacy_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([1.0, 0.2, 0.0, 0.35])
            .blended(),
    );
    let opaque_twin =
        renderer.add_material(Material::new(TexId::Flat).tinted([1.0, 0.2, 0.0, 1.0]));
    let custom_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([1.0, 0.2, 0.0, 0.35])
            .custom_shader(handle),
    );
    let standard_mat =
        renderer.add_material(Material::new(TexId::Rock).tinted([0.3, 0.8, 0.3, 1.0]));
    let near = renderer.add_instance_transforms(&[Mat4::translation(Vec3::new(40.0, 0.0, 0.0))]);
    let far = renderer.add_instance_transforms(&[Mat4::translation(Vec3::new(-10.0, 0.0, 0.0))]);

    let mut view = view_from(Vec3::new(80.0, 0.0, 0.0), w, h, 0.0);
    view.draws.push(Draw {
        mesh: backdrop_mesh,
        material: backdrop_mat,
        model: Mat4::translation(Vec3::new(-30.0, 0.0, 0.0)),
    });

    let backdrop_only = centre_mean(&render(&mut renderer, &view), w, h);
    renderer.queue_instanced_draw(mesh, legacy_mat, near);
    let legacy = render(&mut renderer, &view);
    renderer.queue_instanced_draw(mesh, opaque_twin, near);
    let opaque = render(&mut renderer, &view);
    let legacy_centre = centre_mean(&legacy, w, h);
    let opaque_centre = centre_mean(&opaque, w, h);
    eprintln!("backdrop {backdrop_only:?} legacy {legacy_centre:?} opaque-twin {opaque_centre:?}");
    // The scene pipeline blends on the fragment alpha (tint alpha 0.35):
    // the legacy centre sits between backdrop and opaque twin — and is
    // therefore not the twin's frame.
    assert!(
        legacy_centre[0] > backdrop_only[0] + 2.0 && legacy_centre[0] < opaque_centre[0] - 2.0,
        "legacy transparent instanced centre is not a blend: backdrop {backdrop_only:?} \
         legacy {legacy_centre:?} opaque-twin {opaque_centre:?}"
    );
    assert!(
        !rgb_equal(&legacy, &opaque),
        "legacy transparent instanced frame equals its opaque twin (alpha blend lost)"
    );

    // Depth writes ON (legacy): a farther opaque instanced draw queued
    // after the legacy transparent one is occluded at the centre — the
    // centre stays the legacy blend, unlike the custom transparent
    // variant in `transparent_instanced_custom_draw_blends`.
    renderer.queue_instanced_draw(mesh, legacy_mat, near);
    renderer.queue_instanced_draw(mesh, standard_mat, far);
    let over = centre_mean(&render(&mut renderer, &view), w, h);
    renderer.queue_instanced_draw(mesh, standard_mat, far);
    let far_only = centre_mean(&render(&mut renderer, &view), w, h);
    eprintln!("legacy-then-far centre {over:?} far-only {far_only:?}");
    for c in 0..3 {
        assert!(
            (over[c] - legacy_centre[c]).abs() <= 1.5,
            "farther opaque draw painted over the legacy centre (channel {c}: {over:?} \
             vs legacy {legacy_centre:?}) — legacy depth writes changed?"
        );
    }
    assert!(
        (over[0] - far_only[0]).abs() > 5.0,
        "far cube centre visible through the legacy transparent draw: {over:?} vs {far_only:?}"
    );

    renderer.queue_instanced_draw(mesh, custom_mat, near);
    let custom = render(&mut renderer, &view);
    let custom_centre = centre_mean(&custom, w, h);
    eprintln!("legacy centre {legacy_centre:?} custom-blend centre {custom_centre:?}");
    assert!(
        (custom_centre[0] - legacy_centre[0]).abs() > 5.0,
        "transparent custom instanced centre matches the legacy centre: \
         custom {custom_centre:?} legacy {legacy_centre:?}"
    );
}

/// An unknown/out-of-range custom handle on an instanced entry degrades to
/// the scene pipeline: the frame is byte-identical to the plain instanced
/// material.
#[test]
fn unknown_custom_handle_instanced_falls_back_to_the_scene_pipeline() {
    let (w, h) = (160u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    // No shader is ever registered: every handle is out of range.
    let plain_mat = renderer.add_material(sand());
    let max_mat = renderer.add_material(sand().custom_shader(u32::MAX));
    let beyond_mat = renderer.add_material(sand().custom_shader(999));
    let mesh = add_box(&mut renderer, Vec3::new(6.0, 6.0, 6.0));
    let instances = renderer.add_instance_transforms(&match_transforms());
    let view = view_from(Vec3::new(60.0, 0.0, 0.0), w, h, 0.0);

    renderer.queue_instanced_draw(mesh, plain_mat, instances);
    let plain = render(&mut renderer, &view);
    for (label, mat) in [("u32::MAX", max_mat), ("999", beyond_mat)] {
        renderer.queue_instanced_draw(mesh, mat, instances);
        let got = render(&mut renderer, &view);
        assert_eq!(
            got, plain,
            "unknown custom handle {label} instanced frame differs from the plain material"
        );
    }
}

/// On a mesh-capable adapter the custom instanced entry rides the mesh path
/// (counted as `instanced_routed`) and renders bit-identically to mesh-off;
/// the standard instanced entry beside it routes the same way.
#[test]
fn instanced_custom_draw_uses_the_mesh_path_when_armed() {
    let (w, h) = (160u32, 96u32);
    let _gpu = gpu_lock();
    let mut e = Engine::new(None, None, w, h, 1.0 / 60.0, 1);
    let adapter = e.renderer.gpu.adapter.get_info().name.clone();
    if software_rasterizer(&adapter) {
        eprintln!(
            "skip: software rasterizer ({adapter}) — the engine guard degrades the \
             mesh path to raster; this routing test needs a hardware adapter"
        );
        return;
    }
    let supported = e.caps.mesh_shaded();
    isolated(&mut e.renderer);
    let handle = register(
        &mut e.renderer,
        "mesh_custom_lit",
        &textured_wgsl(STD_VERTEX_BODY),
    );
    let standard_mat = e.renderer.add_material(sand());
    let custom_mat = e.renderer.add_material(sand().custom_shader(handle));
    let mesh = add_box(&mut e.renderer, Vec3::new(6.0, 6.0, 6.0));
    let instances = e.renderer.add_instance_transforms(&match_transforms());
    let view = view_from(Vec3::new(60.0, 0.0, 0.0), w, h, 0.0);

    let frame = |e: &mut Engine| -> Vec<u8> {
        e.renderer.ensure_offscreen();
        let target = e.renderer.offscreen_view();
        e.renderer.render(&view, Some(&target));
        e.read_pixels().expect("offscreen target exists")
    };

    // Mesh off: the raster custom frame, empty report.
    e.renderer.mesh_enabled = false;
    e.renderer.queue_instanced_draw(mesh, custom_mat, instances);
    let off = frame(&mut e);
    assert_eq!(
        e.renderer.mesh_report,
        Default::default(),
        "mesh-off custom instanced frame touched the mesh report"
    );

    // Mesh armed: same pixels, routed through the custom mesh pipeline.
    e.renderer.mesh_enabled = true;
    e.renderer.queue_instanced_draw(mesh, custom_mat, instances);
    let on = frame(&mut e);
    assert_eq!(
        on, off,
        "mesh-armed custom instanced frame differs from mesh-off"
    );
    if supported {
        assert_eq!(
            e.renderer.mesh_report.instanced_routed, 1,
            "custom instanced entry did not route through the mesh path"
        );
        assert_eq!(e.renderer.mesh_report.instanced_fallback, 0);
        assert!(
            e.renderer.mesh_report.ran,
            "the custom instanced mesh entry did not mark the path as run"
        );
        assert_eq!(e.renderer.mesh_report.task_workgroups, 1);
        eprintln!(
            "evidence: custom instanced entry routed through the mesh path ({} task workgroups), \
             pixel-identical to mesh-off",
            e.renderer.mesh_report.task_workgroups
        );
    }

    // Control: the standard instanced entry still routes through the mesh
    // path when armed.
    e.renderer
        .queue_instanced_draw(mesh, standard_mat, instances);
    let _routed = frame(&mut e);
    if supported {
        assert_eq!(
            e.renderer.mesh_report.instanced_routed, 1,
            "standard instanced entry did not route through the mesh path"
        );
        assert_eq!(e.renderer.mesh_report.instanced_fallback, 0);
        eprintln!("evidence: standard instanced entry routed through the mesh path");
    }
}

/// `std_vertex_wind` instanced: the instance transform applies first, then
/// the shared sway — the frame differs from the plain custom instanced
/// frame and from another time, and matches four ordinary wind-custom
/// model draws at the same time. (The standard instanced path never
/// sways; only the custom vertex stage opts in.)
#[test]
fn instanced_wind_custom_draw_combines_instance_and_sway() {
    const WIND_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex_wind(inst, input);
}
"#;
    let (w, h) = (256u32, 192u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let wind_handle = register(&mut renderer, "instanced_wind", &textured_wgsl(WIND_BODY));
    let plain_handle = register(
        &mut renderer,
        "instanced_plain_vs",
        &textured_wgsl(STD_VERTEX_BODY),
    );
    let wind_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([0.75, 0.55, 0.3, 1.0])
            .rough(0.35)
            .metal(0.6)
            .glow(0.4)
            .wind(20.0, 2.0)
            .custom_shader(wind_handle),
    );
    let plain_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([0.75, 0.55, 0.3, 1.0])
            .rough(0.35)
            .metal(0.6)
            .glow(0.4)
            .wind(20.0, 2.0)
            .custom_shader(plain_handle),
    );
    let standard_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([0.75, 0.55, 0.3, 1.0])
            .rough(0.35)
            .metal(0.6)
            .glow(0.4)
            .wind(20.0, 2.0),
    );
    // Tall sway subjects (the wind suite's geometry), instanced side by side.
    let mesh = add_box(&mut renderer, Vec3::new(10.0, 10.0, 120.0));
    let transforms = [
        Mat4::translation(Vec3::new(0.0, -25.0, 0.0)),
        Mat4::translation(Vec3::new(0.0, 25.0, 0.0)),
    ];
    let instances = renderer.add_instance_transforms(&transforms);

    let sway_view = |time: f32| -> SceneView {
        let eye = Vec3::new(260.0, 0.0, 120.0);
        let (yaw, pitch) = (Vec3::ZERO - eye).normalized().to_angles();
        SceneView {
            camera: Camera::new(eye, yaw, pitch, w as f32 / h as f32),
            sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
            fog_color: [0.42, 0.46, 0.52],
            fog_density: 0.00011,
            draws: Vec::new(),
            shadow_draws: Vec::new(),
            lights: Vec::new(),
            time,
        }
    };

    // Wind custom, instanced, at two times; the sky also phases with time,
    // so the sway verdict masks to subject pixels (frame differs from the
    // sky-only frame at the same time), as in the wind suite.
    let sky_at = |renderer: &mut Renderer, time: f32| render(renderer, &sway_view(time));
    let subject_diff = |a: &[u8], a_sky: &[u8], b: &[u8], b_sky: &[u8]| -> usize {
        let mut n = 0;
        for i in (0..a.len()).step_by(4) {
            let subject = a[i..i + 4] != a_sky[i..i + 4] || b[i..i + 4] != b_sky[i..i + 4];
            if subject && a[i..i + 4] != b[i..i + 4] {
                n += 1;
            }
        }
        n
    };

    let view1 = sway_view(0.9);
    renderer.queue_instanced_draw(mesh, wind_mat, instances);
    let wind_t1 = render(&mut renderer, &view1);
    let sky1 = sky_at(&mut renderer, 0.9);
    let view2 = sway_view(2.3);
    renderer.queue_instanced_draw(mesh, wind_mat, instances);
    let wind_t2 = render(&mut renderer, &view2);
    let sky2 = sky_at(&mut renderer, 2.3);
    let sway_pixels = subject_diff(&wind_t1, &sky1, &wind_t2, &sky2);
    eprintln!("instanced wind custom t=0.9 vs t=2.3 (subject-masked): {sway_pixels} pixels differ");
    assert!(
        sway_pixels > 50,
        "instanced wind custom did not sway between times: {sway_pixels} subject pixels differ"
    );

    // Same time, plain `std_vertex` custom (wind flag set but unused):
    // subject pixels differ — the sway comes from `std_vertex_wind`.
    renderer.queue_instanced_draw(mesh, plain_mat, instances);
    let plain_t1 = render(&mut renderer, &view1);
    let plain_diff = subject_diff(&wind_t1, &sky1, &plain_t1, &sky1);
    eprintln!(
        "instanced wind vs plain custom at t=0.9 (subject-masked): {plain_diff} pixels differ"
    );
    assert!(
        plain_diff > 50,
        "instanced wind custom matches the plain custom vertex stage: {plain_diff} pixels differ"
    );

    // The standard instanced material never sways: its frame equals the
    // plain custom instanced frame (textured-lit parity on the Flat
    // texture is not claimed — the standard path samples the same slots,
    // so only the sway contrast is asserted here via the sky mask).
    renderer.queue_instanced_draw(mesh, standard_mat, instances);
    let standard_t1 = render(&mut renderer, &view1);
    let standard_diff = subject_diff(&wind_t1, &sky1, &standard_t1, &sky1);
    eprintln!(
        "instanced wind custom vs standard instanced at t=0.9 (subject-masked): {standard_diff} pixels differ"
    );
    assert!(
        standard_diff > 50,
        "instanced wind custom matches the (never-swaying) standard instanced material: \
         {standard_diff} pixels differ"
    );

    // Ordinary wind-custom draws with model = the instance translations
    // match the instanced frame at the same time, byte for byte.
    let mut ordinary_view = sway_view(0.9);
    ordinary_view.draws = transforms
        .iter()
        .map(|m| Draw {
            mesh,
            material: wind_mat,
            model: *m,
        })
        .collect();
    let ordinary = render(&mut renderer, &ordinary_view);
    let (bytes, pixels, max, mean) = diff_stats(&wind_t1, &ordinary);
    eprintln!(
        "instanced wind custom vs ordinary wind model draws: {bytes} bytes, {pixels} pixels, \
         max {max}, mean {mean:.6}"
    );
    assert_eq!(
        bytes, 0,
        "instanced wind custom differs from ordinary wind model draws: \
         {bytes} bytes / {pixels} pixels, max {max}, mean {mean:.6}"
    );
}
