//! Custom-shader wind (A2-wind): a custom shader can opt into the
//! engine's wind sway exactly like a standard material.
//!
//! The displacement lives in ONE place — `wind_displace` in the shared
//! scene chunk (`shaders/scene_lighting.wgsl`, prepended to
//! `scene_wind.wgsl` and to the custom prelude). The standard wind
//! vertex stage calls it behind its `material.wind.x` gate; the prelude
//! exposes `std_vertex_wind` (the `std_vertex` body plus that gated
//! call) for custom shaders whose material sets `Material::wind(...)`.
//! Routing keeps a custom material on the custom pipeline, so the
//! shader applies the sway itself.
//!
//! Geometry mirrors `coverage_vegetation.rs`'s sway subject: a tall box
//! (tree-trunk sized) viewed from 260 ups, post chain isolated, BGRA
//! readback. The exact-match tests reuse the lit suite's plain-branch
//! reproduction (`coverage_custom_shader_lit.rs`), so the fragment side
//! is proven identical already and any frame difference here is the
//! vertex/wind path.

use rusty::asset::texture::TexId;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::custom_shader::PRELUDE;
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::renderer::{Draw, Material, Renderer, SceneView};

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

/// The exact plain-branch fragment (the lit suite's bit-identical
/// reproduction): sample the material group's albedo/normal slots,
/// apply the uv transform and TBN, then `shade_lit`. Only the vertex
/// entry differs between the bodies below.
const EXACT_FRAGMENT: &str = r#"
@group(1) @binding(0) var albedo_tex : texture_2d<f32>;
@group(1) @binding(1) var normal_tex : texture_2d<f32>;
@group(1) @binding(2) var linear_sampler : sampler;

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  let uv = input.uv * material.uv_transform.xy + material.uv_transform.zw;
  var albedo = textureSample(albedo_tex, linear_sampler, uv) * material.tint;
  var nm = textureSample(normal_tex, linear_sampler, uv).xyz * 2.0 - vec3<f32>(1.0);
  albedo *= input.color;
  if albedo.a * material.alpha < 0.02 {
    discard;
  }
  var n = normalize(input.normal);
  let t = normalize(input.tangent - n * dot(n, input.tangent));
  let b = cross(n, t);
  let tbn = mat3x3<f32>(t, b, n);
  n = normalize(tbn * nm);
  let color = shade_lit(albedo, input.world, n, input.light_uv,
      material.roughness, material.metallic,
      (albedo.rgb * material.emissive_rgb.w + material.emissive_rgb.rgb) * material.emissive);
  var out: FragmentOutput;
  out.color = vec4<f32>(color, albedo.a * material.alpha);
  out.velocity = motion_vector(input.world);
  return out;
}
"#;

/// Wind opt-in: `std_vertex_wind` instead of `std_vertex`.
const WIND_EXACT_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex_wind(inst, input);
}
"#;

/// Control: the plain standard vertex path, no wind.
const PLAIN_EXACT_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}
"#;

/// Direct opt-in: a hand-written `vs_main` that displaces via the
/// chunk's `wind_displace` itself (post-`std_vertex` world, then the
/// same clip/light-UV math) instead of calling `std_vertex_wind`.
const DIRECT_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  var out = std_vertex(inst, input);
  if (material.wind.x > 0.5) {
    out.world = wind_displace(out.world, material.wind);
    out.clip = camera.view_proj * vec4<f32>(out.world, 1.0);
    let lp = light_block.shadow_view_proj * vec4<f32>(out.world, 1.0);
    out.light_uv = vec4<f32>(lp.xyz * 0.5 + vec3<f32>(0.5), lp.w);
  }
  return out;
}
"#;

fn register(renderer: &mut Renderer, name: &str, vertex_body: &str) -> u32 {
    let wgsl = format!("{PRELUDE}\n{vertex_body}\n{EXACT_FRAGMENT}");
    renderer
        .register_custom_shader(name, &wgsl)
        .unwrap_or_else(|e| panic!("register '{name}': {e}"))
}

fn base() -> Material {
    Material::new(TexId::Flat)
        .tinted([0.75, 0.55, 0.3, 1.0])
        .rough(0.35)
        .metal(0.6)
        .glow(0.4)
}

/// The sway subject: a tall box (10×10×120 half extents, tree-trunk
/// sized) centred on the origin, registered once.
fn add_sway_mesh(renderer: &mut Renderer) -> u32 {
    let mut builder = MeshBuilder::new();
    builder.box_at(Vec3::ZERO, Vec3::new(10.0, 10.0, 120.0));
    let mesh = GpuMesh::new(&renderer.gpu.device, &builder);
    renderer.add_mesh(mesh)
}

/// A view of the sway subject at `time`, drawing `mesh` with
/// `material` under `model` (the vegetation suite's camera).
fn sway_view(
    renderer: &mut Renderer,
    w: u32,
    h: u32,
    mesh: u32,
    material: u32,
    model: Mat4,
    time: f32,
) -> SceneView {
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
        model,
    });
    view.time = time;
    view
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

/// Bounding box (min_x, max_x, min_y, max_y) of the pixels that differ
/// between two frames, or `None` when they are identical.
fn diff_bbox(a: &[u8], b: &[u8], w: u32, h: u32) -> Option<(u32, u32, u32, u32)> {
    assert_eq!(a.len(), (w * h * 4) as usize, "frame size mismatch");
    let mut bbox: Option<(u32, u32, u32, u32)> = None;
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            if a[idx..idx + 4] != b[idx..idx + 4] {
                bbox = Some(match bbox {
                    None => (x, x, y, y),
                    Some((x0, x1, y0, y1)) => (x0.min(x), x1.max(x), y0.min(y), y1.max(y)),
                });
            }
        }
    }
    bbox
}

/// A custom shader whose vertex stage is `std_vertex_wind`, on a
/// material with the same wind settings as the standard material,
/// reproduces the standard `scene_wind` pipeline frame bit-identically
/// — and with wind off, both the wind and plain custom paths match the
/// standard non-wind material bit-identically.
#[test]
fn custom_wind_matches_the_standard_wind_material() {
    let (w, h) = (256u32, 192u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let wind_handle = register(&mut renderer, "wind_exact", WIND_EXACT_BODY);
    let plain_handle = register(&mut renderer, "plain_exact", PLAIN_EXACT_BODY);
    let (amplitude, frequency, time) = (12.0f32, 1.7f32, 0.9f32);
    // The standard material routes to `scene_wind` by its wind flag
    // alone; the custom one stays on the custom pipeline and its shader
    // applies the sway via `std_vertex_wind`.
    let standard_mat = renderer.add_material(base().wind(amplitude, frequency));
    let custom_wind_mat =
        renderer.add_material(base().wind(amplitude, frequency).custom_shader(wind_handle));
    let mesh = add_sway_mesh(&mut renderer);

    let mut view = sway_view(
        &mut renderer,
        w,
        h,
        mesh,
        standard_mat,
        Mat4::IDENTITY,
        time,
    );
    let standard = render(&mut renderer, &view);
    view.draws[0].material = custom_wind_mat;
    let custom = render(&mut renderer, &view);
    let (bytes, pixels, max, mean) = diff_stats(&standard, &custom);
    eprintln!(
        "custom-wind(std_vertex_wind+exact) vs standard scene_wind: {bytes} differing bytes, \
         {pixels} differing pixels (of {}), max byte diff {max}, mean abs diff {mean:.6}",
        w * h
    );
    assert_eq!(
        bytes, 0,
        "custom wind frame differs from the standard wind material: \
         {bytes} bytes / {pixels} pixels, max {max}, mean {mean:.6}"
    );

    // The match is not vacuous: wind really moved the standard frame
    // (same slot, wind parameters updated in place).
    renderer.update_material(standard_mat, base());
    view.draws[0].material = standard_mat;
    let standard_off = render(&mut renderer, &view);
    let (off_bytes, off_pixels, _, _) = diff_stats(&standard, &standard_off);
    eprintln!("standard wind vs standard wind-off: {off_bytes} bytes / {off_pixels} pixels differ");
    assert!(
        off_pixels > 50,
        "wind moved only {off_pixels} pixels — the exact match above would be vacuous"
    );

    // Wind-off control: the plain custom path (`std_vertex`) is
    // bit-identical to the standard non-wind material.
    let custom_plain_mat = renderer.add_material(base().custom_shader(plain_handle));
    view.draws[0].material = custom_plain_mat;
    let plain = render(&mut renderer, &view);
    let (bytes, pixels, max, mean) = diff_stats(&standard_off, &plain);
    eprintln!(
        "custom wind-off(std_vertex+exact) vs standard off: {bytes} bytes, {pixels} pixels, \
         max {max}, mean {mean:.6}"
    );
    assert_eq!(
        bytes, 0,
        "wind-off custom frame differs from the standard material: \
         {bytes} bytes / {pixels} pixels, max {max}, mean {mean:.6}"
    );

    // And `std_vertex_wind` with the wind flag off is the plain path:
    // same slot updated to a wind-off def, still bit-identical.
    renderer.update_material(custom_wind_mat, base().custom_shader(wind_handle));
    view.draws[0].material = custom_wind_mat;
    let wind_off_custom = render(&mut renderer, &view);
    let (bytes, pixels, max, mean) = diff_stats(&standard_off, &wind_off_custom);
    eprintln!(
        "custom std_vertex_wind wind-off vs standard off: {bytes} bytes, {pixels} pixels, \
         max {max}, mean {mean:.6}"
    );
    assert_eq!(
        bytes, 0,
        "flag-off std_vertex_wind frame differs from the standard off frame: \
         {bytes} bytes / {pixels} pixels, max {max}, mean {mean:.6}"
    );
}

/// The sway moves over time on the custom path: two frames at different
/// simulation times differ, the same time is deterministic, and with
/// wind disabled the two times render identically.
#[test]
fn custom_wind_sways_over_time() {
    let (w, h) = (256u32, 192u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let wind_handle = register(&mut renderer, "wind_sway_time", WIND_EXACT_BODY);
    let mat = renderer.add_material(base().wind(20.0, 2.0).custom_shader(wind_handle));
    let mesh = add_sway_mesh(&mut renderer);

    let at = |renderer: &mut Renderer, time: f32| {
        let view = sway_view(renderer, w, h, mesh, mat, Mat4::IDENTITY, time);
        render(renderer, &view)
    };
    // The sky-only frame at `time` (same camera, no draws): the sky's
    // cloud phase also reads `camera.time`, so whole frames differ
    // across time even with wind off. The sway verdict is therefore
    // masked to subject pixels — where a frame differs from the
    // sky-only frame at the same time.
    let sky_at = |renderer: &mut Renderer, time: f32| {
        let mut view = sway_view(renderer, w, h, mesh, mat, Mat4::IDENTITY, time);
        view.draws.clear();
        render(renderer, &view)
    };
    // Pixels differing between `a` and `b` inside the union subject
    // mask of the two (frame, sky) pairs.
    let masked_diff_pixels = |a: &[u8], a_sky: &[u8], b: &[u8], b_sky: &[u8]| -> usize {
        let mut n = 0usize;
        for i in (0..a.len()).step_by(4) {
            let subject = a[i..i + 4] != a_sky[i..i + 4] || b[i..i + 4] != b_sky[i..i + 4];
            if subject && a[i..i + 4] != b[i..i + 4] {
                n += 1;
            }
        }
        n
    };

    let t1 = at(&mut renderer, 0.9);
    let t1_again = at(&mut renderer, 0.9);
    assert_eq!(t1, t1_again, "custom wind frame is not deterministic");
    let t2 = at(&mut renderer, 2.3);
    let (bytes, pixels, max, mean) = diff_stats(&t1, &t2);
    eprintln!(
        "custom wind t=0.9 vs t=2.3 (whole frame): {bytes} bytes / {pixels} pixels, \
         max {max}, mean {mean:.6}"
    );
    let sky1 = sky_at(&mut renderer, 0.9);
    let sky2 = sky_at(&mut renderer, 2.3);
    let sway_pixels = masked_diff_pixels(&t1, &sky1, &t2, &sky2);
    eprintln!("custom wind t=0.9 vs t=2.3 (subject-masked): {sway_pixels} pixels differ");
    assert!(
        sway_pixels > 50,
        "custom wind did not sway the subject between times: {sway_pixels} subject pixels differ"
    );

    // Wind disabled (same shader, flag-off material): time cannot move
    // a pixel of the subject.
    renderer.update_material(mat, base().custom_shader(wind_handle));
    let off1 = at(&mut renderer, 0.9);
    let off2 = at(&mut renderer, 2.3);
    assert_eq!(
        masked_diff_pixels(&off1, &sky1, &off2, &sky2),
        0,
        "wind-off custom subject differs across time — the sway is not flag-gated"
    );
}

/// The material's amplitude and frequency drive the custom sway:
/// amplitude 0 is the no-wind frame, a larger amplitude displaces
/// further (more differing pixels, wider diff bbox against the
/// no-wind frame), and changing the frequency changes the frame.
#[test]
fn custom_wind_respects_the_material_amplitude_and_frequency() {
    let (w, h) = (256u32, 192u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let wind_handle = register(&mut renderer, "wind_amp_freq", WIND_EXACT_BODY);
    let mat = renderer.add_material(base().custom_shader(wind_handle));
    let mesh = add_sway_mesh(&mut renderer);
    let time = 0.9f32;

    let frame = |renderer: &mut Renderer| {
        let view = sway_view(renderer, w, h, mesh, mat, Mat4::IDENTITY, time);
        render(renderer, &view)
    };

    // Baseline: wind flag off.
    let baseline = frame(&mut renderer);

    // Amplitude 0 with the flag on: sway is exactly zero.
    renderer.update_material(mat, base().wind(0.0, 2.0).custom_shader(wind_handle));
    let zero = frame(&mut renderer);
    assert_eq!(
        zero, baseline,
        "amplitude-0 custom wind differs from the no-wind frame"
    );

    // Small vs large amplitude against the baseline.
    renderer.update_material(mat, base().wind(4.0, 2.0).custom_shader(wind_handle));
    let small = frame(&mut renderer);
    let (small_bytes, small_pixels, _, _) = diff_stats(&baseline, &small);
    let small_bbox = diff_bbox(&baseline, &small, w, h);
    renderer.update_material(mat, base().wind(24.0, 2.0).custom_shader(wind_handle));
    let large = frame(&mut renderer);
    let (large_bytes, large_pixels, _, _) = diff_stats(&baseline, &large);
    let large_bbox = diff_bbox(&baseline, &large, w, h);
    let width = |bbox: Option<(u32, u32, u32, u32)>| bbox.map(|(x0, x1, _, _)| x1 - x0);
    eprintln!(
        "amplitude 4 vs 24 (vs no-wind baseline): small {small_bytes}B/{small_pixels}px bbox \
         {small_bbox:?}, large {large_bytes}B/{large_pixels}px bbox {large_bbox:?}"
    );
    assert!(
        small_pixels > 10,
        "small amplitude barely moved the frame: {small_pixels} pixels"
    );
    assert!(
        large_pixels > small_pixels,
        "larger amplitude did not displace further: small {small_pixels}px vs large {large_pixels}px"
    );
    assert!(
        width(large_bbox) > width(small_bbox),
        "larger amplitude's diff bbox is not wider: small {small_bbox:?} vs large {large_bbox:?}"
    );

    // Frequency: at the same amplitude and time, frequency 0 (phase is
    // the hash alone) and frequency 2 displace differently, and both
    // differ from the no-wind baseline.
    renderer.update_material(mat, base().wind(12.0, 0.0).custom_shader(wind_handle));
    let freq0 = frame(&mut renderer);
    renderer.update_material(mat, base().wind(12.0, 2.0).custom_shader(wind_handle));
    let freq2 = frame(&mut renderer);
    let (bytes, pixels, _, _) = diff_stats(&freq0, &freq2);
    eprintln!("frequency 0 vs 2 at t={time}: {bytes} bytes / {pixels} pixels differ");
    assert!(
        pixels > 50,
        "changing the wind frequency did not change the custom sway: {pixels} pixels"
    );
    assert_ne!(
        freq0, baseline,
        "frequency-0 wind frame equals the no-wind frame"
    );
    assert_ne!(
        freq2, baseline,
        "frequency-2 wind frame equals the no-wind frame"
    );
}

/// A hand-written `vs_main` calling the chunk's `wind_displace`
/// directly reproduces the `std_vertex_wind` frame bit-identically —
/// the documented direct opt-in for authors who do not use the helper.
#[test]
fn custom_wind_direct_wind_displace_matches_std_vertex_wind() {
    let (w, h) = (256u32, 192u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let wind_handle = register(&mut renderer, "wind_helper", WIND_EXACT_BODY);
    let direct_handle = register(&mut renderer, "wind_direct", DIRECT_BODY);
    let (amplitude, frequency, time) = (12.0f32, 1.7f32, 0.9f32);
    let helper_mat =
        renderer.add_material(base().wind(amplitude, frequency).custom_shader(wind_handle));
    let direct_mat = renderer.add_material(
        base()
            .wind(amplitude, frequency)
            .custom_shader(direct_handle),
    );
    let mesh = add_sway_mesh(&mut renderer);

    let mut view = sway_view(&mut renderer, w, h, mesh, helper_mat, Mat4::IDENTITY, time);
    let helper = render(&mut renderer, &view);
    view.draws[0].material = direct_mat;
    let direct = render(&mut renderer, &view);
    let (bytes, pixels, max, mean) = diff_stats(&helper, &direct);
    eprintln!(
        "direct wind_displace vs std_vertex_wind: {bytes} bytes / {pixels} pixels, \
         max {max}, mean {mean:.6}"
    );
    assert_eq!(
        bytes, 0,
        "direct wind_displace frame differs from std_vertex_wind: \
         {bytes} bytes / {pixels} pixels, max {max}, mean {mean:.6}"
    );
}

/// The wind opt-in composes with the per-draw model transform exactly
/// like the standard pipeline: the sway hash reads the post-model
/// world position on both paths, so a translated draw still matches
/// bit-identically (and the model really moves the subject).
#[test]
fn custom_wind_matches_the_standard_material_under_a_draw_model() {
    let (w, h) = (256u32, 192u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let wind_handle = register(&mut renderer, "wind_model", WIND_EXACT_BODY);
    let (amplitude, frequency, time) = (10.0f32, 1.3f32, 1.3f32);
    let standard_mat = renderer.add_material(base().wind(amplitude, frequency));
    let custom_mat =
        renderer.add_material(base().wind(amplitude, frequency).custom_shader(wind_handle));
    let mesh = add_sway_mesh(&mut renderer);
    let model = Mat4::translation(Vec3::new(10.0, -15.0, 25.0));

    let mut view = sway_view(&mut renderer, w, h, mesh, standard_mat, model, time);
    let standard = render(&mut renderer, &view);
    view.draws[0].material = custom_mat;
    let custom = render(&mut renderer, &view);
    let (bytes, pixels, max, mean) = diff_stats(&standard, &custom);
    eprintln!(
        "custom wind under draw model vs standard: {bytes} bytes / {pixels} pixels, \
         max {max}, mean {mean:.6}"
    );
    assert_eq!(
        bytes, 0,
        "modeled custom wind frame differs from the standard wind material: \
         {bytes} bytes / {pixels} pixels, max {max}, mean {mean:.6}"
    );

    // The model really is in the picture (the match above is not two
    // empty frames agreeing).
    let identity_view = sway_view(&mut renderer, w, h, mesh, custom_mat, Mat4::IDENTITY, time);
    let identity = render(&mut renderer, &identity_view);
    assert_ne!(
        identity, custom,
        "the draw model had no effect — the modeled match is vacuous"
    );
}

/// Single-source pin: `wind_displace` is defined once, in the shared
/// chunk (which the prelude starts with and `scene_wind.wgsl`
/// assembles after); the chunk carries the original sway arithmetic
/// verbatim; `scene_wind.wgsl` keeps no inline copy; the prelude's
/// `std_vertex_wind` is the only prelude call site, gated exactly like
/// the standard stage; and `std_vertex` itself stays wind-free.
#[test]
fn wind_displace_is_the_single_source() {
    let chunk = include_str!("../src/render/shaders/scene_lighting.wgsl");
    let wind = include_str!("../src/render/shaders/scene_wind.wgsl");

    // The chunk carries the displacement, with the original arithmetic
    // (same constants, same expression order) verbatim.
    for needle in [
        "fn wind_displace(world : vec3<f32>, wind : vec4<f32>) -> vec3<f32>",
        "fract(sin(dot(world.xy, vec2<f32>(12.9898, 78.233))) * 43758.5453)",
        "wind.y * sin(camera.time * wind.z + h * 6.2831853)",
        "vec3<f32>(world.x + sway, world.y + sway * 0.6, world.z)",
    ] {
        assert!(
            chunk.contains(needle),
            "scene_lighting.wgsl lost `{needle}`"
        );
    }
    assert_eq!(
        chunk.matches("fn wind_displace").count(),
        1,
        "the chunk defines wind_displace other than once"
    );
    assert!(
        PRELUDE.starts_with(chunk),
        "PRELUDE does not start with the shared chunk (wind_displace included)"
    );

    // scene_wind keeps no inline sway arithmetic — only the gated call.
    for needle in ["12.9898", "43758.5453", "6.2831853"] {
        assert!(
            !wind.contains(needle),
            "scene_wind.wgsl still carries the inline sway constant `{needle}`"
        );
    }
    assert!(
        wind.contains("world = wind_displace(world, material.wind);"),
        "scene_wind.wgsl does not call the shared wind_displace"
    );
    let assembled = format!("{chunk}{wind}");
    assert_eq!(
        assembled.matches("fn wind_displace").count(),
        1,
        "the scene_wind assembly defines wind_displace other than once"
    );
    assert_eq!(
        assembled
            .matches("wind_displace(world, material.wind)")
            .count(),
        1,
        "the scene_wind assembly calls wind_displace other than once"
    );

    // The prelude: `std_vertex` stays wind-free, and `std_vertex_wind`
    // (from its definition to `motion_vector`) carries the single
    // gated call.
    let std_vertex = PRELUDE
        .find("fn std_vertex(inst : u32, input : VertexInput) -> VertexOutput")
        .expect("PRELUDE lost std_vertex");
    let std_vertex_wind = PRELUDE
        .find("fn std_vertex_wind(inst : u32, input : VertexInput) -> VertexOutput")
        .expect("PRELUDE lost std_vertex_wind");
    let motion_vector = PRELUDE
        .find("fn motion_vector(world : vec3<f32>) -> vec2<f32>")
        .expect("PRELUDE lost motion_vector");
    assert!(
        std_vertex < std_vertex_wind && std_vertex_wind < motion_vector,
        "PRELUDE helper order changed (std_vertex, std_vertex_wind, motion_vector)"
    );
    let plain_body = &PRELUDE[std_vertex..std_vertex_wind];
    assert!(
        !plain_body.contains("world = wind_displace(world, material.wind);"),
        "std_vertex gained a wind displacement — it must stay the plain path"
    );
    let wind_body = &PRELUDE[std_vertex_wind..motion_vector];
    assert_eq!(
        wind_body
            .matches("wind_displace(world, material.wind)")
            .count(),
        1,
        "std_vertex_wind does not carry exactly one wind_displace call"
    );
    assert!(
        wind_body.contains("if (material.wind.x > 0.5) {"),
        "std_vertex_wind lost the material.wind.x gate"
    );
    // Both helpers share the model-transform + clip/light-UV math.
    for needle in [
        "draw_params.model_on.x > 0.5",
        "out.clip = camera.view_proj * vec4<f32>(world, 1.0);",
        "out.light_uv = vec4<f32>(lp.xyz * 0.5 + vec3<f32>(0.5), lp.w);",
    ] {
        assert!(plain_body.contains(needle), "std_vertex lost `{needle}`");
        assert!(
            wind_body.contains(needle),
            "std_vertex_wind lost `{needle}`"
        );
    }
}
