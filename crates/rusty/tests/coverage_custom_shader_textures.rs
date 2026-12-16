//! Custom-shader material textures (A2-textures): a custom shader built
//! on `PRELUDE_TEXTURED` samples its material's albedo/normal through
//! the prelude helpers (`material_uv`/`material_albedo`/
//! `material_normal`) and reproduces the standard textured material
//! bit-identically — the terrain splat branch included (the prelude
//! exposes group 1's splat slots 4..=13 and carries `scene.wgsl`'s full
//! override/splat/plain branch order).
//!
//! The helpers mirror `scene.wgsl`'s fragment head expression for
//! expression: uv transform, override-aware sample multiplied by the
//! tint, per-vertex colour multiply at the call site, alpha-test
//! discard, decoded tangent-space normal through the TBN frame, then
//! `shade_lit` with the material scalars. These tests prove that
//! against the standard scene pipeline in the same view (sun + point
//! light + shadow caster + IBL), with distinctness controls (a wrong-uv
//! custom shader, a Flat material, an identity uv transform) so the
//! bit-identity cannot be vacuous, and pin the `PRELUDE`/
//! `PRELUDE_TEXTURED` opt-in boundary.
//!
//! Geometry mirrors `coverage_custom_shader_lit.rs`: offscreen
//! renderer, post chain isolated, BGRA readback.

use rusty::asset::texture::TexId;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::custom_shader::{PRELUDE, PRELUDE_TEXTURED};
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::renderer::{Draw, Material, PointLightGpu, Renderer, SceneView, SplatSpec};
use rusty::terrain::{Heightfield, TerrainConfig};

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

fn view_at(eye: Vec3, w: u32, h: u32) -> SceneView {
    SceneView {
        camera: Camera::new(eye, std::f32::consts::PI, 0.0, w as f32 / h as f32),
        sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
        fog_color: [0.42, 0.46, 0.52],
        fog_density: 0.00011,
        draws: Vec::new(),
        shadow_draws: Vec::new(),
        lights: Vec::new(),
        time: 0.0,
    }
}

fn add_box(renderer: &mut Renderer, half: Vec3) -> u32 {
    let mut builder = MeshBuilder::new();
    builder.box_at(Vec3::ZERO, half);
    let mesh = GpuMesh::new(&renderer.gpu.device, &builder);
    renderer.add_mesh(mesh)
}

/// (differing bytes, differing pixels, max byte diff, mean abs byte diff).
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

/// The documented textured pattern: `std_vertex` in, the prelude's
/// override-aware helpers for albedo/normal, vertex colour and the
/// alpha test exactly as `scene.wgsl`, TBN from the interpolated
/// normal/tangent, `shade_lit`, `motion_vector` out.
const TEXTURED_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}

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

/// The same textured pattern with a deliberately wrong UV (pre-scaled
/// and offset before the helpers apply the material transform): the
/// distinctness control proving the bit-identical match is not vacuous.
const TEXTURED_WRONG_UV_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  let wuv = input.uv * vec2<f32>(2.7, 2.7) + vec2<f32>(0.31, 0.17);
  var albedo = material_albedo(wuv);
  var nm = material_normal(wuv);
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

/// A `PRELUDE`-only (untextured) unlit body: the existing contract.
const PRELUDE_ONLY_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  var out: FragmentOutput;
  out.color = vec4<f32>(material.tint.rgb * input.color.rgb, 1.0);
  out.velocity = motion_vector(input.world);
  return out;
}
"#;

fn register_textured(renderer: &mut Renderer, name: &str, body: &str) -> u32 {
    renderer
        .register_custom_shader(name, &format!("{PRELUDE_TEXTURED}\n{body}"))
        .unwrap_or_else(|e| panic!("register textured '{name}': {e}"))
}

/// A heightfield mesh with world-XY uv normalised to 0..1 (the
/// `coverage_render` terrain fixture's geometry half), registered and
/// returned as a mesh id.
fn terrain_mesh(renderer: &mut Renderer, seed: u64, extent: f32, grid: usize) -> u32 {
    let hf = Heightfield::new(TerrainConfig {
        seed,
        extent,
        grid,
        amplitude: extent * 0.4,
        ..Default::default()
    });
    let mesh = GpuMesh::new(&renderer.gpu.device, &hf.build_mesh());
    renderer.add_mesh(mesh)
}

/// A `grid`×`grid` RGBA8 weight map: every channel ramps along its own
/// axis, so all four layers blend across the mesh (a uniform map would
/// leave three layers' samples dead and the splat blend could pass
/// vacuously). The mesh's uv is normalised 0..1, so the gradient covers
/// it exactly.
fn gradient_weights(grid: u32) -> Vec<u8> {
    let span = (grid - 1).max(1) as f32;
    let mut out = vec![0u8; (grid * grid * 4) as usize];
    for j in 0..grid {
        for i in 0..grid {
            let o = ((j * grid + i) * 4) as usize;
            out[o] = (i as f32 / span * 255.0).round() as u8;
            out[o + 1] = (j as f32 / span * 255.0).round() as u8;
            out[o + 2] = ((i + j) as f32 / (2.0 * span) * 255.0).round() as u8;
            out[o + 3] = (((span - i as f32) / span).max(0.0) * 255.0).round() as u8;
        }
    }
    out
}

/// A view looking down at the terrain's centre from above and behind, so
/// the map fills most of the frame (`coverage_render::terrain_view`).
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
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });
    view
}

/// The shared match scene (mirrors `coverage_custom_shader_lit`): a
/// large receiver slab, a shadow caster above it (shadow-map only), the
/// default sun, one warm point light. IBL is the caller's knob.
fn receiver_scene(renderer: &mut Renderer, w: u32, h: u32, subject_mat: u32) -> SceneView {
    let caster_mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.8, 0.2, 0.1, 1.0])
            .rough(0.9),
    );
    let receiver = add_box(renderer, Vec3::new(100.0, 100.0, 1.0));
    let caster = add_box(renderer, Vec3::new(10.0, 10.0, 10.0));
    let mut view = view_at(Vec3::new(80.0, 35.0, 0.0), w, h);
    view.sun_dir = Vec3::new(-0.35, -0.25, -1.0).normalized();
    view.draws.push(Draw {
        mesh: receiver,
        material: subject_mat,
        model: Mat4::translation(Vec3::new(0.0, 0.0, -20.0)),
    });
    view.shadow_draws.push(Draw {
        mesh: caster,
        material: caster_mat,
        model: Mat4::translation(Vec3::new(-15.0, 0.0, 0.0)),
    });
    view.lights.push(PointLightGpu {
        position: Vec3::new(20.0, 20.0, 40.0),
        radius: 200.0,
        color: [1.0, 0.7, 0.35],
        intensity: 2.0,
    });
    view
}

/// A textured custom shader (`PRELUDE_TEXTURED` helpers) on a real
/// procedural albedo (`TexId::Sand`) reproduces the standard textured
/// material bit-identically — while a wrong-UV variant and the Flat
/// material both differ materially, so the match is not vacuous.
#[test]
fn textured_custom_shader_matches_the_standard_material() {
    let (w, h) = (160u32, 120u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    renderer.ibl_enabled = true;
    let handle = register_textured(&mut renderer, "textured_exact_match", TEXTURED_BODY);
    let wrong_handle =
        register_textured(&mut renderer, "textured_wrong_uv", TEXTURED_WRONG_UV_BODY);
    let sand = || {
        Material::new(TexId::Sand)
            .tinted([0.85, 0.65, 0.4, 1.0])
            .rough(0.45)
            .metal(0.25)
            .glow(0.3)
    };
    let standard_mat = renderer.add_material(sand());
    let custom_mat = renderer.add_material(sand().custom_shader(handle));
    let wrong_mat = renderer.add_material(sand().custom_shader(wrong_handle));
    let flat_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([0.85, 0.65, 0.4, 1.0])
            .rough(0.45)
            .metal(0.25)
            .glow(0.3),
    );
    let mut view = receiver_scene(&mut renderer, w, h, standard_mat);

    let standard = render(&mut renderer, &view);
    view.draws[0].material = custom_mat;
    let custom = render(&mut renderer, &view);
    let (bytes, pixels, max, mean) = diff_stats(&standard, &custom);
    eprintln!(
        "textured custom vs standard (Sand): {bytes} differing bytes, {pixels} differing \
         pixels (of {}), max byte diff {max}, mean abs diff {mean:.6}",
        w * h
    );
    assert_eq!(
        bytes, 0,
        "textured custom frame differs from the standard textured material: \
         {bytes} bytes / {pixels} pixels, max {max}, mean {mean:.6}"
    );

    // Distinctness control 1: the wrong-UV textured shader must change
    // pixels against the standard frame (same material, same pipeline
    // family — only the sampled texels differ).
    view.draws[0].material = wrong_mat;
    let wrong = render(&mut renderer, &view);
    let (wbytes, wpixels, wmax, wmean) = diff_stats(&standard, &wrong);
    eprintln!(
        "wrong-uv textured vs standard: {wbytes} bytes, {wpixels} pixels, max {wmax}, mean {wmean:.6}"
    );
    assert!(
        wbytes > 500 && wpixels > 100,
        "wrong-UV control changed too few pixels ({wbytes} bytes / {wpixels} pixels, \
         max {wmax}, mean {wmean:.6}) — the textured match could be vacuous"
    );

    // Distinctness control 2: the Sand texture is real — the same
    // material on the flat (white) texture renders materially
    // differently from the Sand standard frame.
    view.draws[0].material = flat_mat;
    let flat = render(&mut renderer, &view);
    let (fbytes, fpixels, _fmax, fmean) = diff_stats(&standard, &flat);
    eprintln!("Flat vs Sand standard: {fbytes} bytes, {fpixels} pixels, mean {fmean:.6}");
    assert!(
        fbytes > 500 && fmean > 0.5,
        "Sand standard frame too close to the Flat control ({fbytes} bytes, mean \
         {fmean:.6}) — the albedo sample may not be exercising a real texture"
    );
}

/// The helpers apply the material's `uv_transform`: with a non-identity
/// scale/offset the textured custom shader still matches the standard
/// material bit-identically, and that frame differs from the
/// identity-transform control.
#[test]
fn textured_custom_shader_respects_the_uv_transform() {
    let (w, h) = (160u32, 120u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    renderer.ibl_enabled = true;
    let handle = register_textured(&mut renderer, "textured_uv_transform", TEXTURED_BODY);
    let transformed = || {
        Material::new(TexId::Sand)
            .tinted([0.8, 0.7, 0.55, 1.0])
            .rough(0.5)
            .metal(0.1)
            .uv_transform([2.5, 1.5], [0.37, 0.11])
    };
    let standard_mat = renderer.add_material(transformed());
    let custom_mat = renderer.add_material(transformed().custom_shader(handle));
    let mut view = receiver_scene(&mut renderer, w, h, standard_mat);

    let standard = render(&mut renderer, &view);
    view.draws[0].material = custom_mat;
    let custom = render(&mut renderer, &view);
    let (bytes, pixels, max, mean) = diff_stats(&standard, &custom);
    eprintln!(
        "uv-transformed textured custom vs standard: {bytes} differing bytes, {pixels} \
         pixels, max {max}, mean {mean:.6}"
    );
    assert_eq!(
        bytes, 0,
        "uv-transformed textured custom frame differs from the standard material: \
         {bytes} bytes / {pixels} pixels, max {max}, mean {mean:.6}"
    );

    // The transform is live: the identity-transform standard frame
    // differs materially from the transformed one. Written through
    // `update_material` on the standard slot (after the match renders):
    // `add_material` dedups by (texture, tint, custom handle), so a
    // second identity registration would overwrite the standard slot's
    // uv params before the comparison.
    view.draws[0].material = standard_mat;
    renderer.update_material(
        standard_mat,
        Material::new(TexId::Sand)
            .tinted([0.8, 0.7, 0.55, 1.0])
            .rough(0.5)
            .metal(0.1),
    );
    let identity = render(&mut renderer, &view);
    let (ibytes, ipixels, _imax, imean) = diff_stats(&standard, &identity);
    eprintln!(
        "identity vs transformed standard: {ibytes} bytes, {ipixels} pixels, mean {imean:.6}"
    );
    assert!(
        ibytes > 500 && ipixels > 100,
        "uv transform changed too few pixels ({ibytes} bytes / {ipixels} pixels, mean \
         {imean:.6}) — the transform control could be vacuous"
    );
}

/// The helpers are override-aware: a material registered through
/// `add_material_override` with uploaded albedo/normal pixels renders
/// bit-identically through the textured custom shader and the standard
/// pipeline (the `override_flag` branch), and differs from the plain
/// TexId material.
#[test]
fn textured_custom_shader_respects_per_material_override_textures() {
    let (w, h) = (160u32, 120u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    renderer.ibl_enabled = true;
    let handle = register_textured(&mut renderer, "textured_override", TEXTURED_BODY);

    // Deterministic 16x16 override patterns, deliberately unlike the
    // procedural Sand albedo/normal: an x/y gradient albedo and a
    // tilted normal field.
    let (ow, oh) = (16u32, 16u32);
    let mut albedo_rgba = Vec::with_capacity((ow * oh * 4) as usize);
    let mut normal_rgba = Vec::with_capacity((ow * oh * 4) as usize);
    for y in 0..oh {
        for x in 0..ow {
            albedo_rgba.extend_from_slice(&[x as u8 * 16, y as u8 * 16, 128, 255]);
            normal_rgba.extend_from_slice(&[80 + x as u8 * 6, 90 + y as u8 * 5, 235, 255]);
        }
    }
    let base = || {
        Material::new(TexId::Sand)
            .tinted([0.9, 0.85, 0.8, 1.0])
            .rough(0.6)
            .metal(0.0)
            .override_textures()
    };
    let standard_mat = renderer.add_material_override(
        base(),
        Some((&albedo_rgba, ow, oh)),
        Some((&normal_rgba, ow, oh)),
    );
    let custom_mat = renderer.add_material_override(
        base().custom_shader(handle),
        Some((&albedo_rgba, ow, oh)),
        Some((&normal_rgba, ow, oh)),
    );
    let plain_mat = renderer.add_material(
        Material::new(TexId::Sand)
            .tinted([0.9, 0.85, 0.8, 1.0])
            .rough(0.6)
            .metal(0.0),
    );
    let mut view = receiver_scene(&mut renderer, w, h, standard_mat);

    let standard = render(&mut renderer, &view);
    view.draws[0].material = custom_mat;
    let custom = render(&mut renderer, &view);
    let (bytes, pixels, max, mean) = diff_stats(&standard, &custom);
    eprintln!(
        "override textured custom vs standard: {bytes} differing bytes, {pixels} pixels, \
         max {max}, mean {mean:.6}"
    );
    assert_eq!(
        bytes, 0,
        "override textured custom frame differs from the standard override material: \
         {bytes} bytes / {pixels} pixels, max {max}, mean {mean:.6}"
    );

    // The override is live on the standard path: the plain TexId
    // material renders materially differently.
    view.draws[0].material = plain_mat;
    let plain = render(&mut renderer, &view);
    let (pbytes, ppixels, _pmax, pmean) = diff_stats(&standard, &plain);
    eprintln!(
        "plain TexId vs override standard: {pbytes} bytes, {ppixels} pixels, mean {pmean:.6}"
    );
    assert!(
        pbytes > 500 && ppixels > 100,
        "override changed too few pixels ({pbytes} bytes / {ppixels} pixels, mean \
         {pmean:.6}) — the override control could be vacuous"
    );
}

/// The opt-in boundary: `PRELUDE_TEXTURED` is exactly `PRELUDE` plus
/// the textured section; the core `PRELUDE` carries none of the texture
/// declarations or helpers, and the textured section declares each
/// binding/helper once with the scene shader's sample expressions.
#[test]
fn prelude_textured_starts_with_the_core_prelude() {
    assert!(
        PRELUDE_TEXTURED.starts_with(PRELUDE),
        "PRELUDE_TEXTURED does not start with the core PRELUDE"
    );
    let textured_fns = [
        "fn material_uv(uv : vec2<f32>) -> vec2<f32>",
        "fn material_albedo(uv : vec2<f32>) -> vec4<f32>",
        "fn material_normal(uv : vec2<f32>) -> vec3<f32>",
    ];
    let textured_bindings = [
        "@group(1) @binding(0) var albedo_tex : texture_2d<f32>;",
        "@group(1) @binding(1) var normal_tex : texture_2d<f32>;",
        "@group(1) @binding(2) var linear_sampler : sampler;",
        "@group(1) @binding(14) var override_albedo_tex : texture_2d<f32>;",
        "@group(1) @binding(15) var override_normal_tex : texture_2d<f32>;",
        // The terrain splat slots (A2-exclusions): the four layer pairs,
        // the weights texture and the layer block, as scene.wgsl binds them.
        "@group(1) @binding(4) var splat_albedo_0 : texture_2d<f32>;",
        "@group(1) @binding(7) var splat_albedo_3 : texture_2d<f32>;",
        "@group(1) @binding(8) var splat_normal_0 : texture_2d<f32>;",
        "@group(1) @binding(11) var splat_normal_3 : texture_2d<f32>;",
        "@group(1) @binding(12) var splat_tex : texture_2d<f32>;",
        "@group(1) @binding(13) var<uniform> splat : SplatParams;",
    ];
    for needle in textured_fns.iter().copied().chain(textured_bindings) {
        assert!(
            !PRELUDE.contains(needle),
            "core PRELUDE gained the opt-in textured declaration `{needle}`"
        );
        assert_eq!(
            PRELUDE_TEXTURED.matches(needle).count(),
            1,
            "PRELUDE_TEXTURED declares `{needle}` other than once"
        );
    }
    // The helpers carry the scene shader's exact sample expressions.
    for needle in [
        "return uv * material.uv_transform.xy + material.uv_transform.zw;",
        "textureSample(override_albedo_tex, linear_sampler, tuv) * material.tint",
        "textureSample(albedo_tex, linear_sampler, tuv) * material.tint",
        "textureSample(override_normal_tex, linear_sampler, tuv).xyz * 2.0 - vec3<f32>(1.0)",
        "textureSample(normal_tex, linear_sampler, tuv).xyz * 2.0 - vec3<f32>(1.0)",
        "if (material.override_flag > 0.5)",
        // The splat branch's expressions, in scene.wgsl's order.
        "let w = textureSample(splat_tex, linear_sampler, uv).rgba;",
        "let luv = uv * splat.uv_scale;",
        "textureSample(splat_albedo_0, linear_sampler, luv) * splat.tint0 * w.r",
        "textureSample(splat_normal_3, linear_sampler, luv).xyz * 2.0 - vec3<f32>(1.0)) * w.a",
        "if (material.splat_flag > 0.5)",
    ] {
        assert!(
            PRELUDE_TEXTURED.contains(needle),
            "PRELUDE_TEXTURED lost the scene sample expression `{needle}`"
        );
    }
    // The header documents the unexposed splat slots and reserved names.
    for needle in ["bindings 4..=13", "reserved", "PRELUDE_TEXTURED"] {
        assert!(
            PRELUDE_TEXTURED.contains(needle),
            "PRELUDE_TEXTURED header lost `{needle}`"
        );
    }
    // Cross-pin against the scene shader source of truth.
    let scene = include_str!("../src/render/shaders/scene.wgsl");
    for needle in [
        "let uv = input.uv * material.uv_transform.xy + material.uv_transform.zw;",
        "textureSample(override_albedo_tex, linear_sampler, uv) * material.tint",
        "textureSample(albedo_tex, linear_sampler, uv) * material.tint",
        "textureSample(normal_tex, linear_sampler, uv).xyz * 2.0 - vec3<f32>(1.0)",
        "let w = textureSample(splat_tex, linear_sampler, input.uv).rgba;",
        "let uv = input.uv * splat.uv_scale;",
        "textureSample(splat_albedo_0, linear_sampler, uv) * splat.tint0 * w.r",
    ] {
        assert!(
            scene.contains(needle),
            "scene.wgsl lost the sample expression `{needle}` the helpers mirror"
        );
    }
}

/// The splat branch: a terrain material (`splat_flag` on, four tinted
/// layers, a weights map blending all four across the mesh) renders
/// bit-identically through the `PRELUDE_TEXTURED` helpers and through the
/// standard scene pipeline — the helpers reproduce `scene.wgsl`'s splat
/// weights sample at the raw uv, the `uv_scale`-scaled layer uv, the
/// per-layer tint times weight blend (no `material.tint` on the splat
/// albedo) and the un-normalised weighted-sum normal. The plain
/// (non-splat) material in the same view is the distinctness control: the
/// splat frame must differ from it materially, so the match is not a
/// vacuous "both sampled the same white".
#[test]
fn textured_custom_shader_matches_the_standard_splat_material() {
    let (w, h) = (160u32, 120u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    renderer.ibl_enabled = true;
    let handle = register_textured(&mut renderer, "textured_splat_match", TEXTURED_BODY);
    let (grid, extent) = (65u32, 512.0f32);
    let mesh = terrain_mesh(&mut renderer, 7, extent, grid as usize);
    let weights = gradient_weights(grid);
    let splat = || Material::new(TexId::Rock).splat(SplatSpec::terrain(8.0));
    let standard_mat = renderer.add_splat_material(splat(), &weights, grid);
    let custom_mat = renderer.add_splat_material(splat().custom_shader(handle), &weights, grid);
    let plain_mat = renderer.add_material(Material::new(TexId::Rock));
    assert_ne!(standard_mat, custom_mat, "the splat slots must be distinct");

    let view = terrain_view(&mut renderer, w, h, mesh, standard_mat);
    let standard = render(&mut renderer, &view);
    let custom_view = terrain_view(&mut renderer, w, h, mesh, custom_mat);
    let custom = render(&mut renderer, &custom_view);
    let (bytes, pixels, max, mean) = diff_stats(&standard, &custom);
    eprintln!(
        "splat textured custom vs standard: {bytes} differing bytes, {pixels} differing \
         pixels (of {}), max byte diff {max}, mean abs diff {mean:.6}",
        w * h
    );
    assert_eq!(
        bytes, 0,
        "splat textured custom frame differs from the standard splat material: \
         {bytes} bytes / {pixels} pixels, max {max}, mean {mean:.6}"
    );

    // Distinctness control: the same mesh with the plain (non-splat)
    // material renders materially differently — the splat blend is live,
    // not three dead layers over one white sample.
    let plain_view = terrain_view(&mut renderer, w, h, mesh, plain_mat);
    let plain = render(&mut renderer, &plain_view);
    let (pbytes, ppixels, _pmax, pmean) = diff_stats(&standard, &plain);
    eprintln!("plain control vs splat standard: {pbytes} bytes, {ppixels} pixels, mean {pmean:.6}");
    assert!(
        pbytes > 500 && ppixels > 100,
        "splat frame too close to the plain control ({pbytes} bytes / {ppixels} pixels, \
         mean {pmean:.6}) — the splat blend may not be exercised"
    );
}

/// The existing contract is unchanged: a `PRELUDE`-only shader still
/// registers and renders (the `plugin_demo` path), producing a lit-by-
/// mode frame that differs from the empty clear.
#[test]
fn textured_custom_shader_keeps_the_existing_contract() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = renderer
        .register_custom_shader(
            "prelude_only_contract",
            &format!("{PRELUDE}\n{PRELUDE_ONLY_BODY}"),
        )
        .expect("PRELUDE-only shader must still register");
    assert_eq!(
        renderer.custom_shader_handle("prelude_only_contract"),
        Some(handle),
        "the PRELUDE-only registration must resolve by name"
    );
    let mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([0.2, 0.9, 0.3, 1.0])
            .custom_shader(handle),
    );
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    let mut view = view_at(Vec3::new(40.0, 0.0, 0.0), w, h);
    view.draws.push(Draw {
        mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let clear = render(&mut renderer, &view_at(Vec3::new(40.0, 0.0, 0.0), w, h));
    let drawn = render(&mut renderer, &view);
    let (bytes, pixels, _max, mean) = diff_stats(&clear, &drawn);
    eprintln!("prelude-only custom vs clear: {bytes} bytes, {pixels} pixels, mean {mean:.6}");
    assert!(
        bytes > 500 && pixels > 100,
        "the PRELUDE-only custom draw changed too few pixels vs the clear frame \
         ({bytes} bytes / {pixels} pixels, mean {mean:.6})"
    );
}

/// The textured prelude's names are reserved: a shader that redeclares
/// a textured binding on top of `PRELUDE_TEXTURED` fails registration
/// (duplicate declaration) instead of silently shadowing the helper's
/// binding.
#[test]
fn textured_prelude_rejects_redeclared_reserved_names() {
    let mut renderer = offscreen_renderer(64, 48);
    let redeclared = format!(
        "{PRELUDE_TEXTURED}\n@group(1) @binding(0) var albedo_tex : texture_2d<f32>;\n{TEXTURED_BODY}"
    );
    let err = renderer
        .register_custom_shader("textured_redeclared", &redeclared)
        .expect_err("redeclaring a reserved textured binding must fail registration");
    eprintln!("redeclared-binding registration error: {err}");
    assert!(
        err.contains("textured_redeclared"),
        "the registration error must name the shader: {err}"
    );
    assert_eq!(
        renderer.custom_shader_handle("textured_redeclared"),
        None,
        "a failed registration must register nothing"
    );
}
