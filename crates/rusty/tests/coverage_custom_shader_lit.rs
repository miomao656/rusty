//! Custom-shader lighting (A2-lighting): a custom fragment shader calling
//! the shared chunk's `shade_lit` is lit exactly like a standard material.
//!
//! The scene (`scene.wgsl`/`scene_wind.wgsl`), the wind variant and the
//! custom-shader prelude all assemble from one chunk
//! (`shaders/scene_lighting.wgsl`: group-0 interface, `shadow_attenuation`,
//! `fog_amount`, `screen_uv`, `shade_lit`). These tests prove the lit
//! custom path against the standard scene pipeline in the same view
//! (sun + point light + shadow caster + IBL), prove a custom shader can
//! add its own term on top, and pin the prelude/chunk contract.
//!
//! Geometry mirrors `coverage_custom_shader.rs`/`coverage_draw_model.rs`:
//! offscreen renderer, post chain isolated, BGRA readback.

use rusty::asset::texture::TexId;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::custom_shader::PRELUDE;
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::renderer::{Draw, Material, PointLightGpu, Renderer, SceneView, is_transparent};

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

/// A view from `eye` aimed at `target` (for off-axis cube angles where a
/// plain yaw-PI camera would only see one face edge-on).
fn view_looking_at(eye: Vec3, target: Vec3, w: u32, h: u32) -> SceneView {
    let mut view = view_at(eye, w, h);
    let (yaw, pitch) = (target - eye).to_angles();
    view.camera.yaw = yaw;
    view.camera.pitch = pitch;
    view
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

fn mean_byte(frame: &[u8]) -> f64 {
    frame.iter().map(|b| *b as f64).sum::<f64>() / frame.len() as f64
}

/// Differing byte count between two frames inside a rectangle.
fn rect_diff_bytes(a: &[u8], b: &[u8], w: u32, x0: u32, x1: u32, y0: u32, y1: u32) -> usize {
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * w + x) * 4) as usize;
            for c in 0..4 {
                if a[idx + c] != b[idx + c] {
                    n += 1;
                }
            }
        }
    }
    n
}

/// Mean RGB byte value over a rectangle (alpha excluded).
fn rect_mean(frame: &[u8], w: u32, x0: u32, x1: u32, y0: u32, y1: u32) -> f64 {
    let mut sum = 0u64;
    let mut n = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * w + x) * 4) as usize;
            sum += frame[idx] as u64 + frame[idx + 1] as u64 + frame[idx + 2] as u64;
            n += 3;
        }
    }
    sum as f64 / n as f64
}

fn front_light() -> PointLightGpu {
    // Intensity ~1.5 (attenuation²-scaled in the shader): brightens the
    // front face visibly without tonemap-saturating it — at the thousands
    // some other tests use, sun/shadow/rim differences compress to white.
    PointLightGpu {
        position: Vec3::new(40.0, 15.0, 25.0),
        radius: 250.0,
        color: [1.0, 0.7, 0.35],
        intensity: 1.5,
    }
}

/// The documented lit pattern: albedo from the material tint, geometric
/// normal, engine lighting via `shade_lit`.
const LIT_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  var out: FragmentOutput;
  let albedo = material.tint;
  let n = normalize(input.normal);
  out.color = vec4<f32>(shade_lit(albedo, input.world, n, input.light_uv,
      material.roughness, material.metallic,
      (albedo.rgb * material.emissive_rgb.w + material.emissive_rgb.rgb) * material.emissive),
      albedo.a * material.alpha);
  out.velocity = motion_vector(input.world);
  return out;
}
"#;

/// The same lit call, but reproducing the standard material's plain
/// branch exactly: sample the material group's albedo/normal slots, apply
/// the uv transform and the TBN normal mapping, multiply the vertex
/// colour, alpha-test — then `shade_lit`.
const LIT_EXACT_BODY: &str = r#"
@group(1) @binding(0) var albedo_tex : texture_2d<f32>;
@group(1) @binding(1) var normal_tex : texture_2d<f32>;
@group(1) @binding(2) var linear_sampler : sampler;

@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}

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

/// Lit, plus a custom rim term added after `shade_lit`.
const LIT_RIM_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  var out: FragmentOutput;
  let albedo = material.tint;
  let n = normalize(input.normal);
  let view_dir = normalize(camera.camera_pos - input.world);
  let rim = pow(1.0 - max(dot(n, view_dir), 0.0), 3.0);
  let lit = shade_lit(albedo, input.world, n, input.light_uv,
      material.roughness, material.metallic,
      (albedo.rgb * material.emissive_rgb.w + material.emissive_rgb.rgb) * material.emissive)
      + vec3<f32>(rim * 1.2, rim * 0.7, rim * 0.2);
  out.color = vec4<f32>(lit, albedo.a * material.alpha);
  out.velocity = motion_vector(input.world);
  return out;
}
"#;

fn register(renderer: &mut Renderer, name: &str, body: &str) -> u32 {
    renderer
        .register_custom_shader(name, &format!("{PRELUDE}\n{body}"))
        .unwrap_or_else(|e| panic!("register '{name}': {e}"))
}

/// The shared match scene: a large receiver slab, a shadow caster above it
/// (shadow-map only), the default sun, one warm point light, and the
/// subject material (passed in) on the receiver. IBL is the caller's knob.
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
    // Modest intensity on purpose (see `front_light`): the receiver must
    // stay below tonemap saturation or the cast shadow cannot darken it.
    view.lights.push(PointLightGpu {
        position: Vec3::new(20.0, 20.0, 40.0),
        radius: 200.0,
        color: [1.0, 0.7, 0.35],
        intensity: 2.0,
    });
    view
}

/// A lit custom draw (exact plain-branch reproduction) is byte-identical
/// to the same material through the standard scene pipeline, in a scene
/// exercising sun, a point light, a cast shadow and IBL.
#[test]
fn lit_custom_shader_matches_the_standard_material() {
    let (w, h) = (160u32, 120u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    renderer.ibl_enabled = true;
    let handle = register(&mut renderer, "lit_exact_match", LIT_EXACT_BODY);
    let base = || {
        Material::new(TexId::Flat)
            .tinted([0.75, 0.55, 0.3, 1.0])
            .rough(0.35)
            .metal(0.6)
            .glow(0.4)
    };
    let standard_mat = renderer.add_material(base());
    let custom_mat = renderer.add_material(base().custom_shader(handle));
    let mut view = receiver_scene(&mut renderer, w, h, standard_mat);

    let standard = render(&mut renderer, &view);
    view.draws[0].material = custom_mat;
    let custom = render(&mut renderer, &view);
    let (bytes, pixels, max, mean) = diff_stats(&standard, &custom);
    eprintln!(
        "custom-lit(exact) vs standard: {bytes} differing bytes, {pixels} differing pixels \
         (of {}), max byte diff {max}, mean abs diff {mean:.6}",
        w * h
    );
    assert_eq!(
        bytes, 0,
        "exact lit custom frame differs from the standard material: \
         {bytes} bytes / {pixels} pixels, max {max}, mean {mean:.6}"
    );

    // The scene really exercises shadow + IBL on the standard path: no
    // caster changes the shadow quadrant, IBL off changes the frame.
    view.draws[0].material = standard_mat;
    let quadrant = |frame: &[u8]| rect_mean(frame, w, w / 4, w / 2, h / 2, 3 * h / 4);
    let casters = std::mem::take(&mut view.shadow_draws);
    let unshadowed = render(&mut renderer, &view);
    view.shadow_draws = casters;
    assert!(
        quadrant(&standard) < quadrant(&unshadowed) - 2.0,
        "shadow caster did not darken the subject quadrant: shadowed {} vs unshadowed {}",
        quadrant(&standard),
        quadrant(&unshadowed)
    );
    renderer.ibl_enabled = false;
    let ibl_off = render(&mut renderer, &view);
    assert_ne!(ibl_off, standard, "IBL changed nothing in the match scene");
}

/// The documented simple lit pattern (tint albedo, geometric normal)
/// vs the standard Flat material: the only difference is the normal —
/// the standard path applies the Flat normal map through TBN (its texels
/// are (127,127,255), a quantised tilt off geometric), the simple pattern
/// passes the geometric normal. Measured in this scene (IBL on, point
/// light, shadow caster, diffuse material): 24 174 differing bytes /
/// 8 058 pixels of 19 200, max byte diff 20, mean abs diff 1.56 bytes
/// frame-wide — the tilt amplified by the IBL irradiance gradient and
/// the tonemap slope, concentrated on the receiver. The bounds below sit
/// just above those measured values; they are still two orders below a
/// wrong-shader difference (lit vs unlit moves the subject by tens of
/// bytes mean). The exact-sampling test above is the bit-identical proof
/// (it reproduces the TBN normal instead of approximating it).
#[test]
fn lit_custom_shader_with_geometric_normal_matches_within_tolerance() {
    let (w, h) = (160u32, 120u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    renderer.ibl_enabled = true;
    let handle = register(&mut renderer, "lit_simple_match", LIT_BODY);
    let base = || {
        Material::new(TexId::Flat)
            .tinted([0.75, 0.55, 0.3, 1.0])
            .rough(0.9)
            .metal(0.0)
            .glow(0.4)
    };
    let standard_mat = renderer.add_material(base());
    let custom_mat = renderer.add_material(base().custom_shader(handle));
    let mut view = receiver_scene(&mut renderer, w, h, standard_mat);

    let standard = render(&mut renderer, &view);
    view.draws[0].material = custom_mat;
    let custom = render(&mut renderer, &view);
    let (bytes, pixels, max, mean) = diff_stats(&standard, &custom);
    eprintln!(
        "custom-lit(simple) vs standard: {bytes} differing bytes, {pixels} differing pixels \
         (of {}), max byte diff {max}, mean abs diff {mean:.6}",
        w * h
    );
    assert!(
        max <= 24,
        "geometric-normal lit frame diverges beyond the measured Flat normal-map \
         tilt effect: max byte diff {max}, {bytes} bytes / {pixels} pixels, mean {mean:.6}"
    );
    assert!(
        mean <= 2.0,
        "geometric-normal lit frame mean diff too large: {mean:.6} \
         (max {max}, {bytes} bytes / {pixels} pixels)"
    );
}

/// A lit custom shader can add its own term after `shade_lit` (rim here),
/// and its material roughness still drives the engine lighting
/// (shininess / IBL prefilter): the rim frame is brighter than the plain
/// lit control, and rough vs smooth lit frames differ at the centre.
#[test]
fn lit_custom_shader_can_add_its_own_effect() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    renderer.ibl_enabled = true;
    let lit = register(&mut renderer, "lit_plain_effect", LIT_BODY);
    let rim = register(&mut renderer, "lit_rim_effect", LIT_RIM_BODY);
    let base = || {
        Material::new(TexId::Flat)
            .tinted([0.7, 0.45, 0.25, 1.0])
            .rough(0.4)
            .metal(0.5)
    };
    let plain_mat = renderer.add_material(base().custom_shader(lit));
    let rim_mat = renderer.add_material(base().custom_shader(rim));
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    // Off-axis eye aimed at the cube: three faces are in frame, so the rim
    // term (which vanishes face-on) has visible pixels to add light to.
    let mut view = view_looking_at(Vec3::new(38.0, 22.0, 15.0), Vec3::ZERO, w, h);
    view.lights.push(front_light());
    view.draws.push(Draw {
        mesh,
        material: plain_mat,
        model: Mat4::IDENTITY,
    });

    let plain = render(&mut renderer, &view);
    view.draws[0].material = rim_mat;
    let rimmed = render(&mut renderer, &view);
    let (bytes, _pixels, _max, _mean) = diff_stats(&plain, &rimmed);
    // The rim term is added after `shade_lit` and is non-negative, and the
    // tonemap is monotonic — so no byte may get darker, and the silhouette
    // bytes must brighten materially (a centre mean would dilute them).
    let darker = plain.iter().zip(&rimmed).filter(|(p, r)| **r < **p).count();
    let much_brighter = plain
        .iter()
        .zip(&rimmed)
        .filter(|(p, r)| (**r as u16) > (**p as u16) + 9)
        .count();
    eprintln!(
        "rim vs plain lit: {bytes} differing bytes, {darker} darker, {much_brighter} brightened by >9"
    );
    // Measured at this camera: ~827 differing bytes, 0 darker, ~14 bytes
    // brightened by >9 (the rim lands on the two grazing faces, whose
    // foreshortened area is small; the add-only + differing-count pair is
    // what separates a live rim from a no-op variant).
    assert!(
        bytes > 200,
        "rim term changed too few bytes: {bytes} differing bytes"
    );
    assert!(
        darker == 0,
        "add-only rim term darkened {darker} bytes (tonemap monotonicity broken?)"
    );
    assert!(
        much_brighter > 5,
        "rim term brightened too few bytes materially: {much_brighter} bytes by >9 ({bytes} differing)"
    );

    // Roughness flows through `shade_lit`'s specular shininess: face-on
    // to the cube with the point light on the view axis, the half-vector
    // aligns with the face normal at the centre, where rough 0.1 gives
    // pow(·,231)·0.9 ≈ 0.9 of specular and rough 0.95 gives
    // pow(·,20)·0.05 ≈ 0.05. (At the angled rim camera both values give
    // ~0 specular on every visible face — measured 0 differing bytes —
    // which is why this independent probe exists.)
    // One slot, updated in place: `add_material` dedups by
    // (texture, tint, custom handle), so two registrations differing only
    // in roughness would return the same slot (the second overwriting the
    // first) — measured centre-identical frames before this was written
    // as an update. `update_material` pushes the new scalar params.
    let rough_def = |roughness: f32| {
        Material::new(TexId::Flat)
            .tinted([0.5, 0.4, 0.3, 1.0])
            .rough(roughness)
            .metal(0.0)
            .custom_shader(lit)
    };
    let mat_slot = renderer.add_material(rough_def(0.1));
    let mut spec_view = view_at(Vec3::new(80.0, 0.0, 0.0), w, h);
    spec_view.lights.push(PointLightGpu {
        position: Vec3::new(40.0, 0.0, 0.0),
        radius: 250.0,
        color: [1.0, 0.7, 0.35],
        intensity: 1.5,
    });
    spec_view.draws.push(Draw {
        mesh,
        material: mat_slot,
        model: Mat4::IDENTITY,
    });
    let smooth_frame = render(&mut renderer, &spec_view);
    let smooth_centre = centre_mean(&smooth_frame, w, h, 3, 2);
    renderer.update_material(mat_slot, rough_def(0.95));
    let rough_frame = render(&mut renderer, &spec_view);
    let rough_centre = centre_mean(&rough_frame, w, h, 3, 2);
    let (rbytes, _rpixels, _rmax, _rmean) = diff_stats(&smooth_frame, &rough_frame);
    eprintln!(
        "roughness spec centre: smooth {smooth_centre:?} vs rough {rough_centre:?} ({rbytes} differing bytes)"
    );
    // Integrated over the 7x5 centre rect the rough frame reads brighter
    // (measured R 243.4 vs smooth 237.8): the smooth highlight concentrates
    // into ~2px while the rough lobe spreads its (1-roughness)-scaled spec
    // over the whole rect — either way the centres must differ materially.
    assert!(
        (smooth_centre[0] - rough_centre[0]).abs() > 3.0 && rbytes > 20,
        "roughness did not materially change the lit spec centre: \
         smooth {smooth_centre:?} vs rough {rough_centre:?}, {rbytes} differing bytes"
    );
}

/// The lit custom receiver follows the shadow map: a caster darkens its
/// shadow quadrant, and moving the caster away restores it.
#[test]
fn lit_custom_shader_follows_shadows() {
    let (w, h) = (160u32, 120u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = register(&mut renderer, "lit_shadow", LIT_BODY);
    let lit_mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([0.7, 0.7, 0.72, 1.0])
            .rough(0.9)
            .custom_shader(handle),
    );
    let mut view = receiver_scene(&mut renderer, w, h, lit_mat);
    let quadrant = |frame: &[u8]| rect_mean(frame, w, w / 4, w / 2, h / 2, 3 * h / 4);

    let casters = std::mem::take(&mut view.shadow_draws);
    let empty = render(&mut renderer, &view);
    let empty_q = quadrant(&empty);
    view.shadow_draws = casters;
    let shadowed = render(&mut renderer, &view);
    let shadowed_q = quadrant(&shadowed);
    view.shadow_draws[0].model = Mat4::translation(Vec3::new(1000.0, 0.0, 0.0));
    let moved_q = quadrant(&render(&mut renderer, &view));
    // The shadow covers only part of the quadrant, so the byte mean moves
    // modestly (measured 229.0 -> 227.1); the differing-byte count in the
    // quadrant is the sharper signal (the draw_model shadow test's measure).
    let changed = rect_diff_bytes(&empty, &shadowed, w, w / 4, w / 2, h / 2, 3 * h / 4);

    eprintln!(
        "shadow quadrant mean: empty {empty_q:.3}, cast {shadowed_q:.3}, moved-away {moved_q:.3}; {changed} differing quadrant bytes"
    );
    assert!(
        changed > 20,
        "lit custom receiver cast no shadow pixels in its quadrant: {changed} differing bytes"
    );
    assert!(
        shadowed_q < empty_q - 1.0,
        "lit custom receiver was not darkened by its caster's shadow: empty {empty_q} vs cast {shadowed_q}"
    );
    assert!(
        moved_q > shadowed_q + 1.0,
        "moving the caster away did not restore the lit receiver: cast {shadowed_q} vs moved {moved_q}"
    );
}

/// The lit custom cube follows point lights (present/absent/moved) and
/// the IBL flag.
#[test]
fn lit_custom_shader_follows_point_lights_and_ibl() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = register(&mut renderer, "lit_lights", LIT_BODY);
    let mat = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([0.85, 0.8, 0.75, 1.0])
            .rough(0.3)
            .metal(0.7)
            .custom_shader(handle),
    );
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    let mut view = view_at(Vec3::new(80.0, 0.0, 0.0), w, h);
    view.draws.push(Draw {
        mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });

    // Point light: off -> front -> behind the cube (centre lambert dies).
    let off_centre = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);
    view.lights.push(front_light());
    let front = render(&mut renderer, &view);
    let front_centre = centre_mean(&front, w, h, 3, 2);
    view.lights[0].position = Vec3::new(-40.0, 15.0, 25.0);
    let behind_centre = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);
    eprintln!(
        "point-light centre: off {off_centre:?}, front {front_centre:?}, behind {behind_centre:?}"
    );
    assert!(
        front_centre[0] > off_centre[0] + 5.0,
        "front point light did not brighten the lit custom cube: off {off_centre:?} vs front {front_centre:?}"
    );
    assert!(
        behind_centre[0] < front_centre[0] - 5.0,
        "moving the point light behind the cube did not dim its lit centre: front {front_centre:?} vs behind {behind_centre:?}"
    );

    // IBL: off -> on changes the (metallic, low-roughness) lit cube.
    view.lights.clear();
    renderer.ibl_enabled = false;
    let ibl_off = render(&mut renderer, &view);
    renderer.ibl_enabled = true;
    let ibl_on = render(&mut renderer, &view);
    let (bytes, _pixels, _max, _mean) = diff_stats(&ibl_off, &ibl_on);
    let off_c = centre_mean(&ibl_off, w, h, 3, 2);
    let on_c = centre_mean(&ibl_on, w, h, 3, 2);
    eprintln!("IBL centre: off {off_c:?}, on {on_c:?} ({bytes} differing bytes)");
    assert!(bytes > 0, "IBL changed nothing on the lit custom cube");
    assert!(
        (on_c[0] - off_c[0]).abs() > 0.5
            || (on_c[1] - off_c[1]).abs() > 0.5
            || (on_c[2] - off_c[2]).abs() > 0.5,
        "IBL did not move the lit custom centre: off {off_c:?} vs on {on_c:?}"
    );
    assert!(
        mean_byte(&ibl_on) > 10.0,
        "IBL-on lit custom frame is (near-)black: centre {on_c:?}"
    );
}

/// A transparent lit custom material joins the sorted transparent pass
/// (blends over the backdrop) and still responds to the engine lights.
#[test]
fn lit_custom_shader_in_the_transparent_pass() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = register(&mut renderer, "lit_transparent", LIT_BODY);
    let front_def = Material::new(TexId::Flat)
        .tinted([1.0, 0.55, 0.2, 0.5])
        .rough(0.3)
        .metal(0.4)
        .custom_shader(handle);
    assert!(
        is_transparent(&front_def),
        "tint alpha 0.5 must route transparent"
    );
    let front_mat = renderer.add_material(front_def);
    let backdrop_mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.08, 0.08, 0.08, 1.0])
            .rough(0.9),
    );
    let backdrop = add_box(&mut renderer, Vec3::new(16.0, 16.0, 16.0));
    let front_mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));

    let mut view = view_at(Vec3::new(80.0, 0.0, 0.0), w, h);
    view.draws.push(Draw {
        mesh: backdrop,
        material: backdrop_mat,
        model: Mat4::translation(Vec3::new(-30.0, 0.0, 0.0)),
    });
    let backdrop_centre = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);

    // The light sits between camera and the front cube (its camera-facing
    // face is at x=48), so the face's lambert term is live; `front_light`
    // at x=40 would be behind that face.
    view.lights.push(PointLightGpu {
        position: Vec3::new(70.0, 10.0, 15.0),
        radius: 250.0,
        color: [1.0, 0.7, 0.35],
        intensity: 1.5,
    });
    view.draws.push(Draw {
        mesh: front_mesh,
        material: front_mat,
        model: Mat4::translation(Vec3::new(40.0, 0.0, 0.0)),
    });
    let lit_centre = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);

    view.lights.clear();
    let unlit_centre = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);
    eprintln!(
        "transparent lit centre: backdrop-only {backdrop_centre:?}, lit+light {lit_centre:?}, lit no-light {unlit_centre:?}"
    );
    assert!(
        lit_centre[0] > backdrop_centre[0] + 10.0,
        "transparent lit draw did not blend its lit colour over the backdrop: \
         backdrop {backdrop_centre:?} vs lit {lit_centre:?}"
    );
    assert!(
        lit_centre[0] > unlit_centre[0] + 5.0,
        "transparent lit draw did not respond to the point light: no-light {unlit_centre:?} vs lit {lit_centre:?}"
    );
}

/// The prelude literally starts with the shared chunk, and the assembled
/// scene/wind/prelude sources each declare the lighting interface once.
#[test]
fn prelude_carries_the_shared_lighting_chunk() {
    let chunk = include_str!("../src/render/shaders/scene_lighting.wgsl");
    let scene = include_str!("../src/render/shaders/scene.wgsl");
    let wind = include_str!("../src/render/shaders/scene_wind.wgsl");

    assert!(
        PRELUDE.starts_with(chunk),
        "PRELUDE does not start with the shared scene-lighting chunk"
    );
    for needle in [
        "fn shade_lit(albedo : vec4<f32>, world : vec3<f32>, normal : vec3<f32>, light_uv : vec4<f32>,",
        "fn shadow_attenuation",
        "fn fog_amount",
        "fn screen_uv",
        "fn cluster_depth_to_slice",
        "@group(0) @binding(8) var<uniform> cluster",
        "@group(0) @binding(10)",
    ] {
        assert!(PRELUDE.contains(needle), "PRELUDE lost `{needle}`");
        assert!(
            chunk.contains(needle),
            "scene_lighting.wgsl lost `{needle}`"
        );
    }
    assert_eq!(
        PRELUDE.matches("fn shade_lit").count(),
        1,
        "PRELUDE declares shade_lit other than once"
    );

    for (name, body) in [("scene", scene), ("scene_wind", wind)] {
        assert!(
            !body.contains("struct Camera"),
            "{name}.wgsl redeclares Camera"
        );
        assert!(
            !body.contains("fn shade_lit"),
            "{name}.wgsl redeclares shade_lit"
        );
        assert!(
            body.contains("shade_lit(albedo, input.world, n, input.light_uv"),
            "{name}.wgsl does not call shade_lit"
        );
        let assembled = format!("{chunk}{body}");
        assert_eq!(
            assembled.matches("fn shade_lit").count(),
            1,
            "{name} assembly declares shade_lit other than once"
        );
        assert_eq!(
            assembled
                .matches("@group(0) @binding(0) var<uniform> camera")
                .count(),
            1,
            "{name} assembly declares the camera binding other than once"
        );
    }
}
