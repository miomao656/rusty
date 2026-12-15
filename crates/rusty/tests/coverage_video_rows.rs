//! The `video.shadows` / `video.msaa` lane: the runtime shadow toggle
//! (`Renderer::shadows_enabled` → the camera block's `shadows_on` flag →
//! `shadow_attenuation` in the shared lighting chunk) and startup MSAA
//! (`Engine::new_with_msaa` / `Gpu::new_with_msaa`, 1/2/4 supported, any
//! other count falling back to 4).
//!
//! Scene/readback patterns follow `coverage_custom_shader_lit.rs` (the
//! receiver-slab-plus-caster shadow scene) and `coverage_render.rs`
//! (the offscreen renderer + BGRA readback + software-rasterizer
//! pass-through tolerance).

use rusty::asset::texture::TexId;
use rusty::engine::Engine;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{
    Camera, Gpu, effective_msaa_samples, software_rasterizer, supported_msaa_samples,
};
use rusty::render::custom_shader::PRELUDE;
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::renderer::{CameraUniform, Draw, Material, PointLightGpu, Renderer, SceneView};
use rusty::settings::{SettingValue, Settings};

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

/// Post chain isolated, so a frame difference is the toggle's doing and
/// nothing downstream re-quantises it.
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

fn render(renderer: &mut Renderer, view: &SceneView) -> Vec<u8> {
    let target = renderer.offscreen_view();
    renderer.render(view, Some(&target));
    renderer.readback_offscreen().expect("offscreen target")
}

fn add_box(renderer: &mut Renderer, half: Vec3) -> u32 {
    let mut builder = MeshBuilder::new();
    builder.box_at(Vec3::ZERO, half);
    let mesh = GpuMesh::new(&renderer.gpu.device, &builder);
    renderer.add_mesh(mesh)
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

/// The shadow scene (after `coverage_custom_shader_lit::receiver_scene`):
/// a large receiver slab, one caster above it in `shadow_draws` only,
/// a steep sun, one modest point light (strong lights saturate the
/// receiver to white and hide the shadow).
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

fn brightness(bytes: &[u8]) -> u64 {
    bytes.iter().map(|b| *b as u64).sum()
}

fn is_software_rasterizer(renderer: &Renderer) -> bool {
    software_rasterizer(&renderer.gpu.adapter.get_info().name)
}

/// The sanctioned software-rasterizer pass-through tolerance from
/// `coverage_render.rs`: on hardware the equality legs below are
/// byte-exact; on lavapipe the float copy path may drift by a few LSBs.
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
    assert!(
        max_delta <= 8 && mean_delta <= 2.0,
        "{what}: software-rasterizer drift max {max_delta}, mean {mean_delta:.4}"
    );
}

/// Shadows on: the caster darkens its quadrant of the receiver. Shadows
/// off (same view, caster still listed): the frame is the no-caster
/// frame — the toggle removes the whole shadow contribution. Back on:
/// the first frame again, byte for byte.
#[test]
fn shadows_on_darkens_and_off_removes_shadow() {
    let (w, h) = (160u32, 120u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    assert!(
        renderer.shadows_enabled,
        "shadows must default to on (the pre-toggle frame)"
    );
    let software = is_software_rasterizer(&renderer);
    let subject = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([0.75, 0.55, 0.3, 1.0])
            .rough(0.35)
            .metal(0.6)
            .glow(0.4),
    );
    let mut view = receiver_scene(&mut renderer, w, h, subject);
    let quadrant = |frame: &[u8]| rect_mean(frame, w, w / 4, w / 2, h / 2, 3 * h / 4);

    // On, with caster: the shadowed quadrant is dark.
    let on_cast = render(&mut renderer, &view);
    assert!(brightness(&on_cast) > 0, "the frame is entirely black");

    // On, no caster: that quadrant is brighter — the caster really casts.
    let casters = std::mem::take(&mut view.shadow_draws);
    let on_plain = render(&mut renderer, &view);
    view.shadow_draws = casters;
    assert!(
        quadrant(&on_cast) < quadrant(&on_plain) - 2.0,
        "shadow caster did not darken the quadrant: cast {} vs plain {}",
        quadrant(&on_cast),
        quadrant(&on_plain)
    );

    // Off, caster still listed: identical to the no-caster frame, and
    // brighter than the shadowed frame in that quadrant.
    renderer.shadows_enabled = false;
    let off_cast = render(&mut renderer, &view);
    assert_pass_through(
        &on_plain,
        &off_cast,
        software,
        "shadows-off with caster differs from the no-caster frame",
    );
    assert!(
        quadrant(&off_cast) > quadrant(&on_cast) + 2.0,
        "shadows-off did not brighten the shadowed quadrant: off {} vs on {}",
        quadrant(&off_cast),
        quadrant(&on_cast)
    );
    eprintln!(
        "shadow quadrant means: on+cast {:.2}, on+plain {:.2}, off+cast {:.2} \
         (off vs plain diff: mean {:.6})",
        quadrant(&on_cast),
        quadrant(&on_plain),
        quadrant(&off_cast),
        diff_stats(&on_plain, &off_cast).3
    );

    // Back on: the original shadowed frame, byte for byte (same GPU op
    // sequence as the first render, so exact even on a software
    // rasterizer).
    renderer.shadows_enabled = true;
    let back_on = render(&mut renderer, &view);
    assert_eq!(
        on_cast, back_on,
        "re-enabling shadows did not restore the first frame"
    );
}

/// A custom shader lighting through `shade_lit` (the shared chunk)
/// inherits the toggle: off removes its shadow too.
#[test]
fn custom_lit_shader_respects_the_shadow_toggle() {
    const BODY: &str = r#"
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
    let (w, h) = (160u32, 120u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let software = is_software_rasterizer(&renderer);
    let handle = renderer
        .register_custom_shader("shadow_toggle_lit", &format!("{PRELUDE}\n{BODY}"))
        .unwrap_or_else(|e| panic!("register custom lit shader: {e}"));
    let subject = renderer.add_material(
        Material::new(TexId::Flat)
            .tinted([0.75, 0.55, 0.3, 1.0])
            .rough(0.35)
            .metal(0.6)
            .glow(0.4)
            .custom_shader(handle),
    );
    let mut view = receiver_scene(&mut renderer, w, h, subject);
    let quadrant = |frame: &[u8]| rect_mean(frame, w, w / 4, w / 2, h / 2, 3 * h / 4);

    let on_cast = render(&mut renderer, &view);
    let casters = std::mem::take(&mut view.shadow_draws);
    let on_plain = render(&mut renderer, &view);
    view.shadow_draws = casters;
    assert!(
        quadrant(&on_cast) < quadrant(&on_plain) - 2.0,
        "custom lit path casts no shadow to toggle: cast {} vs plain {}",
        quadrant(&on_cast),
        quadrant(&on_plain)
    );

    renderer.shadows_enabled = false;
    let off_cast = render(&mut renderer, &view);
    assert_pass_through(
        &on_plain,
        &off_cast,
        software,
        "custom lit shadows-off frame differs from its no-caster frame",
    );
    assert!(
        quadrant(&off_cast) > quadrant(&on_cast) + 2.0,
        "custom lit shader ignored the shadow toggle: off {} vs on {}",
        quadrant(&off_cast),
        quadrant(&on_cast)
    );
    eprintln!(
        "custom-lit shadow quadrant means: on+cast {:.2}, on+plain {:.2}, off+cast {:.2}",
        quadrant(&on_cast),
        quadrant(&on_plain),
        quadrant(&off_cast)
    );
}

/// The toggle lives in the camera block's former pad slot: the block
/// stays 336 B, every field keeps its offset, and the WGSL mirror
/// carries the same name/shape (pinned by reading the chunk).
#[test]
fn shadow_toggle_does_not_touch_the_camera_layout() {
    assert_eq!(std::mem::size_of::<CameraUniform>(), 336);
    assert_eq!(std::mem::offset_of!(CameraUniform, light_count), 256);
    assert_eq!(std::mem::offset_of!(CameraUniform, shadows_on), 260);
    assert_eq!(std::mem::offset_of!(CameraUniform, pad3b), 264);
    assert_eq!(std::mem::offset_of!(CameraUniform, pad3c), 268);
    assert_eq!(std::mem::offset_of!(CameraUniform, prev_view_proj), 272);

    // The flag byte sits where the WGSL reads it.
    let uniform = CameraUniform {
        view_proj: [0.0; 16],
        view: [0.0; 16],
        inv_view_proj: [0.0; 16],
        camera_pos: [0.0; 4],
        sun_dir: [0.0; 4],
        fog: [0.0; 4],
        time_res: [0.0; 4],
        light_count: 7,
        shadows_on: 1,
        pad3b: 0,
        pad3c: 0,
        prev_view_proj: [0.0; 16],
    };
    let bytes = unsafe {
        std::slice::from_raw_parts(
            &uniform as *const CameraUniform as *const u8,
            std::mem::size_of::<CameraUniform>(),
        )
    };
    assert_eq!(u32::from_le_bytes(bytes[256..260].try_into().unwrap()), 7);
    assert_eq!(u32::from_le_bytes(bytes[260..264].try_into().unwrap()), 1);

    // The WGSL mirror: renamed field, early-out in the one attenuation fn.
    let wgsl = include_str!("../src/render/shaders/scene_lighting.wgsl");
    assert!(
        wgsl.contains("shadows_on : u32"),
        "scene_lighting.wgsl lost the shadows_on field"
    );
    assert!(
        wgsl.contains("camera.shadows_on == 0u"),
        "scene_lighting.wgsl lost the shadows-off early-out"
    );
    assert!(
        !wgsl.contains("pad3 : u32"),
        "the former pad3 slot must stay renamed, not duplicated"
    );
}

/// One cube frame through an engine built at the given sample count
/// (`None` = `Engine::new`). Returns the BGRA frame and the sample
/// counts both GPU mirrors report.
fn render_cube_msaa(msaa: Option<u32>, w: u32, h: u32) -> (Vec<u8>, u32, u32) {
    let _gpu = gpu_lock();
    let step = 1.0 / 60.0;
    let mut engine = match msaa {
        Some(samples) => Engine::new_with_msaa(None, None, w, h, step, 1, samples),
        None => Engine::new(None, None, w, h, step, 1),
    };
    let samples = (engine.gpu.msaa_samples, engine.renderer.gpu.msaa_samples);

    let mut builder = MeshBuilder::new();
    builder.cube(Vec3::ZERO, Vec3::new(16.0, 16.0, 16.0));
    let mesh = GpuMesh::new(&engine.renderer.gpu.device, &builder);
    let mesh = engine.renderer.add_mesh(mesh);
    let material = engine.renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([1.0, 0.6, 0.2, 1.0])
            .rough(0.4),
    );
    let mut view = view_at(Vec3::new(60.0, 0.0, 0.0), w, h);
    // Rotated, so the silhouette edges cut pixels diagonally: an
    // axis-aligned cube's edges can land exactly on pixel boundaries,
    // where 1x and 4x coverage agree everywhere and AA has nothing to
    // show (measured: byte-identical frames).
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::rotation_yaw_pitch_roll(0.6, 0.35, 0.2),
    });
    view.lights.push(PointLightGpu {
        position: Vec3::new(30.0, 20.0, 30.0),
        radius: 200.0,
        color: [1.0, 0.8, 0.5],
        intensity: 2.0,
    });
    engine.render_view(view);
    let frame = engine.read_pixels().expect("offscreen readback");
    (frame, samples.0, samples.1)
}

/// MSAA 1/2/4 all render end-to-end (the 1-sample path renders directly
/// into the single-sample targets — no resolve). 4 matches
/// `Engine::new` byte for byte (the default path is untouched); 1 and 2
/// differ from 4 only at the cube's edges: a modest number of pixels,
/// a small mean shift.
#[test]
fn msaa_1_2_4_render() {
    let (w, h) = (96u32, 64u32);
    let (f1, g1, r1) = render_cube_msaa(Some(1), w, h);
    let (f2, g2, r2) = render_cube_msaa(Some(2), w, h);
    let (f4, g4, r4) = render_cube_msaa(Some(4), w, h);
    let (fnew, gnew, rnew) = render_cube_msaa(None, w, h);
    assert_eq!((g1, r1), (1, 1), "1x did not reach both gpu mirrors");
    assert_eq!((g4, r4), (4, 4), "4x did not reach both gpu mirrors");
    assert_eq!((gnew, rnew), (4, 4), "Engine::new no longer defaults to 4x");
    for frame in [&f1, &f2, &f4] {
        assert_eq!(frame.len(), (w * h * 4) as usize);
        assert!(brightness(frame) > 0, "an msaa frame is entirely black");
    }
    assert_eq!(f4, fnew, "new_with_msaa(4) differs from Engine::new");

    // 2x is capability-relative: the WebGPU spec guarantees only 1x/4x,
    // so an adapter without adapter-specific 2x format support (or
    // without TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES to unlock it)
    // degrades the 2x request to 4 — asserted to be exactly the 4x
    // frame. Where 2x is honoured (both mirrors report 2), the
    // edge-only difference below is asserted like the 1x leg.
    let two_x = ["1x", "2x"]
        .into_iter()
        .zip([&f1, &f2])
        .filter(|(name, _)| *name == "1x" || (g2, r2) == (2, 2));
    if (g2, r2) != (2, 2) {
        assert_eq!(
            (g2, r2),
            (4, 4),
            "2x request neither honoured nor degraded to 4"
        );
        assert_eq!(f2, fnew, "degraded 2x frame differs from Engine::new");
        eprintln!("msaa 2x unsupported on this adapter — degrade-to-4 leg asserted");
    }
    for (name, frame) in two_x {
        let (bytes, pixels, max, mean) = diff_stats(frame, &f4);
        eprintln!(
            "msaa {name} vs 4x: {bytes} differing bytes, {pixels} differing pixels \
             (of {}), max byte diff {max}, mean abs diff {mean:.6}",
            w * h
        );
        assert!(
            pixels > 0,
            "{name} frame identical to 4x — AA changed nothing"
        );
        assert!(
            pixels < (w * h / 8) as usize,
            "{name} differs from 4x on {pixels} pixels — more than edges"
        );
        assert!(
            mean < 4.0,
            "{name} mean abs diff {mean} vs 4x — more than an AA delta"
        );
    }
}

/// Unsupported counts (0, 3, 8 — 8x deliberately not attempted) fall
/// back to 4 everywhere, and the fallback engine's frame is the
/// `Engine::new` frame.
#[test]
fn invalid_msaa_falls_back_to_4() {
    let (w, h) = (96u32, 64u32);
    for samples in [0u32, 3] {
        let _gpu = gpu_lock();
        let e = Engine::new_with_msaa(None, None, w, h, 1.0 / 60.0, 1, samples);
        assert_eq!(
            (e.gpu.msaa_samples, e.renderer.gpu.msaa_samples),
            (4, 4),
            "msaa {samples} did not fall back to 4"
        );
    }
    let (f8, g8, r8) = render_cube_msaa(Some(8), w, h);
    assert_eq!((g8, r8), (4, 4), "8x was attempted instead of falling back");
    let (fnew, _, _) = render_cube_msaa(None, w, h);
    assert_eq!(f8, fnew, "8x-fallback frame differs from Engine::new");
}

/// The validation contract, pure: 1/2/4 pass through, everything else
/// is 4.
#[test]
fn supported_msaa_samples_contract() {
    for samples in [1u32, 2, 4] {
        assert_eq!(supported_msaa_samples(samples), samples);
    }
    for samples in [0u32, 3, 5, 6, 8, 16, u32::MAX] {
        assert_eq!(
            supported_msaa_samples(samples),
            4,
            "{samples} must fall back"
        );
    }
}

/// `Gpu::new` keeps the historical 4; `new_with_msaa` threads the count
/// (and applies the same fallback for direct callers). 2x is
/// capability-relative: an adapter that cannot build 2x attachments must
/// report 4 (the CI lavapipe fallback), so the expectation comes from
/// `effective_msaa_samples` on the probe's own adapter/features rather
/// than a hard-coded 2 — a hard-coded 2 is exactly what failed CI on
/// Linux while passing on Metal.
#[test]
fn gpu_new_with_msaa_threads_and_falls_back() {
    let _gpu = gpu_lock();
    let probe = Gpu::new(None, None, 16, 16);
    let expected_2 = effective_msaa_samples(&probe.adapter, probe.device.features(), 2);
    assert!(
        expected_2 == 2 || expected_2 == 4,
        "2x resolves to 2 or degrades to 4, got {expected_2}"
    );
    assert_eq!(Gpu::new(None, None, 16, 16).msaa_samples, 4);
    assert_eq!(Gpu::new_with_msaa(None, None, 16, 16, 1).msaa_samples, 1);
    assert_eq!(
        Gpu::new_with_msaa(None, None, 16, 16, 2).msaa_samples,
        expected_2
    );
    assert_eq!(Gpu::new_with_msaa(None, None, 16, 16, 8).msaa_samples, 4);
}

/// `video.shadows` is live through `apply_video_settings`; `video.msaa`
/// never moves the sample count at runtime (startup-only), on either a
/// default or a 1x engine.
#[test]
fn apply_video_settings_wires_shadows_not_msaa() {
    let _gpu = gpu_lock();
    let mut e = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    assert!(e.renderer.shadows_enabled, "shadows default off");

    let mut settings = Settings::default();
    assert!(
        settings
            .registry
            .set("video.shadows", SettingValue::Bool(false))
    );
    e.apply_video_settings(&settings);
    assert!(
        !e.renderer.shadows_enabled,
        "video.shadows=false did not reach the renderer"
    );

    assert!(
        settings
            .registry
            .set("video.shadows", SettingValue::Bool(true))
    );
    e.apply_video_settings(&settings);
    assert!(
        e.renderer.shadows_enabled,
        "video.shadows=true did not reach the renderer"
    );

    // The msaa row (here: off = 1) must not touch the running engine.
    assert!(settings.registry.set("video.msaa", SettingValue::Choice(0)));
    assert_eq!(settings.video().expect("video page").msaa, 1);
    e.apply_video_settings(&settings);
    assert_eq!(e.gpu.msaa_samples, 4, "the msaa row moved the gpu mirror");
    assert_eq!(
        e.renderer.gpu.msaa_samples, 4,
        "the msaa row moved the renderer's gpu"
    );

    // Same on a 1x engine: asking for 4x in the menu changes nothing
    // until the next launch; the shadow row still applies live. (The
    // lock above is still held — the second engine is created under it.)
    let mut e1 = Engine::new_with_msaa(None, None, 64, 48, 1.0 / 60.0, 1, 1);
    let mut want4 = Settings::default();
    assert!(want4.registry.set("video.msaa", SettingValue::Choice(2)));
    assert!(
        want4
            .registry
            .set("video.shadows", SettingValue::Bool(false))
    );
    e1.apply_video_settings(&want4);
    assert_eq!(
        (e1.gpu.msaa_samples, e1.renderer.gpu.msaa_samples),
        (1, 1),
        "the msaa row changed a running 1x engine"
    );
    assert!(
        !e1.renderer.shadows_enabled,
        "video.shadows=false did not reach the 1x engine's renderer"
    );
}
