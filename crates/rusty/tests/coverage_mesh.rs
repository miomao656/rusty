//! Integration coverage for the mesh-shader draw path
//! (`render::meshpass` + `Renderer::mesh_enabled`): the gate flip's honesty
//! (implemented, active ⇔ the adapter supports it), the pixel equivalence
//! against the raster path on an adapter that answers the feature, the
//! flag-off identity (the report stays the empty default, frames stay
//! deterministic), and the poor-caps degrade.
//!
//! A software rasterizer (lavapipe/swiftshader — the shared
//! `rusty::render::backend::software_rasterizer` detection) skips the two
//! rendering tests with a log: the engine guard degrades the mesh path to
//! raster there, and lavapipe's LLVM codegen has crashed the process on this
//! pipeline (CI run 49291790666). The gate-honesty and poor-caps tests run
//! everywhere — they never build a pipeline.
//!
//! Same ground rules as the other coverage files: the public API only, a
//! real wgpu device behind the crate's serialisation lock.

use rusty::asset::texture::TexId;
use rusty::engine::{Capabilities, Engine};
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{Camera, software_rasterizer};
use rusty::render::custom_shader::PRELUDE;
use rusty::render::features::{Feature, FeatureGate};
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::meshpass::MeshReport;
use rusty::render::renderer::{Draw, Material, SceneView};

/// Serialise GPU device creation across this test binary — the same reason
/// `coverage_offscreen.rs` keeps its own.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn engine() -> Engine {
    let _gpu = gpu_lock();
    Engine::new(None, None, 64, 48, 1.0 / 60.0, 1)
}

fn box_mesh(e: &mut Engine, center: Vec3, half: Vec3) -> u32 {
    let mut mb = MeshBuilder::new();
    mb.box_at(center, half);
    e.renderer
        .add_mesh(GpuMesh::new(&e.renderer.gpu.device, &mb))
}

/// Two boxes, two materials: two draws, so the equivalence test proves the
/// per-draw task dispatch (not one lucky draw).
fn two_box_scene(e: &mut Engine) -> SceneView {
    let a = box_mesh(e, Vec3::new(-6.0, 0.0, 6.0), Vec3::ONE * 5.0);
    let b = box_mesh(e, Vec3::new(6.0, 2.0, 6.0), Vec3::ONE * 4.0);
    let ma = e
        .renderer
        .add_material(Material::new(TexId::Rock).tinted([0.8, 0.7, 0.6, 1.0]));
    let mb = e
        .renderer
        .add_material(Material::new(TexId::Sand).tinted([0.5, 0.6, 0.8, 1.0]));
    SceneView {
        // Eye at (0, -40, 12) looking along +Y, pitched slightly down at
        // the boxes at z = 6: the geometry is on screen, so the pixel
        // comparison is not a sky-only comparison (the earlier camera
        // looked along +X from x = 40, away from both boxes — a vacuous
        // match).
        camera: Camera::new(
            Vec3::new(0.0, -40.0, 12.0),
            std::f32::consts::FRAC_PI_2,
            -0.15,
            64.0 / 48.0,
        ),
        sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
        fog_color: [0.42, 0.46, 0.52],
        fog_density: 0.00011,
        draws: vec![
            Draw {
                mesh: a,
                material: ma,
                model: Mat4::IDENTITY,
            },
            Draw {
                mesh: b,
                material: mb,
                model: Mat4::IDENTITY,
            },
        ],
        shadow_draws: Vec::new(),
        lights: Vec::new(),
        time: 0.0,
    }
}

/// Render one frame through the engine's offscreen path and read it back.
fn frame(e: &mut Engine, view: &SceneView) -> Vec<u8> {
    e.renderer.ensure_offscreen();
    let target = e.renderer.offscreen_view();
    e.renderer.render(view, Some(&target));
    e.read_pixels().expect("offscreen target exists")
}

#[test]
fn mesh_draws_pixel_identical_to_raster() {
    // The acceptance test: the same scene through the mesh path and through
    // the raster path must be pixel-identical (tolerance 0) where the
    // adapter answers the feature. the Metal adapter answers
    // `mesh_shaders=true`, so the path runs here — the report is the proof
    // it ran (two draws routed as two tasks), and the pixels are the proof
    // it ran *correctly*: a mesh path that silently did nothing would leave
    // the target cleared and could not match the raster frame. Where the
    // adapter is a software rasterizer the test skips with a log (below);
    // where a *hardware* adapter does not answer the feature, the flag
    // degrades to raster: the frames still match, and the report stays the
    // empty default.
    let mut e = engine();
    let adapter = e.renderer.gpu.adapter.get_info().name.clone();
    let software = software_rasterizer(&adapter);
    if software {
        eprintln!(
            "skip: software rasterizer ({adapter}) — the engine guard \
             degrades the mesh path to raster; this equivalence test needs a \
             hardware adapter that answers the feature"
        );
        return;
    }
    let view = two_box_scene(&mut e);
    // The skip above guarantees a hardware adapter, so this is the
    // "caps && !software" condition: the ran=true assertions fire exactly
    // where the mesh path must run.
    let supported = e.caps.mesh_shaded() && !software;

    // Flag off: the raster baseline.
    e.renderer.mesh_enabled = false;
    let off = frame(&mut e, &view);
    assert_eq!(e.renderer.mesh_report, MeshReport::default());

    // Flag on: the mesh path where supported, the raster path elsewhere.
    e.renderer.mesh_enabled = true;
    let on = frame(&mut e, &view);
    assert_eq!(off.len(), on.len(), "same target size both ways");
    assert_eq!(
        off, on,
        "mesh draws must be pixel-identical to raster draws"
    );
    if supported {
        assert!(
            e.renderer.mesh_report.ran,
            "the mesh path must actually run on a capable adapter"
        );
        assert_eq!(e.renderer.mesh_report.draws_routed, 2);
        assert_eq!(e.renderer.mesh_report.task_workgroups, 2);
        assert_eq!(e.renderer.mesh_report.draws_fallback, 0);
        eprintln!(
            "evidence: mesh path ran — {} draws routed as {} task workgroups, \
             pixel-identical to raster (tolerance 0)",
            e.renderer.mesh_report.draws_routed, e.renderer.mesh_report.task_workgroups
        );
    } else {
        // The degrade: unsupported adapter, flag on — the frame is the
        // raster frame and the report never claims the path ran.
        assert!(!e.renderer.mesh_report.ran);
        assert_eq!(e.renderer.mesh_report, MeshReport::default());
        eprintln!("evidence: adapter lacks mesh shaders — flag degraded to raster");
    }
}

#[test]
fn mesh_gate_caps_relative() {
    // The gate flip's honesty on a real device: the renderer ships the mesh
    // path (implemented), so the gate reports it active exactly where the
    // adapter supports it — and the override moves the user's choice without
    // ever claiming it runs.
    let mut e = engine();
    assert!(Feature::MeshShaders.implemented());
    assert_eq!(e.feature_active(Feature::MeshShaders), e.caps.mesh_shaded());
    e.set_feature(Feature::MeshShaders, false);
    assert!(!e.feature_active(Feature::MeshShaders));
    e.set_feature(Feature::MeshShaders, true);
    assert_eq!(e.feature_active(Feature::MeshShaders), e.caps.mesh_shaded());
}

#[test]
fn mesh_off_is_byte_identical() {
    // The flag-off identity: with the knob off the report stays the empty
    // default (the mesh path never touches the frame), consecutive renders
    // are byte-identical (the raster path is deterministic and untouched),
    // and the flag-off frame equals the flag-on frame (the equivalence holds
    // from both sides). The pre-change baseline comparison itself is the
    // binary-level cmp control (cube/wide BMPs, `verify.sh`) — the knob is
    // off by default there, so those binaries run the untouched raster path.
    let mut e = engine();
    let adapter = e.renderer.gpu.adapter.get_info().name.clone();
    if software_rasterizer(&adapter) {
        eprintln!("skip: software rasterizer ({adapter}) — see the equivalence test");
        return;
    }
    let view = two_box_scene(&mut e);
    let supported = e.caps.mesh_shaded();

    e.renderer.mesh_enabled = false;
    let first = frame(&mut e, &view);
    assert_eq!(e.renderer.mesh_report, MeshReport::default());
    let second = frame(&mut e, &view);
    assert_eq!(first, second, "flag-off renders must be byte-identical");
    assert_ne!(first, vec![0u8; first.len()], "the frame must not be blank");

    e.renderer.mesh_enabled = true;
    let third = frame(&mut e, &view);
    assert_eq!(
        first, third,
        "flag-off and flag-on frames must match where the path runs"
    );
    if !supported {
        assert_eq!(e.renderer.mesh_report, MeshReport::default());
    }
}

#[test]
fn mesh_poor_caps_inactive() {
    // The synthetic poor-caps case (no GPU): mesh shaders ship, so they are
    // implemented, but a machine without the adapter feature keeps them
    // inactive — and forcing them on moves the user's choice without ever
    // claiming they run.
    let poor = Capabilities {
        mesh_shaders: false,
        compute: true,
        shader_int64: false,
        ..Default::default()
    };
    let gate = FeatureGate::new(poor.clone());
    assert!(Feature::MeshShaders.implemented());
    assert!(!gate.supported(Feature::MeshShaders));
    assert!(!gate.active(Feature::MeshShaders));
    let mut forced = FeatureGate::new(poor);
    forced.set(Feature::MeshShaders, true);
    assert!(forced.wants_but_unsupported(Feature::MeshShaders));
    assert!(!forced.active(Feature::MeshShaders));
    // The software-rasterizer fold: a software adapter advertising the
    // feature claims nothing (the engine's degrade rule — the mesh guard
    // and the caps fold share one detection).
    let soft = Capabilities {
        mesh_shaders: true,
        software_rasterizer: true,
        compute: true,
        shader_int64: false,
        ..Default::default()
    };
    let gate = FeatureGate::new(soft);
    assert!(!gate.supported(Feature::MeshShaders));
    assert!(!gate.active(Feature::MeshShaders));
    // The rich case: supported and implemented ⇒ active.
    let rich = Capabilities {
        mesh_shaders: true,
        compute: true,
        shader_int64: true,
        ..Default::default()
    };
    let gate = FeatureGate::new(rich);
    assert!(gate.active(Feature::MeshShaders));
}

/// The unlit custom-shader body the mesh-path tests use: `std_vertex` in,
/// the material tint modulated by the per-vertex colour out,
/// `motion_vector` for the velocity target.
const CUSTOM_UNLIT_BODY: &str = r#"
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

/// The wind opt-in variant: the raster custom pipeline sways through
/// `std_vertex_wind`; the mesh stage mirrors only the non-wind vertex math,
/// so this material must stay on the raster path when the mesh path is armed.
const CUSTOM_WIND_BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex_wind(inst, input);
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  var out: FragmentOutput;
  out.color = vec4<f32>(material.tint.rgb * input.color.rgb, 1.0);
  out.velocity = motion_vector(input.world);
  return out;
}
"#;

/// Two boxes, one material, with a camera that actually sees them (see
/// `two_box_scene`'s camera comment): the mesh-path tests use this so a
/// frame comparison covers geometry, not just the sky.
fn visible_two_box_view(e: &mut Engine, material: u32) -> SceneView {
    let a = box_mesh(e, Vec3::new(-8.0, 0.0, 6.0), Vec3::ONE * 5.0);
    let b = box_mesh(e, Vec3::new(8.0, 0.0, 6.0), Vec3::ONE * 4.0);
    SceneView {
        camera: Camera::new(
            Vec3::new(0.0, -40.0, 12.0),
            std::f32::consts::FRAC_PI_2,
            -0.15,
            64.0 / 48.0,
        ),
        sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
        fog_color: [0.42, 0.46, 0.52],
        fog_density: 0.00011,
        draws: vec![
            Draw {
                mesh: a,
                material,
                model: Mat4::IDENTITY,
            },
            Draw {
                mesh: b,
                material,
                model: Mat4::IDENTITY,
            },
        ],
        shadow_draws: Vec::new(),
        lights: Vec::new(),
        time: 0.0,
    }
}

/// An opaque custom-shader draw rides the mesh-shader path when it is armed
/// and unblocked: the frame is pixel-identical to the raster custom frame,
/// the report says two draws were routed as two task workgroups, and a
/// sky-only control proves the comparison covers the boxes themselves.
#[test]
fn custom_opaque_draws_route_through_the_mesh_path() {
    let mut e = engine();
    let adapter = e.renderer.gpu.adapter.get_info().name.clone();
    if software_rasterizer(&adapter) {
        eprintln!(
            "skip: software rasterizer ({adapter}) — the engine guard \
             degrades the mesh path to raster; this custom equivalence test \
             needs a hardware adapter that answers the feature"
        );
        return;
    }
    let supported = e.caps.mesh_shaded();
    let handle = e
        .renderer
        .register_custom_shader(
            "mesh_custom_unlit",
            &format!("{PRELUDE}\n{CUSTOM_UNLIT_BODY}"),
        )
        .expect("register custom shader");
    let material = e.renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.9, 0.25, 0.75, 1.0])
            .custom_shader(handle),
    );
    assert!(
        e.renderer.custom_shaders[handle as usize]
            .pipeline_mesh
            .is_some()
            == supported,
        "the mesh variant must exist exactly where the mesh path was built"
    );
    let view = visible_two_box_view(&mut e, material);
    let mut sky_only = visible_two_box_view(&mut e, material);
    sky_only.draws.clear();

    e.renderer.mesh_enabled = false;
    let sky = frame(&mut e, &sky_only);
    let off = frame(&mut e, &view);
    assert_eq!(
        e.renderer.mesh_report,
        MeshReport::default(),
        "mesh-off custom frame touched the mesh report"
    );
    assert_ne!(
        off, sky,
        "the boxes are off-screen: the mesh/raster comparison would be vacuous"
    );

    e.renderer.mesh_enabled = true;
    let on = frame(&mut e, &view);
    assert_eq!(
        on, off,
        "custom-shader mesh frame must be pixel-identical to the raster custom frame"
    );
    if supported {
        assert!(e.renderer.mesh_report.ran, "the custom draw did not route");
        assert_eq!(e.renderer.mesh_report.draws_routed, 2);
        assert_eq!(e.renderer.mesh_report.draws_fallback, 0);
        assert_eq!(e.renderer.mesh_report.task_workgroups, 2);
        eprintln!(
            "evidence: custom-shader mesh path ran — {} draws routed as {} \
             task workgroups, pixel-identical to the raster custom frame",
            e.renderer.mesh_report.draws_routed, e.renderer.mesh_report.task_workgroups
        );
    } else {
        assert!(!e.renderer.mesh_report.ran);
        assert_eq!(e.renderer.mesh_report, MeshReport::default());
    }
}

/// A wind-flagged custom material and a transparent custom material stay on
/// the raster path when the mesh path is armed: the mesh stage mirrors only
/// the non-wind math and never carries transparent draws. The frames match
/// mesh-off, the report counts them as fallbacks, and a sway/opacity control
/// proves each fallback is not vacuous.
#[test]
fn custom_wind_and_transparent_draws_stay_raster_when_mesh_armed() {
    let mut e = engine();
    let adapter = e.renderer.gpu.adapter.get_info().name.clone();
    if software_rasterizer(&adapter) {
        eprintln!(
            "skip: software rasterizer ({adapter}) — the engine guard \
             degrades the mesh path to raster; this fallback test needs a \
             hardware adapter that answers the feature"
        );
        return;
    }
    let supported = e.caps.mesh_shaded();
    let unlit = e
        .renderer
        .register_custom_shader(
            "mesh_custom_fallback_unlit",
            &format!("{PRELUDE}\n{CUSTOM_UNLIT_BODY}"),
        )
        .expect("register unlit custom shader");
    let wind = e
        .renderer
        .register_custom_shader(
            "mesh_custom_fallback_wind",
            &format!("{PRELUDE}\n{CUSTOM_WIND_BODY}"),
        )
        .expect("register wind custom shader");

    // Wind-flagged opaque custom draw: stays raster.
    let wind_mat = e.renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.8, 0.65, 0.3, 1.0])
            .wind(8.0, 1.5)
            .custom_shader(wind),
    );
    let calm_mat = e.renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.8, 0.65, 0.3, 1.0])
            .custom_shader(unlit),
    );
    let mut wind_view = visible_two_box_view(&mut e, wind_mat);
    wind_view.time = 0.9;
    let mut calm_view = visible_two_box_view(&mut e, calm_mat);
    calm_view.time = 0.9;
    e.renderer.mesh_enabled = false;
    let calm = frame(&mut e, &calm_view);
    let off = frame(&mut e, &wind_view);
    assert_ne!(
        off, calm,
        "the wind sway is not visible — the fallback check would be vacuous"
    );
    e.renderer.mesh_enabled = true;
    let on = frame(&mut e, &wind_view);
    assert_eq!(on, off, "wind custom draw changed pixels on the mesh path");
    if supported {
        assert_eq!(
            e.renderer.mesh_report.draws_fallback, 2,
            "wind custom draws were not counted as mesh fallbacks"
        );
        assert_eq!(e.renderer.mesh_report.draws_routed, 0);
        assert!(!e.renderer.mesh_report.ran);
    }

    // Transparent custom draw: joins the transparent pass, never the mesh
    // path (the mesh pipeline is the opaque pipeline).
    let trans_mat = e.renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.8, 0.5, 0.2, 0.5])
            .custom_shader(unlit),
    );
    let trans_view = visible_two_box_view(&mut e, trans_mat);
    e.renderer.mesh_enabled = false;
    let off = frame(&mut e, &trans_view);
    e.renderer.mesh_enabled = true;
    let on = frame(&mut e, &trans_view);
    assert_eq!(
        on, off,
        "transparent custom draw changed pixels on the mesh path"
    );
    if supported {
        assert_eq!(
            e.renderer.mesh_report.draws_fallback, 2,
            "transparent custom draws were not counted as mesh fallbacks"
        );
        assert_eq!(e.renderer.mesh_report.draws_routed, 0);
        assert!(!e.renderer.mesh_report.ran);
    }
}
