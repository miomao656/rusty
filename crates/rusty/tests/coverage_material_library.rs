//! Regression tests for the material-library wiring (plan §B6 part 2):
//! `MaterialDef` → runtime `Material` mapping, flat albedo, absolute
//! emissive colour, UV transform, `Blend` ⇒ transparent pass, texture
//! overrides resolved by asset name, library file load/save, and engine
//! registration.
//!
//! Pixel tests follow the `coverage_draw_model.rs` /
//! `coverage_transparency.rs` pattern: a fresh offscreen renderer per
//! frame with the post chain isolated, camera on +X looking down -X at a
//! box centred on the axis, and centre-region means (un-swizzled from the
//! BGRA readback) for channel-dominance assertions. A broken mapping
//! (tint dropped, absolute emissive ignored, UV transform unwired,
//! override unresolved) renders a neutral/wrong-colour frame and fails
//! the dominance checks.

use rusty::asset::server::AssetServer;
use rusty::asset::texture::{TexId, TextureData, albedo, normal};
use rusty::engine::Engine;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::material::{AlphaMode, MaterialDef, MaterialLibrary};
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

/// Eye on +X looking down -X (yaw PI, level pitch): a box centred on the
/// X axis projects to the screen centre, and its +X face centre sits at
/// uv (0, 0) (`box_at` maps face UVs from world coords at tile 128), so a
/// def's uv offset selects the texel the centre samples.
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

/// Mean RGBA over the rectangle of half-extents (`half_x`, `half_y`) around
/// the frame centre. The offscreen readback is BGRA on this adapter, so
/// bytes 0/2 are blue/red: un-swizzle here so callers reason in RGBA.
fn centre_mean(frame: &[u8], w: u32, h: u32, half_x: u32, half_y: u32) -> [f32; 4] {
    let (cx, cy) = (w as i32 / 2, h as i32 / 2);
    let mut sum = [0f64; 4];
    let mut n = 0f64;
    for y in cy - half_y as i32..=cy + half_y as i32 {
        for x in cx - half_x as i32..=cx + half_x as i32 {
            let idx = ((y as u32 * w + x as u32) * 4) as usize;
            sum[0] += frame[idx + 2] as f64;
            sum[1] += frame[idx + 1] as f64;
            sum[2] += frame[idx] as f64;
            sum[3] += frame[idx + 3] as f64;
            n += 1.0;
        }
    }
    [sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n].map(|v| v as f32)
}

/// One centred box drawn with `def`, registered through
/// `Renderer::add_material_def` against the caller's `assets` (which the
/// test pre-populates) on a fresh renderer.
fn frame_with(def: &MaterialDef, assets: &mut AssetServer) -> Vec<u8> {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let material = renderer
        .add_material_def(def, assets)
        .expect("def registers");
    let mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));
    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh,
        material,
        model: Mat4::IDENTITY,
    });
    render(&mut renderer, &view)
}

fn solid_texture(rgba: [u8; 4]) -> TextureData {
    TextureData {
        width: 2,
        height: 2,
        rgba: rgba.repeat(4),
        has_alpha: rgba[3] != 255,
        srgb: true,
    }
}

/// The `MaterialDef` → runtime `Material` mapping: defaults are the
/// identity legacy material on the flat slot; every field lands where
/// documented; out-of-range and non-finite values degrade instead of
/// propagating.
#[test]
fn def_to_material_maps_fields_and_sanitises() {
    // Defaults: MaterialDef::new maps to the identity material on Flat.
    let m = MaterialDef::new("plain").to_material();
    assert_eq!(m.albedo, TexId::Flat);
    assert_eq!(m.tint, [1.0, 1.0, 1.0, 1.0]);
    assert_eq!(m.roughness, 0.85);
    assert_eq!(m.metallic, 0.0);
    assert_eq!(m.emissive, 0.0);
    assert_eq!(m.emissive_rgb, Some([0.0, 0.0, 0.0]));
    assert_eq!(m.uv_scale, [1.0, 1.0]);
    assert_eq!(m.uv_offset, [0.0, 0.0]);
    assert!(!m.blend);
    assert!(m.overrides.is_none());
    assert!(!is_transparent(&m), "default def is opaque");

    // A fully-specified def lands field for field.
    let mut def = MaterialDef::new("brick");
    def.albedo = [0.2, 0.4, 0.6, 1.0];
    def.metallic = 0.7;
    def.roughness = 0.9;
    def.emissive = [1.0, 0.5, 0.1];
    def.emissive_strength = 2.5;
    def.uv_scale = [2.0, 3.0];
    def.uv_offset = [0.25, 0.75];
    let m = def.to_material();
    assert_eq!(
        m.tint,
        [0.2, 0.4, 0.6, 1.0],
        "albedo rides the tint verbatim"
    );
    assert_eq!(m.roughness, 0.9);
    assert_eq!(m.metallic, 0.7);
    assert_eq!(m.emissive, 2.5, "strength is the scalar emissive");
    assert_eq!(
        m.emissive_rgb,
        Some([1.0, 0.5, 0.1]),
        "emissive colour is absolute, not albedo-tinted"
    );
    assert_eq!(m.uv_scale, [2.0, 3.0]);
    assert_eq!(m.uv_offset, [0.25, 0.75]);
    assert_eq!(m.alpha, 1.0, "runtime alpha stays 1.0; tint[3] carries a");

    // Out-of-range scalars clamp like the builders do.
    let mut clamped = MaterialDef::new("clamp");
    clamped.roughness = 1.7;
    clamped.metallic = -0.5;
    clamped.emissive_strength = -2.0;
    let m = clamped.to_material();
    assert_eq!(m.roughness, 1.0);
    assert_eq!(m.metallic, 0.0);
    assert_eq!(m.emissive, 0.0, "negative strength floors at 0");

    // Non-finite channels degrade to identity/defaults, never propagate.
    let mut nan = MaterialDef::new("nan");
    nan.albedo = [f32::NAN, f32::INFINITY, 0.5, 1.0];
    nan.roughness = f32::NAN;
    nan.metallic = f32::INFINITY;
    nan.emissive = [f32::NAN, 1.0, f32::NEG_INFINITY];
    nan.emissive_strength = f32::NAN;
    nan.uv_scale = [f32::NAN, 2.0];
    nan.uv_offset = [f32::INFINITY, 0.5];
    let m = nan.to_material();
    assert_eq!(m.tint, [1.0, 1.0, 0.5, 1.0]);
    assert_eq!(m.roughness, 0.85);
    assert_eq!(m.metallic, 0.0);
    assert_eq!(m.emissive, 0.0);
    assert_eq!(m.emissive_rgb, Some([0.0, 1.0, 0.0]));
    assert_eq!(m.uv_scale, [1.0, 2.0]);
    assert_eq!(m.uv_offset, [0.0, 0.5]);

    // Alpha-mode truth table at albedo alpha 1.0: only Blend is
    // transparent (via the blend flag); Mask/Opaque stay opaque.
    for (mode, blend, transparent) in [
        (AlphaMode::Opaque, false, false),
        (AlphaMode::Mask, false, false),
        (AlphaMode::Blend, true, true),
    ] {
        let mut d = MaterialDef::new("mode");
        d.alpha_mode = mode;
        let m = d.to_material();
        assert_eq!(m.blend, blend, "{mode:?} blend flag");
        assert_eq!(is_transparent(&m), transparent, "{mode:?} transparency");
    }
    // Blend with a sub-1 albedo alpha is transparent either way; and a
    // sub-1 albedo alpha on an Opaque def also routes transparent via
    // tint[3] (the documented mapping: alpha rides the tint).
    let mut b = MaterialDef::new("blend-a");
    b.alpha_mode = AlphaMode::Blend;
    b.albedo = [1.0, 1.0, 1.0, 0.4];
    assert!(is_transparent(&b.to_material()));
    let mut o = MaterialDef::new("opaque-a");
    o.albedo = [1.0, 1.0, 1.0, 0.5];
    assert!(
        is_transparent(&o.to_material()),
        "sub-1 albedo alpha routes via tint[3] in any mode"
    );

    // The runtime builders the mapping is built from.
    let built = Material::new(TexId::Rock)
        .blended()
        .emissive_rgb([1.0, 2.0, 3.0])
        .uv_transform([2.0, 2.0], [0.5, 0.0]);
    assert!(built.blend);
    assert_eq!(built.emissive_rgb, Some([1.0, 2.0, 3.0]));
    assert_eq!(built.uv_scale, [2.0, 2.0]);
    assert_eq!(built.uv_offset, [0.5, 0.0]);
    assert!(is_transparent(&built), "blend flag alone is transparent");

    // Override hookup follows which texture names are set.
    let mut d = MaterialDef::new("tex");
    d.texture = Some("a.png".into());
    let o = d.to_material().overrides.unwrap();
    assert!(o.albedo && !o.normal, "albedo-only override");
    let mut d = MaterialDef::new("tex");
    d.normal_texture = Some("n.png".into());
    let o = d.to_material().overrides.unwrap();
    assert!(!o.albedo && o.normal, "normal-only override");
    let mut d = MaterialDef::new("tex");
    d.texture = Some("a.png".into());
    d.normal_texture = Some("n.png".into());
    let o = d.to_material().overrides.unwrap();
    assert!(o.albedo && o.normal, "both-slots override");
}

/// Library RON round-trips through a file; load errors name the path.
#[test]
fn material_library_ron_file_round_trips() {
    let dir = std::env::temp_dir().join(format!(
        "rusty-material-library-test-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("materials.ron");
    let path_str = path.to_str().expect("utf8 temp path");

    let mut lib = MaterialLibrary::new();
    lib.add(MaterialDef::new("plain"));
    let mut brick = MaterialDef::new("brick");
    brick.albedo = [0.9, 0.1, 0.1, 1.0];
    brick.texture = Some("brick.png".into());
    brick.uv_scale = [2.0, 2.0];
    brick.alpha_mode = AlphaMode::Blend;
    lib.add(brick);

    lib.save(path_str).expect("save library");
    let back = MaterialLibrary::load(path_str).expect("load library");
    assert_eq!(back.all(), lib.all(), "file round trip preserves every def");
    assert_eq!(back.to_ron(), lib.to_ron());

    // A missing file errors by name.
    let missing = dir.join("nope.ron");
    let missing_str = missing.to_str().expect("utf8 temp path");
    let err = MaterialLibrary::load(missing_str).unwrap_err();
    assert!(
        err.contains(missing_str),
        "missing-file error names the path: {err}"
    );

    // Malformed RON errors by name too.
    std::fs::write(&path, "not ron at all ((( ").expect("write junk");
    let err = MaterialLibrary::load(path_str).unwrap_err();
    assert!(
        err.contains(path_str),
        "malformed-file error names the path: {err}"
    );

    // The in-memory surface is unchanged.
    assert!(MaterialLibrary::from_ron("junk (((").is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A def's flat albedo renders its colour, and its absolute emissive
/// colour renders even on a near-black albedo (the legacy albedo-tinted
/// emissive term would stay grey there).
#[test]
fn material_def_albedo_and_emissive_render() {
    let (w, h) = (128u32, 96u32);

    let mut red = MaterialDef::new("red");
    red.albedo = [0.9, 0.1, 0.1, 1.0];
    red.roughness = 0.9;
    let mut assets = AssetServer::new();
    let frame = frame_with(&red, &mut assets);
    let c = centre_mean(&frame, w, h, 4, 3);
    assert!(
        c[0] > c[1] + 10.0 && c[0] > c[2] + 10.0,
        "red albedo def is not red-dominant: {c:?}"
    );

    let mut glow = MaterialDef::new("glow");
    glow.albedo = [0.05, 0.05, 0.05, 1.0];
    glow.emissive = [1.0, 0.0, 0.0];
    glow.emissive_strength = 3.0;
    glow.roughness = 0.9;
    let mut assets = AssetServer::new();
    let frame = frame_with(&glow, &mut assets);
    let c = centre_mean(&frame, w, h, 4, 3);
    assert!(
        c[0] > c[1] + 20.0 && c[0] > c[2] + 20.0,
        "absolute emissive def is not red-dominant: {c:?}"
    );
}

/// The absolute-emissive encoding is pixel-exact against the legacy glow
/// path on the flat white slot: a def with emissive white ×2 and a legacy
/// `Material::glow(2.0)` produce byte-identical frames (the `w` switch
/// picks `albedo.rgb` vs the absolute colour, which coincide at white).
#[test]
fn absolute_emissive_matches_legacy_glow_on_flat_white() {
    let (w, h) = (128u32, 96u32);

    let mut legacy_renderer = offscreen_renderer(w, h);
    isolated(&mut legacy_renderer);
    let legacy = legacy_renderer.add_material(Material::new(TexId::Flat).glow(2.0));
    let mesh = add_box(&mut legacy_renderer, Vec3::new(8.0, 8.0, 8.0));
    let mut view = view_for(&mut legacy_renderer, w, h);
    view.draws.push(Draw {
        mesh,
        material: legacy,
        model: Mat4::IDENTITY,
    });
    let legacy_frame = render(&mut legacy_renderer, &view);

    let mut def = MaterialDef::new("white-glow");
    def.emissive = [1.0, 1.0, 1.0];
    def.emissive_strength = 2.0;
    let mut assets = AssetServer::new();
    let def_frame = frame_with(&def, &mut assets);

    // Anti-vacuity: the glow really lit the face.
    let c = centre_mean(&legacy_frame, w, h, 4, 3);
    assert!(c[0] > 50.0, "legacy glow frame is unexpectedly dark: {c:?}");
    assert_eq!(
        legacy_frame, def_frame,
        "absolute white emissive != legacy albedo-tinted glow on flat white"
    );
}

/// A def texture override resolves by asset name and renders; unknown
/// names error naming the def and the texture.
#[test]
fn material_def_texture_override_renders() {
    let (w, h) = (128u32, 96u32);

    let mut assets = AssetServer::new();
    assets.add_bytes_texture("green", solid_texture([30, 230, 40, 255]));
    let mut def = MaterialDef::new("tex");
    def.texture = Some("green".into());
    def.roughness = 0.9;
    let frame = frame_with(&def, &mut assets);
    let c = centre_mean(&frame, w, h, 4, 3);
    assert!(
        c[1] > c[0] + 10.0 && c[1] > c[2] + 10.0,
        "texture override is not green-dominant: {c:?}"
    );

    // Missing albedo texture: the error names def and texture.
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let mut missing = MaterialDef::new("needs-tex");
    missing.texture = Some("missing-tex".into());
    let err = renderer
        .add_material_def(&missing, &mut assets)
        .unwrap_err();
    assert!(
        err.contains("needs-tex") && err.contains("missing-tex"),
        "missing-albedo error names def + texture: {err}"
    );

    // Missing normal texture likewise.
    let mut missing_n = MaterialDef::new("needs-normal");
    missing_n.normal_texture = Some("missing-normal".into());
    let err = renderer
        .add_material_def(&missing_n, &mut assets)
        .unwrap_err();
    assert!(
        err.contains("needs-normal") && err.contains("missing-normal"),
        "missing-normal error names def + texture: {err}"
    );
}

/// The def UV transform reaches the shader: with a 2×2 checker texture
/// (row 0: red, green; row 1: blue, yellow) and scale 0.5, the face
/// centre samples the texel cell its offset points at. Without the
/// uniform plumbing every offset renders the same corner blend.
#[test]
fn uv_transform_selects_texture_quadrant() {
    let (w, h) = (128u32, 96u32);
    let checker = TextureData {
        width: 2,
        height: 2,
        rgba: vec![
            255, 0, 0, 255, // (0,0) red
            0, 255, 0, 255, // (1,0) green
            0, 0, 255, 255, // (0,1) blue
            255, 255, 0, 255, // (1,1) yellow
        ],
        has_alpha: false,
        srgb: true,
    };

    let centre = |offset: [f32; 2]| {
        let mut assets = AssetServer::new();
        assets.add_bytes_texture("checker", checker.clone());
        let mut def = MaterialDef::new("checker");
        def.texture = Some("checker".into());
        def.roughness = 0.9;
        def.uv_scale = [0.5, 0.5];
        def.uv_offset = offset;
        let frame = frame_with(&def, &mut assets);
        centre_mean(&frame, w, h, 4, 3)
    };

    let red = centre([0.25, 0.25]);
    assert!(
        red[0] > red[1] + 25.0 && red[0] > red[2] + 25.0,
        "offset (0.25,0.25) is not red-dominant: {red:?}"
    );
    let green = centre([0.75, 0.25]);
    assert!(
        green[1] > green[0] + 25.0 && green[1] > green[2] + 25.0,
        "offset (0.75,0.25) is not green-dominant: {green:?}"
    );
    let blue = centre([0.25, 0.75]);
    assert!(
        blue[2] > blue[0] + 25.0 && blue[2] > blue[1] + 25.0,
        "offset (0.25,0.75) is not blue-dominant: {blue:?}"
    );
}

/// `Engine::add_material_library` registers defs in library order and the
/// returned indices draw; a bad texture in the library errors naming the
/// def.
#[test]
fn engine_add_material_library_registers_in_order_and_draws() {
    let _gpu = gpu_lock();
    let (w, h) = (128u32, 96u32);
    let mut engine = Engine::new(None, None, w, h, 1.0 / 60.0, 1);
    engine.renderer.ensure_offscreen();
    isolated(&mut engine.renderer);

    engine
        .assets
        .add_bytes_texture("eng-blue", solid_texture([40, 80, 235, 255]));

    let mut red = MaterialDef::new("eng-red");
    red.albedo = [0.9, 0.15, 0.1, 1.0];
    red.roughness = 0.9;
    let mut green = MaterialDef::new("eng-green");
    green.albedo = [0.1, 0.85, 0.15, 1.0];
    green.roughness = 0.9;
    let mut blue = MaterialDef::new("eng-blue-def");
    blue.texture = Some("eng-blue".into());
    blue.roughness = 0.9;

    let mut lib = MaterialLibrary::new();
    lib.add(red);
    lib.add(green);
    lib.add(blue);
    let indices = engine
        .add_material_library(&lib)
        .expect("library registers");
    assert_eq!(indices.len(), 3);
    assert!(
        indices[0] < indices[1] && indices[1] < indices[2],
        "indices not in library order: {indices:?}"
    );

    let mesh = add_box(&mut engine.renderer, Vec3::new(8.0, 8.0, 8.0));
    let draw_centre = |engine: &mut Engine, material: u32| {
        let mut view = view_for(&mut engine.renderer, w, h);
        view.draws.push(Draw {
            mesh,
            material,
            model: Mat4::IDENTITY,
        });
        let frame = render(&mut engine.renderer, &view);
        centre_mean(&frame, w, h, 4, 3)
    };

    let c = draw_centre(&mut engine, indices[0]);
    assert!(
        c[0] > c[1] + 10.0 && c[0] > c[2] + 10.0,
        "first library def (red) not red-dominant: {c:?}"
    );
    let c = draw_centre(&mut engine, indices[1]);
    assert!(
        c[1] > c[0] + 10.0 && c[1] > c[2] + 10.0,
        "second library def (green) not green-dominant: {c:?}"
    );
    let c = draw_centre(&mut engine, indices[2]);
    assert!(
        c[2] > c[0] + 10.0 && c[2] > c[1] + 10.0,
        "third library def (blue texture) not blue-dominant: {c:?}"
    );

    // A library whose second def names a missing texture errors by def.
    let mut bad_lib = MaterialLibrary::new();
    bad_lib.add(MaterialDef::new("eng-ok"));
    let mut bad = MaterialDef::new("eng-bad");
    bad.texture = Some("ghost-tex".into());
    bad_lib.add(bad);
    let err = engine.add_material_library(&bad_lib).unwrap_err();
    assert!(
        err.contains("eng-bad") && err.contains("ghost-tex"),
        "library error names def + texture: {err}"
    );
}

/// A `Blend` def enters the transparent pass: at full albedo alpha the
/// blend flag alone routes it there, and two overlapping blend defs
/// blend far-to-near identically in either submission order (the B6a
/// sorted-pass pattern, driven through defs).
#[test]
fn blend_def_enters_the_transparent_pass() {
    // Unit truth: blend flag ⇒ transparent even at alpha 1.0.
    let mut solid_blend = MaterialDef::new("solid-blend");
    solid_blend.alpha_mode = AlphaMode::Blend; // albedo alpha stays 1.0
    let m = solid_blend.to_material();
    assert!(m.blend);
    assert_eq!(m.tint[3], 1.0);
    assert!(
        is_transparent(&m),
        "blend flag alone forces the transparent pass"
    );

    let (w, h) = (128u32, 96u32);
    #[derive(Clone, Copy)]
    enum Layer {
        NearRed,
        FarBlue,
    }
    fn layered_frame(layers: &[Layer]) -> Vec<u8> {
        let (w, h) = (128u32, 96u32);
        let mut renderer = offscreen_renderer(w, h);
        isolated(&mut renderer);
        let mut assets = AssetServer::new();
        let mut red = MaterialDef::new("near-red");
        red.albedo = [0.9, 0.15, 0.1, 0.6];
        red.alpha_mode = AlphaMode::Blend;
        red.roughness = 0.9;
        let mut blue = MaterialDef::new("far-blue");
        blue.albedo = [0.15, 0.2, 0.9, 0.6];
        blue.alpha_mode = AlphaMode::Blend;
        blue.roughness = 0.9;
        let mut backdrop_def = MaterialDef::new("backdrop");
        backdrop_def.albedo = [0.08, 0.08, 0.08, 1.0];
        backdrop_def.roughness = 0.9;
        let red_mat = renderer
            .add_material_def(&red, &mut assets)
            .expect("red def");
        let blue_mat = renderer
            .add_material_def(&blue, &mut assets)
            .expect("blue def");
        let backdrop_mat = renderer
            .add_material_def(&backdrop_def, &mut assets)
            .expect("backdrop def");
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
                Layer::NearRed => (red_mat, 40.0),
                Layer::FarBlue => (blue_mat, 0.0),
            };
            view.draws.push(Draw {
                mesh,
                material,
                model: Mat4::translation(Vec3::new(x, 0.0, 0.0)),
            });
        }
        render(&mut renderer, &view)
    }

    let near_first = layered_frame(&[Layer::NearRed, Layer::FarBlue]);
    let far_first = layered_frame(&[Layer::FarBlue, Layer::NearRed]);
    assert_eq!(
        near_first, far_first,
        "submission order changed the blend-def frame"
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
        "near red missing from overlap: {overlap:?} vs far-only {far_only:?}"
    );
    assert!(
        overlap[2] > near_only[2] + 6.0,
        "far blue missing from overlap: {overlap:?} vs near-only {near_only:?}"
    );
}

/// `TexId::Flat` is pure white with a flat normal and sits last in
/// `TexId::ALL` (existing indices stable).
#[test]
fn flat_texid_is_white() {
    let a = albedo(TexId::Flat, 64);
    assert!(
        a.rgba
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| p.iter().all(|&b| b == 255)),
        "flat albedo is not all-opaque-white"
    );
    assert!(!a.has_alpha);

    let n = normal(TexId::Flat, 64);
    assert!(
        n.rgba.as_chunks::<4>().0.iter().all(|p| {
            p[2] == 255 && p[3] == 255 && p[0] == p[1] && (p[0] as i32 - 128).abs() <= 1
        }),
        "flat normal is not the flat (0,0,1) normal"
    );

    assert_eq!(TexId::ALL.len(), 11);
    assert_eq!(TexId::ALL.last(), Some(&TexId::Flat));
    assert!(TexId::ALL.contains(&TexId::Flat));
    assert_eq!(TexId::Flat.name(), "flat");
}
