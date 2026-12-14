//! Regression tests for B1: `Draw::model` is the raster world transform.
//!
//! Every test here renders through the public renderer surface and compares a
//! model-transformed draw against the same geometry baked into world-space
//! vertices. The baked control keeps normals/tangents/UVs unchanged; only its
//! positions move, so a difference isolates the per-draw world transform.
//!
//! Pre-B1, the shader started from `world = input.pos` unless instancing was
//! enabled. Thus a translated model rendered at the origin (matching the
//! untranslated control), while a rotated model retained its unrotated normals
//! and lighting. These assertions now pass and fail in exactly those ways.

use rusty::asset::texture::TexId;
use rusty::math::{Mat4, Vec3, Vec4};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::renderer::{Draw, Material, PointLightGpu, Renderer};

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

fn view_for(renderer: &mut Renderer, eye: Vec3) -> rusty::render::renderer::SceneView {
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(
        &mut world,
        &scene,
        &Camera::new(eye, std::f32::consts::PI, 0.0, 1.5),
    );
    view.time = 0.0;
    view
}

fn material(renderer: &mut Renderer, tint: [f32; 4]) -> u32 {
    renderer.add_material(Material::new(TexId::Rock).tinted(tint).rough(0.9))
}

fn add_box_baked(renderer: &mut Renderer, offset: Vec3, half: Vec3) -> u32 {
    let mut builder = MeshBuilder::new();
    builder.box_at(offset, half);
    let mesh = GpuMesh::new(&renderer.gpu.device, &builder);
    renderer.add_mesh(mesh)
}

fn add_box(renderer: &mut Renderer, center: Vec3, half: Vec3) -> u32 {
    let mut builder = MeshBuilder::new();
    builder.box_at(center, half);
    let mesh = GpuMesh::new(&renderer.gpu.device, &builder);
    renderer.add_mesh(mesh)
}

fn light() -> PointLightGpu {
    PointLightGpu {
        position: Vec3::new(20.0, 20.0, 40.0),
        radius: 200.0,
        color: [1.0, 0.7, 0.35],
        intensity: 15000.0,
    }
}

/// A model translation is exactly the same raster transform as baking the
/// vertices at that translation. On pre-B1 this failed in two directions: the
/// model draw stayed at the origin (equal to the untranslated control) and did
/// not equal the baked draw.
#[test]
fn model_translation_matches_baked_translation() {
    let (w, h) = (128u32, 96u32);
    let offset = Vec3::new(30.0, 0.0, 0.0);
    let translated_model = Mat4::translation(offset);

    let mut model_renderer = offscreen_renderer(w, h);
    isolated(&mut model_renderer);
    let mat = material(&mut model_renderer, [0.9, 0.25, 0.1, 1.0]);
    let mesh = add_box(&mut model_renderer, Vec3::ZERO, Vec3::new(8.0, 8.0, 8.0));
    let mut model_view = view_for(&mut model_renderer, Vec3::new(80.0, 35.0, 0.0));
    model_view.draws.push(Draw {
        mesh,
        material: mat,
        model: translated_model,
    });
    let model_frame = render(&mut model_renderer, &model_view);

    let mut baked_renderer = offscreen_renderer(w, h);
    isolated(&mut baked_renderer);
    let mat = material(&mut baked_renderer, [0.9, 0.25, 0.1, 1.0]);
    let mesh = add_box_baked(&mut baked_renderer, offset, Vec3::new(8.0, 8.0, 8.0));
    let mut baked_view = view_for(&mut baked_renderer, Vec3::new(80.0, 35.0, 0.0));
    baked_view.draws.push(Draw {
        mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let baked_frame = render(&mut baked_renderer, &baked_view);

    let mut origin_renderer = offscreen_renderer(w, h);
    isolated(&mut origin_renderer);
    let mat = material(&mut origin_renderer, [0.9, 0.25, 0.1, 1.0]);
    let mesh = add_box(&mut origin_renderer, Vec3::ZERO, Vec3::new(8.0, 8.0, 8.0));
    let mut origin_view = view_for(&mut origin_renderer, Vec3::new(80.0, 35.0, 0.0));
    origin_view.draws.push(Draw {
        mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let origin_frame = render(&mut origin_renderer, &origin_view);

    assert_eq!(
        model_frame, baked_frame,
        "model translation != baked translation"
    );
    assert_ne!(
        model_frame, origin_frame,
        "model translation stayed at the origin"
    );
}

/// A lit rotated model matches the same rotation baked into vertices,
/// including normals and tangents. The directional/point lighting and rough
/// material make an untransformed normal visibly different.
#[test]
fn model_rotation_matches_baked_rotation() {
    let (w, h) = (128u32, 96u32);
    let model = Mat4::rotation_z(0.7);

    let mut model_renderer = offscreen_renderer(w, h);
    isolated(&mut model_renderer);
    let mat = material(&mut model_renderer, [0.85, 0.35, 0.12, 1.0]);
    let mesh = add_box(&mut model_renderer, Vec3::ZERO, Vec3::new(8.0, 8.0, 8.0));
    let mut view = view_for(&mut model_renderer, Vec3::new(80.0, 35.0, 0.0));
    view.lights.push(light());
    view.draws.push(Draw {
        mesh,
        material: mat,
        model,
    });
    let model_frame = render(&mut model_renderer, &view);

    let mut baked_renderer = offscreen_renderer(w, h);
    isolated(&mut baked_renderer);
    let mat = material(&mut baked_renderer, [0.85, 0.35, 0.12, 1.0]);
    let mut builder = MeshBuilder::new();
    builder.box_at(Vec3::ZERO, Vec3::new(8.0, 8.0, 8.0));
    for v in &mut builder.vertices {
        // Bake the same world-space transform the shader applies. Transform a
        // direction with w=0 so rotation/normal semantics stay explicit.
        let p = model * Vec4::new(v.pos[0], v.pos[1], v.pos[2], 1.0);
        let n = model * Vec4::new(v.normal[0], v.normal[1], v.normal[2], 0.0);
        let t = model * Vec4::new(v.tangent[0], v.tangent[1], v.tangent[2], 0.0);
        v.pos = [p.x, p.y, p.z];
        v.normal = [n.x, n.y, n.z];
        v.tangent = [t.x, t.y, t.z];
    }
    let mesh = GpuMesh::new(&baked_renderer.gpu.device, &builder);
    let mesh = baked_renderer.add_mesh(mesh);
    let mut baked_view = view_for(&mut baked_renderer, Vec3::new(80.0, 35.0, 0.0));
    baked_view.lights.push(light());
    baked_view.draws.push(Draw {
        mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let baked_frame = render(&mut baked_renderer, &baked_view);

    assert_eq!(
        model_frame, baked_frame,
        "lit model rotation != baked rotation"
    );
}

/// The shadow map consumes each caster's model transform. The receiver keeps a
/// reference frame with no caster; translating the caster away must remove the
/// projected shadow pixels from that region.
#[test]
fn shadow_caster_model_moves_its_shadow() {
    let (w, h) = (160u32, 120u32);
    let receiver_model = Mat4::translation(Vec3::new(0.0, 0.0, -20.0));
    let caster_model = Mat4::translation(Vec3::new(-15.0, 0.0, 0.0));
    let away_model = Mat4::translation(Vec3::new(1000.0, 0.0, 0.0));

    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let receiver_mat = material(&mut renderer, [0.7, 0.7, 0.72, 1.0]);
    let caster_mat = material(&mut renderer, [0.8, 0.2, 0.1, 1.0]);
    let receiver = add_box(&mut renderer, Vec3::ZERO, Vec3::new(100.0, 100.0, 1.0));
    let caster = add_box(&mut renderer, Vec3::ZERO, Vec3::new(10.0, 10.0, 10.0));
    let mut view = view_for(&mut renderer, Vec3::new(80.0, 35.0, 0.0));
    view.sun_dir = Vec3::new(-0.35, -0.25, -1.0).normalized();
    view.draws.push(Draw {
        mesh: receiver,
        material: receiver_mat,
        model: receiver_model,
    });
    let empty = render(&mut renderer, &view);

    view.shadow_draws.push(Draw {
        mesh: caster,
        material: caster_mat,
        model: caster_model,
    });
    let shadowed = render(&mut renderer, &view);
    view.shadow_draws[0].model = away_model;
    let moved_away = render(&mut renderer, &view);

    // A 20-unit caster at (-15,0,0), lit from nearly above, projects onto the
    // receiver's south-west quadrant. Measure that quadrant rather than the
    // whole frame, so unrelated sky/fog pixels cannot hide a missing shadow.
    let quadrant = |frame: &[u8]| {
        frame
            .chunks(4)
            .enumerate()
            .filter(|&(i, _)| {
                let (x, y) = (i as u32 % w, i as u32 / w);
                x >= w / 4 && x < w / 2 && y >= h / 2 && y < 3 * h / 4
            })
            .flat_map(|(_, p)| p.iter().copied())
            .collect::<Vec<_>>()
    };
    let (empty_q, shadowed_q, moved_q) =
        (quadrant(&empty), quadrant(&shadowed), quadrant(&moved_away));
    let changed_near = empty_q
        .iter()
        .zip(&shadowed_q)
        .filter(|(a, b)| a != b)
        .count();
    let changed_far = shadowed_q
        .iter()
        .zip(&moved_q)
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed_near > 0,
        "the translated caster made no shadow pixels"
    );
    assert!(
        changed_far > 0,
        "translating the caster away left its shadow in place"
    );
}

/// SSAO enables the depth pre-pass. Comparing model vs baked output proves the
/// pre-pass binds each draw's model slot rather than leaving all draws at slot 0.
#[test]
fn depth_pre_pass_honors_model() {
    let (w, h) = (128u32, 96u32);
    let offset = Vec3::new(0.0, 100.0, 0.0);
    let eye = Vec3::new(300.0, 0.0, 0.0);

    let mut model_renderer = offscreen_renderer(w, h);
    isolated(&mut model_renderer);
    model_renderer.ssao_enabled = true;
    model_renderer.ssao_radius = 48.0;
    model_renderer.ssao_intensity = 1.0;
    let mat = material(&mut model_renderer, [0.2, 0.6, 0.9, 1.0]);
    let mesh = add_box(&mut model_renderer, Vec3::ZERO, Vec3::new(8.0, 8.0, 8.0));
    let mut view = view_for(&mut model_renderer, eye);
    view.lights.push(light());
    view.draws.push(Draw {
        mesh,
        material: mat,
        model: Mat4::translation(offset),
    });
    let model_frame = render(&mut model_renderer, &view);

    let mut baked_renderer = offscreen_renderer(w, h);
    isolated(&mut baked_renderer);
    baked_renderer.ssao_enabled = true;
    baked_renderer.ssao_radius = 48.0;
    baked_renderer.ssao_intensity = 1.0;
    let mat = material(&mut baked_renderer, [0.2, 0.6, 0.9, 1.0]);
    let mesh = add_box_baked(&mut baked_renderer, offset, Vec3::new(8.0, 8.0, 8.0));
    let mut baked_view = view_for(&mut baked_renderer, eye);
    baked_view.lights.push(light());
    baked_view.draws.push(Draw {
        mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let baked_frame = render(&mut baked_renderer, &baked_view);

    assert_eq!(
        model_frame, baked_frame,
        "depth pre-pass model != baked model"
    );
}
