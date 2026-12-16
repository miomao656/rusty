//! GPU skinning draw path: a [`GpuSkin`] compute output drawn directly
//! through the renderer (`Renderer::add_skinned_mesh`, no CPU readback)
//! renders the same frame as the CPU [`skin`] oracle uploaded as a regular
//! mesh — posed vs rest, moving bones, per-draw models, depth, shadows,
//! the depth pre-pass, transparency — and the documented degradations
//! (custom shader ignored, RT skip) hold.
//!
//! Geometry mirrors `coverage_custom_shader.rs`: the camera sits on +X
//! looking down -X at a box centred on the X axis, the post chain is
//! isolated unless a test enables one stage, and readback is BGRA
//! (un-swizzled in the helpers below). Every GPU-vs-CPU comparison reports
//! its measured mean-absolute channel difference and differing-pixel count
//! in the assertion message (and via `eprintln!` under `--nocapture`); the
//! bounds are tight (mean < 1.0/255-ish channel units, < 1% differing
//! pixels) because the GPU and CPU poses agree to ~1e-4 per vertex, and
//! each test also asserts the posed frame differs from the rest-pose frame
//! by a wide margin, so a pass that silently drew the rest pose fails.

use rusty::asset::texture::TexId;
use rusty::engine::Capabilities;
use rusty::math::{Aabb, Mat4, Vec3};
use rusty::render::anim::{GpuSkin, skin};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::custom_shader::PRELUDE;
use rusty::render::mesh::{
    GpuMesh, MeshBuilder, SKIN_RECORD_FLOATS, SKIN_STRIDE, Vertex, skinned_vertex_layout,
    vertex_layout,
};
use rusty::render::renderer::{Draw, Material, Renderer};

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
    view_at(renderer, Vec3::new(80.0, 0.0, 0.0), w as f32 / h as f32)
}

fn view_at(renderer: &mut Renderer, eye: Vec3, aspect: f32) -> rusty::render::renderer::SceneView {
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(
        &mut world,
        &scene,
        &Camera::new(eye, std::f32::consts::PI, 0.0, aspect),
    );
    view.time = 0.0;
    view
}

/// The adapter's real compute limits, shaped into the `Capabilities`
/// `GpuSkin::new` clamps its workgroup size against (same helper as
/// `coverage_compute.rs`).
fn compute_caps(gpu: &Gpu) -> Capabilities {
    let limits = gpu.adapter.limits();
    Capabilities {
        compute: true,
        // Informational adapter fact (PRNG-32: no shader needs int64).
        shader_int64: gpu
            .adapter
            .features()
            .contains(wgpu::Features::SHADER_INT64),
        max_compute_workgroup_size: Vec3::new(
            limits.max_compute_workgroup_size_x as f32,
            limits.max_compute_workgroup_size_y as f32,
            limits.max_compute_workgroup_size_z as f32,
        ),
        ..Default::default()
    }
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

/// Mean absolute per-byte difference over the whole frame.
fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x as f64 - *y as f64).abs())
        .sum::<f64>()
        / a.len().max(1) as f64
}

/// Pixels whose RGB differs at all between two frames.
fn differing_pixels(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.chunks(4)
        .zip(b.chunks(4))
        .filter(|(pa, pb)| pa[..3] != pb[..3])
        .count()
}

/// The GPU-vs-CPU closeness gate shared by every equivalence assertion:
/// tight bounds, measured numbers in the message.
fn assert_close(gpu: &[u8], cpu: &[u8], w: u32, h: u32, label: &str) {
    let mad = mean_abs_diff(gpu, cpu);
    let diff = differing_pixels(gpu, cpu);
    let total = (w * h) as usize;
    eprintln!("{label}: mean_abs_diff={mad:.4} differing_pixels={diff}/{total}");
    assert!(
        mad < 1.0,
        "{label}: GPU frame drifted from the CPU control (mean_abs_diff={mad:.4}, differing_pixels={diff}/{total})"
    );
    assert!(
        diff * 100 < total,
        "{label}: GPU frame differs from the CPU control in {diff}/{total} pixels (>= 1%)"
    );
}

fn is_red_dominant(c: [f32; 4]) -> bool {
    // The big box's front face is dimly lit from this camera/sun pair
    // (measured beside-pixel ≈ [32, 8, 7]), so the margin is 10, not 25:
    // red-dominance is still unambiguous against the green occluder.
    c[0] > c[1] + 10.0 && c[0] > c[2] + 10.0
}

fn is_green_dominant(c: [f32; 4]) -> bool {
    c[1] > c[0] + 25.0 && c[1] > c[2] + 25.0
}

fn is_magenta(c: [f32; 4]) -> bool {
    c[0] > 120.0 && c[2] > 120.0 && c[1] < c[0] - 60.0
}

/// A box rest mesh plus per-vertex weights: every vertex rides bone 1
/// (bone 0 exists as the identity root the pose list carries).
struct Fixture {
    rest: Vec<Vertex>,
    indices: Vec<u32>,
    weights_idx: Vec<[u32; 4]>,
    weights_val: Vec<[f32; 4]>,
    rest_bounds: Aabb,
}

fn box_fixture(half: Vec3) -> Fixture {
    let mut builder = MeshBuilder::new();
    builder.box_at(Vec3::ZERO, half);
    let n = builder.vertices.len();
    Fixture {
        rest_bounds: builder.bounds(),
        rest: builder.vertices,
        indices: builder.indices,
        weights_idx: vec![[1, 0, 0, 0]; n],
        weights_val: vec![[1.0, 0.0, 0.0, 0.0]; n],
    }
}

/// The AABB covering both the rest box and the box shifted by `offset`
/// (the caller-supplied bounds for a posed skinned mesh).
fn posed_bounds(fx: &Fixture, offset: Vec3) -> Aabb {
    Aabb::new(
        fx.rest_bounds.min.min(fx.rest_bounds.min + offset),
        fx.rest_bounds.max.max(fx.rest_bounds.max + offset),
    )
}

/// Two-bone pose list: identity root + the posed bone.
fn bones(pose: Mat4) -> Vec<Mat4> {
    vec![Mat4::IDENTITY, pose]
}

/// A `GpuSkin` fed with the fixture's rest pose/weights and `bones`.
fn make_skin(renderer: &Renderer, fx: &Fixture, bones: &[Mat4]) -> GpuSkin {
    let caps = compute_caps(&renderer.gpu);
    let skin = GpuSkin::new(
        &renderer.gpu.device,
        &renderer.gpu.queue,
        &caps,
        fx.rest.len() as u32,
        bones.len() as u32,
    );
    skin.set_rest(&fx.rest);
    skin.set_weights(&fx.weights_idx, &fx.weights_val);
    skin.set_bones(bones);
    skin
}

/// The CPU-oracle control builder: `skin()` posed positions/normals over
/// the rest attributes (uv/tangent/colour as authored).
fn cpu_skinned_builder(fx: &Fixture, bones: &[Mat4]) -> MeshBuilder {
    let positions: Vec<[f32; 3]> = fx.rest.iter().map(|v| v.pos).collect();
    let normals: Vec<[f32; 3]> = fx.rest.iter().map(|v| v.normal).collect();
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    skin(
        &positions,
        &normals,
        &fx.weights_idx,
        &fx.weights_val,
        bones,
        &mut pos,
        &mut nrm,
    );
    let mut verts = fx.rest.clone();
    for (v, (p, n)) in verts.iter_mut().zip(pos.iter().zip(nrm.iter())) {
        v.pos = *p;
        v.normal = *n;
    }
    MeshBuilder {
        vertices: verts,
        indices: fx.indices.clone(),
        uv_tile: rusty::render::mesh::DEFAULT_UV_TILE,
    }
}

fn add_regular(renderer: &mut Renderer, builder: &MeshBuilder) -> u32 {
    let mesh = GpuMesh::new(&renderer.gpu.device, builder);
    renderer.add_mesh(mesh)
}

fn add_box(renderer: &mut Renderer, half: Vec3) -> u32 {
    let mut builder = MeshBuilder::new();
    builder.box_at(Vec3::ZERO, half);
    add_regular(renderer, &builder)
}

fn lit_mat(renderer: &mut Renderer, tint: [f32; 4]) -> u32 {
    renderer.add_material(Material::new(TexId::Rock).tinted(tint).rough(0.9))
}

/// The skinned layout is publicly pinned to the 64-byte record: stride,
/// attribute offsets/formats, and the regular layout untouched.
#[test]
fn skinned_vertex_layout_matches_the_skin_record() {
    assert_eq!(SKIN_RECORD_FLOATS, 16);
    assert_eq!(SKIN_STRIDE, 64);
    let layout = skinned_vertex_layout();
    assert_eq!(layout.array_stride, 64);
    assert_eq!(layout.attributes.len(), 5);
    let want: [(u32, u64, wgpu::VertexFormat); 5] = [
        (0, 0, wgpu::VertexFormat::Float32x3),
        (1, 16, wgpu::VertexFormat::Float32x3),
        (2, 32, wgpu::VertexFormat::Float32x2),
        (3, 40, wgpu::VertexFormat::Float32x3),
        (4, 52, wgpu::VertexFormat::Float32x3),
    ];
    for attr in layout.attributes {
        let w = want
            .iter()
            .find(|(loc, _, _)| *loc == attr.shader_location)
            .expect("known location");
        assert_eq!(attr.offset, w.1, "location {}", attr.shader_location);
        assert_eq!(attr.format, w.2, "location {}", attr.shader_location);
    }
    assert_eq!(vertex_layout().array_stride, 60);
}

/// The headline equivalence: a posed skinned mesh drawn straight from the
/// compute output matches the CPU-oracle control frame, and both differ
/// from the rest pose — so the draw provably consumed the posed buffer.
#[test]
fn skinned_mesh_renders_like_the_cpu_skinned_control() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let mat = lit_mat(&mut renderer, [0.88, 0.22, 0.12, 1.0]);
    let fx = box_fixture(Vec3::new(8.0, 8.0, 8.0));
    let pose = Mat4::translation(Vec3::new(0.0, 14.0, 4.0));
    let pose_bones = bones(pose);

    let mut gpu_skin = make_skin(&renderer, &fx, &pose_bones);
    gpu_skin.skin();
    assert_eq!(gpu_skin.vertex_count(), fx.rest.len() as u32);
    assert_eq!(
        gpu_skin.vertex_buffer().size(),
        SKIN_STRIDE * fx.rest.len() as u64
    );
    let skinned_mesh = renderer.add_skinned_mesh(
        &fx.indices,
        &gpu_skin,
        posed_bounds(&fx, Vec3::new(0.0, 14.0, 4.0)),
    );
    assert!(renderer.meshes[skinned_mesh as usize].skinned);
    assert!(
        renderer.meshes[skinned_mesh as usize]
            .cpu_positions
            .is_empty()
    );

    let cpu_mesh = add_regular(&mut renderer, &cpu_skinned_builder(&fx, &pose_bones));
    let rest_builder = MeshBuilder {
        vertices: fx.rest.clone(),
        indices: fx.indices.clone(),
        uv_tile: rusty::render::mesh::DEFAULT_UV_TILE,
    };
    let rest_mesh = add_regular(&mut renderer, &rest_builder);

    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh: skinned_mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let gpu_frame = render(&mut renderer, &view);
    view.draws[0].mesh = cpu_mesh;
    let cpu_frame = render(&mut renderer, &view);
    view.draws[0].mesh = rest_mesh;
    let rest_frame = render(&mut renderer, &view);

    let centre = centre_mean(&gpu_frame, w, h, 3, 2);
    assert!(
        centre[0] + centre[1] + centre[2] > 40.0,
        "skinned frame is black at the centre: {centre:?}"
    );
    assert_close(&gpu_frame, &cpu_frame, w, h, "posed skinned vs CPU control");
    let vs_rest = differing_pixels(&gpu_frame, &rest_frame);
    eprintln!("posed vs rest differing_pixels={vs_rest}/{}", w * h);
    assert!(
        vs_rest > 200,
        "posed skinned frame matches the rest pose ({vs_rest} differing pixels) — the draw did not consume the posed buffer"
    );

    // The RT path skips the skinned mesh (empty CPU mirror): enabling it
    // must neither panic nor change the pixels.
    renderer.rt_enabled = true;
    view.draws[0].mesh = skinned_mesh;
    let rt_frame = render(&mut renderer, &view);
    assert_eq!(rt_frame, gpu_frame, "enabling RT changed the skinned draw");
}

/// New bones + a fresh `skin()` move the rendered skin, and each pose
/// matches its own CPU control.
#[test]
fn moving_bones_move_the_rendered_skin() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let mat = lit_mat(&mut renderer, [0.85, 0.3, 0.15, 1.0]);
    let fx = box_fixture(Vec3::new(8.0, 8.0, 8.0));
    let pose_a = Mat4::translation(Vec3::new(0.0, 14.0, 4.0));
    let pose_b = Mat4::translation(Vec3::new(0.0, -16.0, -6.0));
    let bones_a = bones(pose_a);
    let bones_b = bones(pose_b);

    let mut gpu_skin = make_skin(&renderer, &fx, &bones_a);
    gpu_skin.skin();
    let skinned_mesh = renderer.add_skinned_mesh(
        &fx.indices,
        &gpu_skin,
        posed_bounds(&fx, Vec3::new(0.0, 16.0, 6.0)),
    );
    let cpu_a = add_regular(&mut renderer, &cpu_skinned_builder(&fx, &bones_a));
    let cpu_b = add_regular(&mut renderer, &cpu_skinned_builder(&fx, &bones_b));

    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh: skinned_mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let frame_a = render(&mut renderer, &view);
    // Re-pose in place: same registered mesh, new bones, fresh compute.
    gpu_skin.set_bones(&bones_b);
    gpu_skin.skin();
    let frame_b = render(&mut renderer, &view);

    view.draws[0].mesh = cpu_a;
    let cpu_frame_a = render(&mut renderer, &view);
    view.draws[0].mesh = cpu_b;
    let cpu_frame_b = render(&mut renderer, &view);

    let ab = differing_pixels(&frame_a, &frame_b);
    eprintln!("pose A vs pose B differing_pixels={ab}/{}", w * h);
    assert!(
        ab > 200,
        "moving the bones did not move the rendered skin ({ab} differing pixels)"
    );
    assert_close(&frame_a, &cpu_frame_a, w, h, "pose A vs CPU control");
    assert_close(&frame_b, &cpu_frame_b, w, h, "pose B vs CPU control");
}

/// The draw's `model` transform applies on top of the skinned pose (the
/// GPU path poses into attribute space and `Draw::model` moves it, exactly
/// like CPU control geometry under the same model).
#[test]
fn skinned_draw_applies_the_model_matrix() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let mat = lit_mat(&mut renderer, [0.8, 0.25, 0.5, 1.0]);
    let fx = box_fixture(Vec3::new(8.0, 8.0, 8.0));
    let pose_bones = bones(Mat4::translation(Vec3::new(0.0, 10.0, 0.0)));

    let mut gpu_skin = make_skin(&renderer, &fx, &pose_bones);
    gpu_skin.skin();
    let skinned_mesh = renderer.add_skinned_mesh(
        &fx.indices,
        &gpu_skin,
        posed_bounds(&fx, Vec3::new(0.0, 32.0, 0.0)),
    );
    let cpu_mesh = add_regular(&mut renderer, &cpu_skinned_builder(&fx, &pose_bones));

    let model = Mat4::translation(Vec3::new(0.0, 22.0, 0.0));
    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh: skinned_mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let unmodelled = render(&mut renderer, &view);
    view.draws[0].model = model;
    let modelled = render(&mut renderer, &view);
    view.draws[0].mesh = cpu_mesh;
    let cpu_modelled = render(&mut renderer, &view);

    let moved = differing_pixels(&unmodelled, &modelled);
    eprintln!("identity vs modelled differing_pixels={moved}/{}", w * h);
    assert!(
        moved > 200,
        "the model matrix did not move the skinned draw ({moved} differing pixels)"
    );
    assert_close(
        &modelled,
        &cpu_modelled,
        w,
        h,
        "modelled skinned vs CPU control",
    );
}

/// A skinned draw depth-tests like any opaque draw: behind a nearer opaque
/// box it is hidden where covered and visible beside it.
#[test]
fn skinned_mesh_depth_tests_against_opaque() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let skin_mat = lit_mat(&mut renderer, [0.9, 0.15, 0.1, 1.0]);
    let opaque_mat = lit_mat(&mut renderer, [0.15, 0.85, 0.25, 1.0]);
    let fx = box_fixture(Vec3::new(8.0, 32.0, 32.0));
    let identity_bones = bones(Mat4::IDENTITY);
    let mut gpu_skin = make_skin(&renderer, &fx, &identity_bones);
    gpu_skin.skin();
    let big = renderer.add_skinned_mesh(&fx.indices, &gpu_skin, fx.rest_bounds);
    let small = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));

    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh: big,
        material: skin_mat,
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
        is_green_dominant(centre),
        "far skinned box drew over the near opaque box at the centre: {centre:?}"
    );
    let beside = pixel(&frame, w, w / 2 + 15, h / 2);
    assert!(
        is_red_dominant(beside),
        "far skinned box not visible beside the opaque box: {beside:?}"
    );

    view.draws.retain(|d| d.mesh == big);
    let control_frame = render(&mut renderer, &view);
    let control = pixel(&control_frame, w, w / 2, h / 2);
    assert!(
        is_red_dominant(control),
        "skinned box alone is not red-dominant at the centre: {control:?}"
    );
    // Beside the occluder the skinned box is still exactly what it renders
    // without the occluder (visible, unoccluded, same shading).
    let beside_control = pixel(&control_frame, w, w / 2 + 15, h / 2);
    for c in 0..3 {
        assert!(
            (beside[c] - beside_control[c]).abs() <= 3.0,
            "beside pixel changed with the occluder present: {beside:?} vs control {beside_control:?}"
        );
    }
}

/// Differing byte count between two frames inside a pixel rectangle.
fn rect_byte_diffs(a: &[u8], b: &[u8], w: u32, x0: u32, x1: u32, y0: u32, y1: u32) -> usize {
    let mut diffs = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * w + x) * 4) as usize;
            for c in 0..4 {
                if a[idx + c] != b[idx + c] {
                    diffs += 1;
                }
            }
        }
    }
    diffs
}

/// A skinned shadow caster casts from its posed compute output: the
/// receiver darkens where the posed caster projects, the region moves
/// when the pose returns to rest, and the posed shadow matches the CPU
/// control caster's shadow.
#[test]
fn skinned_mesh_casts_a_shadow() {
    let (w, h) = (160u32, 120u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let receiver_mat = lit_mat(&mut renderer, [0.7, 0.7, 0.72, 1.0]);
    let caster_mat = lit_mat(&mut renderer, [0.8, 0.2, 0.1, 1.0]);
    let receiver = add_box(&mut renderer, Vec3::new(100.0, 100.0, 1.0));
    let fx = box_fixture(Vec3::new(10.0, 10.0, 10.0));
    let pose = Vec3::new(-15.0, 0.0, 0.0);
    let pose_bones = bones(Mat4::translation(pose));
    let identity_bones = bones(Mat4::IDENTITY);

    let mut gpu_skin = make_skin(&renderer, &fx, &pose_bones);
    gpu_skin.skin();
    let skinned_caster = renderer.add_skinned_mesh(&fx.indices, &gpu_skin, posed_bounds(&fx, pose));
    let cpu_caster = add_regular(&mut renderer, &cpu_skinned_builder(&fx, &pose_bones));

    // Same receiver/sun/camera geometry as `coverage_draw_model`'s shadow
    // test: a caster at (-15,0,0) projects into the south-west quadrant.
    let mut view = view_at(&mut renderer, Vec3::new(80.0, 35.0, 0.0), 1.5);
    view.sun_dir = Vec3::new(-0.35, -0.25, -1.0).normalized();
    view.draws.push(Draw {
        mesh: receiver,
        material: receiver_mat,
        model: Mat4::translation(Vec3::new(0.0, 0.0, -20.0)),
    });
    let empty = render(&mut renderer, &view);

    view.shadow_draws.push(Draw {
        mesh: skinned_caster,
        material: caster_mat,
        model: Mat4::IDENTITY,
    });
    let shadowed = render(&mut renderer, &view);

    // Re-pose to rest: the shadow must move back (posed buffer, not rest
    // geometry cached anywhere).
    gpu_skin.set_bones(&identity_bones);
    gpu_skin.skin();
    let rest_shadow = render(&mut renderer, &view);

    view.shadow_draws[0].mesh = cpu_caster;
    let cpu_shadowed = render(&mut renderer, &view);

    let (x0, x1, y0, y1) = (w / 4, w / 2, h / 2, 3 * h / 4);
    let near = rect_byte_diffs(&empty, &shadowed, w, x0, x1, y0, y1);
    eprintln!("skinned caster quadrant byte diffs (vs empty)={near}");
    assert!(
        near > 50,
        "the posed skinned caster made no shadow in the receiver quadrant ({near} differing bytes)"
    );
    let rest_vs_posed = rect_byte_diffs(&shadowed, &rest_shadow, w, x0, x1, y0, y1);
    eprintln!("posed vs rest caster quadrant byte diffs={rest_vs_posed}");
    // The rest caster still partly shadows this quadrant, so the mover is
    // the smaller (measured 48 differing bytes); > 20 bytes in the shadow
    // quadrant is still a moved shadow, and the CPU-control closeness
    // below pins the posed shadow exactly.
    assert!(
        rest_vs_posed > 20,
        "re-posing to rest did not move the skinned shadow ({rest_vs_posed} differing bytes)"
    );
    assert_close(
        &shadowed,
        &cpu_shadowed,
        w,
        h,
        "skinned shadow vs CPU caster",
    );
}

/// `set_rest` round-trips the full attributes: an identity pose reads back
/// the rest pos/normal; short slices take the documented defaults; and the
/// rendered frame carries the authored vertex colour through the pass
/// (the c/d lanes are copied, not rebuilt).
#[test]
fn set_rest_round_trips_attributes() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let mat = lit_mat(&mut renderer, [1.0, 1.0, 1.0, 1.0]);
    let mut fx = box_fixture(Vec3::new(8.0, 8.0, 8.0));
    for v in &mut fx.rest {
        v.color = [1.0, 0.15, 0.15, 1.0];
        v.uv = [0.3, 0.7];
    }
    let identity_bones = bones(Mat4::IDENTITY);
    let mut gpu_skin = make_skin(&renderer, &fx, &identity_bones);
    gpu_skin.skin();
    let (pos, nrm) = gpu_skin.skinned();
    for (i, v) in fx.rest.iter().enumerate() {
        for k in 0..3 {
            assert!(
                (pos[i][k] - v.pos[k]).abs() < 1e-6,
                "vertex {i} pos[{k}] round-trip: {:?} vs {:?}",
                pos[i],
                v.pos
            );
            assert!(
                (nrm[i][k] - v.normal[k]).abs() < 1e-6,
                "vertex {i} nrm[{k}] round-trip: {:?} vs {:?}",
                nrm[i],
                v.normal
            );
        }
    }

    // Short-slice defaults: only vertex 0 authored; 1 and 2 take the
    // documented defaults (pos origin, normal +Z).
    let caps = compute_caps(&renderer.gpu);
    let mut small = GpuSkin::new(&renderer.gpu.device, &renderer.gpu.queue, &caps, 3, 2);
    small.set_rest(&fx.rest[..1]);
    small.set_weights(&[[1, 0, 0, 0]; 3], &[[1.0, 0.0, 0.0, 0.0]; 3]);
    small.set_bones(&identity_bones);
    small.skin();
    let (spos, snrm) = small.skinned();
    assert_eq!(spos[1], [0.0, 0.0, 0.0]);
    assert_eq!(spos[2], [0.0, 0.0, 0.0]);
    assert_eq!(snrm[1], [0.0, 0.0, 1.0]);
    assert_eq!(snrm[2], [0.0, 0.0, 1.0]);

    // Rendered passthrough: the red vertex colour survives the pass (the
    // identity-pose skinned frame matches the CPU control carrying the
    // same colours, and is red-dominant where a white-vertex control is
    // not).
    let skinned_mesh = renderer.add_skinned_mesh(&fx.indices, &gpu_skin, fx.rest_bounds);
    let cpu_mesh = add_regular(&mut renderer, &cpu_skinned_builder(&fx, &identity_bones));
    let mut white_fx = box_fixture(Vec3::new(8.0, 8.0, 8.0));
    for v in &mut white_fx.rest {
        v.uv = [0.3, 0.7];
    }
    let white_mesh = add_regular(
        &mut renderer,
        &cpu_skinned_builder(&white_fx, &identity_bones),
    );

    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh: skinned_mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let gpu_frame = render(&mut renderer, &view);
    view.draws[0].mesh = cpu_mesh;
    let cpu_frame = render(&mut renderer, &view);
    view.draws[0].mesh = white_mesh;
    let white_frame = render(&mut renderer, &view);

    assert_close(&gpu_frame, &cpu_frame, w, h, "set_rest colour passthrough");
    let centre = centre_mean(&gpu_frame, w, h, 3, 2);
    let white_centre = centre_mean(&white_frame, w, h, 3, 2);
    assert!(
        is_red_dominant(centre) && !is_red_dominant(white_centre),
        "vertex colour did not survive the pass: red {centre:?} vs white {white_centre:?}"
    );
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

/// Documented degrade: a custom-shader handle on a skinned mesh's material
/// is ignored (the custom pipeline expects the regular layout). The
/// skinned draw renders the ordinary lit frame — byte-identical to the
/// same mesh under the plain material — while the same handle on a
/// regular mesh really does draw magenta.
#[test]
fn skinned_mesh_with_custom_shader_falls_back() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let handle = renderer
        .register_custom_shader("skin_magenta", &format!("{PRELUDE}\n{MAGENTA_BODY}"))
        .expect("custom registration");
    let custom_mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.2, 0.85, 0.3, 1.0])
            .rough(0.9)
            .custom_shader(handle),
    );
    let plain_mat = lit_mat(&mut renderer, [0.2, 0.85, 0.3, 1.0]);
    let fx = box_fixture(Vec3::new(8.0, 8.0, 8.0));
    let identity_bones = bones(Mat4::IDENTITY);
    let mut gpu_skin = make_skin(&renderer, &fx, &identity_bones);
    gpu_skin.skin();
    let skinned_mesh = renderer.add_skinned_mesh(&fx.indices, &gpu_skin, fx.rest_bounds);
    let regular_mesh = add_regular(&mut renderer, &cpu_skinned_builder(&fx, &identity_bones));

    let mut view = view_for(&mut renderer, w, h);
    // Control: the handle is valid — on a regular mesh it draws magenta.
    view.draws.push(Draw {
        mesh: regular_mesh,
        material: custom_mat,
        model: Mat4::IDENTITY,
    });
    let regular_centre = centre_mean(&render(&mut renderer, &view), w, h, 3, 2);
    assert!(
        is_magenta(regular_centre),
        "control: custom handle did not draw magenta on a regular mesh: {regular_centre:?}"
    );

    view.draws[0].mesh = skinned_mesh;
    view.draws[0].material = custom_mat;
    let skinned_custom = render(&mut renderer, &view);
    let custom_centre = centre_mean(&skinned_custom, w, h, 3, 2);
    assert!(
        !is_magenta(custom_centre),
        "skinned mesh drew through the custom pipeline: {custom_centre:?}"
    );
    view.draws[0].material = plain_mat;
    let skinned_plain = render(&mut renderer, &view);
    assert_eq!(
        skinned_custom, skinned_plain,
        "skinned+custom frame differs from the plain skinned frame (the handle was not ignored)"
    );
}

/// A transparent skinned draw joins the sorted transparent phase through
/// the skinned transparent pipeline and blends like its CPU control.
#[test]
fn skinned_transparent_draw_renders_like_control() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let ghost_mat = renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.9, 0.15, 0.1, 1.0])
            .rough(0.9)
            .faded(0.35),
    );
    let backdrop_mat = lit_mat(&mut renderer, [0.35, 0.45, 0.8, 1.0]);
    let fx = box_fixture(Vec3::new(8.0, 8.0, 8.0));
    let pose_bones = bones(Mat4::translation(Vec3::new(0.0, 6.0, 0.0)));
    let mut gpu_skin = make_skin(&renderer, &fx, &pose_bones);
    gpu_skin.skin();
    let skinned_mesh = renderer.add_skinned_mesh(
        &fx.indices,
        &gpu_skin,
        posed_bounds(&fx, Vec3::new(0.0, 6.0, 0.0)),
    );
    let cpu_mesh = add_regular(&mut renderer, &cpu_skinned_builder(&fx, &pose_bones));
    let backdrop = add_box(&mut renderer, Vec3::new(8.0, 40.0, 40.0));

    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh: backdrop,
        material: backdrop_mat,
        model: Mat4::translation(Vec3::new(-30.0, 0.0, 0.0)),
    });
    view.draws.push(Draw {
        mesh: skinned_mesh,
        material: ghost_mat,
        model: Mat4::IDENTITY,
    });
    let gpu_frame = render(&mut renderer, &view);
    view.draws[1].mesh = cpu_mesh;
    let cpu_frame = render(&mut renderer, &view);
    assert_close(
        &gpu_frame,
        &cpu_frame,
        w,
        h,
        "transparent skinned vs CPU control",
    );

    // The ghost really rendered: without it the centre is the backdrop.
    view.draws.truncate(1);
    let backdrop_only = render(&mut renderer, &view);
    let ghost = differing_pixels(&gpu_frame, &backdrop_only);
    eprintln!(
        "transparent skinned vs backdrop-only differing_pixels={ghost}/{}",
        w * h
    );
    assert!(
        ghost > 100,
        "the transparent skinned draw did not render over the backdrop ({ghost} differing pixels)"
    );
}

/// With SSAO on, the depth pre-pass runs the skinned-layout variant: the
/// posed skinned draw occludes the wall behind it in the resolve exactly
/// like its CPU control (and the frame matches).
#[test]
fn skinned_mesh_in_depth_prepass_matches_control() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    renderer.ssao_enabled = true;
    renderer.ssao_radius = 48.0;
    renderer.ssao_intensity = 1.0;
    let wall_mat = lit_mat(&mut renderer, [0.7, 0.7, 0.72, 1.0]);
    let skin_mat = lit_mat(&mut renderer, [0.85, 0.3, 0.15, 1.0]);
    let wall = add_box(&mut renderer, Vec3::new(5.0, 60.0, 40.0));
    let fx = box_fixture(Vec3::new(8.0, 8.0, 8.0));
    let pose_bones = bones(Mat4::translation(Vec3::new(0.0, 10.0, 2.0)));
    let mut gpu_skin = make_skin(&renderer, &fx, &pose_bones);
    gpu_skin.skin();
    let skinned_mesh = renderer.add_skinned_mesh(
        &fx.indices,
        &gpu_skin,
        posed_bounds(&fx, Vec3::new(0.0, 10.0, 2.0)),
    );
    let cpu_mesh = add_regular(&mut renderer, &cpu_skinned_builder(&fx, &pose_bones));

    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh: wall,
        material: wall_mat,
        model: Mat4::IDENTITY,
    });
    view.draws.push(Draw {
        mesh: skinned_mesh,
        material: skin_mat,
        model: Mat4::translation(Vec3::new(20.0, 0.0, 0.0)),
    });
    let gpu_frame = render(&mut renderer, &view);
    view.draws[1].mesh = cpu_mesh;
    let cpu_frame = render(&mut renderer, &view);
    assert_close(
        &gpu_frame,
        &cpu_frame,
        w,
        h,
        "SSAO pre-pass skinned vs CPU control",
    );

    // Sanity: the SSAO frame actually differs from the SSAO-off frame, so
    // the pre-pass ran (the comparison above was not vacuous).
    renderer.ssao_enabled = false;
    view.draws[1].mesh = skinned_mesh;
    let no_ssao = render(&mut renderer, &view);
    let diff = differing_pixels(&gpu_frame, &no_ssao);
    eprintln!("SSAO-on vs SSAO-off differing_pixels={diff}/{}", w * h);
    assert!(
        diff > 20,
        "SSAO made no difference — the depth pre-pass did not run ({diff} differing pixels)"
    );
}

/// Empty indices register a valid mesh whose draws issue nothing (the
/// frame renders the rest of the scene undisturbed).
#[test]
fn skinned_mesh_with_empty_indices_draws_nothing() {
    let (w, h) = (64u32, 48u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let mat = lit_mat(&mut renderer, [0.85, 0.3, 0.15, 1.0]);
    let fx = box_fixture(Vec3::new(8.0, 8.0, 8.0));
    let identity_bones = bones(Mat4::IDENTITY);
    let mut gpu_skin = make_skin(&renderer, &fx, &identity_bones);
    gpu_skin.skin();
    let empty_mesh = renderer.add_skinned_mesh(&[], &gpu_skin, fx.rest_bounds);
    assert_eq!(renderer.meshes[empty_mesh as usize].index_count, 0);
    let solid_mesh = add_box(&mut renderer, Vec3::new(8.0, 8.0, 8.0));

    let mut view = view_for(&mut renderer, w, h);
    view.draws.push(Draw {
        mesh: solid_mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let alone = render(&mut renderer, &view);
    view.draws.push(Draw {
        mesh: empty_mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let with_empty = render(&mut renderer, &view);
    assert_eq!(
        alone, with_empty,
        "an empty-index skinned draw changed the frame"
    );
}
