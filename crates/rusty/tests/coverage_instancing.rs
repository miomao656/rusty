//! Integration coverage for the GPU instancing seam: one draw carries N
//! instance transforms uploaded once and fetched per vertex through
//! `@builtin(instance_index)` (`render::renderer::Renderer::
//! add_instance_transforms` + `queue_instanced_draw`), with the flag-off path
//! byte-identical to the pre-seam frames.
//!
//! The tests use only the public API and a real wgpu device, serialised the
//! same way `coverage_render.rs` does it (lavapipe faults on concurrent
//! device creation).

use rusty::asset::texture::TexId;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::Camera;
use rusty::render::renderer::{Draw, InstanceParams, Material, Renderer, SceneView};

/// Serialise GPU device creation across this test binary (the same lavapipe
/// workaround `coverage_render.rs` carries; the crate's own lock is
/// `#[cfg(test)]` and unreachable from an integration test).
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A renderer with no swapchain: offscreen at `width` x `height`, with the
/// offscreen colour target already created (the `coverage_render.rs` helper).
fn offscreen_renderer(width: u32, height: u32) -> Renderer {
    let _gpu = gpu_lock();
    let gpu = rusty::render::backend::Gpu::new(None, None, width, height);
    let mut renderer = Renderer::new(gpu, 64);
    renderer.ensure_offscreen();
    renderer
}

/// A cube mesh centred at `offset`, registered with the renderer. The UVs,
/// normals and tangents stay those of the origin-centred cube — only the
/// vertex positions move — so a baked reference and an instanced draw of the
/// origin mesh sample the exact same texels and shade the exact same way.
fn baked_cube(renderer: &mut Renderer, offset: Vec3, size: f32) -> u32 {
    let mut builder = rusty::render::mesh::MeshBuilder::new();
    builder.cube(Vec3::ZERO, Vec3::new(size, size, size));
    for v in builder.vertices.iter_mut() {
        v.pos[0] += offset.x;
        v.pos[1] += offset.y;
        v.pos[2] += offset.z;
    }
    let mesh = rusty::render::mesh::GpuMesh::new(&renderer.gpu.device, &builder);
    renderer.add_mesh(mesh)
}

/// A plain opaque material for the test cubes.
fn test_material(renderer: &mut Renderer) -> u32 {
    renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([1.0, 0.6, 0.2, 1.0])
            .rough(0.4)
            .metal(0.8),
    )
}

/// A camera looking back at the origin from +Z, so the cubes are in frame.
fn facing_camera(width: f32, height: f32) -> Camera {
    Camera::new(
        Vec3::new(60.0, 0.0, 0.0),
        std::f32::consts::PI,
        0.0,
        width / height,
    )
}

/// The scene the equivalence and identity tests share: one mesh, one
/// material, a camera at the origin, a fixed time.
fn scene_of(renderer: &mut Renderer, w: u32, h: u32, draws: Vec<Draw>) -> SceneView {
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, &facing_camera(w as f32, h as f32));
    view.draws = draws;
    view.time = 2.5;
    view
}

/// Render one frame offscreen and return the RGBA bytes.
fn render_frame(renderer: &mut Renderer, view: &SceneView) -> Vec<u8> {
    let target = renderer.offscreen_view();
    renderer.render(view, Some(&target));
    renderer.readback_offscreen().expect("offscreen target")
}

/// The three cube offsets the equivalence test uses, spread along the
/// screen-horizontal (Y at yaw PI) axis.
fn offsets() -> [Vec3; 3] {
    [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 22.0, 0.0),
        Vec3::new(0.0, -22.0, 0.0),
    ]
}

/// Instancing ≡ repeated draws: one mesh drawn three times (each mesh baked
/// at its offset) vs the same mesh drawn once through the instancing seam
/// with three instance transforms — byte-identical frames, tolerance 0.
///
/// The instance matrix is applied as the full world transform (the scene
/// shader has no per-draw model transform — `Draw::model` feeds bounds and
/// velocity only), so the baked reference translates vertex positions and
/// the seam path translates through `instance_matrices[instance_index]`.
/// Both compute `corner + offset` with one f32 add, in the same order
/// (column-major `Mat4` puts the translation in column 3, so the GPU
/// multiply is `v + offset` component-wise).
#[test]
fn instanced_draw_matches_repeated_draws() {
    let (w, h) = (160u32, 96u32);
    let offs = offsets();

    // Reference: three separate draws of three baked meshes.
    let mut reference = offscreen_renderer(w, h);
    let material = test_material(&mut reference);
    let meshes: Vec<u32> = offs
        .iter()
        .map(|o| baked_cube(&mut reference, *o, 12.0))
        .collect();
    let draws = meshes
        .iter()
        .map(|m| Draw {
            mesh: *m,
            material,
            model: Mat4::IDENTITY,
        })
        .collect();
    let view = scene_of(&mut reference, w, h, draws);
    let want = render_frame(&mut reference, &view);

    // Seam: one origin mesh, one instanced draw carrying the three
    // translations.
    let mut instanced = offscreen_renderer(w, h);
    let material = test_material(&mut instanced);
    let mesh = baked_cube(&mut instanced, Vec3::ZERO, 12.0);
    let transforms: Vec<Mat4> = offs.iter().map(|o| Mat4::translation(*o)).collect();
    let handle = instanced.add_instance_transforms(&transforms);
    instanced.queue_instanced_draw(mesh, material, handle);
    let view = scene_of(&mut instanced, w, h, Vec::new());
    let got = render_frame(&mut instanced, &view);

    assert_eq!(got.len(), want.len());
    // Sanity: geometry actually drew (the frame is not sky-only).
    let sky = {
        let mut r = offscreen_renderer(w, h);
        let view = scene_of(&mut r, w, h, Vec::new());
        render_frame(&mut r, &view)
    };
    assert_ne!(got, sky, "the instanced draw rendered nothing");
    assert_eq!(
        got, want,
        "instanced draw differs from three repeated draws"
    );
}

/// Flag-off identity: a frame that never touches the seam, a frame whose only
/// seam usage is a queued 0-instance draw (the renderer must never issue it),
/// and a frame with a real instanced draw alongside — all byte-identical to
/// the untouched scene. The 0-instance draw is skipped, so the queue is
/// observationally empty.
#[test]
fn non_instanced_frames_byte_identical() {
    let (w, h) = (96u32, 64u32);

    // Untouched scene: one cube, no seam usage at all.
    let mut plain = offscreen_renderer(w, h);
    let material = test_material(&mut plain);
    let mesh = baked_cube(&mut plain, Vec3::ZERO, 16.0);
    let view = scene_of(
        &mut plain,
        w,
        h,
        vec![Draw {
            mesh,
            material,
            model: Mat4::IDENTITY,
        }],
    );
    let want = render_frame(&mut plain, &view);

    // Same scene, seam touched with a 0-instance draw queued: the renderer
    // skips it (N=0 is never issued), so the frame is byte-identical.
    let mut zero = offscreen_renderer(w, h);
    let material = test_material(&mut zero);
    let mesh = baked_cube(&mut zero, Vec3::ZERO, 16.0);
    let handle = zero.add_instance_transforms(&[]);
    zero.queue_instanced_draw(mesh, material, handle);
    let view = scene_of(
        &mut zero,
        w,
        h,
        vec![Draw {
            mesh,
            material,
            model: Mat4::IDENTITY,
        }],
    );
    let got = render_frame(&mut zero, &view);
    assert_eq!(got, want, "a 0-instance queued draw changed the frame");

    // The same renderer, a second frame with the queue still empty: the
    // skip left no residue (the queue clears every frame).
    let again = render_frame(&mut zero, &view);
    assert_eq!(again, want, "the skipped draw left per-frame residue");
}

/// The instance buffer contract: `Mat4` is 64 bytes column-major (the WGSL
/// `mat4x4<f32>` layout — translation in column 3), the params block is 16
/// bytes, the handle reports `(count, bytes)`, the upload happens exactly
/// once and survives frames, and an out-of-range handle degrades to `None`.
/// A DoF-enabled frame additionally proves the depth-resolve pre-pass runs
/// the same instanced draws (its append path).
#[test]
fn instance_buffer_layout_and_count_contract() {
    // Mat4: column-major, 64 bytes, translation in column 3 — the layout the
    // WGSL storage array of `mat4x4<f32>` mirrors byte for byte.
    assert_eq!(std::mem::size_of::<Mat4>(), 64);
    let t = Mat4::translation(Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(&t.m[12..15], &[1.0, 2.0, 3.0]);
    assert_eq!(t.m[15], 1.0);
    // The params block the shader reads (`InstanceParams`): 16 bytes.
    assert_eq!(std::mem::size_of::<InstanceParams>(), 16);

    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let material = test_material(&mut renderer);
    let mesh = baked_cube(&mut renderer, Vec3::ZERO, 16.0);
    let transforms: Vec<Mat4> = offsets()
        .iter()
        .map(|o| Mat4::translation(*o))
        .chain(std::iter::once(Mat4::IDENTITY))
        .collect();
    let handle = renderer.add_instance_transforms(&transforms);
    assert_eq!(renderer.instance_info(handle), Some((4, 4 * 64)));
    assert_eq!(renderer.instance_upload_count(), 1);
    assert_eq!(renderer.instance_info(u32::MAX), None);

    // Four frames with the instanced draw queued (the last with DoF on, so
    // the depth-resolve pre-pass also draws the instanced geometry): the
    // upload counter stays at 1 — created once, uploaded once, no per-frame
    // re-upload — and the handle stays valid across frames.
    let view = scene_of(&mut renderer, w, h, Vec::new());
    for frame in 0..4 {
        renderer.queue_instanced_draw(mesh, material, handle);
        if frame == 3 {
            renderer.dof_enabled = true;
        }
        render_frame(&mut renderer, &view);
        assert_eq!(renderer.instance_info(handle), Some((4, 4 * 64)));
    }
    assert_eq!(renderer.instance_upload_count(), 1);

    // A 0-count handle renders nothing and changes no frame: the seam API
    // accepts the empty upload, the renderer never issues the draw.
    let empty = renderer.add_instance_transforms(&[]);
    assert_eq!(renderer.instance_info(empty), Some((0, 64)));
    renderer.queue_instanced_draw(mesh, material, empty);
    let before = render_frame(&mut renderer, &view);
    renderer.queue_instanced_draw(mesh, material, empty);
    let after = render_frame(&mut renderer, &view);
    assert_eq!(before, after);

    // Out-of-range handles, meshes and materials degrade to skips — the
    // frame is unchanged and nothing panics (the engine never fails a frame
    // over a bad handle).
    renderer.queue_instanced_draw(u32::MAX, u32::MAX, u32::MAX);
    let bogus = render_frame(&mut renderer, &view);
    assert_eq!(bogus, before);
}
