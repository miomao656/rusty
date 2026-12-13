//! Integration coverage for GPU frustum culling: the GPU cull's visible
//! index set equals the CPU frustum test's, indirect draws are
//! pixel-identical to direct draws, and culled draws contribute nothing.
//!
//! The tests build a real offscreen [`Gpu`] under `gpu_lock` (lavapipe
//! segfaults on concurrent device creation) and read the cull records back
//! through [`GpuCull::visible_draws`], the same readback seam the
//! equivalence tests in `coverage_compute.rs` use. The pixel tests render
//! through the public [`Renderer`] surface and compare full readbacks: the
//! expected tolerance is zero — the scene is opaque, separated and
//! depth-resolved, so the indirect path must reproduce the direct path's
//! frame exactly.

use rusty::asset::texture::TexId;
use rusty::engine::Capabilities;
use rusty::math::{Aabb, Mat4, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::camera::Frustum;
use rusty::render::cull::GpuCull;
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::renderer::{Draw, Material, Renderer, SceneView};

/// Serialise GPU device creation across this test binary (same workaround as
/// the other coverage files; the crate's own lock is `#[cfg(test)]`).
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The adapter's real compute limits, shaped into the `Capabilities` the
/// pass clamps its workgroup size against.
fn compute_caps(gpu: &Gpu) -> Capabilities {
    let limits = gpu.adapter.limits();
    Capabilities {
        compute: true,
        max_compute_workgroup_size: Vec3::new(
            limits.max_compute_workgroup_size_x as f32,
            limits.max_compute_workgroup_size_y as f32,
            limits.max_compute_workgroup_size_z as f32,
        ),
        ..Default::default()
    }
}

/// A renderer with no swapchain: offscreen at `width` x `height`, with the
/// offscreen colour target already created (the `coverage_render.rs`
/// pattern; the renderer is never resized).
fn offscreen_renderer(width: u32, height: u32) -> Renderer {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, width, height);
    let mut renderer = Renderer::new(gpu, 64);
    renderer.ensure_offscreen();
    renderer
}

/// Sum of the absolute BGRA values of a readback buffer, as a coarse "is
/// there anything on screen" measure.
fn brightness(bytes: &[u8]) -> u64 {
    bytes.iter().map(|b| *b as u64).sum()
}

/// The seeded equivalence scene: a camera at the origin looking down +X
/// (the engine's yaw-0 forward) and one box per cull outcome — in front
/// (visible), behind (culled by the near plane), far off to the side
/// (culled by a side plane), beyond the far plane (culled) and straddling
/// the near plane (visible — the AABB test is inclusive). Every decision is
/// strictly away from a plane boundary except the straddler, which is a
/// clean intersection, so the two paths cannot disagree on a rounding edge.
fn seeded_draws() -> Vec<(Aabb, u32)> {
    let at = |lo: [f32; 3], hi: [f32; 3]| {
        (
            Aabb::new(
                Vec3::new(lo[0], lo[1], lo[2]),
                Vec3::new(hi[0], hi[1], hi[2]),
            ),
            36u32,
        )
    };
    vec![
        at([10.0, -1.0, -1.0], [20.0, 1.0, 1.0]), // 0: in front — visible
        at([-20.0, -1.0, -1.0], [-10.0, 1.0, 1.0]), // 1: behind — culled
        at([15.0, 5000.0, -1.0], [25.0, 5002.0, 1.0]), // 2: far off to the side — culled
        at([9000.0, -1.0, -1.0], [9100.0, 1.0, 1.0]), // 3: beyond the far plane — culled
        at([0.1, -0.5, -0.5], [1.0, 0.5, 0.5]),   // 4: straddles the near plane — visible
        at([40.0, -2.0, 30.0], [44.0, 2.0, 34.0]), // 5: in front, off-axis — visible
    ]
}

/// A scene of separated cubes — `front` positions in front of the camera,
/// `behind` behind it. One unit cube mesh (scaled 6), a distinct tint per
/// draw so a dropped or duplicated draw changes pixels, all opaque
/// (alpha 1.0): the depth test resolves every pixel, so frames are exact
/// regardless of draw order.
fn cube_scene(
    renderer: &mut Renderer,
    w: u32,
    h: u32,
    front: &[[f32; 3]],
    behind: &[[f32; 3]],
) -> SceneView {
    let mut mb = MeshBuilder::new();
    mb.cube(Vec3::ZERO, Vec3::ONE * 6.0);
    let mesh = renderer.add_mesh(GpuMesh::new(&renderer.gpu.device, &mb));
    let tints = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];
    let mut draws = Vec::new();
    for (i, pos) in front.iter().chain(behind.iter()).enumerate() {
        let material =
            renderer.add_material(Material::new(TexId::Rock).tinted(tints[i % tints.len()]));
        draws.push(Draw {
            mesh,
            material,
            model: Mat4::translation(Vec3::new(pos[0], pos[1], pos[2])),
        });
    }
    SceneView {
        camera: Camera::new(Vec3::ZERO, 0.0, 0.0, w as f32 / h as f32),
        sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
        fog_color: [0.42, 0.46, 0.52],
        fog_density: 0.00011,
        draws,
        shadow_draws: Vec::new(),
        lights: Vec::new(),
        time: 0.0,
    }
}

/// Render `view` into the offscreen target and read the frame back.
fn render(renderer: &mut Renderer, view: &SceneView) -> Vec<u8> {
    let target = renderer.offscreen_view();
    renderer.render(view, Some(&target));
    renderer.readback_offscreen().expect("offscreen target")
}

/// The GPU cull's visible index set equals the CPU frustum test's exactly —
/// same draws, same order (the shader writes one record per draw slot and
/// the readback preserves it) — on a seeded scene with every cull outcome
/// present.
#[test]
fn gpu_cull_matches_the_cpu_frustum_test() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let caps = compute_caps(&gpu);
    let cam = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
    let vp = cam.view_proj();
    let draws = seeded_draws();

    let mut cull = GpuCull::new(&gpu.device, &gpu.queue, &caps);
    cull.run(vp, &draws);
    let gpu_visible = cull.visible_draws();

    // The CPU oracle: the same frustum the uniform is built from
    // (`Frustum::from_view_proj`), tested against the same boxes.
    let frustum = Frustum::from_view_proj(vp);
    let cpu_visible: Vec<u32> = draws
        .iter()
        .enumerate()
        .filter(|(_, (b, _))| frustum.intersects_aabb(b))
        .map(|(i, _)| i as u32)
        .collect();

    // Exact index-set equality, draw order preserved.
    assert_eq!(gpu_visible, cpu_visible);
    // Non-vacuous: the scene carries every outcome, and the two paths
    // agree on the same three draws.
    assert_eq!(cpu_visible, vec![0, 4, 5]);
    assert!(gpu_visible.len() < draws.len(), "nothing was culled");
}

/// A rendered scene with the cull on draws pixel-identically to the same
/// scene with the cull off (direct draws): the visible set is the whole
/// set, and the expected tolerance is zero — the frames must be equal byte
/// for byte.
#[test]
fn indirect_draws_are_pixel_identical_to_direct() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    // The knob is off by default: the pre-culling path is the baseline.
    assert!(!renderer.cull_enabled);
    let view = cube_scene(
        &mut renderer,
        w,
        h,
        &[
            [30.0, 0.0, 0.0],
            [45.0, 8.0, 0.0],
            [45.0, -8.0, 0.0],
            [60.0, 0.0, 8.0],
        ],
        &[],
    );

    let direct = render(&mut renderer, &view);
    assert!(brightness(&direct) > 0, "the scene frame is black");

    renderer.cull_enabled = true;
    let indirect = render(&mut renderer, &view);
    assert_eq!(
        direct, indirect,
        "indirect draws are not pixel-identical to direct draws"
    );
    // The same visible set: nothing was culled, so the equality above is
    // the whole-set equality the card asks for.
    assert_eq!(renderer.cull.visible_draws(), vec![0, 1, 2, 3]);
}

/// A scene where half the draws are behind the camera: the culled frame
/// (culling on, all draws in) equals the frame with only the visible half
/// drawn directly — the culled draws contribute nothing — and the readback
/// shows exactly the behind-camera half was culled.
#[test]
fn culled_draws_contribute_nothing() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut view = cube_scene(
        &mut renderer,
        w,
        h,
        &[[30.0, 0.0, 0.0], [45.0, -6.0, 0.0]],
        &[[(-25.0), 0.0, 0.0], [-40.0, 6.0, 0.0]],
    );
    let all = std::mem::take(&mut view.draws);

    // The culled frame: culling on, all four draws in.
    renderer.cull_enabled = true;
    view.draws = all.clone();
    let culled = render(&mut renderer, &view);
    let visible = renderer.cull.visible_draws();
    assert_eq!(visible, vec![0, 1], "the visible set is not the front half");
    let culled_indices: Vec<u32> = (0..all.len() as u32)
        .filter(|i| !visible.contains(i))
        .collect();
    assert_eq!(
        culled_indices,
        vec![2, 3],
        "the behind-camera draws were not culled"
    );
    assert!(brightness(&culled) > 0, "the scene frame is black");

    // The reference frame: the visible half drawn directly.
    renderer.cull_enabled = false;
    view.draws = all.iter().take(2).copied().collect();
    let direct = render(&mut renderer, &view);
    assert_eq!(
        culled, direct,
        "culled draws contributed pixels the visible-only frame lacks"
    );
}
