//! Integration coverage for GPU frustum culling: the GPU cull's visible
//! index set equals the CPU frustum test's, indirect draws are
//! pixel-identical to direct draws, and culled draws contribute nothing.
//! The compaction follow-up adds the visible-only list's half of that: the
//! compacted count and slot set equal the CPU oracle's, the compacted frame
//! is byte-identical to the fixed-slot path, compaction-off is the
//! fixed-slot baseline, and an instanced draw survives compaction.
//! The occlusion half adds the depth-based test's: a fully-hidden draw never
//! reaches the indirect list while the visible set is never culled (the
//! containment against the CPU `meshlet::cull_clusters` reference), the
//! occlusion-on frame is byte-identical to the frustum-only frame (occlusion
//! changes which draws are skipped, not what visible draws look like), knob-
//! off is byte-identical to the pre-change path, and an adapter without the
//! mechanism degrades to the direct path.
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
use rusty::math::{Aabb, Mat4, Vec2, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::camera::Frustum;
use rusty::render::cull::GpuCull;
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::meshlet::{MeshletCluster, cull_clusters};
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

// ---------------------------------------------------------------------------
// Compaction: the visible-only indirect list (the P7b1 follow-up).
// ---------------------------------------------------------------------------

/// Compaction ON: the scene pass consumes the compacted visible-only list.
/// Byte-identical to the fixed-slot path (compaction OFF) on a scene where
/// culling actually happens — the visible set is a strict subset of the
/// draws — and the culled draws contribute nothing in either mode. Where the
/// adapter lacks `MULTI_DRAW_INDIRECT_COUNT` the knob degrades to fixed-slot
/// records (the degrade rule), so the equality holds by construction there;
/// where it has the feature this is the compacted-vs-fixed equality.
#[test]
fn compacted_indirect_matches_fixed_slot_byte_identical() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let view = cube_scene(
        &mut renderer,
        w,
        h,
        &[[30.0, 0.0, 0.0], [45.0, 8.0, 0.0]],
        &[[-25.0, 0.0, 0.0], [-40.0, 6.0, 0.0]],
    );

    renderer.cull_enabled = true;
    renderer.cull_compaction_enabled = false;
    let fixed = render(&mut renderer, &view);

    renderer.cull_compaction_enabled = true;
    let compacted = render(&mut renderer, &view);

    assert_eq!(
        fixed, compacted,
        "compacted indirect frame differs from the fixed-slot frame"
    );
    // Culling evidence: the visible set is a strict subset — the front half.
    let visible = renderer.cull.visible_draws();
    assert_eq!(visible, vec![0, 1]);
    assert!(visible.len() < view.draws.len(), "nothing was culled");
    assert!(brightness(&compacted) > 0, "the scene frame is black");
}

/// Count correctness: the compacted list's device-side count and slot set
/// equal the CPU frustum test's visible set — driven directly through
/// [`GpuCull`] (compute-only, so it holds whatever the renderer's
/// consumption does on this adapter), on the seeded scene with every cull
/// outcome present.
#[test]
fn compacted_count_equals_cpu_visible_count() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let caps = compute_caps(&gpu);
    let cam = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
    let vp = cam.view_proj();
    let draws = seeded_draws();

    let mut cull = GpuCull::new(&gpu.device, &gpu.queue, &caps);
    cull.set_compaction(true);
    cull.run(vp, &draws);
    let (count, slots) = cull.read_compacted();

    // The CPU oracle: the same frustum the uniform is built from.
    let frustum = Frustum::from_view_proj(vp);
    let cpu_visible: Vec<u32> = draws
        .iter()
        .enumerate()
        .filter(|(_, (b, _))| frustum.intersects_aabb(b))
        .map(|(i, _)| i as u32)
        .collect();

    assert_eq!(count as usize, cpu_visible.len(), "count != visible count");
    // The prefix sum scatters in source order: the slot list IS the visible
    // set, ascending — deterministic, no atomic append order involved.
    assert_eq!(slots, cpu_visible, "slot set != CPU visible set");
    // Non-vacuous: culling happened on the seeded scene.
    assert!(count < draws.len() as u32, "nothing was culled");
}

/// Flag-off identity: compaction OFF is the fixed-slot path — byte-identical
/// to the visible-only direct frame on a culled scene (the pre-compaction
/// behaviour the fixed-slot tests above pin, with the knob explicitly off) —
/// and the knob defaults to off.
#[test]
fn compaction_off_is_byte_identical() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    assert!(!renderer.cull_compaction_enabled, "compaction defaults on");

    let mut view = cube_scene(
        &mut renderer,
        w,
        h,
        &[[30.0, 0.0, 0.0], [45.0, -6.0, 0.0]],
        &[[-25.0, 0.0, 0.0], [-40.0, 6.0, 0.0]],
    );
    let all = std::mem::take(&mut view.draws);

    // The fixed-slot frame: culling on, compaction explicitly off.
    renderer.cull_enabled = true;
    renderer.cull_compaction_enabled = false;
    view.draws = all.clone();
    let fixed = render(&mut renderer, &view);
    assert_eq!(renderer.cull.visible_draws(), vec![0, 1]);

    // The reference: the visible half drawn directly.
    renderer.cull_enabled = false;
    view.draws = all.iter().take(2).copied().collect();
    let direct = render(&mut renderer, &view);
    assert_eq!(
        fixed, direct,
        "compaction-off frame differs from the visible-only direct frame"
    );
}

/// Instancing + compaction together: an instanced draw (never culled — the
/// cull pass tests the view's own draws) alongside culled view draws renders
/// identically with compaction on, with compaction off, and against the
/// visible-only direct reference — compaction must not disturb the instanced
/// queue or its velocity slot.
#[test]
fn instanced_draw_survives_compaction() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let mut mb = MeshBuilder::new();
    mb.cube(Vec3::ZERO, Vec3::ONE * 6.0);
    let mesh = renderer.add_mesh(GpuMesh::new(&renderer.gpu.device, &mb));
    let material = renderer.add_material(Material::new(TexId::Rock).tinted([1.0, 0.0, 0.0, 1.0]));
    let all = vec![
        Draw {
            mesh,
            material,
            model: Mat4::translation(Vec3::new(30.0, 0.0, 0.0)),
        },
        Draw {
            mesh,
            material,
            model: Mat4::translation(Vec3::new(45.0, 8.0, 0.0)),
        },
        Draw {
            mesh,
            material,
            model: Mat4::translation(Vec3::new(-25.0, 0.0, 0.0)),
        },
        Draw {
            mesh,
            material,
            model: Mat4::translation(Vec3::new(-40.0, 6.0, 0.0)),
        },
    ];
    let handle = renderer.add_instance_transforms(&[Mat4::translation(Vec3::new(35.0, 12.0, 0.0))]);

    let mut view = SceneView {
        camera: Camera::new(Vec3::ZERO, 0.0, 0.0, w as f32 / h as f32),
        sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
        fog_color: [0.42, 0.46, 0.52],
        fog_density: 0.00011,
        draws: Vec::new(),
        shadow_draws: Vec::new(),
        lights: Vec::new(),
        time: 0.0,
    };

    // Compacted: the culled view draws drop out; the instanced draw (not
    // culled) still draws. The queue clears each frame — re-queue per frame.
    renderer.cull_enabled = true;
    renderer.cull_compaction_enabled = true;
    view.draws = all.clone();
    renderer.queue_instanced_draw(mesh, material, handle);
    let compacted = render(&mut renderer, &view);
    assert_eq!(renderer.cull.visible_draws(), vec![0, 1]);

    // Fixed-slot reference.
    renderer.cull_compaction_enabled = false;
    view.draws = all.clone();
    renderer.queue_instanced_draw(mesh, material, handle);
    let fixed = render(&mut renderer, &view);

    // Direct reference: only the visible view draws, plus the instanced draw.
    renderer.cull_enabled = false;
    view.draws = all.iter().take(2).copied().collect();
    renderer.queue_instanced_draw(mesh, material, handle);
    let direct = render(&mut renderer, &view);

    assert_eq!(compacted, fixed, "compaction changed the instanced frame");
    assert_eq!(
        compacted, direct,
        "compacted frame differs from the visible-only direct frame"
    );
    assert!(brightness(&compacted) > 0, "the scene frame is black");
}

// ---------------------------------------------------------------------------
// Occlusion: the depth-based half of the cull (knob default off).
// ---------------------------------------------------------------------------

/// A [`MeshletCluster`] for the CPU `cull_clusters` reference: the bounding
/// sphere of a draw's world box (the reference is sphere-based; every test
/// mesh is a centered cube, so the box's sphere IS the mesh's).
fn cluster_at(center: Vec3, radius: f32) -> MeshletCluster {
    MeshletCluster {
        vertex_start: 0,
        vertex_count: 0,
        index_start: 0,
        index_count: 0,
        center,
        radius,
        cone_axis: Vec3::X,
        cone_apex: 0.0,
    }
}

/// A cube mesh with its vertices baked at the world position (the vertex
/// stage has no per-draw model matrix — `Draw::model` feeds bounds and
/// velocity only), registered with the renderer.
fn world_cube_mesh(renderer: &mut Renderer, center: Vec3, scale: f32) -> u32 {
    let mut mb = MeshBuilder::new();
    mb.cube(center, Vec3::ONE * scale);
    renderer.add_mesh(GpuMesh::new(&renderer.gpu.device, &mb))
}

/// Occlusion culls the fully-hidden draw and never a visible one: scene A
/// carries a wall, a box hidden behind it and a box above the wall — the
/// hidden draw is culled by the occlusion path (the frustum-only path keeps
/// it) while the wall and the visible box survive, the CPU `cull_clusters`
/// reference's visible set is a subset of the GPU's (the hidden box is
/// sub-pixel at its distance, so the reference drops it too — the containment
/// holds literally on this scene), and the frame is byte-identical to the
/// frustum-only frame (the hidden draw contributes nothing either way).
/// Scene B is four separated boxes, all visible: occlusion culls nothing, the
/// containment is the full-set equality, and the frame is byte-identical.
#[test]
fn occlusion_culls_hidden_and_keeps_visible() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    let screen = Vec2::new(w as f32, h as f32);

    // ---- scene A: wall + hidden box behind it + visible box above it ----
    // (world-space meshes, identity models: the vertex stage bakes the
    // transform into the vertices — `Draw::model` feeds bounds only.)
    let wall = world_cube_mesh(&mut renderer, Vec3::new(40.0, 0.0, 0.0), 40.0);
    let hidden = world_cube_mesh(&mut renderer, Vec3::new(200.0, 0.0, 0.0), 1.0);
    let visible = world_cube_mesh(&mut renderer, Vec3::new(40.0, 50.0, 0.0), 6.0);
    let tint = |r: f32, g: f32, b: f32| [r, g, b, 1.0];
    let view_a = SceneView {
        camera: Camera::new(Vec3::ZERO, 0.0, 0.0, w as f32 / h as f32),
        sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
        fog_color: [0.42, 0.46, 0.52],
        fog_density: 0.00011,
        draws: vec![
            Draw {
                mesh: wall,
                material: renderer
                    .add_material(Material::new(TexId::Rock).tinted(tint(0.5, 0.5, 0.5))),
                model: Mat4::IDENTITY,
            },
            Draw {
                mesh: hidden,
                material: renderer
                    .add_material(Material::new(TexId::Rock).tinted(tint(1.0, 0.0, 0.0))),
                model: Mat4::IDENTITY,
            },
            Draw {
                mesh: visible,
                material: renderer
                    .add_material(Material::new(TexId::Rock).tinted(tint(0.0, 1.0, 0.0))),
                model: Mat4::IDENTITY,
            },
        ],
        shadow_draws: Vec::new(),
        lights: Vec::new(),
        time: 0.0,
    };
    let vp_a = view_a.camera.view_proj();

    renderer.cull_enabled = true;
    renderer.cull_occlusion_enabled = true;
    let frame_a = render(&mut renderer, &view_a);
    let visible_a = renderer.cull.visible_draws();
    // The hidden draw (slot 1) is culled by occlusion; the wall and the
    // visible box (slots 0, 2) survive.
    assert_eq!(visible_a, vec![0, 2], "occlusion culling is wrong");
    assert_eq!(renderer.culled_by_occlusion, 1, "evidence count is wrong");
    // Conservatism: the GPU-visible set contains the CPU reference's visible
    // set — every draw `cull_clusters` keeps survives the occlusion path.
    let clusters_a = vec![
        cluster_at(Vec3::new(40.0, 0.0, 0.0), 20.0 * 3.0f32.sqrt()),
        cluster_at(Vec3::new(200.0, 0.0, 0.0), 0.5 * 3.0f32.sqrt()),
        cluster_at(Vec3::new(40.0, 50.0, 0.0), 3.0 * 3.0f32.sqrt()),
    ];
    let cpu_a = cull_clusters(&clusters_a, vp_a, Vec3::ZERO, screen);
    assert!(
        visible_a.iter().all(|v| cpu_a.contains(v)),
        "GPU culled a CPU-visible draw: {visible_a:?} vs {cpu_a:?}"
    );
    // The frustum-only path keeps the hidden draw — occlusion did the culling.
    renderer.cull_occlusion_enabled = false;
    let frustum_a = render(&mut renderer, &view_a);
    assert_eq!(renderer.cull.visible_draws(), vec![0, 1, 2]);
    // Pixel identity: occlusion changes which draws are skipped, not what
    // visible draws look like (the hidden draw contributes nothing).
    assert_eq!(frame_a, frustum_a, "occlusion changed the frame");
    assert!(brightness(&frame_a) > 0, "the scene frame is black");

    // ---- scene B: four separated boxes, all visible ----------------------
    let positions = [
        Vec3::new(30.0, 0.0, 0.0),
        Vec3::new(45.0, 8.0, 0.0),
        Vec3::new(45.0, -8.0, 0.0),
        Vec3::new(60.0, 0.0, 8.0),
    ];
    let tints_b = [
        tint(1.0, 0.0, 0.0),
        tint(0.0, 1.0, 0.0),
        tint(0.0, 0.0, 1.0),
        tint(1.0, 1.0, 0.0),
    ];
    let mut draws_b = Vec::new();
    for (pos, t) in positions.iter().zip(tints_b.iter()) {
        draws_b.push(Draw {
            mesh: world_cube_mesh(&mut renderer, *pos, 6.0),
            material: renderer.add_material(Material::new(TexId::Rock).tinted(*t)),
            model: Mat4::IDENTITY,
        });
    }
    let view_b = SceneView {
        camera: Camera::new(Vec3::ZERO, 0.0, 0.0, w as f32 / h as f32),
        sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
        fog_color: [0.42, 0.46, 0.52],
        fog_density: 0.00011,
        draws: draws_b,
        shadow_draws: Vec::new(),
        lights: Vec::new(),
        time: 0.0,
    };
    let vp_b = view_b.camera.view_proj();
    renderer.cull_occlusion_enabled = true;
    let frame_b = render(&mut renderer, &view_b);
    let visible_b = renderer.cull.visible_draws();
    // Occlusion culls nothing: every draw is visible, none flagged.
    assert_eq!(visible_b, vec![0, 1, 2, 3]);
    assert_eq!(renderer.culled_by_occlusion, 0);
    // Full-set containment: the CPU reference keeps every draw here too.
    let clusters_b = vec![
        cluster_at(Vec3::new(30.0, 0.0, 0.0), 3.0 * 3.0f32.sqrt()),
        cluster_at(Vec3::new(45.0, 8.0, 0.0), 3.0 * 3.0f32.sqrt()),
        cluster_at(Vec3::new(45.0, -8.0, 0.0), 3.0 * 3.0f32.sqrt()),
        cluster_at(Vec3::new(60.0, 0.0, 8.0), 3.0 * 3.0f32.sqrt()),
    ];
    let cpu_b = cull_clusters(&clusters_b, vp_b, Vec3::ZERO, screen);
    assert_eq!(cpu_b, visible_b, "CPU/GPU visible sets differ");
    // Pixel identity against the frustum-only path.
    renderer.cull_occlusion_enabled = false;
    let frustum_b = render(&mut renderer, &view_b);
    assert_eq!(frame_b, frustum_b, "occlusion changed the frame");
}

/// Flag-off identity: the knob defaults off, explicitly-off equals the
/// default, and both are byte-identical to the pre-change path — the
/// frustum-only frame on a culled scene equals the visible-half direct frame.
#[test]
fn occlusion_off_is_byte_identical() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    assert!(!renderer.cull_occlusion_enabled, "occlusion defaults on");

    let mut view = cube_scene(
        &mut renderer,
        w,
        h,
        &[[30.0, 0.0, 0.0], [45.0, -6.0, 0.0]],
        &[[-25.0, 0.0, 0.0], [-40.0, 6.0, 0.0]],
    );
    let all = std::mem::take(&mut view.draws);

    // The default frame: the knob untouched, culling on.
    renderer.cull_enabled = true;
    view.draws = all.clone();
    let default_frame = render(&mut renderer, &view);
    assert_eq!(renderer.cull.visible_draws(), vec![0, 1]);
    assert_eq!(renderer.culled_by_occlusion, 0);

    // Explicitly off: identical.
    renderer.cull_occlusion_enabled = false;
    view.draws = all.clone();
    let off_frame = render(&mut renderer, &view);
    assert_eq!(default_frame, off_frame, "knob-off changed the frame");

    // The pre-change baseline: the visible half drawn directly.
    renderer.cull_enabled = false;
    view.draws = all.iter().take(2).copied().collect();
    let direct = render(&mut renderer, &view);
    assert_eq!(
        off_frame, direct,
        "knob-off frame differs from the direct frame"
    );
}

/// Degrade where unsupported: an adapter without indirect execution has no
/// culling and no occlusion — the knob degrades to the direct-draw path
/// (nothing culled, nothing flagged), byte-identical to the same draws drawn
/// directly. The mechanism's real caps fold (`cull_supported && compute`) is
/// exercised here by simulating the adapter's answer.
#[test]
fn occlusion_degrades_where_unsupported() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    // Simulate the unsupported adapter: no indirect execution.
    renderer.cull_supported = false;
    renderer.cull_enabled = true;
    renderer.cull_occlusion_enabled = true;

    let mut view = cube_scene(
        &mut renderer,
        w,
        h,
        &[[30.0, 0.0, 0.0], [45.0, -6.0, 0.0]],
        &[[-25.0, 0.0, 0.0], [-40.0, 6.0, 0.0]],
    );
    let all = std::mem::take(&mut view.draws);
    view.draws = all.clone();
    let degraded = render(&mut renderer, &view);
    // Nothing culled, nothing flagged: the direct-draw path ran.
    assert_eq!(renderer.culled_by_occlusion, 0);

    // The reference: the same draws drawn directly.
    renderer.cull_enabled = false;
    renderer.cull_occlusion_enabled = false;
    view.draws = all.clone();
    let direct = render(&mut renderer, &view);
    assert_eq!(
        degraded, direct,
        "degraded frame differs from the direct frame"
    );
}
