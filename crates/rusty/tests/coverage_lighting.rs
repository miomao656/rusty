//! Integration coverage for clustered forward lighting: the clustered path
//! matches the fixed forward loop within 16 lights, is not clamped beyond
//! them, and the compute-built light lists equal the CPU cluster-grid
//! reference's.
//!
//! The tests build a real offscreen [`Gpu`] under `gpu_lock` (lavapipe
//! segfaults on concurrent device creation) and read the light lists back
//! through [`GpuLightGrid::cluster_lists`], the same readback seam the
//! equivalence tests in `coverage_compute.rs`/`coverage_cull.rs` use. The
//! pixel tests render through the public [`Renderer`] surface.
//!
//! Tolerance (per the task card): the clustered and forward paths run the
//! same per-light math in the same ascending-light-index order, so the
//! ≤16-light frames are expected **bit-identical**; the test asserts exact
//! equality. The one legitimate divergence source is the cluster grid's
//! centre-depth NDC extent (the CPU reference's approximation, mirrored by
//! the compute pass): a fragment inside a light's sphere but outside the
//! approximated tile range would be lit by the forward loop and missed by
//! the clustered one. That shell sits at the sphere's silhouette, where the
//! attenuation `1 - dist/radius` is zero, so it never moves a byte — the
//! exact assertion holds even with the lights close to their cubes (the
//! scenes run k = depth/radius down to ≈1.1, and the equality is exact).

use rusty::asset::texture::TexId;
use rusty::engine::Capabilities;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::cluster::{ClusterGrid, ClusterSettings};
use rusty::render::lightgrid::{ClusterLightData, GpuLightGrid, MAX_CLUSTERED_LIGHTS};
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::renderer::{Draw, Material, PointLightGpu, Renderer, SceneView};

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

/// Sum of the absolute byte values of a readback buffer — the coarse "is
/// there anything on screen" / "is it brighter" measure.
fn brightness(bytes: &[u8]) -> u64 {
    bytes.iter().map(|b| *b as u64).sum()
}

/// A point light at `pos` with the given radius, white-ish colour and the
/// given intensity.
fn light(pos: [f32; 3], radius: f32, intensity: f32) -> PointLightGpu {
    PointLightGpu {
        position: Vec3::new(pos[0], pos[1], pos[2]),
        radius,
        color: [1.0, 0.95, 0.85],
        intensity,
    }
}

/// The same light as a clustered-path record.
fn record(pos: [f32; 3], radius: f32, intensity: f32) -> ClusterLightData {
    ClusterLightData {
        position: [pos[0], pos[1], pos[2], radius],
        color: [1.0, 0.95, 0.85, intensity],
    }
}

/// A scene of separated cubes with `lights` point lights: one unit cube mesh
/// (30 units across — half-extent 15, the `front_light` face geometry) per
/// position, a distinct tint per draw, all opaque. The camera sits at the
/// origin looking down +X (the engine's yaw-0 forward).
fn cube_scene(
    renderer: &mut Renderer,
    w: u32,
    h: u32,
    cube_positions: &[[f32; 3]],
    lights: Vec<PointLightGpu>,
) -> SceneView {
    let mut mb = MeshBuilder::new();
    mb.cube(Vec3::ZERO, Vec3::ONE * 30.0);
    let mesh = renderer.add_mesh(GpuMesh::new(&renderer.gpu.device, &mb));
    // Bright multi-channel tints: a point light's diffuse term scales the
    // albedo, so single-channel tints would hide most of the contribution.
    let tints = [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 0.85, 0.7, 1.0],
        [0.7, 0.85, 1.0, 1.0],
        [1.0, 1.0, 0.75, 1.0],
    ];
    let draws: Vec<Draw> = cube_positions
        .iter()
        .enumerate()
        .map(|(i, pos)| Draw {
            mesh,
            material: renderer
                .add_material(Material::new(TexId::Rock).tinted(tints[i % tints.len()])),
            model: Mat4::translation(Vec3::new(pos[0], pos[1], pos[2])),
        })
        .collect();
    SceneView {
        camera: Camera::new(Vec3::ZERO, 0.0, 0.0, w as f32 / h as f32),
        sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
        fog_color: [0.42, 0.46, 0.52],
        fog_density: 0.00011,
        draws,
        shadow_draws: Vec::new(),
        lights,
        time: 0.0,
    }
}

/// Render `view` into the offscreen target and read the frame back.
fn render(renderer: &mut Renderer, view: &SceneView) -> Vec<u8> {
    let target = renderer.offscreen_view();
    renderer.render(view, Some(&target));
    renderer.readback_offscreen().expect("offscreen target")
}

/// A light `gap` in front of a cube's camera-facing face (the -X side),
/// nearly head-on with a small lateral offset, at k = depth/radius ≥ 4 —
/// the sub-pixel-shell regime the module doc documents. The caller picks the
/// radius so the light's depth stays ≥ 4× it.
fn front_light(face_x: f32, y: f32, z: f32, radius: f32, intensity: f32) -> PointLightGpu {
    let gap = radius * 0.6;
    light([face_x - gap, y, z], radius, intensity)
}

/// The four cube positions (30 units across, spread in y/z so they do not
/// overlap on screen) and the per-cube light radius. The lights sit in front
/// of the camera (positive view depth, so the clustered path does not cull
/// them as behind-camera) and close enough that their contribution is clearly
/// visible; exactness between the paths held down to k = depth/radius ≈ 1.1
/// (the cluster grid's centre-depth shell sits at the silhouette, where the
/// attenuation is zero, so it never moves a byte).
fn lit_row() -> ([[f32; 3]; 4], f32) {
    (
        [
            [50.0, 16.0, 16.0],
            [60.0, -16.0, -16.0],
            [70.0, 16.0, -16.0],
            [80.0, -16.0, 16.0],
        ],
        20.0,
    )
}

/// Four cubes spread down +X, two near-head-on lights in front of each: the
/// clustered and forward frames must be bit-identical, and the lights
/// contribute a clearly visible amount.
fn eight_light_scene(renderer: &mut Renderer, w: u32, h: u32) -> SceneView {
    let (cubes, radius) = lit_row();
    let half = 15.0;
    let lights = vec![
        front_light(
            cubes[0][0] - half,
            cubes[0][1] + 3.0,
            cubes[0][2] + 2.0,
            radius,
            200.0,
        ),
        front_light(
            cubes[0][0] - half,
            cubes[0][1] - 3.0,
            cubes[0][2] - 2.0,
            radius,
            200.0,
        ),
        front_light(
            cubes[1][0] - half,
            cubes[1][1] + 3.0,
            cubes[1][2] - 2.0,
            radius,
            200.0,
        ),
        front_light(
            cubes[1][0] - half,
            cubes[1][1] - 3.0,
            cubes[1][2] + 2.0,
            radius,
            200.0,
        ),
        front_light(
            cubes[2][0] - half,
            cubes[2][1] + 3.0,
            cubes[2][2] + 2.0,
            radius,
            200.0,
        ),
        front_light(
            cubes[2][0] - half,
            cubes[2][1] - 3.0,
            cubes[2][2] - 2.0,
            radius,
            200.0,
        ),
        front_light(
            cubes[3][0] - half,
            cubes[3][1] + 3.0,
            cubes[3][2] - 2.0,
            radius,
            200.0,
        ),
        front_light(
            cubes[3][0] - half,
            cubes[3][1] - 3.0,
            cubes[3][2] + 2.0,
            radius,
            200.0,
        ),
    ];
    cube_scene(renderer, w, h, &cubes, lights)
}

/// The clustered-on frame equals the forward frame bit for bit on a ≤16-
/// light scene: same lighting math, same ascending-light-index accumulation,
/// same per-fragment radius reject. Non-vacuous: the lights demonstrably
/// contribute (the frame differs from a zero-light frame).
#[test]
fn clustered_matches_forward_within_16_lights() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);
    // The knob is off by default: the forward path is the baseline.
    assert!(!renderer.clustered_lighting_enabled);
    let view = eight_light_scene(&mut renderer, w, h);

    let unlit = {
        let mut v = eight_light_scene(&mut renderer, w, h);
        v.lights.clear();
        render(&mut renderer, &v)
    };
    let forward = render(&mut renderer, &view);
    assert!(brightness(&forward) > 0, "the scene frame is black");
    // Non-vacuous: the lights demonstrably contribute (the frame differs
    // from the same scene with the lights removed).
    assert_ne!(forward, unlit, "the lights contribute nothing");

    renderer.clustered_lighting_enabled = true;
    let clustered = render(&mut renderer, &view);
    assert_eq!(
        forward, clustered,
        "the clustered frame is not bit-identical to the forward frame"
    );
}

/// Twenty point lights: the forward path clamps to 16 (lights 16..19 never
/// run), the clustered path renders all 20. Proof: the forward frame is
/// identical with 16 or 20 lights (the clamp drops the extra four), while
/// the clustered frame with 20 is strictly brighter than the clustered frame
/// with 16 (the extra four contribute) and differs from the forward frame.
/// Each extra light sits beside its own cube; that cube's screen region is
/// strictly brighter with clustered on than with the forward path on.
#[test]
fn clustered_is_not_clamped_beyond_16_lights() {
    let (w, h) = (96u32, 64u32);
    let mut renderer = offscreen_renderer(w, h);

    // Four cubes (the `lit_row` geometry), four base lights in front of each
    // (indices 0..15) plus one brighter head-on extra light in front of each
    // (indices 16..19). Every light sits in front of the camera, so the extra
    // lights' contributions are many bytes wide.
    let (extra_cubes, radius) = lit_row();
    let half = 15.0;
    let base_lights: Vec<PointLightGpu> = extra_cubes
        .iter()
        .flat_map(|c| {
            let face = c[0] - half;
            [
                front_light(face, c[1] + 4.0, c[2] + 3.0, radius, 20.0),
                front_light(face, c[1] - 4.0, c[2] - 3.0, radius, 20.0),
                front_light(face, c[1] + 4.0, c[2] - 3.0, radius, 20.0),
                front_light(face, c[1] - 4.0, c[2] + 3.0, radius, 20.0),
            ]
        })
        .collect();
    let extra_lights: Vec<PointLightGpu> = extra_cubes
        .iter()
        .map(|c| front_light(c[0] - half, c[1], c[2], radius, 300.0))
        .collect();

    let mut all_lights = base_lights.clone();
    all_lights.extend(extra_lights.iter().copied());
    assert_eq!(all_lights.len(), 20);

    let view16 = cube_scene(&mut renderer, w, h, &extra_cubes, base_lights.clone());
    let view20 = cube_scene(&mut renderer, w, h, &extra_cubes, all_lights.clone());

    // Forward (clustered off): 16 lights and 20 lights render identically —
    // the clamp drops lights 16..19.
    renderer.clustered_lighting_enabled = false;
    let forward16 = render(&mut renderer, &view16);
    let forward20 = render(&mut renderer, &view20);
    assert_eq!(
        forward16, forward20,
        "the forward path must clamp at 16 lights"
    );

    // Clustered (on): 20 lights are strictly brighter than 16 — the extra
    // four contribute — and differ from the forward frame.
    renderer.clustered_lighting_enabled = true;
    let clustered16 = render(&mut renderer, &view16);
    let clustered20 = render(&mut renderer, &view20);
    assert!(
        brightness(&clustered20) > brightness(&clustered16),
        "the extra four lights do not contribute in the clustered path"
    );
    assert_ne!(
        clustered20, forward20,
        "clustered equals the clamped forward frame"
    );

    // The extra lights' footprint: the pixels the clustered path changes by
    // adding lights 16..19 (clustered20 vs clustered16). It is non-empty —
    // the extra lights reach the screen — and every one of those pixels is
    // strictly brighter with clustered on than with the forward path on
    // (forward20 lacks the extra four; a point light only adds radiance).
    let footprint: Vec<usize> = clustered16
        .iter()
        .zip(clustered20.iter())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i)
        .collect();
    assert!(
        !footprint.is_empty(),
        "the extra four lights change no pixel in the clustered path"
    );
    let clustered_sum: u64 = footprint.iter().map(|&i| clustered20[i] as u64).sum();
    let forward_sum: u64 = footprint.iter().map(|&i| forward20[i] as u64).sum();
    assert!(
        clustered_sum > forward_sum,
        "the extra lights' footprint does not brighten with clustered on: \
         {clustered_sum} vs {forward_sum}"
    );
}

/// The compute-built light lists equal the CPU cluster-grid reference's for
/// the same lights and camera: index-set equality per cluster, ascending
/// light index within a cluster (both paths build the lists in light order).
/// Non-vacuous: lights land in clusters, a behind-camera light contributes
/// nothing, and the grid is the CPU reference's default shape.
#[test]
fn light_grid_matches_the_cpu_reference() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let caps = compute_caps(&gpu);
    let cam = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
    let vp = cam.view_proj();

    // Five lights in front at varied depths/radii, one behind the camera.
    let positions: [[f32; 3]; 6] = [
        [50.0, 0.0, 0.0],
        [80.0, 12.0, 0.0],
        [120.0, -20.0, 8.0],
        [200.0, 0.0, -30.0],
        [300.0, 25.0, 0.0],
        [-40.0, 0.0, 0.0], // behind the camera
    ];
    let radii = [8.0f32, 12.0, 16.0, 20.0, 24.0, 8.0];
    let records: Vec<ClusterLightData> = positions
        .iter()
        .zip(radii.iter())
        .map(|(p, r)| record(*p, *r, 1.0))
        .collect();
    let spheres: Vec<(Vec3, f32)> = positions
        .iter()
        .zip(radii.iter())
        .map(|(p, r)| (Vec3::new(p[0], p[1], p[2]), *r))
        .collect();

    let mut grid = GpuLightGrid::new(&gpu.device, &gpu.queue, &caps);
    grid.run(vp, &records);
    let gpu_lists = grid.cluster_lists();

    // The CPU oracle: the same grid shape and the same per-light sphere test.
    let cpu_grid = ClusterGrid::new(ClusterSettings::default(), 64, 64);
    let pairs = cpu_grid.cull_lights(&spheres, vp, vp.inverse(), cam.eye);
    let mut cpu_lists: Vec<Vec<u32>> = vec![Vec::new(); cpu_grid.cluster_count() as usize];
    for (cluster, light_index) in pairs {
        cpu_lists[cluster as usize].push(light_index);
    }
    for list in cpu_lists.iter_mut() {
        list.sort_unstable();
    }

    // Index-set equality per cluster, order documented: ascending light
    // index (the compute pass appends in light order; the CPU pairs are
    // grouped and sorted to match).
    assert_eq!(gpu_lists, cpu_lists, "the light lists differ");

    // Non-vacuous: the in-front lights landed, the behind-camera light did
    // not, and the grid is the reference's default shape.
    let total: usize = gpu_lists.iter().map(|l| l.len()).sum();
    assert!(total > 0, "no light landed in any cluster");
    assert!(
        gpu_lists.iter().any(|l| !l.is_empty()),
        "every cluster list is empty"
    );
    for (li, list) in gpu_lists.iter().enumerate() {
        for &index in list {
            assert_ne!(
                index, 5,
                "the behind-camera light was marked into cluster {li}"
            );
        }
    }
    assert_eq!(
        gpu_lists.len(),
        ClusterSettings::default().z_slices as usize
            * (ClusterSettings::default().xy_tiles * ClusterSettings::default().xy_tiles) as usize
    );
    assert!(MAX_CLUSTERED_LIGHTS >= records.len());
}
