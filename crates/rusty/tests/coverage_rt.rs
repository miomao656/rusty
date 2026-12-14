//! Integration coverage for the renderer-side ray-tracing path
//! (`render::rt` + `Renderer::rt_enabled`): the gate flip's honesty
//! (implemented, inactive where the adapter has no ray tracing), the flag's
//! no-op without support, the acceleration-structure build from the
//! renderer's own meshes, and the CPU-side hit query against a known AABB.
//!
//! Same ground rules as the other coverage files: the public API only, a
//! real wgpu device behind the crate's serialisation lock.

use rusty::asset::texture::TexId;
use rusty::engine::Engine;
use rusty::math::{Aabb, Mat4, Ray, Vec3};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::features::Feature;
use rusty::render::gpu_rt::GpuRtReport;
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::raytrace::trace;
use rusty::render::renderer::{Draw, Material, Renderer, SceneView};
use rusty::render::rt::{RtMeshGeometry, RtReport, RtStructures};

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

fn offscreen_renderer(width: u32, height: u32) -> Renderer {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, width, height);
    let mut renderer = Renderer::new(gpu, 64);
    renderer.ensure_offscreen();
    renderer
}

/// A box on the z = 0 plane: the subject of the structures tests.
fn ground_box(renderer: &mut Renderer, center: Vec3, half: Vec3) -> u32 {
    let mut mb = MeshBuilder::new();
    mb.box_at(center, half);
    renderer.add_mesh(GpuMesh::new(&renderer.gpu.device, &mb))
}

fn cube_scene(renderer: &mut Renderer, w: u32, h: u32) -> SceneView {
    let mesh = ground_box(renderer, Vec3::new(0.0, 0.0, 8.0), Vec3::ONE * 8.0);
    let material = renderer.add_material(Material::new(TexId::Rock).tinted([0.8, 0.7, 0.6, 1.0]));
    SceneView {
        camera: Camera::new(Vec3::new(40.0, -40.0, 30.0), 0.0, 0.0, w as f32 / h as f32),
        sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
        fog_color: [0.42, 0.46, 0.52],
        fog_density: 0.00011,
        draws: vec![Draw {
            mesh,
            material,
            model: Mat4::IDENTITY,
        }],
        shadow_draws: Vec::new(),
        lights: Vec::new(),
        time: 0.0,
    }
}

/// Two stacked boxes with the sun straight down and the eye far below: the
/// low sample (top z = 20) is shadowed by the high box (z 195..205), and
/// both reflected rays hit their own box top — shadowed = 1, reflections = 2,
/// samples = 2. The known-good scene for the CPU↔GPU agreement test (the
/// same geometry `render::rt`'s unit test pins).
fn stacked_scene(renderer: &mut Renderer, w: u32, h: u32) -> SceneView {
    let low = ground_box(renderer, Vec3::new(0.0, 0.0, 10.0), Vec3::ONE * 10.0);
    let high = ground_box(renderer, Vec3::new(0.0, 0.0, 200.0), Vec3::ONE * 5.0);
    let material = renderer.add_material(Material::new(TexId::Rock));
    SceneView {
        camera: Camera::new(Vec3::new(0.0, 0.0, -1000.0), 0.0, 0.0, w as f32 / h as f32),
        sun_dir: Vec3::new(0.0, 0.0, -1.0),
        fog_color: [0.42, 0.46, 0.52],
        fog_density: 0.00011,
        draws: vec![
            Draw {
                mesh: low,
                material,
                model: Mat4::IDENTITY,
            },
            Draw {
                mesh: high,
                material,
                model: Mat4::IDENTITY,
            },
        ],
        shadow_draws: Vec::new(),
        lights: Vec::new(),
        time: 0.0,
    }
}

#[test]
fn rt_and_ray_query_are_implemented_and_track_the_adapter() {
    // The gate flip's honesty, portably: the renderer ships the ray-tracing
    // path (implemented), so the gate reports it active exactly where the
    // adapter supports it — the Metal adapter answers ray_query=true
    // (so RayTracing and RayQuery are active here), a CPU-only adapter
    // answers nothing (and the synthetic gate tests cover that case). Mesh
    // shaders ship too (`render::meshpass`) and track the adapter the same
    // way — the dedicated mesh-path tests live in `coverage_mesh.rs`.
    let mut e = engine();
    assert!(Feature::RayTracing.implemented());
    assert!(Feature::RayQuery.implemented());
    assert!(Feature::MeshShaders.implemented());
    assert_eq!(e.feature_active(Feature::RayTracing), e.caps.ray_traced());
    assert_eq!(e.feature_active(Feature::RayQuery), e.caps.ray_query);
    assert_eq!(e.feature_active(Feature::MeshShaders), e.caps.mesh_shaded());
    e.set_feature(Feature::MeshShaders, false);
    assert!(!e.feature_active(Feature::MeshShaders));
    e.set_feature(Feature::MeshShaders, true);
    assert_eq!(e.feature_active(Feature::MeshShaders), e.caps.mesh_shaded());
    // The override moves the user's choice: off stays off, on tracks support.
    e.set_feature(Feature::RayTracing, false);
    assert!(!e.feature_active(Feature::RayTracing));
    e.set_feature(Feature::RayTracing, true);
    assert_eq!(e.feature_active(Feature::RayTracing), e.caps.ray_traced());
    e.set_feature(Feature::RayQuery, false);
    assert!(!e.feature_active(Feature::RayQuery));
    e.set_feature(Feature::RayQuery, true);
    assert_eq!(e.feature_active(Feature::RayQuery), e.caps.ray_query);
}

#[test]
fn rt_flag_runs_the_path_exactly_where_the_adapter_supports_it() {
    // The degrade control at the renderer level: with the flag off the
    // report stays the empty default; with it on, the ray-tracing block
    // builds exactly where the adapter supports ray tracing (the macOS
    // Metal adapter answers ray_query=true, so it builds here; a CPU-only
    // adapter never builds, which the synthetic gate tests cover). The
    // byte-identity of the frames themselves is the cube/wide cmp control
    // at the binary level (the flag is off by default there).
    let mut e = engine();
    e.renderer.ensure_offscreen();
    let supported = e.caps.ray_traced();
    let make_view = |r: &mut Renderer| {
        let mesh = ground_box(r, Vec3::new(0.0, 0.0, 8.0), Vec3::ONE * 8.0);
        let material = r.add_material(Material::new(TexId::Rock));
        SceneView {
            camera: Camera::new(Vec3::new(40.0, -40.0, 30.0), 0.0, 0.0, 64.0 / 48.0),
            sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
            fog_color: [0.42, 0.46, 0.52],
            fog_density: 0.00011,
            draws: vec![Draw {
                mesh,
                material,
                model: Mat4::IDENTITY,
            }],
            shadow_draws: Vec::new(),
            lights: Vec::new(),
            time: 0.0,
        }
    };
    // Off by default: the report stays the empty default, the frame renders.
    let view_off = make_view(&mut e.renderer);
    e.render_view(view_off);
    assert_eq!(e.renderer.rt_report, RtReport::default());
    // On: the report is built exactly where the adapter supports RT.
    e.renderer.rt_enabled = true;
    let view_on = make_view(&mut e.renderer);
    e.render_view(view_on);
    assert_eq!(
        e.renderer.rt_report.built, supported,
        "the path runs exactly where ray tracing is supported"
    );
    if supported {
        assert!(e.renderer.rt_report.samples > 0);
    }
}

#[test]
fn gpu_rt_engages_where_supported_or_degrades_cleanly() {
    // The GPU leg's degrade control, caps-relative: the ray-tracing-pipeline
    // probe (`render::gpu_rt`) runs exactly where the device exposes
    // `EXPERIMENTAL_RAY_TRACING_PIPELINES` and the frame has geometry. This
    // Metal answers ray query only (no pipelines), so the CPU
    // `render::rt` path remains the behavior and the GPU report stays the
    // empty default; lavapipe CI answers neither. Vulkan adapter's Vulkan adapter has
    // both, and the probe runs there (the agreement test below pins it).
    let mut e = engine();
    e.renderer.ensure_offscreen();
    let pipelines = e.caps.ray_tracing_pipelines;
    e.renderer.rt_enabled = true;
    let view = cube_scene(&mut e.renderer, 64, 48);
    e.render_view(view);
    let gpu = e.renderer.gpu_rt_report;
    let cpu = e.renderer.rt_report;
    assert_eq!(
        gpu.ran,
        pipelines && cpu.built,
        "the GPU probe runs exactly where the device has ray-tracing pipelines and the frame has geometry"
    );
    if !pipelines {
        // No pipelines here: the CPU path is the behavior, gated on ray query.
        assert_eq!(cpu.built, e.caps.ray_traced());
        println!(
            "gpu_rt=false (no ray-tracing pipelines on this adapter); cpu shadowed={} reflections={} samples={}",
            cpu.shadowed, cpu.reflections, cpu.samples
        );
    } else {
        assert!(gpu.samples > 0, "the probe traced the frame's samples");
        // The evidence line: the GPU RT path engaged, with its counts.
        println!(
            "gpu_rt=true shadowed={} reflections={} samples={} blas={} instances={}",
            gpu.shadowed, gpu.reflections, gpu.samples, gpu.blas_count, gpu.tlas_instances
        );
    }
}

#[test]
fn rt_flag_off_is_byte_identical() {
    // The flag-off control at the renderer level: with the knob off, neither
    // the CPU nor the GPU report moves off its default, however capable the
    // adapter is — the frames stay byte-identical to the pre-change raster
    // path. The byte-identity of the frames themselves is the cube/wide cmp
    // control at the binary level (the flag is off by default there).
    let mut e = engine();
    e.renderer.ensure_offscreen();
    let view = cube_scene(&mut e.renderer, 64, 48);
    e.render_view(view);
    assert_eq!(e.renderer.rt_report, RtReport::default());
    assert_eq!(e.renderer.gpu_rt_report, GpuRtReport::default());
}

#[test]
fn cpu_gpu_count_agreement() {
    // Where both paths exist (Vulkan adapter's Vulkan adapter), the GPU probe and the
    // CPU evaluation trace the same rays (render::rt::probe_rays feeds both)
    // against the same structures, so the counts agree exactly on this
    // scene. Grazing-hit precision could in principle differ between
    // Möller–Trumbore and the GPU traversal; the scene has no grazing rays,
    // so equality is the assertion. Where the adapter has no ray-tracing
    // pipelines (macOS, lavapipe CI) the test skips with a log — the CPU
    // path is the behavior there.
    let mut e = engine();
    e.renderer.ensure_offscreen();
    let pipelines = e.caps.ray_tracing_pipelines;
    e.renderer.rt_enabled = true;
    let view = stacked_scene(&mut e.renderer, 64, 48);
    e.render_view(view);
    let gpu = e.renderer.gpu_rt_report;
    let cpu = e.renderer.rt_report;
    if !gpu.ran {
        eprintln!(
            "SKIP cpu_gpu_count_agreement: no GPU ray-tracing pipelines on this adapter (ray_tracing_pipelines={pipelines}); the CPU render::rt path is the behavior"
        );
        return;
    }
    assert_eq!(gpu.samples, cpu.samples as u32, "sample counts");
    assert_eq!(gpu.shadowed, cpu.shadowed as u32, "shadow counts");
    assert_eq!(gpu.reflections, cpu.reflections as u32, "reflection counts");
    // The scene's known-good counts: the low sample shadowed, both reflect.
    assert_eq!((gpu.shadowed, gpu.reflections), (1, 2));
}

#[test]
fn rt_off_by_default_reports_unbuilt() {
    // The default state: the flag is off, the report is the empty default,
    // and a rendered frame leaves it that way.
    let mut renderer = offscreen_renderer(64, 48);
    assert!(!renderer.rt_enabled);
    assert_eq!(renderer.rt_report, RtReport::default());
    let view = cube_scene(&mut renderer, 64, 48);
    let target = renderer.offscreen_view();
    renderer.render(&view, Some(&target));
    assert_eq!(renderer.rt_report, RtReport::default());
}

#[test]
fn structures_build_from_the_renderers_meshes_with_a_known_aabb_hit() {
    // The CPU-side acceleration-structure build from the renderer's own
    // meshes: the GpuMesh mirror matches the builder, the structures carry
    // one BLAS per draw and the draws' models, and a hit query against the
    // known AABB of the box agrees with the trace.
    let mut renderer = offscreen_renderer(64, 48);
    let center = Vec3::new(0.0, 0.0, 10.0);
    let half = Vec3::ONE * 10.0;
    let mut mb = MeshBuilder::new();
    mb.box_at(center, half);
    let mesh = GpuMesh::new(&renderer.gpu.device, &mb);
    assert_eq!(mesh.cpu_positions.len(), mb.vertices.len());
    assert_eq!(mesh.cpu_indices, mb.indices);
    let handle = renderer.add_mesh(mesh);
    let geom = RtMeshGeometry::from_gpu_mesh(&renderer.meshes[handle as usize]);
    assert_eq!(geom.positions.len(), mb.vertices.len());

    let mut rt = RtStructures::default();
    rt.sync(
        &[geom],
        &[Draw {
            mesh: handle,
            material: 0,
            model: Mat4::IDENTITY,
        }],
    );
    assert!(rt.built());
    let stats = rt.stats();
    assert_eq!(stats.blas_count, 1);
    assert_eq!(stats.tlas_instances, 1);
    assert_eq!(rt.tlas().instance_count(), 1);
    assert_eq!(rt.tlas().instances[0].0, handle as usize);

    // The hit query against the known AABB: the box spans z 0..20, so a
    // ray from z = 50 straight down hits at distance 30, and the AABB cast
    // agrees; a ray off to the side misses both.
    let origin = Vec3::new(0.0, 0.0, 50.0);
    let dir = Vec3::Z * -1.0;
    let hit = trace(rt.tlas(), origin, dir, 100.0).expect("a hit on the box top");
    assert!((hit.0 - 30.0).abs() < 1e-3, "t = {}", hit.0);
    let aabb = Aabb::new(center - half, center + half);
    let cast = aabb.ray_cast(&Ray::new(origin, dir), 100.0);
    assert!(cast.is_some(), "the known AABB must agree there is a hit");
    let clear = Vec3::new(50.0, 50.0, 50.0);
    assert!(trace(rt.tlas(), clear, dir, 100.0).is_none());
    assert!(aabb.ray_cast(&Ray::new(clear, dir), 100.0).is_none());
}
