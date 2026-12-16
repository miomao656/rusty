//! GPU particle draw path: a [`GpuSim`] compute state expanded by
//! `particles_draw.wgsl` into camera-facing `Vertex` quads
//! (`GpuSim::expand_quads`) and drawn as an ordinary mesh through
//! `Renderer::add_gpu_mesh` renders the same frame as a CPU expansion
//! of the identical simulation — and the vertex-level readback matches
//! a CPU reference expansion built with the demo's quad formulas.
//!
//! Geometry mirrors `coverage_gpu_skinning_draw.rs`: the camera sits
//! on +X looking down -X, the post chain is isolated unless a test
//! enables a stage, and readback is BGRA (un-swizzled in the helpers
//! below). Every GPU-vs-CPU comparison reports its measured numbers
//! (max vertex component diffs, mean-absolute channel diff,
//! differing-pixel counts) via `eprintln!`/assertion messages; the
//! bounds are tight because the GPU and CPU sims agree slot-for-slot
//! (`coverage_compute.rs`) and the expansion is pure arithmetic over
//! that state, so a wrong corner order, ramp or dead-slot handling
//! fails loudly instead of drifting.

use rusty::asset::texture::TexId;
use rusty::engine::Capabilities;
use rusty::math::{Aabb, Mat4, Vec3, lerp};
use rusty::render::backend::{Camera, Gpu};
use rusty::render::compute;
use rusty::render::mesh::{DEFAULT_UV_TILE, GpuMesh, MeshBuilder, Vertex};
use rusty::render::particles::{GpuSim, ParticleSettings, ParticleSim};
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

/// The adapter's real compute limits, shaped into the `Capabilities`
/// `GpuSim::new` clamps its workgroup size against (same helper as
/// `coverage_compute.rs` / `coverage_gpu_skinning_draw.rs`).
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

/// The GPU-vs-CPU closeness gate shared by the equivalence assertions:
/// tight bounds, measured numbers in the message.
fn assert_close(gpu: &[u8], cpu: &[u8], w: u32, h: u32, label: &str) {
    let mad = mean_abs_diff(gpu, cpu);
    let diff = differing_pixels(gpu, cpu);
    let total = (w * h) as usize;
    eprintln!("{label}: mean_abs_diff={mad:.4} differing_pixels={diff}/{total}");
    assert!(
        mad < 1.0,
        "{label}: GPU-expanded frame drifted from the CPU control (mean_abs_diff={mad:.4}, differing_pixels={diff}/{total})"
    );
    assert!(
        diff * 100 < total,
        "{label}: GPU-expanded frame differs from the CPU control in {diff}/{total} pixels (>= 1%)"
    );
}

/// Bytes that differ inside the rectangle of half-extents around the
/// frame centre (the depth test's covered-region probe).
fn rect_byte_diffs(a: &[u8], b: &[u8], w: u32, x0: u32, x1: u32, y0: u32, y1: u32) -> usize {
    let mut diffs = 0usize;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let i = ((y * w + x) * 4) as usize;
            diffs += (0..4).filter(|c| a[i + c] != b[i + c]).count();
        }
    }
    diffs
}

/// Deterministic small burst settings: no gravity/drag/continuous
/// emission, so GPU and CPU states stay slot-identical and the only
/// variables are the expansion formulas. Sizes are large (24→4 ups)
/// so quads cover many pixels at the test camera distance.
fn test_settings(max_particles: u32) -> ParticleSettings {
    ParticleSettings {
        max_particles,
        emit_rate: 0.0,
        lifetime: 2.0,
        speed: 10.0,
        spread: 0.12,
        gravity: Vec3::ZERO,
        drag: 0.0,
        size_start: 24.0,
        size_end: 4.0,
        color_start: [1.0, 0.55, 0.10, 1.0],
        color_end: [0.85, 0.25, 0.05, 0.0],
        additive: false,
    }
}

/// The test camera: on +X looking down -X at the emitter axis, the
/// same pose `coverage_gpu_skinning_draw.rs` uses.
fn test_camera(w: u32, h: u32) -> Camera {
    Camera::new(
        Vec3::new(80.0, 0.0, 0.0),
        std::f32::consts::PI,
        0.0,
        w as f32 / h as f32,
    )
}

fn view_for(renderer: &mut Renderer, cam: &Camera) -> rusty::render::renderer::SceneView {
    let mut world = rusty::ecs::World::new();
    let scene = rusty::scene::SceneGraph::new();
    let mut view = renderer.scene_view(&mut world, &scene, cam);
    view.time = 0.0;
    view
}

fn make_sim(gpu: &Gpu, settings: ParticleSettings) -> GpuSim {
    let caps = compute_caps(gpu);
    GpuSim::new(&gpu.device, &gpu.queue, &caps, settings)
}

fn bounds_around(center: Vec3, half: f32) -> Aabb {
    let e = Vec3::new(half, half, half);
    Aabb::new(center - e, center + e)
}

/// White flat material: `TexId::Flat` is pure white, so the particle
/// vertex colour is the whole albedo story.
fn lit_mat(renderer: &mut Renderer, tint: [f32; 4]) -> u32 {
    renderer.add_material(Material::new(TexId::Flat).tinted(tint).rough(0.9))
}

fn add_box(renderer: &mut Renderer, center: Vec3, half: Vec3) -> u32 {
    let mut builder = MeshBuilder::new();
    builder.box_at(center, half);
    let mesh = GpuMesh::new(&renderer.gpu.device, &builder);
    renderer.add_mesh(mesh)
}

/// The CPU reference expansion: the demo's `upload_particles` quad
/// construction (age from life, stored-size ramp as `lerp` over the
/// clamped age, demo corner/uv order, eye-facing normal, right
/// tangent) plus the smooth colour ramp of `particles_draw.wgsl`,
/// over *every* slot — dead slots become four degenerate vertices at
/// their (zero) position with the start colour, exactly as the
/// shader writes them.
fn cpu_expand(cpu: &ParticleSim, cam: &Camera) -> Vec<Vertex> {
    let s = cpu.settings;
    let right = cam.right();
    let up = cam.up();
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut out = Vec::with_capacity(cpu.particles.len() * 4);
    for p in &cpu.particles {
        let normal = (cam.eye - p.pos).normalized();
        if !p.alive() {
            for uv in uvs {
                out.push(Vertex::colored(p.pos, normal, uv, right, s.color_start));
            }
            continue;
        }
        let age = (1.0 - p.life / p.max_life.max(1e-6)).clamp(0.0, 1.0);
        let size = lerp(s.size_start, s.size_end, age);
        let half = size * 0.5;
        let pos = p.pos;
        let corners = [
            pos - right * half - up * half,
            pos + right * half - up * half,
            pos + right * half + up * half,
            pos - right * half + up * half,
        ];
        let color = [
            lerp(s.color_start[0], s.color_end[0], age),
            lerp(s.color_start[1], s.color_end[1], age),
            lerp(s.color_start[2], s.color_end[2], age),
            lerp(s.color_start[3], s.color_end[3], age),
        ];
        for (corner, uv) in corners.iter().zip(uvs.iter()) {
            out.push(Vertex::colored(*corner, normal, *uv, right, color));
        }
    }
    out
}

/// Read the GPU quad buffer back (`COPY_SRC` readback seam) and unpack
/// its 60-byte `Vertex` records without a bytemuck dependency.
fn read_quads(sim: &GpuSim, gpu: &Gpu) -> Vec<Vertex> {
    let size = sim.quad_buffer().size();
    let bytes = compute::readback(&gpu.device, &gpu.queue, sim.quad_buffer(), size);
    assert_eq!(bytes.len() as u64, size, "readback size");
    assert_eq!(bytes.len() % 60, 0, "quad buffer is whole vertices");
    let floats: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(floats.len() % 15, 0, "15 floats per vertex");
    floats
        .as_chunks::<15>()
        .0
        .iter()
        .map(|f| Vertex {
            pos: [f[0], f[1], f[2]],
            normal: [f[3], f[4], f[5]],
            uv: [f[6], f[7]],
            tangent: [f[8], f[9], f[10]],
            color: [f[11], f[12], f[13], f[14]],
        })
        .collect()
}

/// Vertex-level equivalence: expanded GPU quads vs the CPU reference
/// expansion. Positions inherit the (proven, ~1e-3-bounded) GPU/CPU
/// state drift, so they get the loose bound; uv/tangent are pure
/// camera arithmetic and must match exactly; colour is a pure ramp
/// over identical life values and matches to rounding. Returns the
/// measured maxima for reporting.
fn assert_quads_match(got: &[Vertex], want: &[Vertex], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: vertex counts");
    let (mut max_pos, mut max_nrm, mut max_col) = (0f32, 0f32, 0f32);
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        for k in 0..3 {
            assert!(g.pos[k].is_finite(), "{label} vert {i}: non-finite pos");
            max_pos = max_pos.max((g.pos[k] - w.pos[k]).abs());
            max_nrm = max_nrm.max((g.normal[k] - w.normal[k]).abs());
            assert_eq!(
                g.tangent[k], w.tangent[k],
                "{label} vert {i} tangent[{k}] must be exact"
            );
        }
        assert_eq!(g.uv, w.uv, "{label} vert {i} uv must be exact");
        for k in 0..4 {
            assert!(
                g.normal[k % 3].is_finite() && g.color[k].is_finite(),
                "{label} vert {i}: non-finite attribute"
            );
            max_col = max_col.max((g.color[k] - w.color[k]).abs());
        }
    }
    eprintln!(
        "{label}: max_pos_diff={max_pos:.3e} max_normal_diff={max_nrm:.3e} max_color_diff={max_col:.3e} verts={}",
        got.len()
    );
    assert!(max_pos < 1e-3, "{label}: pos drift {max_pos} >= 1e-3");
    assert!(max_nrm < 1e-4, "{label}: normal drift {max_nrm} >= 1e-4");
    assert!(max_col < 1e-5, "{label}: colour drift {max_col} >= 1e-5");
}

/// The headline vertex proof: GPU-expanded quads read back from the
/// buffer match a CPU reference expansion of the identical run, slot
/// for slot and corner for corner — alive quads ramp size/colour over
/// the life, dead slots are degenerate at the origin.
#[test]
fn expanded_quads_match_a_cpu_reference_expansion() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let settings = test_settings(32);
    let cam = test_camera(64, 64);
    let origin = Vec3::new(40.0, 0.0, 0.0);

    let mut cpu = ParticleSim::new(settings);
    let mut sim = make_sim(&gpu, settings);
    cpu.emit(origin, Vec3::new(-1.0, 0.0, 0.0), 10);
    sim.emit(origin, Vec3::new(-1.0, 0.0, 0.0), 10);
    for _ in 0..30 {
        cpu.step(1.0 / 60.0);
        sim.step(1.0 / 60.0);
    }
    assert_eq!(sim.alive(), cpu.alive(), "alive counts diverged");
    assert_eq!(sim.alive(), 10, "the burst is vacuously dead");

    sim.expand_quads(&cam);
    let got = read_quads(&sim, &gpu);
    let want = cpu_expand(&cpu, &cam);
    assert_quads_match(&got, &want, "gpu-expanded vs cpu-expanded");

    // Dead slots (10..32): four degenerate vertices at the dead
    // position (zero), all finite, start colour.
    for slot in 10..32usize {
        for corner in 0..4 {
            let v = got[slot * 4 + corner];
            assert_eq!(
                v.pos,
                [0.0, 0.0, 0.0],
                "dead slot {slot} corner {corner} must sit at the origin"
            );
            assert_eq!(v.color, settings.color_start, "dead slot colour");
        }
    }
}

/// The headline render proof: quads drawn straight from the GPU
/// expansion (`add_gpu_mesh`, identity model) match the CPU-expanded
/// control mesh frame, and both differ from the empty scene — so the
/// draw provably consumed the expanded buffer.
#[test]
fn gpu_expanded_quads_render_like_the_cpu_expanded_mesh() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let mat = lit_mat(&mut renderer, [1.0, 1.0, 1.0, 1.0]);
    let settings = test_settings(64);
    let cam = test_camera(w, h);
    let origin = Vec3::new(40.0, 0.0, 0.0);

    let mut cpu = ParticleSim::new(settings);
    let mut sim = make_sim(&renderer.gpu, settings);
    cpu.emit(origin, Vec3::new(-1.0, 0.0, 0.0), 12);
    sim.emit(origin, Vec3::new(-1.0, 0.0, 0.0), 12);
    for _ in 0..30 {
        cpu.step(1.0 / 60.0);
        sim.step(1.0 / 60.0);
    }
    assert!(sim.alive() > 0, "no live particles to draw");

    sim.expand_quads(&cam);
    let bounds = bounds_around(origin, 90.0);
    let gpu_mesh = renderer.add_gpu_mesh(sim.quad_buffer(), &sim.quad_indices(), bounds);
    assert!(!renderer.meshes[gpu_mesh as usize].skinned);
    assert!(renderer.meshes[gpu_mesh as usize].cpu_positions.is_empty());
    assert_eq!(renderer.meshes[gpu_mesh as usize].bounds, bounds);

    let cpu_builder = MeshBuilder {
        vertices: cpu_expand(&cpu, &cam),
        indices: sim.quad_indices(),
        uv_tile: DEFAULT_UV_TILE,
    };
    let cpu_mesh = renderer.add_mesh(GpuMesh::new(&renderer.gpu.device, &cpu_builder));

    let mut view = view_for(&mut renderer, &cam);
    let gpu_frame = render(&mut renderer, &view); // empty-scene control
    view.draws.push(Draw {
        mesh: gpu_mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let gpu_frame_live = render(&mut renderer, &view);
    view.draws[0].mesh = cpu_mesh;
    let cpu_frame = render(&mut renderer, &view);

    let vs_empty = differing_pixels(&gpu_frame_live, &gpu_frame);
    eprintln!(
        "gpu-expanded vs empty differing_pixels={vs_empty}/{}",
        w * h
    );
    assert!(
        vs_empty > 200,
        "GPU-expanded frame matches the empty scene ({vs_empty} differing pixels) — the draw did not consume the quad buffer"
    );
    assert_close(
        &gpu_frame_live,
        &cpu_frame,
        w,
        h,
        "gpu-expanded vs cpu-expanded mesh",
    );
}

/// A sim that never emitted expands to degenerate (zero-area) quads
/// everywhere and renders byte-identically to the empty scene.
#[test]
fn empty_sim_expands_degenerate_and_renders_nothing() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let mat = lit_mat(&mut renderer, [1.0, 1.0, 1.0, 1.0]);
    let cam = test_camera(w, h);
    let settings = test_settings(16);

    let mut sim = make_sim(&renderer.gpu, settings);
    assert_eq!(sim.alive(), 0);
    sim.expand_quads(&cam);

    // Every expanded vertex is finite, sits at the dead origin, and
    // carries the start colour — degenerate, never stale/NaN.
    let quads = read_quads(&sim, &renderer.gpu);
    assert_eq!(quads.len(), 64);
    for v in &quads {
        assert_eq!(v.pos, [0.0, 0.0, 0.0], "dead vertex must be degenerate");
        assert!(
            v.pos
                .iter()
                .chain(v.normal.iter())
                .chain(v.color.iter())
                .all(|c| c.is_finite())
        );
        assert_eq!(v.color, settings.color_start);
    }

    let mesh = renderer.add_gpu_mesh(
        sim.quad_buffer(),
        &sim.quad_indices(),
        bounds_around(Vec3::new(40.0, 0.0, 0.0), 90.0),
    );
    let mut view = view_for(&mut renderer, &cam);
    let empty_frame = render(&mut renderer, &view);
    view.draws.push(Draw {
        mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let frame = render(&mut renderer, &view);
    assert_eq!(
        frame, empty_frame,
        "an empty sim's degenerate quads changed pixels"
    );
}

/// Stepping + re-expanding moves the rendered particles; expanding
/// twice without stepping is a no-op frame-for-frame.
#[test]
fn gpu_particles_move_between_frames() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let mat = lit_mat(&mut renderer, [1.0, 1.0, 1.0, 1.0]);
    let cam = test_camera(w, h);
    let origin = Vec3::new(40.0, 0.0, 0.0);

    let mut sim = make_sim(&renderer.gpu, test_settings(64));
    sim.emit(origin, Vec3::new(-1.0, 0.0, 0.0), 12);
    for _ in 0..15 {
        sim.step(1.0 / 60.0);
    }
    sim.expand_quads(&cam);
    let mesh = renderer.add_gpu_mesh(
        sim.quad_buffer(),
        &sim.quad_indices(),
        bounds_around(origin, 90.0),
    );
    let mut view = view_for(&mut renderer, &cam);
    view.draws.push(Draw {
        mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });

    let first = render(&mut renderer, &view);
    sim.expand_quads(&cam);
    let again = render(&mut renderer, &view);
    assert_eq!(
        again, first,
        "re-expanding without stepping changed the frame"
    );

    assert!(sim.alive() > 0, "particles died before the move");
    for _ in 0..20 {
        sim.step(1.0 / 60.0);
    }
    sim.expand_quads(&cam);
    let moved = render(&mut renderer, &view);
    let diff = differing_pixels(&first, &moved);
    eprintln!("stepped vs unstepped differing_pixels={diff}/{}", w * h);
    assert!(
        diff > 20,
        "stepped+re-expanded frame matches the unstepped one ({diff} differing pixels) — the draw did not consume the new expansion"
    );
}

/// Billboard quads depth-test like any opaque geometry: a particle
/// burst behind an opaque cube contributes no pixels where the cube
/// covers the view centre.
#[test]
fn gpu_particle_quads_depth_test_against_opaque_cube() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let mat = lit_mat(&mut renderer, [1.0, 1.0, 1.0, 1.0]);
    let cube_mat = lit_mat(&mut renderer, [0.15, 0.85, 0.25, 1.0]);
    let cam = test_camera(w, h);

    // Cube between the camera (x=80) and the emitter (x=16).
    let cube = add_box(
        &mut renderer,
        Vec3::new(40.0, 0.0, 0.0),
        Vec3::new(8.0, 8.0, 8.0),
    );
    // Oversized quads (48→16) so the burst's halo extends angularly
    // past the cube's silhouette (cube half-angle atan(8/32) ≈ 14°
    // from the eye; a 22-up quad at 64 ups spans ≈ 19° and would be
    // wholly hidden, halo and all).
    let mut settings = test_settings(64);
    settings.size_start = 48.0;
    settings.size_end = 16.0;
    let mut sim = make_sim(&renderer.gpu, settings);
    sim.emit(Vec3::new(16.0, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0), 12);
    for _ in 0..10 {
        sim.step(1.0 / 60.0);
    }
    sim.expand_quads(&cam);
    let quads = renderer.add_gpu_mesh(
        sim.quad_buffer(),
        &sim.quad_indices(),
        bounds_around(Vec3::new(16.0, 0.0, 0.0), 60.0),
    );

    let mut view = view_for(&mut renderer, &cam);
    view.draws.push(Draw {
        mesh: cube,
        material: cube_mat,
        model: Mat4::IDENTITY,
    });
    let cube_only = render(&mut renderer, &view);
    view.draws.push(Draw {
        mesh: quads,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let with_particles = render(&mut renderer, &view);

    // Centre rect (inside the cube's silhouette): particles add
    // nothing — byte-identical there — and the centre reads cube-green.
    let (cx0, cy0) = (w / 2 - 3, h / 2 - 2);
    let rect_diffs = rect_byte_diffs(&with_particles, &cube_only, w, cx0, cx0 + 6, cy0, cy0 + 4);
    eprintln!("centre rect byte diffs with particles behind cube: {rect_diffs}");
    assert_eq!(
        rect_diffs, 0,
        "particles behind the cube leaked into the covered centre"
    );
    let centre = centre_mean(&cube_only, w, h, 3, 2);
    assert!(
        centre[1] > centre[0] + 25.0 && centre[1] > centre[2] + 25.0,
        "centre is not the green cube: {centre:?}"
    );
    // And the quads are visible around the cube (the burst is there,
    // just occluded): the combined frame differs from cube-only.
    let around = differing_pixels(&with_particles, &cube_only);
    eprintln!("with-vs-cube-only differing_pixels={around}/{}", w * h);
    assert!(
        around > 50,
        "particles contributed nothing anywhere ({around} differing pixels) — the burst is missing, not occluded"
    );
}

/// The caller-supplied bounds drive culling: with culling on, a
/// covering bounds keeps the particle draw (and the cull readback
/// lists it) while a far-away bounds culls the whole draw. Where the
/// adapter cannot cull, the plumbing assertions still hold and the
/// skip is reported honestly.
#[test]
fn add_gpu_mesh_culls_by_bounds() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let mat = lit_mat(&mut renderer, [1.0, 1.0, 1.0, 1.0]);
    let cam = test_camera(w, h);
    let origin = Vec3::new(40.0, 0.0, 0.0);

    let mut sim = make_sim(&renderer.gpu, test_settings(64));
    sim.emit(origin, Vec3::new(-1.0, 0.0, 0.0), 12);
    for _ in 0..20 {
        sim.step(1.0 / 60.0);
    }
    sim.expand_quads(&cam);

    let visible_bounds = bounds_around(origin, 60.0);
    let far_bounds = Aabb::new(
        Vec3::new(10_000.0, 10_000.0, 10_000.0),
        Vec3::new(10_010.0, 10_010.0, 10_010.0),
    );
    let visible_mesh =
        renderer.add_gpu_mesh(sim.quad_buffer(), &sim.quad_indices(), visible_bounds);
    let far_mesh = renderer.add_gpu_mesh(sim.quad_buffer(), &sim.quad_indices(), far_bounds);
    // Bounds plumbing: both meshes carry exactly what was supplied.
    assert_eq!(
        renderer.meshes[visible_mesh as usize].bounds,
        visible_bounds
    );
    assert_eq!(renderer.meshes[far_mesh as usize].bounds, far_bounds);
    assert!(!renderer.meshes[visible_mesh as usize].skinned);
    assert!(!renderer.meshes[far_mesh as usize].skinned);

    let mut view = view_for(&mut renderer, &cam);
    let empty_frame = render(&mut renderer, &view);

    renderer.cull_enabled = true;
    view.draws.push(Draw {
        mesh: visible_mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let visible_frame = render(&mut renderer, &view);
    let vs_empty = differing_pixels(&visible_frame, &empty_frame);
    eprintln!(
        "cull_supported={} visible-bounds vs empty differing_pixels={vs_empty}",
        renderer.cull_supported
    );
    assert!(vs_empty > 200, "visible-bounds particles did not draw");
    if renderer.cull_supported {
        assert_eq!(
            renderer.cull.visible_draws(),
            vec![0],
            "cull readback must list the visible draw"
        );
        view.draws[0].mesh = far_mesh;
        let far_frame = render(&mut renderer, &view);
        assert!(
            renderer.cull.visible_draws().is_empty(),
            "far-bounds draw must be culled, readback: {:?}",
            renderer.cull.visible_draws()
        );
        assert_eq!(
            far_frame, empty_frame,
            "far-bounds mesh drew pixels despite culling"
        );
    } else {
        eprintln!("adapter cannot cull (no INDIRECT_EXECUTION): bounds-plumbing assertions only");
    }
}

/// The static quad contract: buffer size/usage and the per-slot
/// two-triangle index pattern.
#[test]
fn quad_indices_and_buffer_contract() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let sim = make_sim(&gpu, test_settings(5));
    assert_eq!(sim.max_particles(), 5);
    assert_eq!(sim.quad_buffer().size(), 5 * 4 * 60);
    let usage = sim.quad_buffer().usage();
    assert!(
        usage.contains(wgpu::BufferUsages::VERTEX),
        "quad buffer must be VERTEX-usable, got {usage:?}"
    );
    assert!(usage.contains(wgpu::BufferUsages::STORAGE), "got {usage:?}");
    assert!(
        usage.contains(wgpu::BufferUsages::COPY_SRC),
        "got {usage:?}"
    );

    let indices = sim.quad_indices();
    assert_eq!(indices.len(), 5 * 6);
    for slot in 0..5u32 {
        let base = slot * 4;
        let at = slot as usize * 6;
        assert_eq!(
            &indices[at..at + 6],
            &[base, base + 1, base + 2, base, base + 2, base + 3],
            "slot {slot} triangles"
        );
    }
    assert!(
        indices.iter().all(|&i| i < 20),
        "indices must address the 20 quad vertices"
    );
}

/// Expansion is observation-only: positions/velocities/alive read
/// back identically before and after `expand_quads` (also across a
/// camera change), so the sim's readback seam is undisturbed.
#[test]
fn expand_does_not_clobber_state_readback() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let settings = test_settings(32);
    let cam = test_camera(64, 64);
    let other_cam = Camera::new(
        Vec3::new(90.0, 30.0, 20.0),
        std::f32::consts::PI * 0.75,
        0.3,
        1.0,
    );

    let mut sim = make_sim(&gpu, settings);
    sim.emit(Vec3::new(40.0, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0), 10);
    for _ in 0..25 {
        sim.step(1.0 / 60.0);
    }
    let (pos0, vel0, alive0) = (sim.positions(), sim.velocities(), sim.alive());
    assert_eq!(alive0, 10);

    sim.expand_quads(&cam);
    sim.expand_quads(&other_cam);

    assert_eq!(sim.alive(), alive0, "expand changed the alive count");
    assert_eq!(sim.positions(), pos0, "expand moved particles");
    assert_eq!(sim.velocities(), vel0, "expand changed velocities");
}

/// An empty index list registers a no-op mesh (index_count 0) and
/// draws nothing, exactly like `add_skinned_mesh` with no indices.
#[test]
fn add_gpu_mesh_with_empty_indices_draws_nothing() {
    let (w, h) = (128u32, 96u32);
    let mut renderer = offscreen_renderer(w, h);
    isolated(&mut renderer);
    let mat = lit_mat(&mut renderer, [1.0, 1.0, 1.0, 1.0]);
    let cam = test_camera(w, h);

    let mut sim = make_sim(&renderer.gpu, test_settings(16));
    sim.emit(Vec3::new(40.0, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0), 8);
    sim.expand_quads(&cam);
    let mesh = renderer.add_gpu_mesh(
        sim.quad_buffer(),
        &[],
        bounds_around(Vec3::new(40.0, 0.0, 0.0), 90.0),
    );
    assert_eq!(renderer.meshes[mesh as usize].index_count, 0);

    let mut view = view_for(&mut renderer, &cam);
    let empty_frame = render(&mut renderer, &view);
    view.draws.push(Draw {
        mesh,
        material: mat,
        model: Mat4::IDENTITY,
    });
    let frame = render(&mut renderer, &view);
    assert_eq!(frame, empty_frame, "empty-indices GPU mesh drew pixels");
}

/// The batched encode path (the second Android test device perf follow-up): encoding
/// several sims' steps and quad expansions into ONE command buffer +
/// submit produces the same particle state and expanded vertices as the
/// one-shot `step` + `expand_quads` helpers, bit for bit. A zero-dt
/// encode is a no-op for the step and still expands (the paused-redraw
/// shape the demo's `upload_particles` uses).
#[test]
fn encoded_batch_matches_the_one_shot_helpers_bit_for_bit() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let settings = test_settings(32);
    let cam = test_camera(64, 64);
    let origin = Vec3::new(40.0, 0.0, 0.0);

    // Empty slice: a no-op (no encoder, no submit).
    let mut none: [GpuSim; 0] = [];
    GpuSim::submit_batch(&gpu.device, &gpu.queue, 1.0 / 60.0, &cam, &mut none);

    let mut one_shot_a = make_sim(&gpu, settings);
    let mut one_shot_b = make_sim(&gpu, settings);
    let mut batched = [make_sim(&gpu, settings), make_sim(&gpu, settings)];
    one_shot_a.emit(origin, Vec3::new(-1.0, 0.0, 0.0), 10);
    one_shot_b.emit(origin, Vec3::new(-1.0, 0.0, 0.0), 10);
    for s in &mut batched {
        s.emit(origin, Vec3::new(-1.0, 0.0, 0.0), 10);
    }

    for _ in 0..30 {
        one_shot_a.step(1.0 / 60.0);
        one_shot_b.step(1.0 / 60.0);
        // One submit for both sims' steps and both expansions.
        GpuSim::submit_batch(&gpu.device, &gpu.queue, 1.0 / 60.0, &cam, &mut batched);
    }
    one_shot_a.expand_quads(&cam);
    one_shot_b.expand_quads(&cam);

    // Paused-redraw shape: dt == 0 encodes no step, still expands.
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("paused expand"),
        });
    batched[0].encode_step(&mut encoder, 0.0);
    batched[0].encode_expand_quads(&mut encoder, &cam);
    gpu.queue.submit([encoder.finish()]);

    let raw = |sim: &GpuSim| -> Vec<u8> {
        compute::readback(
            &gpu.device,
            &gpu.queue,
            sim.quad_buffer(),
            sim.quad_buffer().size(),
        )
    };
    for (label, batched_sim, one_shot) in [
        ("a", &batched[0], &one_shot_a),
        ("b", &batched[1], &one_shot_b),
    ] {
        let got = raw(batched_sim);
        let want = raw(one_shot);
        assert_eq!(
            got, want,
            "batched quad buffer {label} differs from the one-shot path"
        );
    }
    assert_eq!(
        batched[0].positions(),
        one_shot_a.positions(),
        "batched particle state differs (a)"
    );
    assert_eq!(
        batched[1].positions(),
        one_shot_b.positions(),
        "batched particle state differs (b)"
    );
    assert_eq!(batched[0].alive(), one_shot_a.alive());
    assert_eq!(batched[1].alive(), one_shot_b.alive());
    assert!(batched[0].alive() > 0, "the burst is vacuously dead");
    eprintln!(
        "evidence: submit_batch (2 sims, 1 submit/frame, 30 frames) bit-identical to \
         one-shot step+expand; alive={} quads_bytes={}",
        batched[0].alive(),
        raw(&batched[0]).len()
    );
}
