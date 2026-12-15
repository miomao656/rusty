//! Integration coverage for the compute foundation, the GPU particle
//! simulation and GPU skinning: the GPU≡CPU equivalence proofs,
//! determinism, the emission/recycling behaviour and the weight
//! normalisation, all measured against the untouched CPU references in
//! `render::particles` and `render::anim`.
//!
//! The tests build a real offscreen [`Gpu`] under `gpu_lock` (lavapipe
//! segfaults on concurrent device creation) and read the GPU state back
//! through [`GpuSim::positions`] / [`GpuSim::velocities`] / [`GpuSim::alive`],
//! or [`GpuSkin::skinned`], the same readback seam a renderer consumer would
//! use.

use rusty::engine::Capabilities;
use rusty::math::{Mat4, Vec3, deg};
use rusty::render::anim::{GpuSkin, skin};
use rusty::render::backend::Gpu;
use rusty::render::mesh::Vertex;
use rusty::render::particles::{GpuSim, ParticleSettings, ParticleSim, gpu_particles_supported};

/// Serialise GPU device creation across this test binary (same workaround as
/// the other coverage files; the crate's own lock is `#[cfg(test)]`).
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The adapter's real compute limits, shaped into the `Capabilities` the sim
/// clamps its workgroup size against. `Capabilities::from_gpu` is private;
/// these are the same fields it fills.
fn compute_caps(gpu: &Gpu) -> Capabilities {
    let limits = gpu.adapter.limits();
    Capabilities {
        compute: true,
        shader_int64: gpu_particles_supported(gpu.device.features()),
        max_compute_workgroup_size: Vec3::new(
            limits.max_compute_workgroup_size_x as f32,
            limits.max_compute_workgroup_size_y as f32,
            limits.max_compute_workgroup_size_z as f32,
        ),
        ..Default::default()
    }
}

/// The GPU sim and the CPU reference, run from the same seed and config for
/// 120 steps, agree slot for slot: every position and velocity component
/// within 1e-3, and the alive counts exactly (the life arithmetic is plain
/// IEEE f32 on both paths, so kills happen on the same step).
///
/// Gravity and speed are scaled below the defaults so positions stay in the
/// hundreds over the run: the two paths execute the same Euler scheme, but
/// the GPU contracts some mul+adds into FMAs and `exp` differs by an ULP or
/// two, and that rounding drift grows with position magnitude. At the card's
/// 1e-3 absolute bound the config has to keep |pos| small enough for the
/// bound to be meaningful across FPUs; the scheme equivalence is the
/// assertion, and a wrong scheme drifts by whole velocity steps, not by
/// rounding.
#[test]
fn gpu_particle_sim_matches_the_cpu_reference() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let caps = compute_caps(&gpu);
    let settings = ParticleSettings {
        max_particles: 512,
        gravity: Vec3::new(0.0, 0.0, -200.0),
        speed: 50.0,
        ..ParticleSettings::default()
    };
    let origin = Vec3::new(1.0, 2.0, 3.0);
    let mut cpu = ParticleSim::new(settings);
    let mut sim = GpuSim::new(&gpu.device, &gpu.queue, &caps, settings)
        .expect("SHADER_INT64 is advertised on the test adapter");
    cpu.emit(origin, Vec3::X, 8);
    sim.emit(origin, Vec3::X, 8);
    for _ in 0..120 {
        cpu.step(1.0 / 60.0);
        sim.step(1.0 / 60.0);
    }
    let positions = sim.positions();
    let velocities = sim.velocities();
    assert_eq!(positions.len(), cpu.particles.len());
    assert!(cpu.alive() > 100, "the sim is not vacuously empty");
    assert_eq!(sim.alive(), cpu.alive(), "alive counts diverged");
    let eps = 1e-3f32;
    for (i, ((p, v), c)) in positions
        .iter()
        .zip(velocities.iter())
        .zip(cpu.particles.iter())
        .enumerate()
    {
        assert!(
            (p.x - c.pos.x).abs() < eps,
            "slot {i} pos.x: {p:?} vs {:?}",
            c.pos
        );
        assert!(
            (p.y - c.pos.y).abs() < eps,
            "slot {i} pos.y: {p:?} vs {:?}",
            c.pos
        );
        assert!(
            (p.z - c.pos.z).abs() < eps,
            "slot {i} pos.z: {p:?} vs {:?}",
            c.pos
        );
        assert!(
            (v.x - c.vel.x).abs() < eps,
            "slot {i} vel.x: {v:?} vs {:?}",
            c.vel
        );
        assert!(
            (v.y - c.vel.y).abs() < eps,
            "slot {i} vel.y: {v:?} vs {:?}",
            c.vel
        );
        assert!(
            (v.z - c.vel.z).abs() < eps,
            "slot {i} vel.z: {v:?} vs {:?}",
            c.vel
        );
    }
}

/// Two GPU sims from the same seed and config produce identical readbacks,
/// bit for bit: the xorshift64 stream, the ring cursor and the accumulator
/// are all shader-owned state, and nothing else varies between runs.
#[test]
fn gpu_particle_sim_is_deterministic() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let caps = compute_caps(&gpu);
    let settings = ParticleSettings {
        max_particles: 256,
        ..ParticleSettings::default()
    };
    let origin = Vec3::new(-4.0, 0.5, 9.0);
    let run = || {
        let mut sim = GpuSim::new(&gpu.device, &gpu.queue, &caps, settings)
            .expect("SHADER_INT64 is advertised on the test adapter");
        sim.emit(origin, Vec3::X, 4);
        for _ in 0..120 {
            sim.step(1.0 / 60.0);
        }
        (sim.positions(), sim.velocities(), sim.alive())
    };
    let a = run();
    let b = run();
    assert_eq!(a.0, b.0, "positions diverged between runs");
    assert_eq!(a.1, b.1, "velocities diverged between runs");
    assert_eq!(a.2, b.2, "alive counts diverged between runs");
}

/// Emission rate, the armed gate, dead-slot recycling and the zero-burst /
/// zero-step edges, all matched against the CPU reference: the alive counts
/// agree on every one of 240 steps through a ring that wraps many times, and
/// the positions stay in lockstep afterwards.
#[test]
fn gpu_particle_emission_and_recycling_match_the_reference() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let caps = compute_caps(&gpu);
    // A tight ring: 16 slots, 30 emissions per second, half-second lives —
    // the cursor wraps repeatedly and dead slots are recycled in-shader.
    let settings = ParticleSettings {
        max_particles: 16,
        emit_rate: 30.0,
        lifetime: 0.5,
        drag: 0.0,
        ..ParticleSettings::default()
    };
    let origin = Vec3::new(0.0, 0.0, 10.0);
    let mut cpu = ParticleSim::new(settings);
    let mut sim = GpuSim::new(&gpu.device, &gpu.queue, &caps, settings)
        .expect("SHADER_INT64 is advertised on the test adapter");
    // Unarmed: both stay empty.
    assert_eq!(sim.alive(), 0);
    assert!(cpu.is_empty());
    // Arming with a zero burst spawns nothing on either path.
    cpu.emit(origin, Vec3::X, 0);
    sim.emit(origin, Vec3::X, 0);
    assert_eq!(sim.alive(), 0);
    assert!(cpu.is_empty());
    // The burst: five particles, and a zero step changes nothing.
    cpu.emit(origin, Vec3::X, 5);
    sim.emit(origin, Vec3::X, 5);
    assert_eq!(sim.alive(), 5);
    sim.step(0.0);
    cpu.step(0.0);
    assert_eq!(sim.alive(), cpu.alive());
    for step in 0..240 {
        cpu.step(1.0 / 60.0);
        sim.step(1.0 / 60.0);
        assert_eq!(
            sim.alive(),
            cpu.alive(),
            "step {step}: alive counts diverged"
        );
        assert!(cpu.alive() <= 16, "step {step}: ring grew past its slots");
    }
    // Recycling stayed in lockstep: every position still agrees.
    let positions = sim.positions();
    let eps = 1e-3f32;
    for (i, (p, c)) in positions.iter().zip(cpu.particles.iter()).enumerate() {
        assert!(
            (p.x - c.pos.x).abs() < eps,
            "slot {i} pos.x: {p:?} vs {:?}",
            c.pos
        );
        assert!(
            (p.y - c.pos.y).abs() < eps,
            "slot {i} pos.y: {p:?} vs {:?}",
            c.pos
        );
        assert!(
            (p.z - c.pos.z).abs() < eps,
            "slot {i} pos.z: {p:?} vs {:?}",
            c.pos
        );
    }
}

/// A synthetic weighted mesh in the `skin()` shapes, sized to exercise every
/// branch the CPU oracle takes: rest poses (no weights, invalid index only),
/// single/multi/duplicate-bone blends, unnormalized weights, a zero bone that
/// makes the blend singular, and non-unit plus zero normals. The bone
/// matrices stay within a few units and near unit scale so the 1e-4
/// equivalence bound is meaningful across the FMAs the GPU may contract.
struct SkinFixture {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<[u32; 4]>,
    values: Vec<[f32; 4]>,
    bones: Vec<Mat4>,
}

fn skin_fixture() -> SkinFixture {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.5, 0.25],
        [0.5, -0.5, 1.0],
        [0.0, 1.0, -0.5],
        [0.25, 0.25, 0.25],
        [-0.75, 0.0, 0.5],
        [1.0, 1.0, 0.0],
        [0.0, -1.0, 0.75],
        [0.5, 0.5, -0.5],
        [0.125, -0.25, 0.375],
    ];
    let normals = vec![
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let indices = vec![
        [0, 0, 0, 0], // v0: no weights at all -> rest pose
        [1, 0, 0, 0], // v1: single bone
        [0, 2, 0, 0], // v2: two-bone blend
        [1, 3, 0, 0], // v3: unnormalized (sum 3), bone 3 is zero
        [9, 0, 0, 0], // v4: invalid index only -> rest pose
        [0, 1, 2, 3], // v5: all four bones
        [2, 2, 2, 2], // v6: duplicate bone, sum 4
        [3, 0, 0, 0], // v7: only the zero bone -> singular blend
        [1, 1, 0, 0], // v8: zero value on valid bones
        [3, 1, 2, 0], // v9: unnormalized (sum 2), includes the zero bone
        [2, 0, 3, 0], // v10: sum 1, includes the zero bone
    ];
    let values = vec![
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
        [2.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.25, 0.25, 0.25, 0.25],
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.5, 0.5, 0.0],
        [0.25, 0.25, 0.25, 0.25],
    ];
    let bones = vec![
        Mat4::IDENTITY,
        Mat4::translation(Vec3::new(2.0, 0.0, 0.0)),
        Mat4::scaling(Vec3::new(2.0, 1.0, 0.5)) * Mat4::rotation_z(deg(45.0)),
        Mat4::ZERO,
    ];
    SkinFixture {
        positions,
        normals,
        indices,
        values,
        bones,
    }
}

/// The GPU skin pass and the CPU `skin()` oracle, fed the same rest pose,
/// weights and bone matrices, agree component for component within 1e-4: the
/// same weight normalisation over the bones that exist, the same k-ascending
/// element-wise blend, the same homogeneous divide guard on the position and
/// the same inverse-transpose normal handling (the CPU's `normal_matrix`,
/// not a shortcut upper-3x3 — identical inputs, identical order). The GPU
/// may contract some mul+adds into FMAs, which is what the 1e-4 bound absorbs.
#[test]
fn gpu_skin_matches_the_cpu_skin_oracle() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let caps = compute_caps(&gpu);
    let SkinFixture {
        positions,
        normals,
        indices,
        values,
        bones,
    } = skin_fixture();

    let mut cpu_pos = Vec::new();
    let mut cpu_nrm = Vec::new();
    skin(
        &positions,
        &normals,
        &indices,
        &values,
        &bones,
        &mut cpu_pos,
        &mut cpu_nrm,
    );
    assert!(
        cpu_pos
            .iter()
            .zip(positions.iter())
            .any(|(p, rest)| p != rest),
        "the fixture is vacuously all rest poses"
    );

    let mut gpu_skin = GpuSkin::new(
        &gpu.device,
        &gpu.queue,
        &caps,
        positions.len() as u32,
        bones.len() as u32,
    );
    gpu_skin.set_input(&positions, &normals);
    gpu_skin.set_weights(&indices, &values);
    gpu_skin.set_bones(&bones);
    gpu_skin.skin();
    let (gpu_pos, gpu_nrm) = gpu_skin.skinned();

    assert_eq!(gpu_pos.len(), cpu_pos.len());
    assert_eq!(gpu_nrm.len(), cpu_nrm.len());
    let eps = 1e-4f32;
    for (i, ((gp, gn), (cp, cn))) in gpu_pos
        .iter()
        .zip(gpu_nrm.iter())
        .zip(cpu_pos.iter().zip(cpu_nrm.iter()))
        .enumerate()
    {
        for k in 0..3 {
            assert!(
                (gp[k] - cp[k]).abs() < eps,
                "vertex {i} pos[{k}]: {gp:?} vs {cp:?}"
            );
            assert!(
                (gn[k] - cn[k]).abs() < eps,
                "vertex {i} nrm[{k}]: {gn:?} vs {cn:?}"
            );
        }
    }

    // The same equivalence through the consumer seam: `skin_into` overwrites
    // pos/normal in the dynamic vertex layout and leaves uv/tangent as the
    // caller had them — the values it writes are the readback's, exactly.
    let mut verts: Vec<Vertex> = positions
        .iter()
        .zip(normals.iter())
        .map(|(p, n)| Vertex::plain(Vec3::new(p[0], p[1], p[2]), Vec3::new(n[0], n[1], n[2])))
        .collect();
    for v in verts.iter_mut() {
        v.uv = [0.25, 0.75];
        v.tangent = [9.0, 8.0, 7.0];
    }
    gpu_skin.skin_into(&mut verts);
    for (i, v) in verts.iter().enumerate() {
        assert_eq!(v.pos, gpu_pos[i], "vertex {i} pos via skin_into");
        assert_eq!(v.normal, gpu_nrm[i], "vertex {i} normal via skin_into");
        assert_eq!(v.uv, [0.25, 0.75], "vertex {i} uv preserved");
        assert_eq!(v.tangent, [9.0, 8.0, 7.0], "vertex {i} tangent preserved");
    }
}

/// Two GPU skin passes from the same inputs produce identical readbacks, bit
/// for bit: every input is uploaded fresh and the pass is pure arithmetic, so
/// nothing varies between runs.
#[test]
fn gpu_skin_is_deterministic() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let caps = compute_caps(&gpu);
    let SkinFixture {
        positions,
        normals,
        indices,
        values,
        bones,
    } = skin_fixture();
    let run = || {
        let mut gpu_skin = GpuSkin::new(
            &gpu.device,
            &gpu.queue,
            &caps,
            positions.len() as u32,
            bones.len() as u32,
        );
        gpu_skin.set_input(&positions, &normals);
        gpu_skin.set_weights(&indices, &values);
        gpu_skin.set_bones(&bones);
        gpu_skin.skin();
        gpu_skin.skinned()
    };
    let a = run();
    let b = run();
    assert_eq!(a.0, b.0, "positions diverged between runs");
    assert_eq!(a.1, b.1, "normals diverged between runs");
}

/// Weights that do not sum to one are normalised by both paths: the GPU's
/// output for unnormalized input matches the CPU oracle, and matches the
/// GPU's output for the pre-normalised weights — the normalisation makes the
/// input scale irrelevant on the GPU exactly as it does in `skin()`.
#[test]
fn gpu_skin_normalizes_unnormalized_weights() {
    let _gpu = gpu_lock();
    let gpu = Gpu::new(None, None, 64, 64);
    let caps = compute_caps(&gpu);
    let positions = [[1.0f32, 0.5, 0.0]];
    let normals = [[0.0f32, 0.0, 1.0]];
    let indices = [[1u32, 3, 0, 0]];
    let raw = [[2.0f32, 1.0, 0.0, 0.0]];
    let normalised = [[2.0 / 3.0, 1.0 / 3.0, 0.0, 0.0]];
    let bones = vec![
        Mat4::IDENTITY,
        Mat4::translation(Vec3::new(2.0, 0.0, 0.0)),
        Mat4::rotation_z(deg(45.0)),
        Mat4::ZERO,
    ];

    let mut cpu_pos = Vec::new();
    let mut cpu_nrm = Vec::new();
    skin(
        &positions,
        &normals,
        &indices,
        &raw,
        &bones,
        &mut cpu_pos,
        &mut cpu_nrm,
    );

    let run = |values: &[[f32; 4]]| {
        let mut gpu_skin = GpuSkin::new(
            &gpu.device,
            &gpu.queue,
            &caps,
            positions.len() as u32,
            bones.len() as u32,
        );
        gpu_skin.set_input(&positions, &normals);
        gpu_skin.set_weights(&indices, values);
        gpu_skin.set_bones(&bones);
        gpu_skin.skin();
        gpu_skin.skinned()
    };
    let (raw_pos, raw_nrm) = run(&raw);
    let (norm_pos, norm_nrm) = run(&normalised);

    // The oracle normalises too: the GPU matches it on unnormalized input.
    let eps = 1e-4f32;
    for k in 0..3 {
        assert!(
            (raw_pos[0][k] - cpu_pos[0][k]).abs() < eps,
            "pos[{k}]: {:?} vs {:?}",
            raw_pos[0],
            cpu_pos[0]
        );
        assert!(
            (raw_nrm[0][k] - cpu_nrm[0][k]).abs() < eps,
            "nrm[{k}]: {:?} vs {:?}",
            raw_nrm[0],
            cpu_nrm[0]
        );
    }
    // Normalisation makes the input scale irrelevant on the GPU as well.
    for k in 0..3 {
        assert!(
            (raw_pos[0][k] - norm_pos[0][k]).abs() < 1e-6,
            "pos[{k}] scale-sensitive: {:?} vs {:?}",
            raw_pos[0],
            norm_pos[0]
        );
        assert!(
            (raw_nrm[0][k] - norm_nrm[0][k]).abs() < 1e-6,
            "nrm[{k}] scale-sensitive: {:?} vs {:?}",
            raw_nrm[0],
            norm_nrm[0]
        );
    }
    // Non-vacuous: the weighted vertex moved off its rest position.
    assert_ne!(raw_pos[0], positions[0]);
}
