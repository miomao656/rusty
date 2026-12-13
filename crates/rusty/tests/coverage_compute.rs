//! Integration coverage for the compute foundation and the GPU particle
//! simulation: the GPU≡CPU equivalence proof, determinism, and the
//! emission/recycling behaviour, all measured against the untouched CPU
//! reference in `render::particles`.
//!
//! The tests build a real offscreen [`Gpu`] under `gpu_lock` (lavapipe
//! segfaults on concurrent device creation) and read the GPU state back
//! through [`GpuSim::positions`] / [`GpuSim::velocities`] / [`GpuSim::alive`],
//! the same readback seam a renderer consumer would use.

use rusty::engine::Capabilities;
use rusty::math::Vec3;
use rusty::render::backend::Gpu;
use rusty::render::particles::{GpuSim, ParticleSettings, ParticleSim};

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
    let mut sim = GpuSim::new(&gpu.device, &gpu.queue, &caps, settings);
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
        let mut sim = GpuSim::new(&gpu.device, &gpu.queue, &caps, settings);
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
    let mut sim = GpuSim::new(&gpu.device, &gpu.queue, &caps, settings);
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
