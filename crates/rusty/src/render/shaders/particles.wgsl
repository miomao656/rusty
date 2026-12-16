// GPU particle simulation — the compute mirror of `particles.rs`'s CPU
// reference (`ParticleSim::step` + `spawn_one`). Two entry points run as two
// compute passes per step, in the CPU's order:
//
//   1. `integrate` — one invocation per slot: life, then the kill check,
//      then velocity (gravity, then drag), then position. The size ramp is
//      derived from life/max life at draw time, so no size field is stored.
//   2. `emit` — a single invocation: the burst from `GpuSim::emit`, or the
//      armed continuous emission (`emit_rate * dt` through the accumulator).
//
// The arithmetic mirrors the CPU step for step — same Euler order, same
// ring-buffer cursor, same xorshift32 stream (three draws per spawn) — so
// the two paths agree; the equivalence test bounds the drift at 1e-3 per
// component. A slot with `life <= 0` is dead and reads back as zeros.
//
// `@WORKGROUP_SIZE@` is substituted with the adapter-clamped edge before the
// module compiles (see `render::compute`).

struct ParticleUniform {
    emitter_origin: vec4<f32>,
    emitter_direction: vec4<f32>,
    // xyz gravity, w drag.
    gravity: vec4<f32>,
    // dt, emit_rate, lifetime, spread.
    timing: vec4<f32>,
    // speed, size_start, size_end, pad.
    motion: vec4<f32>,
    // max_particles, armed, burst, pad.
    counts: vec4<u32>,
};

struct EmissionState {
    cursor: u32,
    emit_accum: f32,
    rng: u32,
    // Padding so the block stays 16 bytes, mirroring the Rust struct.
    pad: u32,
};

struct Particle {
    // xyz position, w remaining life (<= 0: dead).
    pos_life: vec4<f32>,
    // xyz velocity, w max life.
    vel_max_life: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ParticleUniform;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> state: array<EmissionState>;

/// xorshift32 mapped into `0..1` — the CPU reference's `next_random`.
fn next_random(st: ptr<function, EmissionState>) -> f32 {
    var x = (*st).rng;
    x = x ^ (x << 13u);
    x = x ^ (x >> 17u);
    x = x ^ (x << 5u);
    (*st).rng = x;
    return f32(x >> 8u) / 16777216.0;
}

/// `Vec3::normalized`: unit length, zero when degenerate.
fn unit(v: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    return select(vec3<f32>(0.0), v / l, l > 1e-8);
}

/// One particle into the next ring slot — the CPU reference's `spawn_one`.
fn spawn_one(st: ptr<function, EmissionState>) {
    let slot = (*st).cursor;
    let d = u.emitter_direction.xyz;
    let dir = select(vec3<f32>(1.0, 0.0, 0.0), unit(d), dot(d, d) > 1e-8);
    // The draws are sequential statements: the stream order is the CPU's.
    let jx = next_random(st) - 0.5;
    let jy = next_random(st) - 0.5;
    let jz = next_random(st) - 0.5;
    let jitter = vec3<f32>(jx, jy, jz) * 2.0 * u.timing.w;
    let vel = unit(dir + jitter) * u.motion.x;
    let life = max(u.timing.z, 0.0);
    particles[slot].pos_life = vec4<f32>(u.emitter_origin.xyz, life);
    particles[slot].vel_max_life = vec4<f32>(vel, life);
    (*st).cursor = (slot + 1u) % u.counts.x;
}

@compute @workgroup_size(@WORKGROUP_SIZE@)
fn integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= u.counts.x {
        return;
    }
    var p = particles[i];
    if p.pos_life.w <= 0.0 {
        return;
    }
    let dt = u.timing.x;
    let drag = u.gravity.w;
    p.pos_life.w = p.pos_life.w - dt;
    if p.pos_life.w <= 0.0 {
        // Dead slot: all zeros, exactly like the CPU's `CpuParticle::dead`.
        p.pos_life = vec4<f32>(0.0);
        p.vel_max_life = vec4<f32>(0.0);
        particles[i] = p;
        return;
    }
    // Drag is exponential so a large dt cannot flip the velocity's sign.
    let damping = select(1.0, exp(-drag * dt), drag > 0.0);
    p.vel_max_life = vec4<f32>(
        (p.vel_max_life.xyz + u.gravity.xyz * dt) * damping,
        p.vel_max_life.w,
    );
    p.pos_life = vec4<f32>(
        p.pos_life.xyz + p.vel_max_life.xyz * dt,
        p.pos_life.w,
    );
    particles[i] = p;
}

@compute @workgroup_size(1)
fn emit(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u {
        return;
    }
    var st = state[0];
    let burst = u.counts.z;
    if burst > 0u {
        // `GpuSim::emit`'s burst: spawn `burst`, leave the accumulator alone.
        for (var s = 0u; s < burst; s++) {
            spawn_one(&st);
        }
    } else if u.counts.y != 0u && u.timing.y > 0.0 {
        // Armed continuous emission, after every slot has integrated.
        let acc = st.emit_accum + u.timing.y * u.timing.x;
        let n = u32(acc);
        for (var s = 0u; s < n; s++) {
            spawn_one(&st);
        }
        st.emit_accum = acc - f32(n);
    }
    state[0] = st;
}