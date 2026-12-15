// GPU particle draw expansion — the consumer of `particles.wgsl`'s state
// record. One invocation per particle slot expands the slot into a
// camera-facing quad (a billboard) in the output buffer, in
// `render::mesh::Vertex` order: 15 floats per vertex (pos 0..3, normal
// 3..6, uv 6..8, tangent 8..11, color 11..15), four vertices per slot,
// 60 floats (240 bytes) per slot. The output buffer is drawn as an
// ordinary mesh through `Renderer::add_gpu_mesh` — world-space vertices,
// identity model.
//
// The quad construction mirrors the CPU demo's `upload_particles`
// exactly: `age = 1 - life / max(max_life, 1e-6)` (clamped to 0..1 for
// the ramps, as `ParticleSim::step` clamps it for the size), size =
// `mix(size_start, size_end, age)`, half = size * 0.5, corners
// pos ∓ right·half ∓ up·half in the demo's order, normal =
// normalize(eye - pos) (zero when degenerate, like
// `Vec3::normalized`), uv (0,0) (1,0) (1,1) (0,1), tangent = right.
// The one deliberate difference from the demo: colour is a smooth
// per-particle mix over the whole life (rgb and alpha), not the demo's
// three age buckets — the vertex colour multiplies albedo incl. alpha
// in `scene.wgsl`, so an opaque material cuts out only near alpha 0
// while a blended material fades.
//
// A dead slot (life <= 0) writes four degenerate vertices at the
// particle's stored position (all zeros for a dead slot, like the
// CPU's `CpuParticle::dead`): finite attributes, zero-area triangles,
// no pixels — and never stale data from a previous life.
//
// `@WORKGROUP_SIZE@` is substituted with the adapter-clamped edge
// before the module compiles (see `render::compute`), like
// `particles.wgsl`.

struct Particle {
    // xyz position, w remaining life (<= 0: dead).
    pos_life: vec4<f32>,
    // xyz velocity, w max life.
    vel_max_life: vec4<f32>,
};

struct DrawParams {
    // Camera eye (xyz) and pad.
    eye: vec4<f32>,
    // Camera right (xyz) and pad.
    right: vec4<f32>,
    // Camera up (xyz) and pad.
    up: vec4<f32>,
    // Colour at birth, RGBA.
    color_start: vec4<f32>,
    // Colour at death, RGBA.
    color_end: vec4<f32>,
    // size_start, size_end, max_particles (as f32), pad.
    sizes: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: DrawParams;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> quads: array<f32>;

/// `Vec3::normalized`: unit length, zero when degenerate.
fn unit(v: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    return select(vec3<f32>(0.0), v / l, l > 1e-8);
}

/// Write one vertex of slot `slot`'s quad: 15 floats in `Vertex` order.
fn write_vertex(slot: u32, corner: u32, pos: vec3<f32>, normal: vec3<f32>, uv: vec2<f32>, tangent: vec3<f32>, color: vec4<f32>) {
    let base = slot * 60u + corner * 15u;
    quads[base + 0u] = pos.x;
    quads[base + 1u] = pos.y;
    quads[base + 2u] = pos.z;
    quads[base + 3u] = normal.x;
    quads[base + 4u] = normal.y;
    quads[base + 5u] = normal.z;
    quads[base + 6u] = uv.x;
    quads[base + 7u] = uv.y;
    quads[base + 8u] = tangent.x;
    quads[base + 9u] = tangent.y;
    quads[base + 10u] = tangent.z;
    quads[base + 11u] = color.x;
    quads[base + 12u] = color.y;
    quads[base + 13u] = color.z;
    quads[base + 14u] = color.w;
}

@compute @workgroup_size(@WORKGROUP_SIZE@)
fn expand(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if f32(i) >= u.sizes.z {
        return;
    }
    let p = particles[i];
    let pos = p.pos_life.xyz;
    let normal = unit(u.eye.xyz - pos);
    let tangent = u.right.xyz;
    if p.pos_life.w <= 0.0 {
        // Dead slot: four degenerate vertices at the particle origin —
        // finite, zero-area, no pixels, no stale data.
        write_vertex(i, 0u, pos, normal, vec2<f32>(0.0, 0.0), tangent, u.color_start);
        write_vertex(i, 1u, pos, normal, vec2<f32>(1.0, 0.0), tangent, u.color_start);
        write_vertex(i, 2u, pos, normal, vec2<f32>(1.0, 1.0), tangent, u.color_start);
        write_vertex(i, 3u, pos, normal, vec2<f32>(0.0, 1.0), tangent, u.color_start);
        return;
    }
    // The CPU ramps: age clamped, size + colour mixed over the life.
    let age = clamp(1.0 - p.pos_life.w / max(p.vel_max_life.w, 1e-6), 0.0, 1.0);
    let size = mix(u.sizes.x, u.sizes.y, age);
    let half = size * 0.5;
    let right = u.right.xyz;
    let up = u.up.xyz;
    // Corners in the demo's order.
    let c0 = pos - right * half - up * half;
    let c1 = pos + right * half - up * half;
    let c2 = pos + right * half + up * half;
    let c3 = pos - right * half + up * half;
    let color = mix(u.color_start, u.color_end, age);
    write_vertex(i, 0u, c0, normal, vec2<f32>(0.0, 0.0), tangent, color);
    write_vertex(i, 1u, c1, normal, vec2<f32>(1.0, 0.0), tangent, color);
    write_vertex(i, 2u, c2, normal, vec2<f32>(1.0, 1.0), tangent, color);
    write_vertex(i, 3u, c3, normal, vec2<f32>(0.0, 1.0), tangent, color);
}
