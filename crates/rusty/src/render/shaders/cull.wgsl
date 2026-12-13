// GPU frustum culling — the compute sibling of `camera.rs`'s
// `Frustum::intersects_aabb`. One invocation per draw: the draw's world AABB
// (mesh bounds × model matrix) against the six frustum planes, positive-vertex
// test exactly as the CPU does it (the plane furthest along its normal decides;
// inside means `signed_distance >= 0`, the CPU's inclusive edge), and a
// `DrawIndexedIndirectArgs` record per draw: visible draws carry
// `(index_count, 1, 0, 0, 0)` — the same parameters the direct path's
// `draw_indexed(0..index_count, 0, 0..1)` issues — culled draws carry zeroes
// and draw nothing.
//
// Layout: one fixed 20-byte record per draw slot (slot = draw index), NOT a
// compacted visible-only list. Compaction needs the consuming pass to know
// per-draw bind-group state (material, velocity offset) from a list the CPU
// never sees; the fixed slot keeps the frame pixel-identical to direct draws
// by construction. See `render/cull.rs` for the full rationale.
//
// Struct layout: every vector is a vec4 with explicit u32 pads — a `vec3`
// member re-aligns the next member to 16 and moves the field offsets away
// from the Rust mirror's (the crate's uniform-reallocation trap, caught by
// `cull_records_match_the_wgsl_and_wgpu_layouts`). The record choice is
// if/else, not `select`: naga rejects `select` over struct types.
//
// `@WORKGROUP_SIZE@` is substituted with the adapter-clamped edge before the
// module compiles (see `render::compute`).

struct CullUniform {
    planes: array<vec4<f32>, 6>,
    draw_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
};

struct DrawBounds {
    aabb_min: vec4<f32>,
    index_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    aabb_max: vec4<f32>,
};

// Mirrors wgpu 31's `DrawIndexedIndirectArgs`: five u32s. `base_vertex` is
// i32 on the Rust side and always 0 here, so the bytes are identical.
struct CullArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> u: CullUniform;
@group(0) @binding(1) var<storage, read> draws: array<DrawBounds>;
@group(0) @binding(2) var<storage, read_write> args: array<CullArgs>;

// `Aabb::is_empty`: the box's largest max below its smallest min. An empty
// box means "no bounds known" (a dynamic mesh before its first upload): the
// draw is kept — culling is conservative and never hides geometry. (The CPU
// `intersects_aabb` would cull such a box; the equivalence tests use real
// bounds, where the two agree.)
fn is_empty(aabb_min: vec3<f32>, aabb_max: vec3<f32>) -> bool {
    return max(aabb_max.x, max(aabb_max.y, aabb_max.z))
        < min(aabb_min.x, min(aabb_min.y, aabb_min.z));
}

@compute @workgroup_size(@WORKGROUP_SIZE@)
fn cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= u.draw_count {
        return;
    }
    let d = draws[i];
    var visible = true;
    if !is_empty(d.aabb_min.xyz, d.aabb_max.xyz) {
        for (var p = 0u; p < 6u; p++) {
            let pl = u.planes[p];
            let n = pl.xyz;
            // The positive vertex: the corner furthest along the plane normal
            // (`Frustum::intersects_aabb`'s choice), inclusive edge as the
            // CPU's `signed_distance >= 0`.
            let px = select(d.aabb_min.x, d.aabb_max.x, n.x >= 0.0);
            let py = select(d.aabb_min.y, d.aabb_max.y, n.y >= 0.0);
            let pz = select(d.aabb_min.z, d.aabb_max.z, n.z >= 0.0);
            if dot(n, vec3<f32>(px, py, pz)) + pl.w < 0.0 {
                visible = false;
                break;
            }
        }
    }
    if visible {
        args[i] = CullArgs(d.index_count, 1u, 0u, 0u, 0u);
    } else {
        args[i] = CullArgs(0u, 0u, 0u, 0u, 0u);
    }
}