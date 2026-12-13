// GPU frustum culling — the compute sibling of `camera.rs`'s
// `Frustum::intersects_aabb`. One invocation per draw: the draw's world AABB
// (mesh bounds × model matrix) against the six frustum planes, positive-vertex
// test exactly as the CPU does it (the plane furthest along its normal decides;
// inside means `signed_distance >= 0`, the CPU's inclusive edge).
//
// Two output modes, selected by `CullUniform::compact`:
//
// - **Fixed slot** (off): one `DrawIndexedIndirectArgs` record per draw slot
//   (slot = draw index) — visible draws carry `(index_count, 1, 0, 0, 0)`,
//   the same parameters the direct path's `draw_indexed(0..index_count, 0,
//   0..1)` issues, culled draws carry zeroes and draw nothing.
// - **Compacted** (on): the `cull` entry writes a visibility flag per draw,
//   and the `compact` entry (one workgroup) prefix-sums the flags and scatters
//   the visible records into a visible-only list — `cargs[rank]` = the record,
//   `slots[rank]` = the source slot, `count` = the visible total. The
//   consuming pass issues one indirect draw per visible slot at its compacted
//   position (rank), with per-draw state keyed by the source slot: no zero
//   records, no fixed-slot assumption.
//
// Determinism: the compacting entry is a single-workgroup prefix sum — no
// atomics — so the list comes out in source-slot order, identical across runs.
// (An atomic counter append would make the append order nondeterministic;
// per-draw state keyed by source slot would absorb that, but the prefix sum
// is deterministic by construction and needs no atomic support on any
// backend.)
//
// The source slot rides in the parallel `slots` buffer, NOT in the record:
// `first_index`/`base_vertex` feed the GPU draw itself (offsetting them would
// draw the wrong geometry), so the record stays a pure geometry payload and
// the CPU-side per-draw state lookup reads the slot from `slots`.
//
// Struct layout: every vector is a vec4 with explicit u32 pads — a `vec3`
// member re-aligns the next member to 16 and moves the field offsets away
// from the Rust mirror's (the crate's uniform-reallocation trap, caught by
// `cull_records_match_the_wgsl_and_wgpu_layouts`). The record choice is
// if/else, not `select`: naga rejects `select` over struct types.
//
// `@WORKGROUP_SIZE@` is substituted with the adapter-clamped edge before the
// module compiles (see `render::compute`); the prefix-sum entry's workgroup
// scratch is sized for it (at most 64 — `DESIRED_WORKGROUP_SIZE`).

// The workgroup edge, from the same substitution (WGSL has no workgroup-size
// builtin; the compaction entry needs it for its scan bounds).
const WG: u32 = @WORKGROUP_SIZE@;

struct CullUniform {
    planes: array<vec4<f32>, 6>,
    draw_count: u32,
    compact: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
    _pad4: u32,
    _pad5: u32,
    _pad6: u32,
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
// Compacted mode: the flag per draw, the compacted record list, the parallel
// source-slot list and the device-side visible count.
@group(0) @binding(3) var<storage, read_write> flags: array<u32>;
@group(0) @binding(4) var<storage, read_write> cargs: array<CullArgs>;
@group(0) @binding(5) var<storage, read_write> slots: array<u32>;
@group(0) @binding(6) var<storage, read_write> count: array<u32, 1>;

// The compaction entry's workgroup scratch (module scope — `var<workgroup>`
// is global-only): one u32 per thread of the single compacting workgroup.
var<workgroup> partial: array<u32, 64>;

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
    if u.compact != 0u {
        if visible {
            flags[i] = 1u;
        } else {
            flags[i] = 0u;
        }
    } else if visible {
        args[i] = CullArgs(d.index_count, 1u, 0u, 0u, 0u);
    } else {
        args[i] = CullArgs(0u, 0u, 0u, 0u, 0u);
    }
}

// The compaction: one workgroup over the whole draw set (at most
// MAX_CULL_DRAWS = 2048). Prefix-sum the visibility flags (Hillis-Steele over
// per-thread partial sums), then scatter the visible records into the
// compacted list at their rank — source-slot order by construction, so the
// list is deterministic and the consuming pass can address each record by
// position while keeping per-draw state keyed by the source slot.
@compute @workgroup_size(@WORKGROUP_SIZE@)
fn compact(@builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    let n = u.draw_count;
    // This thread's slice of the flags: ceil(n / wg) elements each.
    let k = (n + WG - 1u) / WG;
    let start = t * k;
    var sum = 0u;
    for (var e = 0u; e < k; e++) {
        let i = start + e;
        if i < n {
            sum += flags[i];
        }
    }
    partial[t] = sum;
    workgroupBarrier();
    // Inclusive Hillis-Steele scan over partial[0..wg): each step snapshots
    // every thread's value, barriers, reads the neighbour, barriers, writes —
    // the write-after-read separation is what keeps the steps correct with a
    // single array.
    var off = 1u;
    loop {
        if off >= WG {
            break;
        }
        var v = partial[t];
        workgroupBarrier();
        var w = v;
        if t >= off {
            w = v + partial[t - off];
        }
        workgroupBarrier();
        partial[t] = w;
        workgroupBarrier();
        off *= 2u;
    }
    // This thread's exclusive base: the inclusive scan value minus its own
    // partial sum.
    var pos = partial[t] - sum;
    for (var e = 0u; e < k; e++) {
        let i = start + e;
        if i < n && flags[i] != 0u {
            cargs[pos] = CullArgs(draws[i].index_count, 1u, 0u, 0u, 0u);
            slots[pos] = i;
            pos += 1u;
        }
    }
    // The last thread's inclusive value is the total; the scan loop's final
    // barrier makes every partial final before this read.
    if t == 0u {
        count[0] = partial[WG - 1u];
    }
}
