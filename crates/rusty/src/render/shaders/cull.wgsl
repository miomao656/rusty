// GPU culling — the compute sibling of `camera.rs`'s `Frustum::intersects_aabb`
// (frustum half) plus a depth-based occlusion test (occlusion half). One
// invocation per draw: the draw's world AABB (mesh bounds × model matrix)
// against the six frustum planes, positive-vertex test exactly as the CPU does
// it (the plane furthest along its normal decides; inside means
// `signed_distance >= 0`, the CPU's inclusive edge). The occlusion half runs
// first (the `occlude` entry, one workgroup per draw) and writes a per-draw
// flag; the `cull` entry ANDs the flags into the frustum test when the
// uniform's `occlude` switch is on.
//
// Occlusion (the `occlude` entry) tests the draw against THIS frame's depth
// resolve — the depth pre-pass wrote it earlier in the same encoder, so there
// is no latency and no camera staleness. Conservative by construction: the
// draw is flagged occluded only when EVERY pixel of its screen-space footprint
// carries a depth strictly in front of the draw's nearest depth (minus a
// safety margin). An empty AABB, a corner behind the camera, an off-target or
// over-budget footprint, or any pixel where the draw could be in front all
// keep the draw — a false-keep is free, a false-occlusion is a visual bug.
// The workgroup reduction is an OR over per-thread keep bits folded serially
// by thread 0 — occluded iff no thread found a visible pixel; deterministic,
// no atomics (the module's no-atomics rule).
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
    // The frame's view-projection (column-major, mirrors the Rust `Mat4::m`
    // and WGSL's mat4x4) — the occlusion entry projects the AABB corners.
    vp: mat4x4<f32>,
    planes: array<vec4<f32>, 6>,
    draw_count: u32,
    compact: u32,
    occlude: u32,
    depth_w: u32,
    depth_h: u32,
    z_scale: f32,
    z_bias: f32,
    z_margin: f32,
    max_footprint: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
    _pad4: u32,
    _pad5: u32,
    _pad6: u32,
    _pad7: u32,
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
// Occlusion: the per-draw occlusion flag (1 = the occlusion test proved the
// draw fully hidden, 0 = keep) and the depth resolve the `occlude` entry
// samples. The cull entry reads the flags only when `u.occlude` is on; the
// texture binding exists for every entry of the layout (the cull/compact
// entries simply never declare it).
@group(0) @binding(7) var<storage, read_write> occ_flags: array<u32>;
@group(0) @binding(8) var depth_tex: texture_depth_2d;

// The compaction entry's workgroup scratch (module scope — `var<workgroup>`
// is global-only): one u32 per thread of the single compacting workgroup.
var<workgroup> partial: array<u32, 64>;
// The occlusion entry's keep bits: one u32 per thread of a draw's workgroup.
var<workgroup> occ_red: array<u32, 64>;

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
    // The occlusion half: a flagged draw (fully hidden behind this frame's
    // depth) never reaches the indirect list, even though the frustum keeps it.
    if u.occlude != 0u && occ_flags[i] != 0u {
        visible = false;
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

// The occlusion test: one workgroup per draw (`gid.x / WG` is the draw index;
// every thread of a workgroup shares it). The draw's world AABB is projected
// through the frame's view-projection; when all eight corners are in front of
// the camera (w > 0) the screen-space footprint is a conservative pixel box
// (each edge grown by half a pixel, then floored/ceiled to whole pixels).
// The draw is occluded only when every pixel of that box carries a depth
// strictly in front of the draw's nearest depth (`zmin` mapped to buffer
// units minus the margin): any pixel where the draw could be in front — or
// any doubt at all — keeps it. The footprint is thread-strided across the
// workgroup; the OR-reduction is thread 0 folding the per-thread keep bits in
// a fixed order — occluded iff no thread found a visible pixel (deterministic,
// no atomics).
@compute @workgroup_size(@WORKGROUP_SIZE@)
fn occlude(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = gid.x / WG;
    let t = lid.x;
    if i >= u.draw_count {
        return;
    }
    let d = draws[i];
    var keep = false;
    if is_empty(d.aabb_min.xyz, d.aabb_max.xyz) {
        // No bounds known (a dynamic mesh before its first upload): keep —
        // the frustum half's rule, culling never hides geometry.
        keep = true;
    } else {
        var minx = 1e30;
        var maxx = -1e30;
        var miny = 1e30;
        var maxy = -1e30;
        var zmin = 1e30;
        var behind = false;
        for (var c = 0u; c < 8u; c++) {
            let wx = select(d.aabb_min.x, d.aabb_max.x, (c & 1u) != 0u);
            let wy = select(d.aabb_min.y, d.aabb_max.y, (c & 2u) != 0u);
            let wz = select(d.aabb_min.z, d.aabb_max.z, (c & 4u) != 0u);
            let clip = u.vp * vec4<f32>(wx, wy, wz, 1.0);
            if clip.w <= 1e-6 {
                behind = true;
            }
            let ndc = clip.xyz / clip.w;
            // The corners' min NDC z is the volume's nearest depth (a
            // projective map's extremum over a box is at a vertex, and every
            // corner passed the w > 0 test).
            zmin = min(zmin, ndc.z);
            // NDC [-1, 1] -> texture [0, 1], y flipped (NDC up = row 0).
            let sx = (ndc.x + 1.0) * 0.5;
            let sy = (1.0 - ndc.y) * 0.5;
            minx = min(minx, sx);
            maxx = max(maxx, sx);
            miny = min(miny, sy);
            maxy = max(maxy, sy);
        }
        if behind {
            // A corner behind the camera: the footprint is not a well-defined
            // box — keep (the frustum half owns the near-plane cases).
            keep = true;
        } else {
            let fw = f32(u.depth_w);
            let fh = f32(u.depth_h);
            // Conservative pixel box: grow each edge by half a pixel, then
            // floor/ceil. `px0 <= px1` and `py0 <= py1` hold by construction
            // (the clamps bound both into [0, W]/[0, H]).
            let px0 = u32(max(0.0, floor(clamp(minx, 0.0, 1.0) * fw - 0.5)));
            let py0 = u32(max(0.0, floor(clamp(miny, 0.0, 1.0) * fh - 0.5)));
            let px1 = min(u32(ceil(clamp(maxx, 0.0, 1.0) * fw + 0.5)), u.depth_w);
            let py1 = min(u32(ceil(clamp(maxy, 0.0, 1.0) * fh + 0.5)), u.depth_h);
            let area = (px1 - px0) * (py1 - py0);
            if area == 0u || area > u.max_footprint {
                // Empty footprint (entirely off-target: the frustum cull owns
                // that case) or too big to test within the budget: keep.
                keep = true;
            } else {
                // The draw's nearest depth in buffer units; a pixel occludes
                // it when the stored depth is strictly in front (smaller) by
                // more than the margin. Any pixel at or behind the margin
                // keeps the draw.
                let thresh = zmin * u.z_scale + u.z_bias - u.z_margin;
                let width = px1 - px0;
                // Every pixel is scanned by exactly one thread (`p` ranges
                // over `[0, area)`); threads past the pixel count have no
                // pixels and vote 0 — no evidence of visibility either way.
                for (var p = t; p < area; p += WG) {
                    let depth = textureLoad(depth_tex, vec2<u32>(px0 + p % width, py0 + p / width), 0u);
                    if depth >= thresh {
                        keep = true;
                        break;
                    }
                }
            }
        }
    }
    occ_red[t] = select(0u, 1u, keep);
    workgroupBarrier();
    if t == 0u {
        // OR of the keep votes: occluded iff NO thread found a pixel the draw
        // could show (every pixel proven in front). An AND would demand every
        // thread hold a keep pixel — wrong for footprints that mix own pixels
        // with an occluder's, and never conservative.
        var any_keep = 0u;
        for (var e = 0u; e < WG; e++) {
            any_keep = any_keep | occ_red[e];
        }
        // 1 = occluded, 0 = keep.
        occ_flags[i] = 1u - any_keep;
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
