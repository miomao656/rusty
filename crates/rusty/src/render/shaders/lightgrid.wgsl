// GPU clustered light-list build — the compute sibling of `cluster.rs`'s
// `ClusterGrid::cull_lights`. One invocation per cluster: the cluster's
// screen tile and depth slice against every light's sphere, appending the
// overlapping light indices in ascending order — the CPU reference's
// per-light test inverted, with the same centre-depth NDC extent
// (`radius * p / depth`), the same behind-camera / depth-range / off-screen
// rejects, and the same texture-space (top-down) tile rows.
//
// The grid shape is fixed: 16×16 tiles × 16 logarithmic depth slices over
// [1, 10_000] — `render::lightgrid`'s constants, pinned to the CPU
// reference's `ClusterSettings::default` by a test. Per-cluster lists hold
// at most 64 light indices; counts clamp at the capacity (a fixed-capacity
// clustered list).
//
// Struct layout: vec4 fields with explicit pads — the crate's uniform-
// reallocation trap (a `vec3` member re-aligns the next member to 16).
// `@WORKGROUP_SIZE@` is substituted with the adapter-clamped edge before
// the module compiles (see `render::compute`).

struct LightGridUniform {
    vp : mat4x4<f32>,
    p00 : f32,
    p11 : f32,
    light_count : u32,
    _pad0 : u32,
};

struct ClusterLightData {
    position : vec4<f32>, // xyz + radius
    color : vec4<f32>,    // rgb + intensity
};

struct ClusterList {
    count : u32,
    _pad0 : u32,
    _pad1 : u32,
    _pad2 : u32,
    indices : array<u32, 64>,
};

@group(0) @binding(0) var<uniform> u : LightGridUniform;
@group(0) @binding(1) var<storage, read> lights : array<ClusterLightData>;
@group(0) @binding(2) var<storage, read_write> lists : array<ClusterList>;

const TILES : u32 = 16u;
const SLICES : u32 = 16u;
const TILES_F : f32 = 16.0;
const SLICES_F : f32 = 16.0;
const NEAR : f32 = 1.0;
const FAR : f32 = 10000.0;
const MAX_LIST : u32 = 64u;

// The CPU reference's `depth_to_slice`: logarithmic between NEAR and FAR,
// the slice index floored and clamped into range.
fn depth_to_slice(z : f32) -> u32 {
    let zz = clamp(z, NEAR, FAR);
    let t = (log(zz) - log(NEAR)) / (log(FAR) - log(NEAR));
    return u32(clamp(floor(t * SLICES_F), 0.0, SLICES_F - 1.0));
}

@compute @workgroup_size(@WORKGROUP_SIZE@)
fn light_grid(@builtin(global_invocation_id) gid : vec3<u32>) {
    let c = gid.x;
    if c >= SLICES * TILES * TILES {
        return;
    }
    let per_slice = TILES * TILES;
    let slice = c / per_slice;
    let local = c % per_slice;
    let tx = local % TILES;
    let ty = local / TILES;

    var count = 0u;
    for (var li = 0u; li < u.light_count; li++) {
        let l = lights[li];
        let pos = l.position.xyz;
        let radius = l.position.w;
        let clip = u.vp * vec4<f32>(pos, 1.0);
        if clip.w <= 1e-6 {
            continue; // behind the camera
        }
        let depth = clip.w;
        if depth < NEAR - radius || depth > FAR + radius {
            continue; // outside the grid's depth range
        }
        // NDC extent of the light sphere at its centre depth — the CPU
        // reference's approximation, mirrored exactly.
        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;
        let extent_x = radius * u.p00 / depth;
        let extent_y = radius * u.p11 / depth;
        let min_x = ndc_x - extent_x;
        let max_x = ndc_x + extent_x;
        let min_y = ndc_y - extent_y;
        let max_y = ndc_y + extent_y;
        if max_x < -1.0 || min_x > 1.0 || max_y < -1.0 || min_y > 1.0 {
            continue; // entirely off screen
        }
        // Slice overlap: the light's [z - r, z + r] view-depth range against
        // this cluster's slice.
        let slice0 = depth_to_slice(max(depth - radius, NEAR));
        let slice1 = depth_to_slice(min(depth + radius, FAR));
        if slice < slice0 || slice > slice1 {
            continue;
        }
        // Tile overlap, texture-space rows (v = 0 at the top): the sphere's
        // NDC extent maps to v [(1 - max_y)/2, (1 - min_y)/2].
        let tx0 = u32(clamp(floor((min_x * 0.5 + 0.5) * TILES_F), 0.0, TILES_F - 1.0));
        let tx1 = u32(clamp(ceil((max_x * 0.5 + 0.5) * TILES_F), 0.0, TILES_F - 1.0));
        let ty0 = u32(clamp(floor((1.0 - max_y) * 0.5 * TILES_F), 0.0, TILES_F - 1.0));
        let ty1 = u32(clamp(ceil((1.0 - min_y) * 0.5 * TILES_F), 0.0, TILES_F - 1.0));
        if tx < tx0 || tx > tx1 || ty < ty0 || ty > ty1 {
            continue;
        }
        if count < MAX_LIST {
            lists[c].indices[count] = li;
            count = count + 1u;
        }
    }
    lists[c].count = count;
}