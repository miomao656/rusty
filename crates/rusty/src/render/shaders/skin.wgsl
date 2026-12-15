// GPU skinning — the compute mirror of `anim.rs`'s CPU `skin()`. One entry
// point, one invocation per vertex: normalise the weights over the bones that
// exist, blend the bone matrices element-wise (k ascending), transform the
// position with the homogeneous divide guard, and the normal through the
// inverse transpose of the blend, renormalised — the CPU's exact order, so
// the two paths agree component for component. The GPU may contract some
// mul+adds into FMAs, which is why the equivalence test in
// `tests/coverage_compute.rs` bounds the drift at 1e-4 rather than demanding
// bit equality.
//
// Buffers: the rest pose (`input`, read-only), per-vertex bone indices and
// weights (`weights`, read-only), the bone matrices (`bones`, column-major
// `mat4x4` — the same flat layout `crate::math::Mat4` stores), and the
// skinned vertices (`output`, read-write). Input and output share one
// 64-byte record (`SkinVertex`, four `vec4<f32>`): `a` = (pos.xyz, 0),
// `b` = (normal.xyz, 0), `c` = (uv.xy, tangent.xy), `d` = (tangent.z,
// color.rgb) — colour alpha is not carried (the skinned vertex layout
// exposes colour as `Float32x3`, so the scene shader's `vec4` colour reads
// alpha 1.0). The pass transforms `a`/`b` (position/normal through the bone
// blend, the exact math below) and copies `c`/`d` through untouched, so the
// output buffer is directly drawable through the renderer's skinned
// pipelines (`render::mesh::skinned_vertex_layout`) with no CPU readback.
//
// `@WORKGROUP_SIZE@` is substituted with the adapter-clamped edge before the
// module compiles (see `render::compute`).

struct SkinUniform {
    vertex_count: u32,
    bone_count: u32,
    _pad: vec2<u32>,
};

struct SkinVertex {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    d: vec4<f32>,
};

struct SkinWeights {
    indices: vec4<u32>,
    values: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SkinUniform;
@group(0) @binding(1) var<storage, read> input: array<SkinVertex>;
@group(0) @binding(2) var<storage, read> weights: array<SkinWeights>;
@group(0) @binding(3) var<storage, read> bones: array<mat4x4<f32>>;
@group(0) @binding(4) var<storage, read_write> output: array<SkinVertex>;

/// `Mat4::inverse`: the cofactor expansion, element for element, including
/// the identity fallback for a singular blend. The flat view keeps the CPU's
/// column-major indexing (`m[column * 4 + row]`) literal.
fn mat_inverse(m: mat4x4<f32>) -> mat4x4<f32> {
    var mm = array<f32, 16>(
        0.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0,
    );
    for (var c = 0u; c < 4u; c++) {
        for (var r = 0u; r < 4u; r++) {
            mm[c * 4u + r] = m[c][r];
        }
    }
    var inv = array<f32, 16>(
        0.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0,
    );
    inv[0] = mm[5] * mm[10] * mm[15] - mm[5] * mm[11] * mm[14] - mm[9] * mm[6] * mm[15] + mm[9] * mm[7] * mm[14] + mm[13] * mm[6] * mm[11] - mm[13] * mm[7] * mm[10];
    inv[4] = -mm[4] * mm[10] * mm[15] + mm[4] * mm[11] * mm[14] + mm[8] * mm[6] * mm[15] - mm[8] * mm[7] * mm[14] - mm[12] * mm[6] * mm[11] + mm[12] * mm[7] * mm[10];
    inv[8] = mm[4] * mm[9] * mm[15] - mm[4] * mm[11] * mm[13] - mm[8] * mm[5] * mm[15] + mm[8] * mm[7] * mm[13] + mm[12] * mm[5] * mm[11] - mm[12] * mm[7] * mm[9];
    inv[12] = -mm[4] * mm[9] * mm[14] + mm[4] * mm[10] * mm[13] + mm[8] * mm[5] * mm[14] - mm[8] * mm[6] * mm[13] - mm[12] * mm[5] * mm[10] + mm[12] * mm[6] * mm[9];
    inv[1] = -mm[1] * mm[10] * mm[15] + mm[1] * mm[11] * mm[14] + mm[9] * mm[2] * mm[15] - mm[9] * mm[3] * mm[14] - mm[13] * mm[2] * mm[11] + mm[13] * mm[3] * mm[10];
    inv[5] = mm[0] * mm[10] * mm[15] - mm[0] * mm[11] * mm[14] - mm[8] * mm[2] * mm[15] + mm[8] * mm[3] * mm[14] + mm[12] * mm[2] * mm[11] - mm[12] * mm[3] * mm[10];
    inv[9] = -mm[0] * mm[9] * mm[15] + mm[0] * mm[11] * mm[13] + mm[8] * mm[1] * mm[15] - mm[8] * mm[3] * mm[13] - mm[12] * mm[1] * mm[11] + mm[12] * mm[3] * mm[9];
    inv[13] = mm[0] * mm[9] * mm[14] - mm[0] * mm[10] * mm[13] - mm[8] * mm[1] * mm[14] + mm[8] * mm[2] * mm[13] + mm[12] * mm[1] * mm[10] - mm[12] * mm[2] * mm[9];
    inv[2] = mm[1] * mm[6] * mm[15] - mm[1] * mm[7] * mm[14] - mm[5] * mm[2] * mm[15] + mm[5] * mm[3] * mm[14] + mm[13] * mm[2] * mm[7] - mm[13] * mm[3] * mm[6];
    inv[6] = -mm[0] * mm[6] * mm[15] + mm[0] * mm[7] * mm[14] + mm[4] * mm[2] * mm[15] - mm[4] * mm[3] * mm[14] - mm[12] * mm[2] * mm[7] + mm[12] * mm[3] * mm[6];
    inv[10] = mm[0] * mm[5] * mm[15] - mm[0] * mm[7] * mm[13] - mm[4] * mm[1] * mm[15] + mm[4] * mm[3] * mm[13] + mm[12] * mm[1] * mm[7] - mm[12] * mm[3] * mm[5];
    inv[14] = -mm[0] * mm[5] * mm[14] + mm[0] * mm[6] * mm[13] + mm[4] * mm[1] * mm[14] - mm[4] * mm[2] * mm[13] - mm[12] * mm[1] * mm[6] + mm[12] * mm[2] * mm[5];
    inv[3] = -mm[1] * mm[6] * mm[11] + mm[1] * mm[7] * mm[10] + mm[5] * mm[2] * mm[11] - mm[5] * mm[3] * mm[10] - mm[9] * mm[2] * mm[7] + mm[9] * mm[3] * mm[6];
    inv[7] = mm[0] * mm[6] * mm[11] - mm[0] * mm[7] * mm[10] - mm[4] * mm[2] * mm[11] + mm[4] * mm[3] * mm[10] + mm[8] * mm[2] * mm[7] - mm[8] * mm[3] * mm[6];
    inv[11] = -mm[0] * mm[5] * mm[11] + mm[0] * mm[7] * mm[9] + mm[4] * mm[1] * mm[11] - mm[4] * mm[3] * mm[9] - mm[8] * mm[1] * mm[7] + mm[8] * mm[3] * mm[5];
    inv[15] = mm[0] * mm[5] * mm[10] - mm[0] * mm[6] * mm[9] - mm[4] * mm[1] * mm[10] + mm[4] * mm[2] * mm[9] + mm[8] * mm[1] * mm[6] - mm[8] * mm[2] * mm[5];
    let det = mm[0] * inv[0] + mm[1] * inv[4] + mm[2] * inv[8] + mm[3] * inv[12];
    if (abs(det) < 1e-12) {
        return mat4x4<f32>(
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        );
    }
    let inv_det = 1.0 / det;
    return mat4x4<f32>(
        vec4<f32>(inv[0], inv[1], inv[2], inv[3]) * inv_det,
        vec4<f32>(inv[4], inv[5], inv[6], inv[7]) * inv_det,
        vec4<f32>(inv[8], inv[9], inv[10], inv[11]) * inv_det,
        vec4<f32>(inv[12], inv[13], inv[14], inv[15]) * inv_det,
    );
}

/// `Mat4::transform_point`: the homogeneous product, divided by w unless it
/// is degenerate.
fn transform_point(m: mat4x4<f32>, p: vec3<f32>) -> vec3<f32> {
    let v = m * vec4<f32>(p, 1.0);
    return select(v.xyz, v.xyz / v.w, abs(v.w) > 1e-8);
}

/// `Mat4::transform_dir`: the upper 3x3 applied to a direction.
fn transform_dir(m: mat4x4<f32>, d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        m[0][0] * d.x + m[1][0] * d.y + m[2][0] * d.z,
        m[0][1] * d.x + m[1][1] * d.y + m[2][1] * d.z,
        m[0][2] * d.x + m[1][2] * d.y + m[2][2] * d.z,
    );
}

/// `Vec3::normalized`: unit length, zero when degenerate.
fn unit(v: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    return select(vec3<f32>(0.0), v / l, l > 1e-8);
}

@compute @workgroup_size(@WORKGROUP_SIZE@)
fn skin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= u.vertex_count {
        return;
    }
    let p = input[i].a.xyz;
    let n = input[i].b.xyz;
    let idx = weights[i].indices;
    var values = weights[i].values;

    // Normalise over the bones that actually exist — the CPU's total loop.
    var total = 0.0;
    for (var k = 0u; k < 4u; k++) {
        if (idx[k] < u.bone_count) {
            total += values[k];
        }
    }
    if (total <= 1e-6) {
        // No usable bone: the vertex keeps its rest position and normal.
        output[i] = SkinVertex(vec4<f32>(p, 0.0), vec4<f32>(n, 0.0), input[i].c, input[i].d);
        return;
    }
    values = values / total;

    // Weighted sum of the bone matrices, k ascending, element-wise — the
    // CPU's accumulation loop in the CPU's order.
    var blended = mat4x4<f32>(
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
    );
    for (var k = 0u; k < 4u; k++) {
        let bone = idx[k];
        if (bone >= u.bone_count || values[k] == 0.0) {
            continue;
        }
        blended += bones[bone] * values[k];
    }

    // The position takes the blend; the normal takes its inverse transpose
    // (the CPU's `normal_matrix`), direction-transformed and renormalised.
    let skinned = transform_point(blended, p);
    let skinned_normal = unit(transform_dir(transpose(mat_inverse(blended)), n));
    output[i] = SkinVertex(
        vec4<f32>(skinned, 0.0),
        vec4<f32>(skinned_normal, 0.0),
        input[i].c,
        input[i].d,
    );
}
