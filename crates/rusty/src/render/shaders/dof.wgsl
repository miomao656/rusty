// Depth of field: a depth-aware gather blur over the resolved scene colour.
//
// The circle of confusion comes from the single-sample depth written by the
// renderer's pre-pass (MSAA depth can be neither resolved nor sampled), the
// camera's clip range linearises it, and the blur is a golden-angle spiral
// whose radius scales with the CoC. Samples from a different surface — a
// depth discontinuity — are rejected, which keeps foreground edges from
// bleeding into the background; the residual halo on strong CoC gradients is
// the known cost of a gather without a second CoC buffer.
//
// Sky and cleared depth (1.0) pass through untouched: there is nothing
// behind them to blur.

struct VertexOutput {
  @builtin(position) clip : vec4<f32>,
  @location(0) uv : vec2<f32>,
};

// Mirrored by `DoFParams` in render/renderer.rs; the trailing scalars pad the
// block to 32 bytes.
struct DoFParams {
  focus : f32,
  aperture : f32,
  near : f32,
  far : f32,
  max_coc : f32,
  _pad0 : f32,
  _pad1 : f32,
  _pad2 : f32,
};

@group(0) @binding(0) var<uniform> params : DoFParams;
@group(0) @binding(1) var scene_tex : texture_2d<f32>;
@group(0) @binding(2) var depth_tex : texture_depth_2d;
@group(0) @binding(3) var linear_sampler : sampler;

@vertex
fn vs_main(@builtin(vertex_index) index : u32) -> VertexOutput {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -3.0),
    vec2<f32>(3.0, 1.0),
    vec2<f32>(-1.0, 1.0),
  );
  var out : VertexOutput;
  let p = positions[index];
  out.clip = vec4<f32>(p, 0.0, 1.0);
  out.uv = p * 0.5 + vec2<f32>(0.5);
  out.uv.y = 1.0 - out.uv.y;
  return out;
}

// Depth decode: the resolve's `Depth32Float` attachment holds the NDC z
// value directly (no [0, 1] remap — measured on the stored depth: a
// surface at view distance d reads back as the projection's NDC z, not
// (NDC z + 1) / 2), so `z` feeds the perspective formula straight in.
// Mirrors ssao.wgsl's `linearize` exactly (the P4b reference decode).
fn linearize(z : f32) -> f32 {
  return (2.0 * params.near * params.far)
    / (params.far + params.near - z * (params.far - params.near));
}

@fragment
fn fs_dof(input : VertexOutput) -> @location(0) vec4<f32> {
  let center = textureSample(scene_tex, linear_sampler, input.uv);
  let dims = vec2<f32>(textureDimensions(scene_tex));

  let zc = textureLoad(depth_tex, vec2<i32>(input.uv * dims), 0);
  // Sky / cleared depth: nothing behind it to blur.
  if (zc >= 1.0) {
    return center;
  }

  let dc = linearize(zc);
  let coc = clamp(abs(dc - params.focus) * params.aperture, 0.0, params.max_coc);
  // In focus: pass through.
  if (coc < 0.75) {
    return center;
  }

  var sum = center.rgb;
  var weight = 1.0;
  // Golden angle, in radians: pi * (3 - sqrt(5)).
  let golden = 2.39996323;
  let taps = 16;
  for (var i = 0; i < taps; i = i + 1) {
    let fi = f32(i) + 0.5;
    let r = coc * sqrt(fi / f32(taps));
    let a = golden * fi;
    let p = input.uv + vec2<f32>(cos(a), sin(a)) * r / dims;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) {
      continue;
    }
    let zt = linearize(textureLoad(depth_tex, vec2<i32>(p * dims), 0));
    // Reject samples from a different surface, so a near edge does not bleed
    // the background through it (and vice versa).
    let spread = max(0.5, dc * 0.02);
    if (abs(zt - dc) > spread) {
      continue;
    }
    sum = sum + textureSample(scene_tex, linear_sampler, p).rgb;
    weight = weight + 1.0;
  }
  return vec4<f32>(sum / weight, 1.0);
}
