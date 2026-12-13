// The temporal-AA resolve: reproject last frame's history through the
// velocity buffer's screen-space motion vectors, clamp it to the current
// frame's neighbourhood, and accumulate. Runs after the DoF/SSAO/SSR flips
// and before the bloom bright extract, so the bloom sees the resolved image.

struct TaaParams {
  resolution : vec2<f32>,
  // Weight of the current frame in the blend; 1/min(frame, 8), so the
  // first frame is the untouched current image and the accumulation
  // settles over the ramp and holds.
  accumulation : f32,
  pad0 : f32,
};

@group(0) @binding(0) var<uniform> taa : TaaParams;
@group(0) @binding(1) var current_tex : texture_2d<f32>;
@group(0) @binding(2) var velocity_tex : texture_2d<f32>;
@group(0) @binding(3) var history_tex : texture_2d<f32>;
@group(0) @binding(4) var linear_sampler : sampler;

struct VertexOutput {
  @builtin(position) clip : vec4<f32>,
  @location(0) uv : vec2<f32>,
};

// The resolve writes the same resolved colour to both attachments: the
// `taa_view` output the post chain reads and the other history slot.
struct FragmentOutput {
  @location(0) resolved : vec4<f32>,
  @location(1) history : vec4<f32>,
};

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

@fragment
fn fs_main(input : VertexOutput) -> FragmentOutput {
  let uv = input.uv;
  let cur = textureSample(current_tex, linear_sampler, uv).rgb;

  // Reproject: the history pixel that landed here is `velocity` UV units
  // back along the motion. The velocity buffer carries camera motion and
  // per-draw translation alike, so both reproject exactly.
  let vel = textureSample(velocity_tex, linear_sampler, uv).rg;
  let hist = textureSample(history_tex, linear_sampler, uv - vel).rgb;

  // Neighborhood clamp: per-channel min/max over the current frame's 3x3.
  // Where the velocity was wrong (a velocity mismatch, a newly exposed
  // pixel), the reprojected history falls outside the local colour box and
  // is pulled back to its edge — ghosting cannot survive the clamp.
  let texel = 1.0 / taa.resolution;
  var lo = cur;
  var hi = cur;
  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      let n = textureSample(current_tex, linear_sampler, uv + vec2<f32>(f32(dx), f32(dy)) * texel).rgb;
      lo = min(lo, n);
      hi = max(hi, n);
    }
  }
  let clamped = clamp(hist, lo, hi);
  let resolved = vec4<f32>(mix(clamped, cur, taa.accumulation), 1.0);
  return FragmentOutput(resolved, resolved);
}
