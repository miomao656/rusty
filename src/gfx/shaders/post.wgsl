// Post pass: bright extract, separable blur, then ACES tonemap + vignette +
// the overlay composited on top by the engine in a second draw.

struct PostParams {
  resolution : vec2<f32>,
  exposure : f32,
  bloom_threshold : f32,
  bloom_intensity : f32,
  vignette : f32,
  desaturate : f32,
};

@group(0) @binding(0) var<uniform> post : PostParams;
@group(0) @binding(1) var scene_tex : texture_2d<f32>;
@group(0) @binding(2) var bloom_tex : texture_2d<f32>;
@group(0) @binding(3) var linear_sampler : sampler;

struct VertexOutput {
  @builtin(position) clip : vec4<f32>,
  @location(0) uv : vec2<f32>,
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

fn aces(x : vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_composite(input : VertexOutput) -> @location(0) vec4<f32> {
  var color = textureSample(scene_tex, linear_sampler, input.uv).rgb;
  let bloom = textureSample(bloom_tex, linear_sampler, input.uv).rgb;
  color = color + bloom * post.bloom_intensity;
  color = color * post.exposure;

  color = aces(color);

  // Vignette.
  let d = distance(input.uv, vec2<f32>(0.5));
  color = color * mix(1.0, smoothstep(0.85, 0.25, d), post.vignette);

  // Hurt desaturation, driven by the game.
  let luma = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
  color = mix(color, vec3<f32>(luma), post.desaturate);

  return vec4<f32>(color, 1.0);
}

@fragment
fn fs_bright(input : VertexOutput) -> @location(0) vec4<f32> {
  let c = textureSample(scene_tex, linear_sampler, input.uv).rgb;
  let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  let k = max(l - post.bloom_threshold, 0.0) / max(l, 0.0001);
  return vec4<f32>(c * k, 1.0);
}

@fragment
fn fs_blur(input : VertexOutput) -> @location(0) vec4<f32> {
  let texel = 1.0 / post.resolution;
  var sum = vec3<f32>(0.0);
  sum = sum + textureSample(scene_tex, linear_sampler, input.uv + vec2<f32>(-2.0, 0.0) * texel).rgb * 0.0625;
  sum = sum + textureSample(scene_tex, linear_sampler, input.uv + vec2<f32>(-1.0, 0.0) * texel).rgb * 0.25;
  sum = sum + textureSample(scene_tex, linear_sampler, input.uv).rgb * 0.375;
  sum = sum + textureSample(scene_tex, linear_sampler, input.uv + vec2<f32>(1.0, 0.0) * texel).rgb * 0.25;
  sum = sum + textureSample(scene_tex, linear_sampler, input.uv + vec2<f32>(2.0, 0.0) * texel).rgb * 0.0625;
  return vec4<f32>(sum, 1.0);
}