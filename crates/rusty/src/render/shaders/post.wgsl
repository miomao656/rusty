// Post pass: bright extract, separable blur, then the selectable tonemap +
// vignette + the overlay composited on top by the engine in a second draw.

struct PostParams {
  resolution : vec2<f32>,
  exposure : f32,
  bloom_threshold : f32,
  bloom_intensity : f32,
  vignette : f32,
  desaturate : f32,
  tonemap_mode : u32,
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

fn reinhard(x : vec3<f32>) -> vec3<f32> {
  return x / (vec3<f32>(1.0) + x);
}

// The Hejl–Ulimya filmic curve: a rational shoulder with more mid-tone
// contrast than ACES.
fn filmic(x : vec3<f32>) -> vec3<f32> {
  let a = x * (x + 0.0245786) - 0.000090537;
  let b = x * (0.983729 * x + 0.4329510) + 0.238081;
  return clamp(a / b, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap(x : vec3<f32>, mode : u32) -> vec3<f32> {
  // Plain branches, not a switch: the mode values are few and this keeps the
  // shader parseable across naga versions without case-label subtleties.
  if mode == 1u {
    return reinhard(x);
  }
  if mode == 2u {
    return filmic(x);
  }
  return aces(x);
}

@fragment
fn fs_composite(input : VertexOutput) -> @location(0) vec4<f32> {
  var color = textureSample(scene_tex, linear_sampler, input.uv).rgb;
  let bloom = textureSample(bloom_tex, linear_sampler, input.uv).rgb;
  color = color + bloom * post.bloom_intensity;
  color = color * post.exposure;

  color = tonemap(color, post.tonemap_mode);

  // Vignette.
  let d = distance(input.uv, vec2<f32>(0.5));
  color = color * mix(1.0, smoothstep(0.85, 0.25, d), post.vignette);

  // Hurt desaturation, driven by the game.
  let luma = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
  color = mix(color, vec3<f32>(luma), post.desaturate);

  return vec4<f32>(color, 1.0);
}

fn luma(c : vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// FXAA, console-quality family — the compact form of the FXAA 3.x lineage:
// a five-tap luma neighbourhood, a threshold scaled by local brightness, and
// an edge-directed blend along the weaker gradient axis. Weights adapt to how
// far a neighbour's luma sits from the centre, so a sample across the edge
// contributes less than one beside it. This is not the full 3.11 quality
// path — that needs the 13-tap direction search and subpixel blending — but
// it anti-aliases detected edges and leaves flat areas untouched, which is
// the contract.
//
// The input is the composited (tonemapped) image: the FXAA bind group puts
// the intermediate full-resolution target on binding 1, which `scene_tex`
// already declares.
@fragment
fn fs_fxaa(input : VertexOutput) -> @location(0) vec4<f32> {
  let texel = 1.0 / vec2<f32>(textureDimensions(scene_tex));
  let uv = input.uv;

  let rgbM = textureSample(scene_tex, linear_sampler, uv).rgb;
  let rgbN = textureSample(scene_tex, linear_sampler, uv + vec2<f32>(0.0, -1.0) * texel).rgb;
  let rgbS = textureSample(scene_tex, linear_sampler, uv + vec2<f32>(0.0, 1.0) * texel).rgb;
  let rgbW = textureSample(scene_tex, linear_sampler, uv + vec2<f32>(-1.0, 0.0) * texel).rgb;
  let rgbE = textureSample(scene_tex, linear_sampler, uv + vec2<f32>(1.0, 0.0) * texel).rgb;

  let lumaM = luma(rgbM);
  let lumaN = luma(rgbN);
  let lumaS = luma(rgbS);
  let lumaW = luma(rgbW);
  let lumaE = luma(rgbE);

  let lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
  let lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
  let lumaRange = lumaMax - lumaMin;

  // Not an edge below a threshold scaled by local brightness: flat areas,
  // dark areas and smooth gradients pass through untouched.
  if (lumaRange < max(0.0312, lumaMax * 0.125)) {
    return vec4<f32>(rgbM, 1.0);
  }

  // The stronger gradient runs perpendicular to the edge; blend along the
  // edge, i.e. along the weaker axis.
  let gradX = abs(lumaE - lumaW);
  let gradY = abs(lumaN - lumaS);

  var sum = rgbM * 0.5;
  var weight = 0.5;
  if (gradX >= gradY) {
    // Vertical edge: blend along y.
    let wn = max(0.0, 1.0 - abs(lumaN - lumaM) / lumaRange);
    let ws = max(0.0, 1.0 - abs(lumaS - lumaM) / lumaRange);
    sum = sum + rgbN * wn + rgbS * ws;
    weight = weight + wn + ws;
  } else {
    // Horizontal edge: blend along x.
    let we = max(0.0, 1.0 - abs(lumaE - lumaM) / lumaRange);
    let ww = max(0.0, 1.0 - abs(lumaW - lumaM) / lumaRange);
    sum = sum + rgbE * we + rgbW * ww;
    weight = weight + we + ww;
  }
  return vec4<f32>(sum / weight, 1.0);
}

@fragment
fn fs_bright(input : VertexOutput) -> @location(0) vec4<f32> {
  let c = textureSample(scene_tex, linear_sampler, input.uv).rgb;
  let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  let k = max(l - post.bloom_threshold, 0.0) / max(l, 0.0001);
  return vec4<f32>(c * k, 1.0);
}

fn blur_tap(uv : vec2<f32>, step : vec2<f32>) -> vec3<f32> {
  var sum = vec3<f32>(0.0);
  sum = sum + textureSample(scene_tex, linear_sampler, uv - 2.0 * step).rgb * 0.0625;
  sum = sum + textureSample(scene_tex, linear_sampler, uv - 1.0 * step).rgb * 0.25;
  sum = sum + textureSample(scene_tex, linear_sampler, uv).rgb * 0.375;
  sum = sum + textureSample(scene_tex, linear_sampler, uv + 1.0 * step).rgb * 0.25;
  sum = sum + textureSample(scene_tex, linear_sampler, uv + 2.0 * step).rgb * 0.0625;
  return sum;
}

@fragment
fn fs_blur(input : VertexOutput) -> @location(0) vec4<f32> {
  // Query the target's size: the blur runs at half resolution while the
  // uniform's resolution is the full scene, so a uniform texel would halve
  // the kernel's radius.
  let texel = 1.0 / vec2<f32>(textureDimensions(scene_tex));
  return vec4<f32>(blur_tap(input.uv, vec2<f32>(1.0, 0.0) * texel), 1.0);
}

@fragment
fn fs_blur_v(input : VertexOutput) -> @location(0) vec4<f32> {
  // The vertical half of the separable blur. It must sample along y —
  // re-running the horizontal kernel here streaks instead of glowing.
  let texel = 1.0 / vec2<f32>(textureDimensions(scene_tex));
  return vec4<f32>(blur_tap(input.uv, vec2<f32>(0.0, 1.0) * texel), 1.0);
}