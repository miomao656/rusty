// Procedural sky: gradient, sun disk and drifting cloud band, drawn as a
// fullscreen triangle that writes no depth.

struct SkyCamera {
  inv_view_proj : mat4x4<f32>,
  camera_pos : vec3<f32>,
  pad0 : f32,
  sun_dir : vec3<f32>,
  pad1 : f32,
  fog_color : vec3<f32>,
  fog_density : f32,
  time : f32,
  resolution_x : f32,
  resolution_y : f32,
  pad2 : f32,
};

@group(0) @binding(0) var<uniform> sky : SkyCamera;
@group(0) @binding(1) var noise_tex : texture_2d<f32>;
@group(0) @binding(2) var noise_sampler : sampler;

struct VertexOutput {
  @builtin(position) clip : vec4<f32>,
  @location(0) ndc : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index : u32) -> VertexOutput {
  // Fullscreen triangle from three oversized clip-space positions.
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -3.0),
    vec2<f32>(3.0, 1.0),
    vec2<f32>(-1.0, 1.0),
  );
  var out : VertexOutput;
  let p = positions[index];
  out.clip = vec4<f32>(p, 0.0, 1.0);
  out.ndc = p;
  return out;
}

fn hash21(p : vec2<f32>) -> f32 {
  let h = fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
  return h;
}

fn value_noise2(p : vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2(p : vec2<f32>) -> f32 {
  var sum = 0.0;
  var amp = 0.5;
  var q = p;
  for (var i = 0; i < 5; i = i + 1) {
    sum = sum + value_noise2(q) * amp;
    q = q * 2.02;
    amp = amp * 0.5;
  }
  return sum;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  // Reconstruct the world-space ray from the inverse view-projection.
  let far = sky.inv_view_proj * vec4<f32>(input.ndc, 1.0, 1.0);
  let world = far.xyz / far.w;
  let dir = normalize(world - sky.camera_pos);

  let sun = normalize(-sky.sun_dir);
  let up = clamp(dir.z, -1.0, 1.0);

  // Sky gradient: deep blue overhead, pale at the horizon.
  let horizon = pow(1.0 - abs(up), 3.0);
  var color = mix(vec3<f32>(0.08, 0.16, 0.34), vec3<f32>(0.42, 0.55, 0.72), horizon);

  // Sun disk and halo.
  let sun_dot = max(dot(dir, sun), 0.0);
  color = color + vec3<f32>(1.0, 0.92, 0.78) * pow(sun_dot, 900.0) * 6.0;
  color = color + vec3<f32>(1.0, 0.8, 0.6) * pow(sun_dot, 24.0) * 0.35;

  // Cloud band, projected onto a plane above the scene.
  if dir.z > 0.02 {
    let t = (900.0 - sky.camera_pos.z) / dir.z;
    let cloud_pos = (sky.camera_pos + dir * t).xy * 0.00035 + vec2<f32>(sky.time * 0.004, 0.0);
    let clouds = fbm2(cloud_pos);
    let cover = smoothstep(0.46, 0.78, clouds);
    let fade = smoothstep(0.02, 0.25, dir.z);
    color = mix(color, vec3<f32>(0.86, 0.88, 0.92), cover * fade * 0.75);
  }

  // Below the horizon, fade into the fog colour so the map edge reads as haze.
  if dir.z < 0.0 {
    color = mix(color, sky.fog_color, clamp(-dir.z * 4.0, 0.0, 1.0));
  }

  return vec4<f32>(color, 1.0);
}