// Procedural sky: gradient, sun disk and drifting cloud band, drawn as a
// fullscreen triangle that writes no depth. Every colour and shape parameter
// comes from the `SkySettings` the renderer owns (`SkyCamera` below); the
// defaults reproduce the literals this shader used to hardcode.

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
  zenith : vec3<f32>,
  pad3 : f32,
  horizon : vec3<f32>,
  pad4 : f32,
  ground : vec3<f32>,
  pad5 : f32,
  sun_color : vec3<f32>,
  sun_intensity : f32,
  sun_size : f32,
  sun_softness : f32,
  cloud_coverage : f32,
  cloud_speed : f32,
  exposure : f32,
  pad6 : f32,
  pad7 : f32,
  pad8 : f32,
};

@group(0) @binding(0) var<uniform> sky : SkyCamera;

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

// The sky draws in the scene pass, which carries a second (velocity)
// attachment; the sky writes a zero motion vector. The sky sits at
// infinity, so its camera-rotation motion is not in the velocity buffer —
// the TAA resolve's neighborhood clamp bounds the residual ghosting.
struct FragmentOutput {
  @location(0) color : vec4<f32>,
  @location(1) velocity : vec2<f32>,
};

@fragment
fn fs_main(input : VertexOutput) -> FragmentOutput {
  // Reconstruct the world-space ray from the inverse view-projection.
  let far = sky.inv_view_proj * vec4<f32>(input.ndc, 1.0, 1.0);
  let world = far.xyz / far.w;
  let dir = normalize(world - sky.camera_pos);

  // `sun_dir` points from the scene towards the sun (the `SkySettings`
  // convention), so it is used directly — no negation.
  let sun = normalize(sky.sun_dir);
  let up = clamp(dir.z, -1.0, 1.0);

  // Sky gradient: zenith overhead, the horizon colour at the rim.
  let horizon = pow(1.0 - abs(up), 3.0);
  var color = mix(sky.zenith, sky.horizon, horizon);

  // Sun disk and halo. The disk is a smoothstep from just inside the sun
  // direction to the sun itself: `sun_size` is the half-width in dot space
  // and `sun_softness` widens the falloff.
  let sun_dot = max(dot(dir, sun), 0.0);
  let disk = smoothstep(1.0 - sky.sun_size * (1.0 + sky.sun_softness), 1.0, sun_dot);
  color = color + sky.sun_color * disk * sky.sun_intensity;
  color = color + vec3<f32>(1.0, 0.8, 0.6) * pow(sun_dot, 24.0) * 0.35;

  // Cloud band, projected onto a plane above the scene.
  if dir.z > 0.02 {
    let t = (900.0 - sky.camera_pos.z) / dir.z;
    let cloud_pos = (sky.camera_pos + dir * t).xy * 0.00035 + vec2<f32>(sky.time * sky.cloud_speed * 0.002, 0.0);
    let clouds = fbm2(cloud_pos);
    let cover = smoothstep(sky.cloud_coverage - 0.04, sky.cloud_coverage + 0.28, clouds);
    let fade = smoothstep(0.02, 0.25, dir.z);
    color = mix(color, vec3<f32>(0.86, 0.88, 0.92), cover * fade * 0.75);
  }

  // Below the horizon, fade into the ground colour so the map edge reads as
  // the surface below.
  if dir.z < 0.0 {
    color = mix(color, sky.ground, clamp(-dir.z * 4.0, 0.0, 1.0));
  }

  // Positional constructor: field order is (color, velocity).
  return FragmentOutput(vec4<f32>(color * sky.exposure, 1.0), vec2<f32>(0.0));
}
