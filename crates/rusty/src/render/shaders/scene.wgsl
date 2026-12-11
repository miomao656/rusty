// Shared uniforms and helpers for the lit scene pass.

struct Camera {
  view_proj : mat4x4<f32>,
  view : mat4x4<f32>,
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
  light_count : u32,
  pad3 : u32,
  pad3b : u32,
  pad3c : u32,
};

struct PointLight {
  position : vec3<f32>,
  radius : f32,
  color : vec3<f32>,
  intensity : f32,
};

struct LightBlock {
  shadow_view_proj : mat4x4<f32>,
  lights : array<PointLight, 16>,
};

struct MaterialParams {
  tint : vec4<f32>,
  roughness : f32,
  metallic : f32,
  emissive : f32,
  alpha : f32,
};

@group(0) @binding(0) var<uniform> camera : Camera;
@group(0) @binding(1) var<uniform> light_block : LightBlock;
@group(0) @binding(2) var shadow_map : texture_depth_2d;
@group(0) @binding(3) var shadow_sampler : sampler_comparison;
@group(1) @binding(0) var albedo_tex : texture_2d<f32>;
@group(1) @binding(1) var normal_tex : texture_2d<f32>;
@group(1) @binding(2) var linear_sampler : sampler;
@group(1) @binding(3) var<uniform> material : MaterialParams;

struct VertexInput {
  @location(0) pos : vec3<f32>,
  @location(1) normal : vec3<f32>,
  @location(2) uv : vec2<f32>,
  @location(3) tangent : vec3<f32>,
};

struct VertexOutput {
  @builtin(position) clip : vec4<f32>,
  @location(0) world : vec3<f32>,
  @location(1) normal : vec3<f32>,
  @location(2) uv : vec2<f32>,
  @location(3) tangent : vec3<f32>,
  @location(4) light_uv : vec4<f32>,
};

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var out : VertexOutput;
  let world = input.pos;
  out.world = world;
  out.normal = input.normal;
  out.uv = input.uv;
  out.tangent = input.tangent;
  out.clip = camera.view_proj * vec4<f32>(world, 1.0);
  let lp = light_block.shadow_view_proj * vec4<f32>(world, 1.0);
  out.light_uv = vec4<f32>(lp.xyz * 0.5 + vec3<f32>(0.5), lp.w);
  return out;
}

fn shadow_attenuation(light_uv : vec4<f32>, normal : vec3<f32>, world : vec3<f32>) -> f32 {
  if light_uv.w <= 0.0 {
    return 1.0;
  }
  let uv = light_uv.xy;
  if uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 {
    return 1.0;
  }
  // Bias along the normal so flat surfaces do not self-shadow.
  //
  // `light_uv.z` is already the NDC depth mapped into [0, 1] by the vertex
  // stage (`lp.xyz * 0.5 + 0.5`), which is the same range the shadow map
  // stores. Mapping it a second time here used to push every comparison into
  // [0.5, 1.0], so nothing ever matched a caster.
  let bias = 0.0016;
  let depth = light_uv.z - bias;
  var sum = 0.0;
  let texel = 1.0 / 2048.0;
  for (var i = 0; i < 4; i = i + 1) {
    let ox = select(-1.0, 1.0, i == 1 || i == 3);
    let oy = select(-1.0, 1.0, i >= 2);
    let d = textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2<f32>(ox, oy) * texel, depth);
    sum = sum + d;
  }
  return sum / 4.0;
}

fn fog_amount(world : vec3<f32>) -> f32 {
  let d = distance(world, camera.camera_pos);
  return 1.0 - exp(-d * camera.fog_density);
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  let albedo = textureSample(albedo_tex, linear_sampler, input.uv) * material.tint;
  if albedo.a * material.alpha < 0.02 {
    discard;
  }

  // Tangent-space normal mapping.
  var n = normalize(input.normal);
  let nm = textureSample(normal_tex, linear_sampler, input.uv).xyz * 2.0 - vec3<f32>(1.0);
  let t = normalize(input.tangent - n * dot(n, input.tangent));
  let b = cross(n, t);
  let tbn = mat3x3<f32>(t, b, n);
  n = normalize(tbn * nm);

  let view_dir = normalize(camera.camera_pos - input.world);
  let sun = normalize(-camera.sun_dir);
  let ndl = max(dot(n, sun), 0.0);

  // Ambient: a sky-tinted hemisphere term. Up-facing surfaces pick up the sky
  // colour, down-facing surfaces the ground bounce, and vertical faces the
  // horizon. This stands in for the irradiance cubemap the sky module builds,
  // which the scene pass does not sample yet.
  let up_facing = clamp(n.z * 0.5 + 0.5, 0.0, 1.0);
  let sky_tint = mix(vec3<f32>(0.16, 0.15, 0.14), vec3<f32>(0.34, 0.40, 0.52), up_facing);
  var radiance = albedo.rgb * sky_tint;
  radiance = radiance + albedo.rgb * ndl * vec3<f32>(1.05, 1.0, 0.92);

  // Specular from the sun.
  let half_dir = normalize(sun + view_dir);
  let shininess = mix(8.0, 256.0, 1.0 - material.roughness);
  let spec = pow(max(dot(n, half_dir), 0.0), shininess) * (1.0 - material.roughness);
  radiance = radiance + spec * ndl * vec3<f32>(1.0, 0.95, 0.85) * 0.6;

  // Dynamic point lights.
  for (var i = 0u; i < camera.light_count; i = i + 1u) {
    let l = light_block.lights[i];
    let to_light = l.position - input.world;
    let dist = length(to_light);
    if dist > l.radius {
      continue;
    }
    let dir = to_light / max(dist, 0.001);
    let atten = 1.0 - dist / l.radius;
    let lambert = max(dot(n, dir), 0.0);
    let h = normalize(dir + view_dir);
    let s = pow(max(dot(n, h), 0.0), shininess) * atten * lambert;
    radiance = radiance + (albedo.rgb * lambert + vec3<f32>(s)) * l.color * l.intensity * atten * atten;
  }

  radiance = radiance + albedo.rgb * material.emissive;

  // Shadow only modulates the sun term.
  let shadow = shadow_attenuation(input.light_uv, n, input.world);
  radiance = radiance * mix(0.35, 1.0, shadow);

  let fog = clamp(fog_amount(input.world), 0.0, 1.0);
  let color = mix(radiance, camera.fog_color, fog);

  return vec4<f32>(color, albedo.a * material.alpha);
}