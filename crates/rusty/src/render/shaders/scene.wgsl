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
  // The previous frame's (jittered) view-projection: the velocity output
  // reprojects each vertex through it, so the motion vector carries both
  // the camera motion and the per-draw translation delta.
  prev_view_proj : mat4x4<f32>,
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
  splat_flag : f32,
  override_flag : f32,
  pad0 : f32,
  pad1 : f32,
  // Wind sway (enabled, amplitude, frequency, pad). Mirrors
  // `MaterialUniform::wind` in the renderer; read by scene_wind.wgsl's
  // vertex stage. Declared here too so both shaders share one layout
  // byte for byte — scene.wgsl never reads it (like the pads above).
  wind : vec4<f32>,
  // Absolute emissive colour (rgb) plus the legacy switch (w): 1.0 keeps
  // the albedo-tinted emissive term, 0.0 selects the absolute colour.
  emissive_rgb : vec4<f32>,
  // UV transform for the plain/override branches: xy scale, zw offset.
  // The default (1, 1, 0, 0) samples exactly as before.
  uv_transform : vec4<f32>,
};

// Terrain splat layers: the four tinted layer textures plus the uv scale
// for the layer sampling. Read only while `splat_flag` is on.
struct SplatParams {
  tint0 : vec4<f32>,
  tint1 : vec4<f32>,
  tint2 : vec4<f32>,
  tint3 : vec4<f32>,
  uv_scale : f32,
  pad0 : f32,
  pad1 : f32,
  pad2 : f32,
};

// Image-based lighting: the irradiance and prefiltered cubemaps built from
// the sky, plus the flag and intensity. Read only while `enabled` is on;
// the flag-off branch is the hemisphere sky-tint term, pixel-identical to
// the pre-IBL shading.
struct IrradianceParams {
  intensity : f32,
  enabled : f32,
  max_lod : f32,
  pad0 : f32,
};

@group(0) @binding(0) var<uniform> camera : Camera;
@group(0) @binding(1) var<uniform> light_block : LightBlock;
@group(0) @binding(2) var shadow_map : texture_depth_2d;
@group(0) @binding(3) var shadow_sampler : sampler_comparison;
@group(0) @binding(4) var<uniform> irradiance : IrradianceParams;
@group(0) @binding(5) var irradiance_cube : texture_cube<f32>;
@group(0) @binding(6) var prefiltered_cube : texture_cube<f32>;
@group(0) @binding(7) var cube_sampler : sampler;
@group(1) @binding(0) var albedo_tex : texture_2d<f32>;
@group(1) @binding(1) var normal_tex : texture_2d<f32>;
@group(1) @binding(2) var linear_sampler : sampler;
@group(1) @binding(3) var<uniform> material : MaterialParams;
// Terrain splat slots: four (albedo, normal) layer pairs, the weights
// texture and the layer block. Plain materials bind dummy views here; the
// flag in `material` gates every splat sample, so non-terrain draws are
// untouched.
@group(1) @binding(4) var splat_albedo_0 : texture_2d<f32>;
@group(1) @binding(5) var splat_albedo_1 : texture_2d<f32>;
@group(1) @binding(6) var splat_albedo_2 : texture_2d<f32>;
@group(1) @binding(7) var splat_albedo_3 : texture_2d<f32>;
@group(1) @binding(8) var splat_normal_0 : texture_2d<f32>;
@group(1) @binding(9) var splat_normal_1 : texture_2d<f32>;
@group(1) @binding(10) var splat_normal_2 : texture_2d<f32>;
@group(1) @binding(11) var splat_normal_3 : texture_2d<f32>;
@group(1) @binding(12) var splat_tex : texture_2d<f32>;
@group(1) @binding(13) var<uniform> splat : SplatParams;
// Per-material override slots: the uploaded albedo and normal textures. A
// plain material binds its TexId views here; the flag in `material` gates
// every override sample, so non-overridden draws are untouched.
@group(1) @binding(14) var override_albedo_tex : texture_2d<f32>;
@group(1) @binding(15) var override_normal_tex : texture_2d<f32>;

// Per-draw params (group 2): velocity, model transform, and the model_on
// flag. `velocity.xyz` is the draw's world-space translation velocity in
// units per second (zero for static draws), `velocity.w` is the frame's dt.
// `model` is the column-major world transform; `model_on.x` is 1.0 when the
// model is non-identity, 0.0 when identity (the identity path keeps
// `world = input.pos` byte-identical).
struct DrawParams {
  velocity : vec4<f32>,
  model : mat4x4<f32>,
  model_on : vec4<f32>,
};

@group(2) @binding(0) var<uniform> draw_params : DrawParams;

// Per-draw instancing (group 3): while `enabled` is on, the vertex stage
// fetches the draw's world transform from
// `instance_matrices[@builtin(instance_index)]` — the instance matrix IS
// the world transform. When instancing is off, `draw_params.model` provides
// the world transform (if `model_on.x > 0.5`); identity model keeps
// `world = input.pos` byte-identical. Off, every draw keeps the
// untouched path, so non-instanced frames stay byte-identical by construction.
// The matrices are column-major `mat4x4<f32>`, mirroring the engine's `Mat4`
// memory layout byte for byte
// (translation in column 3); directions (normal, tangent) take the
// upper-3x3, exact for rotation and uniform scale.
struct InstanceParams {
  enabled : f32,
  count : u32,
  pad0 : u32,
  pad1 : u32,
};

@group(3) @binding(0) var<uniform> instance : InstanceParams;
@group(3) @binding(1) var<storage, read> instance_matrices : array<mat4x4<f32>>;

// Clustered forward lighting: the per-cluster light lists the compute pass
// builds (`render::lightgrid` + `shaders/lightgrid.wgsl`). `cluster.enabled`
// gates the clustered point-light path; off, the fixed forward loop runs
// unchanged and the frame is byte-identical. The grid shape (16×16 tiles ×
// 16 log depth slices, capacity 64 lights per cluster) mirrors
// `render::lightgrid`'s constants and the CPU reference's defaults.
struct ClusterLightParams {
  enabled : f32,
  pad0 : f32,
  pad1 : f32,
  pad2 : f32,
};

struct ClusterLightData {
  position : vec4<f32>, // xyz + radius
  color : vec4<f32>,    // rgb + intensity
};

struct ClusterList {
  count : u32,
  pad0 : u32,
  pad1 : u32,
  pad2 : u32,
  indices : array<u32, 64>,
};

@group(0) @binding(8) var<uniform> cluster : ClusterLightParams;
@group(0) @binding(9) var<storage, read> cluster_lights : array<ClusterLightData>;
@group(0) @binding(10) var<storage, read> cluster_lists : array<ClusterList>;

const CLUSTER_TILES_U : u32 = 16u;
const CLUSTER_TILES_F : f32 = 16.0;
const CLUSTER_SLICES : f32 = 16.0;
const CLUSTER_NEAR : f32 = 1.0;
const CLUSTER_FAR : f32 = 10000.0;
const CLUSTER_MAX_LIGHTS : u32 = 64u;

// The CPU reference's `depth_to_slice` (cluster.rs): logarithmic between
// NEAR and FAR — the slice a view-space depth lands in.
fn cluster_depth_to_slice(z : f32) -> u32 {
  let zz = clamp(z, CLUSTER_NEAR, CLUSTER_FAR);
  let t = (log(zz) - log(CLUSTER_NEAR)) / (log(CLUSTER_FAR) - log(CLUSTER_NEAR));
  return u32(clamp(floor(t * CLUSTER_SLICES), 0.0, CLUSTER_SLICES - 1.0));
}

struct VertexInput {
  @location(0) pos : vec3<f32>,
  @location(1) normal : vec3<f32>,
  @location(2) uv : vec2<f32>,
  @location(3) tangent : vec3<f32>,
  // Per-vertex colour (glTF COLOR_0); white by default, so meshes built
  // without it multiply the albedo by one.
  @location(4) color : vec4<f32>,
};

struct VertexOutput {
  @builtin(position) clip : vec4<f32>,
  @location(0) world : vec3<f32>,
  @location(1) normal : vec3<f32>,
  @location(2) uv : vec2<f32>,
  @location(3) tangent : vec3<f32>,
  @location(4) light_uv : vec4<f32>,
  @location(5) color : vec4<f32>,
};

// The scene pass writes two attachments: the lit colour and the velocity
// buffer. The velocity is a screen-space motion vector in UV units (the
// convention the TAA resolve reprojects with): the current world position
// through the current view-projection minus the previous world position —
// current minus the per-draw translation delta — through the previous
// view-projection. Both are jittered by the same TAA sample, so a static
// draw under camera motion still gets its full motion vector.
struct FragmentOutput {
  @location(0) color : vec4<f32>,
  @location(1) velocity : vec2<f32>,
};

@vertex
fn vs_main(@builtin(instance_index) inst : u32, input : VertexInput) -> VertexOutput {
  var out : VertexOutput;
  var world = input.pos;
  var normal = input.normal;
  var tangent = input.tangent;
  if (instance.enabled > 0.5) {
    let x = instance_matrices[inst];
    world = (x * vec4<f32>(input.pos, 1.0)).xyz;
    normal = (x * vec4<f32>(input.normal, 0.0)).xyz;
    tangent = (x * vec4<f32>(input.tangent, 0.0)).xyz;
  } else if (draw_params.model_on.x > 0.5) {
    let m = draw_params.model;
    world = (m * vec4<f32>(input.pos, 1.0)).xyz;
    normal = (m * vec4<f32>(input.normal, 0.0)).xyz;
    tangent = (m * vec4<f32>(input.tangent, 0.0)).xyz;
  }
  out.world = world;
  out.normal = normal;
  out.uv = input.uv;
  out.tangent = tangent;
  out.color = input.color;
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

fn screen_uv(clip : vec4<f32>) -> vec2<f32> {
  // Texture space: v = 0 is the top row, so the NDC y axis is flipped.
  return vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
}

@fragment
fn fs_main(input : VertexOutput) -> FragmentOutput {
  var albedo = vec4<f32>(0.0);
  // Tangent-space normal before the TBN transform below.
  var nm = vec3<f32>(0.0);
  // Per-material UV transform, applied to the plain and override branches
  // only — the splat branch keeps sampling with `input.uv` untouched.
  // With the default (1, 1, 0, 0) this is exactly `input.uv`.
  let uv = input.uv * material.uv_transform.xy + material.uv_transform.zw;
  if (material.override_flag > 0.5) {
    // Per-material override: the uploaded albedo and normal replace the
    // TexId slots; a slot the material did not override keeps its TexId
    // view through the dummy binding.
    albedo = textureSample(override_albedo_tex, linear_sampler, uv) * material.tint;
    nm = textureSample(override_normal_tex, linear_sampler, uv).xyz * 2.0 - vec3<f32>(1.0);
  } else if (material.splat_flag > 0.5) {
    // Terrain: four layers blended by the splat weights, sampled by the
    // mesh's world-XY uv; the layer tints live in the splat block. The
    // normals blend with the same weights (weighted sum, renormalised),
    // so normal mapping applies to terrain only.
    let w = textureSample(splat_tex, linear_sampler, input.uv).rgba;
    let uv = input.uv * splat.uv_scale;
    albedo = textureSample(splat_albedo_0, linear_sampler, uv) * splat.tint0 * w.r
           + textureSample(splat_albedo_1, linear_sampler, uv) * splat.tint1 * w.g
           + textureSample(splat_albedo_2, linear_sampler, uv) * splat.tint2 * w.b
           + textureSample(splat_albedo_3, linear_sampler, uv) * splat.tint3 * w.a;
    nm = (textureSample(splat_normal_0, linear_sampler, uv).xyz * 2.0 - vec3<f32>(1.0)) * w.r
       + (textureSample(splat_normal_1, linear_sampler, uv).xyz * 2.0 - vec3<f32>(1.0)) * w.g
       + (textureSample(splat_normal_2, linear_sampler, uv).xyz * 2.0 - vec3<f32>(1.0)) * w.b
       + (textureSample(splat_normal_3, linear_sampler, uv).xyz * 2.0 - vec3<f32>(1.0)) * w.a;
  } else {
    albedo = textureSample(albedo_tex, linear_sampler, uv) * material.tint;
    nm = textureSample(normal_tex, linear_sampler, uv).xyz * 2.0 - vec3<f32>(1.0);
  }
  // Per-vertex colour: white by default, so this multiply is the identity
  // for every mesh built without COLOR_0.
  albedo *= input.color;
  if albedo.a * material.alpha < 0.02 {
    discard;
  }

  // Tangent-space normal mapping (the splat path feeds blended normals in).
  var n = normalize(input.normal);
  let t = normalize(input.tangent - n * dot(n, input.tangent));
  let b = cross(n, t);
  let tbn = mat3x3<f32>(t, b, n);
  n = normalize(tbn * nm);

  let view_dir = normalize(camera.camera_pos - input.world);
  let sun = normalize(-camera.sun_dir);
  let ndl = max(dot(n, sun), 0.0);

  // Ambient: with IBL on, the irradiance cubemap (cosine-weighted sky per
  // direction) tints the albedo, and the prefiltered cubemap supplies the
  // specular reflection through a Schlick Fresnel. With it off, the old
  // sky-tinted hemisphere term — up-facing surfaces pick up the sky colour,
  // down-facing the ground bounce, vertical faces the horizon.
  var radiance : vec3<f32>;
  if (irradiance.enabled > 0.5) {
    let irr = textureSample(irradiance_cube, cube_sampler, n).rgb;
    radiance = albedo.rgb * irr * irradiance.intensity;
    let refl = reflect(-view_dir, n);
    let pre = textureSampleLevel(prefiltered_cube, cube_sampler, refl, material.roughness * irradiance.max_lod).rgb;
    let f0 = mix(vec3<f32>(0.04), albedo.rgb, material.metallic);
    let fresnel = f0 + (max(vec3<f32>(1.0 - material.roughness), f0) - f0)
               * pow(1.0 - max(dot(n, view_dir), 0.0), 5.0);
    radiance = radiance + pre * fresnel * irradiance.intensity;
  } else {
    let up_facing = clamp(n.z * 0.5 + 0.5, 0.0, 1.0);
    let sky_tint = mix(vec3<f32>(0.16, 0.15, 0.14), vec3<f32>(0.34, 0.40, 0.52), up_facing);
    radiance = albedo.rgb * sky_tint;
  }
  radiance = radiance + albedo.rgb * ndl * vec3<f32>(1.05, 1.0, 0.92);

  // Specular from the sun.
  let half_dir = normalize(sun + view_dir);
  let shininess = mix(8.0, 256.0, 1.0 - material.roughness);
  let spec = pow(max(dot(n, half_dir), 0.0), shininess) * (1.0 - material.roughness);
  radiance = radiance + spec * ndl * vec3<f32>(1.0, 0.95, 0.85) * 0.6;

  // Dynamic point lights: the fixed ≤16-light forward loop, or — with the
  // clustered flag on — the per-cluster light lists the compute pass built.
  // Both accumulate in ascending light index with the same per-light math
  // (the cluster list is a coarse prefilter; the `dist > radius` reject is
  // the same), so a ≤16-light scene is identical either way and the
  // clustered path is not clamped past 16 lights.
  if (cluster.enabled > 0.5) {
    // The fragment's cluster: screen tile from the clip position, slice from
    // the view-space depth through the camera's view matrix (the same depth
    // `cluster.rs` culls with — clip.w for this projection).
    let cur_clip = camera.view_proj * vec4<f32>(input.world, 1.0);
    let uv = screen_uv(cur_clip);
    let view_depth = -(camera.view * vec4<f32>(input.world, 1.0)).z;
    let tx = u32(clamp(floor(uv.x * CLUSTER_TILES_F), 0.0, CLUSTER_TILES_F - 1.0));
    let ty = u32(clamp(floor(uv.y * CLUSTER_TILES_F), 0.0, CLUSTER_TILES_F - 1.0));
    let slice = cluster_depth_to_slice(view_depth);
    let idx = slice * (CLUSTER_TILES_U * CLUSTER_TILES_U) + ty * CLUSTER_TILES_U + tx;
    let list = cluster_lists[idx];
    for (var i = 0u; i < CLUSTER_MAX_LIGHTS; i = i + 1u) {
      if (i >= list.count) {
        break;
      }
      let l = cluster_lights[list.indices[i]];
      let to_light = l.position.xyz - input.world;
      let dist = length(to_light);
      if dist > l.position.w {
        continue;
      }
      let dir = to_light / max(dist, 0.001);
      let atten = 1.0 - dist / l.position.w;
      let lambert = max(dot(n, dir), 0.0);
      let h = normalize(dir + view_dir);
      let s = pow(max(dot(n, h), 0.0), shininess) * atten * lambert;
      radiance = radiance + (albedo.rgb * lambert + vec3<f32>(s)) * l.color.xyz * l.color.w * atten * atten;
    }
  } else {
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
  }

  // Emissive: `emissive_rgb.w` is the legacy switch — 1.0 (the default,
  // `rgb` = 0) makes the term exactly `albedo.rgb * emissive`; 0.0 selects
  // the absolute colour `emissive_rgb.rgb * emissive`.
  radiance = radiance + (albedo.rgb * material.emissive_rgb.w + material.emissive_rgb.rgb) * material.emissive;

  // Shadow only modulates the sun term.
  let shadow = shadow_attenuation(input.light_uv, n, input.world);
  radiance = radiance * mix(0.35, 1.0, shadow);

  let fog = clamp(fog_amount(input.world), 0.0, 1.0);
  let color = mix(radiance, camera.fog_color, fog);

  var velocity = vec2<f32>(0.0);
  let prev_world = input.world - draw_params.velocity.xyz * draw_params.velocity.w;
  let cur_clip = camera.view_proj * vec4<f32>(input.world, 1.0);
  let prev_clip = camera.prev_view_proj * vec4<f32>(prev_world, 1.0);
  if (cur_clip.w > 0.0 && prev_clip.w > 0.0) {
    velocity = screen_uv(cur_clip) - screen_uv(prev_clip);
  }

  // Positional constructor: field order is (color, velocity).
  return FragmentOutput(vec4<f32>(color, albedo.a * material.alpha), velocity);
}
