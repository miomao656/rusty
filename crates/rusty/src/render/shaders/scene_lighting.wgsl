// Shared scene-lighting chunk: the group(0) interface and the lit
// shading math plus the shared wind-sway vertex helper, in ONE place.
// This is not a standalone shader module:
// it is prepended (string concatenation at build time) to
// `scene.wgsl` and `scene_wind.wgsl` by the renderer
// (`concat!(include_str!("shaders/scene_lighting.wgsl"), ...)` in
// `renderer.rs`) and to the custom-shader prelude
// (`render::custom_shader::PRELUDE`). The 17 shader modules in this
// directory keep their one-module-per-file shape; this chunk is the
// 18th file and the single source of truth for the scene lighting
// and the wind displacement, so a custom shader calling `shade_lit`
// is lit exactly like a standard material, a custom shader opting
// into `std_vertex_wind`/`wind_displace` sways exactly like the
// standard wind material, and the three consumers cannot drift.
//
// Everything below needs the scene pipeline layout's group(0):
// bindings 0..=10 (camera, light block, shadow map/sampler, IBL
// params + cubes + sampler, cluster params/lights/lists) — all bound
// every frame for scene, wind and custom pipelines alike.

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
  // 1 = the shadow map is sampled, 0 = no shadow contribution at all
  // (`Renderer::shadows_enabled`, uploaded once per frame with the camera
  // block). Renamed from the former `pad3` slot; the layout is unchanged.
  shadows_on : u32,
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

fn shadow_attenuation(light_uv : vec4<f32>, normal : vec3<f32>, world : vec3<f32>) -> f32 {
  // The runtime shadow toggle: with shadows off the map is not sampled at
  // all and every fragment is fully lit — exactly the no-caster result.
  // With the flag on (the default) this branch never fires and the frame
  // is pixel-identical to the pre-toggle shader.
  if camera.shadows_on == 0u {
    return 1.0;
  }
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

// The wind displacement, in ONE place — the single source of truth the
// standard wind vertex stage (`scene_wind.wgsl`) and the custom-shader
// prelude's `std_vertex_wind` both call, so they cannot drift.
// `wind` is the material's whole wind vec4 (`material.wind`: x enabled
// flag, y amplitude in world ups, z frequency in Hz, w pad); callers
// gate on `wind.x > 0.5` before calling, and this helper applies the
// unconditional displacement for the given amplitude/frequency at
// `camera.time`. A per-vertex phase hash of the world position
// decorrelates neighbouring instances; the amplitude carries the
// height factor (a grass material sways more than a tree). The
// expression order is the original `scene_wind.wgsl` inline block's,
// verbatim, so the refactor is arithmetic-identical.
fn wind_displace(world : vec3<f32>, wind : vec4<f32>) -> vec3<f32> {
  let h = fract(sin(dot(world.xy, vec2<f32>(12.9898, 78.233))) * 43758.5453);
  let sway = wind.y * sin(camera.time * wind.z + h * 6.2831853);
  return vec3<f32>(world.x + sway, world.y + sway * 0.6, world.z);
}

// The full lit-fragment calculation, exactly as the scene pass runs it:
// IBL/hemisphere ambient, sun lambert + specular, clustered-or-forward
// point lights (shininess from `roughness`), the caller-supplied
// emissive term, sun-shadow modulation and fog. `normal` is the final
// shaded normal (normal mapping already applied and normalized by the
// caller); `world` is the world position; `light_uv` is the shadow
// coordinates from the vertex stage.
fn shade_lit(albedo : vec4<f32>, world : vec3<f32>, normal : vec3<f32>, light_uv : vec4<f32>,
             roughness : f32, metallic : f32, emission : vec3<f32>) -> vec3<f32> {
  let n = normal;
  let view_dir = normalize(camera.camera_pos - world);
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
    let pre = textureSampleLevel(prefiltered_cube, cube_sampler, refl, roughness * irradiance.max_lod).rgb;
    let f0 = mix(vec3<f32>(0.04), albedo.rgb, metallic);
    let fresnel = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0)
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
  let shininess = mix(8.0, 256.0, 1.0 - roughness);
  let spec = pow(max(dot(n, half_dir), 0.0), shininess) * (1.0 - roughness);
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
    let cur_clip = camera.view_proj * vec4<f32>(world, 1.0);
    let uv = screen_uv(cur_clip);
    let view_depth = -(camera.view * vec4<f32>(world, 1.0)).z;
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
      let to_light = l.position.xyz - world;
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
      let to_light = l.position - world;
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

  // Emissive: the caller passes the material emissive term here — for the
  // standard material `(albedo.rgb * material.emissive_rgb.w +
  // material.emissive_rgb.rgb) * material.emissive`, where `emissive_rgb.w`
  // is the legacy switch (1.0 makes the term exactly
  // `albedo.rgb * emissive`; 0.0 selects the absolute colour
  // `emissive_rgb.rgb * emissive`).
  radiance = radiance + emission;

  // Shadow only modulates the sun term.
  let shadow = shadow_attenuation(light_uv, n, world);
  radiance = radiance * mix(0.35, 1.0, shadow);

  let fog = clamp(fog_amount(world), 0.0, 1.0);
  let color = mix(radiance, camera.fog_color, fog);
  return color;
}
