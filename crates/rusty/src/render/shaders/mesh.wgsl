// Mesh-shader draw path (`render::meshpass`): a task stage dispatching one
// task per draw, a mesh stage emitting the draw's triangles, and the scene's
// fragment math.
//
// The split, and why the lighting is duplicated: this repo has no WGSL
// imports and wgpu 31's naga has no include mechanism, so `scene.wgsl`'s
// fragment stage (the lighting, shadow, fog and velocity math) is
// duplicated here verbatim instead of shared. The duplication is pinned by
// `mesh_draws_pixel_identical_to_raster`: the same scene rendered through
// these stages must be pixel-identical (tolerance 0) to the raster
// vertex+fragment path. The vertex math below mirrors `scene.wgsl`'s
// `vs_main` expression for expression — same transforms, same winding —
// because the equivalence test compares whole frames, not just silhouettes.
//
// Group map (the mesh pipeline's layout):
//   0  global (camera, lights, shadow, IBL, cluster)   — fragment reads
//   1  material                                       — fragment reads
//   2  per-draw velocity (dynamic offset)             — fragment reads
//   3  instance params + matrices (MESH visibility)   — mesh stage reads
//   4  per-frame mesh draw table + the mesh stage's camera/light reads
//      (dynamic offset)                          — task+mesh read
//   5  per-mesh vertex/index storage                  — mesh stage reads
//
// Groups 0-2 reuse the raster scene pipeline's layouts and bind groups:
// their visibility (VERTEX|FRAGMENT) covers the mesh pipeline's fragment
// stage unchanged. Groups 3-5 are mesh-pipeline-only (TASK/MESH visibility
// requires the mesh feature, so they cannot ride the raster layouts).

enable wgpu_mesh_shader;

// ---- duplicated from scene.wgsl (uniforms, bindings, lighting) ----------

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
  // 1 = shadows sampled, 0 = none (`Renderer::shadows_enabled`); the former
  // `pad3` slot, layout unchanged. Mirrors `scene_lighting.wgsl`.
  shadows_on : u32,
  pad3b : u32,
  pad3c : u32,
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
  // Mirrors MaterialUniform after pad1 (byte layout identical to
  // scene.wgsl's MaterialParams). `wind` is unread by this fragment; the
  // mesh path never carries a wind-flagged draw.
  wind : vec4<f32>,
  emissive_rgb : vec4<f32>,
  uv_transform : vec4<f32>,
};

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
@group(1) @binding(14) var override_albedo_tex : texture_2d<f32>;
@group(1) @binding(15) var override_normal_tex : texture_2d<f32>;

struct DrawParams {
  velocity : vec4<f32>,
  model : mat4x4<f32>,
  model_on : vec4<f32>,
};

@group(2) @binding(0) var<uniform> draw_params : DrawParams;

struct InstanceParams {
  enabled : f32,
  count : u32,
  pad0 : u32,
  pad1 : u32,
};

@group(3) @binding(0) var<uniform> instance : InstanceParams;
@group(3) @binding(1) var<storage, read> instance_matrices : array<mat4x4<f32>>;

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

fn cluster_depth_to_slice(z : f32) -> u32 {
  let zz = clamp(z, CLUSTER_NEAR, CLUSTER_FAR);
  let t = (log(zz) - log(CLUSTER_NEAR)) / (log(CLUSTER_FAR) - log(CLUSTER_NEAR));
  return u32(clamp(floor(t * CLUSTER_SLICES), 0.0, CLUSTER_SLICES - 1.0));
}

// ---- mesh-path inputs ----------------------------------------------------

// The GPU vertex format (`render::mesh::Vertex`), packed in 60 bytes:
// pos(3), normal(3), uv(2), tangent(3), color(4) — 15 `f32` words. The mesh
// stage reads the same bytes the vertex stage consumed. They are read as a
// flat array, not a struct: WGSL storage-layout structs pad `vec3<f32>`
// members to 16-byte alignment (an 80-byte stride over this 60-byte
// buffer), which misreads every vertex past the first (found when the
// mesh-path test camera was pointed at the geometry).
const VERTEX_FLOATS : u32 = 15u;

// One record per draw slot, uploaded each frame and read through a dynamic
// offset (the slot's offset is recorded with the draw command). `count` is
// the instance count for instanced entries, 0 for the view's own draws.
struct MeshDrawRecord {
  vertex_count : u32,
  index_count : u32,
  instance_count : u32,
  pad0 : u32,
};

@group(4) @binding(0) var<storage, read> mesh_table : array<MeshDrawRecord>;

// The mesh stage's camera and light-block reads: the same buffers the
// fragment stage reads through group 0, bound here because group 0's
// visibility covers the raster stages only (see `render::meshpass`).
@group(4) @binding(1) var<uniform> mesh_camera : Camera;
@group(4) @binding(2) var<uniform> mesh_light_block : LightBlock;

@group(5) @binding(0) var<storage, read> mesh_vertices : array<f32>;
@group(5) @binding(1) var<storage, read> mesh_indices : array<u32>;

// The task payload: nothing per-draw needs to ride it — the table read is
// offset-keyed and the mesh workgroup's chunk/instance come from its
// workgroup id — but wgpu requires a ≥4-byte payload whenever a task stage
// exists.
struct TaskPayload {
  reserved : u32,
};

var<task_payload> payload : TaskPayload;

// Primitives per mesh workgroup: three vertices each, so 21 primitives fit
// the 64-vertex output array (63 ≤ 64). `render::meshpass` clamps this to
// the device's mesh-output limits and refuses to build the pipeline where
// they are smaller.
const PRIMS_PER_WG : u32 = 21u;
const MAX_VERTS : u32 = 64u;

// The vertex output: `scene.wgsl`'s `VertexOutput` verbatim — the mesh
// stage writes exactly what `vs_main` wrote, so the fragment stage
// interpolates exactly the same values.
struct VertexOutput {
  @builtin(position) clip : vec4<f32>,
  @location(0) world : vec3<f32>,
  @location(1) normal : vec3<f32>,
  @location(2) uv : vec2<f32>,
  @location(3) tangent : vec3<f32>,
  @location(4) light_uv : vec4<f32>,
  @location(5) color : vec4<f32>,
};

struct MeshPrimitiveOutput {
  @builtin(triangle_indices) indices : vec3<u32>,
  @builtin(cull_primitive) cull : bool,
};

struct MeshOutput {
  @builtin(vertices) vertices : array<VertexOutput, MAX_VERTS>,
  @builtin(primitives) primitives : array<MeshPrimitiveOutput, PRIMS_PER_WG>,
  @builtin(vertex_count) vertex_count : u32,
  @builtin(primitive_count) primitive_count : u32,
};

var<workgroup> mesh_out : MeshOutput;

// ---- task stage ----------------------------------------------------------

// One task per draw (`draw_mesh_tasks(1, 1, 1)`): reads the slot's record
// at the dynamic offset and dispatches `chunks * instances` mesh workgroups.
// A 0 instance count (the view's own draws) means one instance.
@task
@payload(payload)
@workgroup_size(1)
fn ts_main() -> @builtin(mesh_task_size) vec3<u32> {
  let rec = mesh_table[0];
  let prims = rec.index_count / 3u;
  let chunks = (prims + PRIMS_PER_WG - 1u) / PRIMS_PER_WG;
  let inst = max(rec.instance_count, 1u);
  return vec3<u32>(chunks * inst, 1u, 1u);
}

// ---- mesh stage ----------------------------------------------------------

// Emit one source vertex into the workgroup output at `slot`, applying the
// instance transform exactly as `scene.wgsl`'s `vs_main` does.
fn emit_vertex(src : u32, slot : u32, inst : u32) {
  let b = src * VERTEX_FLOATS;
  let v_pos = vec3<f32>(mesh_vertices[b], mesh_vertices[b + 1u], mesh_vertices[b + 2u]);
  let v_normal = vec3<f32>(mesh_vertices[b + 3u], mesh_vertices[b + 4u], mesh_vertices[b + 5u]);
  let v_uv = vec2<f32>(mesh_vertices[b + 6u], mesh_vertices[b + 7u]);
  let v_tangent = vec3<f32>(mesh_vertices[b + 8u], mesh_vertices[b + 9u], mesh_vertices[b + 10u]);
  let v_color = vec4<f32>(
    mesh_vertices[b + 11u], mesh_vertices[b + 12u], mesh_vertices[b + 13u], mesh_vertices[b + 14u]);
  var world = v_pos;
  var normal = v_normal;
  var tangent = v_tangent;
  if (instance.enabled > 0.5) {
    let x = instance_matrices[inst];
    world = (x * vec4<f32>(v_pos, 1.0)).xyz;
    normal = (x * vec4<f32>(v_normal, 0.0)).xyz;
    tangent = (x * vec4<f32>(v_tangent, 0.0)).xyz;
  } else if (draw_params.model_on.x > 0.5) {
    let m = draw_params.model;
    world = (m * vec4<f32>(v_pos, 1.0)).xyz;
    normal = (m * vec4<f32>(v_normal, 0.0)).xyz;
    tangent = (m * vec4<f32>(v_tangent, 0.0)).xyz;
  }
  mesh_out.vertices[slot].world = world;
  mesh_out.vertices[slot].normal = normal;
  mesh_out.vertices[slot].uv = v_uv;
  mesh_out.vertices[slot].tangent = tangent;
  mesh_out.vertices[slot].color = v_color;
  mesh_out.vertices[slot].clip = mesh_camera.view_proj * vec4<f32>(world, 1.0);
  let lp = mesh_light_block.shadow_view_proj * vec4<f32>(world, 1.0);
  mesh_out.vertices[slot].light_uv = vec4<f32>(lp.xyz * 0.5 + vec3<f32>(0.5), lp.w);
}

// One mesh workgroup per (instance, chunk): workgroup id x encodes
// `instance * chunks + chunk` — the task dispatched this workgroup's whole
// grid, so `num_workgroups` is the task's return and the encoding is stable
// within it.
@mesh(mesh_out)
@payload(payload)
@workgroup_size(1)
fn ms_main(@builtin(workgroup_id) wg_id: vec3<u32>) {
  let rec = mesh_table[0];
  let prims_total = rec.index_count / 3u;
  let chunks = (prims_total + PRIMS_PER_WG - 1u) / PRIMS_PER_WG;
  let wg = wg_id.x;
  let chunk = wg % chunks;
  let inst = wg / chunks;
  let base = chunk * PRIMS_PER_WG;
  let n = min(PRIMS_PER_WG, prims_total - base);
  var vc = 0u;
  for (var i = 0u; i < n; i = i + 1u) {
    let i0 = base * 3u + i * 3u;
    emit_vertex(mesh_indices[i0], vc, inst);
    emit_vertex(mesh_indices[i0 + 1u], vc + 1u, inst);
    emit_vertex(mesh_indices[i0 + 2u], vc + 2u, inst);
    mesh_out.primitives[i].indices = vec3<u32>(vc, vc + 1u, vc + 2u);
    mesh_out.primitives[i].cull = false;
    vc = vc + 3u;
  }
  mesh_out.vertex_count = vc;
  mesh_out.primitive_count = n;
}

// ---- fragment stage (scene.wgsl verbatim) --------------------------------

struct FragmentOutput {
  @location(0) color : vec4<f32>,
  @location(1) velocity : vec2<f32>,
};

fn shadow_attenuation(light_uv : vec4<f32>, normal : vec3<f32>, world : vec3<f32>) -> f32 {
  // Runtime shadow toggle (`Renderer::shadows_enabled`): off means no
  // shadow contribution; on (the default) this never fires. Mirrors
  // `scene_lighting.wgsl`.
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
  return vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
}

@fragment
fn fs_main(input : VertexOutput) -> FragmentOutput {
  var albedo = vec4<f32>(0.0);
  var nm = vec3<f32>(0.0);
  // The per-material UV transform applies to the plain/override branches
  // only — the splat branch samples with the raw uv, exactly as scene.wgsl.
  let uv = input.uv * material.uv_transform.xy + material.uv_transform.zw;
  if (material.override_flag > 0.5) {
    albedo = textureSample(override_albedo_tex, linear_sampler, uv) * material.tint;
    nm = textureSample(override_normal_tex, linear_sampler, uv).xyz * 2.0 - vec3<f32>(1.0);
  } else if (material.splat_flag > 0.5) {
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
  albedo *= input.color;
  if albedo.a * material.alpha < 0.02 {
    discard;
  }

  var n = normalize(input.normal);
  let t = normalize(input.tangent - n * dot(n, input.tangent));
  let b = cross(n, t);
  let tbn = mat3x3<f32>(t, b, n);
  n = normalize(tbn * nm);

  let view_dir = normalize(camera.camera_pos - input.world);
  let sun = normalize(-camera.sun_dir);
  let ndl = max(dot(n, sun), 0.0);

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

  let half_dir = normalize(sun + view_dir);
  let shininess = mix(8.0, 256.0, 1.0 - material.roughness);
  let spec = pow(max(dot(n, half_dir), 0.0), shininess) * (1.0 - material.roughness);
  radiance = radiance + spec * ndl * vec3<f32>(1.0, 0.95, 0.85) * 0.6;

  if (cluster.enabled > 0.5) {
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

  radiance = radiance + (albedo.rgb * material.emissive_rgb.w + material.emissive_rgb.rgb) * material.emissive;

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

  return FragmentOutput(vec4<f32>(color, albedo.a * material.alpha), velocity);
}