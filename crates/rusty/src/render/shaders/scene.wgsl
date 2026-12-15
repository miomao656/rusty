// This file is assembled AFTER the shared chunk
// `shaders/scene_lighting.wgsl` (group-0 structs/bindings,
// `cluster_depth_to_slice`, `shadow_attenuation`, `fog_amount`,
// `screen_uv`, `shade_lit`), which the renderer prepends via
// `concat!(include_str!("shaders/scene_lighting.wgsl"), ...)`;
// it does not declare those names itself.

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

  let color = shade_lit(albedo, input.world, n, input.light_uv, material.roughness, material.metallic,
      (albedo.rgb * material.emissive_rgb.w + material.emissive_rgb.rgb) * material.emissive);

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