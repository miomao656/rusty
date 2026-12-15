//! The custom-shader material seam: the WGSL prelude an app or plugin
//! prepends to its own shader source, plus the registry entry type the
//! renderer builds from it (plan §A2).
//!
//! A custom shader is registered by name through
//! [`Renderer::register_custom_shader`](super::renderer::Renderer::register_custom_shader)
//! (or the [`Engine`](crate::Engine) wrapper a plugin reaches as
//! `app.engine.register_custom_shader(..)`), with the full WGSL source being
//! `PRELUDE` followed by the caller's own entry points:
//!
//! ```wgsl
//! @vertex
//! fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
//!   return std_vertex(inst, input);
//! }
//!
//! @fragment
//! fn fs_main(input: VertexOutput) -> FragmentOutput {
//!   var out: FragmentOutput;
//!   out.color = vec4<f32>(material.tint.rgb, 1.0) * input.color;
//!   out.velocity = motion_vector(input.world);
//!   return out;
//! }
//! ```
//!
//! The pipelines the renderer builds match the built-in scene pipeline's
//! layout, vertex buffers, colour targets (colour + velocity), depth state
//! and MSAA, so a custom draw binds the same four groups as a scene draw:
//! globals (group 0), the draw's material (group 1), per-draw params
//! (group 2, at the draw's original slot) and the flag-off instance group
//! (group 3). Two variants are built per shader: an opaque-phase pipeline
//! and a transparent variant (depth writes off, `LessEqual` compare —
//! mirroring `scene_transparent_pipeline`). A material selects the pair
//! with [`Material::custom_shader`](super::renderer::Material::custom_shader);
//! which variant draws is decided by the material alone: a transparent
//! material (`blend`/alpha<1/tint alpha<1) joins the sorted transparent
//! pass and draws through the transparent variant (so the WGSL fragment
//! alpha is the blend alpha, sorted back-to-front by model translation,
//! depth writes off), while an opaque custom material stays in the opaque
//! phase. `discard` in `fs_main` remains the cutout tool.
//!
//! Limitations, by design: the instanced queue and the
//! mesh-shader/wind/cull-indirect paths ignore `custom_shader`, and the
//! depth pre-pass, shadow pass and
//! post consumers keep using the engine's standard vertex path — so a
//! custom vertex stage must stay on [`std_vertex`] (in WGSL terms) for
//! depth, shadows, SSAO, DoF and SSR to agree with the colour pass. The
//! prelude carries no lighting model and no textures: a custom shader is an
//! unlit/custom effect over `camera`, `material`, `draw_params` and the
//! interpolated vertex output, unless it reads more of the globals itself.

/// One registered custom shader: its registration name and the pipelines
/// built from its WGSL. The registration index is the handle a
/// [`Material`](super::renderer::Material) stores in its `custom_shader`
/// field; re-registering the same name replaces both pipelines in place
/// and returns the same handle (see
/// [`Renderer::register_custom_shader`](super::renderer::Renderer::register_custom_shader)).
pub struct CustomShader {
    /// The name the shader was registered under; lookup is by this string.
    pub name: String,
    /// The opaque-phase pipeline, built with the scene pipeline's state
    /// and layout.
    pub pipeline: wgpu::RenderPipeline,
    /// The transparent variant of `pipeline`: same module, layout,
    /// targets, blend, vertex layout and MSAA, but depth writes off and
    /// `LessEqual` compare (mirroring `scene_transparent_pipeline`), for
    /// transparent custom draws in the sorted transparent pass.
    pub pipeline_transparent: wgpu::RenderPipeline,
}

/// The WGSL contract every custom shader starts from: the uniform blocks
/// and vertex/fragment interfaces of `shaders/scene.wgsl`, copied field for
/// field so layouts agree byte for byte, plus the two helpers a custom
/// entry point is expected to use — `std_vertex` (the engine's standard
/// vertex path: instance/draw-model transform, clip position, shadow-map
/// light UV, uv/colour passthrough) and `motion_vector` (the scene
/// fragment stage's exact screen-space velocity formula, so TAA
/// reprojection treats custom draws like scene draws).
///
/// Append `@vertex fn vs_main(@builtin(instance_index) inst: u32, input:
/// VertexInput) -> VertexOutput` and `@fragment fn fs_main(input:
/// VertexOutput) -> FragmentOutput` definitions of your own; do not
/// redeclare the structs, bindings or helpers below. Bindings provided for
/// the caller's use: `camera` (group 0, binding 0), `light_block` (group 0,
/// binding 1), `material` (group 1, binding 3), `draw_params` (group 2,
/// binding 0), `instance` (group 3, binding 0) and `instance_matrices`
/// (group 3, binding 1) — the same groups the scene pass binds, so unused
/// declarations cost nothing.
pub const PRELUDE: &str = r#"
// Custom-shader prelude (render::custom_shader::PRELUDE): the scene pass
// contract. Define vs_main/fs_main below; do not redeclare these names.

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
  wind : vec4<f32>,
  emissive_rgb : vec4<f32>,
  uv_transform : vec4<f32>,
};

struct DrawParams {
  velocity : vec4<f32>,
  model : mat4x4<f32>,
  model_on : vec4<f32>,
};

struct InstanceParams {
  enabled : f32,
  count : u32,
  pad0 : u32,
  pad1 : u32,
};

struct VertexInput {
  @location(0) pos : vec3<f32>,
  @location(1) normal : vec3<f32>,
  @location(2) uv : vec2<f32>,
  @location(3) tangent : vec3<f32>,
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

struct FragmentOutput {
  @location(0) color : vec4<f32>,
  @location(1) velocity : vec2<f32>,
};

@group(0) @binding(0) var<uniform> camera : Camera;
@group(0) @binding(1) var<uniform> light_block : LightBlock;
@group(1) @binding(3) var<uniform> material : MaterialParams;
@group(2) @binding(0) var<uniform> draw_params : DrawParams;
@group(3) @binding(0) var<uniform> instance : InstanceParams;
@group(3) @binding(1) var<storage, read> instance_matrices : array<mat4x4<f32>>;

// The engine's standard vertex path, copied from scene.wgsl's vs_main:
// instance transform when instancing is on, else the per-draw model when
// model_on.x > 0.5, else the baked world position; then clip and light_uv.
// A custom vs_main that calls std_vertex stays in agreement with the
// depth pre-pass, shadow pass and post consumers, which all run this math.
fn std_vertex(inst : u32, input : VertexInput) -> VertexOutput {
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

fn screen_uv(clip : vec4<f32>) -> vec2<f32> {
  return vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
}

// The scene fragment stage's velocity formula, verbatim: the current world
// position through the current view-projection minus the previous world
// position (current minus the per-draw translation delta) through the
// previous view-projection, in screen UV units. Assign the result to
// FragmentOutput.velocity so the TAA resolve reprojects custom draws
// exactly like scene draws.
fn motion_vector(world : vec3<f32>) -> vec2<f32> {
  var velocity = vec2<f32>(0.0);
  let prev_world = world - draw_params.velocity.xyz * draw_params.velocity.w;
  let cur_clip = camera.view_proj * vec4<f32>(world, 1.0);
  let prev_clip = camera.prev_view_proj * vec4<f32>(prev_world, 1.0);
  if (cur_clip.w > 0.0 && prev_clip.w > 0.0) {
    velocity = screen_uv(cur_clip) - screen_uv(prev_clip);
  }
  return velocity;
}
"#;
