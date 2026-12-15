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
//! Limitations, by design: the mesh-shader path never carries a custom
//! draw (and custom draws bypass cull-indirect records), and the
//! depth pre-pass, shadow pass and
//! post consumers keep using the engine's standard vertex path — so a
//! custom vertex stage must stay on [`std_vertex`] (in WGSL terms) for
//! depth, shadows, SSAO, DoF and SSR to agree with the colour pass.
//! Instancing works (§A2-instancing): an instanced entry with a valid
//! handle draws through the custom pipeline with its instance group
//! bound at group 3, so the `vs_main` must pass its
//! `@builtin(instance_index)` to `std_vertex`/`std_vertex_wind` for the
//! per-instance matrix to apply (a vertex stage that ignores it renders
//! every instance at the mesh origin). A transparent custom material
//! instanced uses the transparent variant (depth writes off) but stays
//! unsorted in the instanced phase; per-instance velocity is still zero
//! and instanced draws are not frustum-culled, exactly like standard
//! instanced draws. The
//! prelude starts with the shared scene-lighting chunk
//! (`shaders/scene_lighting.wgsl` — the same source `scene.wgsl` and
//! `scene_wind.wgsl` assemble from), so a custom fragment shader can be
//! lit exactly like a standard material by calling `shade_lit` over
//! `camera`, `material`, `draw_params` and the interpolated vertex output
//! — or stay unlit/custom. The base prelude declares no texture bindings
//! of its own, but a custom shader may declare the material group's
//! albedo/normal/sampler slots itself (group 1, bindings 0/1/2 — the
//! scene pipeline layout binds them); [`PRELUDE_TEXTURED`] instead
//! appends those bindings (plus the per-material override slots 14/15)
//! and the `material_uv`/`material_albedo`/`material_normal` helpers
//! that reproduce `scene.wgsl`'s plain/override sampling exactly, so a
//! textured lit custom shader matches the standard textured material
//! bit-identically (the splat branch stays unexposed — see the const's
//! docs). Wind is opt-in (A2-wind): routing keeps
//! a custom material on the custom pipeline even when
//! [`Material::wind`](super::renderer::Material::wind) is set, so the
//! shader applies the sway itself by calling `std_vertex_wind` instead
//! of `std_vertex` (or `wind_displace` from its own `vs_main`); the
//! enabled flag/amplitude/frequency come from the material, and the
//! displacement is the shared chunk's single-source `wind_displace` —
//! the standard wind material's exact sway. Like the standard wind
//! pipeline, the shadow pass does not sway. What it still cannot do:
//! mesh shaders, or lights beyond the engine's own.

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

macro_rules! prelude_concat {
    ($tail:literal) => {
        concat!(
            include_str!("shaders/scene_lighting.wgsl"),
            r#"
// Custom-shader prelude (render::custom_shader::PRELUDE): the scene pass
// contract. Define vs_main/fs_main below; do not redeclare these names.
// The shared scene-lighting chunk above declares the group-0 structs and
// bindings 0..=10 and provides `shade_lit`, `shadow_attenuation`,
// `fog_amount`, `screen_uv` and `wind_displace`: call `shade_lit(...)`
// to be lit exactly like a standard material, or ignore it and shade
// custom/unlit.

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

// The wind opt-in: std_vertex plus the standard wind sway. Call this
// instead of std_vertex when the material's `Material::wind(...)` is
// set — routing keeps custom materials on the custom pipeline, so the
// shader applies the sway itself. The flag/amplitude/frequency come
// from the material (`material.wind`); with the flag off this is
// exactly std_vertex. Authors writing their own vs_main can call
// `wind_displace(world, material.wind)` (shared chunk, gated on
// `material.wind.x > 0.5` the same way) directly instead. Like the
// standard wind pipeline, shadows/depth do not sway.
fn std_vertex_wind(inst : u32, input : VertexInput) -> VertexOutput {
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
  if (material.wind.x > 0.5) {
    world = wind_displace(world, material.wind);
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

// `screen_uv` and `wind_displace` come from the shared scene-lighting
// chunk above.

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

// Lighting a custom shader like a standard material: call `shade_lit`
// (from the shared chunk) with your albedo, the final shaded normal, the
// world position and light UV from `std_vertex` (or `std_vertex_wind`
// when the material opts into wind), and the material's
// roughness/metallic/emission scalars. For a `TexId::Flat` material with
// no normal-map effect this reproduces the standard material exactly:
//
//   @fragment fn fs_main(input: VertexOutput) -> FragmentOutput {
//     let albedo = material.tint;
//     let n = normalize(input.normal);
//     var o : FragmentOutput;
//     o.color = vec4<f32>(shade_lit(albedo, input.world, n, input.light_uv,
//         material.roughness, material.metallic,
//         (albedo.rgb * material.emissive_rgb.w + material.emissive_rgb.rgb) * material.emissive),
//         albedo.a * material.alpha);
//     o.velocity = motion_vector(input.world);
//     return o;
//   }
//
// `emission` is the material emissive term (add your own effect before or
// after the call). A custom shader may also declare its own material
// texture bindings — `@group(1) @binding(0) var albedo_tex :
// texture_2d<f32>;` / `@group(1) @binding(2) var linear_sampler :
// sampler;` are bound by the scene pipeline layout — and sample its
// albedo/normal there (apply any normal map/TBN yourself, then pass the
// result as `normal`).
"#
            , $tail
        )
    };
}

/// The WGSL contract every custom shader starts from: the shared
/// scene-lighting chunk (`shaders/scene_lighting.wgsl` — group-0 structs
/// and bindings 0..=10, `shadow_attenuation`/`fog_amount`/`screen_uv`,
/// `wind_displace` (the shared wind sway) and
/// `shade_lit`, the exact lit-fragment calculation the scene pass runs),
/// followed by the remaining uniform blocks and vertex/fragment
/// interfaces of `shaders/scene.wgsl`, copied field for field so layouts
/// agree byte for byte, plus the helpers a custom entry point is
/// expected to use — `std_vertex` (the engine's standard vertex path:
/// instance/draw-model transform, clip position, shadow-map light UV,
/// uv/colour passthrough), `std_vertex_wind` (the same path plus the
/// shared chunk's `wind_displace` sway gated on `material.wind.x`: a
/// custom material whose [`Material::wind`](super::renderer::Material::wind)
/// is set should call it instead of `std_vertex` — routing keeps custom
/// materials on the custom pipeline, so the shader must apply the sway
/// itself; authors writing their own `vs_main` can call
/// `wind_displace(world, material.wind)` directly) and
/// `motion_vector` (the scene fragment
/// stage's exact screen-space velocity formula, so TAA reprojection
/// treats custom draws like scene draws).
///
/// The chunk's `shadow_attenuation` honours the renderer's runtime
/// shadow toggle (`Renderer::shadows_enabled`, uploaded as the camera
/// block's `shadows_on` flag): with shadows off, a `shade_lit` custom
/// draw receives no shadow contribution, exactly like a standard
/// material.
///
/// Instanced custom draws (§A2-instancing) bind the entry's real instance
/// group at group 3 instead of the flag-off group, so the instance branch
/// in `std_vertex`/`std_vertex_wind` applies the per-instance matrix —
/// provided the `vs_main` passes its `@builtin(instance_index)` through
/// (a vertex stage that ignores it renders every instance at the mesh
/// origin). Per-instance velocity stays zero (the entry's velocity slot
/// is zeroed, like standard instanced draws) and the mesh-shader path
/// never carries a custom entry.
///
/// Append `@vertex fn vs_main(@builtin(instance_index) inst: u32, input:
/// VertexInput) -> VertexOutput` and `@fragment fn fs_main(input:
/// VertexOutput) -> FragmentOutput` definitions of your own; do not
/// redeclare the structs, bindings or helpers below. Bindings provided for
/// the caller's use: all of group 0 (bindings 0..=10 from the shared
/// chunk: `camera`, `light_block`, the shadow map/sampler, the IBL
/// params + cubes + sampler, and the cluster params/lights/lists),
/// `material` (group 1, binding 3), `draw_params` (group 2, binding 0),
/// `instance` (group 3, binding 0) and `instance_matrices` (group 3,
/// binding 1) — the same groups the scene pass binds (custom pipelines
/// build on the scene pipeline layout), so unused declarations cost
/// nothing. A custom shader may also declare its own group-1 texture
/// bindings (`@group(1) @binding(0) var albedo_tex : texture_2d<f32>;`
/// etc.) — the layout has them — or start from [`PRELUDE_TEXTURED`],
/// which declares the albedo/normal/override slots and the standard
/// sampling helpers for it.
pub const PRELUDE: &str = prelude_concat!("");

/// The textured prelude: [`PRELUDE`] plus the material group's texture
/// bindings and the standard sampling helpers, for a custom shader that
/// samples its material's textures the way `scene.wgsl` does.
///
/// When to use which: unlit (or tint-only) custom shaders keep the
/// smaller [`PRELUDE`] — it declares no texture bindings. A textured
/// shader starts from `PRELUDE_TEXTURED` instead: the appended section
/// declares `@group(1) @binding(0) var albedo_tex`, `@binding(1)
/// var normal_tex`, `@binding(2) var linear_sampler`, `@binding(14)
/// var override_albedo_tex` and `@binding(15) var
/// override_normal_tex` (all bound by the scene pipeline layout custom
/// pipelines build on, like every other group-1 slot) and provides:
///
/// - `material_uv(uv)` — the material's UV transform
///   (`uv * uv_transform.xy + uv_transform.zw`), the exact expression
///   the scene fragment stage applies to the plain/override branches.
/// - `material_albedo(uv)` — the override-aware albedo sample
///   (`override_flag > 0.5` selects the override slot, exactly like
///   `scene.wgsl`) multiplied by `material.tint`. The per-vertex
///   colour multiply stays the caller's: `albedo *= input.color`,
///   as in the scene shader, so vertex colour still modulates.
/// - `material_normal(uv)` — the override-aware normal sample decoded
///   from `[0,1]` to tangent space (`xyz * 2.0 - 1.0`). It is the
///   tangent-space normal *before* the TBN transform: build the frame
///   from `input.normal`/`input.tangent` and pass
///   `normalize(tbn * material_normal(input.uv))` to `shade_lit` to
///   reproduce the standard material's normal mapping.
///
/// The helpers take the raw (interpolated) UV and apply
/// `material_uv` themselves; call them from the fragment stage
/// (`textureSample` needs fragment derivatives). Reproducing the
/// scene fragment head — sample, `*= input.color`, discard below
/// `albedo.a * material.alpha < 0.02`, TBN, then `shade_lit` with the
/// material scalars/emission expression and `motion_vector` for the
/// velocity target — renders bit-identically to the standard
/// textured material (proven in `coverage_custom_shader_textures`).
///
/// Reserved names: `albedo_tex`, `normal_tex`, `linear_sampler`,
/// `override_albedo_tex`, `override_normal_tex`, `material_uv`,
/// `material_albedo` and `material_normal` come from this prelude —
/// a shader built on `PRELUDE_TEXTURED` must not redeclare them (the
/// same rule as every other prelude name; a duplicate declaration is
/// a WGSL error and registration returns `Err`).
///
/// Not exposed: the terrain splat slots (group 1, bindings 4..=13 —
/// the four layer albedo/normal pairs, the weights texture and the
/// splat uniform) and therefore the splat blending branch. A material
/// with `splat_flag` set renders through the standard scene pipeline
/// with its splat branch first-class; through these helpers it would
/// sample the plain (or override) branch instead, so splat materials
/// are not supported for textured custom draws. If truly needed, use
/// [`PRELUDE`] and declare the splat bindings yourself — the layout
/// binds them. Custom draws still get no mesh path (instancing works
/// through `std_vertex`'s instance branch — see [`PRELUDE`]).
pub const PRELUDE_TEXTURED: &str = prelude_concat!(
    r#"
// Textured custom-shader prelude (render::custom_shader::PRELUDE_TEXTURED):
// PRELUDE plus the material group's texture bindings and the standard
// sampling helpers. Use this instead of PRELUDE when the shader samples
// its material's textures; unlit shaders keep the smaller PRELUDE. The
// names below (`albedo_tex`, `normal_tex`, `linear_sampler`,
// `override_albedo_tex`, `override_normal_tex`, `material_uv`,
// `material_albedo`, `material_normal`) are reserved — do not redeclare
// them. The terrain splat slots (group 1, bindings 4..=13) are NOT
// exposed here; splat materials keep the standard pipeline (or use
// PRELUDE and declare the slots yourself if truly needed).

@group(1) @binding(0) var albedo_tex : texture_2d<f32>;
@group(1) @binding(1) var normal_tex : texture_2d<f32>;
@group(1) @binding(2) var linear_sampler : sampler;
@group(1) @binding(14) var override_albedo_tex : texture_2d<f32>;
@group(1) @binding(15) var override_normal_tex : texture_2d<f32>;

// The scene fragment stage's UV transform, verbatim: scale by
// `uv_transform.xy`, then offset by `uv_transform.zw`. The default
// (1, 1, 0, 0) is the identity. The splat branch samples with the raw
// uv instead — it is not reproduced here (see the header above).
fn material_uv(uv : vec2<f32>) -> vec2<f32> {
  return uv * material.uv_transform.xy + material.uv_transform.zw;
}

// The standard material albedo: the override slot when
// `material.override_flag > 0.5`, else the material's own albedo
// texture — either way sampled at the transformed uv and multiplied
// by `material.tint`, exactly as scene.wgsl's plain/override
// branches do. The scene shader then multiplies by the per-vertex
// colour, so do the same at the call site: `albedo *= input.color;`
// (white by default — the identity for meshes without vertex colour).
// Call from the fragment stage. The splat branch is not exposed.
fn material_albedo(uv : vec2<f32>) -> vec4<f32> {
  let tuv = material_uv(uv);
  if (material.override_flag > 0.5) {
    return textureSample(override_albedo_tex, linear_sampler, tuv) * material.tint;
  }
  return textureSample(albedo_tex, linear_sampler, tuv) * material.tint;
}

// The standard tangent-space normal: the override-aware normal sample
// decoded to tangent space (`xyz * 2.0 - vec3<f32>(1.0)`), before any
// TBN transform. Call from the fragment stage. To shade like the
// standard material, build the frame from `input.normal` and
// `input.tangent` and pass `normalize(tbn * material_normal(input.uv))`
// as the shaded normal. The splat branch is not exposed.
fn material_normal(uv : vec2<f32>) -> vec3<f32> {
  let tuv = material_uv(uv);
  if (material.override_flag > 0.5) {
    return textureSample(override_normal_tex, linear_sampler, tuv).xyz * 2.0 - vec3<f32>(1.0);
  }
  return textureSample(normal_tex, linear_sampler, tuv).xyz * 2.0 - vec3<f32>(1.0);
}
"#
);
