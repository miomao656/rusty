// Depth-only pass for the directional shadow map.
//
// Bindings match the shared material layout: albedo at 0, normal at 1, sampler
// at 2, parameters at 3. Only the albedo alpha is used, to punch holes in the
// shadow cast by grates.

struct ShadowBlock {
  view_proj : mat4x4<f32>,
};

struct MaterialParams {
  tint : vec4<f32>,
  roughness : f32,
  metallic : f32,
  emissive : f32,
  alpha : f32,
};

@group(0) @binding(0) var<uniform> shadow : ShadowBlock;
@group(1) @binding(0) var albedo_tex : texture_2d<f32>;
@group(1) @binding(1) var normal_tex : texture_2d<f32>;
@group(1) @binding(2) var linear_sampler : sampler;
@group(1) @binding(3) var<uniform> material : MaterialParams;

struct DrawParams {
  velocity : vec4<f32>,
  model : mat4x4<f32>,
  model_on : vec4<f32>,
};

@group(2) @binding(0) var<uniform> draw_params : DrawParams;

struct VertexInput {
  @location(0) pos : vec3<f32>,
  @location(1) normal : vec3<f32>,
  @location(2) uv : vec2<f32>,
  @location(3) tangent : vec3<f32>,
};

struct VertexOutput {
  @builtin(position) clip : vec4<f32>,
  @location(0) uv : vec2<f32>,
  @location(1) depth : f32,
};

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var out : VertexOutput;
  var world = input.pos;
  if (draw_params.model_on.x > 0.5) {
    let m = draw_params.model;
    world = (m * vec4<f32>(input.pos, 1.0)).xyz;
  }
  out.clip = shadow.view_proj * vec4<f32>(world, 1.0);
  out.uv = input.uv;
  // The shadow map stores NDC depth in [0, 1], which is what scene.wgsl's
  // shadow_attenuation compares against. Carrying it as a varying rather than
  // reading @builtin(position).z in the fragment stage keeps the depth exact:
  // position is interpolated in framebuffer space and its .z is not the NDC
  // depth. The divide by w is a no-op for the orthographic cascade but keeps
  // the shader correct if a cascade ever becomes perspective.
  out.depth = out.clip.z / out.clip.w * 0.5 + 0.5;
  return out;
}

@fragment
fn fs_main(input : VertexOutput) -> @builtin(frag_depth) f32 {
  // Discard fully transparent texels so grates cast holes, not slabs.
  // The threshold is deliberately higher than the scene pass's 0.02: a
  // barely-visible surface (alpha 0.02..0.5) renders but does not cast a hard
  // shadow, which reads better than a solid shadow from an invisible caster.
  let a = textureSample(albedo_tex, linear_sampler, input.uv).a * material.alpha;
  if a < 0.5 {
    discard;
  }
  return input.depth;
}