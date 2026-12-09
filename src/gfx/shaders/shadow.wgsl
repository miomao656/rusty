// Depth-only pass for the directional shadow map.

struct ShadowBlock {
  view_proj : mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> shadow : ShadowBlock;
@group(1) @binding(0) var albedo_tex : texture_2d<f32>;
@group(1) @binding(1) var linear_sampler : sampler;

struct VertexInput {
  @location(0) pos : vec3<f32>,
  @location(1) normal : vec3<f32>,
  @location(2) uv : vec2<f32>,
  @location(3) tangent : vec3<f32>,
};

@vertex
fn vs_main(input : VertexInput) -> @builtin(position) vec4<f32> {
  return shadow.view_proj * vec4<f32>(input.pos, 1.0);
}

@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @builtin(frag_depth) f32 {
  // Discard fully transparent texels so grates cast holes, not slabs.
  let a = textureSample(albedo_tex, linear_sampler, uv).a;
  if a < 0.5 {
    discard;
  }
  return 1.0;
}