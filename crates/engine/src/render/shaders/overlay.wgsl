// Immediate-mode overlay: coloured quads and bitmap-font glyphs in pixel space.

struct OverlayParams {
  resolution : vec2<f32>,
  pad : vec2<f32>,
};

@group(0) @binding(0) var<uniform> params : OverlayParams;
@group(0) @binding(1) var font_tex : texture_2d<f32>;
@group(0) @binding(2) var font_sampler : sampler;

struct VertexInput {
  // Pixel-space position, top-left origin.
  @location(0) pos : vec2<f32>,
  @location(1) uv : vec2<f32>,
  @location(2) color : vec4<f32>,
  // 1 when this vertex is a glyph, 0 for a flat quad.
  @location(3) kind : f32,
};

struct VertexOutput {
  @builtin(position) clip : vec4<f32>,
  @location(0) uv : vec2<f32>,
  @location(1) color : vec4<f32>,
  @location(2) kind : f32,
};

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var out : VertexOutput;
  // Pixel space to clip space, flipping Y so (0,0) is the top-left.
  let x = input.pos.x / params.resolution.x * 2.0 - 1.0;
  let y = 1.0 - input.pos.y / params.resolution.y * 2.0;
  out.clip = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = input.uv;
  out.color = input.color;
  out.kind = input.kind;
  return out;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  // HUD colours are authored as sRGB display values; the target is an sRGB
  // surface, so linearise them here to land on the intended colour.
  let color = pow(max(input.color, vec4<f32>(0.0)), vec4<f32>(2.2));
  if input.kind > 0.5 {
    let glyph = textureSample(font_tex, font_sampler, input.uv);
    if glyph.a < 0.02 {
      discard;
    }
    return vec4<f32>(color.rgb, color.a * glyph.a);
  }
  return color;
}