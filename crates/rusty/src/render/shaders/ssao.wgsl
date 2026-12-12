// Screen-space ambient occlusion: hemisphere-kernel occlusion from the
// single-sample depth resolve, written as `scene * occlusion` into its own
// full-resolution target that the post chain reads — decision (a) in
// docs/deferred-work.md, the same slotting pattern DoF uses.
//
// Per pixel: linearise the pre-pass depth (exactly as dof.wgsl does),
// reconstruct the view-space position through the camera's inverse
// view-projection, and take the normal from the screen-space depth
// derivatives (cross of the partials, flipped to face the camera, which
// sits at the view-space origin). Sixteen taps on a golden-angle spiral of
// `params.radius` pixels — rotated per pixel by a deterministic 4x4
// random-rotation tile (PCG32, generated once at renderer init, tiled by
// pixel/4) — reconstruct their own surface point and count as occluded when
// that point sits above the centre's tangent plane (the hemisphere test)
// within a bias and a range derived from the kernel radius.
//
// No blur pass: reusing the bloom blur pipelines would mean re-pointing
// half-resolution targets at a full-resolution intermediate, and at the
// engine's test-frame resolutions the 16-tap spiral with per-pixel rotation
// is stable enough. Documented as a deliberate simplification.
//
// Sky and cleared depth (1.0) pass through: there is nothing to occlude
// them. `ssao_intensity` 0 also passes through untouched, so the knob is
// honest — an enabled pass with intensity 0 is pixel-identical to disabled.

struct SsaoParams {
  // Mirrored by `SsaoParams` in render/renderer.rs; 16 bytes, 16-aligned.
  radius : f32,
  intensity : f32,
  near : f32,
  far : f32,
};

// Mirror of the scene pass's camera block; only `view_proj` (its y scale is
// the pixel-to-world factor) and `inv_view_proj` (position reconstruction)
// are read. Rides in the global bind group, as in the depth pre-pass.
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

struct VertexOutput {
  @builtin(position) clip : vec4<f32>,
  @location(0) uv : vec2<f32>,
};

@group(0) @binding(0) var<uniform> params : SsaoParams;
@group(0) @binding(1) var scene_tex : texture_2d<f32>;
@group(0) @binding(2) var depth_tex : texture_depth_2d;
@group(0) @binding(3) var noise_tex : texture_2d<f32>;
@group(0) @binding(4) var linear_sampler : sampler;
@group(1) @binding(0) var<uniform> camera : Camera;

@vertex
fn vs_main(@builtin(vertex_index) index : u32) -> VertexOutput {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -3.0),
    vec2<f32>(3.0, 1.0),
    vec2<f32>(-1.0, 1.0),
  );
  var out : VertexOutput;
  let p = positions[index];
  out.clip = vec4<f32>(p, 0.0, 1.0);
  out.uv = p * 0.5 + vec2<f32>(0.5);
  out.uv.y = 1.0 - out.uv.y;
  return out;
}

// Same linearisation as dof.wgsl: NDC z remapped to [0, 1] → view distance.
fn linearize(z : f32) -> f32 {
  let zn = 2.0 * z - 1.0;
  return (2.0 * params.near * params.far)
    / (params.far + params.near - zn * (params.far - params.near));
}

// View-space position of a depth sample: undo the perspective divide through
// the inverse view-projection. `uv` is the post-chain (y-flipped) uv.
fn view_pos(uv : vec2<f32>, z : f32) -> vec3<f32> {
  let ndc = vec3<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z * 2.0 - 1.0);
  let p = camera.inv_view_proj * vec4<f32>(ndc, 1.0);
  return p.xyz / p.w;
}

@fragment
fn fs_ssao(input : VertexOutput) -> @location(0) vec4<f32> {
  let scene = textureSample(scene_tex, linear_sampler, input.uv);
  let dims = vec2<f32>(textureDimensions(depth_tex));
  let coord = vec2<i32>(clamp(input.uv * dims, vec2<f32>(0.0), dims - vec2<f32>(1.0)));
  let zc = textureLoad(depth_tex, coord, 0);
  // Sky / cleared depth: nothing to occlude.
  if (zc >= 1.0) {
    return scene;
  }
  // Intensity 0 is a pass-through: the knob must not lie about its effect.
  if (params.intensity <= 0.0) {
    return scene;
  }

  let dc = linearize(zc);
  let pc = view_pos(input.uv, zc);
  // Normal from the screen-space depth derivatives; the camera sits at the
  // view-space origin, so flip towards it.
  var n = normalize(cross(dpdx(pc), dpdy(pc)));
  if (dot(n, -pc) < 0.0) {
    n = -n;
  }

  // Per-pixel rotation from the 4x4 noise tile (tiled by pixel/4).
  let noise = textureLoad(noise_tex, coord & vec2<i32>(3), 0);
  let rot = noise.x * 6.2831853;

  // Pixel radius → world radius at this depth: one pixel subtends
  // 2*dc/(proj_y*res_y) world units, and the projection's y scale is
  // view_proj[1][1] = 1/tan(fov/2).
  let proj_y = camera.view_proj[1][1];
  let world_per_pixel = 2.0 * dc / (proj_y * dims.y);
  let radius_world = params.radius * world_per_pixel;
  let range = radius_world * 2.0;
  let bias = max(0.05, dc * 0.01);

  var occ = 0.0;
  // Golden angle, in radians: pi * (3 - sqrt(5)).
  let golden = 2.39996323;
  let taps = 16;
  for (var i = 0; i < taps; i = i + 1) {
    let fi = f32(i) + 0.5;
    let a = golden * fi + rot;
    let r = params.radius * sqrt(fi / f32(taps));
    let p = input.uv + vec2<f32>(cos(a), sin(a)) * r / dims;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) {
      continue;
    }
    let sc = vec2<i32>(clamp(p * dims, vec2<f32>(0.0), dims - vec2<f32>(1.0)));
    let zt = textureLoad(depth_tex, sc, 0);
    // Sky behind: nothing above the surface here.
    if (zt >= 1.0) {
      continue;
    }
    let ps = view_pos(p, zt);
    let delta = ps - pc;
    // Above the centre's tangent plane (the hemisphere test) and within
    // the kernel's range: occluded.
    if (dot(delta, n) > bias && length(delta) < range) {
      occ = occ + 1.0;
    }
  }
  let ao = clamp(1.0 - (occ / f32(taps)) * params.intensity, 0.0, 1.0);
  return vec4<f32>(scene.rgb * ao, scene.a);
}