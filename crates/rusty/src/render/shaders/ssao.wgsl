// Screen-space ambient occlusion: hemisphere-kernel occlusion from the
// single-sample depth resolve, written as `scene * occlusion` into its own
// full-resolution target that the post chain reads — decision (a) in
// docs/deferred-work.md, the same slotting pattern DoF uses.
//
// Per pixel: linearise the pre-pass depth (exactly as dof.wgsl does),
// reconstruct the world position through the camera's inverse
// view-projection (`inv_view_proj` is the inverse of P·V, so the
// unprojected point is world-space — the same reconstruction ssr.wgsl
// uses), and take the normal from the screen-space depth derivatives
// (cross of the partials, flipped towards `camera_pos`: the hemisphere
// must be camera-relative for any camera position, not world-origin-
// relative). Sixteen taps on a golden-angle spiral of `params.radius`
// pixels — rotated per pixel by a deterministic 4x4 random-rotation tile
// (PCG32, generated once at renderer init, tiled by pixel/4) —
// reconstruct their own world-space surface point and count as occluded
// when that point sits above the centre's tangent plane (the hemisphere
// test) within a bias and a range derived from the kernel radius. The
// spiral itself is built in screen space (pixel offsets, so the kernel
// scales with the pixel footprint); the taps' world-space points make the
// tangent-plane test rotation-invariant, so no world-space kernel
// rotation is needed.
//
// The world position and its screen-space derivatives are computed in uniform
// control flow, above the sky and intensity early returns: dpdx/dpdy are
// undefined in non-uniform control flow, where a 2x2 quad's helper lanes
// straddle the sky/geometry boundary. The pattern is latent on this Metal
// device — the hemisphere test is orientation-stable for the authored scenes,
// so no artifact reproduces — and is hardened on the SSR fix's precedent
// (ef2eb6a); sky pixels reconstruct a far-plane position and discard it.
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

// Mirror of the scene pass's camera block; `view_proj` (its y scale is the
// pixel-to-world factor), `inv_view_proj` (position reconstruction) and
// `camera_pos` (the hemisphere flip) are read. Rides in the global bind
// group, as in the depth pre-pass.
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

// Depth decode: the resolve's `Depth32Float` attachment holds the NDC z
// value directly (no [0, 1] remap — measured on the stored depth: a
// surface at view distance d reads back as the projection's NDC z, not
// (NDC z + 1) / 2), so `z` feeds the perspective formula straight in.
fn linearize(z : f32) -> f32 {
  return (2.0 * params.near * params.far)
    / (params.far + params.near - z * (params.far - params.near));
}

// World-space position of a depth sample: undo the perspective divide
// through the inverse view-projection (`inv_view_proj` = inverse(P·V), so
// the unprojected point is world-space). The stored depth is the NDC z
// (see `linearize`). `uv` is the post-chain (y-flipped) uv.
fn world_pos(uv : vec2<f32>, z : f32) -> vec3<f32> {
  let ndc = vec3<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z);
  let p = camera.inv_view_proj * vec4<f32>(ndc, 1.0);
  return p.xyz / p.w;
}

@fragment
fn fs_ssao(input : VertexOutput) -> @location(0) vec4<f32> {
  let scene = textureSample(scene_tex, linear_sampler, input.uv);
  let dims = vec2<f32>(textureDimensions(depth_tex));
  let coord = vec2<i32>(clamp(input.uv * dims, vec2<f32>(0.0), dims - vec2<f32>(1.0)));
  let zc = textureLoad(depth_tex, coord, 0);
  // The world position and its screen-space derivatives are taken in uniform
  // control flow — above every per-pixel branch — because dpdx/dpdy are
  // undefined once a 2x2 quad's helper lanes straddle a branch (here, the
  // sky/geometry boundary). Latent on this Metal device (the hemisphere test
  // is orientation-stable for the authored scenes — no reproducer); hardened
  // on the SSR fix's precedent (ef2eb6a). Sky pixels reconstruct a far-plane
  // position and discard it with the early return below.
  let pw = world_pos(input.uv, zc);
  let dpx = dpdx(pw);
  let dpy = dpdy(pw);
  // Sky / cleared depth: nothing to occlude.
  if (zc >= 1.0) {
    return scene;
  }
  // Intensity 0 is a pass-through: the knob must not lie about its effect.
  if (params.intensity <= 0.0) {
    return scene;
  }

  let dc = linearize(zc);
  // Normal from the screen-space depth derivatives; the flip is against the
  // camera position (the reconstruction is world-space, and the hemisphere
  // must face the camera wherever it sits — as in ssr.wgsl).
  var n = normalize(cross(dpx, dpy));
  if (dot(n, camera.camera_pos - pw) < 0.0) {
    n = -n;
  }

  // Per-pixel rotation from the 4x4 noise tile (tiled by pixel/4).
  let noise = textureLoad(noise_tex, coord & vec2<i32>(3), 0);
  let rot = noise.x * 6.2831853;

  // Pixel radius → world radius at this depth: one pixel subtends
  // 2*dc/(proj_y*res_y) world units. `view_proj[1][1]` is only the
  // projection's y scale for an axis-aligned camera (it is f·V[1][1],
  // and V's row-1 y component is 0 for a level camera); the scale that
  // holds for any orientation is the length of view_proj's column 1 —
  // P's row 1 is (0, f, 0, 0), so M·(0,1,0,0) has length f =
  // 1/tan(fov/2) for any rigid view.
  let proj_y = length(camera.view_proj * vec4<f32>(0.0, 1.0, 0.0, 0.0));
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
    let ps = world_pos(p, zt);
    let delta = ps - pw;
    // Above the centre's tangent plane (the hemisphere test) and within
    // the kernel's range: occluded.
    if (dot(delta, n) > bias && length(delta) < range) {
      occ = occ + 1.0;
    }
  }
  let ao = clamp(1.0 - (occ / f32(taps)) * params.intensity, 0.0, 1.0);
  return vec4<f32>(scene.rgb * ao, scene.a);
}
