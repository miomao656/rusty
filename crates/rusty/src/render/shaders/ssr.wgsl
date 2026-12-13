// Screen-space reflections: a view-space ray march against the single-sample
// depth resolve, applied into its own full-resolution target the post chain
// reads — the same slotting pattern SSAO uses (decision (a) in
// docs/deferred-work.md), one link further down the chain: SSR composes over
// the SSAO/DoF output, so mirrors reflect the occluded image.
//
// Per pixel: linearise the pre-pass depth (exactly as dof.wgsl does),
// reconstruct the world position through the camera's inverse view-projection
// (inv_view_proj is the inverse of view_proj = P·V, so the unprojected point
// is world-space), take the normal from the screen-space depth derivatives
// (cross of the partials, flipped towards the camera), and march the reflected
// view ray — `ssr_steps` linear steps over a fixed 256-unit reach — testing
// each step's projected screen position against the stored depth. A step that
// lands behind the stored surface is a crossing: eight bisections refine it
// into the hit. A miss — the ray leaving the screen, passing behind the
// camera, or running out of steps — contributes nothing.
//
// Edge handling, the classic SSR trio: steps whose projected UV leaves
// [0, 1] end the march (the ray left the screen); a crossing whose depth gap
// exceeds two steps is rejected as tunneled-through geometry; and the whole
// reflection fades over the last 16 pixels of the screen border, where the
// march is least trustworthy.
//
// Blur: no temporal history (TAA lands in a later lane — noted in
// docs/deferred-work.md). Instead a cheap cross blur of the sampled
// reflection — centre plus four ±1 px taps, averaged — breaks up the banding
// a single-tap march shows on curved surfaces. Documented as a deliberate
// simplification.
//
// Weight: the post chain has no G-buffer, so per-material roughness is not
// available here; the (1 − roughness) factor of the physically-motivated
// weight is folded into `ssr_intensity`, and the shader applies a Fresnel-ish
// term (F0 0.04, Schlick) times the screen-edge fade. Sky and cleared depth
// (1.0) pass through: there is nothing to reflect off them. `ssr_intensity` 0
// also passes through untouched, so the knob is honest — an enabled pass with
// intensity 0 is pixel-identical to disabled.

struct SsrParams {
  // Mirrored by `SsrParams` in render/renderer.rs; 16 bytes, 16-aligned.
  steps : f32,
  intensity : f32,
  near : f32,
  far : f32,
};

// Mirror of the scene pass's camera block; only `view_proj` (projection of
// march points), `view` (the camera-plane guard and view distance) and
// `inv_view_proj` (position reconstruction) are read, plus `camera_pos` for
// the normal flip and the view ray. Rides in the global bind group, as in the
// depth pre-pass.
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

// Fixed march reach in world units. The engine's scenes span tens (tests) to
// thousands (demo) of units; 256 covers the test scale fully and a useful
// neighbourhood of every demo surface. A knob would be the honest fix, but
// the card fixes the knob set at steps/intensity — recorded as a simplification.
const MAX_DISTANCE : f32 = 256.0;
// Screen-edge fade, in pixels: reflections fade to zero over the last this
// many pixels of the border.
const EDGE_FADE_PX : f32 = 16.0;
// Dielectric base reflectance of the Fresnel-ish weight.
const F0 : f32 = 0.04;
// Bisection iterations refining a crossing into the hit.
const REFINE_STEPS : i32 = 8;

struct MarchSample {
  // True when the point projects on-screen and in front of the camera.
  valid : bool,
  // True when the stored depth at the projected UV is geometry (not sky).
  solid : bool,
  uv : vec2<f32>,
  // Linearised (view-distance) depth of the stored surface.
  depth : f32,
  // View distance of the march point itself.
  dist : f32,
};

@group(0) @binding(0) var<uniform> params : SsrParams;
@group(0) @binding(1) var scene_tex : texture_2d<f32>;
@group(0) @binding(2) var depth_tex : texture_depth_2d;
@group(0) @binding(3) var linear_sampler : sampler;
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
// Mirrors ssao.wgsl's `linearize` exactly (the P4b reference decode).
fn linearize(z : f32) -> f32 {
  return (2.0 * params.near * params.far)
    / (params.far + params.near - z * (params.far - params.near));
}

// World-space position of a depth sample: undo the perspective divide through
// the inverse view-projection. The stored depth is the NDC z (see
// `linearize`); `uv` is the post-chain (y-flipped) uv. Mirrors ssao.wgsl's
// `world_pos` exactly.
fn world_pos(uv : vec2<f32>, z : f32) -> vec3<f32> {
  let ndc = vec3<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z);
  let p = camera.inv_view_proj * vec4<f32>(ndc, 1.0);
  return p.xyz / p.w;
}

// Clamp a tap UV into the frame: the bound sampler repeats, and a ±1 px tap
// at the border must not pull a wrapped pixel.
fn clamp_uv(uv : vec2<f32>) -> vec2<f32> {
  return clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
}

// Project one march point: on-screen? in front of the camera? what does the
// depth buffer hold there, and how far is the point?
fn sample_point(p : vec3<f32>) -> MarchSample {
  var out : MarchSample;
  out.valid = false;
  out.solid = false;
  out.uv = vec2<f32>(0.0);
  out.depth = 0.0;
  out.dist = 0.0;
  let pv = camera.view * vec4<f32>(p, 1.0);
  // Behind (or on) the camera plane: the projection flips and lies.
  if (pv.z >= -params.near) {
    return out;
  }
  let clip = camera.view_proj * vec4<f32>(p, 1.0);
  if (clip.w <= 0.0) {
    return out;
  }
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, (1.0 - ndc.y) * 0.5);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
    return out;
  }
  let dims = vec2<f32>(textureDimensions(depth_tex));
  let coord = vec2<i32>(clamp(uv * dims, vec2<f32>(0.0), dims - vec2<f32>(1.0)));
  let zs = textureLoad(depth_tex, coord, 0);
  out.valid = true;
  out.solid = zs < 1.0;
  out.uv = uv;
  out.depth = linearize(zs);
  out.dist = -pv.z;
  return out;
}

@fragment
fn fs_ssr(input : VertexOutput) -> @location(0) vec4<f32> {
  let scene = textureSample(scene_tex, linear_sampler, input.uv);
  let dims = vec2<f32>(textureDimensions(depth_tex));
  let coord = vec2<i32>(clamp(input.uv * dims, vec2<f32>(0.0), dims - vec2<f32>(1.0)));
  let zc = textureLoad(depth_tex, coord, 0);
  // The world position and its screen-space derivatives are taken in uniform
  // control flow — above every per-pixel branch — because dpdx/dpdy are
  // undefined once a 2x2 quad's helper lanes straddle a branch (here, the
  // sky/geometry boundary): read there they returned garbage on Metal and
  // made the reflection nondeterministic. Sky pixels reconstruct a far-plane
  // position and discard it with the early return below.
  let pw = world_pos(input.uv, zc);
  let dpx = dpdx(pw);
  let dpy = dpdy(pw);
  // Sky / cleared depth: nothing to reflect off.
  if (zc >= 1.0) {
    return scene;
  }
  // Intensity 0 is a pass-through: the knob must not lie about its effect.
  if (params.intensity <= 0.0) {
    return scene;
  }

  let dc = linearize(zc);
  // Normal from the screen-space depth derivatives; the camera flip is done
  // against the camera position (the reconstruction is world-space).
  var n = normalize(cross(dpx, dpy));
  if (dot(n, camera.camera_pos - pw) < 0.0) {
    n = -n;
  }
  // Incident ray (camera → surface) reflected off the normal.
  let v = normalize(pw - camera.camera_pos);
  let r = reflect(v, n);

  // Surface-adjacent rejection thickness, scaled by distance like SSAO's bias.
  let thickness = max(0.05, dc * 0.01);
  let steps = max(1, i32(params.steps));
  let step = MAX_DISTANCE / f32(steps);

  // Linear march; the bisection brackets [0, t] — the surface itself is in
  // front, the crossing step behind.
  var found = false;
  var hit_uv = vec2<f32>(0.0);
  for (var i = 1; i <= steps; i = i + 1) {
    let t = step * f32(i);
    let s = sample_point(pw + r * t);
    if (!s.valid) {
      // Left the screen or passed behind the camera: the ray is gone.
      break;
    }
    if (!s.solid) {
      // Sky at this UV: nothing to hit yet.
      continue;
    }
    if (s.dist > s.depth + thickness) {
      // Behind the stored surface: a crossing between 0 and t. A gap wider
      // than two steps means the ray tunneled through geometry thinner than
      // a step — reject rather than refine.
      if (s.dist - s.depth > step * 2.0) {
        break;
      }
      var lo = 0.0;
      var hi = t;
      for (var k = 0; k < REFINE_STEPS; k = k + 1) {
        let mid = 0.5 * (lo + hi);
        let m = sample_point(pw + r * mid);
        if (!m.valid || !m.solid || m.dist <= m.depth + thickness) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      let f = sample_point(pw + r * (0.5 * (lo + hi)));
      // Accept only a hit that agrees with the depth buffer (the depth-delta
      // rejection): a refined point still far from the stored surface is a
      // discontinuity the march jumped over.
      if (f.valid && f.solid && abs(f.dist - f.depth) <= thickness * 4.0) {
        found = true;
        hit_uv = f.uv;
      }
      break;
    }
  }
  if (!found) {
    return scene;
  }

  // Cross blur of the reflected colour: centre + four ±1 px taps, averaged.
  // Taps are clamped into the frame (the bound sampler repeats).
  let px = vec2<f32>(1.0) / dims;
  var refl = textureSample(scene_tex, linear_sampler, clamp_uv(hit_uv)).rgb;
  refl = refl + textureSample(scene_tex, linear_sampler, clamp_uv(hit_uv + vec2<f32>(px.x, 0.0))).rgb;
  refl = refl + textureSample(scene_tex, linear_sampler, clamp_uv(hit_uv - vec2<f32>(px.x, 0.0))).rgb;
  refl = refl + textureSample(scene_tex, linear_sampler, clamp_uv(hit_uv + vec2<f32>(0.0, px.y))).rgb;
  refl = refl + textureSample(scene_tex, linear_sampler, clamp_uv(hit_uv - vec2<f32>(0.0, px.y))).rgb;
  refl = refl / 5.0;

  // Fresnel-ish weight times the screen-edge fade; roughness is folded into
  // the intensity (no G-buffer to read it from — see the header).
  let cos_t = clamp(dot(-v, n), 0.0, 1.0);
  let fresnel = F0 + (1.0 - F0) * pow(1.0 - cos_t, 5.0);
  let edge = min(
    min(input.uv.x, 1.0 - input.uv.x) * dims.x,
    min(input.uv.y, 1.0 - input.uv.y) * dims.y,
  );
  let fade = clamp(edge / EDGE_FADE_PX, 0.0, 1.0);
  let weight = params.intensity * fresnel * fade;
  return vec4<f32>(scene.rgb + refl * weight, scene.a);
}
