// GPU ray-tracing probe (`render::gpu_rt`): one ray-generation invocation per
// sample point, tracing the same shadow and reflection rays the CPU reference
// (`render::rt::RtStructures::evaluate`) traces against the same
// acceleration structures, and writing one hit word per sample into a storage
// buffer the renderer reads back as evidence.
//
// Evidence only — the frame's pixels always come from the raster forward
// pass, so arming this path never changes a frame. The probe runs only where
// the device exposes `EXPERIMENTAL_RAY_TRACING_PIPELINES` (wgpu 31: Vulkan);
// elsewhere the renderer keeps the CPU `render::rt` path (degrade chain).
//
// The ray descriptors mirror the CPU reference exactly: unit directions,
// `tmin = 0`, and the CPU's own `tmax` values (shadow: the sun distance minus
// its 1e-3 self-hit slack; reflection: `render::rt::REFLECTION_MAX_T`), so a
// hit on one path is a hit on the other up to traversal precision. No culling
// flags: both paths treat triangles as two-sided.
//
// `render::gpu_rt::GpuRtSample` mirrors `RtSample`'s storage layout exactly
// (pinned by `gpu_rt_sample_layout_matches_the_shader`): `vec4` fields keep
// the 16-byte alignment obvious, the `w` component unused.

enable wgpu_ray_tracing_pipeline;

struct RtSample {
  shadow_active : u32,
  shadow_origin : vec4<f32>,
  shadow_dir : vec4<f32>,
  shadow_tmax : f32,
  reflect_active : u32,
  reflect_origin : vec4<f32>,
  reflect_dir : vec4<f32>,
  reflect_tmax : f32,
};

// The payload the closest-hit stage records into and the miss stage leaves
// untouched: 1 once a ray hit anything, 0 for a miss.
struct HitPayload {
  hit : u32,
};

var<ray_payload> payload : HitPayload;
// The hit/miss stages' incoming payload (naga requires every closest-hit and
// miss entry point to pair one); the closest-hit stage records the hit in the
// ray's payload, which the ray-generation stage reads after `traceRay`
// returns.
var<incoming_ray_payload> incoming : HitPayload;

@group(0) @binding(0) var<storage, read> samples : array<RtSample>;
@group(0) @binding(1) var<storage, read_write> results : array<u32>;
@group(0) @binding(2) var tlas : acceleration_structure;

@closest_hit
@incoming_payload(incoming)
fn rt_closest_hit() {
  // The hit stage records into the incoming payload, which propagates back to
  // the tracing ray's payload: naga 31's ray-tracing-pipeline model has the
  // hit/miss stages write `incoming_ray_payload` and the ray-generation stage
  // read `ray_payload` after `traceRay` returns (verified on Vulkan adapter's Vulkan
  // adapter — writing `ray_payload` from the hit stage does not propagate).
  incoming.hit = 1u;
}

@miss
@incoming_payload(incoming)
fn rt_miss() {
  // A miss leaves the payload at 0.
}

// One invocation per sample: trace the sample's shadow ray, then its
// reflection ray, and write the two hit bits into `results`. A ray the CPU
// reference skips (degenerate sun or eye) is uploaded inactive and traced
// nowhere, so both paths agree ray for ray.
@ray_generation
fn rt_main(@builtin(ray_invocation_id) id : vec3<u32>) {
  let i = id.x;
  if (i >= arrayLength(&samples)) {
    return;
  }
  let s = samples[i];
  var out : u32 = 0u;
  if (s.shadow_active != 0u) {
    payload.hit = 0u;
    // naga 31 constructs the predeclared RayDesc with positional arguments:
    // flags, cull_mask, tmin, tmax, origin, dir.
    traceRay(tlas, RayDesc(0u, 0xffffffffu, 0.0, s.shadow_tmax, s.shadow_origin.xyz, s.shadow_dir.xyz), &payload);
    if (payload.hit != 0u) {
      out = out | 1u;
    }
  }
  if (s.reflect_active != 0u) {
    payload.hit = 0u;
    traceRay(tlas, RayDesc(0u, 0xffffffffu, 0.0, s.reflect_tmax, s.reflect_origin.xyz, s.reflect_dir.xyz), &payload);
    if (payload.hit != 0u) {
      out = out | 2u;
    }
  }
  results[i] = out;
}
