# Deferred and incomplete work

Status of everything the 2026-12-11 deep review (`review-2026-12-11-deep.md`)
raised that is **not finished**, written down so no lane is lost and no future
session re-derives it. As of 2026-12-12, branch `perf/frame-assembly`.

The rule this repo holds itself to: nothing ships half-broken against the
quality bar — every lane below needs a real test, a pixel-or-statistics
argument, `./verify.sh` 18/18, and honest `Feature` reporting in the same
turn. A lane that cannot meet that is documented here, not faked.

---

## Shipped in this campaign (context)

Merged to `main` (`989b295`), the review fixes: batches 1–7 (settings doctest,
clock double-advance, scheduler threads, light-count clamp, meshlet/cluster
fixes, honest `Commands` docs, tonemap wiring, dead sky/IBL removal, licences,
toolchain pin, coverage gates to 95%+, editor undo/readback/File-menu fixes,
`SceneGraph::parent` cycle guard).

On `perf/frame-assembly` (6 commits ahead of main, not merged, not pushed):

| Commit | What |
| --- | --- |
| `8cbb165` | watcher test waits for the two file keys (flake root cause) |
| `4771f9f` | one encoder/submit per frame; one shader module per file (13 → 4); shared post pipeline layout |
| `fbdf816` | serialized pipeline cache (`with_pipeline_cache`, `pipeline_cache_data()`), feature-gated per adapter |
| `b0cd403` | `verify.sh` wipes `target/llvm-cov-target` (stale instrumented state caused false coverage failures) |
| `df6bd0e` | frame assembly: overlay pipeline → shared module + cache; sky+scene merged into one pass; depth store → discard |
| `396cd3a` | **FXAA** — console-quality family resolve; `Feature::Fxaa` implemented |
| `c386161` | **DoF** — single-sample depth pre-pass + depth-aware gather blur; `Feature::Dof` implemented |

---

## Remaining GPU lanes

Each is a full feature lane, not a leftover tweak. Ordered by what unblocks
the most.

### 1. SSAO — ready to start

**The depth architecture now exists** (`c386161`): `depth_resolve_texture` is
single-sample, written by the fragment-less pre-pass, and sampleable.

SHIPPED 2026-12-12 (`908bd06`, view-space fix `P4b`): `ssao.wgsl` — 16-tap
golden-angle kernel over a PCG32 noise tile, world-space reconstruction
flipped toward `camera_pos`, occlusion multiplied into a full-res texture the
post chain reads (decision (a)); `ssao_*` knobs wired; `Feature::Ssao`
implemented. Remaining SSAO work: temporal accumulation / blur once TAA
lands, and the shared depth-decode fix in `dof.wgsl`/`ssr.wgsl` (see below).

**One decision to make first:** where the occlusion multiply happens. The post
layout has no free binding for a third texture input, so the options are (a) a
pass that reads scene+depth and writes `scene*occlusion` to a new full-res
texture the post chain then reads (bloom would react to the darkened image —
defensible, and mirrors how DoF slots in), or (b) widen the post layout for a
composite-time multiply. (a) is the smaller change. Rough size: 250–300 lines
+ tests.

### 2. SSR — needs SSAO's groundwork first

Ray-march against the depth buffer, with a history/blur pass for stability
and screen-space edge handling. Reuses the same depth texture. Harder than
SSAO (ray marching, reflection fading, occlusion rejection). Rough size:
350+ lines. `Feature::Ssr` exists; `PostSettings` has no SSR knobs yet — they
would be added.

### 3. TAA — SHIPPED (velocity-buffer decision recorded)

SHIPPED 2026-12-13: the **velocity pass** decision (the Lead's recorded
choice — clamping alone ghosts the demo's moving particles/banners badly).
The scene pass writes a velocity buffer (screen-space motion vectors,
`Rg16Float`, MSAA-resolved): each draw carries a CPU-computed translation
delta (world units/s + dt) through a dynamic-offset uniform, and the fragment
reprojects current and previous world positions through the current and
previous (jittered) view-projections — so motion vectors carry camera motion
and per-draw translation alike. Vertex-level animation (water, animals,
skinning) contributes draw-delta velocity only; there are no per-vertex
previous positions. The resolve (`shaders/taa.wgsl`) reprojects history,
clamps it to the current frame's 3×3 per-channel neighbourhood, and
accumulates with a `1/min(frame, 8)` ramp; it runs after the DoF/SSAO/SSR
flips and before the bloom bright extract. Jitter is the existing
splitmix64 `taa_jitter_offset` sequence applied to `view_proj` in NDC before
any consumer (shadow fit, inverse, velocity reprojection all see it).
`Feature::Taa` implemented; `taa_enabled`/`taa_jitter` wired. **Every pixel
baseline changed** — statistics/non-black checks only from here.

### 4. Compute foundation → the GPU quadfecta

**Compute landed 2026-12-12/13**: `render/compute.rs` + `shaders/particles.wgsl`
(P7a, `49ceec6`) established the pattern (storage buffers, workgroup sizing,
dispatch, readback) and shipped **GPU particles** proven ≡ the CPU reference;
`shaders/skin.wgsl` + `anim.rs::GpuSkin` (P7c) shipped **GPU skinning** proven
≡ the CPU `skin()` oracle (skeleton + per-vertex weights already existed —
the "no joint representation" note below was wrong); `shaders/cull.wgsl` +
`cull.rs::GpuCull` shipped **GPU culling** — the frame's draws culled against
the camera frustum into per-draw indirect records, index-set-equal to the CPU
frustum test and pixel-identical to direct draws (frame knob off by default;
per-draw granularity, shadow draws not culled; fixed-slot records, with the
compaction follow-up shipped 2026-12-14 — a visible-only list (prefix-summed,
slot-keyed consumption) behind `Features::MULTI_DRAW_INDIRECT_COUNT`, degrading
to fixed-slot where the adapter lacks it — the rationale is in the module
doc). Remaining:

- ~~**GPU culling, occlusion half**~~ **SHIPPED** (2026-12-14): depth-based
  occlusion — a second compute entry (`occlude` in `shaders/cull.wgsl`) tests
  each draw's world-AABB screen footprint against THIS frame's depth resolve
  (the depth pre-pass the knob forces, same encoder — no latency, no camera
  staleness), conservative by construction (every doubt keeps the draw); the
  frustum entry ANDs the flags, so fully-hidden draws never reach the
  indirect list. Hardware queries rejected after reading the vendored wgpu 31
  source (pass-scoped "any fragment" semantics + resolve latency — the API is
  cited in `cull.rs`'s module doc). `Renderer::cull_occlusion_enabled`
  (default off) + `culled_by_occlusion` evidence; caps-relative degrade to
  frustum-only. `tests/coverage_cull.rs` holds the conservatism (GPU-visible
  ⊇ the CPU `meshlet::cull_clusters` set on two scenes; the occlusion-on
  frame byte-identical to frustum-only). The CPU `meshlet::cull_clusters`
  stays the per-cluster reference.

Clustered lighting shipped above: `lightgrid::GpuLightGrid` builds the
per-cluster light lists in a compute pass (proven index-set-equal to the CPU
`cluster::ClusterGrid` reference) and the scene shader's flag-gated path
replaces the 16-light forward loop, un-clamped beyond it.

Each is a few hundred lines after the foundation. The foundation itself is
shared infrastructure — do it once, deliberately.

### 5. RT / mesh-shader paths — RT, mesh draws and the GPU RT pipeline shipped renderer-side

**VERIFIED 2026-12-14 (Vulkan adapter, test environment):** RTX 5090 + NVIDIA 620.73.04 +
Vulkan → the wgpu 31 adapter exposes `ray_tracing_pipelines=true`,
`ray_query=true` and `mesh_shaders=true`, and the `raytracing` example runs
its ray-traced path end-to-end there. The renderer-side integration shipped
the same turn: `render::rt` builds the frame's acceleration structures from
the draws' meshes (CPU-side BLAS/TLAS, cached per geometry) and evaluates
ray-traced shadow occlusion and reflection hits against them — the example's
path, generalised — behind `Renderer::rt_enabled` (off by default, so frames
stay byte-identical) and the gate; `Feature::RayTracing` and
`Feature::RayQuery` flipped to implemented with the gate lists moving the
same turn. The report is evidence/stats — the pixels always come from the
raster forward pass; a CPU-only adapter reports the features inactive and
resolves the SSR fallback. Note: the Metal adapter (Apple M1 Max,
wgpu 31) answers `ray_query=true` and `mesh_shaders=true` (with
`ray_tracing_pipelines=false`), so the gate reports RayTracing/RayQuery
**active** here and the CPU-side path runs on Metal too — the earlier
"Metal is raster-fallback-only" assumption does not hold on the test environment.

**Mesh-shader draws SHIPPED 2026-12-14 (the mesh-shader card).** The P8
note below was wrong — wgpu 31.0.1 **does** expose a mesh-shading pipeline
API: `Device::create_mesh_pipeline(&MeshPipelineDescriptor)`
(wgpu-31.0.1/src/api/device.rs:289), `RenderPass::draw_mesh_tasks*`
(render_pass.rs:277+) and `Features::EXPERIMENTAL_MESH_SHADER`
(wgpu-types features.rs:1026) — and the renderer now integrates it:
`render::meshpass` + `shaders/mesh.wgsl` draw the scene pass through a task
stage (one task per draw) and a mesh stage (vertex math duplicated
expression-for-expression from `scene.wgsl`'s `vs_main`) with the scene's
fragment math duplicated verbatim (no WGSL imports in this repo). The
equivalence is pinned at tolerance 0 on the Metal adapter
(`tests/coverage_mesh.rs::mesh_draws_pixel_identical_to_raster` — evidence:
2 draws routed as 2 task workgroups, pixel-identical to raster).
`Feature::MeshShaders` flipped to implemented with the gate lists moving the
same turn; the path is behind `Renderer::mesh_enabled` (off by default) and
degrades to the untouched raster path where the adapter lacks the feature
(lavapipe CI). Findings from the vendored source: wgpu-core stores
`required_limits` as the device limits and `Limits::default()` zeroes the
mesh/task fields, so the backend requests the adapter's own mesh limits
where the feature is negotiated; experimental features need the
`DeviceDescriptor::experimental_features` token; a dynamic-offset storage
binding binds a window, not the whole buffer; and TASK/MESH visibility on a
layout requires the mesh feature, so the raster layouts stay untouched and
the mesh stage's camera/light reads ride a task/mesh-visible group. MSAA:
the mesh pipeline runs the scene pass's 4x target directly (verified on
Metal). Scope: shadow pass, depth pre-pass and sky stay raster; wind
draws, cull-knob frames and over-limit instanced entries fall back to
raster per draw.

**Software-rasterizer guard for mesh shaders, 2026-12-14 (ledger MSH-2).**
CI's lavapipe runner *advertises* the mesh-shader feature, so the mesh path
engaged there and lavapipe's LLVM codegen aborted building the pipeline
(`LLVM ERROR: Cannot emit physreg copy instruction`, SIGABRT in
`coverage_mesh`, CI run 49291790666). Fix per the degrade rule:
`Capabilities.software_rasterizer` (detected from the adapter name by the
shared pure fn `render::backend::software_rasterizer` — llvmpipe/lavapipe/
swiftshader) folds into `mesh_shaded()`, `MeshPass::new` declines on a
software adapter, and the `coverage_mesh` rendering tests skip with a log
there (the equivalence test still runs and asserts engagement on Metal).
Not reproducible on Linux CI: its in-job mesa 25.0.7 lavapipe runs
the mesh path pixel-identically (measured, evidence line); the abort is
specific to the CI runner's lavapipe build. **Upstream bug worth
reporting:** lavapipe's LLVM should not abort on a valid mesh-shader
pipeline.

**GPU RT pipeline SHIPPED 2026-12-14 (the GPU-RT card).** The wgpu GPU
ray-tracing pipeline is now integrated: `render::gpu_rt` + `shaders/rt.wgsl`
build wgpu acceleration structures from the frame's meshes
(`Device::create_blas`/`create_tlas`, `EXPERIMENTAL_RAY_QUERY`) and trace the
CPU path's own sample points through a ray-tracing pipeline
(`Device::create_ray_tracing_pipeline` + `begin_ray_tracing_pass` +
`trace_rays`, `EXPERIMENTAL_RAY_TRACING_PIPELINES`), reading the hit counts
back as evidence. The rays are shared with the CPU evaluation through
`render::rt::probe_rays`, so where both paths exist the counts agree —
verified on Vulkan adapter's Vulkan adapter (RTX 5090, driver 620.73.04): the probe ran
(`gpu_rt=true` evidence line) and matched the CPU counts exactly on the
stacked-box scene (shadowed 1, reflections 2 on both; `tests/coverage_rt.rs::
cpu_gpu_count_agreement`). Degrade chain: GPU RT → CPU `render::rt` → raster,
each byte-identity-controlled where it applies (flag-off frames cmp-identical
to the pre-change baselines; the Metal adapter — no pipelines — keeps the CPU
path). Findings from the vendored source: naga 31's WGSL front end does
support ray-tracing-pipeline stages (`@ray_generation`/`@closest_hit`/`@miss`,
`traceRay`, the predeclared `RayDesc` constructed with positional arguments —
`naga-31.0.1/src/front/wgsl/lower/mod.rs:3970`), contradicting the extension
doc's "naga only supports ray queries" note; the hit/miss stages must write
the **incoming** payload (`var<incoming_ray_payload>` + `@incoming_payload`,
`parse/mod.rs:2168`) — writing the `ray_payload` global from the closest-hit
stage does not propagate to the ray-generation stage (verified empirically on
Vulkan adapter); `Limits::default()` zeroes the ray/BLAS/TLAS limits, so the backend
requests the adapter's own where the feature is negotiated; BLAS triangle
geometry needs `BufferUsages::BLAS_INPUT` on the vertex/index buffers and
`VertexFormat::Float32x3` at the mesh stride. Mesh-shader draws are no longer
in this lane — shipped above.

**VERIFIED 2026-12-13 (P8, in the vendored wgpu 31.0.1 source):** RT is
`EXPERIMENTAL_RAY_TRACING_PIPELINES` (wgpu-types features.rs:688) with the
backend path in wgpu-hal's **Vulkan** adapter/device (`VK_KHR_ray_tracing_
pipeline`); the Metal backend imports `MTLAccelerationStructure` but the
feature is experimental and off on this device — the `raytracing` example's
`raster-fallback` evidence is the proof. ~~**Mesh shaders do not exist in
wgpu 31 at all** (no `mesh_shader`/`task_shader` surface anywhere in
wgpu-types or wgpu-hal).~~ **(Superseded 2026-12-14: the mesh-shader API
exists in wgpu 31.0.1 — see the check above; the P8 sweep missed
wgpu-core's `create_mesh_pipeline` surface.)** Verdict at the time: both
stay upstream-blocked here; the gate keeps RayTracing/RayQuery/MeshShaders
unimplemented and honest. Re-verify on a Vulkan driver (Linux/Windows)
before ever flipping them.

---

## The seam story (proper wiring)

`render::passes::RenderPass`, `physics::backend::PhysicsBackend` and
`audio::backend::AudioBackend` are stored but the frame path does not consult
them (`docs/architecture.md` marks each seam's status; the CHANGELOG records
it). The review's recommendation #6 was "wire it or remove it."

**WIRED 2026-12-14 (SR1):** `PassContext.render` + `run_passes_at_stage` run
registered passes at six stage boundaries; physics dispatches at
`Engine::simulate`'s sole call site; audio via `Engine::play_sfx`/`mute`;
plugin_demo's pass runs in the frame path.

**SR2 (2026-12-14):** the residual query divergence is closed — `Engine`
gains dispatching accessors (`body_count`, `collider_count`, `body_position`,
`body_rotation`, `add_box`, `add_body`, `add_sphere`, `set_kinematic`; a
backend that cannot answer degrades and logs once) and the demo's physics
uses route through them, so a set backend sees the demo's queries, not just
the steps. Remaining direct `engine.physics` uses are built-in-only
internals: `RapierWorld::bind` (feeds the built-in step's transform sync;
inert under a set backend), the fps/walk `PlayerController` +
terrain-collider builders (rapier-shaped API, example-internal), and the
editor — which has no `.physics` uses at all (the earlier residual line
named it wrongly).

**SHIPPED 2026-12-14 (trait-object refactor):** the engine's `physics` and
`audio` fields *became* the trait objects (`physics: Box<dyn PhysicsBackend>`,
`audio: Box<dyn AudioBackend>`), constructed as `RapierWorld` / the built-in
mixer (or `NullAudio` offscreen) by default. `set_physics_backend` /
`set_audio_backend` replace the field directly. The SR1/SR2 call-site branches
collapsed into plain trait-object calls. `PhysicsBackend` gained a `bind`
method (default no-op) for the built-in world's ECS sync; `RapierWorld` and
`Mixer` now implement their respective traits. Example-internal utilities that
need concrete `RapierWorld` access (terrain collider builders, player
controllers) use `Engine::physics_as_rapier()` to downcast. The seam is now
honest: a set backend owns all physics/audio calls, with no divergence between
the backend's state and a separate concrete world's state.

---

## Upstream-blocked (nothing to finish locally)

- **egui wgpu-31 migration** — emilk/egui#9018, still open/unreviewed as of
  2026-12-05. Until it lands, the editor carries the dual-wgpu-tree situation;
  watch the issue, do not fork.
- **`gltf` 1.4.1 is dormant.** Escape hatches (`myth-gltf`, `easy-gltf`) are
  isolated in `scene/gltf.rs`; switching is a contained change when one proves
  itself, not now.

---

## Decisions on record (closed — do not reopen)

- **The shadow ceiling is accepted (`SHADOW-CEILING`, 2026-12-15).** Shadows
  ship as one directional map fitted to the app's `shadow_draws` (2048²,
  1024² Low), 4-tap PCF, front-face culling; there are no cascades and point
  lights cast no shadows. Cascades would mean multiple maps + per-cascade
  matrices + a fit policy and extra passes; point-light shadows would mean a
  cubemap per light against a 16-light forward loop. Both are real features
  with real cost and no current consumer asking for them, so the documented
  ceiling stands and `video.shadows` can disable shadows instead. Reopen only
  with a concrete scene/requirement.

- **Resolve-target load ops: N/A.** wgpu 31's `RenderPassColorAttachment` has
  a single `ops` for view+resolve, and the API documents the resolve target as
  "always written regardless of how `Self::ops` is configured." There is no
  separate resolve load op to change (verified in `wgpu-31.0.1`).
- **MSAA depth store → `Discard`.** Nothing read it; the pre-pass
  (`depth_resolve_texture`) is the depth consumers use instead.
- **DoF runs before bloom extract** — the principled optical order. Consequence,
  measured: blurred highlights spread and feed slightly more bloom, +0.3…+0.5
  /255 mean byte shift on the demo presets. Accepted, documented, baselines
  refreshed.
- **`PostChain` stays a description.** The renderer runs its own fixed
  sequence (DoF → SSAO → SSR → TAA → bright → blur×N → composite → FXAA);
  `PostChain` is not
  consumed. `post.rs` module docs say so plainly.
- **FXAA is the console-quality family** (5-tap, adaptive weights), not the
  full FXAA 3.11 quality path (13-tap direction search + subpixel blending).
  Documented as such in `post.wgsl`.
- **Pipeline cache is feature-gated and degradable.** Creating a cache without
  `Features::PIPELINE_CACHE` is a validation error (proven loudly on every GPU
  test), so the backend requests it per-adapter and `Renderer.pipeline_cache`
  is `Option`. The overlay pipeline is routed through the cache; its separate
  lifecycle is recorded as a follow-up, not a defect.

---

## Recommended order

1. **Compute foundation → particles → skinning → culling → clustered lighting — all shipped.**
2. **RT / mesh shaders** — renderer-side RT, mesh-shader draws and the wgpu
   GPU RT pipeline all shipped 2026-12-14 (§5).
3. **Seam refactor** — anywhere; mechanical.

(SSAO, SSR and TAA have all shipped — see the lanes above.)

## How a lane is picked up here

- Test-first where the behavior is logic; every changed behavior gets a test,
  every bug fix a regression test that fails before and passes after.
- Pixel discipline: byte-diff against `/tmp/baseline` where the change should
  be invisible; statistics (mean byte value) + non-black + demo tests where it
  should not be. Baselines are session-local — regenerate them, never commit
  them.
- `./verify.sh` 18/18 (rusty ≥ 95% coverage, editor ≥ 95%), fmt, clippy
  `-D warnings`.
- `Feature::implemented()` reports the truth the same turn; the gate test's
  implemented/unimplemented lists move with it.
- Docs ship in the same turn: `lib.rs`, README table, `post.rs`/`architecture.md`
  as touched, demo module doc, CHANGELOG, and this file's status updated.

---

## 2026-12-15 campaign — plan-2026-12-14 lanes closed / open

Closed on `main` (each lane: full `./verify.sh` 21/21 at the tree, Lead
re-run, docs same turn; details in the CHANGELOG and plan §F):

- B1 `Draw::model` in the raster path (`7b332ba`) — editor node transforms
  render; examples with baked world-space meshes pass identity.
- B5+B8 input (`14f6f4f`) — text input, gamepad held-state API (no dependency;
  winit has no gamepad API), touch state machine in `rusty::input::touch`.
- A1+B9 text layout + minimal UI (`5e79f5a`) — `render::text_layout`,
  `Overlay::text_block`/`text_wrapped`, `render::ui` (Rect/Ui/button/toggle/
  slider); demo menu wrapped footer.
- B3 physics events (`a2e1451`) — `CollisionEvent`, `drain_collision_events`,
  `add_sensor` on the physics seam; rapier `ActiveEvents` + channel collector.
- B4 audio (`a42b317`) — WAV decode (no dependency), `load_file_sound`,
  `Engine::play_sound`, `AudioBackend::play_clip`, walk jump/land sounds,
  demo master-volume wiring.
- A5a settings (`e9ee36a`) — versioned RON settings files + demo `--settings`.
- B6a transparency (`3ff3ac8`) — back-to-front sorted transparent pass, no
  depth write, skipped by the depth pre-pass; cull/mesh/wind/instanced
  degradations documented.
- A10+B10 engine profiler + window policy (`6f1e1f8`) — `Engine.profiler`,
  `set_vsync`/`set_fullscreen`/`set_cursor_captured`/`apply_video_settings`;
  `video.msaa` was registry-only at the time (later applied at startup by
  VID-SHADOW-MSAA; 1/2/4, 2x capability-gated, 8x falls back to 4).
- B7 terrain collider helper (round 4) — `Heightfield::collider_strips`/
  `collider_trimesh`, `RapierWorld::add_trimesh`, `Shape::Trimesh` in
  `add_static`, `Engine::add_trimesh`; demo FPS terrain builds from the exact
  rendered mesh.
- A5b ECS world snapshot (round 4) — `World::to_ron`/`from_ron`/
  `from_ron_with`, `register_component`, `component_names`; versioned RON
  with canonical entity order, component data and parent links, custom
  components; strict validation (versions, unknown/unparsable components,
  parent indices, duplicates). Not the scene graph or physics state.
- A9/A4 recipes (round 4) — `docs/recipes.md` (gameplay loop through the
  schedule/input/physics-events/audio/UI/save seams; dynamic-mesh recipe) and
  `crates/rusty/tests/coverage_recipes.rs` proving both end-to-end.
- A3 async texture decode queue (round 5) — `AssetServer::load_file_texture_async`/
  `load_file_image_async` (placeholder slot + worker decode), `is_async_pending`,
  `poll_async`, `wait_async(handle, timeout)`, `async_error`; canonical cache
  spans pending/ready/failed; `texture::placeholder()`; next-frame upload proof
  in `coverage_asset_async`. Mesh/sound decode stay synchronous.
- B6b material library wiring (round 5) — `MaterialDef::to_material` maps a RON
  def to a runtime `Material` (`TexId::Flat` base + tint, absolute emissive
  RGB, UV transform on plain/override branches, `AlphaMode::Blend` ⇒
  transparent pass, `Mask` uses the shader's fixed 0.02 cutout, texture
  overrides resolved by asset name); `MaterialLibrary::load`/`save`;
  `Engine::add_material_def`/`add_material_library`; `MaterialUniform` grew
  64→96 B (default identity verified byte-identical).
- A6 shadow truth (round 5) — dead cascade code deleted (`render/shadow.rs`,
  `camera::Cascades`, `camera::cascade_light_view_proj`, their tests); demo
  overlay cascade bands removed; the live ceiling is one fitted 2048² ortho
  map (1024² Low preset), PCF, front-face culling, app-provided
  `shadow_draws`, no cascades, no distance fade, no point-light shadows.
- B2 compute-only gate (round 5) — `Feature::compute_only()` true for
  GpuParticles/GpuSkinning; `implemented()` there means compute pass + CPU
  readback proven against the CPU oracle, not a renderer draw path; README /
  lib docs updated; `active()`/`implemented()` values unchanged. **Superseded
  by B2-skin-a/b and B2-part-a**: both GPU compute features now have frame
  paths and the `compute_only()` predicate was removed.
- A11 platform entry (round 5) — `rusty::platform::{run_native, run_android,
  AndroidApp}`; walk + demo windowed entry migrate; `android_main` stays in
  the app cdylib; target-gated winit `android-native-activity` in `rusty`;
  proven on the Android test device (APK installs/launches, logcat `walk: t=… grounded=true`,
  screenshot). The device run exposed and fixed a B1 regression: `MESH`
  stage visibility on the velocity/params layout panicked renderer creation on
  non-mesh adapters; visibility now gated on the device feature
  (`velocity_layout_visibility`).
- A2 custom shader seam (round 6) — `render::custom_shader::PRELUDE` (WGSL
  contract + `std_vertex`/`motion_vector`), `Renderer::register_custom_shader`
  (validation error scope, replace-by-name) + `custom_shader_handle`,
  `Material::custom_shader`, opaque-phase custom pipeline routing with the
  standard bind groups; unknown handles forward to the scene pipeline; custom
  frames bypass the cull's indirect records; the mesh path is unsupported for
  custom materials (use `std_vertex` — or `std_vertex_wind` for the opt-in
  sway — so depth/SSAO/shadow stay aligned); instancing works through the
  instanced queue (A2-instancing); lighting comes
  from the shared `shade_lit` helper (A2-lighting); wind from
  `wind_displace`/`std_vertex_wind` (A2-wind); textures from
  `PRELUDE_TEXTURED`'s group-1 bindings + `material_uv`/`material_albedo`/
  `material_normal` (A2-textures; splat layers exposed by A2-exclusions
  2026-12-16); `docs/recipes.md`
  Recipe 4; plugin_demo
  renders `tint_stripes` (intentional plugin_demo.bmp change).
- B2-skin-c walk + animation — both examples choose the GPU skinning draw
  path when `engine.caps.compute` (bind-local rest vertices, weights from the
  bind data, `set_bones(&posed)` + `skin()` per frame, `add_skinned_mesh` with
  inflated bind bounds), CPU `skin()` + dynamic mesh as the fallback; walk
  animals draw at `Draw.model` (shared world-matrix helper) and remain out of
  `shadow_draws`; evidence `skinning=gpu|cpu` + `caps compute=`; walk.bmp
  byte-identical, animation.bmp 25 px shadow-edge delta (real bounds enter the
  shadow fit + FMA drift), other 12 BMPs identical.
- VID-POST-ROWS — the seven never-applied post rows removed from
  `VideoGroup`/the Video page (now exactly Fullscreen, Vertical sync, MSAA
  startup-only, Shadows); old settings keys load-and-drop and `get`/`set`
  refuse them; post chain app-driven (demo profiles + `--quality`,
  `Renderer::set_quality`/post fields).
- VID-SHADOW-MSAA — `Renderer::shadows_enabled` (default true) with a
  `shadows_on` camera-uniform flag (WGSL `pad3` renamed; block stays 336 B),
  `shadow_attenuation` early-out and a skipped shadow pass when off; custom
  `shade_lit` and the mesh-path shader inherit the flag. `Gpu::new_with_msaa`/
  `Engine::new_with_msaa` make MSAA configurable 1/2/4 at engine creation
  (2x only where `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` and the formats
  advertise `MULTISAMPLE_X2`, else degrades to 4; 8x never attempted; 1x
  renders directly into the resolve targets). `apply_video_settings` maps
  `video.shadows`; the demo creates its windowed engine from `settings.video().msaa`
  (menu changes take effect next launch) and its evidence prints
  `shadows=ortho(WxH,on|off)`.
- A2-lighting shared lighting chunk — `shaders/scene_lighting.wgsl` (group(0)
  interface + `shadow_attenuation`/`fog_amount`/`screen_uv`/`shade_lit`,
  prepended to scene.wgsl, scene_wind.wgsl and `custom_shader::PRELUDE`);
  `shade_lit(albedo, world, normal, light_uv, roughness, metallic, emission)`
  gives custom shaders IBL/sun/spec/point-light/shadow/fog lighting from one
  source of truth. Exact plain-branch custom reproduction is bit-identical to
  the standard material; the tint+geometric-normal pattern differs only by the
  Flat normal map's TBN (measured max 20/255, mean 1.56). Tests in
  `coverage_custom_shader_lit.rs`.
- PRNG-32 — GPU particle emission RNG is xorshift32 (`u32`, seed
  `0x2545_F491`, `(x>>8)/2^24`; 16 B `EmissionState` with `rng: u32, pad:
  u32`), CPU and WGSL mirrored (golden-sequence + WGSL-mirror pins; no
  `u64`/`i64` in any of the 18 shader sources); `Feature::GpuParticles` is
  `caps.compute` again, `GpuSim::new -> GpuSim`, `gpu_particles_supported`
  removed, `Capabilities::shader_int64` an informational adapter fact
  (`Gpu::new_with_msaa` no longer requests `SHADER_INT64`). Demo
  `particles=gpu` iff compute; BMP deltas: particles.bmp 3538 px, colonnade
  2753, nopost 444, wide/overlay 1508 each; other 8 identical; determinism
  re-checked. Android test device device proof: `particles=gpu` + `skinning=gpu`, no panic,
  11 s evidence + screenshot; ~37 ms/frame vs ~16 ms CPU fallback (perf note).
- DEMO-ANDROID + P-INT64 — the demo APK path (`src/lib.rs` + thin bin,
  `android_main` → `platform::run_android`, `examples/demo/android/` manifest,
  `make_android_apk.sh --app walk|demo`) and the device-surfaced gate fix:
  `Capabilities::shader_int64`, `Feature::GpuParticles` requires
  `compute && shader_int64`, `GpuSim::new -> Option<GpuSim>`
  (`gpu_particles_supported` helper), demo `particles=gpu` iff `compute &&
  int64`, caps evidence gains `int64=`. Android test device device proof (Adreno 640,
  Vulkan): `compute=true int64=false`, `particles=cpu`, `skinning=gpu`,
  `shadows=ortho(2048x2048,on)`, physics/cull/lightgrid/post active,
  ~16 ms/frame, 12 s evidence + screenshot; walk APK unchanged.
- A2-instancing custom shaders on the instanced draw path — the instanced
  queue routes a valid custom handle through the custom pipeline (opaque, or
  `pipeline_transparent` for transparent materials) with `inst.bind_group` and
  `draw_indexed(…, 0..inst.count)`; mesh path bypassed (`instanced_fallback`),
  unknown handles degrade to the scene pipeline, ordinary instanced draws
  untouched. Bit-identical parity with the standard instanced material
  (textured lit custom, 4 transforms: 0 differing bytes; no-instance and
  direct-model controls), transparent custom instanced blends (depth off,
  unsorted), instanced wind combines. Tests in
  `coverage_custom_shader_instancing.rs`.
- A2-textures textured custom shaders — `PRELUDE_TEXTURED` (PRELUDE + group-1
  albedo/normal/sampler/override bindings + `material_uv`/`material_albedo`/
  `material_normal`, override-aware, `material.tint` applied; splat exposed
  by A2-exclusions 2026-12-16);
  a textured lit custom shader matches the standard textured material
  bit-identically (Sand, uv transform, per-material override all 0 differing
  bytes; wrong-uv/flat/plain controls differ); `PRELUDE` bytes unchanged
  (plugin_demo untouched). Tests in `coverage_custom_shader_textures.rs`.
- A2-wind custom shader wind — the sway formula moved into the shared chunk
  (`wind_displace(world, wind)`), `scene_wind.wgsl` calls it (pixel-identical:
  14/14 BMPs), and the prelude gains `std_vertex_wind(inst, input)` so a custom
  material with `Material::wind(...)` set can opt in; a custom shader using it
  reproduces the standard wind material bit-identically (0 differing bytes),
  and `std_vertex` stays wind-free. Tests in `coverage_custom_shader_wind.rs`.
- A2-blend custom shader transparent pass — `register_custom_shader` builds
  `pipeline` + `pipeline_transparent` from one module; custom materials with
  `blend`/alpha join the back-to-front transparent order (depth writes off,
  skipped by the depth pre-pass); unknown handles still forward; tests cover
  two-order blending, SSAO annulus, shared sort with ordinary transparent
  draws, opaque control and invalid-shader errors.
- B2-skin-a GPU skinning draw path (engine) — `GpuSkin` rest/skinned records
  are a shared 64 B layout, output buffer `VERTEX|STORAGE|COPY_SRC`,
  `skinned_vertex_layout`/`SKIN_STRIDE`, `Renderer::add_skinned_mesh` +
  skinned scene/transparent/depth/shadow pipelines, `has_skinned` bypasses
  cull indirect; GPU-vs-CPU rendered output bit-identical in the coverage
  test; degradations (wind/custom/instancing/colour alpha/RT) documented.
- B2-skin-b demo banners — `engine.caps.compute` selects the GPU path (local
  rest vertices + `Draw.model`, inflated `banner_bounds` for the shadow fit,
  CPU dynamic-mesh fallback; evidence `skinning=gpu|cpu`). The shadow fit now
  includes the skinned bounds, shifting five courtyard demo BMPs
  (deterministic, regenerated); B2-skin-c moved walk/animation onto the same
  path (walk.bmp identical; animation.bmp 25 px shadow-edge delta).
- B2-part-a GPU particle draw path (engine) — `particles_draw.wgsl` (17th
  shader) expands particle state into camera-facing `Vertex` quads (60 B × 4
  = 240 B/slot, dead slots degenerate); `GpuSim::expand_quads(&Camera)`,
  `quad_buffer`, `quad_indices`, `max_particles`; `Renderer::add_gpu_mesh`
  draws a GPU-generated mesh through the ordinary pipelines (empty CPU mirror,
  bounds feed cull/shadow fit); expansion matches the CPU reference
  bit-identically in coverage; `Feature::compute_only()` removed.
- B2-part-b demo embers — `engine.caps.compute` selects one `GpuSim` per
  ember column drawn through `expand_quads` + `add_gpu_mesh` (shared ember
  material, settings-derived `ember_bounds`), dust field and the non-compute
  fallback stay CPU bucket meshes, evidence `particles=gpu|cpu`, GPU alive
  readback only on the evidence cadence; ember plumes shifted in the four
  courtyard presets (smooth per-particle colour vs 3 buckets), regenerated.
- A12/B11 release workflow (round 6) — `tools/package_release.sh`,
  `.github/workflows/release.yml` (tag `v*`/dispatch → linux smoke+package and
  macOS build-only archives, upload-artifact, `contents: read`, no
  crates.io/GitHub Release automation), `docs/platforms.md` matrix (Linux +
  macOS released, Android device-tested, Windows unsupported).
- A12b demo asset-root fallback (round 6) — `models::asset_root`/
  `pick_asset_root`: `RUSTY_ASSET_DIR` (existing dir) → exe-adjacent
  `assets/` → cwd `assets/` → compile-time source root; all four demo
  loaders use it; packaged `landscape` smoke-tested from an extracted
  archive, from another cwd, and via the env override.

No plan lanes remain open — all 18 lanes of `docs/plan-2026-12-14.md` are
closed (status table in §F), plus beyond-plan work: A12b (release packaging),
B2-skin-a/b (GPU skinning draw path + demo banners), B2-part-a (GPU particle
draw path engine; expansion bit-identical to the CPU reference), A2-blend
(custom shader transparent pass), A2-lighting (shared lighting chunk +
`shade_lit`), VID-SHADOW-MSAA (live `video.shadows`, startup `video.msaa`),
VID-POST-ROWS (the seven inert post rows removed from the Video page) and
B2-part-b. `compute_only()` was removed — both GPU
compute features now have frame paths; the demo's embers and banners draw
through them on compute-capable devices (CPU fallbacks documented). Optional
future lanes: the first real `v*` tag/publish run of `release.yml` on GitHub
(the dispatch rehearsal is green; cutting the tag and hand-publishing is the
user's call — see `docs/platforms.md`). The shadow ceiling is a closed
decision (SHADOW-CEILING), not a future lane. Closed by the 2026-12-16
campaign: the A2 exclusions — the terrain splat layers are exposed in
`PRELUDE_TEXTURED` (group 1 bindings 4..=13, the helpers carry the
override → splat → plain branch order) and opaque custom draws (view +
non-wind instanced entries) ride the mesh-shader path through a per-shader
mesh variant; the mesh path itself was repaired the same campaign (mesh
limits negotiation, flat vertex-storage stride, draw-table slot stride, and
a test camera that actually saw its boxes); GPU-driven draw compaction
shipped 2026-12-14; and the Android test device particle perf follow-up is closed by the
cheaper dispatch — `GpuSim::submit_batch` encodes every ember column's step
and expansion into one submit per frame (was one submit per sim per step and
one per expansion).

Known engine/renderer limits recorded by the 2026-12-15 campaign (not plan
lanes, follow-ups if they matter):
- ~~GPU particles require `SHADER_INT64`~~ **CLOSED (PRNG-32)**: the emission
  RNG is xorshift32, so no shader uses 64-bit integers; `GpuParticles` needs
  only compute and the Android test device runs `particles=gpu` + `skinning=gpu`. Measured
  tradeoff on the Adreno 640: ~37 ms/frame with GPU embers vs ~16 ms with the
  P-INT64 CPU-ember fallback — correct, but slower at this load. **Closed
  2026-12-16**: the cheaper-dispatch route — `GpuSim::submit_batch` (one
  command buffer + one submit per frame for all four ember columns; `Demo`
  accumulates `pending_gpu_dt` in `simulate` and batches in
  `upload_particles`), bit-identical to the one-shot path; the Android test device was not
  attached for a re-measurement, so no new device number is claimed.
- Kinematic bodies moved by position against fixed colliders emit no
  collision events in rapier 0.36 (verified against raw rapier with
  `ChannelEventCollector`; the wrapper is not at fault). Dynamic bodies do;
  character/kinematic gameplay should use the character controller queries or
  dynamic bodies for triggers. Documented in `docs/recipes.md`.
- Transparent draws: any transparent draw in a frame bypasses the cull's
  indirect records for the opaque phase (pixel-identical, culling saving
  lost); transparent wind loses sway; instanced transparent draws stay
  unsorted; `is_transparent` cannot see albedo-texture alpha.
- ~~The post rows remain registry-only~~ **CLOSED (VID-POST-ROWS)**: the
  seven inert rows (video.reflections/ssao/fxaa/dof/bloom/exposure/vignette)
  were removed from the Video page; the post chain is app-driven — the demo's
  per-scene `PostSettings` profiles + `--quality` presets, and `Renderer`'s
  public post fields / `set_quality` for any consumer. Old settings files
  carrying the keys load and drop them; `get`/`set` refuse them.
- `video.msaa` applies at startup only (MSAA is fixed for the engine's
  lifetime; menu changes take effect on the next launch). 8x is not attempted
  (falls back to 4); 2x requires adapter support, else 4.
- World snapshots cover ECS components + parent links only; scene graph and
  physics bindings are re-bound by the app after load.
- wgpu bind-group layouts: a `MESH` stage visibility requires the device to
  have enabled `EXPERIMENTAL_MESH_SHADER`, even for adapters that never run
  mesh pipelines; gate visibility on `device.features()` (B1 regression on
  Android/Adreno, fixed in A11's round).
