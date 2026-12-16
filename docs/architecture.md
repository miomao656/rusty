# Architecture

The engine is built so that a new technology arrives as an addition, never as an
edit to the core. Every subsystem is reached through a trait, the core owns no
concrete backend, and every optional GPU feature is negotiated at startup rather
than assumed.

## The seams

| seam | trait | what slots in | status |
| --- | --- | --- | --- |
| extension | `plugin::Plugin` | anything at all | **dispatches** — systems, components, loaders, formats and feature toggles all reach live subsystems; `examples/plugin_demo` exercises the seam end to end, and the editor's Plugins panel lists the live registry |
| file format | `asset::loader::AssetLoader` | a new asset format | **dispatches** — `asset/server.rs` looks the loader up by extension |
| scene format | `scene::format::SceneFormat` | a new scene container | **dispatches** — `scene/graph.rs` saves and loads through it; RON is the built-in |
| rendering technique | `render::passes::RenderPass` | a new pass in the graph | **dispatches** — `Renderer::render` runs registered passes at their declared stage boundaries (stage rank, then registration order within a stage) through `PassContext::render`, which carries the frame's device, queue, encoder and final target. The built-in shadow/sky/scene/post passes stay hardcoded; `Renderer::run_passes` remains for driving passes directly. No pass registered ⇒ the frame is byte-identical to the built-in sequence |
| physics | `physics::backend::PhysicsBackend` | a new physics engine | **dispatches** — the engine's `physics` field *is* the trait object (`Box<dyn PhysicsBackend>`), constructed as `RapierWorld` by default; `set_physics_backend` replaces it. All physics accessors (`body_count`, `collider_count`, `body_position`, `body_rotation`, `add_box`, `add_body`, `add_sphere`, `set_kinematic`, `add_sensor`, `add_trimesh`, `drain_collision_events`) are plain trait-object calls; a backend that cannot answer degrades and logs once. Collision events describe only the most recent step (drain after stepping); sensors report events without blocking, and a backend without sensors degrades `add_sensor` to a solid static collider. `add_trimesh` dispatches a world-baked `Shape::Trimesh` (e.g. a `Heightfield::collider_strips` strip); the built-in backend degrades a rejected mesh to a valid non-blocking handle |
| audio | `audio::backend::AudioBackend` | a new audio system | **dispatches** — the engine's `audio` field *is* the trait object (`Box<dyn AudioBackend>`), constructed as the built-in mixer (windowed) or `NullAudio` (offscreen) by default; `set_audio_backend` replaces it. `Engine::play_sfx`/`Engine::mute` are plain trait-object calls, and `Engine::play_sound` resolves a registered `SoundHandle` (e.g. from `AssetServer::load_file_sound` WAV import) and dispatches `play_clip` — the built-in mixer mixes clip voices like bank voices, a backend without `play_clip` ignores the request |

These three rows were the seam story's open debt and are now fully wired with
the trait-object refactor: the engine's fields *are* the trait objects, so a
set backend owns all calls with no divergence between the backend's state and
a separate concrete world's state. Terrain collision reaches the seam as
data (`Heightfield::collider_strips` → `Engine::add_trimesh`); the utilities
that still need concrete `RapierWorld` access (the player controllers) use
`Engine::physics_as_rapier()` to downcast.

A plugin registers through `App`, which exposes the engine and the registry and
nothing else. That is the whole extension model: a plugin can add systems,
components, asset loaders, scene formats and feature toggles, and it can turn
features on and off. It cannot reach into the engine's internals, which is what
keeps the core small.

`examples/plugin_demo` is the seam's reference consumer: `TintPlugin` registers
one render pass (`tint_overlay`, `PassStage::Overlay`), one `.txt` asset loader
(`tint_txt`) and one counting system (`tint_tick`), and the binary's evidence
line prints all three — the frame path runs the registered pass at its stage
boundary, so the evidence counts real in-frame executions. The editor's Plugins
dock panel lists the engine's live
registry: every registered plugin's name and version, read from `Engine.plugins`
directly. One behaviour is documented rather than graceful: the seam has no
catch — a plugin that panics in `build` propagates the panic out of
`Engine::build_plugins`. The engine object survives, but `build_plugins`'s
`mem::take` leaves `engine.plugins` as the empty default: the taken registry,
the panicking plugin included, is dropped during the unwind.
`examples/plugin_demo/tests/plugin_effects.rs` pins all of it.

## Feature negotiation

Every optional technology is a `Feature`. At startup the engine asks the adapter
what it supports and records the answer in `Capabilities`. `FeatureGate::active`
then answers three questions at once: does the hardware allow it
(`Feature::requires`), does the engine actually ship it (`Feature::implemented`),
and did the user leave it on — so "active" always means "runs". A feature the
hardware cannot run reports `wants_but_unsupported`.

`implemented()` is `false` for what the renderer has not built. Mesh/task
shaders ship (`render::meshpass`, pixel-identical to the raster path). Ray
tracing and ray queries ship on two paths: the CPU-side reference
(`render::rt`: BLAS/TLAS from the frame's meshes + trace evaluation behind
`Renderer::rt_enabled`, active where the adapter supports ray tracing), and
— where the device exposes `EXPERIMENTAL_RAY_TRACING_PIPELINES` (wgpu 31:
Vulkan) — the GPU path (`render::gpu_rt` + `shaders/rt.wgsl`): wgpu
acceleration structures built from the same meshes and a ray-tracing-pipeline
probe tracing the same rays (`render::rt::probe_rays` feeds both), evidence
only — the pixels always come from the raster forward pass, so flag-off
frames are byte-identical and the probe changes none. A CPU-only adapter
reports the features inactive and resolves the SSR fallback; the Metal adapter
(no pipelines) keeps the CPU path as the behavior. TAA ships
(velocity-buffer temporal resolve), and so do GPU particles and GPU
skinning — both compute passes proven against their CPU references
*and* drawn by the renderer (skinning through `add_skinned_mesh`'s
skinned pipelines — the demo's banners use it where compute exists;
particles through the `particles_draw` quad expansion →
`add_gpu_mesh`; the demo's embers run on `GpuSim` and draw through
`add_gpu_mesh` too, with every column's step + expansion batched into
one submit per frame by `GpuSim::submit_batch`). No
feature is compute-only any more (`Feature::compute_only` is gone),
plus
GPU culling and clustered lighting: `render::compute` is the workspace's first compute foundation,
`GpuSim` mirrors the CPU particle reference step for step — the equivalence
tests in `tests/coverage_compute.rs` hold the two paths to 1e-3 per
component — `anim::GpuSkin` mirrors the CPU `skin()` oracle component for
component (same weight normalisation, k-ascending blend order, homogeneous
divide guard and inverse-transpose normal handling; 1e-4 in the same tests),
and `cull::GpuCull` culls the frame's draws against the camera frustum into
an indirect draw buffer — index-set-equal to `camera::Frustum::intersects_aabb`
and pixel-identical to direct draws — with a depth-based occlusion half that
flags fully-hidden draws against the same-frame depth resolve (conservative
by construction; `tests/coverage_cull.rs` holds the containment against the
CPU `meshlet::cull_clusters` reference; the frame knobs are off by default,
so frames stay byte-identical), and
`lightgrid::GpuLightGrid` builds per-cluster light lists in a compute pass —
index-set-equal to the CPU `cluster::ClusterGrid::cull_lights` reference and
bit-identical to the forward loop within 16 lights, un-clamped beyond them
(`tests/coverage_lighting.rs`; the frame knob is off by default). The frame
draw path still skins on the CPU; wiring `GpuSkin` in is a later card. The CPU
references (meshlet clustering, CPU particles) exist and are tested, but they
are diagnostics, not the render path; the CPU ray-trace reference is the
shipped renderer-side RT path (`render::rt`); the cluster grid is now
the proven reference behind the clustered-lighting path.
`fallback_for` is live: ray tracing names SSR, and SSR ships, so a gate
without ray tracing resolves to the screen-space fallback.

Adding a technology is the edits in `features.rs` (a variant, its `requires`,
its `implemented` flag as it ships, and a `fallback` line if it has a
substitute).

## The frame

One rendered frame (`Engine::frame`):

1. **Advance the clock and the simulation** in fixed 1/60 s steps, up to eight
   per frame, so a slow render never changes the physics. The clock advances
   exactly once per tick. Each step runs the physics world, then the
   dependency-ordered system schedule; a cyclic schedule reports its names and
   skips, and a panicking system is restored and reported.
2. **Run plugin hooks.** `Engine::update_plugins` calls every plugin's
   `update` once per frame.
3. **Render.** The built-in passes run, and registered `RenderPass`es run at
   their declared stage boundaries (see below): one fitted orthographic shadow map,
   the sky, the scene (flat forward lighting, up to 16 lights), and the post
   chain (depth-of-field, screen-space ambient occlusion and screen-space
   reflections when enabled — all driven by a single-sample depth pre-pass —
   bright extract, separable bloom, tonemap, vignette, exposure, and the FXAA
   resolve when enabled), then
   the HUD overlay. Every scene and post target is rendered at the internal
   size — the surface times the resolution scale (default 1.0, range
   0.5–1.0); only the last resolve (the composite, or the FXAA pass after it)
   and the offscreen target are full surface size, and the fullscreen
   triangle's UV-based linear sampling does the upscale, so no shader change
   ships with scaling. The dynamic-resolution controller (pure, in
   `renderer.rs`) steps the scale by ±0.1 toward the 60 fps budget with
   hysteresis while the knob is on; the engine feeds it the frame time each
   frame and the renderer recreates the internal targets on a scale change.
   The engine's own world→scene-view assembly
   (`Renderer::scene_view`) is a documented placeholder returning an empty
   view — every real consumer (the examples, the editor) builds its own
   `SceneView` and calls `Renderer::render_view`. The shaders ship as 17
   modules in `render/shaders/` plus one shared chunk,
   `scene_lighting.wgsl` (not a standalone module): prepended to
   `scene.wgsl`, `scene_wind.wgsl` and the custom-shader prelude, it is
   the single source of truth for the group-0 interface and the lit
   shading math (`shade_lit`), so custom shader materials are lit exactly
   like standard ones.
4. **Present**, or read back in headless mode.

Registered `RenderPass`es run at their declared stage boundaries inside the
frame: `Renderer::render` calls the enabled passes of each stage — Shadow
before the shadow map, Sky before the sky draw, Scene after the MSAA scene
resolves, Lighting after the screen-space chain (DoF/SSAO/SSR/TAA), Screen
after the whole post chain and before the frame submits, and Present/Overlay
after the submit on their own encoder (the engine's HUD overlay is drawn after
all of it). Within a stage, registration order decides. `PassContext::render`
carries the frame's device, queue, encoder, final target view, format and
size, so a pass can draw; a pass that needs nothing ignores it. `order_passes`
still topologically sorts declared passes and reports a cycle by name for
graph-level tooling. With no pass registered the frame does no extra work and
stays byte-identical to the built-in sequence. The HUD overlay's text and
widget layer is described, not submitted: pure `render::text_layout`
(measure/wrap/layout, `Align`) is drawn through
`OverlayCmds::text_block`/`text_wrapped`, and `render::ui` provides
`Rect`/`Ui` button/toggle/slider widgets over `OverlayCmds` with the mouse
and click edge fed in per frame — both CPU-only, so neither moves a pixel
unless a caller draws with them.

## Collision

The world is a list of convex polyhedra — outward-facing planes plus hull
vertices — like a Quake III brush. The player hull is an axis-aligned box.

`World::clip_move` sweeps that box in axis-separated steps: X, then Y, then Z,
each resolved against every brush it now overlaps. Axis separation is what lets
a hull straddle a lip and still be pushed up onto it during the drop phase of a
step move; a single minimum-penetration axis would push it back off. A contact
exists only when the box overlaps the brush on all three axes, which stops a
wide floor from pushing a hull along its own long axis.

`World::step_slide_move` is Quake III's `PM_StepSlideMove`. Substeps are half
the hull's thinnest extent, so a 2000-unit step cannot tunnel through a 20-unit
wall.

## Coordinate conventions

The engine is right-handed, Z-up, +X forward at yaw 0. Rapier is right-handed,
Y-up, Z-forward. The conversion lives at the physics boundary and is documented
and tested there. Quaternions are w-first everywhere in the engine.

## Generated assets

Nothing is downloaded and nothing is committed as a binary asset.

- Textures: ten noise-derived seamless materials (periodic value noise, fbm,
  ridged noise and worley, each with a height field from which a tangent-space
  normal map is derived by central differences with wraparound) plus a flat
  white slot texture (`TexId::Flat`) that flat-colour material defs tint.
- Font: 95 hand-authored 8x16 glyph bitmaps packed into a 128x128 atlas.
- Sound: 24 clips synthesised at 48 kHz from oscillators, noise, one-pole
  filters, envelopes, pitch sweeps and a comb delay.
- Mips: wgpu requires every mip level in the upload, so `build_mip_chain`
  box-averages the chain on the CPU once at startup.

## Uniform blocks

Every uniform struct is mirrored in WGSL and the layouts are checked by a test
that asserts the Rust sizes. Two traps cost real time and are now covered:

- a `vec3<u32>` field after a `u32` field forces a 16-byte realignment, which
  silently grew the camera block from 272 to 288 bytes;
- the post block's fields must be declared in the WGSL order, or `exposure`
  reads whatever sits at the `resolution` offset and the frame comes out black.

## Headless evidence

Every binary accepts `--offscreen --frames N --screenshot PATH`. It renders into
an offscreen target in the swapchain format, reads the pixels back through
`Engine::read_pixels`, and writes a 24-bit BMP through `rusty::write_bmp`. It
prints frame counts, simulated seconds, average and worst tick milliseconds, and
whatever the binary is measuring, then exits zero. That output is the evidence
that the engine runs; the windowed path is the same code with a swapchain in
front.

## Testing

Every subsystem carries unit tests, and four integration-test files
(`coverage_ecs.rs`, `coverage_render.rs`, `coverage_scene.rs`,
`coverage_core.rs`) drive the whole crate to 100% region, function and line
coverage under `cargo llvm-cov`. A path that cannot be reached through the
public API is documented with its line number rather than padded with a vacuous
test.
