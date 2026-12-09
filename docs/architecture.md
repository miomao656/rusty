# Architecture

The engine is built so that a new technology arrives as an addition, never as an
edit to the core. Every subsystem is reached through a trait, the core owns no
concrete backend, and every optional GPU feature is negotiated at startup rather
than assumed.

## The seams

| seam | trait | what slots in | built-in implementation |
| --- | --- | --- | --- |
| extension | `plugin::Plugin` | anything at all | none — the engine ships no plugins |
| rendering technique | `render::passes::RenderPass` | a new pass in the graph | the built-in shadow, sky, scene and post passes |
| GPU capability | `render::features::Feature` + `FeatureGate` | a new optional technology | ray tracing, mesh shaders, culling, clustered lighting, TAA, SSAO, SSR, bloom, DOF, FXAA, exposure, GPU particles, GPU skinning, hot reload, physics, audio, glTF, overlay |
| file format | `asset::loader::AssetLoader` | a new asset format | PNG, glTF, procedural, raw |
| scene format | `scene::format::SceneFormat` | a new scene container | RON |
| physics | `physics::backend::PhysicsBackend` | a new physics engine | rapier3d |
| audio | `audio::backend::AudioBackend` | a new audio system | cpal over the synthesised bank |

A plugin registers through `App`, which exposes the engine and the registry and
nothing else. That is the whole extension model: a plugin can add systems,
components, render passes, asset loaders, scene formats, physics backends and
audio backends, and it can turn features on and off. It cannot reach into the
engine's internals, which is what keeps the core small.

## Feature negotiation

Every optional technology is a `Feature`. At startup the engine asks the adapter
what it supports and records the answer in `Capabilities`; `FeatureGate` then
answers `active(feature)` for every caller. A feature that the hardware cannot
run reports `wants_but_unsupported`, and `fallback_for` names the substitute —
ray-traced reflections fall back to screen-space reflections, GPU skinning falls
back to CPU skinning.

Adding a technology is three edits: a `Feature` variant, a line in
`Feature::requires`, and a line in `Feature::fallback` if it has a substitute.
No caller changes.

## The frame

One rendered frame:

1. **Sample input.** Keyboard state and accumulated mouse deltas become one
   `InputState`. Nothing else reads the keyboard.
2. **Advance the simulation** in fixed 1/60 s steps, up to eight per frame, so a
   slow render never changes the physics. Each step runs the physics backend,
   then the scheduled systems, then animation and particles.
3. **Run plugin hooks.** `Engine::update_plugins` calls every plugin's `update`.
4. **Assemble the scene.** Static geometry is meshed once at startup and grouped
   by material; dynamic geometry is rebuilt每 frame into a `GpuMesh::dynamic`
   buffer.
5. **Render.** The built-in passes run in stage order, then every registered
   `RenderPass`, then the HUD overlay.
6. **Present**, or read back in headless mode.

The render graph is declarative: passes declare their name, stage, inputs and
outputs, and `order_passes` topologically sorts them and reports a cycle by
name. `can_parallel` says when two passes may run at once.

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

- Textures: ten seamless materials from periodic value noise, fbm, ridged noise
  and worley, each with a height field from which a tangent-space normal map is
  derived by central differences with wraparound.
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
`Engine::read_pixels`, and writes a 24-bit BMP through `engine::write_bmp`. It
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