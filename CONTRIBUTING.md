# Contributing

## Ground rules

1. **No cloud model touches the knowledge base.** Memory inference stays local.
2. **Never weaken, skip or delete a test or a guard** to make something pass.
3. **One writer per working tree.** Parallel work uses `git worktree`.
4. **No secrets** in docs, commits or chat.
5. **"Done" requires a command's output in the same turn.** A summary is not
   evidence.
6. **Read the exact region before editing it.** Chunk edits beyond ~200 lines.
7. **Search the knowledge base before re-deriving anything**, and update it when
   you change something.

## Before any change

```sh
cargo fmt --all -- --check     # formatting
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo llvm-cov -p engine --lib --tests --fail-under-lines 95 --summary-only
cargo llvm-cov -p editor --all-targets --fail-under-lines 95 --summary-only
```

All four must pass. CI runs the same four plus a headless job that runs every
binary and uploads its screenshots.

## How to add a technology

The engine is built so a new technology is an addition, never an edit to the
core.

**A new optional GPU feature.** Add a `Feature` variant in
`crates/engine/src/render/features.rs`, say what it needs in `Feature::requires`,
and name a substitute in `Feature::fallback` if it has one. Every caller already
asks `FeatureGate::active` before running, so nothing else changes.

**A new rendering technique.** Implement `render::passes::RenderPass`, declare
its name, stage, inputs and outputs, and register it with
`Renderer::add_pass` — or from a plugin, through `App::render_pass`. The graph
topologically orders it and reports a cycle by name if you introduce one.

**A new file format.** Implement `asset::loader::AssetLoader` and register it
with `AssetServer::add_loader`. A later loader for the same extension replaces an
earlier one, so a plugin can override a built-in.

**A new scene container.** Implement `scene::format::SceneFormat` and register it
with `SceneGraph::add_format`. `save_as` and `load_as` dispatch on the file
extension.

**A new physics or audio system.** Implement `physics::backend::PhysicsBackend`
or `audio::backend::AudioBackend` and call `Engine::set_physics_backend` or
`Engine::set_audio_backend`. The engine never names a concrete backend.

**A new subsystem.** Implement `plugin::Plugin` and register it with
`PluginRegistry::add`. Inside `build` you get an `App`, which exposes the engine
and the registry and nothing else — so a plugin can add systems, components,
render passes, asset loaders, scene formats, physics backends and audio backends,
and turn features on and off, but it cannot reach into the engine's internals.

## Conventions

- **Coordinates.** Right-handed, Z-up, +X forward at yaw 0. Quaternions are
  w-first. The rapier boundary converts and is tested.
- **Units.** Quake ups: the player hull is 32 x 32 x 56, run speed 320 ups/s.
- **Errors.** Subsystems return `Result<_, String>` with the problem named in the
  message. A missing device or asset degrades instead of panicking.
- **Coverage.** Every new public path gets a test. A path that cannot be reached
  through the public API is documented with its line number in the lane report
  rather than padded with a vacuous test.
- **Docs.** Every change ships with its doc update in the same turn: repo docs
  for code, a dated note in `~/Desktop/llm/history/` when state changed, and a
  new ADR in `docs/adr/` when a decision was made.
- **Commits.** Imperative subject, under 72 characters, one logical change.

## Layout

```
crates/engine/src/
  lib.rs        module tree and the crate contract
  engine.rs     Engine, Capabilities, the frame loop, write_bmp
  plugin.rs     the extension seam
  math/         vectors, matrices, quaternions, planes, rays, boxes, frusta
  rng.rs        PCG32
  ecs/          entity, component, query, commands, schedule, world
  reflect.rs    the runtime component description
  scene/        graph, serialize, gltf, format
  asset/        server, hot_reload, loader, texture, font
  render/       backend, camera, mesh, meshlet, material, shadow, sky, cluster,
                post, raytrace, particles, anim, profiler, render_graph,
                features, passes, overlay, renderer, and the WGSL shaders
  physics/      brush, rapier, backend
  audio/        mixer, synth, backend
  jobs.rs       rayon scheduler and the engine log
  time.rs       clock, fixed timestep, scopes
  input.rs      keyboard, mouse, gamepad
```

## Verifying by hand

```sh
cargo run -p editor --release                                   # the editor
cargo run -p demo --release -- --offscreen --frames 240 \
    --preset wide --screenshot art/demo-wide.bmp                # the demo
cargo run -p cube --release -- --offscreen --frames 200 \
    --screenshot art/cube.bmp                                   # the smoke test
```

Every binary prints its measurements and exits zero. That output is the evidence.