<div align="center">
  <img src="assets/logo/rusty-mark-256.png" width="112" height="112" alt="rusty"/>
</div>

<h1 align="center">rusty</h1>

<p align="center">
  A modern Rust game engine and editor, built on wgpu 31.
</p>

<p align="center">
  <a href="docs/architecture.md"><img src="https://img.shields.io/badge/docs-architecture-C1440E" alt="docs"/></a>
  <img src="https://img.shields.io/badge/tests-804%20passing-C1440E" alt="tests"/>
  <img src="https://img.shields.io/badge/coverage-95%25%20gated-C1440E" alt="coverage"/>
  <img src="https://img.shields.io/badge/wgpu-31-C1440E" alt="wgpu"/>
</p>

The mark is an isometric cube with the editor's axis triad — red, green and
blue — meeting at its front vertex. It is generated, not drawn: `tools/make_logo.py`
holds the geometry once and writes both the SVG and the PNGs, so the logo is
reproducible from a clean checkout with no imaging library.

The repository is a Cargo workspace:

```
engine/
  Cargo.toml            workspace manifest and the lint levels
  verify.sh             one command that proves the whole workspace
  crates/
    rusty/              the engine, as a library
    editor/             the scene editor, as a binary
  examples/
    cube/               lit rotating cube
    particles/          GPU particle plume
    animation/          skeletal animation with cross-fade
    raytracing/         ray-traced shadows and reflections
    demo/               the showcase: every technology at once
  assets/               logo, sample scenes and imported content
  scenes/               RON scene files
  docs/                 architecture, ADRs, subsystems and the surface specs
  tools/                logo generator
  art/                  screenshots written by the headless mode
```

## Run it

```sh
cargo run -p editor --release                 # the editor, windowed
cargo run -p cube --release                   # the lit cube example
cargo run -p editor --release -- --offscreen --frames 300 --screenshot art/editor.bmp
```

Every binary accepts the same headless contract:

| flag | meaning |
| --- | --- |
| `--offscreen` | run without a window |
| `--frames N` | stop after N simulated frames |
| `--width W --height H` | render size |
| `--seed N` | deterministic seed |
| `--screenshot PATH` | write a 24-bit BMP of the last frame |
| `--scene PATH` | load a scene on start (editor) |

The headless path prints frame counts, simulated seconds, average and worst
tick milliseconds, and whatever the binary is measuring, then exits zero. That
output is the evidence that the engine runs; the windowed path is the same code
with a swapchain in front.

## What the engine is

**ECS** — an archetype entity-component system with generational entity ids,
cached queries over archetype storage, deferred commands so systems can spawn
and despawn while iterating, and a dependency-ordered schedule. Components are
registered at runtime through a hand-written `Reflect` layer, which is what lets
the editor's inspector enumerate, edit and serialise any component without a
proc-macro crate.

**Scene** — a parent/child scene graph over ECS entities, with world-space
transform composition down the chain, RON serialisation that round-trips, and
glTF import that converts meshes and node hierarchies into scene nodes.

**Assets** — a typed asset server with stable handles, lazy procedural
generation, PNG and glTF loading, and hot reloading through a filesystem
watcher.

**Renderer** — wgpu 31, with a capability query at startup so every path has a
fallback:

| feature | gate | fallback |
| --- | --- | --- |
| ray-traced shadows and reflections | `EXPERIMENTAL_RAY_TRACING_PIPELINES` | shadow maps + screen-space reflections |
| ray queries in compute | `EXPERIMENTAL_RAY_QUERY` | clustered forward lighting |
| mesh/task shader draws | `EXPERIMENTAL_MESH_SHADER` | indexed draws with GPU indirect buffers |
| GPU occlusion and frustum culling | compute | always on |
| clustered forward lighting | compute | always on |
| TAA, SSAO, SSR, bloom, DOF, FXAA, exposure, three tonemappers | — | always on |
| atmospheric sky with irradiance and prefiltered specular IBL | — | always on |
| GPU particles | compute | always on |
| GPU skeletal skinning | compute | CPU skinning |

The render graph is declarative: passes declare their inputs and outputs and
the scheduler topologically orders them, reporting a cycle by name.

**Physics** — rapier3d rigid bodies, colliders, ray and shape casts, and a
character controller with step-up and slide. The engine's own convex brush
world feeds static trimesh colliders and ray traces. The engine is right-handed
Z-up; the conversion to rapier's Y-up is documented and tested at the boundary.

**Audio** — a cpal mixer over a synthesised sound bank, with distance
attenuation and equal-power panning. No audio device means silence, not a panic.

**Editor** — egui 0.38 with egui_dock 0.23: a hierarchy tree, a
reflection-driven inspector, a wgpu viewport with translate/rotate/scale gizmos
and a ground grid, a content browser, a console fed by the engine log, and a
profiler timeline with CPU and GPU scopes. Undo/redo over a 200-entry command
stack, play/pause/step with a time scale, and scene save/load plus glTF import.

## Tests

```sh
cargo test            # the whole workspace
cargo test -p rusty  # the engine alone
```

Every subsystem carries unit tests: the math, the ECS (generational identity,
archetype migration, query alignment, deferred commands, schedule ordering and
cycle detection), the scene graph and its RON round-trip, the asset server and
its hot reload, the renderer's uniform layouts and mip chain, the post chain's
pass order, ray-tracing traces against real triangles, the particle sim,
skeletal animation and skinning, the profiler, the render graph, the physics
boundary and character controller, and the editor's panels, undo stack and
gizmo maths.

## Layout of the engine crate

```
crates/rusty/src/
  lib.rs        module tree and the crate contract
  engine.rs     Engine, Capabilities, the frame loop
  math/         vec, mat, quat, plane, ray, aabb, frustum, colour, curves
  rng.rs        PCG32, so every run is reproducible from a seed
  ecs/          entity, component, query, commands, schedule, world
  reflect.rs    the runtime component description the inspector is built on
  scene/        graph, serialize, gltf
  asset/        server, hot_reload, texture, font
  render/       backend, camera, mesh, meshlet, material, shadow, sky, cluster,
                post, raytrace, particles, anim, profiler, render_graph,
                overlay, renderer, and the WGSL shaders
  physics/      brush (convex solids), rapier (rigid bodies)
  audio/        mixer, synth
  jobs.rs       rayon scheduler and the engine log
  time.rs       clock, fixed timestep, scopes
  input.rs      keyboard, mouse, gamepad
```

## Documentation

[docs/](docs/README.md) is the map. The four that matter first:

- [docs/architecture.md](docs/architecture.md) — the frame pipeline, the wgpu 31
  / wgpu 30 device split, the seams and the render graph.
- [docs/adr/README.md](docs/adr/README.md) — ten decision records: what was
  chosen, what the alternative was, and why.
- [docs/subsystems.md](docs/subsystems.md) — the generated content: textures,
  bitmap font, sound effects and the mixer, with verified signatures.
- [docs/editor-spec.md](docs/editor-spec.md),
  [docs/demo-spec.md](docs/demo-spec.md) and
  [docs/examples-spec.md](docs/examples-spec.md) — the three surfaces.

The eight lane specs the rework was built from are kept as history in
[docs/archive/lane-specs/](docs/archive/lane-specs/README.md).