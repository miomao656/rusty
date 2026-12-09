# Plan — rework to a modern Rust game engine + editor

## Decision record

- **FPS fate**: deleted. The engine material inside it (math, brush collision,
  wgpu backend, mesh builder, overlay, bitmap font, procedural textures, sfx
  synth, cpal mixer) is *promoted* into `crates/engine`; the gameplay layer
  (weapons, bots, match, map, HUD, tuning) is deleted.
- **Editor**: egui 0.38 + egui_dock 0.23, with the 3D viewport rendered by the
  engine and embedded in the egui panel.
- **Shape**: Cargo workspace — `crates/engine` (lib), `crates/editor` (bin),
  `examples/*` (bins).
- **Technology**: all four lanes, ordered foundation-first.

## Technology choices, with the reason each one is there

| area | choice | why |
| --- | --- | --- |
| GPU | wgpu 31 | already proven in this repo; exposes ray tracing, mesh shaders and compute |
| window | winit 0.30 | the only serious Rust window layer; already wired |
| ECS | hand-rolled archetype ECS | the editor needs runtime-registered components with reflection; bevy_ecs and hecs both type-erase and downcast, which fights an inspector |
| reflection | hand-rolled `Reflect` trait + registry | same reason; no proc-macro crate to maintain, and the editor can enumerate every component |
| scene format | RON via serde | human-editable, round-trips, and the editor writes it |
| model import | gltf 1.4 | the interchange format everything speaks |
| physics | rapier3d 0.36 | rigid bodies, character controller and ray casts, instead of hand-rolling determinism |
| static geometry | the existing convex brush world | kept as the source for rapier trimesh colliders and for ray traces |
| hot reload | notify 9 | asset server watches the asset directory |
| parallelism | rayon 1.12 | job scheduler for culling, animation and asset import |
| audio | cpal 0.18 + the existing synth | already working |
| editor UI | egui 0.38 + egui_dock 0.23 | docking panels in pure Rust, no web view |

## Rendering features, and which are real on this hardware

wgpu 31 gates these behind experimental features, so every one of them gets a
**rasterisation fallback** and a capability query at startup:

| feature | wgpu gate | fallback |
| --- | --- | --- |
| ray-traced shadows and reflections | `EXPERIMENTAL_RAY_TRACING_PIPELINES` | shadow maps + screen-space reflections |
| ray queries in compute | `EXPERIMENTAL_RAY_QUERY` | clustered forward lighting |
| mesh/task shader draws | `EXPERIMENTAL_MESH_SHADER` | indexed draws with GPU-generated indirect buffers |
| GPU occlusion culling | none (compute) | always on |
| clustered forward lighting | none (compute) | always on |
| TAA, SSAO, bloom, DOF, FXAA, exposure | none | always on |
| atmospheric sky + IBL prefilter | none | always on |
| GPU particles | none (compute) | always on |
| GPU skeletal skinning | none (compute) | CPU skinning fallback |

## Phases

0. **Workspace** — root manifest, crate manifests, promote existing code,
   delete the gameplay layer, keep it building.
1. **Engine core** — math (quaternions, transforms, curves, frusta), ECS
   (archetype world, generational entities, queries, commands, schedule),
   reflection, scene graph + RON + glTF, asset server + hot reload, job
   scheduler, clock, input, audio.
2. **Renderer** — backend with capability detection, render graph, PBR
   materials, cascaded shadow maps, clustered lighting, atmospheric sky and IBL,
   post stack, GPU-driven culling and meshlets, ray tracing, particles,
   skeletal animation, gizmo overlay, profiler.
3. **Physics** — rapier integration, character controller, ray casts, and the
   brush world as static colliders.
4. **Editor** — docking layout, hierarchy, reflection-driven inspector,
   viewport with gizmos and snapping, content browser, console, profiler
   timeline, play/pause/step, undo/redo, scene save/load, glTF import.
5. **Examples, tests, docs** — `cube`, `particles`, `animation`,
   `raytracing`; unit tests per module; README and docs; headless bench mode
   that prints frame statistics and writes screenshots as evidence.

## Verification contract

Every phase ends with real command output, not a summary:

```sh
cargo build --release          # zero warnings
cargo test                     # every module's tests green
cargo run -p cube --release -- --offscreen --frames 300 --screenshot art/cube.bmp
cargo run -p editor --release -- --offscreen --frames 300 --screenshot art/editor.bmp
```