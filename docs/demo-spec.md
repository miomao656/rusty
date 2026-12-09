# Lane spec — the showcase demo (`examples/demo`)

You own `examples/demo/`: its `Cargo.toml` and `src/main.rs`, plus a `tests/`
file. Do not touch anything outside `examples/demo/`.

Read first: `docs/examples-spec.md` for the shared shape, then
`crates/engine/src/lib.rs`, `crates/engine/src/engine.rs` (the `Engine`,
`Capabilities`, `render_view`, `write_screenshot`, `write_bmp` API),
`crates/engine/src/render/mod.rs` and every module you intend to exercise:
`backend`, `camera`, `mesh`, `meshlet`, `material`, `shadow`, `sky`, `cluster`,
`post`, `raytrace`, `particles`, `anim`, `profiler`, `render_graph`, `overlay`,
`renderer`; plus `crates/engine/src/ecs/mod.rs`, `scene/mod.rs`,
`asset/mod.rs`, `physics/mod.rs`, `audio/mod.rs`, `reflect.rs`, `jobs.rs`,
`time.rs`, `input.rs`.

Dependencies: `engine` and `winit` only, exactly like the other examples.

## What the demo is

One scene that exercises every modern technology the engine has, arranged so a
single screenshot reads as a finished image rather than a tech demo. The brief
is "beautiful", not "exhaustive": the technologies must be visible, not merely
called.

## The scene

A twilight courtyard, roughly 4000 x 4000 ups, built from the engine's own
procedural materials:

- **Ground** — a large concrete floor with the procedural concrete texture and
  its derived normal map, wet-looking in the middle (low roughness) so the
  reflections read.
- **Colonnade** — eight metal-plate columns in two rows, each a meshlet-clustered
  mesh, casting cascaded shadow maps across the floor.
- **Reflective pool** — a still water plane in the middle, rendered with
  ray-traced reflections when the adapter supports it and screen-space
  reflections otherwise, so the difference is visible in the two screenshots.
- **Sky** — the atmospheric sky with a low sun, drifting cloud band, and the
  irradiance and prefiltered specular cubemaps feeding every material's ambient
  and specular term.
- **Particles** — embers rising from braziers at the column bases, plus a dust
  mote field drifting through the light shafts, both from the GPU particle sim
  with colour-over-life and size-over-life.
- **Animation** — a skinned banner or cloth strip on two of the columns, driven
  by an `Animator` cross-fading between an idle sway and a gust, so the skeletal
  animation and GPU skinning are visible in motion.
- **Physics** — a few dynamic crates and spheres near the pool that the rapier
  world settles, plus one kinematic platform the character controller would
  ride, so the physics boundary is exercised every frame.
- **Lights** — a handful of point lights at the brazier bases and under the
  columns, culled through the clustered forward lighting grid so the cluster
  structure is visible as distinct pools of light on the floor.
- **Post** — the full stack on: TAA with jitter, SSAO in the colonnade corners,
  bloom on the embers and the sun, depth of field focused on the pool, FXAA on
  the column edges, exposure adaptation, and the ACES tonemap.
- **Overlay** — the engine's debug overlay drawing the cluster grid, the
  cascade splits, the light radii and the frustum, toggled by a key so the
  screenshot can show both the clean image and the diagnostic one.

## Camera and controls

- Windowed: orbit with the middle mouse, pan with shift+middle, zoom with the
  wheel, fly with WASD when the viewport has focus. `G` toggles the grid,
  `O` toggles the overlay, `P` pauses, `.` steps one frame, `1`/`2`/`3` switch
  between the three camera presets (wide, pool level, colonnade).
- Offscreen: three fixed presets, each rendered to its own screenshot.

## Headless evidence

`--offscreen --frames N --screenshot PATH` renders N frames and writes the BMP.
Add `--preset wide|pool|colonnade|overlay` so the bench can capture each view,
and `--no-post` to capture the raw scene for comparison.

Print, once per simulated second and again at the end:

- the capability line (ray tracing, ray query, mesh shaders, adapter, backend),
- which path the renderer took for reflections and shadows,
- particle alive count,
- animated clip name and blend factor,
- physics body and collider counts,
- cluster count and how many clusters survived culling,
- cascade count and shadow atlas size,
- frame count, simulated seconds, average and worst tick milliseconds,
- the profiler's average and peak per scope name.

## Tests (`examples/demo/tests/`)

1. Builds an engine offscreen and runs 300 frames without panicking.
2. Each of the four presets writes a non-empty BMP of the expected size.
3. `--no-post` writes a BMP that differs from the post-processed one (the two
   buffers are not byte-identical), proving the post stack actually runs.
4. The overlay preset writes a BMP with more distinct colours than the clean
   preset, proving the overlay drew.
5. The particle sim reports a non-zero alive count mid-run and zero after the
   lifetime expires.
6. The animator reports a clip name and a blend factor in 0..1.
7. The physics world reports the bodies and colliders it was given, and a
   dropped body settles near the floor.
8. The cluster grid reports a non-zero cluster count and culls at least one
   light into at least one cluster.
9. The scene graph round-trips: save the demo scene to RON, load it into a
   fresh engine, and the node count and transforms match.
10. The renderer takes the ray-traced path when `Capabilities::ray_traced()`
    and the screen-space path otherwise, and the demo prints which it took.

## Verify and report

```sh
export PATH="$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/bin:$PATH"
cargo test -p demo 2>&1 | tail -30
cargo build -p demo 2>&1 | tail -5
for p in wide pool colonnade overlay; do
  cargo run -p demo --release -q -- --offscreen --frames 240 --preset $p --screenshot art/demo-$p.bmp
done
cargo run -p demo --release -q -- --offscreen --frames 240 --no-post --screenshot art/demo-nopost.bmp
ls -la art/demo-*.bmp
```
All must exit zero and write non-empty BMPs. Commit with explicit paths under
`examples/demo/` and `art/`.
Report the exact final `cargo test -p demo` line, the five BMP sizes, the
capability line, the reflection path taken, and a `Docs:` line.