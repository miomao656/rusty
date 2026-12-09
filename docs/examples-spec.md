# Lane spec — the examples (`examples/`)

You own the whole `examples/` tree: `cube`, `particles`, `animation` and
`raytracing`, each a binary crate with its own `Cargo.toml` (already written)
and `src/main.rs`.
Do not touch anything outside `examples/`.

Read first: `crates/engine/src/lib.rs`, `crates/engine/src/engine.rs` (the API
you drive), `crates/engine/src/render/mod.rs`, `crates/engine/src/render/backend.rs`,
`crates/engine/src/render/renderer.rs`, `crates/engine/src/render/mesh.rs`,
`crates/engine/src/scene/mod.rs`, `crates/engine/src/asset/mod.rs`,
`crates/engine/src/ecs/mod.rs`, `crates/engine/src/math/mod.rs`.

Every example crate depends only on `engine` and `winit`.

## Shared shape

Every example:

1. Builds an `Engine` with a winit window (or offscreen when `--offscreen`).
2. Registers its systems into the engine's schedule.
3. Runs a fixed-timestep loop at 1/60 s, rendering as fast as the swapchain allows.
4. Accepts `--offscreen`, `--frames N`, `--width W`, `--height H`,
   `--screenshot PATH`, `--seed N`.
5. In offscreen mode it renders N frames, writes a 24-bit BMP to the screenshot
   path, and prints a line of evidence: frame count, simulated seconds, average
   and worst tick milliseconds, and whatever the example is measuring.
6. Exits zero. A panic or a non-zero exit is a failure.

## examples/cube

The lit-scene smoke test. A single PBR cube at the origin, slowly rotating,
under a directional sun with cascaded shadow maps, on a ground plane, with the
procedural sky and the full post stack.

- Orbit the camera with the mouse when windowed; in offscreen mode use a fixed
  camera that frames the cube.
- Print the cube's world matrix each simulated second so the rotation is
  visible in the log.
- The screenshot must show a lit cube with a shadow on the ground.

## examples/particles

A GPU particle demonstration. An emitter at the origin firing upward, with
gravity, drag, colour-over-life and size-over-life, plus a burst on space.

- Emit 200 particles per second, lifetime 2.5 s, so roughly 500 are alive.
- Print the alive count each simulated second.
- The screenshot must show a plume of particles.

## examples/animation

A skeletal animation demonstration. Build a skeleton in code (a spine of five
bones plus two arms), author two clips (idle and wave), cross-fade between them
every two seconds, and skin a simple mesh to the bones.

- Print the current clip name and the blend factor each simulated second.
- The screenshot must show the skinned mesh in a posed state.

## examples/raytracing

The ray-tracing demonstration. A row of spheres and boxes over a reflective
plane, with a ray-traced shadow map and ray-traced reflections when the adapter
supports it, and the rasterisation fallback otherwise.

- Print at startup whether ray tracing, ray query and mesh shaders are
  available, from `Engine::caps`.
- Print which path the renderer took.
- The screenshot must show the objects with contact shadows and reflections.

## Tests

Each example crate gets a `tests/` file with at least three tests:

1. The example builds an engine offscreen and runs N frames without panicking.
2. The screenshot path writes a non-empty BMP of the expected size.
3. The example's own measurement is sane: cube prints a rotating matrix,
   particles reports a non-zero alive count, animation reports a clip name and
   a blend factor in 0..1, raytracing prints a capability line.

Plus one workspace-level test that runs all four examples headless and asserts
each exits zero and writes its BMP.

## Verify and report

```sh
export PATH="$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/bin:$PATH"
cargo test -p cube -p particles -p animation -p raytracing 2>&1 | tail -30
cargo run -p cube --release -q -- --offscreen --frames 200 --screenshot art/cube.bmp
cargo run -p particles --release -q -- --offscreen --frames 200 --screenshot art/particles.bmp
cargo run -p animation --release -q -- --offscreen --frames 200 --screenshot art/animation.bmp
cargo run -p raytracing --release -q -- --offscreen --frames 200 --screenshot art/raytracing.bmp
```
All four must exit zero and write a non-empty BMP. Commit:
`git add -A && git -c user.email=agent@local -c user.name=agent commit -m "feat(examples): cube, particles, animation, raytracing"`.
Report the four cargo test lines, the four BMP sizes, the raytracing capability
line, and a Docs: line.