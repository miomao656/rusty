<div align="center">
  <img src="assets/logo/rusty-mark-256.png" width="112" height="112" alt="rusty"/>
</div>

<h1 align="center">rusty</h1>

<p align="center">
  A modern Rust game engine and editor, built on wgpu 31.
</p>

<p align="center">
  <a href="docs/architecture.md"><img src="https://img.shields.io/badge/docs-architecture-C1440E" alt="docs"/></a>
  <img src="https://img.shields.io/badge/tests-1338%20passing-C1440E" alt="tests"/>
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
    particles/          CPU particle plume (GPU sim lives in rusty)
    animation/          skeletal animation with cross-fade (GPU skinning where compute is available)
    raytracing/         CPU ray-traced shadows and reflections
    demo/               the showcase: every technology at once (also an Android APK example, via `--app demo`)
    walk/               the FPS walkthrough (also the Android APK example; its animals skin on the GPU where compute is available)
    plugin_demo/        the plugin seam, end to end (pass + loader + system + custom shader)
  assets/               logo, sample scenes, vendored models + terrain textures (credits per pack)
  scenes/               saved RON scenes (runtime output; created by --save-scene)
  docs/                 architecture, ADRs, subsystems and the surface specs
  tools/                logo generator
  art/                  screenshots written by the headless mode
```

## Run it

```sh
cargo run -p editor --release                 # the editor, windowed
cargo run -p cube --release                   # the lit cube example
cargo run -p editor --release -- --offscreen --frames 300 --screenshot art/editor.bmp
./target/release/plugin_demo --offscreen --frames 60 --screenshot art/plugin_demo.bmp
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
| `--settings PATH` | load/save settings (demo, windowed only; ignored offscreen) |

The headless path prints frame counts, simulated seconds, average and worst
tick milliseconds, and whatever the binary is measuring, then exits zero. That
output is the evidence that the engine runs; the windowed path is the same code
with a swapchain in front.

## Android

The engine owns the native entry (`rusty::platform`): desktop apps run
through `run_native(factory)`, Android apps through
`run_android(AndroidApp, factory)` from the app cdylib's unmangled
`android_main` symbol — the event-loop glue any app needs, without
reimplementing it per app. Walk is the working example end to end
(manifest in `examples/walk/android/`, touch input through
`rusty::input::touch`): `sh tools/make_android_apk.sh` builds and signs
`/tmp/walk.apk`. The APK installs and runs on the Android test device (`walk: t=1s..8s
pos=… grounded=true` in logcat, the world rendered on screen). The demo
showcase packages the same way (manifest in `examples/demo/android/`;
its Android entry is added): `sh tools/make_android_apk.sh --app demo`
builds the default courtyard preset — GPU skinning, GPU particles and
shadows — as `/tmp/demo.apk`. The demo APK is device-tested on the Android test device
(Adreno 640, Vulkan): logcat `caps … compute=true int64=false`, then
`particles=gpu embers=… anim=banner … skinning=gpu`,
`shadows=ortho(2048x2048,on)`, physics/cull/light-grid/post active,
12 s of evidence and a courtyard screenshot. Since PRNG-32 the emission
RNG is xorshift32, so no shader needs `SHADER_INT64` and the int64-less
Adreno runs the GPU embers (the caps line's `int64=` is an informational
adapter fact). Measured on the Android test device: ~37 ms/frame with GPU embers versus
~16 ms/frame with the earlier CPU-ember fallback — correct, but slower
on that mobile GPU at this load; see `docs/recipes.md` §Recipe 3.

## Platforms and releases

Linux x86_64 is gated in CI (lavapipe headless) and gets release archives;
macOS arm64 is verified on the test machine (`./verify.sh`) and also gets release
archives; Android arm64 is the device-tested `walk` and `demo` APKs above.
Windows is
**not supported/verified** and excluded from the matrix until a runner can
prove it. Releases are tag-driven (`v*` → `.github/workflows/release.yml`,
artifacts retained 14 days; packaging via `sh tools/package_release.sh`) —
no crates.io publish or automatic GitHub Release; publishing stays manual.
Full matrix and cut-a-release steps: [docs/platforms.md](docs/platforms.md).

## What the engine is

**ECS** — an archetype entity-component system with generational entity ids,
cached queries over archetype storage, deferred commands so systems can spawn
and despawn while iterating, and a dependency-ordered schedule. Components are
registered at runtime through a hand-written `Reflect` layer, which is what lets
the editor's inspector enumerate, edit and serialise any component without a
proc-macro crate. `World::to_ron`/`World::from_ron` snapshot the whole world
(components and parent links) as canonical, versioned RON for game saves, with
custom components joining via `register_component`.

**Scene** — a parent/child scene graph over ECS entities, with world-space
transform composition down the chain, RON serialisation that round-trips, and
glTF import that converts meshes and node hierarchies into scene nodes.

**Assets** — a typed asset server with stable handles, lazy procedural
generation, PNG and glTF loading (synchronous, or async worker-thread
prefetch with placeholder handles collected by poll/wait), and hot reloading
through a filesystem watcher.

**Renderer** — wgpu 31. What runs today:

| feature | status |
| --- | --- |
| orthographic shadow map — one fitted 2048² map (1024² on the Low preset), PCF, front-face culling; casters are the app-provided `shadow_draws`; no cascades, no distance fade, point lights cast no shadows | on by default — `Renderer::shadows_enabled` (the `video.shadows` settings row, applied live by `Engine::apply_video_settings`) turns it off at runtime: the shadow pass is skipped and the map is not sampled, so the frame is exactly the no-caster frame (custom `shade_lit` shaders inherit the toggle) |
| flat forward lighting, up to 16 lights (clustered path selectable below) | always on |
| atmospheric sky (procedural) + image-based lighting from the sky's irradiance/prefiltered cubemaps | always on |
| bloom (bright extract → separable blur), exposure, vignette | always on |
| tonemapping: ACES (default), Reinhard, filmic | selectable |
| FXAA edge antialiasing (console-quality family) | selectable — on in the demo |
| depth of field (depth-aware gather blur, single-sample depth pre-pass) | selectable — on in the demo |
| SSAO (hemisphere-kernel occlusion over the depth pre-pass) | selectable |
| SSR (screen-space reflection ray march over the depth pre-pass) | selectable |
| TAA (velocity-buffer temporal resolve: jitter, motion-vector reprojection, neighborhood clamp, history) | selectable |
| performance scaling: internal resolution scale (0.5–1.0), dynamic resolution (frame-time controller with hysteresis), quality presets | selectable — default scale 1.0 / dynamic off; the High preset is the shipped default knob set |
| hot reload, physics, audio, glTF import, diagnostic overlay | always on |

Quality presets (`QualityPreset` in `render::renderer`): **Low** 0.75 scale /
1024 shadow / 1 bloom / 8 SSR steps / TAA+SSAO off; **Medium** 0.9 / 2048 / 2 /
16 / on+on; **High** 1.0 / 2048 / 1 / 32 / off+off (the defaults — applying it
changes nothing); **Ultra** 1.0 / 2048 / 4 / 32 / on+on. Quality presets do
not change MSAA: the sample count is chosen at engine creation
(`Engine::new_with_msaa`, 1/2/4 — any other value, including 8x, falls
back to 4), so the `video.msaa` menu row applies on the next launch; the
Video settings page holds exactly four rows, all live: Fullscreen,
Vertical sync, Anti-aliasing (MSAA, startup-only) and Shadows. There
are no post rows: reflections/SSAO/FXAA/DoF/bloom/exposure/vignette
never applied from the menu, so those inert rows were removed — the
post chain is driven by the presets above, the demo's per-scene
profiles, and the renderer's public post fields (`Renderer::set_quality`
plus the `bloom_*`/`fxaa_enabled`/… fields). An older settings file
carrying the removed `video.bloom` etc. keys loads cleanly and drops
them. The demo applies a preset with `--quality low|medium|high|ultra` (after the
scene preset) and carries the same three controls — preset, dynamic-resolution
toggle, scale slider — on the ESC menu's Quality page.
| ray-traced shadows/reflections, ray queries (`render::rt` CPU-side BLAS/TLAS + trace evaluation; `render::gpu_rt` wgpu ray-tracing pipeline where the adapter exposes it) | **implemented** — the frame knob is off by default (frames byte-identical); active where the adapter supports ray tracing (Vulkan adapter's Vulkan verified end-to-end; ray-query-only adapters keep the CPU path), SSR fallback where it does not |
| mesh/task-shader draws (`render::meshpass`: task+mesh stages proven pixel-identical to the raster path on visible geometry; degrades to raster where unsupported) | **implemented** — off by default; also degrades to raster on software rasterizers (lavapipe's LLVM aborts on the mesh pipeline); opaque custom-shader draws ride it when armed and unblocked (their per-shader `fs_main` is the fragment stage; transparent/wind/skinned custom draws stay raster) — the mesh path was repaired 2026-12-16 (missing mesh limits negotiation, the mesh stage's vertex-storage stride, the draw-table slot stride, and a vacuous test camera; see CHANGELOG) |
| GPU particles (compute simulation proven slot-for-slot against the CPU reference; expanded billboard quads drawn as an ordinary mesh) | **implemented**: sim + readback ship and are proven against the CPU reference, and `GpuSim::expand_quads` (`shaders/particles_draw.wgsl`) expands the state into camera-facing `Vertex` quads drawn via `Renderer::add_gpu_mesh` (identity model, material of the app's choice — blending comes from the material, no additive pipeline; dead slots degenerate, size/colour/alpha ramp over the life; GPU≡CPU proven in `tests/coverage_gpu_particles_draw.rs`) — the demo's ember plumes simulate on the GPU and draw through `expand_quads` + `add_gpu_mesh` whenever the adapter reports compute (the emission RNG is xorshift32 — PRNG-32 — so no shader needs `SHADER_INT64`; int64-less adapters like the Android test device's Adreno Vulkan run the GPU path; `particles=gpu` in the demo evidence, caps line carries `int64=` as an informational adapter fact; the smooth per-particle colour/alpha ramp replaces the three age buckets; one `GpuSim::submit_batch` call per frame encodes every ember column's step + quad expansion into one command buffer + submit — the 2026-12-16 perf follow-up: was one submit per sim per step and one per expansion), while the demo's dust field and the non-compute fallback stay on the CPU bucket/dynamic-mesh path and walk stays CPU (recipes: `docs/recipes.md` §Recipe 2) |
| GPU skinning (compute pass proven against the CPU `skin()` oracle; output drawable through the renderer) | **implemented**: pass + readback proven against the CPU oracle, and the 64-byte-record compute output draws directly via `Renderer::add_skinned_mesh` (skinned scene/transparent/depth/shadow pipelines, no CPU readback; wind/custom shaders ignored, instancing unsupported, RT skips it) — the demo's two banners register skinned meshes and pose through `GpuSkin` whenever the adapter reports compute (`skinning=gpu` in the demo evidence; local rest vertices, mount transform in `Draw.model`), falling back to the CPU `skin()` + dynamic-mesh path where it does not; the animation character and the walk herd's four animals skin the same way (bind-local rest vertices; walk's world transform rides in `Draw.model`, updated per frame; `skinning=gpu|cpu` in both examples' evidence, CPU fallback where compute is unavailable) — walk's animals are still not shadow casters, while animation's character is, so its real bounds now enter the shadow fit (25 px shadow-edge delta, max Δ73; see CHANGELOG) |
| GPU culling (compute frustum cull into an indirect draw buffer, proven index-set-equal to the CPU frustum test and pixel-identical to direct draws; depth-based occlusion half — fully-hidden draws never reach the list, conservative by construction) | **implemented** — the frame knobs are off by default; per-draw granularity, shadow draws not culled |
| clustered lighting (compute per-cluster light lists, proven index-set-equal to the CPU cluster-grid reference, un-clamped past the 16-light forward loop) | **implemented** — the frame knob is off by default; the scene shader's flag-gated path replaces the point-light loop |
| custom shader materials (`render::custom_shader::PRELUDE` / `PRELUDE_TEXTURED` + your `vs_main`/`fs_main`, registered by name via `Engine::register_custom_shader`, selected per material with `Material::custom_shader`) | **implemented** — two pipeline variants per shader: opaque materials draw in the opaque phase, transparent ones (`blend`/alpha<1/tint alpha<1) join the sorted transparent pass through the transparent variant (depth writes off, WGSL alpha is the blend alpha); the prelude starts with the shared `shaders/scene_lighting.wgsl` chunk (the same source `scene.wgsl`/`scene_wind.wgsl` assemble from: group-0 interface + `shade_lit` + the single-source `wind_displace`), so a custom fragment shader can be lit exactly like a standard material (sun/point/clustered lights, IBL, shadows, fog) while still adding its own terms, and a custom shader on a `Material::wind(...)` material opts into the standard sway by calling `std_vertex_wind` (or `wind_displace` directly) — routing keeps it on the custom pipeline, so the shader applies the sway itself; instanced draws honour the handle too — the entry's instance group binds at group 3, so a `std_vertex(inst, input)` stage gets the per-instance matrix (transparent custom instanced draws use the transparent variant, still unsorted; opaque custom draws and non-wind instanced entries ride the mesh path through the shader's mesh variant when armed and unblocked), no lights beyond the engine's; invalid WGSL returns `Err` and unknown handles degrade to the forward lit pipeline; `PRELUDE_TEXTURED` adds the material texture bindings + `material_albedo`/`material_normal` helpers so a textured custom shader reproduces the standard textured material bit-identically — the terrain splat slots (group 1, bindings 4..=13) are exposed and the helpers carry the full override/splat/plain branch order, so a splat custom material matches the standard splat material bit-identically (`docs/recipes.md` §Recipe 4; `plugin_demo` draws its cube through one; lit parity proven by `coverage_custom_shader_lit.rs`, wind parity by `coverage_custom_shader_wind.rs`, textured parity by `coverage_custom_shader_textures.rs`, instanced parity/routing by `coverage_custom_shader_instancing.rs`, custom mesh routing by `coverage_mesh.rs`) |

The capability gate (`render::features`) reports what the hardware supports and
what the engine actually ships (`Feature::implemented` — 19 features, and
no compute-only features remain: GPU particles draw through the
quad-expansion pass + `add_gpu_mesh` and GPU skinning through the
skinned pipelines, so "implemented/active" means a frame path runs for
every shipped feature), so "active" always
means "runs". The frame path consults the extension seams: registered
`RenderPass`es run at their declared stage boundaries, and a set
`PhysicsBackend`/`AudioBackend` dispatches the simulation step and play/mute —
`docs/architecture.md` carries the per-seam status table.

**Physics** — rapier3d rigid bodies, colliders, ray and shape casts, and a
character controller with step-up and slide. The engine's own convex brush
world feeds static trimesh colliders and ray traces. The engine is right-handed
Z-up; the conversion to rapier's Y-up is documented and tested at the boundary.

**Audio** — a cpal mixer over a synthesised sound bank, with distance
attenuation and equal-power panning. WAV files decode in-engine
(`AssetServer::load_file_sound`) and play by handle (`Engine::play_sound`);
the walk example's jumps/landings and the demo's master-volume menu row
have sound. No audio device means silence, not a panic.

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
  render/       backend, camera, mesh, meshlet, material, sky, cluster,
                compute, post, raytrace, particles, anim, profiler,
                render_graph, overlay, text_layout, ui, renderer, and the
                WGSL shaders
  physics/      brush (convex solids), rapier (rigid bodies)
  audio/        mixer, synth, wav (file decoding)
  jobs.rs       rayon scheduler and the engine log
  time.rs       clock, fixed timestep, scopes
  input.rs      keyboard, mouse, gamepad
```

## Documentation

[docs/](docs/README.md) is the map. The four that matter first:

- [docs/architecture.md](docs/architecture.md) — the frame pipeline, the wgpu 31
  / wgpu 30 device split, the seams and the render graph.
- [docs/platforms.md](docs/platforms.md) — the platform matrix (what is gated,
  released, device-tested, or not claimed) and how releases are cut.
- [docs/adr/README.md](docs/adr/README.md) — ten decision records: what was
  chosen, what the alternative was, and why.
- [docs/subsystems.md](docs/subsystems.md) — the generated content: textures,
  bitmap font, sound effects and the mixer, with verified signatures.
- [docs/recipes.md](docs/recipes.md) — four copy-pasteable patterns
  (a gameplay loop, dynamic/streaming meshes — each proven by an executable
  test in `crates/rusty/tests/coverage_recipes.rs` — running on
  Android via `rusty::platform`, proven by android-target compile checks
  and a device run, and custom shader materials, proven by
  `coverage_custom_shader.rs` and `plugin_demo`).
- [docs/editor-spec.md](docs/editor-spec.md),
  [docs/demo-spec.md](docs/demo-spec.md) and
  [docs/examples-spec.md](docs/examples-spec.md) — the three surfaces.

The eight lane specs the rework was built from are kept as history in
[docs/archive/lane-specs/](docs/archive/lane-specs/README.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
