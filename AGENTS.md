# AGENTS.md — rusty engine

Guide for any agent (human or AI) working in this repo. Everything here was
verified against the tree on **2026-12-12** at branch `perf/frame-assembly`
(`edd3167`). Where this file and the code disagree, **trust the code**.

## What this is

A Rust 3D game engine workspace: `rusty` (the engine library, wgpu 31),
`editor` (egui scene editor, dual wgpu 30/31 tree), and six example binaries
(`cube`, `particles`, `animation`, `raytracing`, `demo`, `walk`,
`plugin_demo`). Edition 2024, toolchain pinned to **1.100.1**
(`rust-toolchain.toml`). The engine's default content is generated in code at
startup (no downloads for the core); the demo landscape additionally vendors
CC0 content with credits — `assets/models/` (glb packs) and `assets/textures/`
(PBR terrain) — each with its own `CREDITS.md`, and every seam degrades to the
procedural path without them (`docs/subsystems.md`).

**Current state (verified):** `main` is **ahead of `origin/main`** (`aeaf7c6`)
with the 2026-12-14/15 follow-ups unpushed — OCC1 occlusion culling, SEAM-OBJ
trait-object seams, the plan docs (`docs/plan-2026-12-14.md`), B1
`Draw::model` in the raster path (editor node transforms render; examples with
baked world-space meshes pass identity), B5+B8 engine input (text, gamepad
contract, touch state machine), B3 physics collision events + sensors, B4
audio (WAV decode, `load_file_sound`/`play_sound`, play_clip, walk
jump/land sounds, demo master-volume wiring), A1+B9 text layout
(`render::text_layout`: measure/wrap/align; overlay `text_block`/`text_wrapped`)
+ a minimal immediate-mode UI helper (`render::ui`: Rect/Ui/button/toggle/
slider; demo menu footer uses the wrapped text), A5a settings persistence
(`Settings::to_ron/from_ron`, `settings::load_settings/save_settings`; demo
`--settings PATH` windowed load/save), B6a sorted transparent pass
(`is_transparent`, `scene_transparent_pipeline` depth-write off, opaque then
back-to-front transparent; cull indirect bypassed on transparent frames,
transparent draws skipped in the depth pre-pass), A10+B10 engine-owned profiler
(`Engine.profiler`, `frame`/`simulate`/`render` scopes) + window policy
(`set_vsync`/`set_fullscreen`/`set_cursor_captured`, `apply_video_settings`
wires `video.vsync`/`video.fullscreen`; later VID-SHADOW-MSAA made
`video.shadows` live through `Renderer::shadows_enabled` and `video.msaa`
apply at startup via `Engine::new_with_msaa` — 1/2/4 supported, 2x
capability-gated, 8x never attempted and falls back to 4), B7 terrain collider helper (`Heightfield::collider_strips`/
`collider_trimesh`, `RapierWorld::add_trimesh` + `Shape::Trimesh` in
`add_static`, `Engine::add_trimesh`; demo FPS terrain uses it), A5b ECS world
snapshot (`World::to_ron`/`from_ron`/`from_ron_with`, `register_component`,
`component_names`; canonical order, parent links, custom components; not the
scene graph or physics state — documented), A9+A4 recipes (`docs/recipes.md`:
gameplay loop + dynamic meshes; `coverage_recipes` proves the combined seams
end-to-end; rapier kinematic-vs-fixed sensor events emit nothing — documented
limit), A3 async texture decode queue (`load_file_texture_async`/`image_async`,
placeholder slot, `is_async_pending`/`poll_async`/`wait_async`/`async_error`;
worker decode → poll → app upload; mesh/sound stay sync), B6b `MaterialLibrary`
wired to the renderer (`MaterialDef::to_material` → `TexId::Flat` + tint,
emissive RGB, UV transform, `blend` ⇒ transparent pass, texture overrides by
asset name; `MaterialLibrary::load`/`save`; `Engine::add_material_def`/
`add_material_library`; `MaterialUniform` 64→96 B), A6+B2 truth pass (dead cascade shadow code
deleted: `render/shadow.rs` + `camera::Cascades`/`cascade_light_view_proj`
gone, demo overlay cascade bands removed, single fitted-map shadow ceiling
documented; `Feature::compute_only()` marks GpuParticles/GpuSkinning as
compute+readback — no renderer draw pass; `implemented()`/`active()` unchanged),
A11 engine platform entry (`rusty::platform::run_native`/`run_android`,
`AndroidApp` re-export; walk + demo enter through the engine; both APKs proven on
the Android test device — the demo after P-INT64 gated GPU particles on `SHADER_INT64`, which
Adreno lacks) + the renderer fix it surfaced (B1's `MESH` visibility on the
velocity/params layout panicked non-mesh adapters — now gated on the device
feature via `velocity_layout_visibility`), A2 custom shader material seam
(`render::custom_shader::PRELUDE` — WGSL contract with `std_vertex`/
`motion_vector`; `Renderer::register_custom_shader`/`custom_shader_handle`,
`Material::custom_shader`; opaque-phase custom pipeline routing, unknown
handles forward, cull indirect bypassed on custom frames, A2-blend: custom
transparent materials join the sorted transparent pass through a second
per-shader transparent pipeline (depth write off, LessEqual); A2-lighting
shares the scene lighting chunk (`shaders/scene_lighting.wgsl`, included by
scene/scene_wind/prelude) and exposes `shade_lit(...)` so custom shaders are
lit like a standard material — exact plain-branch reproduction is
bit-identical in coverage; A2-wind adds the opt-in sway (`wind_displace` in
the shared chunk, `std_vertex_wind` in the prelude; a custom shader using it
reproduces the standard wind material bit-identically); A2-textures adds
`PRELUDE_TEXTURED` (group-1 albedo/normal/sampler + override bindings and
`material_uv`/`material_albedo`/`material_normal`; a textured lit custom
shader reproduces the standard textured material bit-identically, incl. uv
transform, per-material overrides and the terrain splat branch — the
splat slots (group 1, bindings 4..=13) are exposed and
`material_albedo`/`material_normal` carry scene.wgsl's override → splat →
plain order; A2-exclusions 2026-12-16);
A2-instancing adds instanced custom materials (the instanced queue routes
valid custom handles through the custom pipeline — opaque, or the transparent
variant for transparent materials — with per-instance matrices from the
prelude's `std_vertex(inst, input)`; transparent instanced custom stays
unsorted; a textured lit instanced custom shader matches the standard
instanced material bit-identically); A2-exclusions (2026-12-16) also routes
opaque custom draws (view draws and non-wind instanced entries) through the
mesh-shader path via a per-shader mesh variant (`MeshPass::build_custom_pipeline`
with the custom `fs_main` as fragment stage, `CustomShader.pipeline_mesh`),
while transparent, wind-flagged and skinned custom draws stay raster; `Engine`
wrappers; plugin_demo renders `tint_stripes`
and `plugin_demo.bmp` is the one intentionally changed baseline), A12+B11
release workflow + platform matrix (`tools/package_release.sh`,
`.github/workflows/release.yml` — tag `v*`/dispatch → linux + macOS archives
via `actions/upload-artifact`, no crates.io/Release automation; `docs/platforms.md`
matrix: Linux/macOS released, Android device-tested, Windows unsupported;
first real CI run 2026-12-15 surfaced two issues: the `scenes/`
packaging bug — REL-1 made `scenes/` optional in the package script — and the
`macos-14` runner image, retired 2026-11-02 (the job cancelled before a runner
started), moved to `macos-15` in REL-2; both jobs rehearsed on a branch before
reaching `main`),
A12b demo asset-root fallback (`models::asset_root`/`pick_asset_root`:
`RUSTY_ASSET_DIR` → exe-adjacent `assets/` → cwd `assets/` → compile-time
source root; packaged `landscape` smoke-tested from an extracted archive,
from another cwd, and via the env override), B2-skin-a GPU skinning draw path
(`GpuSkin` rest/scan records now a shared 64 B layout, output buffer
`VERTEX|STORAGE|COPY_SRC`, `skinned_vertex_layout`/`SKIN_STRIDE`,
`Renderer::add_skinned_mesh` + skinned scene/transparent/depth/shadow
pipelines, `has_skinned` bypasses cull indirect; GPU-vs-CPU rendered output
bit-identical; `compute_only()` was later removed — B2-part-a gave GPU particles a frame path
too); wind/custom/instancing degradations documented); B2-skin-b demo banners now draw through
`GpuSkin` + `Renderer::add_skinned_mesh` when `engine.caps.compute` (CPU
dynamic-mesh fallback otherwise; `skinning=gpu|cpu` in the evidence), local
rest vertices + `Draw.model`, shadow fit covers the (inflated) skinned bounds
— five courtyard demo BMPs shifted by the fit change (documented/deterministic)
— B2-part-a GPU particle draw path (`GpuSim::expand_quads` computes
camera-facing quads into a 240 B/slot vertex buffer in `Vertex` layout;
`quad_buffer`/`quad_indices`/`max_particles`; `Renderer::add_gpu_mesh` draws
a GPU-generated mesh through the ordinary pipelines; expansion matches the
CPU reference bit-identically in the coverage test; `Feature::compute_only()`
removed — both GPU compute features now have frame paths; 17 shaders now with
`particles_draw.wgsl`); B2-part-b demo embers draw through `GpuSim::expand_quads` (every column's step + expansion batched into one submit/frame by `GpuSim::submit_batch`, 2026-12-16)
+ `Renderer::add_gpu_mesh` when `engine.caps.compute` (shared ember material,
settings-derived `ember_bounds`, GPU alive readback only on the evidence
cadence; dust field and the non-compute fallback stay CPU bucket meshes;
evidence `particles=gpu|cpu`) — four courtyard demo BMPs shifted in the ember
plumes only (2339/2339/3312/446 px, max Δ ≤68, deterministic; pool, landscape
and the 8 non-demo BMPs identical) — B2-skin-c walk + animation draw through
it too (walk world in `Draw.model`, per-animal skins; `skinning=gpu|cpu` +
`caps compute=` evidence; walk.bmp byte-identical, animation.bmp 25 px
shadow-edge delta from the real bounds entering the shadow fit plus shader
FMA drift — deterministic, regenerated) — VID-SHADOW-MSAA `video.shadows` toggle (`Renderer::shadows_enabled`, the
camera uniform's `shadows_on` flag in `scene_lighting.wgsl`/`mesh.wgsl`,
`shadow_attenuation` early-out, shadow pass skipped when off; custom
`shade_lit` inherits it) and startup MSAA (`Gpu::new_with_msaa`/
`Engine::new_with_msaa`; 1/2/4 supported, 2x only where the adapter
advertises `MULTISAMPLE_X2` for the HDR/depth formats else degrades to 4, 8x
never attempted; scene pass renders directly into the resolve targets at
1x; `video.msaa` applies at startup, menu changes take effect next launch);
demo evidence now `shadows=ortho(WxH,on|off)`; VID-POST-ROWS then removed the
seven inert post rows from the Video page — Fullscreen/Vertical sync/MSAA
(startup-only)/Shadows remain, the post chain is app-driven through
`Renderer`'s public post fields and the demo's scene profiles + `--quality`
presets, and old settings files carrying those keys load and drop them —
plus the earlier open-cards
campaign (rename, rapier slope, ssao hoist, instancing, audio mute, editor
determinism, composition pose, poly trees, draw compaction, seam wiring, mesh
shaders, GPU RT, CC-BY trees — each gated on a full verify). Tree clean,
`./verify.sh` → **21/21 PASS** (rusty line coverage 96.58%, editor 95.14%,
1338 tests, fmt + clippy `-D warnings` clean). Rule 7: validation runs before
the push, not after; push awaits the user's word.
Campaign 3 (modularity/import/offscreen/vegetation) landed: file-texture
import (`asset`), glTF images+materials into the scene graph, public
offscreen render + PNG capture, `rusty::vegetation` with wind sway, and the
plugin seam exercised end-to-end (`examples/plugin_demo` + editor Plugins
panel). Campaign 4 (photoreal push) landed: renderer seams for glb textures
+ vertex colors, demo landscape on CC0 glb models + CC0 PBR terrain textures
(vendored with credits in `assets/`).

**Read before any lane:** `HANDOFF.md` (state snapshot + open decisions) and
`docs/deferred-work.md` (the authoritative backlog). This file does not repeat
them; it tells you how to work here.

## Environment

```sh
# cargo is a rustup shim via Homebrew; the repo pin resolves automatically.
# If your shell lacks cargo, prepend the pinned toolchain:
export PATH="$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/bin:$PATH"
```

- `cargo-llvm-cov` lives in `$HOME/.cargo/bin` (CI pins 0.9.4; local version
  unchecked).
- **Two same-version toolchains are installed** (`stable-aarch64-apple-darwin`
  and the repo-pinned `1.100.1-aarch64-apple-darwin`, both rustc 1.100.1).
  `rustup target add` installs into the **active** (pinned) toolchain only;
  prepending `$HOME/.rustup/toolchains/stable-.../bin` to PATH bypasses the pin
  and its rustc **lacks extra targets** (this broke the first Android
  cross-build). For Android builds use the rustup shim (`cargo` from
  `/opt/homebrew/opt/rustup/bin`) without prepending any toolchain bin.
  Android lane: `ANDROID_NDK_HOME=$ANDROID_NDK_HOME`,
  `cargo-ndk` 4.1.2, target `aarch64-linux-android` installed; winit's
  `android-native-activity` feature is enabled target-gated by `rusty`
  itself (walk too), so `cargo check -p rusty --target aarch64-linux-android`
  passes alone. The Android test device (serial [device-id]) is attached and runs both APKs:
  `sh tools/make_android_apk.sh` (walk) and `sh tools/make_android_apk.sh
  --app demo`, then `adb install -r`; logcat `RustStdoutStderr` carries the
  evidence. The device has compute but no `SHADER_INT64` (Adreno Vulkan);
  since PRNG-32's 32-bit particle RNG that gates nothing, so the demo runs
  `skinning=gpu` + `particles=gpu` there (Android test device measures ~37 ms/frame with GPU
  embers vs ~16 ms with the P-INT64 CPU-ember fallback — a recorded perf
  tradeoff).
- The editor renders the scene on **wgpu 31** and egui on **wgpu 30.0.2**
  (egui-wgpu 0.38), bridged through the CPU. That split is upstream's timing
  (emilk/egui#9018, open): **watch the issue, do not fork, do not "fix" it.**

## Commands

| What | Command |
| --- | --- |
| Format | `cargo fmt --all` (stable rustfmt; nightly-only options in `rustfmt.toml` are ignored with warnings — expected) |
| Lint | `cargo clippy --workspace --all-targets -- -D warnings` (must be 0 errors) |
| Build | `cargo build --workspace --all-targets` |
| Tests | `RUST_TEST_THREADS=1 cargo test --workspace` (serial is required: lavapipe faults on concurrent device use) |
| Coverage engine | `cargo llvm-cov -p rusty --lib --tests --fail-under-lines 95 --summary-only` |
| Coverage editor | `cargo llvm-cov -p editor --all-targets --fail-under-lines 95 --summary-only` (`--all-targets` mandatory — the integration tests cover the lib) |
| **Everything** | `./verify.sh` — 21 gates; captured gates log to `art/*.log`, BMPs land in `art/*.bmp` |
| Everything, quick | `./verify.sh --fast` — skips the **coverage block** (clean + both 95% gates); release build + headless binaries still run (`verify.sh`'s own usage comment claiming it also skips headless is stale) |
| Smoke test | `./target/release/cube --offscreen --frames 200 --screenshot art/cube.bmp` |
| Demo | `./target/release/demo --offscreen --frames 240 --preset wide\|pool\|colonnade\|overlay\|landscape --screenshot art/demo-*.bmp` (also `--no-post`, `--quality low\|medium\|high\|ultra`, `--save-scene`, `--load-scene`, `--fps`, and windowed-only `--settings PATH`) |
| Editor | `./target/release/editor --offscreen --frames N --screenshot PATH [--scene PATH] [--width N] [--height N]` (unknown flags silently ignored; defaults 1600×900, 1 frame) |
| Walk (FPS) | `./target/release/walk --offscreen --frames 300 --screenshot art/walk.bmp` — FPS walkthrough of the generated world (forest, animated stream, walk-in house, mountains, wandering animals): deterministic scripted walk with movement/jump/grounded/scene evidence; windowed: click grabs cursor, mouse-look, WASD, Space jump, ESC releases |

Example binaries (`cube`/`particles`/`animation`/`raytracing`) share:
`--offscreen --frames N` (default 200) `--width N` (960) `--height N` (600)
`--screenshot PATH` `--seed N` (0); **unknown argument → exit 2**. Every
binary prints an evidence line per simulated second and exits zero — that
output is the evidence.

CI (`.github/workflows/ci.yml`, 3 jobs: check / test / headless) runs the same
gates under `xvfb-run` with lavapipe; it does **not** wipe
`target/llvm-cov-target` first (verify.sh does). Release
(`.github/workflows/release.yml`): tag `v*` or `workflow_dispatch` →
Linux (build + smoke + package) and macOS (build + package) archives via
`actions/upload-artifact`; `tools/package_release.sh` packages locally;
`docs/platforms.md` records the matrix and the manual-publish policy.

## Standing rules (hard — never trade away)

1. **Honesty before implementation.** Docs and evidence describe the engine
   that exists. `Feature::implemented()` is separate from `requires()`;
   `active()` folds both. When a feature ships, the gate test's
   implemented/unimplemented lists move **the same turn**.
2. **Every changed behavior gets a test;** every bug fix gets a regression
   test that fails before the fix and passes after it. Never weaken, skip or
   delete a test or a guard to make something pass.
3. **Docs ship in the same turn as the code:** `lib.rs` crate doc, README
   table, `post.rs`/`architecture.md` as touched, demo module doc, CHANGELOG,
   `docs/deferred-work.md`.
4. **"Done" is a command's output in the same turn** — exit status, test
   counts, logs. A summary is not evidence; neither is a subagent's claim
   (re-run its validation yourself).
5. **No secrets** in docs, commits or chat.
6. **One writer per working tree.** Parallel work uses `git worktree`
   (worktrees already exist under `<worktrees>/`).
7. **Nothing pushes, merges or publishes without the user's explicit
   approval. And validation runs before the push, not after: `./verify.sh`
   green at the exact tree being pushed** (CI is a report, not a gate — a
   red CI on main is a broken promise, as the vulkaninfo lesson shows).
8. **Commits:** detailed conventional-commit messages
   (`feat(render): …` / `perf(render): …` / `docs: …`, imperative subject
   under 72 chars) with a `Validation:` line.

## Code conventions

- **Layout:** `crates/rusty/src/` — `engine.rs` (Engine/Capabilities/frame
  loop), `plugin.rs` (extension seam), `ecs/`, `scene/`, `asset/`,
  `render/` (19 submodules + `text_layout` + `ui` + `custom_shader` +
  `shaders/`), `physics/`,
  `audio/` (`wav`, `mixer`, `synth`, `backend`), `math/`, `terrain.rs`,
  `player.rs`, `vegetation.rs`, `settings.rs`, `reflect.rs`, `jobs.rs`,
  `time.rs`, `input/` (`mod.rs` + `touch.rs`), `rng.rs`.
- **Seams — know which are live:** `Plugin`, `AssetLoader`, `SceneFormat`
  dispatch. `RenderPass` runs in-frame at six stage boundaries
  (`PassContext.render` + `run_passes_at_stage`); `PhysicsBackend` /
  `AudioBackend` dispatch when set (`Engine::simulate`; `Engine::play_sfx` /
  `mute`; SR2 adds dispatching `Engine` accessors — `body_count`,
  `collider_count`, `body_position`, `body_rotation`, `add_box`, `add_body`,
  `add_sphere`, `set_kinematic`, plus B3/B7 `add_sensor`,
  `drain_collision_events`, `add_trimesh` — and the demo's call sites go
  through them); unset ⇒ the built-in `RapierWorld`/cpal mixer paths,
  byte-identical. The editor has **no** physics uses (the old residual claim
  was wrong); what remains rapier-shaped is example-internal
  (`PlayerController` signatures + `physics_as_rapier` downcasts, and
  `RapierWorld::step`'s own sync bind) — documented at each site.
- **`Renderer::scene_view` is a stub** (empty view, fixed sun/fog). Real
  consumers build their own `SceneView` and call `Engine::render_view`.
- **Feature system:** every optional technology is a `Feature` variant behind
  `FeatureGate` (`render/features.rs`). Implemented today (19): Bloom,
  Exposure, Fxaa, Dof, Ssao, Ssr, Taa, GpuParticles, GpuSkinning,
  GpuCulling, ClusteredLighting, HotReload, Physics, Audio, GltfImport,
  Overlay, RayTracing, RayQuery, MeshShaders — RT ships CPU-side
  (`render::rt`) plus a GPU pipeline (`render::gpu_rt`, wgpu BLAS/TLAS +
  ray-tracing pass) both caps-relative: active only where the adapter
  answers the feature (the Metal adapter answers ray_query but not RT
  pipelines; Vulkan adapter's Vulkan answers both; lavapipe CI takes the raster/SSR
  fallback). MeshShaders ships `render::meshpass` (task+mesh stages,
  pixel-identical to raster on Metal). Unimplemented (0).
  The CPU references (cluster grid, meshlets, CPU ray traces, CPU particles)
  are **diagnostics, not the rendering path** — except where a GPU path is
  proven ≡ them (cull, light grid, skinning, particles). **Both GPU compute
  features have frame paths**; `Feature::compute_only()` was removed (no
  feature is compute-only). GpuSkinning: `GpuSkin` output is a `VERTEX`
  buffer drawn by `Renderer::add_skinned_mesh` through skinned
  scene/transparent/depth/shadow pipelines (demo banners, the animation
  character and walk's animals use it on compute-capable devices; CPU
  `skin()` fallback otherwise).
  GpuParticles: `GpuSim::expand_quads` computes camera-facing quads into a
  `Vertex`-layout buffer (`quad_buffer`, 240 B/slot) drawn by
  `Renderer::add_gpu_mesh` (expansion matches the CPU reference
  bit-identically in coverage; the demo's embers use it on compute-capable
  devices, with the dust field and fallback on the CPU bucket path).
  Compute since P7a (`render/compute.rs` + `shaders/particles.wgsl`,
  `particles_draw.wgsl`, `skin.wgsl`, `cull.wgsl`, `lightgrid.wgsl`).
- **Adding a technology** = new `Feature` variant + `requires()` + optional
  `fallback()`; every caller already asks `FeatureGate::active`. See
  `CONTRIBUTING.md` for the full seam recipes.
- **Coordinates:** right-handed, Z-up, +X forward at yaw 0; quaternions
  w-first; rapier is Y-up/Z-forward and the conversion at the physics
  boundary is tested. **Units:** Quake ups (hull 32×32×56, run 320 ups/s).
- **Errors:** `Result<_, String>` naming the problem. **Everything degrades,
  nothing panics:** no audio device → silence, missing asset → placeholder,
  unsupported feature → gate reports inactive.
- **Uniform blocks:** every Rust struct is mirrored in WGSL; layouts are
  asserted by test (`renderer.rs` uniform-size tests). Watch std140-style
  realignment traps (a `vec3<u32>` after a `u32` once grew the camera block
  272→288 bytes).
- Lint policy lives in root `Cargo.toml` `[workspace.lints]` (clippy `all`
  only; pedantic/nursery commented out — ~2500 pending findings, exempt list
  recorded there). `clippy.toml` is comments only; its prose is aspirational.

## Render pipeline — the real frame (verified)

One encoder + one submit per frame (overlay draws through its own second
submit). `Renderer::render` (`renderer.rs:1664+`), in order:

1. **Uniforms** — camera `view_proj` built once; shadow matrix fitted to
   caster AABBs (`fit_shadow_matrix`); ≤ `MAX_LIGHTS` = 16 point lights
   (clamped, reported).
2. **Shadow pass** — depth-only, one fitted 2048² ortho map (1024² on the
   Low preset), front-face culling (single-sided casters trade, documented),
   PCF sampler. No cascades (the dead cascade helpers were removed in the
   A6 truth pass — one map, no distance fade, point lights cast no shadows);
   casters are exactly the app-provided `shadow_draws`.
3. **Depth-resolve pre-pass** — only when `dof_enabled`: fragment-less run of
   scene draws into single-sample `depth_resolve_texture` (`Depth32Float`,
   `scene.wgsl` `vs_main`, no fragment). MSAA depth can be neither resolved
   nor sampled — this texture is the only depth consumers use. Stated future
   consumers: SSAO, SSR.
4. **Sky + scene, one MSAA pass** — sky fullscreen triangle (no depth write),
   then lit scene; color resolves to `scene_view`; MSAA depth **discarded**.
5. **Post chain, in order** — DoF (gather blur from the depth resolve),
   SSAO (hemisphere kernel → `scene*occlusion`), SSR (view-space march →
   reflections), TAA (jittered accumulation over the velocity buffer), then
   bloom (bright extract + separable blur ×N) → composite → FXAA resolve
   (console-quality family, 5-tap adaptive — *not* FXAA 3.11). Each stage is
   knob-gated; the post input flips ssr→ssao→dof→scene→taa priority and
   rebuilds before any pass reads stale groups.
6. **Resolution scaling** — internal targets at surface × `resolution_scale`
   (dynamic-res controller optional), quality presets, only the last resolve
   writes full size.

Shaders: 17 module files in `render/shaders/` (`scene`, `scene_wind`,
`shadow`, `sky`, `post`, `dof`, `overlay`, `ssao`, `ssr`, `taa`, `particles`,
`particles_draw`, `skin`, `cull`, `lightgrid`, `mesh`, `rt`) plus the shared
`scene_lighting.wgsl` chunk (prepended to scene/scene_wind and to the custom
prelude), one `ShaderModule` per module file,
`include_str!`'d, no WGSL imports. `post.wgsl` backs six pipelines through one
shared layout;
`scene_wind.wgsl` is the wind-sway variant routed per-draw by the material's
`wind` flag (scene.wgsl stays byte-identical when wind is off).

**`PostChain` (`post.rs`) and `RenderGraph` (`render_graph.rs`) are
descriptions, not code paths** — the renderer runs its own fixed sequence;
both are documented as such and are decision-record #4. Every `PostSettings`
knob (`taa_*`, `ssao_*`, `ssr_*`, `dof_*`) is read by the renderer.

**Pipeline cache:** every pipeline is created through
`Renderer::pipeline_cache` (feature-gated on `Features::PIPELINE_CACHE`,
degrades to empty on a bad/foreign blob). Serialize with
`Engine::pipeline_cache_data()`, restore with `Engine::with_pipeline_cache`.

## Test and verification discipline

- **GPU serialization:** tests guard `Engine::new` with
  `testsupport::gpu_lock` (`lib.rs:54-67`, lavapipe segfault workaround);
  runs are `RUST_TEST_THREADS=1`. Do not remove either.
- **Test layout (1338 workspace total; per-crate split in `art/tests.log`):**
  rusty carries `coverage_seams`, `coverage_instancing`, `coverage_mesh`,
  `coverage_rt`, `coverage_draw_model`, `coverage_physics_events`,
  `coverage_audio_clips`, `coverage_terrain_collider`, `coverage_world_save`,
  `coverage_recipes`, `coverage_asset_async`, `coverage_material_library`,
  `coverage_custom_shader`, `coverage_custom_shader_lit`,
  `coverage_custom_shader_wind`, `coverage_custom_shader_textures`,
  `coverage_custom_shader_instancing`, `coverage_gpu_skinning_draw`,
  `coverage_gpu_particles_draw`,
  `coverage_video_rows` and the compute/cull/lighting/scaling/asset/gltf/
  offscreen/vegetation files; the platform entry lives in `crates/rusty/src/platform.rs` (lib
  unit test for the error wording); editor 189 (+ `offscreen_determinism` +
  `draw_model`); examples cover walk, demo, plugin_demo and the rest. Gate
  tests assert the implemented/unimplemented feature lists
  (`tests/coverage_core.rs`, `features.rs`) — they move with every feature
  change.
- **Coverage ground truth:** `art/coverage-rusty.log` /
  `art/coverage-editor.log`, not the stdout tail. **Gotcha:** a stale
  `target/llvm-cov-target` produces phantom misses (files measure ~2× their
  line count); `verify.sh` wipes it itself; if you run `cargo llvm-cov`
  directly, `rm -rf target/llvm-cov-target` first.
- **Pixel discipline:** baselines in `/tmp/baseline/*.bmp`, outputs in
  `/tmp/after/*.bmp`, compare with `cmp -s`; mean-byte sanity with a stats
  script. **Baselines are session-local — regenerate, never commit.**
  Non-feature binaries stay byte-identical; a feature binary changes only
  where the feature is on; a blur must preserve the mean byte value. TAA will
  change every baseline — statistics/non-black checks only from then on.
- Full-suite helper: `sh /tmp/run-engine-tests.sh` → `/tmp/engine-test.log`
  (session-local; recreate if `/tmp` was cleared:
  `RUST_TEST_THREADS=1 cargo test --workspace`).

## Known traps (learned the hard way)

- **wgpu 31:** a pipeline's target format must match the pass attachment
  (FXAA needed a second `Rgba16Float` composite variant); MSAA depth can be
  neither resolved nor sampled (hence the pre-pass);
  `RenderPassColorAttachment` has one `ops` for view+resolve and the resolve
  target is always written (a separate resolve load-op is N/A — decision on
  record, do not reopen).
- **The Rust language server does not respond** in this environment — edits
  report "unconfirmed — not analyzed". Correctness rests on
  `cargo build`/`clippy`/tests. "BLIND WRITE"-style advisories are noise.
- **Shell policy:** inline `$var` command expansion, heredocs and
  `python3 -c` for logic are blocked by the sandbox allowlist — write
  multi-step logic into a `/tmp/*.sh` file and run it.
- **Subagent/model lanes:** don't trust a subagent's summary as evidence —
  re-run its claimed validation yourself. Reviewer/model endpoints have been
  flaky (Linux worker/Vulkan adapter); verify reachability before depending on one.
- **`Engine::tick` vs `frame`:** `frame` is canonical; the double-advance
  clock bug is fixed and commented (`engine.rs:205-212`) — do not reintroduce
  a second clock advance.
- **wgpu bind-group layout stage visibility must match enabled device
  features:** declaring `ShaderStages::MESH` without
  `EXPERIMENTAL_MESH_SHADER` fails `create_bind_group_layout` even on
  adapters that never run mesh pipelines (B1 did this on the velocity/params
  layout; Android/Adreno panicked at renderer creation until
  `velocity_layout_visibility` gated it on `device.features()`). Gate any
  stage visibility on the feature, not on the adapter capability.
- **No shader uses 64-bit integers (PRNG-32):** the GPU particle emission RNG
  is xorshift32 (`u32` state, seed `0x2545_F491`), so `GpuParticles` needs only
  `caps.compute` and int64-less adapters (Adreno Vulkan on the Android test device) run the
  GPU embers. `Capabilities::shader_int64` remains an informational *adapter*
  fact (from `gpu.adapter.features()`, shown as `int64=` in the demo caps
  line); `Gpu::new_with_msaa` no longer requests `SHADER_INT64`; a unit test
  pins that no shader source contains `u64`/`i64`. History: P-INT64
  (`6470689`) gated particles on int64 after the first demo APK launch
  panicked in `particle compute`; PRNG-32 removed the need. The Android test device measured
  ~37 ms/frame with GPU embers vs ~16 ms with the CPU fallback — correct, but
  slower; adaptive selection is a recorded follow-up.
- MSAA defaults to 4 samples (`Engine::new`) and is configurable 1/2/4 at
  engine creation (`Gpu::new_with_msaa`/`Engine::new_with_msaa`; 2x is gated
  on `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` + the formats' `MULTISAMPLE_X2`
  and degrades to 4, 8x is not attempted); shadow map 2048², `MAX_COC = 6.0`
  — deliberate, keep-small-for-test-frames values. **2x is capability-relative
  across CI drivers**: lavapipe has no `MULTISAMPLE_X2`, so a test asserting
  `new_with_msaa(…, 2).msaa_samples == 2` fails on Linux CI while passing on
  Metal — compute the expectation with `effective_msaa_samples(&gpu.adapter,
  gpu.device.features(), 2)` (the first pushed-main CI run failed exactly
  there, `coverage_video_rows::gpu_new_with_msaa_threads_and_falls_back`).

## Backlog — where work comes from

`docs/deferred-work.md` is authoritative and kept current. As of
2026-12-13 the GPU lane is shipped (SSAO, SSR, TAA, compute foundation,
GPU particles/skinning/culling/clustered lighting); what remains:

1. ~~Seam refactor~~ **WIRED** (SR1: stage boundaries + physics/audio
   dispatch; SR2: eight dispatching `Engine` accessors + demo call sites —
   the residual closed; editor had no physics uses; what remains rapier-shaped
   is example-internal and documented at each site). The deeper trait-object
   refactor in `docs/deferred-work.md` §seam story stays open as recorded.
2. ~~RT / mesh shaders~~ **SHIPPED** — CPU RT path (`render::rt`), GPU RT
   pipeline (`render::gpu_rt`, proven on Vulkan adapter's RTX 5090/Vulkan with exact
   CPU↔GPU count agreement), mesh-shader draws (`render::meshpass`,
   proven pixel-identical to raster on visible geometry on Metal after the
   2026-12-16 repair — mesh limits negotiation, the flat vertex-storage read,
   the draw-table slot stride and the test camera that had looked away from
   its boxes). All caps-relative; raster/SSR
   degrade where unsupported. F5/F6 scratch-dir per-process hardening is
   done (`bfbc8d1`, `2db6e47`).
3. ~~ssao.wgsl latent derivative pattern~~ **hoisted** (same UB class as the
   SSR fix; derivatives now in uniform control flow; the horizon-band boundary
   pixels change ≤15/255 as the SSR fix's did — interior bit-identical,
   deterministic across processes).
4. ~~Editor binary cross-process nondeterminism~~ **FIXED** (ED1: the
   offscreen loop advanced the wall clock and wall time reached pixels via
   the sky phase, the profiler histogram and TAA's dt; the offscreen tick is
   now a fixed 1/60 step, regression-tested in-process and cmp-identical
   cross-process). ~~**GPU-driven draw compaction**~~ **SHIPPED** 2026-12-14
   (visible-only prefix-summed list + slot-keyed consumption behind
   `Features::MULTI_DRAW_INDIRECT_COUNT`, degrading to fixed-slot; see
   `render/cull.rs`).

**Closed decisions — do not reopen** (all seven recorded in
`docs/deferred-work.md`): resolve-target load ops N/A; MSAA depth → Discard;
DoF before bloom extract (+0.3…+0.5/255 mean-byte shift, accepted);
`PostChain` stays a description; FXAA is the console-quality family; pipeline
cache is feature-gated and degradable; **the shadow ceiling is accepted** —
one fitted 2048² map (1024² Low), no cascades, no point-light shadows
(`SHADOW-CEILING` records why; `video.shadows` can disable shadows).

## Known stale docs — do not trust these without checking

Swept 2026-12-13 (campaign-2 lanes fixed what they touched). Still stale:

- `docs/adr/README.md` ADR-0009 says 100% coverage — gates are 95%. ADR-0005
  ("engine never names rapier") is contradicted by `Engine.physics:
  RapierWorld` — that's the seam debt, not a doc bug to patch silently.
- `docs/editor-spec.md`, `docs/demo-spec.md`, `docs/examples-spec.md` are
  **unretired lane work orders**, not reference (they predate the whole
  campaign; some technologies they demand now exist, others don't). Treat
  the code and `art/*.log` evidence lines as truth.
- `README.md`: badge test count can drift — check the tree before quoting it
  (the `scenes/` line was corrected in REL-1: it is runtime output).
- Code comments pointing at `docs/font-spec.md` / `docs/texture-spec.md` —
  those now live in `docs/archive/lane-specs/`.
- `HANDOFF.md` is **untracked** (working-tree only). `tasks.md` **is
  tracked** (`git ls-files` confirms) — the old "both untracked" line was
  wrong.

When you fix any of these, fix them in the same turn as the code change that
makes them stale (rule 3), and note the fix in the CHANGELOG.

## Agent workflow (orchestration)

Work moves through lanes; **the Lead owns the outcome and is the reviewer**.
The subagent/subagent lane was removed 2026-12-12 — implementation runs
through agent harness subagents or directly, under the same review gate.

- **Explorer** (read-only subagent): recon only, complete inventory with
  `file:line` refs, unknowns flagged. May run in parallel.
- **Implementer** (one writer): executes one task card exactly — WHAT /
  WHO / WHERE, including an acceptance command that **fails before and
  passes after**. Never syntax-only checks.
- **Reviewer** (the Lead): reads the full diff against the card's scope —
  correctness, scope creep, no test edits to force a pass, no gate weakening
  — and **re-runs the acceptance command itself**.
- **Fixer**: applies exactly the reviewer's findings; no feature additions
  while fixing. Every fix re-enters review. Loop ends only on a Lead
  approval. Escalate to the human after two consecutive failed fixes on the
  same finding, or when the fix needs a design decision.
- Implementer and fixer are strictly serial — one writer per tree, one diff
  under review at a time.
- **Ledger:** `tasks.md` in the repo root, one row per task
  (`pending → in-progress → review → fix → done`); only the Lead marks done;
  a fresh session resumes from the ledger, never from memory.
- **No false completions:** done ⇔ green command output seen by the Lead,
  review recorded, ledger updated, docs shipped. "Should work" is not done.

## Open decisions for the user

1. ~~Merge to `main`?~~ **DONE 2026-12-13** (user approval; fast-forward to
   `627ad19`).
2. ~~Push?~~ **DONE 2026-12-13** (`origin/main` == `627ad19`).
3. ~~First real release?~~ **DONE 2026-12-16** — `main` `848bb82` + annotated tag `v0.1.0` pushed; release workflow run `49821078639` green on both jobs; GitHub Release `v0.1.0` published manually with both archives attached (see `docs/platforms.md` first-tag record).
4. Android lane on the Android test device (extension, user-chosen 2026-12-12):
   **done on device** — `sh tools/make_android_apk.sh` builds the signed
   walk APK from `examples/walk/android/AndroidManifest.xml`; installed and
   running on the Android test device (landscape, full world, live sim). Touch: left-half
   stick, right-half look, right-half tap jumps. `--app demo` builds the
   showcase APK from `examples/demo/android/AndroidManifest.xml`; installed
   and run on the Android test device (courtyard, `skinning=gpu`, `particles=gpu` after
   PRNG-32, shadows; ~37 ms/frame GPU embers vs ~16 ms CPU fallback).
