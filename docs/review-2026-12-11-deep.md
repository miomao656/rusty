# Deep review — 2026-12-11 (evening), HEAD `1290850`

A second, deeper review of the `rusty` engine and `editor` workspace, commissioned
after `docs/review-2026-12-11.md` and the first fix wave (`500ace6` shadows,
`19c988d` ECS panic restore, settings seam, demo ESC). Method: three parallel
read-only reviews (architecture+ECS, render pipeline, editor+dependencies+CI),
every load-bearing claim re-verified by hand against the source before being
recorded here, one full test run, and a dated web/ecosystem survey. Items that
could not be verified without a GPU run are marked **unverified**.

## Verdict

The two fixes that landed are genuinely correct: shadows now cast
(`shadow.wgsl` writes real NDC depth through `@builtin(frag_depth)`), and a
panicking scheduled system is restored instead of deleted. Everything else from
the first review that concerned the extensibility story, the render evidence,
the meshlet/cluster math, bloom, and the editor viewport is **still open** — and
this pass found several new, larger problems:

1. the engine's own frame path (`Engine::frame`, `Renderer::scene_view`) is a
   hollow stub that renders a constant image and never runs plugin hooks — every
   real consumer bypasses it;
2. the simulation clock advances **twice per frame** (`Clock::tick` and then
   `Engine::tick`/`frame`), so `Time::elapsed` runs at 2× wall clock and the
   editor's animations run double-speed;
3. the workspace contains **no compute shader at all**, while the feature gate,
   module docs and the demo's evidence line advertise clustered lighting, TAA,
   SSAO, SSR, FXAA, DoF, GPU particles, GPU skinning and meshlet/task-shader
   culling as running;
4. the editor has an active windowed-input bug (every click reported at
   `(0,0)`), an undo stack that loses entity identity on the second
   undo→redo cycle, undo flooding during gizmo drags, and a readback
   `bytes_per_row` that now fails wgpu validation at ordinary window widths
   (the first review's "latent, not active" severity call was wrong);
5. `cargo test --workspace` **fails at HEAD**: the settings-seam doctest
   (`crates/rusty/src/settings.rs:12`) does not compile.

The foundations that the first review praised — build, CI shape, test count,
uniform mirrors, asset/scene seams, ECS invariants — still hold. The gap between
what the documentation and the demo's evidence line claim and what executes
remains the project's central defect, and it has widened.

## Evidence from this review

Test run, the test environment, 2026-12-11 ~19:20 local (`RUST_TEST_THREADS=1
cargo test --workspace`):

```
826 tests passed, 0 failed
Doc-tests rusty: 1 passed, 1 FAILED
  crates/rusty/src/settings.rs - settings (line 12)
  error[E0046]: not all trait items implemented, missing: `as_any`
EXIT=101
```

`SettingsGroup` gained a required `as_any` (no default) in `442417e`; the module
doctest's `GameplayGroup` impl was not updated. The in-crate test at
`settings.rs:688-732` implements it correctly — only the doc example is stale.
CI runs doctests (`cargo test --workspace`), so this gate goes red the moment
the branch is pushed. Fix: add `fn as_any(&self) -> &(dyn Any + 'static) { self }`
to the doctest impl.

## Prior review — status at HEAD

| # | First-review finding | Status | Evidence |
| --- | --- | --- | --- |
| 1 | No shadow ever cast | **PARTIAL — real at engine level, phantom at demo level** | `shadow.wgsl:49-60` writes `clip.z/w*0.5+0.5` to `@builtin(frag_depth)`; depth-write pass at `renderer.rs:774-781`, clear `1.0` at `:1441`; scene PCF-samples with `textureSampleCompareLevel` (`scene.wgsl:82-103`). But it is **one** fitted 2048² map (`renderer.rs:230,404`), one `shadow_view_proj` uniform (`scene.wgsl:31`), no cascade select, no seam blend; `ShadowAtlas`/`Cascades` in the demo are still never rendered into (`demo/src/main.rs:944,952`) and the evidence line still prints `shadows=cascaded(4x2048 atlas 4096x2048)` (`main.rs:2304`). |
| 2 | `RenderPass` never executes | **STILL-OPEN** | `Renderer::run_passes` (`renderer.rs:1711`) has no `src` caller; `Renderer::render` never iterates `self.passes`; `PassContext` (`passes.rs:56-77`) carries no device/queue/encoder — a pass could not draw even if run. `render_graph.rs` likewise test-only. |
| 3 | Physics/audio backends never dispatch | **STILL-OPEN** | written at `engine.rs:541,550`, read nowhere in `src`; `Engine::simulate` calls the concrete rapier world (`engine.rs:213`). |
| 4 | Feature gate has no consumers | **STILL-OPEN** | `Engine::feature_active` (`engine.rs:559`) has no `src` caller; the renderer never consults the gate; `fallback_for`, `wants_but_unsupported`, `Feature::fallback` dead in `src`. |
| 5 | Meshlet index buffer collapses to first triangle | **STILL-OPEN — and on the demo's draw path** | `meshlet.rs:151-160`: vertex buffer advances 3/triangle, index triple is the constant cluster base. The demo copies surviving clusters and draws them (`main.rs:1138-1153,1400`), so with `MESHLET_TRIANGLES = 8` each cluster renders **one** triangle. Existing test asserts `vertex_count == index_count`, which passes either way. Fix: carry `tri += 3`; add an index-coverage assertion. |
| 6 | Cluster grid reads wrong matrix elements | **STILL-OPEN — worse than first stated** | `cluster.rs:108-109` reads `vp.at(2,3)`/`vp.at(3,3)`. Two errors: `at(2,3)` is P23 not P22, **and** for `vp = P*V` the last column is `P·(V's translation)`, so `vp.at(2,3) = P22·(f·eye) + P23` and `vp.at(3,3) = -(f·eye)` — neither is P22/P23. With the demo camera the reconstructed `clip.z` is ~11× wrong for any translated eye. All tests use `Camera::new(Vec3::ZERO, …)` where `f·eye = 0`, which is why nothing catches it. Fix: `p22 = -length(vp row 2)`, `p23 = vp.at(2,3) + p22 * vp.at(3,3)`; add a translated-camera test. |
| 7 | Bloom is a horizontal streak | **STILL-OPEN, now misleading** | `post.wgsl:76-85` offsets only `texel.x`; the renderer now issues the *same* pipeline twice, the second labelled `// Vertical blur` (`renderer.rs:1618`) — a comment that reads as a fix but isn't. Also: blur targets are half-res but the kernel uses full-res `post.resolution` (effective radius half of intent), and `bloom_iterations` is ignored. Correct fix: `textureDimensions(scene_tex)` for the texel, a `direction` uniform (or a second entry point), then a real pyramid for quality. |
| 8 | Editor viewport swaps R/B | **STILL-OPEN** | scene target is `surface_format` = `Bgra8UnormSrgb` (`backend.rs:130-133`), raw copy into a vec named `rgba` (`editor/src/app.rs:321-327`), `from_rgba_unmultiplied` (`:334`). Note: `surface_format` is dynamic, so on an Rgba-first adapter the code is accidentally right — branch on the format, don't hardcode the swap. |
| — | `bytes_per_row` "latent, not active" | **STILL-OPEN, severity call was wrong** | `editor/src/app.rs:302` `Some(w * 4)`; in the windowed path `w` is the winit window width (`app.rs:821-823`), i.e. arbitrary. wgpu 31 enforces 256-byte alignment unless `UNRESTRICTED_BYTES_PER_ROW` (not requested — `backend.rs:106` `Features::empty()`). Any width not ≡ 0 (mod 64) fails validation every frame. The engine's own readback does it right (`renderer.rs:1240` `div_ceil(256)*256` + strided copy). Runtime consequence **unverified** (depends on the error handler). |
| ECS-a | Panicking system deleted forever | **FIXED — verified correct** | `catch_unwind(AssertUnwindSafe)` + unconditional restore (`world.rs:577-600`), regression-tested. Residue: the panic payload is swallowed and `let _ = panicked;` (`world.rs:600`) is dead code — the engine `Log` (which the editor console shows) never sees it. |
| ECS-b | Cyclic schedule silent | **STILL-OPEN** | `world.rs:570-573` `Err(_) => return`, names from `schedule.rs:104-110` discarded: a cyclic schedule runs nothing, forever, with zero diagnostic. |
| ECS-c | `Commands::spawn` returns NULL | **STILL-OPEN + doc lie** | `commands.rs:83` returns `Entity::NULL`; the struct doc (`commands.rs:57-60`) now claims handles "are real arena slots reserved at queue time" — the opposite of the code and of the function's own comment. |
| ECS-d | `before` constraints dead | **STILL-OPEN** | `world.rs:551,559` hardcode `Vec::new()`; `World::schedule()` returns `&Schedule`, so `Schedule::before` is unreachable through the public API. |
| ECS-e | `Commands::get` stale on reuse | **STILL-OPEN** | `reads` never cleared (`commands.rs:63,116-140`); latent (no non-test caller). |
| Risk | `Query1` unsound | **STILL-OPEN** | `query.rs:15-20` `Vec<*mut A>`, contract enforced by doc comment only. Smallest hardening: store `layout_gen` and debug-assert on `iter()`. |
| Risk | Archetype alignment | **PARTIAL** | row-stride padding added (`world.rs:629-637`) so every row matches the record's alignment, but `block` is still `Vec<u8>` (base alignment 1 by language guarantee) with no `debug_assert`; a `#[repr(align(32))]` component would still misalign. |
| Risk | Generation wrapping | **STILL-OPEN** (unreachable today) | `entity.rs:114`. |
| Risk | `Feature::Dog` misspelled | **STILL-OPEN** | `features.rs:37`; only the string is `"dof"`. |
| Docs | Architecture overstates | **STILL-OPEN, expanded** | see "Docs vs reality" below. |

## New findings (this pass)

### N1 · Major — the engine's own frame path is a hollow stub

`Renderer::scene_view` (`renderer.rs:1319-1336`) ignores `_world` and `_scene`
and returns a hardcoded empty `SceneView` with a fixed sun direction and fog;
`tick_animation` and `tick_particles` (`renderer.rs:1313-1316`) are empty
stubs; `Engine::frame` (`engine.rs:195-208`) never calls `update_plugins`.
Consequence: `Engine::render`/`frame`/`build_scene_view` draw a constant image,
and a plugin that only adds a system or a render pass through the documented
API sees none of it. Every real consumer (all five examples, the editor) builds
its own `SceneView` and calls `render_view`. This is the architectural core of
the gap: the seams exist, the frame that would drive them does not.

### N2 · Major — the clock advances twice per frame

`Clock::tick` calls `time.advance(delta, …)` (`time.rs:129-136`); `Engine::tick`
then advances **again** with the same delta (`engine.rs:187-192`), and
`Engine::frame` the same (`:195-201`). `Time::elapsed`/`Time::frame` accumulate
at 2× wall clock. The editor feeds `clock.time.elapsed` into the scene view
(`editor/src/app.rs:265,273`), so editor animations run double-speed. Fix:
delete the second `advance` (keep `Clock::tick` as the single advance).

### N3 · Major — the advertised post/GPU stack has no GPU implementation

Verified by grep: the workspace contains **no compute pipeline and no compute
shader** (`create_compute_pipeline`, `@compute` — zero hits in `crates/` and
`examples/`). The five shader files are `overlay`, `post`, `scene`, `shadow`,
`sky`. Therefore:

- TAA: `taa_jitter_offset` (`post.rs:104`) has no caller outside its own tests;
  no jitter is applied, no history buffer, no reprojection.
- SSAO, SSR, FXAA, DoF: no shaders exist. `PostPassKind::Ssr`
  (`post.rs:124`) is unreachable — `PostChain::new` never emits it.
- Tonemapper selection: never read by any shader; `post.wgsl:38-45` hardcodes
  ACES. Choosing Reinhard changes only a string in the demo's output line.
- Clustered lighting: `cull_lights` produces pairs the demo counts and prints
  (`main.rs:2227-2231`); the renderer uploads up to 16 lights into a flat block
  and `scene.wgsl:143` loops all of them for **every** fragment. The grid is
  diagnostic data, not lighting.
- GPU particles / GPU skinning / meshlet & task-shader draws / ray queries:
  CPU-only. `particles.rs:3-4` and `meshlet.rs:4,179-180` describe "the compute
  shader" that mirrors them; none exists. `features.rs:108-121` gates
  `GpuCulling`, `ClusteredLighting`, `GpuParticles`, `GpuSkinning` on
  `caps.compute`, so all four report **active** on hardware that will never run
  them.
- The demo sets `taa/ssao/fxaa/dof = true` (`main.rs:976-982`) and prints
  `post=full` plus a pass count for a chain nothing executes (`:2324,2359`).

This is the same defect class as the first review's recommendation #1, at
larger scale: **make the docs and the evidence line agree with the code, or
build the code.** The smallest honest change is to print what ran
(`shadows=ortho(2048)`, `post=composite-only`, `lighting=flat-16`,
`reflections=cpu_rays`), delete the inert `PostSettings` flags, and make
`Feature::requires` return `false` for the four GPU features until they exist.

### N4 · Major — editor windowed input: every click lands at (0,0)

`winit_to_egui` emits `PointerButton { pos: egui::pos2(0.0, 0.0), .. }` for
every mouse event (`editor/src/app.rs:717-718`), and egui 0.38 uses that `pos`
verbatim for `latest_pos`, `interact_pos` and `press_origin`. In a real window
every press is evaluated at the top-left corner and gizmo drags measure their
delta from the wrong origin. It is latent in CI only because tests synthesize
egui events with correct positions and the conversion test ignores `pos`
(`coverage_app.rs:486-495`). Fix: track the last `CursorMoved` position in the
frame driver and pass it as `pos`.

### N5 · Major — undo/redo loses entity identity across a second cycle

Rebuild-style commands despawn the *originally captured* entity and restore a
*fresh* one on redo (`editor/src/scene_ops.rs:44-46,76-80,113-115`);
`ComponentCommand::rebuild_to` (`:352-365`) has the same stale-handle pattern.
After delete→undo→redo, the restored node is never despawned; after
edit→undo→redo→(edit again), a property edit **duplicates** the node. All
existing tests exercise a single cycle and assert stack movement, not scene
contents. Fix: let each command carry shared mutable state (`Rc<Cell<…>>`) that
records the entity it actually created/destroyed, and despawn that; add a
two-cycle scene-content test.

### N6 · Minor — gizmo and inspector drags flood the undo stack

`ui.rs:863-876` commits the gizmo drag through `scene_ops` every frame while
the button is held, and each `set_position`/`set_rotation`/`set_scale` pushes a
command (`scene_ops.rs:186-207`). A 2-second drag at 60 fps consumes ~120 of
the 200-entry cap. The release path's comment (`ui.rs:884-886`) shows the
coalescing was considered and skipped. Fix: one coalesced command per drag
(begin-value captured on press, rewritten during drag, pushed once on release).

### N7 · Minor — redo menu button is never disabled

`ui.rs:155`: `.add_enabled(!app.undo.redo_len() > 0, …)` parses as
`(!redo_len) > 0` — bitwise-NOT on `usize`, true for every value except
`usize::MAX`. Fix: `app.undo.redo_len() > 0`.

### N8 · Minor — `Scheduler::threads()` always returns 1

`jobs.rs:123-129`: `current_thread_index().map(|_| 0).unwrap_or(0).max(1)` —
both branches collapse to 0, so a 4-thread pool reports 1, contradicting the
doc. The tests enshrine the bug (`coverage_core.rs:2504-2526`). Fix: store the
configured count at construction.

### N9 · Minor — step-cap backlog never dropped

`Time::consume_steps` (`time.rs:88-98`) caps at 8 steps but keeps the surplus
in `accumulator`; with `delta` clamped to 0.25 s and 8×(1/60) consumed, a
sustained slow frame grows the accumulator without bound and the sim stays
permanently behind. Standard fix: when the cap hits, `accumulator = 0`.

### N10 · Minor — demo settings knobs that do nothing

Wired and effective: `mouse_sensitivity`, `invert_y`, `move_speed`. Inert:
`fov` (edited, never written to `camera.fov_y`) and every `video.*`/`audio.*`
registry key (set, never read by the renderer or mixer). The editor never
touches `Settings` at all. Don't ship a menu whose Video/Audio pages are
decorative — apply on change or grey out.

### N11 · Minor — shadow-fit and shadow-pass details

- `fit_shadow_matrix` fits the box to `view.draws` **and** `shadow_draws`
  (`renderer.rs:1759`), so the 4000×4000 floor and pool bed inflate the
  light-space box roughly 3-7× versus the casters alone — the map's texel
  density is spent on geometry that cannot cast. Fitting `shadow_draws` only is
  correct and much tighter (fragments outside the fit already early-out
  unshadowed, `scene.wgsl:86-89`).
- The shadow pass culls **front** faces (`renderer.rs:771`) while the scene
  pass culls back — single-sided casters (the demo's banners, `casts = true`)
  can vanish from the map depending on winding vs `sun_dir`. **Unverified**
  without a GPU run; paired with the positive constant bias it also risks
  peter-panning. Decide: `cull_mode: None` or a per-draw two-sided flag.
- Alpha thresholds disagree: shadow discards < 0.5 (`shadow.wgsl:57`), scene
  discards < 0.02 (`scene.wgsl:117-119`) — an alpha-0.3 surface is invisible
  but casts a solid shadow.
- `shadow_attenuation` takes `normal`/`world` parameters it never uses
  (`scene.wgsl:82`); bias is a hardcoded `0.0016` (`:96`) and texel size a
  hardcoded `1/2048` (`:99`) that must be kept in sync with `renderer.rs:230`
  by hand; `ShadowSettings::{bias, normal_bias, distance_fade, cascades,
  resolution}` are unreachable from the renderer.

### N12 · Minor — `light_count` not clamped to the array capacity

The uniform uploads at most 16 lights (`renderer.rs:1389` `take(16)`) but the
count field reports the unclamped `view.lights.len()`; `scene.wgsl:143` loops
`light_count` over an array of exactly 16 (`scene.wgsl:32`). The 17th light is
a WGSL out-of-bounds read (undefined). Latent today (demo has 10). Fix:
`view.lights.len().min(16)`.

### N13 · Minor — dead work in the sky/IBL and raytrace paths

- The demo computes irradiance and prefiltered maps and **drops them**
  (`main.rs:1013-1014` `let _irradiance = …; let _prefiltered = …;`) under a
  comment claiming the sky feeds every material; `scene.wgsl` has no IBL
  sampler (`:129-133` says so plainly). Either upload them or delete the lines.
- `sky.wgsl:18-19` declares `noise_tex`/`noise_sampler` that `fs_main` never
  samples, yet the renderer builds, uploads and binds them
  (`renderer.rs:265-268,503-510`).
- `raytrace.rs` `trace_many` (`:281`) and `screen_space_reflect` (`:319`) have
  no `src` caller; `screen_space_reflect` is the advertised `Feature::RayTracing`
  fallback and is never wired. `AccelerationStructures::blas_count` counts
  "uploaded" structures — nothing is uploaded; BLAS build returns plain `Vec`s
  traced on CPU (`:214`).

### N14 · Minor — submission and per-frame churn

- Four `queue.submit` calls per frame (shadow, scene, post in `renderer.rs`
  `:1469,:1555,:1664`, plus `overlay.rs:526`). Nothing between them needs a
  barrier a single encoder could not express; merging removes three driver
  round-trips per frame. Within one encoder: sky and scene could be one pass
  (sky writes no depth), the MSAA resolve's `LoadOp::Load` (`renderer.rs:1527`)
  loads a target it overwrites entirely, and the scene depth attachment is
  stored every frame and read by nobody (with no SSAO/SSR/DoF/TAA, N3).
- `offscreen_view()` builds a fresh `TextureView` every frame
  (`renderer.rs:1233-1239` via `engine.rs:271,276`); cache it.
- `post_bind_group_layout()` recreates an immutable layout on every resize
  (`renderer.rs:1168`); store it once.
- Every pipeline passes `cache: None` (×4) and creates two shader modules per
  pipeline from the same `include_str!`; a `PipelineCache` and one module per
  file would cut driver-side compile and duplicate SPIR-V/MSL.
- `let _ = device;` dead local in `resize` (`renderer.rs:1090`); double
  `view_proj()` + `.inverse()` per frame (`:1348,1352`).
- Editor: fresh buffer+encoder+channel and a `poll(wait_indefinitely)` +
  `rx.recv()` block every frame (`app.rs:280-330`) — a full pipeline flush per
  frame; a persistent mapped staging buffer + fence removes the stall.
  `viewport.rs:352-357` clones the draws vector twice per frame.

### N15 · Nit — assorted

- `World::add_system` and `World::schedule_system` are byte-identical
  (`world.rs:547-561`).
- `run_scheduled` recomputes `schedule.order()` every frame (four Vecs + O(n²)
  name scan); `query1`/`query2` clone entity+pointer vectors even on cache hit.
  Fine at current scale; cache the order and invalidate on mutation when system
  counts grow.
- `overlay.rs` `OverlayParams` is 32 Rust bytes vs a 16-byte WGSL struct —
  harmless today, a mirror hazard in the file whose whole job is mirroring.
- Editor `ScaleFactorChanged` unhandled (DPI changes go stale until a resize);
  `watcher.rs:81-83` counts watcher *errors* as changes and the documented
  debounce is never applied; "Open scene (RON)"/"Import glTF"/"Quit" menu
  buttons are no-ops; "Save scene as" re-saves to the current path and ignores
  its error; content-browser mesh spawn bypasses the undo stack
  (`ui.rs:988-997`); reparent-to-root is a phantom command (`scene_ops.rs:150-176`).

## Docs vs reality

`docs/architecture.md` "The frame" steps 3-5 describe plugin hooks, dynamic
scene assembly and registered render passes — code that does not exist (N1),
and step 4 contains a mojibake fragment ("rebuilt每 frame"). `lib.rs:14-19`
advertises cascaded shadows, GPU-driven culling, meshlet/task-shader draws,
ray-traced shadows/reflections, GPU particles and GPU skinning; the renderer
has one 2048² shadow map and no compute at all (N3). `CHANGELOG.md:12-23`
lists all seven seams as integrated; three never dispatch. `passes.rs:5-7`
claims a new tonemapper is "one file and one `add_pass` call". The demo's
per-second evidence line — the one CI captures as the project's proof — reports
cascades, an atlas, a post stack and cluster figures that do not execute.
**Recommendation #1 from the first review is still the highest-value change:
make the prose and the evidence line describe the engine that is in the
repository.**

## Ecosystem and community survey (2026-12-11)

Versions verified against crates.io/GitHub today; the workspace's pins are
recorded for comparison.

| Crate | Pinned | Latest (checked 2026-12-11) | Verdict |
| --- | --- | --- | --- |
| wgpu | 31.0.1 | 31.0.1 (released 2026-12-04) | **current** — days old |
| egui / egui-wgpu / egui_extras | 0.38 | 0.38.0 (2026-12-01) | current, **but pins wgpu 30** |
| egui_dock | 0.23 | 0.23.0 (2026-12-02, built for egui 0.38) | current |
| winit | 0.30.13 | 0.30.13 stable; 0.31.0-beta.5 (2026-12-08) | current stable; 0.31 is the backend-split release, not yet stable |
| rapier3d | 0.36 | 0.36.1 (2026-10-04) | current |
| cpal | 0.18 | 0.18.2 (2026-08) | current |
| notify | 9.0 | 9.0.0 (2026-11) | current |
| rayon | 1.12 | 1.12.0 | current |
| image | 0.25 | 0.25.10 | current |
| ron | 0.12 | 0.12.3 | current |
| serde / bytemuck / pollster | 1.0 / 1.25 / 1.0 | 1.0.230 / 1.25.2 / 1.0.3 | current |
| gltf | 1.4 | 1.4.1 — effectively dormant (last release 2024-05; sporadic repo activity into 2026) | **the one stale dependency** |

Findings:

- **The dual wgpu tree is upstream's timing, not this project's oversight.**
  egui 0.38.0 shipped 2026-12-01, three days *before* wgpu 31.0.0 (2026-12-04).
  The migration PR (emilk/egui#9018, +132/−70, 10 files) opened 2026-12-05 and
  is **still open with no review verdicts** as of today. egui ships roughly
  every five weeks, so a wgpu-31 egui-wgpu is plausibly a mid-January release.
  Until then the editor's CPU readback bridge (two device/instance pairs, the
  per-frame flush in N14) is the correct trade — watch #9018, don't work
  around it. The engine's `Cargo.toml` already documents this.
- **gltf**: still the de-facto standard loader (13M downloads, 2.1k dependents)
  but the maintenance risk the first review flagged is real — the Bevy
  community has an open write-up on gltf-rs problems (dubiose.dev, 2026-03),
  and small forks exist (`myth-gltf` 1.4.2, `easy-gltf`, `goth-gltf`). The
  import surface is isolated in `scene/gltf.rs`, so migration is a lane, not a
  blocker. Keep, but write down the exit strategy.
- **Render-graph direction matches community consensus.** The declarative
  frame-graph shape this engine chose (passes declare inputs/outputs, topological
  order, cycle reported by name) is exactly what the wgpu ecosystem converged
  on — Bevy's render graph, and standalone crates like `zenfg` (renderer-agnostic
  frame-graph compiler with dead-work culling and transient aliasing) and
  `keel_render_wgpu` (versioned resources, aliasing). The *design* is right;
  the problem remains that the graph never executes (finding #2). When it does
  get wired, community practice suggests: drop passes whose outputs nobody
  consumes, alias transients, and merge passes that share an encoder — which
  also subsumes N14.
- **Custom-engine context**: the community split remains "use Bevy unless you
  have a reason" — but the reasons this repo demonstrates (hand-rolled Reflect
  layer without proc macros, a z-up right-handed convention held at a tested
  physics boundary, headless-evidence CI on lavapipe) are legitimate. The
  recurring community failure mode for custom engines is exactly what N3 shows:
  advertising technologies that the code doesn't run. Honesty in the README
  and evidence line is what keeps a custom engine credible.

## What is genuinely good (verified, not asserted)

- The two shipped fixes are correct and regression-tested (shadow depth write;
  ECS panic restore).
- Uniform mirrors: all six Rust structs hand-checked field-for-field against
  their WGSL — no mismatch (the two historic traps remain covered).
- `fit_shadow_matrix` is a correct light-space box fit with the recentring bug
  documented and fixed; `cull_lights`' row-length recovery and `depth = clip.w`
  are right; `GpuMesh::update_vertices` keeps bounds in step with a comment
  explaining the silent-disable failure mode.
- Post bind-group ping-pong wiring is correct (only the shader direction is
  wrong).
- ECS invariants hold on re-read: migration/drop ownership, complete query
  invalidation, generation checks on the normal path.
- Asset and scene seams genuinely dispatch (`asset/server.rs:373-387`,
  `scene/graph.rs:640-674`).
- Undo-stack mechanics, BMP writer, egui texture lifecycle (no per-frame leak),
  scene-graph cycle guard.
- CI shape: every action SHA-pinned, read-only token, `RUST_TEST_THREADS=1`
  with a documented lavapipe rationale, `if-no-files-found: error`, coverage
  gates at 95% under xvfb, headless evidence for every binary. One silent-pass
  hole: `vulkaninfo --summary | head -20` — the step's exit status is `head`'s,
  so a broken ICD does not fail it (use `> /dev/null` or `pipefail`).
- Test count is real (826 passing locally) and mostly behavioral; the weak
  spots are the ones that would have caught N4/N5/F1/F3 (pointer `pos`
  ignored, single-cycle undo tests, index-count-only meshlet test,
  eye-at-origin-only cluster tests).

## Repo hygiene

- **No LICENSE files** despite `license = "MIT OR Apache-2.0"` — add
  `LICENSE-MIT` and `LICENSE-APACHE` before publishing further.
- `.oh-my-opencode-pi-stats.json` is tracked at the repo root; its workflow
  sibling is gitignored — ignore it too.
- No `rust-toolchain.toml` while the workspace requires rust 1.100 / edition
  2024; CI installs floating `stable`. Pin or accept drift deliberately.
- `verify.sh` hardcodes the macOS/aarch64 toolchain path and `--fast` does not
  skip the headless binaries as `docs/README.md` claims.
- `CHANGELOG.md` has two `### Fixed` sections under `[Unreleased]`; the root
  `tests/` directory is empty; CONTRIBUTING lists five commands then says "all
  four must pass".

## Recommendations, in order

1. **Make the evidence honest** (first review #1, still open, now N3/N4/F4):
   fix the demo's evidence line, `lib.rs`, `docs/architecture.md`,
   `CHANGELOG.md` to describe what runs — or build what they claim. Nothing
   else in this list is legible until this is decided.
2. **Fix the settings doctest** — the workspace does not build green today
   (one-line fix, blocks CI).
3. **Fix the double clock advance** (N2) — one deleted call, user-visible.
4. **Fix the four render math bugs with the tests that would have caught
   them**: meshlet index base + index-coverage test (F1); cluster P22/P23 +
   translated-camera test (F3); bloom direction via `textureDimensions` +
   `direction` uniform (F2); editor `bytes_per_row` 256-alignment (F5).
5. **Fix the editor's P1s**: pointer `pos` (N4), undo entity identity +
   two-cycle test (N5), drag coalescing (N6), redo-button guard (N7).
6. **Decide the seam story** (first review #6): give `PassContext` a
   device/queue/encoder and call `run_passes` from `render()`, dispatch
   `physics_backend`/`audio_backend` with concrete fallbacks, and make the
   feature gate the renderer's actual switch — or delete the seams and say so.
7. **Decide the GPU-story story** (N3): delete or implement. Inert
   `PostSettings` flags, the four `caps.compute` features, the "compute shader"
   doc claims and the swallowed IBL all belong to this decision.
8. **Log what the engine swallows**: cyclic-schedule names (ECS-b), panicking
   systems into the engine `Log` (ECS-a residue), and clamp `light_count` (N12).
9. Hygiene pass: LICENSE files, toolchain pin, gitignore the stats file,
   `vulkaninfo` exit status, CHANGELOG merge.
10. When convenient: merge submits (N14), pipeline cache, editor staging
    buffer — performance work only after 1-9, since the frame path itself is
    not yet real (N1).

## Coverage of this review

Three read-only reviewers ran in parallel (architecture+ECS, render pipeline,
editor+dependencies+CI) on the local model lane after the pinned reviewer lane
(Linux worker) proved unreachable; every load-bearing claim above was re-verified
against the source by the supervisor before being recorded, one full test run
was executed, and the ecosystem table was checked against crates.io/GitHub on
2026-12-11. Unverified items are marked inline; the GPU-behaviour questions
(shadow appearance in a screenshot, banner casting under front-face culling,
the exact runtime consequence of the readback validation error) need a windowed
or lavapipe run and are listed as such.