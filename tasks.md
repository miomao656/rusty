# Ledger — engine agentic work

Campaign 2: **photorealistic landscape + modern techniques + perf scaling**
(goal-9aa8c554) — splat-mapped procedural terrain, IBL sky, SSAO/SSR/TAA,
GPU techniques where wgpu 31 allows (verify RT first; honest gate if
upstream-blocked), vegetation + water in the demo, quality presets +
resolution/dynamic-resolution scaling. ≥95% coverage. **Full `./verify.sh`
before any commit.** Pixel discipline: engine-wide shader changes (IBL,
splats) refresh session-local baselines — demo tests are size/evidence-based.

Cards (serial, one writer; Lead reviews + re-runs every gate):

| # | task | lane | status | acceptance | notes |
|---|------|------|--------|------------|-------|
| P1 | Engine `terrain.rs` — seeded heightfield (fbm+ridged via asset::texture noise reuse), height/normal/splat-weight APIs, MeshBuilder output; unit tests | agent-5 | **done — committed `d9ee887`** | Lead re-ran: fmt ✓ clippy ✓ terrain 12 ✓ rusty **662/0** ✓ coverage **98.69%** (terrain.rs 100.00%) ✓ verify **19/19** ✓ | noise mod bumped pub(crate) for reuse (documented); heights [0,amp], flatten→0 disk; no mesh.rs seam (pub fields) |
| P2 | Splat-mapped terrain rendering — scene shader splat blend (4 TexId albedo+normal), normal mapping, terrain draw path | agent-6 | **done — committed `6cbb6ac`** | Lead re-ran: fmt ✓ clippy ✓ rusty **668/0** ✓ splat tests 4+2 ✓ coverage **98.69%** ✓ verify **19/19** ✓ | flag-gated splat path, dummy bindings for plain materials (off ⇒ pixel-identical, test-enforced); MaterialUniform 48 B + SplatUniform 80 B; 10 explicit bindings; upload via Gpu::upload_texture (no backend change) |
| P3 | IBL — wire sky.rs irradiance/prefiltered cubemaps into scene ambient+specular; SkyUniform drives GPU sky colors (un-hardcode) | agent-7 | **done — committed `4a576a5`** | Lead re-ran: fmt ✓ clippy ✓ rusty **673/0** ✓ ibl 3 + sky 6 tests ✓ coverage **98.68%** ✓ verify **19/19** ✓ | SkyUniform 224 B (defaults reproduce replaced literals; mapping table in module doc); new Gpu::upload_cubemap seam; lazy IBL build + set_sky_settings rebuild; off⇒byte-identical control test; overclaim fixed |
| P4 | SSAO — deferred lane #1, decision (a): post-chain reads full-res occlusion from depth_resolve_texture; wire ssao_* knobs; gate Ssao→implemented + gate tests move | agent-8 | **done — committed `908bd06`** | Lead re-ran: fmt ✓ clippy ✓ rusty **679/0** ✓ ssao 5+1 tests ✓ coverage **98.71%** ✓ verify **19/19** ✓ | 16-tap golden-angle spiral + PCG32 noise tile; scene*occlusion full-res Rgba16Float via DoF flip; prepass dof\|\|ssao; flip check moved before frame passes; COPY_SRC on depth_texture for readback; README+architecture.md stale lines fixed same turn |
| P5 | SSR — deferred lane #2: ray-march depth + blur; gate Ssr→implemented; ssr_* knobs added | agent-9 | **done — committed `5388b09`** | Lead re-ran: fmt ✓ clippy ✓ rusty **687/0** ✓ ssr 2+7 tests ✓ coverage **98.70%** ✓ verify **19/19** ✓ | 32-step march + 8 refines + edge fades + 5-tap blur; flip ssr→ssao→dof→scene; RayTracing→Ssr fallback now LIVE (tests flipped honestly); demo +3 forced fields at defaults |
| P4b | ssao.wgsl view-space fix — hemisphere flip points at world origin, not camera (latent off-origin bug found by P5 lane); off-origin regression test | agent-10 | **done — Lead APPROVED, commit pending verify (running)** | Lead re-ran: fmt ✓ clippy ✓ rusty **688/0** ✓ ssao 7/7 ✓; red via test-only rebreak (49.91 vs 54.30) documented | fix = world-space end-to-end + camera_pos flip + NDC-z decode + convention-free proj_y; dof.wgsl/ssr.wgsl share the SAME wrong decode → next card |
| P5b | **Shared depth-decode bug** — dof.wgsl + ssr.wgsl decode the Depth32Float resolve with `zn = 2z-1` ([0,1] remap the resolve does not use); DoF CoC distances + SSR depth compares compressed toward camera; latent, relational tests only | agent-11 | **done — committed `1b4bfeb`** | Lead re-ran: fmt ✓ clippy ✓ rusty **691/0** ✓ decode test ✓ verify **19/19** ✓ | both linearize fns mirror ssao.wgsl; reds by rebreak (11.015 vs 22; focus passthrough; 17/50 vs 152/185 warm); P4-era SSR tests were green on a half-distance artifact sheet — now fixed |
| P6 | TAA — velocity-buffer decision: velocity pass + jitter + resolve w/ neighborhood clamp; taa_* knobs wired; gate Taa→implemented | agent-12 | **done — committed `0d05fe4`** | Lead re-ran: fmt ✓ clippy ✓ rusty **700/0** ✓ taa 5 ✓ verify **19/19** ✓ | Rg16Float velocity (wgpu31 Metal rejects 32-bit MSAA); jitter before all consumers; splitmix64 offsets; resolve before bloom; taa off = default (baseline byte-identical); gates 5→4 |
| P7a | Compute foundation + GPU particles — first compute pipelines; GPU≡CPU equivalence vs the particles.rs reference; gate GpuParticles flips | agent-13 | **done — committed `49ceec6`** | Lead re-ran: fmt ✓ clippy ✓ rusty **706/0** ✓ coverage_compute 3 ✓ verify **19/19** ✓ | SHADER_INT64 negotiated additively (naga 30 gates u64 rng); equivalence config scaled so the 1e-3 bound is meaningful (alive counts bit-exact); gates 6→... implemented 13 |
| P7c | GPU skinning — compute skin pass ≡ CPU skin() oracle; gate GpuSkinning flips | agent-14 | **done — committed `618ebd4`** | Lead re-ran: fmt ✓ clippy ✓ rusty **710/0** ✓ compute 6/6 ✓ animation green ✓ verify **19/19** ✓ | matched the oracle's inverse-transpose-of-blend normals (card's design note was wrong — implementer followed skin()); cofactor inverse ported verbatim; deferred-work §4 swept same turn |
| P7b1 | GPU culling — compute frustum cull → indirect draws; ≡ CPU cull + pixel-identical to direct | agent-15 | **done — committed `ce91194`** | Lead re-ran: fmt ✓ clippy ✓ rusty **715/0** ✓ cull 3+2 ✓ verify **19/19** ✓ | fixed-slot records (compaction = follow-up); multi_draw_indexed_indirect 5×u32 verified in-source; INDIRECT_EXECUTION degrade; knob off by default |
| P7b2 | Clustered lighting — compute light lists + scene-shader clustered path; ≡ forward ≤16 + un-clamped >16 + ≡ CPU grid | agent-16 | **done — committed `5c77dd3`** | Lead re-ran: fmt ✓ clippy ✓ rusty **721/0** ✓ lighting 3 ✓ verify **19/19** ✓ | bit-identical ≡ forward ≤16; un-clamped >16; ≡ CPU grid (log slices per reference); cluster.rs NDC-y bug fixed + regression test; gates 4→3 |
| P8 | RT/mesh-shader verification — wgpu 31 source verdict | lead | **done — committed `0b1a3d5` (docs)** | deferred-work §5 VERIFIED block: RT = EXPERIMENTAL_RAY_TRACING_PIPELINES, Vulkan-only backend path, off on this Metal device; mesh shaders absent from wgpu 31 entirely → gate stays honest (3 unimplemented) | re-verify on a Vulkan driver before flipping |
| P9 | Demo `landscape` preset — terrain+splat+IBL+SSAO/SSR/TAA/DoF+bloom/FXAA+water+scatter; verify/CI step; existing presets byte-identical | agent-17 | in-progress (blocked on SSR nondeterminism → fixer lane) | landscape run non-black + evidence; baseline identity (demo-wide+cube); ≥2 demo tests; verify 20 gates | additive preset; rusty untouched |
| P9-fix | **SSR cross-process nondeterminism** — root cause: `dpdx`/`dpdy` after a non-uniform early-return (UB in non-uniform control flow; Metal helper lanes at the sky/geometry boundary read garbage → hit/miss flips). Fix: hoist world_pos+derivatives into uniform control flow above every branch. | agent-18 | **done — Lead integrated (patch applied to main tree)** | regression `ssr_frames_are_byte_identical_across_fresh_renderers` red 3/3 → green 5/5; Lead re-ran: regression green + landscape SSR-on runs byte-identical; worktree verify 19/19 | ssao.wgsl:131 carries the SAME latent pattern (no reproducer; correctly left unfixed per test rule) — backlog |
| P9-note | agent-17 DONE-MINUS-DETERMINISM → resolved: SSR fix landed (ef2eb6a), landscape committed (f83fa5d), verify 20/20, demo 12/12 expected | agent-17 | **done** | landscape deterministic byte-identical (Lead re-ran); verify 20/20 | backlog: editor binary cross-process nondeterministic (pre-existing); AGENTS.md "888 tests" stale |
| P10 | Performance scaling — resolution scale + dynamic res (hysteresis) + quality presets + demo runtime toggles/--quality | agent-19 | **done — committed `eadefc2`** | Lead re-ran: fmt ✓ clippy ✓ workspace **979/0** ✓ scaling 8 ✓ verify **20/20** ✓ | High preset = shipped defaults (byte-identity); demo evidence honesty fixes (live shadow_size/knobs) |
| P11 | Final docs sweep + ledger close + final verify | lead | **in progress** | AGENTS.md state/pipeline/backlog/stale-docs/open-decisions refreshed; README badge+particles line; this ledger | docs-only delta; full verify then commit |
| P7b2 | Clustered lighting — scene-shader lighting rewrite (grid compute + per-fragment light list) | — | pending | | largest remaining shader work |
| P7b | GPU culling + clustered lighting (deferred lane #4 remainder) — highest risk (draw path + scene-shader rewrite) | — | pending | | may split further |
| P7c | GPU skinning — compute joint-matrix buffer + skin() in compute; Skeleton/weights already on CPU | — | pending | | |
| P6 | TAA — velocity-buffer decision: **velocity pass** (recorded decision; clamping ghosts the demo's motion) + jitter integration (shadow fit/overlay); gate Taa→implemented | impl-taa | pending | every baseline changes — stats/non-black only | |
| P7 | Compute foundation + GPU particles + skinning + culling + clustered lighting (deferred lane #4) | impl-compute | pending | may split into P7a foundation + P7b quadfecta | zero compute today |
| P8 | RT / mesh shaders — **verify wgpu 31 RT support first**; if upstream-blocked, honest gate + recorded upstream block (no faking) | impl-rt | pending | | |
| P9 | Demo photorealistic landscape — terrain + vegetation scatter (instanced trees/rocks/grass + wind) + water body + atmosphere; new `landscape` preset + evidence | impl-landscape | pending | preset renders; evidence line; tests | assembles P1-P7 |
| P10 | Performance scaling — quality presets (res scale, shadow size, bloom iters, TAA/SSR/SSAO toggles, vegetation density), dynamic resolution (frame-time adaptive), runtime UI toggles; evidence prints quality + frame ms | impl-scaling | pending | preset switch test; dyn-res converges test | |
| P11 | Final docs/ledger/verify/commit | lead | pending | verify 19/19 (or new gate count) | |

## Campaign 1 history (closed 2026-12-12)

Campaign: **FPS walkthrough** (goal-4426db66, COMPLETE) — fully working engine, editor
and demo: FPS-like movement through a scene with forest, stream, house, sky,
mountains and animals. ≥95% coverage. **Full `./verify.sh` before any commit.**

State at campaign start: branch `perf/frame-assembly` @ `6b6a38e` (9 ahead of
`main`), tree clean, verify 18/18 (rusty 98.62%, editor 95.09%, 844 tests).

## Recon facts (explore-fps, 2026-12-12, verified)

- FP camera exists: `Camera{eye,yaw,pitch,fov_y,aspect,bob}` backend.rs:6-63.
- Character physics exists, unwired: `RapierWorld::add_capsule` rapier.rs:196,
  `move_character` rapier.rs:366 (gravity INSIDE the call; returns achieved
  velocity), `grounded` rapier.rs:438. Brush-world alt (`clip_move`
  brush.rs:399) also unwired. `Engine.brush_world` is a dead field.
- `InputState::move_axis` input.rs:146 (WASD+arrows+gamepad, normalized) —
  zero production consumers. Mouse delta from CursorMoved diffs
  input.rs:226-234. **Flag:** windowed examples never call
  `InputState::end_frame` — edges/accumulators may persist; the walk example
  must clear per frame (verify exact semantics in impl).
- Cursor grab: `set_cursor_grab(CursorGrabMode::Locked)` demo main.rs:2678
  (Confined not implemented on macOS).
- Sky: drawn EVERY frame automatically (renderer.rs:1881-1883) — objective's
  "sky" is satisfied; GPU sky not configurable (sky.wgsl hardcodes colors).
- Animation: `Skeleton`/`AnimClip`/`Animator`/`skin` anim.rs:28/114/330/474;
  examples/animation = the template (7-bone, idle/wave, cross-fade 0.25 s,
  per-frame pose→skin→dynamic upload). **No animal/quadruped code exists.**
- Materials: 10 procedural `TexId`s (texture.rs:147-168); no water/foliage
  texture. Water today = static quad + coverage-driven roughness (demo
  main.rs:1366-1380); no animated water shader.
- Window loop: demo `App` (main.rs:2520-3078) is the richest template;
  drawing happens in `RedrawRequested` (about_to_wait draw black-screens on
  macOS, demo main.rs:2921-2928).
- Test seams: binary-driven tests pattern (examples/demo/tests/demo.rs);
  engine-API tests extend `crates/rusty/tests/coverage_*.rs`; rapier is CPU
  → controller tests need NO GPU/gpu_lock.

## Cards (serial, one writer at a time; Lead reviews + re-runs validation)

| # | task | lane | status | acceptance | notes |
|---|------|------|--------|------------|-------|
| 1 | Engine `player.rs` — PlayerController (input→look/move/jump/bob→Camera, rapier capsule) | impl-player (subagent) | **done — committed `f02c87c`** after verify.sh 18/18 exit 0 | Lead re-ran all 5 gates: fmt ✓, clippy -D warnings ✓ 0 errors, `cargo test -p rusty player` 10+3=13 ✓, full rusty suite **647 passed 0 failed** ✓, coverage **98.66%** (player.rs 99.70%, 1/328 defensive unwrap_or) ✓ | 6 deviations all verified sound: move_intent internal blend (measured: achieved-velocity feedback stick-slips, 472<480 ups), at-rest height clamp (rapier sink defect), set_kinematic in new(), cached position(), airborne→grounded landing detection, 578-line file (card test-count won over split guidance). Commit pending full verify.sh. |
| 1b | **Rapier `move_character` vertical-contact defect** — sustained pure-vertical gravity motion sinks the capsule through its floor while `grounded()` stays true (rapier 0.36.1 contact-shell/prediction artifact); existing tests miss it (wall test never asserts z; grounded test spawns airborne). Controller works around it (at-rest clamp); physics-layer fix belongs in rapier.rs | — | pending (needs own card + failing regression test at physics layer) | — | Found by impl-player, out of its card scope (rapier.rs on NEVER list). Candidate fix: counteract gravity press in move_character when at rest, or fix grounded prediction band. |
| 1c | `RapierWorld::ray_cast` has no self-exclusion filter — firing from a body center queries inside the caller's own collider; fine for current uses, trap for future ground-probe code | — | pending (note for future) | — | Found by impl-player, out of scope. |
| 2 | Example `examples/walk` — FPS walkthrough skeleton: windowed+offscreen, cursor grab, controller wiring, ground, crosshair, evidence line, verify.sh+CI integration | impl-walk | **done — committed `cf1f09f`** after verify.sh 19/19 exit 0 | Lead re-ran: fmt 0 diffs ✓, clippy -D warnings 0 ✓, walk tests 4/4 ✓, workspace **861 passed 0 failed** ✓; step-0 seam claims verified (engine.rs:74 `pub input`, input.rs:199 `pub fn state_mut`) — no rusty change needed, `git diff crates/rusty` empty ✓; evidence moved=950 ups jumps=1 grounded=267/300 evidence=ok | Deviations all card-sanctioned: no rusty seam (existing public seam sufficed), test 4 binary-driven, windowed steering gated on cursor capture, frame_grab borrow shape. Out-of-scope: engine.rs:616-618 build_overlay doc stale (new never calls it); art/bench.bmp leftover; AGENTS.md updated same turn (19/19, walk row, 861 tests) |
| 2b | `build_overlay` doc stale: engine.rs:616-618 claims "the engine does it for you in `new`" but `Engine::new` sets `overlay: None` — walk calls `build_overlay()` explicitly | — | pending (doc-fix, fold into a later card) | — | Found by impl-walk. |
| 3 | Scene: terrain + forest (procedural trees, PCG32 scatter) + stream channel + house (brushes/wedges, colliders) + **mountains** (goal rev 2, 2026-12-12) + lights/fog | impl-scene | **done — Lead APPROVED, commit pending verify.sh (running)** | Lead re-ran: fmt 0 ✓, clippy 0 ✓, walk 5 unit + 8 integration = 13 ✓, workspace **870 passed 0 failed** ✓, evidence `trees=43 stream=on house=on mountains=12 treehash=6107482039305161620 lights=3 evidence=ok`, walk metrics byte-identical to pre-card (moved=950.0, 267/300) ✓ | scene.rs 742L split (5 pure-function unit tests); door gap 36 ups (hull is 32 — card's 20 impossible); per-tree tint → geometry jitter (2-draw rule); lanterns in, draws=9 ≤16; shadow_draws = ground+trunks+walls (mountains excluded — fit-box reasoning sound) |
| 1d | **Engine bug: `MeshBuilder::ico` collapse** — mesh.rs:277-279 pushback normalizes WORLD position instead of direction-from-center; off-origin subdivided spheres collapse into a cone clump (radius preserved, distribution destroyed). Affects walk foliage + demo finials. | impl-ico | **done — Lead APPROVED, commit pending verify.sh (running)** | TDD genuine: red `746.41583 < 700` = exactly `700 + 50·(700/|center|)` clump prediction; green: rusty **650 passed 0 failed** (Lead re-run), demo 10 ✓, walk 13 ✓, fmt/clippy ✓, coverage **98.66%** (Lead re-run) | Card deviation accepted: on-sphere assertion can't detect cone-bunching — test adds bounds-surround-center + spread>radius assertions (the red-goers). Fix = `center + d.normalized()*radius` + 1e-6 degenerate guard. No existing test encoded the bug (all used ZERO center). Demo finials now real spheres (improvement, no threshold moves). |
| 4 | Animals: quadruped skeleton+clips+CPU skinning+wander AI, 3-5 in scene | agent-1 | **done — Lead APPROVED, commit pending verify.sh (running)** | Lead re-ran: fmt 0 ✓, clippy 0 ✓, walk 9 unit + 11 integration = 20 ✓, workspace **880 passed 0 failed** ✓ (873 post-ico + 7 new; card's "870" baseline predated ico commit), evidence `animals=4 walking=144 animalhash=13078434608852613016 evidence=ok`, treehash byte-identical to card-3 run (RNG-threading claim verified), seed-7 determinism diff-identical, seed-8 differs ✓ | animal.rs 790L; tests purely additive (diff's only `-` line is the --- header); deviations all documented: single-segment legs, WANDER_MIN=60 (walking-gate worst case), animalhash includes seed, 34-up tree rejection radius, house-guard synthetic test |
| 5 | Stream water animation (CPU dynamic vertex waves) + foliage subdiv polish | agent-2 | **done — Lead APPROVED, commit pending verify.sh (running)** | Lead re-ran: fmt 0 ✓, clippy 0 ✓, walk 15 unit + 13 integration = 28 ✓, workspace **888 passed 0 failed** ✓, evidence `waterphase=1.72 evidence=ok`, treehash byte-identical to pre-polish (6107482039305161620) ✓, seed-7 diff-identical ✓ | water.rs new (pure wave_z/wave_normal/grid helpers, 6 unit tests); foliage subdiv 0→1 + workaround comment deleted; footstep sfx dropped from card scope (not required by goal); Scene exposes foliage_icos/foliage_verts #[allow(dead_code)] test-only seam — noted, acceptable |
| 6 | Final: full verify.sh (incl. new walk steps) ≥ all gates, coverage ≥95%, docs (README/CHANGELOG/AGENTS.md/deferred-work), commit | lead | **done** | verify.sh 19/19 exit 0 at every commit (logs /tmp/verify-{card1,card2,card3,ico,animals,water}.log); AGENTS.md state updated (15 ahead, 888 tests, walk row); ledger closed | desktop objective achieved: FPS movement + forest/stream/house/sky/mountains/animals + editor/demo working + coverage 98.66/95.06 ≥ 95 + full validation before every commit |
| 7 | **Android lane** (decision 2026-12-12: after desktop cards; user picked "add after desktop") — `rustup target add aarch64-linux-android`, NDK cross-build (NDK 27–30 present at $ANDROID_HOME), APK harness (android-native-activity + android_main + with_android_app — winit 0.30 path verified via docs), touch FPS controls, on-device evidence (Vulkan, Adreno 640) | lead + impl-android | recon done — **Card A in progress** | Card A: target ✓ installed (into PINNED 1.100.1 toolchain — trap: stable toolchain is a separate install without the target; don't prepend stable bin when building Android), cargo-ndk 4.1.2 ✓, cross-build **159 crates compiled** (wgpu/wgpu-hal/cpal/notify ✓) — sole failure: android-activity 0.6.1 needs `native-activity` feature, which plain `-p rusty` doesn't enable → card B fixes via walk's winit feature. Logs /tmp/android-build-rusty{,2}.log | Recon verdict FEASIBLE-WITH-WORK: all deps cross-compile (vendored evidence), rusty has zero platform cfg gates, touch→InputState seam all public (set_gamepad_axis/mouse_delta/Key::Space), packaging = cargo-ndk + manual aapt2 (build-tools 37 present, debug keystore present). Device: Android test device, API 36, Vulkan 1.1, 4K pages → NDK 28. Card B: walk cdylib+lib name "main"+android_native_activity feature+android_main+with_android_app+touch module. Card B **committed afe9840** (19/19; libmain.so `T android_main` verified). Card C **ON-DEVICE VERIFIED**: tools/make_android_apk.sh + examples/walk/android/AndroidManifest.xml; APK 4.96MB installed on Android test device (pid stable, no crash), screencap shows the full world (floor/sky/mountains/trees/house/animals/crosshair, landscape), two frames 4s apart differ = live sim |

## Rules for this campaign

- Every commit: `./verify.sh` full run passes in the same turn (goal rule).
- Coverage gates stay ≥95% lines (rusty lib incl. new player.rs).
- New Feature variants: none expected; if added, gate-test lists move same turn.
- One writer per tree; implementer and verify never overlap.
- Escalate to user after two consecutive failed fixes on one finding.

## Prior work (pre-campaign)

| # | task | lane | status | validation cmd + result | blockers/notes |
|---|------|------|--------|------------------------|----------------|
| 0 | Session init: skills loaded, ledger created, subagent removed | lead | done | `git status` clean; rustc 1.100.1; subagent skill deleted 2026-12-12 | branch `perf/frame-assembly`, 8 ahead of `main`, verify 18/18 |
| 1 | Deep project review (3 explorers) + write AGENTS.md | explore-rusty / explore-build / explore-docs → lead | done | Lead spot-verified: features.rs implemented lists (9/10), art/tests.log 844 passed 0 failed, coverage 98.62%/95.09%, verify.sh FAST only gates coverage, 6 shader modules | AGENTS.md written at repo root; docs-staleness list in it |
| 2 | Detailed self-review of AGENTS.md + tasks.md | lead | done | Re-verified every line ref: lib.rs:54-67, renderer.rs:126/319/1664/188, engine.rs:205-212/234, backend.rs:160, architecture.md:40-42, ADR-0009, README badge 837, deferred-work.md:22, font.rs:3, texture.rs:6, 18 verify steps, 3 worktrees, per-crate test sum=844 | 3 inaccuracies found+fixed: test-count breakdown (rusty-only vs workspace), --fast wording (coverage block incl. clean), verify.sh log wording (captured gates only) |
| 3 | Commit AGENTS.md + tasks.md | lead | done | `6b6a38e` docs: add AGENTS.md agent guide and work ledger (2 files, +318) | HANDOFF.md left untracked deliberately |
| 4 | Rules: `dev-practices` skill created + reviewed (2 fixes: canonical solution ladder, accessibility bullet); goal rev 2 added **mountains** to card 3; notice sent to impl-player | lead | done | cross-checked vs pinned hard rules (all 8 reflected), agent-orchestration, software-development — no contradictions; skill file edited in place | global AGENTS.md §Software development now points to dev-practices; stale subagent section in global AGENTS.md flagged to user, awaiting decision |
## Campaign 3: modularity + import + background render + vegetation (goal-449cc1de, active 2026-12-13)

Recon (Lead, verified): plugin seam complete (plugin.rs 363L: Plugin trait +
App{system,render_pass,asset_loader,scene_format,physics_backend,audio_backend,
set_feature} + PluginRegistry + Engine.plugins/build_plugins/update_plugins);
gltf.rs parse() DISCARDS images (`_images`) and materials unmapped; texture.rs
procedural-only (no file/png load); offscreen target + headless exist
(renderer.ensure_offscreen, bench mode) but no public capture API; vegetation
= demo-local scatter only (no rusty module).

| # | task | lane | status | acceptance | notes |
|---|------|------|--------|------------|-------|
| V1 | Texture import from files — png loader into LoaderRegistry + AssetServer file-texture path (sRGB, mips) + hot-reload integration | agent-20 | **done — committed `13b2710`** | Lead re-ran: fmt ✓ clippy ✓ rusty **736/0** ✓ asset 5/5 ✓ verify **20/20** ✓ | red "no loader for .png" recorded; Material stays TexId-only (no dead seam); has_alpha bug fixed; canonical-path cache key (macOS /tmp) |
| V2 | glTF import completion — images→textures, materials→scene entities via graph.rs | agent-21 | **done — committed `1eff088`** | Lead re-ran: fmt ✓ clippy ✓ rusty **744/0** ✓ gltf 6/6 ✓ verify **20/20** ✓ | gltf's own decoder + to_rgba8 widening; Bytes name-keyed texture seam; GltfMaterial + graph import extended (MeshHandle.material = texture handle for the deferred renderer seam) |
| V3 | Background/offscreen render — public render_offscreen(view,size)+capture-to-file API; headless parity | agent-22 | **done — committed `e2387d9`** | Lead re-ran: fmt ✓ clippy ✓ rusty **748/0** ✓ offscreen 4/4 ✓ verify **20/20** ✓ | view param (renderer holds no scene state); swapchain format + readback BGRA→RGBA; byte-identical parity; resize restarts TAA ramp for determinism |
| V4 | Procedural vegetation — rusty::vegetation: seeded gen (trees/grass/rocks) + terrain scatter + wind sway; demo landscape uses it | agent-23 | **done — committed `c84f506`** | Lead re-ran: fmt ✓ clippy ✓ rusty **757/0** ✓ demo 14/14 ✓ verify **20/20** ✓; wide-preset byte-identity control | wind in separate scene_wind.wgsl (scene.wgsl math perturbed off-frames on Metal — 29 bytes); merged meshes (no instancing seam); local demo scatter removed |
| V5 | Plugin end-to-end — example plugin crate (render pass + asset loader) + editor plugin panel + docs | agent-24 | **done — committed `0e8db08`** | Lead re-ran: fmt ✓ clippy ✓ workspace **1011/0** ✓ verify **21/21** ✓ | plugin_demo gate added (20→21); editor dev-dep path-only; panic-in-build semantics tested+documented, no engine change |
| V6 | Final docs/ledger/verify/commit | lead | **in progress** | AGENTS.md state/gates/shaders/test-layout refreshed; ledger close | docs-only delta; full verify then commit |
| V7 | Demo landscape on open-source glb models (forest.glb KayKit CC0 + nature.glb Kenney CC0, vendored in assets/models with their CREDITS.md): seeded terrain-aware placement, TexId materials per kind (renderer material seam deferred), evidence+tests | agent-25 | in-progress | ≥24 trees/≥12 rocks/≥200 grass/≥6 bushes placed; non-black+deterministic; node-selection test; verify 21/21 | assets already downloaded (untracked); CREDITS.md kept verbatim |

## Campaign 4: photoreal push (goal-e5c48ce3, active 2026-12-13)

| # | task | lane | status | acceptance | notes |
|---|------|------|--------|------------|-------|
| W1 | Renderer seam: glb textures + vertex colors bind to imported meshes — material texture override (bytes/file per slot) + vertex-color attribute (default white ⇒ byte-identical); gltf COLOR_0 + images wired | agent-26 | **done — committed `8d632d5`** | Lead re-ran: fmt ✓ clippy ✓ workspace **1020/0** ✓ verify **21/21** ✓ | Vertex 44→60 B (color@44); OverrideSpec + bindings 14/15; cube/wide/walk cmp byte-identical; landscape ±1–2/255 on 0.07% px = Metal codegen shift from any fs_main change (bisected; in-suite identity control governs) |
| W2 | Demo landscape per-kind material tuning + closer camera pose (demo-only) | agent-27 | **done — committed `0f48427`** | Lead re-ran: fmt ✓ clippy ✓ workspace **1023/0** ✓ verify **21/21** ✓ | colors via demo bake (GltfMesh.colors → Vertex::colored); forest override texture native res; probes 0→95 px / 48→149 rows; other presets cmp-identical; findings: forest.glb image is a tint ramp (documented), shadow cracks near eye (backlog), dune splats (W3) |
| W3 | CC0 PBR terrain textures (Poly Haven/ambientCG grass/rock/dirt/snow albedo+normal 1k) wired into splat layers via W1 seam; vendored with credits | impl-w3 | pending | splat layers sample file textures; determinism; verify 21/21 | textures, not models; credits file |
| W4 | Build + run + screenshot + show; docs/ledger sweep | lead | pending | verify 21/21; show image | |
