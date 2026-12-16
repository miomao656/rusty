# Changelog

All notable changes to this project are documented here. The format follows
Keep a Changelog; the versioning follows SemVer.

## [Unreleased]

- **v0.1.0 released (2026-12-16)** — tag `v0.1.0` on `848bb82`; release workflow run
  `49821078639` green on both jobs (Linux x86_64 + macOS arm64 archives);
  GitHub Release `v0.1.0` published with
  `rusty-0.1.0-linux-x86_64.tar.gz` and `rusty-0.1.0-macos-arm64.tar.gz`
  attached. See `docs/platforms.md` first-tag record.

### Changed

- **GPU particle path: one command buffer + one submit per frame for all GPU
  ember columns (the Android test device perf follow-up)** — `GpuSim::encode_step` and
  `GpuSim::encode_expand_quads` encode into a caller-supplied encoder (the
  one-shot `step` / `expand_quads` stay as wrappers), and
  `GpuSim::submit_batch(device, queue, dt, camera, sims)` encodes every
  sim's step (when `dt > 0`) and expansion into ONE command buffer and ONE
  submit. The demo's four ember columns previously cost one submit per sim
  per step plus one per expansion (8 submits/frame) — the recorded likely
  cause of the Adreno 640 reading of ~37 ms/frame with GPU embers vs ~16 ms
  with CPU embers. `Demo::simulate` now accumulates `pending_gpu_dt`; the
  batch runs in `upload_particles` and the once-per-simulated-second alive
  readback follows the submit (`dt == 0` on a paused redraw expands without
  stepping). Bit-identical particle state and quad bytes vs the one-shot
  path (`coverage_gpu_particles_draw` +1 test); demo tests unchanged. The
  Android test device was not attached in this session, so no new device measurement is
  claimed — the cheaper-dispatch route recorded in `docs/deferred-work.md`
  is what closed, not an adaptive-selection policy. Validation: workspace 1338→1342/0 (+2 mesh tests, +1 textures test; `coverage_custom_shader_instancing` 7 unchanged with its mesh-armed expectation moved; `coverage_gpu_particles_draw` 9→10); fmt + clippy `-D warnings` + build green in a Linux CI job `[ci-job]` (exit 0); GPU tests on macOS (`macOS` — the `Linux CI image` image has no Vulkan ICD/Xvfb, an image gap reported this session); full `./verify.sh` 21/21 exit 0 (macOS job `[ci-job]`); coverage rusty LINES 96.61% / REGIONS 97.40%, editor LINES 95.14% / REGIONS 95.56% (art logs)

- **PRNG-32: the GPU particle emission RNG is xorshift32 — `GpuParticles`
  needs only compute again (Android test device/Adreno can run GPU embers)** — the
  particle compute shader's emission state was `u64` xorshift64, so
  `GpuParticles` required `caps.compute && caps.shader_int64` (P-INT64)
  and the demo's embers fell back to CPU on adapters without
  `SHADER_INT64` (Adreno Vulkan on the Android test device). Fix: the RNG is
  xorshift32 (`x ^= x << 13; x ^= x >> 17; x ^= x << 5`, output
  `(x >> 8) / 2^24` — the same 24-bit fraction mapping as before), seed
  `0x2545_F491` (the low 32 bits of the old xorshift64 seed, provenance
  kept visible), `EmissionState` stays 16 B (`cursor`, `emit_accum`,
  `rng: u32`, `pad: u32`) mirrored in `particles.rs` and
  `particles.wgsl`; three draws per spawn, same order, so CPU≡GPU parity
  is preserved (proven slot-for-slot on Metal, `coverage_compute.rs`).
  `Feature::GpuParticles::requires` is `caps.compute` again, `GpuSim::new`
  returns `GpuSim` (non-Option) and `gpu_particles_supported` is gone;
  `Capabilities::shader_int64` stays as an informational **adapter** fact
  (populated from `gpu.adapter.features()`, the demo caps evidence keeps
  `int64=`) and `Gpu::new_with_msaa` no longer requests `SHADER_INT64`
  (no shader uses 64-bit integers — pinned by a new test over all 18
  shader sources). The demo takes the GPU particle path on
  `engine.caps.compute` alone; the integration rule is `particles=gpu`
  iff compute. Pixel churn is expected and bounded: the RNG stream shift
  moves particle positions/lifetimes, so `particles.bmp` (CPU plume) and
  the four courtyard demo BMPs with plumes in frame change (2753/444/
  1508/1508 px, max Δ ≤133, deterministic — manual capture ≡ verify
  capture); the other 9 BMPs (walk, animation, cube, raytracing,
  plugin_demo, editor, demo-landscape, demo-pool, bench-not-captured)
  are byte-identical. Tests: golden xorshift32 sequence pin + WGSL-mirror
  pin + no-`u64`/`i64` shader pin (particles.rs), gate test flipped to
  the Android test device shape (compute + no int64 → GpuParticles **active**),
  `coverage_core` poor fixture follows, demo `particle_path_name`
  compute-only matrix + integration rule; workspace 1336→1338/0, demo
  28 unit + 24 integration; coverage rusty LINES 96.58% / REGIONS
  97.39%, editor LINES 95.14% / REGIONS 95.56%; verify 21/21. The demo
  APK builds (`/tmp/demo-rng32.apk`) and its Android test device run is the device
  proof: `caps … compute=true int64=false`, `particles=gpu embers=288..680
  dust=600 anim=banner … skinning=gpu`, `shadows=ortho(2048x2048,on)`,
  physics/cull/light-grid/post active, 11 s of evidence and a courtyard
  screenshot, no panic — the int64-less Adreno runs the GPU embers.
  Measured tradeoff on that device: GPU embers cost ~37 ms/frame versus
  ~16 ms/frame with the CPU-ember fallback (same scene, P-INT64 APK);
  the GPU path is proven correct but slower on the Adreno 640 at this
  load — recorded for an adaptive-selection follow-up.

### Added

- **A2-exclusions: the last two custom-shader exclusions are closed** —
  (a) `PRELUDE_TEXTURED` now exposes the terrain splat slots (group 1
  bindings 4..=13: the four albedo + four normal layer pairs, the weights
  texture and the 80-byte `SplatParams` block) and
  `material_albedo`/`material_normal` reproduce `scene.wgsl`'s full
  override → splat → plain branch order: the splat branch samples the
  weights at the raw UV and the layers at `splat.uv_scale`, blends the four
  tinted layers without `material.tint`, and returns the weighted-sum
  tangent normal un-normalised. A textured lit custom shader matches the
  standard splat material **0 differing bytes** (`coverage_custom_shader_textures`
  6→7 tests; plain control differs by >500 bytes so the match is not
  vacuous). (b) Opaque custom-shader draws now ride the GPU mesh-shader
  path: `MeshPass` keeps its module + pipeline layout and builds a
  per-shader mesh variant whose fragment stage is the custom `fs_main` (the
  task/mesh stages stay the built-in ones; `CustomShader.pipeline_mesh:
  Option<RenderPipeline>`, built under the same validation scope, `None`
  where the mesh path was not built). Opaque view draws and non-wind
  instanced entries with a valid handle route through it when the path is
  armed and the draw is unblocked (wind-flagged, transparent and skinned
  custom draws stay raster; past-capacity or missing mesh-data slots fall
  back); frames are pixel-identical to the raster custom path and the mesh
  report counts them routed (`coverage_mesh` 4→6 tests;
  `coverage_custom_shader_instancing`'s mesh-armed expectation moved from
  counted fallback to routed, pixels still identical to mesh-off).
  Validation: workspace 1338→1342/0 (+2 mesh tests, +1 textures test; `coverage_custom_shader_instancing` 7 unchanged with its mesh-armed expectation moved; `coverage_gpu_particles_draw` 9→10); fmt + clippy `-D warnings` + build green in a Linux CI job `[ci-job]` (exit 0); GPU tests on macOS (`macOS` — the `Linux CI image` image has no Vulkan ICD/Xvfb, an image gap reported this session); full `./verify.sh` 21/21 exit 0 (macOS job `[ci-job]`); coverage rusty LINES 96.61% / REGIONS 97.40%, editor LINES 95.14% / REGIONS 95.56% (art logs)

- **DEMO-ANDROID: the demo showcase gains an Android APK path** — the
  demo crate splits walk-style: the application moves from
  `examples/demo/src/main.rs` to `src/lib.rs` (`[lib] name = "main"`,
  cdylib + rlib) behind a thin desktop `src/main.rs`, so the Android
  build links the same source as `libmain.so` entering through
  `android_main` → `rusty::platform::run_android` with the flagless
  `Args::defaults` shape (windowed, the default courtyard/`wide`
  preset — the device proof for GPU skinning, GPU particles and the
  fitted shadow map). `Args::defaults` is now the parser's single
  source (a pure `parse_from` core the env parser wraps; unknown-arg
  exit 2 and every flag unchanged), the windowed `App` construction is
  one shared `App::new` for both entries, and desktop behavior
  (evidence lines, pixels) is unchanged. New
  `examples/demo/android/AndroidManifest.xml` (`com.example.rusty.demo`,
  label `rusty demo`) mirrors walk's, and `tools/make_android_apk.sh`
  generalizes to `--app walk|demo` (default `walk`, default out
  `/tmp/<app>.apk`; the historical one-arg form still means walk +
  that path, with `-h/--help` usage). Tests: demo unit 27→28
  (`default_args_match_the_flagless_desktop_parse` pins flagless-parse
  ≡ `Args::defaults` ≡ the Android args on every target), integration
  24 unchanged; workspace 1333→1334/0; coverage rusty LINES 96.57% /
  REGIONS 97.37%, editor LINES 95.14% / REGIONS 95.56%; verify 21/21;
  14/14 BMPs cmp-identical to the pre-change baselines. The demo APK
  builds (`com.example.rusty.demo`, NativeActivity launchable, arm64-v8a,
  `android_main` exported from `libmain.so`, zero warnings) and the
  walk one-arg form is re-verified; the demo's device run is recorded
  by the Lead after review.

- **A2-instancing: custom shader materials work on the instanced draw
  path** — the instanced queue stops ignoring `Material::custom_shader`:
  an entry with a valid handle bypasses the mesh path (counted in
  `mesh_report.instanced_fallback` when armed; the table slot record
  stays unused so later mesh-routed slots stay aligned) and draws
  through the custom pipeline with groups 0/1/2/3 bound exactly as the
  scene pipeline (group 3 = the entry's real instance group), so a
  `vs_main` passing `@builtin(instance_index)` to `std_vertex` (or
  `std_vertex_wind`: instance transform, then sway) gets the
  per-instance matrix for free. Opaque materials use the opaque custom
  pipeline; transparent ones (`is_transparent`) use
  `pipeline_transparent` (depth writes off) but remain unsorted in the
  instanced phase — ordinary (non-custom) transparent instanced draws
  keep the legacy scene pipeline (depth writes on, blending on fragment
  alpha). Unknown handles degrade to the scene pipeline unchanged;
  per-instance velocity stays zero and instanced draws stay unculled.
  Proven in `coverage_custom_shader_instancing` (7 tests): a textured
  lit custom shader through 4 translation/rotation/scale instance
  matrices reproduces the standard instanced material **bit-identically**
  (0 differing bytes, 160×96, Sand + point light + IBL), a
  no-instance-vertex control collapses the instances (1407 bytes /
  479 px) and four ordinary `Draw::model` draws match the instanced
  frame at 0 bytes; an unlit striped shader shows its effect across all
  instances (2208 bytes vs standard; both stripe colours in both screen
  halves); a transparent custom cube blends over its backdrop (centre
  R 15.4→187.8 vs opaque control 232.0) and writes no depth (a farther
  opaque instanced draw queued after it paints the centre exactly),
  while the ordinary transparent legacy draw still writes depth (far
  draw occluded, centre unchanged); unknown handles (`u32::MAX`, 999)
  are byte-identical to the plain instanced material; with the mesh
  path armed (Metal) the custom entry counts `instanced_fallback=1`
  with the path idle while the standard entry beside it routes
  (`instanced_routed=1`); and `std_vertex_wind` instanced sways
  (subject-masked 2314 px between t=0.9/2.3) and matches ordinary wind
  model draws at 0 bytes. The old `instanced_draws_ignore_custom_shader`
  test is updated in place to the new routing. All 14 verify BMPs stay
  byte-identical (no example instances a custom material).

- **A2-textures: custom shader materials can sample their material
  textures through the prelude** — `render::custom_shader::PRELUDE_TEXTURED`
  is exactly `PRELUDE` plus group-1 bindings 0/1/2/14/15 (`albedo_tex`,
  `normal_tex`, `linear_sampler`, `override_albedo_tex`,
  `override_normal_tex`) and three helpers that reproduce
  `scene.wgsl`'s plain/override sampling expression for expression:
  `material_uv(uv)` (the material `uv_transform`), `material_albedo(uv)`
  (override-aware sample `* material.tint`; the per-vertex colour
  multiply stays at the call site, as in the scene shader) and
  `material_normal(uv)` (override-aware tangent-space decode, before
  TBN). A textured lit custom shader built on it (`std_vertex` + TBN +
  `shade_lit` + `motion_vector`) reproduces the standard textured
  material bit-identically — proven in `coverage_custom_shader_textures`
  (6 tests: Sand exact match with wrong-UV and Flat distinctness
  controls, uv-transform match vs identity control, per-material
  override match via `add_material_override`, prelude opt-in pin,
  `PRELUDE`-only contract, reserved-name redeclaration rejection).
  `PRELUDE` itself is byte-identical (the two consts share one source
  through an internal concat macro). The terrain splat slots
  (bindings 4..=13) and splat branch are not exposed — splat materials
  keep the standard pipeline; the names above are reserved in
  `PRELUDE_TEXTURED` shaders. Still unsupported for custom draws:
  instancing and the mesh path.

- **A2-wind: custom shader materials can opt into the engine's wind
  sway** — the wind displacement moves into the shared scene chunk as
  `wind_displace(world, wind)` (the whole `material.wind` vec4; callers
  gate on `wind.x > 0.5`, the helper reads `camera.time` — the single
  source of truth `scene_wind.wgsl`'s vertex stage and the custom
  prelude both call, with the original sway arithmetic verbatim, so
  the standard wind frames are byte-identical). The prelude gains
  `std_vertex_wind(inst, input)`: `std_vertex`'s exact body plus the
  gated sway, for a custom material whose `Material::wind(...)` is set
  (routing keeps custom materials on the custom pipeline, so the
  shader applies the sway itself; authors with their own `vs_main` can
  call `wind_displace` directly). `std_vertex` is unchanged. Proven
  bit-identical to the standard wind material in
  `coverage_custom_shader_wind` (6 tests: exact wind match incl.
  wind-off controls, sway over time subject-masked against the
  time-drifting sky, amplitude/frequency response, direct
  `wind_displace` use, draw-model composition, single-source pin).
  Still unsupported for custom draws: instancing and the mesh path;
  shadows do not sway, like the standard wind pipeline.

- **B2-skin-c: the walk and animation examples move onto the GPU skinning
  draw path** — the last CPU-only skinning consumers gone. Both take one
  decision at build time from `engine.caps.compute`: the animation
  character and walk's four animals build a `GpuSkin` over their
  bind-local rest vertices (the exact records the CPU `skin()` oracle
  consumes), register via `Renderer::add_skinned_mesh` under bounds
  inflated from the bind-local AABB (30%/axis + 10% longest + 4 ups —
  the demo banners' formula; the bounds helper is unit-tested in both
  examples, and walk additionally pins that every posed vertex across
  both clips stays inside), and pose per frame with `set_bones` +
  `skin()` only. Draws: animation draws `(skinned_mesh, identity)` in
  the scene and shadow lists through one `draw_mesh()` helper; walk
  carries `model = translation(pos) * rotation_z(yaw)` (one shared
  `world_matrix` helper, rewritten per frame by `Herd::update`) and
  keeps animals out of `shadow_draws` (the documented trade,
  unchanged). The CPU fallback is byte-equivalent where compute is
  unavailable (dynamic mesh + `skin()` oracle; walk's world bake).
  Evidence in both examples: a startup `caps compute=` line (the demo's
  shape) and `skinning=gpu|cpu` on the per-second and final lines;
  integration tests assert `skinning=gpu` iff compute is reported.
  Tests: animation +3 unit (bounds) +1 integration; walk +4 unit
  (bounds formula, posed-animals containment, rest vertices ≡ bind,
  world matrix) +1 integration. Pixel delta (deterministic across
  captures; manual capture ≡ verify capture): `walk.bmp` byte-identical;
  `animation.bmp` 25 px differ (max Δ73, bbox x479–493 y345–366 of
  960×600) — shadow-edge flips only (same-surface shading ratios, no
  silhouette pixels): the character's real bounds now enter the shadow
  fit (its CPU dynamic mesh carried empty bounds, so the fit skipped
  it), and the GPU/CPU pose drift (~1e-4 per vertex from FMA
  contraction; an empty-bounds probe differs from the CPU baseline by
  30 px in the same region) flips a few PCF comparisons at the
  self-shadow boundary. Accepted as the new `animation.bmp` baseline;
  the other 12 BMPs are byte-identical.

- **VID-POST-ROWS: the seven inert post rows are removed from the Video
  settings page** — `video.reflections`, `video.ssao`, `video.fxaa`,
  `video.dof`, `video.bloom`, `video.exposure` and `video.vignette`
  never applied to anything (the demo's post chain is tuned by its
  per-scene `PostSettings` profiles and the `--quality` presets), so
  the fields, rows and setters are deleted from `VideoGroup`. The
  Video page now shows only rows that do something: Fullscreen,
  Vertical sync, Anti-aliasing (MSAA — applies on next launch) and
  Shadows. The post chain is driven by the application through the
  renderer's public post fields and `Renderer::set_quality`, unchanged.
  Compatibility: an older settings file carrying those keys loads
  cleanly and silently drops them (unknown keys are ignored); the next
  save no longer names them. `video.width`/`video.height` keep their
  settable-but-not-persisted behaviour. No rendering change: all 14
  baseline BMPs cmp-identical. Tests: `video_page_rows_are_only_live_settings`
  + `removed_post_keys_are_ignored_on_load_and_refused_by_set` (settings
  unit), `legacy_post_keys_are_dropped_on_load` (coverage_settings).

- **VID-SHADOW-MSAA: `video.shadows` is a live runtime toggle and
  `video.msaa` applies at startup** — `Renderer::shadows_enabled`
  (default on) skips the shadow pass and uploads `shadows_on = 0` in
  the camera block (the former WGSL `pad3` slot, renamed in place;
  the block stays 336 B), so `shadow_attenuation` returns 1.0 before
  sampling — a shadows-off frame is exactly the no-caster frame, and
  custom `shade_lit` shaders inherit the toggle through the same flag
  (the mesh shader's duplicated chunk mirrors it). `Engine::apply_video_settings`
  now drives `video.shadows`; the demo's menu applies it live
  (windowed), and its evidence/overlay lines read `shadows=ortho(WxH,on|off)`.
  MSAA: `Engine::new_with_msaa` / `Gpu::new_with_msaa` take the sample
  count at creation (1/2/4; anything else, including 8x, falls back to
  4 with a log line — 8x is not attempted). At 1 sample the scene pass
  renders directly into the single-sample colour/velocity targets (no
  resolve); 2x is capability-gated on
  `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` plus per-format 2x support
  (the spec guarantees only 1x/4x), degrading to 4 where unsupported
  instead of failing pipeline creation. The demo creates its windowed
  engine with the loaded settings' `video.msaa`, so the menu row takes
  effect on the next launch — honestly startup-only, no fake runtime
  switch. The remaining post rows (`video.reflections`, `video.ssao`,
  `video.fxaa`, `video.dof`, `video.bloom`) stay registry-only; the
  demo's `--quality` presets drive the post chain. Tests
  `coverage_video_rows` 8 + 1 demo unit: shadow quadrant 213.66
  (cast) vs 216.40 (plain / shadows-off, byte-identical), custom-lit
  toggle inherited, camera layout pinned at 336 B with `shadows_on`
  at offset 260, MSAA 1x/2x differ from 4x only at edges (32/29 of
  6144 px, mean ≤0.20), 4x ≡ `Engine::new` byte-for-byte, invalid
  counts fall back to 4. Defaults unchanged: all 14 baseline BMPs
  cmp-identical.

- **A2-lighting: custom shader materials can use the engine's real
  lighting** — the scene lighting now lives in one shared WGSL chunk,
  `crates/rusty/src/render/shaders/scene_lighting.wgsl` (17 shader modules
  plus this chunk, which is not a standalone module): the group(0)
  structs/bindings 0–10 (camera, light block, shadow map/sampler, IBL
  params + cubes + sampler, cluster params/lights/lists),
  `cluster_depth_to_slice`, `shadow_attenuation`, `fog_amount`,
  `screen_uv`, and the new
  `shade_lit(albedo, world, normal, light_uv, roughness, metallic, emission) -> vec3<f32>`
  carrying the exact lit-fragment sequence (IBL/hemisphere ambient, sun
  lambert + specular, clustered-or-forward point lights, the caller's
  emissive term, shadow modulation, fog). `scene.wgsl`/`scene_wind.wgsl`
  are assembled as chunk + file in `renderer.rs`; the custom-shader
  `PRELUDE` starts with the same chunk, so a custom fragment shader
  calling `shade_lit(material.tint, input.world, normalize(input.normal),
  input.light_uv, material.roughness, material.metallic, emissive_term)`
  is lit exactly like a standard material and can still add its own
  terms (or declare the material group's texture bindings itself). No
  custom lights beyond the engine's, and wind/mesh/instancing still do
  not route custom draws. Tests `coverage_custom_shader_lit` 7: exact
  plain-branch reproduction is byte-identical to the standard material
  (0 differing bytes in a sun + point-light + shadow-caster + IBL scene);
  the simple tint/geometric-normal pattern matches within the Flat
  normal map's TBN tilt (measured max 20/255, mean 1.56 bytes
  frame-wide); rim add-on (add-only: 0 darker bytes), roughness-driven
  specular, shadow/point-light/IBL following, transparent-pass lit
  blending, and the prelude/chunk pin. The refactor moves no pixel: all
  14 baseline BMPs stay cmp-identical and `plugin_demo`'s unlit shader
  is untouched.

- **B2-part-b: the demo's embers draw through the GPU particle path** —
  `Demo::new` decides once from `engine.caps.compute`: on a
  compute-capable adapter each brazier column's embers run on a
  `GpuSim` (initial burst `emit(origin, Vec3::Z, 1)` as the CPU path
  does), its quad buffer registers once via
  `Renderer::add_gpu_mesh(sim.quad_buffer(), &sim.quad_indices(),
  ember_bounds(origin))` with bounds derived from `ember_settings`
  (`speed·lifetime + ½|gravity|·lifetime² + size_start` ≈ 255 ups a
  side — drag only shrinks travel, so the cull never hides the plume),
  `upload_particles` expands the quads against the live camera each
  frame, and the four meshes draw at identity through one shared
  un-tinted Sand material so the expansion's smooth per-particle
  colour/alpha-over-life ramp carries the fire (replacing the three
  quantised age buckets and their near-death step). The dust field
  stays on the CPU bucket/dynamic-mesh path in the same frame — in
  GPU mode `sims` holds only the dust `ParticleSim`, its bucket meshes
  sized for the dust count alone — and without compute no `GpuSim` is
  created and every system stays on the pre-existing CPU path,
  byte-identical. Ember draws never join `shadow_draws`, so the
  shadow fit is untouched. The GPU alive count is read back on the
  evidence cadence only (a per-simulated-second refresh in
  `simulate`, again at print time; the overlay reads the cache),
  never per frame. Evidence gains `particles=gpu|cpu` on the
  per-second and final lines next to the existing ember/dust counts
  (slot-equal to the CPU reference). Pixel deltas vs
  `/tmp/baseline-partb/` (960×600, 240 frames, deterministic across
  captures): only the ember plumes move — wide 2 339 px maxΔ54
  (bbox x328–551 y226–288; md5 `b567d95d…` → `38bdc818…`), overlay
  identical to wide (md5 `4867bb60…` → `374b034d…`), colonnade
  3 312 px maxΔ62 (x617–748 y127–257; `d388b42b…` → `c2ca87df…`),
  nopost 446 px maxΔ68 (x338–541 y236–279; `c2a476af…` →
  `dba0b7e0…`); pool and landscape are cmp-identical (no plume in
  frame; the dust pixels there prove the CPU dust path unchanged —
  had the shadow fit moved, pool would have shifted everywhere as in
  B2-skin-b). Tests: demo unit +3 (`ember_bounds` derivation pinned
  against the settings, `particle_path_name` mapping, courtyard
  construction branching + step/upload/draw smoke on whichever path
  the adapter supports) and the integration animator test now asserts
  `particles=gpu` iff the caps line reports compute (cpu iff not) on
  the per-second and `final=` lines.

- **B2-part-a: GPU particle draw path (engine)** — `GpuSim`'s compute
  state now expands into camera-facing `Vertex` quads the renderer
  draws as an ordinary mesh, so GPU particles are no longer
  compute-only. New `shaders/particles_draw.wgsl` (`expand`, one
  invocation per slot, `@WORKGROUP_SIZE@`-substituted like
  `particles.wgsl`) writes 4 vertices per slot in fixed slot order
  (15 floats/vertex in `Vertex` order, 60 floats/240 B per slot):
  live slots mirror the demo's quad construction exactly (age from
  life/max-life clamped, size `mix(size_start, size_end, age)`, demo
  corner/uv order, normal toward the eye, tangent = right) with a
  smooth per-particle colour ramp incl. alpha (vs the demo's three
  age buckets — the vertex colour multiplies albedo incl. alpha in
  `scene.wgsl`, so opaque materials cut out only near alpha 0 and
  blended materials fade; there is no additive pipeline, blending
  comes from the material); dead slots write four finite degenerate
  vertices at their stored position (zero-area, no stale data).
  `GpuSim` gains `expand_quads(&Camera)` (own encoder/submit like
  `GpuSkin::skin`; never modifies particle state, callable any
  number of times between steps, must run after emit/step before
  drawing), `quad_buffer()` (`VERTEX|STORAGE|COPY_SRC`,
  `max_particles × 240 B`, also the readback seam for tests),
  `quad_indices()` (static `[base, base+1, base+2, base, base+2,
  base+3]` per slot) and `max_particles()`. `Renderer::add_gpu_mesh`
  registers any caller `VERTEX`-layout GPU-rewritten buffer as a
  non-skinned mesh (index buffer from the caller's slice, empty
  indices ⇒ no-op draw, no CPU mirror, no mesh-data group ⇒ the
  mesh-shader path falls back to raster and RT skips it like the
  skinned path); buffer rewrites are picked up next frame with no
  renderer call, and the caller-supplied `bounds` drives culling +
  shadow fit (a too-small bounds culls the draw when culling is on).
  `Feature::compute_only()` is removed entirely — no feature is
  compute-only any more (guard tests in `features.rs`,
  `coverage_core`, `coverage_render` updated same turn; the 19-item
  implemented list is unchanged). Tests:
  `coverage_gpu_particles_draw` 9 — vertex readback vs a CPU
  reference expansion (max pos/colour diff 0.0, normal 6e-8),
  GPU-expanded vs CPU-expanded mesh frames bit-identical
  (mean_abs_diff 0.0, 0/12288 differing pixels), empty-sim
  byte-identical control, move-between-frames, depth test against
  an opaque cube, cull-by-bounds (exercised: `cull_supported=true`
  here), index/buffer contract, expansion-never-clobbers-readback,
  empty-indices no-op. Examples untouched (demo wiring is the next
  card), so all 14 BMPs are unchanged.

- **A2-blend: custom shader materials join the transparent pass** —
  each registered custom shader now builds two pipeline variants from
  the one module under a single wgpu error scope (a validation error in
  either still returns `Err("custom shader '<name>': …")` and registers
  or replaces nothing): the opaque-phase pipeline plus a transparent
  variant mirroring `scene_transparent_pipeline` exactly (depth writes
  off, `LessEqual`; same targets/blend/vertex layout/layout/MSAA/
  pipeline cache), stored as `CustomShader::pipeline_transparent` and
  rebuilt together on replace-by-name. Routing follows the material
  alone: a valid custom draw whose material `is_transparent`
  (`blend`/alpha<1/tint alpha<1, predicate unchanged) joins the sorted
  transparent pass — back-to-front by model translation, shared with
  ordinary transparent draws — through the custom transparent pipeline
  (the WGSL fragment alpha is the blend alpha, depth writes off,
  skipped in the depth pre-pass), while opaque custom draws stay in the
  opaque phase exactly as before. `has_custom` and `has_transparent`
  both keep bypassing the cull's indirect records; unknown/out-of-range
  handles still forward (to the scene transparent pipeline when the
  material is transparent); skinned draws still ignore custom shaders.
  Tests: `coverage_custom_shader` 9→14 — the old
  `custom_shader_ignores_blend_flag_for_routing` updated in place to
  `transparent_custom_draw_is_skipped_by_the_depth_pre_pass` (SSAO
  annulus, opaque-custom differential control), plus
  `transparent_custom_draws_blend_back_to_front_in_any_order`,
  `opaque_custom_material_still_renders_in_the_opaque_phase`,
  `custom_transparent_draw_sorts_with_ordinary_transparent_draws`,
  `unknown_custom_handle_transparent_material_still_uses_the_scene_transparent_pipeline`
  and `invalid_shader_still_errors_and_registers_nothing`. Pixels:
  `plugin_demo`'s `tint_stripes` is opaque and no example uses a custom
  transparent material, so all 14 BMPs are unchanged.

- **B2-skin-b: demo banners skin on the GPU when compute is available** —
  both courtyard banners now build a `GpuSkin` over their local bind pose
  (`set_rest`/`set_weights` once), register it via
  `Renderer::add_skinned_mesh` with bounds inflated from the rest AABB
  (30% of each axis extent + 10% of the longest extent + 4 ups/side, so the
  flat strip's Y bend is covered), and pose per frame with
  `set_bones` + `skin()` only — no CPU `skin()`, no vertex bake; the mount
  transform rides in `Draw.model` for the scene and shadow draws alike.
  The path is chosen once in `Demo::new` from `engine.caps.compute`
  (`skinning=gpu|cpu` in the evidence line); without compute the previous
  CPU dynamic-mesh path runs unchanged. The walk/animation examples stay
  on the CPU reference. Tests: demo integration asserts `skinning=`
  matches the caps line's `compute=` (gpu on compute-capable adapters, cpu
  where there is none) on the per-second and final lines, plus unit tests
  for the bounds inflation and the `(mesh, model)` draw selection.
  Pixels: with the shadow fit held neutral the GPU captures are
  byte-identical to the CPU baseline (wide/pool probed); the registered
  bounds themselves admit the banners into `fit_shadow_matrix` (the CPU
  dynamic meshes carry empty bounds), shifting the shadow texel grid —
  measured vs `/tmp/baseline-skin-b`: wide 7055 px (1.2%, max Δ59),
  pool 14208 (2.5%, Δ76), colonnade 4674 (0.8%, Δ73), overlay 7055 (1.2%,
  Δ59), nopost 2325 (0.4%, Δ72), landscape identical; all other BMPs
  untouched.

- **B2-skin-a: GPU skinning wired into the frame draw path** — `GpuSkin`'s
  record is now the shared 64-byte `SkinVertex` (pos/normal transformed,
  uv/tangent/colour copied through; colour alpha reads 1.0):
  `set_rest(&[Vertex])` uploads full attributes (`set_input` keeps its
  pos/normal-only contract), the output buffer gains `VERTEX` usage plus
  `vertex_buffer()`/`vertex_count()` accessors, and `skinned()`/
  `skin_into` read the new 16-float stride with unchanged semantics.
  `Renderer::add_skinned_mesh(indices, &skin, bounds)` registers the
  compute-output buffer as a normal `Draw.mesh` (empty indices ⇒ no-op
  draw); four skinned pipeline variants (scene, transparent, depth
  pre-pass, shadow) mirror the regular state with
  `skinned_vertex_layout()`. Routing: any skinned draw bypasses the cull's
  indirect records and the mesh-shader path; wind and custom shaders are
  ignored on skinned draws (custom would misread the record — documented
  degrade); the instanced queue does not support skinned meshes; the RT
  path skips them (empty CPU mirror). `Feature::GpuSkinning` leaves
  `compute_only()` (now exactly `GpuParticles`); implemented/active
  unchanged. Tests: `coverage_gpu_skinning_draw` (11) — posed frames match
  the CPU control bit-for-bit (shadow edges: 33/19200 px), plus moving
  bones, model, depth, shadow, transparent, SSAO pre-pass and degrade
  proofs; `coverage_compute` green unchanged. Engine only — no example
  uses the path yet (demo wiring is the next card), all 14 BMPs identical.

- **A12+B11: release workflow + platform matrix decision** (plan §A12/§B11,
  the last open plan lane) — new `.github/workflows/release.yml` (tag `v*`
  push or manual `workflow_dispatch`; pinned SHAs identical to ci.yml,
  `permissions: contents: read`): a Linux x86_64 job (ci.yml's proven apt +
  null-ALSA + `vulkaninfo` setup, release build, offscreen `cube`/`demo wide`
  smoke runs, then packaging) and a build-only macOS arm64 job. New
  `tools/package_release.sh` (POSIX sh; version from `[workspace.package]`,
  `VERSION=` override) stages the 8 release binaries + `assets/` (with
  CREDITS) + `scenes/` + README/CHANGELOG/licences into
  `rusty-<version>-<os-tag>.tar.gz`, failing loudly on a missing binary.
  Artifacts retain 14 days; **no crates.io publish, no automatic GitHub
  Release** — publishing stays manual. New `docs/platforms.md` records the
  matrix: Linux x86_64 gated+released (lavapipe), macOS arm64 dev-verified +
  released, Android arm64 walk APK device-tested (not in the tag release),
  Windows **not supported/verified** (excluded until a runner proves it).
  Honest caveat: the workflow has not run on GitHub yet (first-tag-run watch);
  packaging was produced and smoke-run locally. Tooling + docs only — no
  engine/example code change, no pixel moves.

- **A2: custom shader material seam** (plan §A2) — apps/plugins register
  WGSL by name (`Renderer::register_custom_shader`, wrapped as
  `Engine::register_custom_shader` so a plugin reaches it as
  `app.engine.register_custom_shader(..)`; `custom_shader_handle` resolves
  the name back). The source is `render::custom_shader::PRELUDE` — the
  scene pass's uniform blocks/interfaces copied field for field, plus
  `std_vertex` (the standard vertex path) and `motion_vector` (the scene
  shader's exact velocity formula) — followed by the caller's
  `vs_main`/`fs_main`. The pipeline matches the scene pipeline's layout
  (now stored as `Renderer::scene_pipeline_layout`), targets, depth and
  MSAA. `Material::custom_shader(handle)` selects it; re-registering a
  name replaces its pipeline in place, and invalid WGSL / a missing entry
  point returns `Err` naming the shader (wgpu error scopes, nothing
  registered, no panic). Routing: valid custom draws are opaque-phase
  only (never the transparent pass, even when faded/blended), skip the
  mesh/wind/cull-indirect paths (a custom frame bypasses cull indirect
  like a transparent frame), and degrade to the forward pipeline for
  unknown handles; the instanced queue ignores the handle, and the depth
  pre-pass/shadow pass keep `std_vertex` semantics. `plugin_demo`'s
  `TintPlugin` registers `tint_stripes` in `build` and its cube draws
  through it (evidence `shader=tint_stripes`; `plugin_demo.bmp` is the
  one intentionally changed baseline, all others byte-identical). Tests:
  `coverage_custom_shader` 9 + plugin_demo evidence/registry asserts.
  New `docs/recipes.md` Recipe 4.

- **A11: engine-owned platform entry — Android/desktop event-loop glue in
  `rusty::platform`** (plan §A11) — `run_native(make)` (desktop only:
  `EventLoop::new` → factory → `run_app`) and, on Android,
  `run_android(app, make)` plus the re-exported `AndroidApp`
  (`EventLoop::builder` + `with_android_app` + `build` → factory →
  `run_app`); the factory runs after the loop is built, and errors name
  the failing step (`event loop: …` / `run: …`), the wording the
  examples already printed — migrating changes no log line. The
  `android_main` symbol stays in the app cdylib (walk exports it; the
  manifest's `lib_name` resolves it there, not in `rusty`). `rusty`
  enables winit's `android-native-activity` feature target-gated for its
  own winit dep, so `cargo check -p rusty --target
  aarch64-linux-android` passes alone instead of via walk's feature
  unification (walk's explicit dep kept). Walk (desktop + Android) and
  demo (desktop windowed) now enter through the engine; other examples
  untouched. New `docs/recipes.md` Recipe 3 (Running on Android). Tests:
  platform error-wording 1 (real loops are not unit-testable); Android
  proof = android-target compile checks for `rusty` + `walk`, plus the
  walk APK on the Android test device: `android_main` exported from `libmain.so`, the app
  launched, alive (`pidof`) and printing `walk: t=1s..8s
  pos=(0.0,-0.0,28.0) grounded=true` in logcat, the world rendered on
  screen (screenshot evidence). Getting there exposed and fixed a
  renderer regression — see the Fixed bullet below.

- **A6+B2: honest shadow ceiling + compute-only GPU gate** (plan §A6/§B2) —
  the dead cascade code is deleted (`render/shadow.rs` with `ShadowSettings`/
  `ShadowAtlas`/`cascade_view_proj`, `camera::Cascades` +
  `cascade_light_view_proj` and their tests; the demo's cascade-band overlay
  diagnostic goes with it; the overlay text now reads `shadows=ortho {}x{}
  single_map`. All 14 BMPs stayed byte-identical — the removed overlay
  bands contributed no pixels to the captured preset, verified against
  the old binary). The live shadow pass is documented as
  the ceiling it is: one fitted 2048² ortho map (1024² on Low), PCF,
  front-face culling, casters exactly the app-provided `shadow_draws`, no
  cascades, no distance fade, no point-light shadows. `Feature::compute_only()`
  marks GPU particles + GPU skinning: implemented means the compute pass +
  CPU readback proven against the CPU oracle, not a renderer draw path
  (demo/walk draws stay CPU + dynamic mesh); `implemented()`/`active()`
  values unchanged. Tests: deleted 4 dead-code tests
  (`atlas_layout_packs_four_cascades`,
  `cascade_view_proj_points_the_light_and_centres_the_focus`,
  `cascades_split_monotonically_and_centre_on_the_focus`,
  `shadow_atlas_and_cascade_view_projections`), kept the Frustum half as
  `degenerate_frustum_planes`, added the `compute_only` gate guard in
  `features.rs` (+ `coverage_core`/`coverage_render` asserts); workspace
  1240→1237.

- **B6b: material library wired into the live renderer** (plan §B6 part 2) —
  `MaterialDef::to_material` maps a def onto the runtime `Material` (flat
  white `TexId::Flat` base appended last so slot indices stay stable,
  albedo as tint, clamped roughness/metallic, absolute emissive colour ×
  strength, UV transform, `Blend` ⇒ the sorted transparent pass, texture
  overrides by asset name), registered through `Renderer::add_material_def`
  (names resolve via `AssetServer::find`; missing ⇒ `Err` naming def +
  texture) and the `Engine::add_material_def`/`add_material_library`
  wrappers; `MaterialLibrary::load`/`save` RON file wrappers join
  `to_ron`/`from_ron`. Runtime `Material` gains default-identity `blend`,
  `emissive_rgb` and `uv_scale`/`uv_offset`; `MaterialUniform` grows
  `emissive_rgb`/`uv_transform` vec4s after `wind` (64→96 bytes, every
  earlier offset unchanged), mirrored in both scene shaders — the
  defaults reproduce the legacy emissive/UV math bit-exactly, and all 14
  verify BMPs stay byte-identical. Mask keeps the shader's fixed 0.02
  alpha-test (a def has no cutoff field); a def's alpha rides `tint[3]`.
  Tests: `coverage_material_library` 9.

- **A3: async asset decode queue for file textures** (plan §A3) —
  `AssetServer::load_file_texture_async`/`load_file_image_async` register a
  slot and return a valid handle immediately (canonical-path cache, exactly
  like the sync pair), spawn one worker thread per prefetch running the same
  `read_png` decode on a background thread, and hand out
  `texture::placeholder()` pixels (4x4 magenta/black checker) until the job
  is collected. `poll_async` (non-blocking, per frame) and
  `wait_async(handle, timeout)` (blocking; collects other completions on the
  way; already-ready ⇒ `true`, unknown/failed/timeout ⇒ `false`) install the
  decoded bytes as a plain file texture, so the usual `texture()`/hot-reload
  paths apply afterwards; the GPU upload stays the app's step
  (`assets.texture(handle)` → `Renderer::add_material_override`), proven
  next-frame by `coverage_asset_async` (placeholder frame → wait → re-upload
  → green-dominant frame). Failures are sticky per server: the slot keeps the
  placeholder, `async_error` names the path/problem (sync-loader wording),
  later sync/async loads of the same canonical path return the same handle,
  and `poll_async` reports successes only. Pending is deterministic — a
  finished worker still reads pending until collected — and dropping the
  server under a running worker is safe (its send simply fails). Only
  file-texture decode is async; mesh and sound import stay synchronous. The
  sync loader, cache, and hot reload are unchanged; no new dependencies
  (`std::thread`/`std::sync::mpsc` only), no pixel moves. Tests:
  `coverage_asset_async` 10.

- **A9+A4: recipes — gameplay loop + dynamic/streaming meshes, proven
  end-to-end** (plan §A9 + §A4) — new `docs/recipes.md` (linked from the
  README docs list) teaches the two patterns with snippets that use the
  same calls as the new executable proof
  `crates/rusty/tests/coverage_recipes.rs` (2 tests): input (held/edge/
  text/gamepad/touch) → `schedule_system` → dynamic body + sensor pickup
  (`Started` pair by engine handle) → `play_sfx` recorded on the audio
  seam → `render::ui` button over `OverlayCmds` rendered via
  `render_view_with_overlay` → `World::to_ron`/`from_ron_with` and
  `Settings::to_ron`/`from_ron` byte-identical round-trips; and
  `GpuMesh::dynamic` allocated once, rewritten per frame
  (`update_vertices`/`update_indices`/`set_index_count`), drawn at
  identity — the rendered cube follows two rewrites. Measured limit,
  documented in the recipe: kinematic-position-based bodies emit no
  collision events against fixed colliders in rapier 0.36 (verified
  against raw `rapier3d` with `set_next_kinematic_position`, no wrapper
  involved), so event-driven triggers use a dynamic body and kinematic
  bodies stay on the character-query path. Docs + tests only; no engine
  code change, no offscreen pixel moves.

- **A5b: ECS world snapshot save seam — `World` ↔ RON** (plan §A5 part 2) —
  `World::to_ron` writes a versioned RON document (`WorldSnapshot`,
  `WORLD_SNAPSHOT_VERSION` = 1: per entity, `(name, component RON)` pairs
  sorted by name plus a parent index into the snapshot's entity list) in
  canonical order — entities keyed by their sorted component list,
  tie-break entity index — so the output is independent of archetype,
  spawn and insertion order and deterministic across calls.
  `World::from_ron` restores a fresh world with the built-in component
  types registered; `from_ron_with` takes a registration closure for custom
  components, which join via `World::register_component::<C>("Name")`
  (recording type info, snapshot name and RON parser; the built-ins' half
  is factored into `register_builtin_types`). Loading validates the whole
  snapshot before building anything: malformed RON, version 0, newer
  versions, unknown components, duplicate component entries, unparsable
  component RON and out-of-range or self parents each fail by name (entity
  index + component/field); a missing `version` defaults to 1.
  `World::component_names` lists an entity's sorted component names.
  Honest scope: ECS components + parent links only — not the scene graph
  (`Engine::save_scene`/`load_scene` cover nodes) and not rapier bodies or
  other non-ECS state, which a game re-binds after loading a snapshot it
  saved next to its scene. Restored handles are fresh (resolve entities by
  their `Name` component); unnamed components are skipped by `to_ron` and
  a dangling parent is written as none. Tests: `coverage_world_save` 12.
  No offscreen pixel moves.

- **B7: engine terrain collider helper — Heightfield → trimesh strips through
  the physics seam** — `Heightfield::collider_trimesh()` returns the whole
  surface as one `(vertices, indices)` pair and `Heightfield::collider_strips(rows)`
  partitions it into row strips (a triangle joins the strip of its lowest
  vertex row; indices remapped per strip, mesh winding preserved, every mesh
  triangle in exactly one strip). `RapierWorld::add_trimesh` inserts a static
  trimesh collider from engine-space triangles (degenerate triangles dropped,
  rejected meshes degrade to the empty-ball fallback — valid handle, blocks
  nothing); `PhysicsBackend::add_static` now accepts `Shape::Trimesh` beside
  Box, and `Engine::add_trimesh` dispatches it through the seam (zero centre,
  identity rotation — vertices are world-baked). The demo FPS mode builds its
  terrain colliders from `collider_strips(1)` + `add_trimesh` instead of the
  hand-rolled brush-plane strips (the strip partition and rationale stay in
  the module doc). The new surface is the exact rendered mesh; the retired
  brush-fan surface deviated at isolated points (probe on a demo-like grid:
  mean 0.016 ups, max 17.8 ups over 2304 samples), so the scripted fps walk
  moves 1080.3 ups instead of 1081.7 — still grounded, deterministic, and
  `evidence=ok`. Tests: 5 terrain unit, 4 rapier unit, 1 integration
  (`coverage_terrain_collider`: strips catch a dropped sphere where the
  no-collider control falls through), 1 seams dispatch. No offscreen pixel moves.

- **A10+B10: engine-owned profiler + honest window policy** — `Engine` gains a
  `profiler` (`render::profiler::Profiler`, plus `profiler()`/`profiler_mut()`
  accessors): `frame()` clears the sample list each frame (`Profiler::begin`
  alone does not clear) and records `frame` (whole frame, tick included),
  `simulate` (per fixed step) and `render` scopes; standalone `simulate`,
  `render_view` and `render_view_with_overlay` append to the current set until
  the next `frame()` or `clear()`. The demo and editor keep their own richer
  profilers — this is the engine-level default. Window policy: `Gpu` gains
  `present_mode` (default `Fifo`, previously hardcoded in `configure`) and
  `set_present_mode` (`AutoVsync`/`AutoNoVsync`/`Fifo` always accepted,
  explicit modes checked against the surface's capabilities, headless just
  stores); `Engine` gains `set_vsync` (on = `Fifo`, off = `AutoNoVsync`),
  `set_fullscreen` and `set_cursor_captured` with tracked `fullscreen` /
  `cursor_captured` state, and `apply_video_settings`, which wires the
  `video.vsync`/`video.fullscreen` registry rows live. `video.msaa` stays
  registry-only — the renderer's sample count is fixed at 4x (recorded
  follow-up) — as do the other video rows. The demo applies the video rows at
  startup and on ESC-menu changes (windowed only; offscreen state/evidence
  untouched) and delegates its cursor grab to the engine; walk delegates its
  cursor grab likewise. Tests: `coverage_engine_profiler` (7),
  `coverage_window_policy` (7), 1 demo unit test. No offscreen pixel moves.

### Fixed

- **Mesh-shader path repaired (latent since MSH-1): three real bugs and a
  vacuous test camera** — the mesh-path equivalence test's camera looked
  away from its own boxes (eye (40, -40, 30), yaw 0 → +X; the boxes span
  x ≈ −11..11), so "pixel-identical to raster" had only ever compared sky.
  A camera that actually sees the boxes exposed three bugs, all fixed and
  now covered by that test plus a sky-only control that fails if the
  geometry is off-screen: (a) `render/backend.rs` copied the task-side mesh
  limits but not `max_mesh_workgroup_total_count` /
  `max_mesh_workgroups_per_dimension` (`Limits::default()` zeroes them), so
  the mesh grid the task shader dispatched was clamped to nothing — Metal
  silently drew no geometry; (b) `shaders/mesh.wgsl` read the packed
  60-byte `Vertex` buffer through a WGSL storage struct (which pads
  `vec3<f32>` members to 16 bytes, an 80-byte stride) — now read as a flat
  `f32` array, 15 words per vertex; (c) `MeshPass::sync_table` wrote the
  16-byte records packed at offset 0 while every draw's dynamic offset is
  `slot * TABLE_STRIDE` (256), so every slot past the first read zeroes and
  dispatched no mesh workgroups — now written at `slot * TABLE_STRIDE`;
  plus the mesh fragment caught up with the scene shader (uv transform in
  the plain/override branches, the `emissive_rgb` emissive term, the full
  96-byte `MaterialParams` layout). `mesh_enabled` remains off by default,
  so raster frames and the 21-gate BMP set are unchanged. Validation:
  workspace 1338→1342/0 (+2 mesh tests, +1 textures test; `coverage_custom_shader_instancing` 7 unchanged with its mesh-armed expectation moved; `coverage_gpu_particles_draw` 9→10); fmt + clippy `-D warnings` + build green in a Linux CI job `[ci-job]` (exit 0); GPU tests on macOS (`macOS` — the `Linux CI image` image has no Vulkan ICD/Xvfb, an image gap reported this session); full `./verify.sh` 21/21 exit 0 (macOS job `[ci-job]`); coverage rusty LINES 96.61% / REGIONS 97.40%, editor LINES 95.14% / REGIONS 95.56% (art logs)

- **P-INT64: `GpuParticles` requires `SHADER_INT64`; `GpuSim::new` degrades
  instead of panicking (Android test device device finding, 2026-12-15)** — the first demo
  APK launch on the Android test device (Adreno Vulkan: compute but no
  `wgpu::Features::SHADER_INT64`) panicked at startup: `Gpu::new_with_msaa`
  only requests `SHADER_INT64` where advertised, but nothing recorded that,
  so the demo took the GPU particle path on `caps.compute` alone and
  `GpuSim::new` built the `particles.wgsl` pipelines unconditionally — its
  xorshift64 emission state is `u64` state — hitting a wgpu validation
  error. Fix: `Capabilities::shader_int64` (populated from the device
  features via the new pure `render::particles::gpu_particles_supported`
  helper), `Feature::GpuParticles::requires` is now
  `caps.compute && caps.shader_int64` (`GpuSkinning`/`GpuCulling`/
  `ClusteredLighting` stay compute-only — `skin.wgsl` has no 64-bit
  integers), and `GpuSim::new` returns `Option<GpuSim>` (`None` without
  int64, never a panic). The demo's embers fall back to the CPU
  `ParticleSim` bucket path on such adapters (`particles=cpu`, caps
  evidence gains `int64=`) while GPU skinning still runs. No rendering
  change where int64 exists (the Metal adapter, lavapipe CI): 14/14 verify
  BMPs cmp-identical to the pre-change baselines. Tests: gate matrix
  `gpu_particles_requires_shader_int64` (compute-without-int64 leaves
  `GpuParticles` inactive, the other three compute features active), the
  `gpu_particles_supported` helper unit test, demo `particle_path_name`
  compute×int64 matrix + integration rule `particles=gpu` iff
  `compute && int64`; workspace 1334→1336/0, demo 28 unit + 24
  integration; coverage rusty LINES 96.57% / REGIONS 97.38%, editor LINES
  95.14% / REGIONS 95.56%; verify 21/21. The demo APK builds
  (`/tmp/demo-int64.apk`, `com.example.rusty.demo`); its re-run on the Android test device is the
  device proof: `demo: caps … compute=true int64=false` (Adreno 640,
  Vulkan), `particles=cpu embers=… anim=banner … skinning=gpu`,
  `shadows=ortho(2048x2048,on)`, physics/cull/light-grid/post active, 12 s of
  evidence at ~16 ms/frame, courtyard screenshot, no panic.

- **Release workflow macOS job moves to `macos-15`** (REL-2) — the first
  real `workflow_dispatch` run showed the `macos` job cancelled before a
  runner started: `macos-14` was retired by GitHub on 2026-11-02 (its jobs no
  longer run). `release.yml` now targets `macos-15` (supported until late
  2027); the Linux job's packaging failure from the same run is fixed in
  REL-1 above. Rehearsed on a branch (`workflow_dispatch`, run 49618392829):
  both jobs green end to end (Linux build + cube/demo smoke + package +
  upload; macOS arm64 build + package + upload).

- **Release packaging no longer requires a `scenes/` directory** (REL-1) — the
  first real run of `.github/workflows/release.yml` (`workflow_dispatch`,
  2026-12-15) failed in the Linux packaging step with "missing scenes/ at repo
  root": `scenes/` is runtime output (`demo --save-scene` writes it) and a git
  checkout never contains it, because git cannot track an empty directory.
  `tools/package_release.sh` now requires only the tracked `assets/` tree and
  includes `scenes/` when the caller has one (printing a note otherwise); the
  `docs/platforms.md` artifact description and the README tree say so. The
  Linux release job (build + smoke + package + upload) is re-run to green.

- **The 2x MSAA test is capability-relative (first pushed-main CI fix)** —
  `coverage_video_rows::gpu_new_with_msaa_threads_and_falls_back` asserted
  `Gpu::new_with_msaa(…, 2).msaa_samples == 2`, which holds on Metal but not
  on CI's lavapipe (no `MULTISAMPLE_X2` for the HDR/depth formats, so the
  backend correctly degrades to 4). The test now derives the expectation from
  the new public `effective_msaa_samples(&gpu.adapter, gpu.device.features(), 2)`
  — 2 where honoured, 4 where not — and keeps asserting the 1x threading and
  the invalid-count fallback.

- **A12b: packaged `demo --preset landscape` finds its vendored assets at
  runtime** — the demo resolved `assets/models/*.glb` and
  `assets/textures/*` through compile-time `CARGO_MANIFEST_DIR`, so a
  release binary run off the build machine exited 2. `models::asset_root`
  now resolves the `assets/` root in order: `RUSTY_ASSET_DIR` (when set
  and an existing directory; a missing one falls through), an `assets/`
  beside the executable (the packaged layout), one in the working
  directory, then the compile-time source-tree fallback. The decision is
  a pure helper (`pick_asset_root`) pinned by unit tests; packaged
  `landscape` smoke-runs pass from the extracted archive and from other
  working directories. Repo runs resolve the same files, so no BMP
  moves.

- **Non-mesh adapters (Android/Adreno and any device without
  `EXPERIMENTAL_MESH_SHADER`) panicked at renderer creation** — B1 gave the
  per-draw velocity/params bind-group layout `MESH` stage visibility so the
  mesh-shader path could bind it, but declaring a stage for a feature the
  device did not enable fails `create_bind_group_layout` (irrelevant on
  Metal/CI where mesh shaders are requested; fatal on the Android test device, where the
  walk APK died in `Engine` creation). The visibility is now gated on the
  device's enabled features: `VERTEX | FRAGMENT` always, `MESH` only with
  `EXPERIMENTAL_MESH_SHADER`
  (`render::renderer::velocity_layout_visibility`, unit-tested both arms).
  With the feature enabled the layout is unchanged, so every existing
  frame/BMP stays byte-identical; on the Android test device the walk app now launches and
  runs (logcat `walk: t=… grounded=true`, screenshot captured).

- **B1: `Draw::model` is now applied to raster geometry** — the scene vertex
  stage previously ignored `Draw::model` unless instancing was on, so every
  editor node rendered at the origin regardless of its world transform. The fix
  extends the per-draw uniform block (`DrawVelocity` → `DrawParams`, 256 bytes
  with padding) to carry the model matrix and a `model_on` flag; all four vertex
  shaders (scene, scene_wind, mesh, shadow) now apply the transform when
  `model_on.x > 0.5`. Identity models keep today's byte-identical pixels by
  construction (verified: demo-wide baseline cmp-identical). Per-draw velocity
  offsets are correct in the depth pre-pass and shadow pass (was offset 0 for
  all draws). Shadow draws get their own params slots (buffer widened to
  VELOCITY_MAX_DRAWS + SHADOW_MAX_DRAWS); excess past the cap are skipped.
  Examples that baked world-space vertices (cube, plugin_demo, raytracing) now
  pass `Mat4::IDENTITY` for draws/shadow_draws to avoid double-transforming;
  their stale doc comments updated. TAA test rewritten to detect silhouette
  bbox dynamically and assert centroid motion (proves model-driven motion).
  New tests: `crates/rusty/tests/coverage_draw_model.rs` (translation/rotation
  vs baked geometry tolerance 0, shadow caster model moves its shadow, depth
  pre-pass honors model) and `crates/editor/tests/draw_model.rs` (two RON
  scenes at (0,0,0) vs (5,0,0) render different non-black editor BMPs at
  1280x720; below ~1000 px the dock grid hides the viewport, so 640x480 cannot
  observe it). Baselines: demo-wide and walk stay byte-identical; cube
  (327 px), plugin_demo (29 px) and raytracing (866 px) differ only in the
  ground-shadow region — `fit_shadow_matrix` now uses the caster's world bounds
  instead of bounds × model. Workspace: 1096 tests.

### Changed

- **Trait-object refactor for physics/audio seams** — the engine's `physics`
  and `audio` fields became trait objects (`Box<dyn PhysicsBackend>` /
  `Box<dyn AudioBackend>`), constructed as `RapierWorld` / the built-in mixer
  (or `NullAudio` offscreen) by default. `set_physics_backend` /
  `set_audio_backend` replace the field directly. The SR1/SR2 call-site branches
  collapsed into plain trait-object calls. `PhysicsBackend` gained a `bind`
  method (default no-op) for the built-in world's ECS sync; `RapierWorld` and
  `Mixer` now implement their respective traits. Example-internal utilities that
  need concrete `RapierWorld` access use `Engine::physics_as_rapier()` to
  downcast. The seam is now honest: a set backend owns all physics/audio calls,
  with no divergence between the backend's state and a separate concrete world's
  state. Tests updated to reflect the new architecture (1091 tests pass).

### Added

- **Sorted transparent pass (plan §B6 part 1).** Materials whose `alpha`
  (set through `Material::faded`) or tint alpha is below 1.0 —
  `render::renderer::is_transparent` (re-exported as
  `rusty::render::is_transparent`) — now render in a dedicated phase after
  the opaque draws: sorted back-to-front by distance from the camera eye to
  the draw's model translation (ties by submission index), through a new
  `scene_transparent_pipeline` (the scene pipeline with depth writes off and
  `LessEqual` compare). Previously transparent draws blended in submission
  order with depth writes on, so a near transparent surface drawn first
  depth-occluded farther ones. Transparent draws (and transparent instanced
  entries) are skipped in the single-sample depth resolve, so DoF/SSAO/SSR
  and the occlusion test see through them. Recorded degradations on frames
  with any transparent draw: the GPU cull's indirect records are not consumed
  (the contiguous indirect list cannot skip transparent slots) and opaque
  draws fall back to direct draws — pixels unchanged, only the culling saving
  is lost; transparent wind-flagged materials lose their sway; transparent
  draws through the instanced queue keep the old unsorted behaviour;
  transparent texture alpha alone (material alpha fields both 1.0) does not
  trigger the pass — the opaque alpha-test path is unchanged. A frame with no
  transparent draws is byte-identical to before (no example uses a transparent
  material; all 14 verify BMPs cmp-identical to pre-change baselines). Tests:
  `crates/rusty/tests/coverage_transparency.rs` (6: predicate arms; far-to-near
  blend identical in both submission orders with both layers visible, and the
  near-first order failing pre-change; near transparent does not occlude a far
  one over an opaque backdrop; opaque-only frames unchanged; SSAO pre-pass skip
  for view and instanced transparent draws, differentially controlled against
  an opaque ghost that does darken the wall annulus).
- **Settings persistence + demo `--settings PATH` (plan A5 part 1).**
  `SettingValue` derives serde, and `Settings` round-trips through a
  versioned RON file (`SettingsFile` with `SETTINGS_VERSION` = 1,
  `Settings::to_ron`/`from_ron`, plus `load_settings`/`save_settings` in
  `rusty::settings`): the scalar fields plus every registry row in row
  order (`values: Vec<(String, SettingValue)>`), so the file is
  self-describing. Loading degrades, never panics: missing fields take
  defaults, unknown keys and unknown top-level fields are ignored, a
  newer version is rejected by name, malformed RON is rejected by name,
  scalars are clamped by `Settings::clamp` and registry values by their
  group's setter. The demo's `--settings PATH` is windowed-only: it loads
  at startup (a bad/missing file keeps the defaults with a stderr note),
  saves after every ESC-menu change and on quit (a write error is
  reported on stderr once), and offscreen runs ignore it with no file
  I/O. Tests: `crates/rusty/tests/coverage_settings.rs` (10: default and
  modified round-trips incl. registry rows, unknown-key/field tolerance,
  clamps incl. NaN, malformed/future-version rejection, missing-file and
  unwritable-path errors, temp-file save/load) + demo unit (initial
  settings load/default degrade, best-effort save latch, offscreen
  no-write guard in the audio-volume test) and integration (`--settings`
  accepted and ignored offscreen, unknown arg and valueless `--settings`
  still exit 2).
- **Text layout + minimal immediate-mode UI (plan A1+B9).** New pure
  `render::text_layout` (`measure`/`wrap`/`layout`, `TextMetrics`/
  `TextBlock`/`Align`): per-line `font::text_width` measurement (explicit
  `\n` segments, trailing newline counts a line), greedy word wrap with
  character-breaking of over-wide words and one-char-per-line degradation
  at zero/NaN widths. `OverlayCmds` gains byte-identical-preserving
  `text_block`/`text_wrapped` (align within the block box, return height
  consumed). New pure `render::ui` (`Rect`, `Ui::begin_frame`/`hit`,
  `button`/`toggle`/click-to-set `slider` with shared style constants,
  mouse/click passed in, no winit). Demo ESC menu draws a wrapped footer
  hint per page via `text_wrapped`; panel/hit/draw heights now share
  `menu_panel_height` (footer clicks hit no row). No offscreen pixel
  moves: the menu is windowed-only.
- **Audio: WAV playback, play-by-handle, volume wiring (plan B4).** New
  dependency-free `audio::wav::decode_wav`: RIFF/WAVE chunk walk with
  bounds checks, PCM (tag 1) 8-bit unsigned / 16-bit signed LE, mono or
  stereo (downmixed by averaging), any source rate resampled to 48 kHz by
  linear interpolation, unknown chunks skipped, clips over 120 s and
  malformed/truncated inputs rejected with named errors. `AudioBackend`
  gains a default-ignore `play_clip`; the built-in mixer plays arbitrary
  clips owned by the voice through the same attenuation/pan/cap/reap path
  as bank voices (`VoiceSource::Clip`), and `NullAudio` records them in
  `clip_voices`. `AssetServer::load_file_sound` registers a WAV under its
  file stem and `Engine::play_sound(handle, …)` plays it (unknown handle
  ⇒ `false`, never a panic). The walk example plays `Sfx::Jump`/`Sfx::Land`
  on the jump/landing edges (silent offscreen), and the demo's ESC-menu
  `audio.volume` row now drives the mixer (at startup and on change);
  `audio.sfx`/`audio.music`/`audio.output`/`audio.muted` stay
  registry-only — the mixer has one master volume. Tests: wav unit (13),
  backend unit (1), `coverage_audio_clips` (6), sound import in
  `coverage_asset` (2), demo menu volume (1).

- **Physics collision events + sensors/triggers (plan B3).** `PhysicsBackend`
  gains `drain_collision_events` (default: empty vec) and `add_sensor`
  (default: degrades to a solid static collider, so a backend without sensors
  never panics and the handle stays valid). `RapierWorld` now enables
  `ActiveEvents::COLLISION_EVENTS` on every collider it creates (brush
  trimesh and its degenerate fallback, static box, dynamic box, sphere,
  capsule character) and its step collects started/stopped pairs through
  rapier's `ChannelEventCollector`, mapping collider handles back to engine
  handles (pairs whose collider is no longer registered are skipped). Events
  describe only the most recent step — drain after stepping, because the next
  step clears the pending list (memory stays bounded). Sensors are
  non-blocking trigger colliders (`sensor(true)`): bodies pass through and
  report started/stopped events. `Engine::add_sensor` (box + yaw, like
  `add_box`) and `Engine::drain_collision_events` dispatch through the seam
  with no degrade logging — empty is a valid answer. Tests: new
  `coverage_physics_events` (started/stopped between handles, sensor
  pass-through without blocking, no-contact silence, latest-step-only,
  NullPhysics degrade, every sensor shape, default-world usability) plus a
  `coverage_seams` dispatch test through the recording backend.

- **Engine input completeness — text, gamepad contract, touch (plan B5+B8).**
  `InputState` gains `text: String` (characters typed this frame, cleared
  by `end_frame`): `InputMapper::handle`'s `KeyboardInput` arm now forwards
  `event.text` through the new `InputMapper::key_with_text`, which appends
  on presses with non-empty text (key repeats retype; releases/`None`/empty
  append nothing; punctuation still types) while `key()` stays the no-text
  entry point. The gamepad contract is now explicit with no new dependency
  (winit 0.30 has no gamepad API, documented in the `rusty::input` module
  doc): apps push axes via `set_gamepad_axes` (renamed from the misleading
  `poll_gamepads`, removed) / `set_gamepad_axis` and held buttons via the
  new `set_gamepad_button` / `set_gamepad_buttons` (plus
  `InputState::gamepad_button_down`); axes and buttons are held state and
  survive `end_frame`. The touch state machine moved from
  `examples/walk/src/touch.rs` into the engine as `rusty::input::touch`
  (`input.rs` → `input/mod.rs`, public API re-exported as before; walk
  re-exports it and its `touch_step` now folds events through the new
  `InputState::apply_touch` — axes → gamepad axes, look → `mouse_delta`,
  jump → Space edge — behavior unchanged). Tests: `coverage_input.rs`
  14→25 (text append/order/repeat/`None`/release/clear, unmapped-key text,
  `key` vs `key_with_text`, gamepad buttons held across `end_frame` +
  toggle + bulk replace, `apply_touch`, public touch end-to-end), the
  touch machine's 7 unit tests moved walk→rusty with it, `coverage_core`'s
  `poll_gamepads` callers moved to `set_gamepad_axes`. Workspace: 1107 tests.
- **GPU culling's occlusion half ships** (the cull-occlusion card). The cull
  pass grows a depth-based occlusion test
  (`render::cull::GpuCull::record_with_occlusion` + the `occlude` entry in
  `shaders/cull.wgsl`): one workgroup per draw projects the draw's world AABB
  through the frame's view-projection and tests its screen-space footprint
  against THIS frame's depth resolve — the depth pre-pass the knob forces runs
  earlier in the same encoder, so there is no latency and no camera staleness.
  Conservative by construction: a draw is flagged occluded only when every
  footprint pixel carries a depth strictly in front of the draw's nearest
  depth minus a margin; an empty AABB, a behind-camera corner, an off-target
  or over-budget footprint, or any pixel the draw could show keeps it, and the
  `cull` entry ANDs the flags into the frustum test — fully-hidden draws never
  reach the indirect list in either output mode, and the visible set is never
  culled. Hardware occlusion queries were rejected after reading the vendored
  wgpu 31 source (pass-scoped "any fragment" semantics + resolve latency; the
  API is cited in `cull.rs`'s module doc). The depth mapping is the identity —
  the engine's depth resolve stores raw NDC z (measured; the convention
  `ssao.wgsl`/`dof.wgsl` decode). Behind `Feature::GpuCulling` (no new
  variant) and `Renderer::cull_occlusion_enabled` (off by default): flag-off
  frames are byte-identical to the frustum-only baselines, an adapter without
  the mechanism degrades to frustum-only, and `Renderer::culled_by_occlusion`
  counts the flagged draws while on. `tests/coverage_cull.rs` holds the
  conservatism (GPU-visible ⊇ the CPU `meshlet::cull_clusters` set on two
  scenes; the occlusion-on frame byte-identical to the frustum-only frame).
- **Mesh-shader draws ship** (the mesh-shader card). The scene pass grows a
  task+mesh draw path (`render::meshpass` + `shaders/mesh.wgsl`): one task
  per draw dispatches the draw's mesh workgroups, the mesh stage reads the
  vertex/index storage and applies `scene.wgsl`'s vertex math expression-
  for-expression, and the fragment stage is the scene's lighting duplicated
  verbatim (no WGSL imports in this repo) — pixel-identical to the raster
  vertex+fragment path for the same draws, proven at tolerance 0 on the Metal adapter (`tests/coverage_mesh.rs::
  mesh_draws_pixel_identical_to_raster`, evidence line: 2 draws routed as 2
  task workgroups). Behind `Feature::MeshShaders` (flipped to implemented,
  gate lists moved the same turn) and `Renderer::mesh_enabled` (off by
  default): flag-off frames are byte-identical to the raster baselines, and
  an adapter without `EXPERIMENTAL_MESH_SHADER` (lavapipe CI) degrades to
  the untouched raster path. The backend requests the feature (and the
  adapter's mesh limits — wgpu-core stores `required_limits` as the device
  limits, and the defaults zero them) where the adapter answers it. Scope:
  the shadow pass, depth pre-pass and sky stay raster; wind-flagged draws,
  cull-knob frames and over-limit instanced entries fall back to raster per
  draw (the raster path is the reference, so every fallback keeps the
  pixels correct). MSAA: the mesh pipeline runs the scene pass's 4x target
  directly (verified on Metal).
- **GPU ray tracing ships where the adapter has it** (the GPU-RT card). The
  renderer grows a GPU RT path (`render::gpu_rt` + `shaders/rt.wgsl`): wgpu
  acceleration structures built from the frame's meshes
  (`Device::create_blas`/`create_tlas`, one BLAS per referenced mesh cached
  per handle, one TLAS instance per draw with the draw's model) and a
  ray-tracing pipeline (`Device::create_ray_tracing_pipeline` +
  `begin_ray_tracing_pass` + `trace_rays`) that traces the CPU path's own
  sample points — the rays are shared through `render::rt::probe_rays`, so
  both paths trace identical rays. It is evidence and stats, not a pixel
  path: the frame's pixels always come from the raster forward pass, so
  flag-off frames are byte-identical to the pre-change baselines (cube/wide
  cmp) and the probe changes none. Behind the existing `Renderer::rt_enabled`
  knob and the caps-relative RT gate; the degrade chain is GPU RT → CPU
  `render::rt` → raster. Verified on Vulkan adapter's Vulkan adapter (RTX 5090, driver
  620.73.04): the probe runs (`gpu_rt=true` evidence line) and its counts
  match the CPU evaluation exactly on the stacked-box scene (shadowed 1,
  reflections 2 on both — `tests/coverage_rt.rs::cpu_gpu_count_agreement`);
  the Metal adapter (no `EXPERIMENTAL_RAY_TRACING_PIPELINES`) keeps the CPU
  path as the behavior and the agreement test skips with a log. The backend
  requests `EXPERIMENTAL_RAY_QUERY` + `EXPERIMENTAL_RAY_TRACING_PIPELINES`
  and the adapter's ray/BLAS/TLAS limits where the adapter answers them
  (`Limits::default()` zeroes them); mesh vertex/index buffers gain
  `BLAS_INPUT` (usage-flag-only, raster pixels unaffected). Vendored-source
  findings: naga 31 does support ray-tracing-pipeline stages (the extension
  doc's "naga only supports ray queries" note is stale), the predeclared
  `RayDesc` is constructed with positional arguments, and the hit/miss stages
  must write the **incoming** payload for it to propagate to the ray-
  generation stage. Tests: `gpu_rt_engages_where_supported_or_degrades_cleanly`,
  `rt_flag_off_is_byte_identical`, `cpu_gpu_count_agreement` (skipped with a
  log where no GPU RT), plus the shader-compile and storage-layout unit tests
  in `render::gpu_rt`.
- **The physics seam now sees the demo's queries** (the SR2 card). `Engine`
  grows dispatching accessors — `body_count`, `collider_count`,
  `body_position`, `body_rotation`, `add_box`, `add_body`, `add_sphere`,
  `set_kinematic` — that route to the set `PhysicsBackend` when one is
  installed and to the built-in rapier world otherwise; a backend that
  cannot answer a query degrades to `None` and logs once per engine, never
  panics. The demo's floor collider, prop bodies, kinematic platform,
  settle positions/rotations and HUD body/collider counts move onto them,
  so a swapped backend sees the demo's whole physics surface, not just the
  simulation steps. The entity→handle `bind` stays on `RapierWorld` (it
  feeds the built-in step's transform sync — a built-in-only internal,
  inert under a set backend), and the walk/fps player controllers and
  terrain-collider builders keep their direct rapier uses (rapier-shaped
  API, example-internal). Tests: the recording backend sees every accessor
  query when set (red→green — the accessors did not exist before), the
  unset control is byte-identical to the built-in path, and the degrade
  warning logs exactly once; the demo landscape/wide BMPs are cmp-identical
  with no backend set.
- **The demo landscape's trees stand up, and five CC-BY species join them**
  (the poly-trees card). `assets/models/polytrees.glb` vendors five
  higher-poly Google-Poly trees (2.9k–11.7k verts each against the CC0
  packs' few hundred) under CC BY 3.0 — per-file attribution appended to
  `assets/models/CREDITS.md`, license string fetched from each Icosa Gallery
  source page. They enter the seeded tree scatter through the existing
  `TREE_NAMES` table (30 names), each species binding its authored albedo
  through the override seam under its `baseColorFactor`; the placed vertex
  budget is the evidence line's `tree_verts/` field (1581). The same card
  fixes the orientation bug the wiring exposed: all three packs author Y-up
  and the bake read Z, so every tree baked on its side; `prepare` now maps
  pack +Y onto engine +Z (regression-tested red→green), and the landscape
  probes were re-measured honestly (the richness pass's hue probe is retired
  with evidence: its 112° band is unsatisfiable for upright lit canopies and
  a forest-tint swap moves one pixel in the pose — the forest kind was never
  in frame there). Tests: demo unit selection/orientation/override specs +
  the landscape integration probes; other binaries cmp-identical.
- **Renderer-side ray tracing** (the RT card). `render::rt` builds the
  frame's acceleration structures from the draws' meshes (CPU-side BLAS/TLAS,
  cached per geometry; `GpuMesh` mirrors its uploaded triangle geometry for
  the build) and evaluates ray-traced shadow occlusion and reflection hits
  against them — the `raytracing` example's path, generalised into the
  renderer. `Renderer::rt_enabled` (off by default, so frames stay
  byte-identical) turns the path on where the adapter supports ray tracing;
  the report is evidence/stats — the pixels come from the raster forward
  pass. `Feature::RayTracing` and `Feature::RayQuery` flipped to implemented
  with the gate lists moving the same turn (`features.rs`, `coverage_core`,
  `coverage_render`); a CPU-only adapter reports them inactive and resolves
  the SSR fallback. Verified end-to-end on Vulkan adapter (RTX 5090, driver
  620.73.04, Vulkan, 2026-12-14); the Metal adapter answers
  `ray_query=true`, so the gate reports the features active here and the
  CPU-side path runs on Metal too. The wgpu GPU ray-tracing pipeline and
  mesh-shader draws (API verified present in wgpu 31.0.1 —
  `Device::create_mesh_pipeline`, `Features::EXPERIMENTAL_MESH_SHADER`,
  `RenderPass::draw_mesh_tasks*`; the P8 "absent" claim was wrong) are
  follow-up cards (`docs/deferred-work.md` §5). Tests: `render::rt` unit
  tests (bounds, instance transforms, AABB hit query, evaluate counts,
  degrade), `tests/coverage_rt.rs` (gate honesty, flag tracking, structures
  from the renderer's meshes), `mesh.rs` mirror test.
- **The three stored-but-dead seams now dispatch** (the seam-story card).
  `RenderPass`: `Renderer::render` runs registered passes at their declared
  stage boundaries — Shadow before the shadow map, Sky before the sky draw,
  Scene after the MSAA scene resolves, Lighting after the screen-space chain,
  Screen after the post chain and before the frame submits, Present/Overlay
  after the submit on their own encoder — stage rank first, registration order
  within a stage, disabled passes skipped. `PassContext` gains `render:
  Option<PassRender>`, carrying the frame's device, queue, encoder, final
  target view, format and size, so a pass can draw; `run_passes` keeps its
  signature for direct drivers (its context carries no GPU resources).
  `PhysicsBackend`: `Engine::simulate` steps the set backend and bypasses the
  built-in rapier world; unset ⇒ the built-in path unchanged. `AudioBackend`:
  new `Engine::play_sfx`/`Engine::mute` route to the set backend, else the
  built-in mixer (windowed engines) or silence (offscreen, AU1). No pass
  registered and no backend set ⇒ every frame byte-identical to the built-in
  sequence. `plugin_demo`'s registered pass now runs in-frame (its manual
  `run_passes` driver is gone; the evidence counts in-frame runs). Tests:
  `tests/coverage_seams.rs` (`registered_pass_runs_in_frame_at_its_stage`,
  `pass_stage_order_is_respected`, `physics_backend_dispatches_when_set`,
  `physics_unset_is_unchanged`, `audio_backend_dispatches_when_set`,
  `audio_unset_unchanged_and_silent_offscreen`) + a `run_passes_at_stage`
  unit test in `passes.rs`. Direct uses of the concrete `engine.physics`
  field (demo/editor) still bypass a set backend — recorded, not this card.
- **GPU cull compaction — visible-only indirect records.** The cull compute
  can compact its records into a visible-only list (compacted
  `DrawIndexedIndirectArgs` + a parallel source-slot buffer + a device-side
  count) instead of one fixed-slot record per draw: the scene and depth
  passes issue one indirect draw per visible slot at its compacted position,
  per-draw state (material, velocity, instancing) keyed by the source slot —
  the zero records and the fixed-slot assumption are gone. The compaction is
  a single-workgroup prefix sum (no atomics — no shipped shader in the crate
  uses one), so the list comes out in source-slot order and is deterministic
  across runs. Device-side count consumption is `multi_draw_indexed_indirect_count`
  (wgpu 31's name, verified in the vendored source), gated on
  `Features::MULTI_DRAW_INDIRECT_COUNT` — negotiated additively, Vulkan-only
  (`VK_EXT_draw_indirect_count`); the Metal HAL's count draws are TODO
  no-ops, so without the feature the knob degrades to fixed-slot records
  (the degrade rule; the Metal adapter never has it). The source slot rides
  in the parallel slot buffer, not in the record: `first_index`/`base_vertex`
  feed the GPU draw itself. `Renderer::cull_compaction_enabled` (default off;
  fixed-slot records are the byte-identical baseline). Tests:
  `compacted_indirect_matches_fixed_slot_byte_identical`,
  `compacted_count_equals_cpu_visible_count`,
  `compaction_off_is_byte_identical`, `instanced_draw_survives_compaction`
  (coverage_cull).
- **The GPU instancing seam.** `Renderer::add_instance_transforms` uploads N
  column-major `Mat4`s once (a storage buffer of `mat4x4<f32>`, byte-for-byte
  the engine's `Mat4` layout) and returns a handle; `Renderer::queue_instanced_draw`
  queues one draw carrying that handle, issued after `SceneView::draws` with
  `instance_count = N` in the scene and depth-resolve passes. The scene shader
  fetches the transform per vertex through `@builtin(instance_index)` — the
  instance matrix IS the world transform (the vertex stage has no separate
  model matrix; `Draw::model` feeds bounds and velocity only) — flag-gated by
  a per-draw `InstanceParams` block at group 3, so flag-off frames are
  byte-identical by construction and a 0-count draw is never issued. The
  buffers upload once and survive frames (`instance_info` /
  `instance_upload_count` expose the contract). `Draw`/`SceneView` are
  unchanged (exhaustively constructed by the examples); the seam is a
  renderer-side queue. Instanced draws bypass the cull pass and contribute no
  per-draw velocity; instancing and wind sway are mutually exclusive (the
  instance branch lives in `scene.wgsl`). Tests:
  `instanced_draw_matches_repeated_draws` (byte-identical to three baked
  draws), `non_instanced_frames_byte_identical`,
  `instance_buffer_layout_and_count_contract` (coverage_instancing).
- **The demo's landscape preset is walkable in first person.** A new
  `examples/demo/src/fps.rs` module adds a `PlayerController` capsule on the
  terrain: windowed, `F` toggles the orbit rig for the player (mouse-look,
  WASD, Space, a crosshair; the cursor grabs on entry, ESC releases it
  walk-style, `F` returns to orbit with the orbit state untouched); offscreen,
  `--fps` runs a scripted walk (idle, then W held) and prints a
  `demo: fps moved=… grounded=…` evidence line whose `moved > 200` /
  `grounded=true` the exit code stakes on. The capsule collides with the
  heightfield through trimesh colliders built from the landscape's own mesh via
  the `RapierWorld::add_brush` seam — partitioned into one-row strips, since
  `brush_trimesh` scans every vertex per plane and a single 257² brush would be
  ~5×10⁹ scans. Tests: `fps_script_walks_and_stays_grounded` and
  `fps_run_is_deterministic` (demo), `fps_spawn_sits_on_terrain` and
  `fps_script_is_idle_then_w` (unit). Every other preset and binary stays
  byte-identical.
- **The landscape terrain samples vendored CC0 PBR textures.** The four splat
  layers (grass, rock, dirt, snow) are no longer procedural `TexId` tints:
  `assets/textures/` ships eight 1k JPGs — an albedo plus an OpenGL-convention
  normal per layer, from Poly Haven (CC0; per-file credits, authors and
  download URLs in `assets/textures/CREDITS.md`, MD5s verified against
  `api.polyhaven.com` at download time) — and the renderer gains the
  per-layer splat seam: `SplatLayerTextures` +
  `Renderer::add_splat_material_layers` replace any layer's `TexId`
  albedo/normal slot with uploaded RGBA8 bytes (the splat analogue of
  `add_material_override`; no shader change — the uploaded views bind the
  existing splat slots). `add_splat_material` delegates with the default
  all-`None` layers, so the procedural path stays byte-identical. The demo
  registers the eight file textures with neutral tints so the textures' own
  colours show. The `image` crate gains the `jpeg` feature (content, not a
  new crate) for the JPG sources. Tests:
  `splat_layer_overrides_replace_procedural_layers` and
  `splat_default_layer_textures_match_the_procedural_path` (engine; the
  first does not compile without the seam),
  `landscape_terrain_uses_file_textures` (demo pixel probe: terrain
  luminance std-dev 29.4 in the foreground box against the procedural
  dunes' 16.8, threshold 24).
- **The landscape binds the packs' authored content and frames it at scale.**
  The forest-tree material registers forest.glb's atlas image in the
  `AssetServer` (`add_bytes_texture`) and uploads the same bytes as its
  override albedo (`add_material_override`, native 1024² resolution), so the
  forest trees render the tint/shade ramp the pack authors — the warm ramp
  tones are the frame's only warm pixels, where the old `TexId`-tint path had
  none. nature.glb's `COLOR_0` flows `GltfMesh.colors` → `Prepared.colors` →
  `Vertex::colored` in the demo bake: the colours stay in the demo bake
  structures rather than a `MeshData` field, because the demo parses the packs
  and bakes world-space geometry directly and never touches the asset loader's
  mesh path. Materials split per kind × pack: neutral tint where the pack
  authors the kind's colour (the nature side of tree/rock/grass/bush), the W1
  tint table kept as the fallback for the forest tufts whose atlas region is
  not bound; rocks stay untinted `Rock` with their `COLOR_0` per vertex. The
  landscape camera pose moves from eye (-1450, -1350, 560) / look-at
  (300, 60, 40) to eye (-1190, 580, 300) / look-at (-1450, 250, 140) — 70 ups
  above the terrain beside the west/mid tree cluster, where the instances read
  at 40–150 px instead of horizon specks. Tests:
  `bake_carries_authored_vertex_colors` (unit: nature's `COLOR_0` reaches the
  built vertices, a colourless mesh bakes white),
  `landscape_binds_authored_texture_and_colors` and
  `landscape_pose_frames_models_at_scale` (pixel probes; the pre-change frame
  scores zero warm pixels and 48 canopy rows against the 95 / 149 the new
  frame measures).
- **Renderer seams for imported content: per-material texture override and
  vertex colours.** `Material::override_textures` / `override_albedo` /
  `override_normal` + `Renderer::add_material_override` replace a material's
  `TexId` albedo/normal slots with uploaded RGBA8 bytes (the splat path's
  registration precedent: the def carries only the hookup, the pixels are
  uploaded at registration; plain `add_material` ignores the hookup and
  renders the `TexId` slots byte-identically). The vertex format gains a
  `color` attribute (60-byte vertices, white by default at every construction
  site) multiplied into albedo by `scene.wgsl`/`scene_wind.wgsl` — white is
  the identity, so every existing draw stays byte-identical. glTF `COLOR_0`
  now decodes into `GltfMesh::colors` (float and normalised integer samples,
  the spec's VEC2/VEC3/VEC4 channel fills), closing the "packs' own
  baseColorTexture and vertex colours stay unbound" trade the landscape entry
  above recorded. Tests: `coverage_seam.rs` (override replaces the slot,
  white-is-identity control), `coverage_gltf.rs`
  (`gltf_import_delivers_colors_and_images` against the vendored packs),
  in-crate `read_colors` decoder arms.
- **Open-source glb models in the landscape preset.** `--preset landscape` now
  places CC0 models from `assets/models/` (`forest.glb` + `nature.glb`, Kay
  Lousberg + Kenney — credits in the packs' own `CREDITS.md`, kept untouched)
  instead of the procedural `rusty::vegetation` meshes: two seeded
  `VegetationPlan` scatters over the same heightfield and exclusion config
  (48 trees + 20 rocks; 320 grass-scatter instances whose first 12 are
  bushes), each instance taking a named node from a fixed selection table
  (25 tree / 15 rock / 3 grass / 5 bush names, forest pack first, then
  nature) and baking into one world-space mesh per (kind × node name) with
  the instance transform applied at build time — merged draws, the same
  no-instancing trade `rusty::vegetation` documents. Node world TRS chains
  compose per pack; per-kind scale normalizes the packs' own units to the
  procedural baseline (trees 90–150 ups, rocks 14–40, grass 6–14, bushes
  25–60 — metre-sized targets would be sub-metre specks in a 4000-up map).
  Materials are the documented trade: renderer `TexId`-only — trees Rock
  tinted green, rocks Rock untinted, grass/bushes Sand tinted green — the
  packs' own `baseColorTexture` and vertex colours stay unbound (deferred V2
  seam). The evidence line reports `models=trees/T rocks/R grass/G bushes/B`.
  New `examples/demo/src/models.rs` owns the tables, the bake and the unit
  test `model_node_selection_matches_the_packs` (every name resolves against
  both parsed packs to a non-empty, normalled mesh); the demo landscape tests
  are renamed `landscape_renders_open_source_models_with_evidence` /
  `landscape_model_placement_is_deterministic`. The `rusty::vegetation`
  module itself is unchanged.
- **`examples/plugin_demo` — the plugin seam, end to end.** A seventh workspace
  member whose `TintPlugin` registers three things through the `App` surface and
  nothing else: a render pass (`tint_overlay`, `PassStage::Overlay`), a `.txt`
  asset loader (`tint_txt`, a trivial blob report) and a counting system
  (`tint_tick`). The offscreen binary drives `Renderer::run_passes` itself (the
  frame path does not consult registered passes — documented seam status) and
  prints an evidence line per simulated second — `plugin=tint_demo v1.0.0
  pass=tint_overlay runs=N loader=txt ticks=N` — plus a totals line whose
  `pass_runs`/`ticks` equal the frame count, so the log proves all three
  registrations executed. Tests: `tests/example.rs` (2 — evidence line,
  non-black BMP) and `tests/plugin_effects.rs` (2 — registry/pass/loader/system
  effects in-process, and the degrade behaviour: a plugin that panics in `build`
  propagates the panic — the seam has no catch — the engine object survives and
  `Engine::build_plugins`'s `mem::take` leaves `engine.plugins` empty; the test
  pins that, `docs/architecture.md` documents it). The editor gains a seventh
  dock panel, **Plugins** (`Tab::Plugins`, bottom strip right of Profiler),
  listing the live `Engine.plugins` registry — names + versions, read directly,
  no copy — tested headlessly against the real example plugin (editor
  dev-dependency on `plugin_demo`). `verify.sh` and the CI headless job gain
  the binary (20 → 21 gates).
- **`rusty::vegetation` — engine-level procedural vegetation.** A seeded
  scatter of trees, grass clumps and rocks over a `terrain::Heightfield`:
  `VegetationPlan::generate(hf, cfg)` is pure (same seed → bit-equal
  instances; different seed → different), rejects instances below the water
  line, over the slope thresholds (`tree_slope_max` 0.35, `grass_slope_max`
  0.55) or inside the configured plaza/lake exclusions, and caps counts at
  their targets after `40 × target` attempts. `build_meshes()` bakes the
  plan into one world-space `MeshBuilder` per kind (trunk box + 1–2 canopy
  icos; crossed double-sided quads; seated icos) — merged meshes, not
  instances: the renderer has no instancing seam and the scene shader
  ignores `Draw::model`, so transforms bake at build time. Drawing adds a
  flag-gated wind sway: `Material::wind(amplitude, frequency)` sets a new
  `MaterialUniform::wind` vec4 (block 48 → 64 bytes, both size tests
  updated), and the renderer routes wind-flagged draws through
  `scene_wind.wgsl` — a copy of the scene shader whose vertex stage offsets
  the vertex by `amplitude·sin(time·freq + hash(world_pos))`, the amplitude
  carrying the height factor (grass > trees). The default scene shader is
  byte-identical, so off-flag frames are untouched by construction (a
  first attempt that branched inside `scene.wgsl` itself perturbed off-flag
  frames by ±1–8/255 on the Metal backend — compilation of the added math
  is not pixel-neutral, hence the separate module). Shadows do not sway
  (documented trade). Tests: `vegetation.rs` (5) — determinism, rules and
  counts on a real heightfield, mesh determinism, zero targets, hostile
  config; `coverage_vegetation.rs` (4) — plan determinism through the
  public API, terrain rules, wind-off byte-identity (including zero
  amplitude ≡ off) and wind-on pixel delta; the demo landscape preset now
  draws the module's three meshes and reports `veg=trees/G rocks/R grass=N`
  (demo-local scatter removed).
- **Public offscreen render + capture API.** `Renderer::render_offscreen(view,
  size)` renders any `SceneView` at an arbitrary size without a surface and
  returns RGBA8 bytes, top row first: it resizes the renderer (each component
  clamped to ≥1px), renders through the same composite pass a windowed frame
  uses, reads the offscreen target back — BGRA8 in the swapchain format,
  `Bgra8UnormSrgb` headless — swaps to RGBA and restores the previous size.
  Every call restarts the TAA accumulation ramp, so repeated renders of a
  static scene are byte-identical and match the first frame of the ordinary
  path at the same size; the camera aspect is not adjusted, so callers frame
  the view for the size they render at. `Engine::capture_offscreen(path)` is
  the public capture seam: it renders the current scene at the engine's size
  and writes a PNG through the new `write_png` (the RGBA sibling of
  `write_bmp`, encoded by the `image` crate's `png` feature), works with or
  without a window and leaves the swapchain untouched. Both are
  single-threaded with the engine/renderer — "offscreen" means without a
  window, not on a background thread. Tests: `coverage_offscreen.rs` (4) —
  non-black and deterministic at 640×360 with the size restored, PNG magic +
  IHDR dimensions + lossless round-trip, a size-mismatch Err, and
  byte-identical parity with the headless path at renderer and engine level.
- **glTF import carries images and materials.** `gltf::import` no longer
  discards the file's images: `GltfImport` grows `images` (`GltfImage` — name,
  dims, RGBA8 texels) and `materials` (`GltfMaterial` — name,
  `baseColorFactor`, the image name behind `baseColorTexture`), with the
  import's usual default names (`image<index>`, `material<index>`) so nameless
  entries still resolve. The `gltf` crate's importer decodes embedded buffer
  views and external URIs alike; `to_rgba8` widens every layout its PNG/JPEG
  decoders emit (8/16-bit, luma, RGB, RGBA — 16-bit takes the high byte,
  missing channels replicate or fill opaque) and refuses 32-bit float images
  with a message naming the format. `AssetServer` grows an in-memory source —
  `add_bytes_texture(name, TextureData)`, cached by name so re-importing a
  file reuses its slots — and `SceneGraph::import_gltf` registers every image
  as an sRGB texture, puts the base-colour texture's handle in
  `MeshHandle::material` (0 when untextured) and a `Material` component with
  the material name on each materialled node. Missing buffers and images
  degrade to an Err naming the problem, never a panic. Tests:
  `coverage_gltf.rs` (6) + two `to_rgba8` unit tests.
- **File-based texture import.** The asset server ships with a PNG loader:
  `AssetServer::load_file_texture` (and `load_png`, which now delegates to
  it) decodes a PNG through the `image` crate into RGBA8 and caches one
  texture per canonicalized path, so the same file reached through two path
  spellings is one handle. `TextureData` grows an `srgb` flag — every source
  the engine makes or imports is sRGB today (the renderer samples uploads as
  `Rgba8UnormSrgb`, and a PNG is sRGB by specification) — and `read_png` now
  records the real alpha mask instead of always claiming one. The loader is
  registered in `LoaderRegistry` on every `AssetServer`; extension lookup is
  case-insensitive, so `.PNG` claims it too. Hot reload re-decodes a changed
  file through the same slot; missing or corrupt files are errors naming the
  path, never panics. Mips stay the upload seam's job (`Gpu::upload_texture`
  builds the chain at upload); the CPU-side data holds the base level, like
  every other source. Tests: `coverage_asset.rs` (5) +
  `png_loader_decodes_and_reports`.
- **Performance scaling: resolution scale, dynamic resolution, quality
  presets.** The renderer grows a resolution scale (0.5–1.0, default 1.0):
  every scene and post target — scene, MSAA, velocity, depth resolve, DoF,
  SSAO, SSR, TAA + history, bloom, the FXAA intermediate — is created at the
  internal size (surface × scale), and only the last resolve (the composite,
  or the FXAA pass after it) and the offscreen target are full surface size;
  the fullscreen triangle's UV-based linear sampling upscales, so no shader
  changes. `Engine::frame` feeds the wall frame time to a pure
  `DynamicRes` controller (±0.1 steps toward a 60 fps budget, hysteresis
  enter/exit bands, clamped [0.5, 1.0]) while the `dynamic_resolution` knob
  is on; the internal targets recreate on a scale change only. `QualityPreset`
  (Low/Medium/High/Ultra) is a documented knob set — scale, shadow map size,
  bloom iterations, SSR steps, TAA/SSAO — applied explicitly; High *is* the
  shipped default knob set, so default frames are byte-identical (control
  test + pre-change BMP comparison). The demo gains `--quality
  low|medium|high|ultra` (applied after the scene preset; unknown name exits
  2 like an unknown argument) and a Quality page on the ESC menu: preset
  choice, dynamic-resolution toggle, scale slider. No new `Feature` variant —
  scaling is knobs, not a technology. Tests: `coverage_scaling.rs` (8) + two
  demo CLI tests.
- **Landscape demo preset.** `--preset landscape` swaps the courtyard for the
  photorealistic showcase: a `rusty::terrain::Heightfield` (extent 2000,
  amplitude 300, six octaves, ridge weight 0.6, flatten 1.0) drawn as one
  splat-material mesh (`SplatSpec::terrain`, uv scale 20) with world-space
  vertices and an identity model, a static mirror-still lake quad at
  0.15·amplitude (Tile, rough 0.05, metal 1.0) for the SSR to reflect, a
  seeded PCG32 scatter of trees and rocks merged into two draws and kept clear
  of the flatten basin, a late-afternoon day sky with IBL on, and the full
  post chain — SSAO, SSR, TAA, DoF, bloom, FXAA — wired through the renderer's
  knobs for this preset only, so the courtyard presets stay on the
  off-by-default baseline. `flatten` 1.0 makes the plaza a flat basin the lake
  fills: the engine's flatten scales heights by (1 − flatten), so a smaller
  value would leave the whole map above the water plane and no lake. New
  evidence line (`demo: …=landscape trees=N rocks=N water=on …`) and two tests
  (non-black frame + evidence fields; run-to-run determinism). verify.sh and
  the CI headless job gain the preset (19 → 20 gates).
- **Clustered forward lighting.** `render/shaders/lightgrid.wgsl` +
  `lightgrid::GpuLightGrid` build the per-cluster light lists in a compute
  pass: one invocation per cluster (16×16 screen tiles × 16 logarithmic depth
  slices over `[1, 10_000]` — the CPU `cluster::ClusterGrid` reference's
  default shape, pinned by a test) tests the cluster's volume against every
  point light and appends the overlapping light indices in ascending order.
  The scene shader's flag-gated clustered path (`Renderer::clustered_lighting_enabled`,
  default off) replaces the fixed ≤16-light forward loop, reading the lists and
  the full light records (no 16-light clamp). The two paths run the same
  per-light math in the same order, so a ≤16-light scene is bit-identical and
  the clustered path is un-clamped beyond 16 (`tests/coverage_lighting.rs`:
  clustered≡forward, un-clamped-beyond-16, lists≡CPU reference). The compute
  build mirrors `ClusterGrid::cull_lights`' sphere test — including its
  centre-depth NDC extent — with one fix to the reference: `cull_lights` mapped
  the light's NDC y extent unflipped, so a light above the view axis was marked
  into bottom-half tiles; it now maps to texture-space rows (v = 0 at the top),
  the convention `cluster_index` and the scene shader's `screen_uv` use
  (regression test in `cluster.rs`). `Feature::ClusteredLighting` flips to
  implemented and the gate lists moved (4→3 unimplemented); `requires()` stays
  `caps.compute`.
- **GPU culling.** `render/shaders/cull.wgsl` + `cull::GpuCull` cull the
  frame's draws against the camera frustum in a compute pass: each draw's
  world AABB (mesh bounds × model matrix) against the six planes
  `Frustum::from_view_proj` extracts, positive-vertex test and inclusive edge
  identical to the CPU `Frustum::intersects_aabb`. Visible draws get a
  `DrawIndexedIndirectArgs` record (`index_count, 1, 0, 0, 0` — wgpu 31's
  five-u32 layout, not the four the task card assumed) and the scene/depth
  passes issue them through `multi_draw_indexed_indirect`; culled draws get
  zero records and draw nothing. The visible set is index-set-equal to the
  CPU frustum test and the indirect frame is pixel-identical to the direct
  one (`tests/coverage_cull.rs`: cull≡CPU, indirect≡direct, culled-draws-
  contribute-nothing). Records are fixed-slot per draw, not compacted — a
  compacted list would need GPU-driven state grouping; the rationale is in
  the module doc. The `Renderer::cull_enabled` knob is off by default, so
  frames stay byte-identical; shadow draws are not culled.
  `Feature::GpuCulling` flips to implemented and the gate lists moved;
  `requires()` stays `caps.compute`.
- **GPU skinning.** `render/shaders/skin.wgsl` + `anim::GpuSkin` run the CPU
  `skin()`'s exact scheme as a compute pass: weights normalised over the
  bones that exist, the bone matrices blended element-wise in k order, the
  position through the homogeneous divide guard, the normal through the
  inverse transpose of the blend and renormalised — so the two paths agree
  component for component (1e-4 in `tests/coverage_compute.rs`, alongside
  determinism and unnormalized-weight tests). Rest pose, weights and bone
  matrices upload through storage buffers; the skinned output mirrors the
  dynamic vertex buffer's pos/normal order, and `GpuSkin::skin_into` feeds
  straight into `GpuMesh::update_vertices`. `Feature::GpuSkinning` flips to
  implemented and the gate lists moved; the frame draw path is unchanged —
  the animation example keeps using the CPU `skin()`, wiring is a later card.
- **Compute foundation + GPU particle simulation.** `render::compute` is the
  workspace's first compute infrastructure: a workgroup-size helper clamped to
  `Capabilities::max_compute_workgroup_size` (baked into the shader source,
  since `@workgroup_size` is compile-time), storage/uniform buffer helpers, a
  dispatch wrapper and a synchronous copy→`map_async` readback.
  `shaders/particles.wgsl` runs the CPU reference's exact scheme — gravity,
  then drag, then position; ring-buffer emission with the same xorshift64
  stream, cursor and accumulator — across two compute passes per step
  (`integrate`, then `emit`); emission and kill are in-shader, no CPU
  compaction. `GpuSim` (new/emit/step/positions/velocities/alive) is proven
  equivalent to `ParticleSim` within 1e-3 per component over 120 steps,
  deterministic across runs, and recycles dead slots without unbounded growth
  (`tests/coverage_compute.rs`). `Feature::GpuParticles` flips to implemented
  and the gate lists moved; rendering integration is a later card — this ships
  the sim + readback only.
- **Temporal antialiasing (TAA).** The scene pass writes a velocity buffer
  (screen-space motion vectors, `Rg16Float`, MSAA-resolved): every draw
  carries a CPU-computed translation delta (world units/s + dt) through a
  dynamic-offset uniform, and `scene.wgsl` reprojects current and previous
  world positions through the current and previous (jittered)
  view-projections — motion vectors carry camera motion and per-draw
  translation alike. The new `taa.wgsl` resolve reprojects history, clamps
  it to the current frame's 3×3 per-channel neighbourhood and accumulates
  with a `1/min(frame, 8)` ramp; it runs after the DoF/SSAO/SSR flips and
  before the bloom bright extract. Per-frame sub-pixel jitter comes from the
  existing splitmix64 `taa_jitter_offset` sequence applied to `view_proj`
  in NDC before any consumer. `PostSettings::taa_enabled`/`taa_jitter` are
  wired (`Renderer::taa_enabled`/`taa_jitter`, off by default so the
  pre-TAA frame stays the baseline); `Feature::Taa` is implemented and the
  gate lists moved. **Every pixel baseline changed** — statistics/non-black
  checks only from here. Vertex-level animation contributes draw-delta
  velocity only (no per-vertex previous positions exist).
- **Terrain.** `rusty::terrain`: a seeded procedural heightfield —
  PCG32-seeded fbm/ridged noise (reusing the texture noise toolkit),
  bilinear height queries, central-difference normals, slope and
  `[grass, rock, dirt, snow]` splat weights, an optional flat spawn plaza
  (`flatten`), a shared-vertex `MeshBuilder` output with world-XY uv, and
  `splat_rgba` (the weights as a grid-resolution RGBA8 image for upload).
- **Terrain rendering.** The scene pass gains a splat path: `Material::splat`
  marks a material, `Renderer::add_splat_material` uploads the weights
  texture and binds four (albedo, normal) layer textures plus a tints/uv-scale
  block; `scene.wgsl` blends albedo and normals by the sampled weights when
  the flag is on, leaving every plain-material draw pixel-identical. The
  terrain mapping is grass→`Sand` (green tint), rock→`Rock`, dirt→
  `ConcreteFloor` (brown), snow→`ConcreteWall` (near-white).
- **Sky settings + image-based lighting.** `sky.wgsl` no longer hardcodes its
  gradient colours, sun and cloud bounds: the extended `SkyUniform` carries
  them from the renderer's `SkySettings` (`Renderer::set_sky_settings` /
  `sky_settings()`), whose defaults reproduce the literals they replace. The
  scene pass gains an IBL term, flag-gated (`Renderer::ibl_enabled`, off by
  default and pixel-identical when off): irradiance and prefiltered-specular
  cubemaps built from the sky by `sky.rs`'s existing builders (256² faces,
  5 prefilter mips) through the new `Gpu::upload_cubemap` seam, sampled by
  `scene.wgsl` with a Schlick Fresnel for the specular. The maps are built
  lazily on first enable and rebuilt on a settings change — never per frame.
- **Workspace layout.** `crates/rusty` (library), `crates/editor` (binary),
  `examples/{cube,particles,animation,raytracing,demo}` (binaries).
- **`examples/walk`.** First-person walkthrough driven by
  `rusty::player::PlayerController`: windowed mode with mouse-look, WASD,
  Space jump and cursor grab (click to lock, ESC to release); offscreen mode
  runs a deterministic 300-frame script (idle, walk, strafe, jump, idle) and
  prints movement/grounding evidence with a BMP screenshot, failing loudly
  when the run is not a convincing walk. The generated world is an FPS
  walkthrough scene, seeded from `--seed`: a concrete floor, a 36..=50 tree
  forest (merged trunk/foliage meshes, solid trunks), a raised stream canal
  with bank colliders, a walk-in house with a gable roof, door and window
  gaps and a warm interior light, lantern posts along the path, and a ring
  of 12 distant mountain peaks; the evidence line reports the scene
  (`trees= stream= house= mountains= treehash= lights=`) and the gate
  requires forest and peaks, with `treehash` proving seed-sensitive,
  deterministic scatter.
- **`examples/walk` animals.** Four procedural quadrupeds (`animal.rs`) —
  a ten-bone skeleton (root, spine, chest, neck, head, tail, four
  single-segment legs), a box mesh skinned with single-bone weights, and a
  hand-authored idle (3 s) and diagonal walk (1 s) clip pair cross-faded by
  the engine's `Animator` — wander a seeded state machine near the scripted
  path's end (idle 1–4 s → wander target within 180 ups, rejected in the
  stream band, house footprint, tree trunks and out of the scene → walk at
  70 ups/s → arrive or 6 s timeout). Built at the end of the scene's single
  rng stream, so tree and mountain placement is unchanged; every frame the
  herd poses, skins and uploads dynamic vertex buffers like the `animation`
  example (animals are not shadow casters — documented trade). The evidence
  line adds `animals= walking= animalhash=` and the gate requires
  `animals >= 3`.
- **`examples/walk` polish.** The stream's water is an animated CPU vertex
  wave (`water.rs`): a 61×2 grid over the canal whose heights are two summed
  sine waves (120/70 ups wavelengths, 1.6/2.3 rad/s, ≤ 2 ups total, analytic
  per-vertex normals) recomputed and uploaded every frame from the sim clock
  — deterministic, no shader work — and the evidence line reports the final
  wave phase (`waterphase=`). Foliage icosahedrons move from the
  subdivisions-0 workaround shell to subdivisions 1, safe since the ico
  pushback fix (`e31c3b7`); tree positions — and `treehash` — are unchanged.
- **`examples/walk` Android port.** The example builds as an Android cdylib
  (`libmain.so`, winit's NativeActivity path, `android_main` entry) and runs
  the same `App` — windowed loop, simulation and evidence unchanged, stdout
  goes to logcat. Touch replaces mouse and keyboard through `touch.rs`, a
  pure, unit-tested state machine: the left half is a virtual move stick
  (120 px radius, clamped to unit length) folded into the gamepad axes the
  player already reads, right-half drags accumulate look deltas, and a
  right-half tap (< 16 px, < 0.3 s) jumps; multi-touch tracks finger ids
  independently. The desktop behaviour is byte-identical — the touch wiring
  is cfg-gated out of desktop builds.
- **Seam layer.** `plugin::Plugin` and `PluginRegistry` for extension;
  `render::passes::RenderPass` with stage-ordered graph placement;
  `render::features::Feature` and `FeatureGate` for GPU capability negotiation;
  `asset::loader::AssetLoader` and `LoaderRegistry`; `scene::format::SceneFormat`
  and `FormatRegistry`; `physics::backend::PhysicsBackend`;
  `audio::backend::AudioBackend`.
  (Dispatch status per the 2026-12-11 deep review: the plugin system's
  systems/components/loaders/formats and both registries reach live
  subsystems; `RenderPass`, `PhysicsBackend` and `AudioBackend` are stored but
  the frame path does not consult them yet — `docs/architecture.md` marks
  each seam's status.)
- **Engine integration of the seams.** `Engine::features`, `Engine::plugins`,
  `Engine::physics_backend`, `Engine::audio_backend`, `Engine::set_feature`,
  `Engine::feature_active`, `Engine::build_plugins`, `Engine::update_plugins`,
  `Engine::shutdown_plugins`, `Engine::set_physics_backend`,
  `Engine::set_audio_backend`, `Renderer::add_pass` / `pass_names` /
  `run_passes` / `clear_passes`, `AssetServer::add_loader` / `loader` /
  `load`, `SceneGraph::add_format` / `format` / `save_as` / `load_as`.
- **Headless evidence path.** `Engine::render_view`, `Engine::read_pixels`,
  `Engine::write_screenshot`, `rusty::write_bmp`, `Renderer::ensure_offscreen`,
  `Renderer::readback`, `Renderer::readback_offscreen`, `Renderer::offscreen_view`,
  `Renderer::offscreen_texture`.
- **Dynamic meshes.** `GpuMesh::dynamic`, `update_vertices`, `update_indices`,
  `set_index_count`, `vertex_capacity`, `index_capacity`.
- **Engine owns the window.** `Engine::window` keeps the winit window alive for
  the engine's lifetime so the surface stays valid.
- **CI.** fmt, clippy with `-D warnings`, the full test suite, a per-crate
  `--fail-under-lines 95` coverage gate, and a headless job that runs every
  binary and uploads its screenshots.
- **Documentation.** `docs/README.md` as the index, `docs/architecture.md`,
  `docs/adr/README.md` with ten decision records, `docs/subsystems.md` for the
  generated content, and the editor, demo and examples specs.
- **Post-chain resolves.** FXAA edge antialiasing (console-quality family) and
  a depth-of-field gather blur driven by a single-sample depth pre-pass — both
  selectable, both on in the demo. `Feature::Fxaa` and `Feature::Dof` are
  implemented; the gate reports them active.
- **SSAO.** Screen-space ambient occlusion (`shaders/ssao.wgsl`): a 16-tap
  golden-angle hemisphere kernel over the single-sample depth pre-pass, with
  normals from screen-space depth derivatives and per-pixel rotation from a
  deterministic 4×4 PCG32 noise tile. Decision (a): the pass writes
  `scene*occlusion` into its own full-resolution target and the post chain
  flips its input to it, composing over the DoF output when both run; the
  depth pre-pass now runs for `dof_enabled || ssao_enabled`.
  `Renderer::ssao_enabled/ssao_radius/ssao_intensity` mirror the
  `PostSettings` knobs, and intensity 0 is a pixel-identical pass-through.
  `Feature::Ssao` is implemented; the gate reports it active.
- **SSR.** Screen-space reflections (`shaders/ssr.wgsl`): a view-space ray
  march against the single-sample depth pre-pass — world position and normal
  reconstructed from depth + inverse view-proj and screen-space partials,
  `ssr_steps` linear steps over a fixed 256-unit reach, eight bisections
  refining a crossing, a centre+four-tap cross blur of the sampled reflection
  (no temporal history — TAA lands in a later lane), screen-edge rejection and
  a 16-pixel border fade. The pass writes `scene + reflection` into its own
  full-resolution target and the post chain flips its input to it, composing
  over the SSAO/DoF output when they run; the depth pre-pass now runs for
  `dof_enabled || ssao_enabled || ssr_enabled`. `Renderer::ssr_enabled/
  ssr_steps/ssr_intensity` mirror the `PostSettings` knobs (off by default),
  and intensity 0 is a pixel-identical pass-through. Per-material roughness is
  not available at post-chain time (no G-buffer), so the Fresnel-ish weight
  carries the specular term and roughness folds into `ssr_intensity`.
  `Feature::Ssr` is implemented; the RayTracing→Ssr fallback chain is live.
- **Serialized pipeline cache.** `Renderer::with_pipeline_cache` and
  `Renderer::pipeline_cache_data()` persist compiled pipelines across runs,
  feature-gated per adapter and degradable to `None` when the device lacks
  `Features::PIPELINE_CACHE`.
- **Deferred-work record.** `docs/deferred-work.md` — the remaining GPU lanes
  with prerequisites and blockers, the seam-story refactor, the upstream-blocked
  items, the decisions on record, and the recommended order.
- **First-person player controller.** `rusty::player` (`PlayerConfig` +
  `PlayerController`, re-exported at the crate root): a CPU-only controller —
  input → look/move/jump/view-bob → `Camera` — with collision through the
  rapier capsule character controller and Quake-unit tuning (320 ups/s run,
  32×32×56 hull, autostep).

### Changed

- **The walk example's procedural trees: multi-blob canopy, tapered trunk,
  per-tree seeded variation.** The walk forest's tree mesh (`examples/walk/
  src/scene.rs` — `rusty::vegetation` is untouched; the demo's vendored CC0
  landscape stays as-is) now grows each tree as a 2–3 segment stacked box
  trunk tapering to 0.5·r half-width at the top and leaning along a seeded
  offset, under a 3–5 blob icosahedron canopy: a main blob on the leaned
  trunk top plus satellites ringing it at seeded angles, distances and
  radii, a quarter of the satellites at subdivisions 0 (60 verts) and the
  rest at subdivisions 1 (240 verts) — an irregular crown replacing the old
  single-sphere silhouette at mid distance. Every draw comes from the
  existing scatter rng stream, so the same seed grows the same tree; trunks
  and foliage stay merged per kind (two draws), and each tree keeps its one
  static box collider — physics is byte-identical (evidence `moved`/`jumps`/
  `grounded`/counts unchanged). The seed-0 forest grows 16632 → 37992 verts
  (trunks 1032 → 2592, foliage 15600 → 35400, 65 → 170 blobs): 2.28× the
  old total, and the per-tree worst stays under the 4× budget (1308 ≤ 2016).
  Probes: `forest_vertex_total_grew_past_the_old_baseline` (red at the old
  16632, green at 37992), `canopy_silhouette_span_grew_past_the_old_baseline`
  (widest canopy pixel span over seeds 0..15 at a fixed camera: 75 → 88 px,
  mean 61.1 → 64.4), `forest_is_deterministic_per_seed` (vertex bytes),
  `per_tree_vertex_budget_within_four_times_old`. The walk BMP refreshes
  deliberately (old md5 840db2e4…, new md5 c4dc2a2b…; evidence keeps
  moved=949.0 jumps=1 grounded=268/300 trees=43 mountains=12 lights=3
  animals=4 waterphase=1.72 — `treehash`/`animalhash`/`walking` move with
  the rng stream); cube/wide/pool/colonnade/overlay/nopost/editor/
  plugin_demo stay cmp-identical to the 50f9514 baselines.
- **The landscape preset's composition pose: a photographic view, not a
  top-down ridge view.** The preset's eye moves from (-611, 1314, 656) looking
  down the ridge to (317, -679.7, 291) — 110 ups above the terrain, 2.3x the
  player's eye — looking WNW across the lake basin at the west tree cluster
  (target (-606, 502, -209), pitch -18.4°, horizon at row 200 of 600). The new
  `landscape_composition_pose_frames_the_world` stakes the frame with four
  pixel probes (sky-band row range in the upper third, lower half ground,
  canopy-sky adjacencies, water pixels present): red on the old pose (sky band
  to row 276, 3 adjacencies), green on the new (0..214, 352). The eye spot is
  the scatter ring's clearance pick (nearest tree 401 ups), so no instance
  shards the frame. The landscape baseline refreshes deliberately (old md5
  f17217f2…, new md5 82f75514…, final evidence avg 18.59 ms against the old
  11.52 ms — the new frame draws the lake and the far cluster);
  cube/wide/pool/colonnade/overlay/nopost/walk stay cmp-identical. The
  windowed orbit rig initializes from the pose, so the orbit start and `F`'s
  FPS view share the same subject.
- **The landscape richness pass: denser scatter, foliage-tinted forest trees.**
  Plan A's tree/rock targets rise 48/20 → 96/36 and plan B's 320 → 520 grass
  instances (bushes 12 → 16, tufts 308 → 504), all through the same seeded
  scatter rules (water line, slope thresholds, plaza/lake exclusions) — only
  the plan counts changed, and the placement evidence reports
  `trees/96 rocks/36 grass/504 bushes/16`. The forest tree kind's tint shifts
  from the dark green-brown `[0.32, 0.42, 0.24]` to a believable canopy green
  `[0.22, 0.38, 0.16]` at roughness 0.95 → 0.90, so the tree masses read as
  foliage, not dark rock-tint shards. `landscape_renders_nature_colors_and_canopy_range`
  gains a foliage probe: the mean hue of the box's green-dominant, non-teal
  pixels in (100, 140)-(420, 300) — a box holding six forest tree bases — must
  stay under 112° (red→green: the pre-change frame measures 122.5°, the
  post-change 103.8°); the canopy-rows probe keeps its (350, 150)-(680, 300)
  box (70 rows in 40..=120). Landscape tick cost is unchanged within noise:
  the 960×600 final evidence reports avg 22.66 ms against the pre-change
  22.27 ms at 120 frames, the one-time pipeline-compile peak (≈2.57 s)
  dominating both; the steady-state frame cost is ≈1.24 ms before and after.
  cube/wide/pool/colonnade/overlay/nopost/walk stay cmp-identical to the
  pre-change baselines.
- **The landscape drops the forest.glb override-texture binding and moves the
  pose back to mid-distance.** forest.glb's single image is a tint/shade ramp,
  not picture art: bound as the forest-tree material's override albedo (W2)
  it read as flat green/grey shards at the pose that framed it, so the forest
  tree kind now falls back to its per-kind `TexId` tint — `Rock` under a
  green-brown foliage tint (`FOREST_TREE_TINT`) — which reads as foliage mass
  at mid-distance. The code path is removed, not flagged off: no
  `add_material_override` registration and no `AssetServer` entry (a
  registration nothing samples would be a dead binding). nature.glb's authored
  `COLOR_0` and the CC0 PBR terrain are untouched. The landscape pose moves
  from beside the cluster (eye (-1190, 580, 300), ~447 ups to the tree group)
  to eye (-611, 1314, 656) / look-at (-1450, 250, 140) — eye→target 1450 ups,
  ≈2.6× the old cluster distance — where canopies read as canopies: the probe
  box's canopy rows land at 68 (40..=120 at 600 px; the shard-close-up pose
  measured 126) and the eye stays ≥150 ups clear of any instance. Tests:
  `landscape_renders_nature_colors_and_canopy_range` replaces W2's two probe
  tests (red→green: the pre-change frame scores 126 rows against the
  40..=120 range), `forest_tree_material_has_no_override_binding` pins the
  fallback spec; cube/wide/pool/colonnade/overlay/nopost/walk stay
  cmp-identical to the pre-change baselines.
- **Stale feature lists fixed.** The README table and `docs/architecture.md`
  listed SSAO (and, in architecture.md, DoF and FXAA — flagged stale in
  `AGENTS.md`) as unimplemented; both now report the shipped set. Fixed in
  the same turn as the SSAO lane that made them stale.
- **Stale feature lists fixed, again.** The same two files listed SSR as
  unimplemented and the RayTracing→Ssr fallback as dormant; both now report
  the shipped set. Fixed in the same turn as the SSR lane that made them
  stale.
- **Documentation consolidated.** The eight lane specs the rework was built
  from move to `docs/archive/lane-specs/` with a README that says what they
  were and what supersedes them; their design knowledge is rewritten against
  current paths in `docs/subsystems.md`. `docs/plan.md` and `docs/balance.md`
  described the deleted FPS layer and are archived with the rest.
- **The engine crate is named `rusty`.** `crates/engine` becomes
  `crates/rusty`; the package and lib are `rusty`. The crate's inner
  `pub mod engine` is unchanged, so in-crate paths stay `crate::engine::…` and
  external ones are `rusty::engine::…`.
- **`app::windowed_event`** is extracted from `main.rs` so the windowed loop's
  event handling is testable with a dummy `WindowId`.
- **Lint levels live in the workspace `Cargo.toml`.** `clippy.toml` rejects a
  `[lints.*]` table outright, so the tables that were in it never ran; they are
  now `[workspace.lints.*]`, scoped to `clippy::all`, with the pedantic,
  nursery and cargo groups and their exemption list recorded as comments.
- **`verify.sh` runs two coverage gates at 95**, matching CI, and builds the
  release binaries the headless steps run.
- **Frame assembly.** One encoder and submit per frame instead of three; one
  shader module per file instead of one per pipeline (13 → 4); a shared post
  pipeline layout; sky and scene merged into a single MSAA pass (the MSAA
  attachment is cleared once instead of stored and reloaded); the overlay
  pipeline routed through the shared cache; MSAA depth stored discarded (the
  depth consumers use the single-sample pre-pass instead).

### Fixed

- **The mesh-shader path degrades on software rasterizers instead of
  crashing them (ledger MSH-2).** lavapipe advertises the mesh-shader
  feature in its caps, so the mesh path engaged on CI's lavapipe runner,
  where its LLVM codegen aborted building the pipeline — `LLVM ERROR:
  Cannot emit physreg copy instruction`, SIGABRT inside
  `coverage_mesh::mesh_draws_pixel_identical_to_raster` (CI run
  49291790666). The engine's degrade rule says nothing panics/aborts:
  `Capabilities` now records a `software_rasterizer` flag from the adapter
  name (one shared pure fn, `render::backend::software_rasterizer`, reused
  by the caps fold, the `meshpass` build guard and `coverage_render.rs`'s
  tolerance gate), `mesh_shaded()` folds it in, and the mesh gate requires
  `mesh_shaders && !software_rasterizer` — a software adapter never builds
  or runs the mesh pipeline. The `coverage_mesh` rendering tests skip with
  a log on software backends (belt-and-braces); on Metal the equivalence
  test still runs and asserts the path engaged. Upstream bug worth
  reporting: lavapipe's LLVM should not abort on a valid mesh pipeline.
- **The demo integration tests' scratch dirs are per-process (ledger F5).**
  The `scratch()` helper keyed its temp dir by test name only
  (`demo_example_<name>`), so two *concurrent* `cargo test` processes running
  the same demo test shared one dir and could collide through the helper's
  `remove_dir_all` (F5, noted by the 2026-12-14 flake card; that card's
  verdict was environmental — this is hygiene hardening, not the flake fix).
  The dir name now carries `std::process::id()`, mirroring the engine test
  helpers' pattern (`coverage_asset.rs` et al.). Pre-change repro attempt:
  50 concurrent runs of the same test (simultaneous starts, 2 s-staggered,
  and 0.75 s-staggered × 11 slots) all stayed green — the collision window
  (another process's `remove_dir_all` landing between a demo's BMP write and
  the test's read, ~0.2 s of a ~7.7 s cycle) was not hit on the test environment, so
  the mechanism is recorded as real-by-inspection, unproven-by-repro.
  Post-change control: 22 concurrent runs (11 slots × 2 rounds) all pass,
  each process leaving its own `demo_example_<name>_<pid>` dir.
- **The remaining example integration tests' scratch dirs are per-process
  (ledger F6, the F5 follow-up).** The seven example test files F5 flagged
  out of scope — `raytracing`, `plugin_demo`, `particles`, `animation`,
  `cube` (`example.rs` + `workspace_headless.rs`) and `walk` — keyed their
  temp dirs by fixed names (`<crate>_example_bmp`,
  `examples_workspace_headless`, `walk_example_<name>`), so concurrent
  `cargo test` processes shared them. Every one of these now carries
  `std::process::id()`, same style as F5's demo change; a grep over
  `examples/` shows every `temp_dir().join` site pid-suffixed. Concurrency
  control: 4 concurrent `cargo test` processes per touched crate, all 24
  runs green, one pid-suffixed dir per process.
- **The demo integration tests no longer read a screenshot the instant a
  subprocess exits.** During a full verify run on 2026-12-14,
  `fps_script_walks_and_stays_grounded` and
  `landscape_model_placement_is_deterministic` each hit a transient ENOENT on
  the BMP path the demo subprocess had just written with exit 0. Diagnosis
  (agent-43): no code path in the tree can produce it — the demo writes the
  BMP synchronously before exit (`write_bmp`; `fail()` otherwise), the test
  helper reaps the child (`Command::output`) before reading, the screenshot
  path flows verbatim from the test's absolute argument to `File::create` (no
  CWD/TMPDIR resolution, no path construction), the suite runs serially, and
  nothing in the workspace deletes the scratch dirs — so the mechanism is
  environmental (a one-off in the harness environment; 10/10 targeted repro
  iterations and the rerun stayed green). Guard: the helper's post-run reads
  now poll a missing path briefly with backoff (10 attempts, ~1.1 s bound)
  and the panic names the path, so a real path bug still fails — never masked
  by a bare retry; two regression tests cover the guard (a late file is
  picked up; a missing path fails naming it after the bounded poll).
- **`assets/models/CREDITS.md` no longer lists art that was never vendored.**
  A directory audit (agent-44, 2026-12-14) found the CC0 table carrying rows
  for `spacebase.glb` and `crew.glb` (KayKit Space Base Bits / Character
  Animations) while `assets/models/` holds only `forest.glb`, `nature.glb` and
  `polytrees.glb`; no code references the two missing files anywhere
  (`examples/`, `crates/`, `tools/`, `docs/`: zero hits), and git history
  shows they were **never committed** — the file was born at `dcd2248` with
  both rows already present, while only forest+nature landed. The rows are
  removed from the live table (the intro's "three CC0 asset packs" count
  corrected to the one Kay pack the directory actually carries) and preserved
  verbatim in a dated audit note so the licensing history stays auditable; the
  stale "See the repository README" pointer (no such section exists) now
  points at `docs/subsystems.md` + `examples/demo/src/models.rs`. Every
  vendored file keeps its attribution; no binaries touched.
- **The four post-chain pass-through tests no longer fail on the software-Vulkan
  runner.** `ssao_intensity_zero_is_pixel_identical_to_ssao_off`,
  `ssr_intensity_zero_is_pixel_identical_to_ssroff`,
  `ssr_rays_that_miss_contribute_nothing` and
  `dof_focus_at_the_known_distance_is_a_passthrough` compare a frame against a
  control that took one more (identity) Rgba16Float copy through the linear
  sampler — bit-exact on Metal, not on lavapipe. Measured on the CI-class
  software rasterizer (llvmpipe, LLVM 15.0.6, via the Linux CI
  container): every differing byte differs by exactly 1 LSB, 5–36 bytes of
  24576 per test, **zero NaN/Inf** in the float targets — legitimate
  software-rasterizer float noise, not a miss-ray or blend defect (the shaders
  are untouched). The four tests now assert a documented tolerance there
  (max per-channel delta ≤ 8/255, mean ≤ 2/255 — measured max 1, mean
  ≤ 0.0015 byte) gated on the adapter name (`llvmpipe`/`lavapipe`/
  `swiftshader`; lavapipe reports as `llvmpipe`), and keep the byte-for-byte
  `assert_eq` on every hardware backend. Green on lavapipe and on Metal.
- **The offscreen editor evidence path is deterministic across processes.**
  Two runs of the same unchanged binary wrote different BMPs (~3.7k pixels at
  1600×900×8 frames): the headless loop advanced the wall clock, and the wall
  clock feeds `time.elapsed` — which the renderer reads as `SceneView::time`
  for the sky's cloud animation and the per-draw velocity delta — and
  `frame_ms`, which the profiler panel draws as its timeline. The loop now
  advances a fixed 1/60 s virtual clock (`EditorApp::tick_offscreen`,
  `app::OFFSCREEN_DT`); the loop itself moved to `app::run_offscreen` so the
  integration tests can drive it. Regression test
  `tests/offscreen_determinism.rs::two_offscreen_runs_write_byte_identical_bmps`
  runs the whole path twice in one process at 1280×720 and compares the
  screenshots byte for byte: it fails on the wall clock and passes on the
  virtual one. The windowed loop keeps the wall clock.
- **ssao.wgsl derivatives hoisted above the sky branch.** Same UB class as the
  SSR fix: `dpdx`/`dpdy` after a non-uniform early return are undefined where a
  2x2 quad's helper lanes straddle the sky/geometry boundary. Latent on this
  Metal device (no reproducer), hardened on the SSR precedent; the horizon-band
  boundary pixels change ≤15/255 (previously-undefined values becoming
  defined), interior pixels bit-identical, three independent processes agree.
- **The rapier character controller stalled on thin/sloped colliders.** A
  capsule walking a slope built from thin boxes (or resting against any thin
  edge) came to a dead stop partway: its bottom cap settles exactly one
  controller-offset from the slab's top edge, every shape cast then reports a
  time-of-impact-0 hit with an edge normal tilted ~55° off vertical, rapier's
  default 45° `max_slope_climb_angle` classifies that contact as an unclimbable
  wall, the autostep slope check rejects the step as "too steep", and the slope
  handler zeroes the frame's motion — frozen, grounded, forever. `RapierWorld::
  move_character` now builds its controller with a 60° climb limit
  (`MAX_SLOPE_CLIMB_ANGLE`), which covers the thin-collider edge-normal band
  while keeping near-vertical walls walls; verified across thin/solid slabs in
  all four directions. Upstream class, still open in rapier 0.36 (dimforge/
  rapier#1068, #1019): slabs whose top edge sits ~12–16 ups above the floor
  present steeper edge normals that no wall-preserving limit covers.
  Regression test `character_keeps_climbing_a_thin_slab_staircase` (fails on
  the 45° default, passes on 60°).
- **SSR reflections were nondeterministic.** `fs_ssr` reconstructed the world
  position and took its `dpdx`/`dpdy` normal derivatives *after* the non-uniform
  sky early-return, so a 2×2 quad straddling the sky/geometry boundary computed
  them from partially-inactive helper lanes — undefined in non-uniform control
  flow. On Metal those lanes read garbage, the reflected ray differed run to
  run, and two identical SSR frames scattered by a few bytes. The world position
  and derivatives are now taken in uniform control flow above every branch (sky
  pixels reconstruct a far-plane position and discard it); fully-geometry quads
  are bit-identical, so only the previously-undefined boundary pixels change.
  Regression test `ssr_frames_are_byte_identical_across_fresh_renderers`.
- **Depth decode in `dof.wgsl` and `ssr.wgsl`.** The `Depth32Float` resolve
  stores NDC z directly; both shaders applied a `[0,1]` remap the format does
  not use, compressing DoF's CoC distances and SSR's depth comparisons toward
  the camera (SSR's "hits" were self-consistent artifacts on a sheet about
  half-way to the camera). Both now mirror `ssao.wgsl`'s decode exactly;
  regression tests pin the stored convention on both sides and the DoF
  focus passthrough is byte-identical at the subject's distance.
- **SSAO reconstruction was world/view-confused.** `ssao.wgsl` unprojected
  through `inv_view_proj` (clip→world) but flipped the hemisphere toward the
  world origin, decoded the depth resolve with a `[0,1]` remap the
  `Depth32Float` resolve does not use, and derived the pixel-to-world factor
  from `view_proj[1][1]` (zero for level cameras). Off-origin cameras got a
  wrongly-oriented, wrongly-scaled kernel. Now world-space end to end,
  flipped toward `camera_pos` like `ssr.wgsl`, with an off-origin
  regression test.
- **`MeshBuilder::ico` subdivision pushback** normalized the world-space
  position instead of the direction from the sphere centre, collapsing every
  off-origin sphere with `subdivisions >= 1` into a clump near
  `center.normalized() * radius + center` (the demo's column finials rendered
  as clumps; the walk example worked around it at subdivisions 0). Pushback
  is now `center + (v - center).normalized() * radius`, with a degenerate
  zero-length guard; regression tests cover the off-origin subdivided case,
  the unchanged origin-centred path and the untouched subdivisions-0 path.
- **The 2026-12-11 deep review campaign** (findings and fixes in
  `docs/review-2026-12-11-deep.md`, seven commits):
  - **Clock:** `Engine::tick`/`frame` advanced `Time` a second time after
    `Clock::tick` — every reading ran at 2x wall clock. One advance per tick.
  - **Timestep:** the eight-step cap banked its surplus, growing the
    accumulator without bound under sustained slow frames; the backlog is
    dropped at the cap.
  - **Scheduler:** `threads()` collapsed every pool to 1; the real worker
    count is resolved at construction.
  - **Lighting:** the light uniform reported the unclamped count over a
    16-slot array — a 17th light was a WGSL out-of-bounds read; clamped.
  - **Schedule diagnostics:** a cyclic schedule ran nothing forever in
    silence, and a panicking system's name went nowhere; both are now
    recorded on the schedule and reported once.
  - **Meshlets:** the index buffer referenced each cluster's seed triangle;
    every cluster drew one triangle. Running base fixed, with an
    index-coverage assertion the old test could not express.
  - **Cluster grid:** `cluster_bounds` read P23/P33 out of `P*V`'s last
    column as P22/P23 — wrong for any translated camera (11x off at the
    demo's depths). Reconstructed from row lengths instead, with a
    moved-camera test proven red against the old code.
  - **Bloom:** the "vertical" pass re-ran the horizontal kernel (a streak,
    not a glow) at the wrong texel size; a real `fs_blur_v`, target-sized
    texels, and `bloom_iterations`/`bloom_threshold` now drive the chain.
  - **Tonemap:** the selection was data nothing read; ACES/Reinhard/filmic
    are wired through `PostUniform.tonemap_mode`.
  - **Shadow:** the fit folded receivers into the caster box, spending 3-7x
    the texel density; casters only now. The alpha-discard and front-face
    culling asymmetries are documented decisions.
  - **ECS:** `Commands::get` froze at its first fetch (every `get` now
    re-queues); `Commands::spawn`'s docs claimed real handles it never
    returned (docs corrected); `before` constraints were unreachable
    (`schedule_system_ordered`); archetype blocks get a debug-asserted
    alignment base; `Feature::Dog` is `Feature::Dof`.
  - **Feature gate:** `Feature::implemented()` folds into `active()`, so
    "active" always means "runs" — the gate no longer claims ray tracing,
    TAA, SSAO, SSR, GPU particles, GPU skinning or clustered lighting, which
    the renderer does not implement. (FXAA and DoF shipped afterwards in this
    same unreleased cycle — and now SSAO and SSR — are claimed active; with
    SSR shipping, the RayTracing→Ssr fallback chain resolved at "dormant"
    time is live.)
  - **Editor:** windowed clicks were reported at (0,0) (last cursor
    position now rides `PointerButton`); the viewport readback violated
    wgpu's 256-byte row alignment at arbitrary window widths and fed BGRA
    to egui as RGBA; undo/redo lost entity identity on the second cycle
    (shared live-entity state; `ComponentCommand`'s undo/redo targeted the
    same snapshot — component edits were not undoable at all); gizmo and
    inspector drags flooded the undo stack (one coalesced entry per drag);
    the redo button's guard was always true; reparent could not detach and
    recorded phantom commands; the File menu's Open/Save-as/Import/Quit
    were no-ops; the content watcher counted its own errors as changes and
    never applied its documented debounce.
  - **Scene graph:** `parent`'s cycle guard read the hierarchy the wrong
    way round — it refused legal moves under an ancestor while allowing the
    real cycle; fixed and tested in both directions. `parent` returns bool,
    `detach` exists.
  - **Frame path:** `Engine::frame` now runs the plugin hooks; the empty
    `tick_animation`/`tick_particles` stubs are gone; `scene_view` documents
    that it is a placeholder.
  - **Docs and evidence:** lib.rs, passes.rs, the demo's module docs,
    README, CHANGELOG, `docs/architecture.md` (seam status table, frame)
    and the demo's evidence lines now describe the engine that is in the
    repository — `shadows=ortho(2048x2048)`, `reflections=cpu_tlas`,
    `post=bright+blur+composite`, and the lighting grid labelled the CPU
    diagnostic it is.
  - **Hygiene:** LICENSE-MIT/LICENSE-APACHE exist (the manifest declared
    them); the toolchain is pinned to 1.100.1 locally and in CI; CI's
    Vulkan check can no longer pass on a broken ICD; the stats file is
    untracked; `verify.sh` is portable; CHANGELOG/CONTRIBUTING/README
    inconsistencies resolved.
  - **Per-frame churn:** the offscreen `TextureView`, the post bind-group
    layout and the double `view_proj` build are cached/halved; the overlay
    uniform mirrors its WGSL at 16 bytes.

- **Hierarchy rows never saw a click.** `ui.rs` allocated each row with
  `allocate_response(…, click_and_drag())` and then `ui.put` an eye Button and a
  selectable Label on top of it; those tile the row edge to edge, so egui handed
  every press, drag and hover to the children and the row's own response never
  fired. Right-click, drag-to-reparent and hover all silently did nothing.
- **The reparent drop target was pinned to the source row.** egui reports the
  *dragged* widget as `hovered` for the duration of a drag, so the drop target
  never moved off the row the drag started on. It now uses `contains_pointer`.
- **Misaligned component dereference in the ECS.** `World::archetype_for` packed
  components back to back with no padding, so a component needing 8-byte
  alignment landed on a 4-aligned address and `Query1::iter` dereferenced it
  misaligned, aborting with SIGABRT. Alignment is recorded at registration and
  every slot is padded to it.

- **The FPS gameplay layer is gone.** Weapons, bots, match, map, HUD and tuning
  were deleted; the engine material inside them was promoted into
  `crates/rusty`.
- **`SceneView` owns its lists.** Draw, shadow-draw and light lists are owned
  `Vec`s rather than borrowed slices, which is what let `Engine::render` build
  and consume the view without double-borrowing the engine.
- **The offscreen target is in the swapchain format.** It used to be the
  Rgba16Float HDR scene target, which made the composite pass panic.
- wgpu 31 API drift across the backend, renderer, overlay and every pipeline.
- The surface needed the instance's display handle; without it the windowed path
  died on the first frame with `Hal(MissingDisplayHandle)`.
- The swapchain texture was acquired twice per frame, destroying the one that had
  just been rendered into.
- `wgpu` requires every mip level in a texture upload; the chain is now built on
  the CPU at startup.
- The post uniform block's field order did not match the WGSL struct, so
  `exposure` read the `resolution` offset and the frame composited to black.
- The camera uniform block grew from 272 to 288 bytes because a `vec3<u32>` field
  after a `u32` field forces a 16-byte realignment.
- MSAA resolve is a `resolve_target` on the color attachment, not a texture copy.
- A texture cannot be both a colour attachment and a sampled texture in the same
  pass; the bloom chain now has one bind group per pass.
- `f32::sin_cos` returns `(sin, cos)`; destructuring it as `(cos, sin)` had
  swapped every angle in the engine.
- The plane convention was inverted in the brush builders, which made every ray
  cast and collision test pass through geometry.
- Axis-separated collision now requires overlap on all three axes, so a wide
  floor no longer pushes a hull along its own long axis.
- Glyph width was computed from the UV span times the cell width, collapsing
  every glyph to 1.5 pixels.
- The BMP writer swapped red and blue.

## [0.1.0] — the Quake III Arena prototype

The original single-crate FPS: Quake III movement, five weapons, three bots, a
deathmatch arena, a wgpu renderer with shadow maps and a bloom chain, a cpal
mixer over a synthesised bank, and 177 tests.
