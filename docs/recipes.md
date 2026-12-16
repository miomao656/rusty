# Recipes

Three complete, copy-pasteable patterns built only from the engine's public
seams. Each is exercised end-to-end by an executable test in
`crates/rusty/tests/coverage_recipes.rs` — the snippets below use the same
calls as the test, so if a seam breaks, the test breaks with it. A third,
shorter recipe covers the platform entry (desktop/Android); real event
loops cannot run in a unit test, so it is proven by the android-target
compile checks and exercised on a device run instead (see the recorded
device note in Recipe 3). A fourth covers custom shader materials,
proven by `crates/rusty/tests/coverage_custom_shader.rs`,
`crates/rusty/tests/coverage_custom_shader_lit.rs`,
`crates/rusty/tests/coverage_custom_shader_wind.rs`,
`crates/rusty/tests/coverage_custom_shader_textures.rs` and the
`plugin_demo` example.

- **A gameplay loop** — input → scheduled system → physics body → sensor
  pickup → sound + HUD → save. Proven by
  `gameplay_loop_composes_input_physics_events_audio_ui_and_save`.
- **Dynamic / streaming meshes** — allocate a GPU mesh once, rewrite its
  vertices every frame, draw it with the identity model. Proven by
  `dynamic_mesh_recipe_updates_vertices_and_renders`.
- **Running on Android** — the engine builds the event loop
  (`rusty::platform`); the app cdylib only exports `android_main`.
- **Custom shader materials** — register WGSL built on
  `render::custom_shader::PRELUDE` (unlit) or `PRELUDE_TEXTURED`
  (textured: `material_albedo`/`material_normal` helpers bit-identical
  to the standard material); a `Material` selects the pipeline by
  handle; invalid/unknown shaders degrade to the forward path; wind is
  opt-in in-shader (`std_vertex_wind`). Proven by
  `coverage_custom_shader.rs`, `coverage_custom_shader_lit.rs`,
  `coverage_custom_shader_wind.rs`,
  `coverage_custom_shader_textures.rs` and
  `examples/plugin_demo`.
- **GPU skinning** — pose a mesh on the GPU (`GpuSkin`) and draw its
  compute output directly, with no CPU readback. Proven by
  `coverage_gpu_skinning_draw.rs` (Recipe 5, below).

## Recipe 1: a gameplay loop

Hold W, run forward, touch the pickup sensor, hear the pickup, watch the
score survive a save/restore. Assembled from: `InputState` (keyboard, text,
gamepad, touch), `World::schedule_system`, the physics seam (`add_box` /
`add_body` / `add_sensor` / `drain_collision_events`), the audio seam
(`play_sfx`), `render::ui` over `OverlayCmds` +
`Engine::render_view_with_overlay`, and RON persistence
(`World::to_ron` / `Settings::to_ron`).

### 1. Entities and physics bodies

Custom components register by snapshot name before they are inserted;
`Engine::new` registers the built-ins (`Transform`, `RigidBody`, `Name`, …)
for you.

```rust
engine.world.register_component::<Score>("Score");
engine.world.register_component::<Drive>("Drive");
let player = engine.world.spawn("player");
engine.world.insert(player, Transform {
    position: Vec3::new(0.0, 0.0, 2.0),
    ..Transform::default()
});
engine.world.insert(player, RigidBody {
    mass: 1.0, linear_damping: 0.0, angular_damping: 0.0,
    gravity_scale: 0.0, kinematic: false,
});
engine.world.insert(player, Score { score: 0 });
engine.world.insert(player, Drive { velocity: Vec3::ZERO });

let _floor = engine.add_box(
    Vec3::new(0.0, 0.0, -5.0), Vec3::new(500.0, 500.0, 5.0), 0.0);
let player_handle =
    engine.add_body(Vec3::new(0.0, 0.0, 2.0), Vec3::new(2.0, 2.0, 2.0), 1.0);
let sensor_handle =
    engine.add_sensor(Vec3::new(50.0, 0.0, 2.0), Vec3::new(10.0, 10.0, 10.0), 0.0);
// Bind the entity to the body so the backend writes simulated poses back
// into the ECS Transform each step.
engine.physics_as_rapier().expect("built-in physics backend")
    .bind(player, player_handle);
```

### 2. A scheduled system that reads input

Systems receive `&mut World`, the fixed delta and the job scheduler — not
the `Engine`. The usual shape is a per-frame input snapshot shared with the
driver loop (a windowed app fills it from `engine.input.state()`; the test
does the same). The system translates input into intent — here, a desired
velocity on the `Drive` component.

```rust
let input_snapshot = Arc::new(Mutex::new(InputState::new()));
let snapshot = Arc::clone(&input_snapshot);
engine.world.schedule_system(
    "player_move", vec![], move |world, _dt, _scheduler| {
        let input = snapshot.lock().unwrap();
        let forward = if input.is_down(Key::W) { 60.0 } else { 0.0 };
        if let Some(drive) = world.get_mut::<Drive>(player) {
            drive.velocity = Vec3::new(forward, 0.0, 0.0);
        }
    });
```

`Engine::simulate(dt)` runs the schedule every fixed step (physics first,
then systems), so intent written this step is consumed by the driver below
before the next one.

### 3. Input hooks beyond held keys

All of these land on the same `InputState` the snapshot clones:

```rust
engine.input.state_mut().down.push(Key::W);            // held
engine.input.state_mut().pressed.push(Key::Space);     // edge: was_pressed(Key::Space)
engine.input.state_mut().text.push_str("gg");          // typed text (key_with_text)
engine.input.set_gamepad_button(4, true);              // gamepad_button_down(4)
engine.input.set_gamepad_axis(0, 0.5);                 // left stick x (move_axis folds it in)

// Touch (Android): TouchState turns winit touch into stick axes / look
// deltas / a tap-jump edge; apply_touch folds them into the InputState.
let mut touch = TouchState::new(160.0, 120.0);
let _ = touch.down(20.0, 60.0, 1, 0.0);                // left half: stick
let stick = touch.move_(80.0, 60.0, 1, 0.1);
engine.input.state_mut().apply_touch(&stick);          // -> gamepad_axes[0..2]
let _ = touch.down(140.0, 60.0, 2, 0.0);               // right half: look/tap
let tap = touch.up(141.0, 61.0, 2, 0.1);               // quick tap -> jump edge
engine.input.state_mut().apply_touch(&tap);            // -> was_pressed(Key::Space)
assert!(tap.jump);
```

`InputState::move_axis()` already combines WASD/arrows with the gamepad
stick (and normalises); a real windowed loop usually reads that instead of
individual keys. Edge lists and `text` are cleared by `end_frame()` each
frame; held state survives.

### 4. Drive the body and drain sensor events

The driver turns `Drive` into an impulse through the built-in backend's
escape hatch (`physics_as_rapier` — the documented way to reach concrete
`RapierWorld` calls that are not part of the `PhysicsBackend` trait).
With mass 1, no damping and gravity scaled to zero, `Δv × mass` sets the
velocity exactly, so the body glides deterministically:

```rust
for _ in 0..600 {
    *input_snapshot.lock().unwrap() = engine.input.state().clone();
    engine.simulate(step);
    let want = engine.world.get::<Drive>(player)
        .map(|d| d.velocity).unwrap_or(Vec3::ZERO);
    let rapier = engine.physics_as_rapier().expect("built-in physics backend");
    let have = rapier.velocity(player_handle).unwrap_or(Vec3::ZERO);
    rapier.apply_impulse(player_handle, (want - have) * 1.0);
    let events = engine.drain_collision_events();
    let hit = events.iter().any(|e| {
        e.started
            && ((e.a == BodyHandle(player_handle as u32)
                && e.b == BodyHandle(sensor_handle as u32))
                || (e.a == BodyHandle(sensor_handle as u32)
                    && e.b == BodyHandle(player_handle as u32)))
    });
    if hit { picked_up = true; break; }
}
```

Events are an unordered pair `{a, b}` plus `started`; they describe only
the most recent step, so drain after every step.

### 5. React: score, sound, HUD

```rust
engine.world.get_mut::<Score>(player).expect("score").score += 1;
engine.play_sfx(Sfx::Pickup, player_pos, 0.8, 1.0);
```

`play_sfx` dispatches through whatever `AudioBackend` is installed
(`Engine::set_audio_backend` swaps it; offscreen engines start on
`NullAudio`). For file-backed clips, register one with
`engine.assets.load_file_sound(path)` and call `engine.play_sound(handle,
pos, gain, rate)` instead — unknown handles return `false` and play
nothing.

The HUD is immediate-mode over the overlay command list; the mouse/click
come from the same `InputState`:

```rust
let button_rect = Rect { x: 8.0, y: 8.0, w: 120.0, h: 36.0 };
let mut ui = Ui::new();
let mut cmds = OverlayCmds::new(160.0, 120.0);
ui.begin_frame(mouse, clicked);                 // from InputState
let fired = ui.button(&mut cmds, button_rect, "Start");
cmds.text_wrapped(8.0, 52.0, 144.0, &format!("Score {}", score),
                  1.5, [1.0, 1.0, 1.0, 1.0], 1.0, Align::Left); // wraps via render::text_layout

engine.build_overlay();
let mut view = engine.build_scene_view();
view.time = 0.0;
engine.render_view_with_overlay(view, &mut cmds);
let pixels = engine.read_pixels().expect("offscreen frame");
```

### 6. Persist: world snapshot + settings

```rust
let world_ron = engine.world.to_ron();
let restored = World::from_ron_with(&world_ron, |w| {
    w.register_component::<Score>("Score");
    w.register_component::<Drive>("Drive");
})?;
// Restored handles are fresh: resolve the player by its Name component,
// read Score == 1, and restored.to_ron() == world_ron byte-for-byte.

let mut settings = Settings::default();
settings.invert_y = true;
settings.move_speed += 40.0;
let settings_ron = settings.to_ron();
let restored_settings = Settings::from_ron(&settings_ron)?;
```

For windowed apps, `settings::load_settings(path)` / `save_settings(path,
&settings)` wrap the same RON in file I/O (the demo's `--settings PATH`).

Which video rows do what (`Engine::apply_video_settings` is the live
binding): `video.vsync`, `video.fullscreen` and `video.shadows` apply
immediately — shadows flip `Renderer::shadows_enabled` (the shadow pass
is skipped and `shade_lit` custom shaders lose the shadow term too).
`video.msaa` is startup-only: pass
`settings.video().map_or(4, |v| v.msaa)` to `Engine::new_with_msaa`
(1/2/4 supported, everything else falls back to 4) when creating the
engine; a menu change persists and applies on the next launch. The
Video page holds exactly these four rows — there are no post rows:
reflections/SSAO/FXAA/DoF/bloom/exposure/vignette are not settings
rows (seven inert rows that never applied were removed). Drive the
post chain from the application instead: per-scene profiles written
to the renderer's public post fields (`bloom_intensity`,
`fxaa_enabled`, `ssao_enabled`, `exposure`, `vignette`, …) and quality
presets (`Renderer::set_quality`), exactly as the demo does. Older
settings files carrying the removed keys (`video.bloom`, `video.ssao`,
…) still load: unknown keys are ignored and dropped, and the next
save no longer writes them.

### Limits of this pattern (measured, not assumed)

- **Kinematic bodies do not raise sensor events against fixed colliders.**
  A kinematic-position-based body driven through a fixed sensor — via ECS
  `RigidBody { kinematic: true }` sync, via `set_transform`, or via raw
  rapier `set_next_kinematic_position` — emits zero collision events in
  rapier 0.36 (verified against raw `rapier3d`, no wrapper involved).
  Kinematic bodies are the character-query path (`move_character`, shape
  casts — see the walk example); for event-driven triggers use a dynamic
  body, as this recipe does. Kinematic-vs-dynamic pairs are a different
  question and were not part of this measurement.
- **The world snapshot is ECS state only**: components + parent links. It
  does not carry the scene graph (`Engine::save_scene` / `load_scene`
  cover nodes) or physics bodies — a restored game re-creates and
  re-binds its bodies after loading, next to its scene. Restored entity
  handles are fresh; resolve by `Name`.
- Skinned/GPU-compute draw paths are separate seams with their own
  recipes in the examples (`animation`, `particles`) and are not composed
  here.

## Recipe 2: dynamic / streaming meshes

For geometry that changes every frame — a spinning cube, flowing water,
wandering animals, demo columns and banners — allocate the GPU buffers
once with headroom, then rewrite them in place. The production references
are `examples/cube/src/main.rs` (`upload_cube`), `examples/demo`
(columns, banners, particles, props), and `examples/walk`
(`animal.rs`, `water.rs`).

### 1. Allocate once, with headroom

`GpuMesh::dynamic(device, vertices, indices)` creates writable vertex and
index buffers sized for exactly those counts, with `index_count` starting
at 0. Nothing is drawn until you upload and set the count.

```rust
let mesh_id = engine.renderer.add_mesh(
    GpuMesh::dynamic(&engine.gpu.device, 24, 36));
let mat = engine.renderer.add_material(
    Material::new(TexId::Rock).tinted([0.9, 0.25, 0.1, 1.0]).rough(0.9));
```

### 2. Rewrite per frame, draw with the identity model

Vertices are baked in world space (the cube example re-transforms its
base vertices by the world matrix and re-uploads), so the draw's model is
`Mat4::IDENTITY` and the shadow pass sees the same bounds (the upload
keeps `bounds` and the CPU mirror in step):

```rust
let upload = |engine: &mut Engine, center: Vec3| {
    let mut builder = MeshBuilder::new();
    builder.cube(center, Vec3::new(28.0, 28.0, 28.0)); // full size, not half
    let mesh = &mut engine.renderer.meshes[mesh_id as usize];
    mesh.update_vertices(&engine.gpu.queue, &builder.vertices);
    mesh.update_indices(&engine.gpu.queue, &builder.indices);
    mesh.set_index_count(builder.indices.len() as u32);
};

upload(&mut engine, Vec3::new(0.0, -25.0, 0.0));
let mut view = engine.build_scene_view();
view.time = 0.0;
view.draws.push(Draw { mesh: mesh_id, material: mat, model: Mat4::IDENTITY });
engine.render_view(view);
```

### 3. Update vs rebuild

- **Same-count rewrites** (moving/deforming/streaming within the
  allocation): `update_vertices` + `update_indices` +
  `set_index_count` every frame. This is the whole recipe — the test
  rewrites twice and the rendered pixels follow both times.
- **Past capacity**: uploads are clipped to the buffer size
  (`vertex_capacity()` / `index_capacity()`), silently. If your worst
  case can exceed the allocation, size for the worst case up front, or
  allocate a fresh mesh and swap the id in `renderer.meshes`.
- **Topology or material changes**: rebuild. A new `GpuMesh::new(device,
  &builder)` (or a new `dynamic` allocation) plus a new material id;
  static geometry that never changes should stay on the
  `GpuMesh::new` path entirely — the demo's landscape, pool and terrain
  are built that way, and only the animated pieces (columns, banners,
  particles, props, water, animals) pay for dynamic buffers.

### 4. GPU particle quads: expand on the GPU, draw identity

`GpuSim` can draw its particles with no CPU upload at all: a compute
pass (`shaders/particles_draw.wgsl`) expands every slot into a
camera-facing `Vertex` quad in a stable GPU buffer, and
`Renderer::add_gpu_mesh` registers that buffer exactly once. Per
frame — after `emit`/`step`, before the draw — re-expand; the next
frame picks the rewrite up with no renderer call.

```rust
use rusty::render::particles::{GpuSim, ParticleSettings};

// Once: build the sim and register its quad buffer as a mesh. The
// bounds must cover the live particles (culling + shadow fit read
// them; a too-small bounds culls the draw when culling is on).
// `GpuSim::new` needs only compute — the emission RNG is xorshift32
// (PRNG-32), so no shader uses 64-bit integers and every
// compute-capable device runs it; gate on `engine.caps.compute`
// (equivalently the `GpuParticles` feature) and fall back to
// `ParticleSim` where compute is unavailable, as the demo does:
let mut sim = GpuSim::new(
    &engine.gpu.device, &engine.gpu.queue, &engine.caps,
    ParticleSettings { size_start: 16.0, size_end: 1.0, ..Default::default() });
sim.emit(origin, direction, 64);
let bounds = Aabb::new(origin - Vec3::new(120.0, 120.0, 120.0),
                       origin + Vec3::new(120.0, 120.0, 120.0));
let mesh_id = engine.renderer.add_gpu_mesh(
    sim.quad_buffer(), &sim.quad_indices(), bounds);
let mat = engine.renderer.add_material(
    Material::new(TexId::Flat).blended()); // blending comes from the material

// Per frame: step, expand against the current camera, draw identity
// (the quads are already world-space billboards).
sim.step(dt);
sim.expand_quads(&engine.camera);
let mut view = engine.build_scene_view();
view.time = 0.0;
view.draws.push(Draw { mesh: mesh_id, material: mat, model: Mat4::IDENTITY });
engine.render_view(view);
```

Notes and limits:

- **One quad per slot**, in fixed slot order (`quad_indices()`);
  dead slots expand to degenerate zero-area quads (finite, no
  pixels, never stale), so the index buffer never changes as
  particles live and die. `expand_quads` never modifies particle
  state and may be called any number of times between steps.
- **Size/colour over the life**: size and colour (rgb + alpha) ramp
  smoothly from `size_start`/`color_start` to `size_end`/`color_end`
  per particle — unlike a CPU bucket expansion, which approximates
  the ramp with one tinted material per age bucket. The vertex colour
  multiplies albedo incl. alpha, so an opaque material only cuts out
  near alpha 0 while a `blended()`/`faded` material fades — pick the
  material for the look; there is no additive pipeline
  (`ParticleSettings::additive` is read only by the CPU demo path).
- **The demo is the worked example** (`examples/demo`): when
  `engine.caps.compute` holds, each brazier
  column runs a `GpuSim`
  (initial burst `emit(origin, Vec3::Z, 1)`, as the CPU path does),
  registers `sim.quad_buffer()` + `sim.quad_indices()` once, steps per
  frame and calls `expand_quads(&engine.camera)` in its upload; the
  four meshes draw at identity through one shared material tinted
  white, so the expansion's vertex colour is the fire. The dust field
  stays on the CPU in the same frame — a `ParticleSim` expanded into
  the three age-bucket dynamic meshes — so GPU and CPU particles
  coexist per system, not per app. Bounds are derived from the
  settings, not picked: `speed × lifetime + ½|gravity|·lifetime² +
  size_start` on every side of the emitter (drag only shrinks travel,
  so the no-drag term is conservative; the demo's numbers give
  ≈255 ups against a true ≈70-up max rise). Alive counts for evidence
  come from `GpuSim::alive()` readbacks on the evidence cadence (once
  per simulated second, refreshed again when evidence prints), never
  per frame.
- **Fallback**: without compute, stay on the CPU reference —
  `ParticleSim` + `GpuMesh::dynamic` rewritten per frame (§2 above).
  The GPU path needs only compute: the emission RNG is xorshift32
  (PRNG-32), so no shader uses 64-bit integers and adapters without
  `SHADER_INT64` (e.g. Adreno Vulkan on the Android test device) build the compute
  pipelines like any other compute device — the int64 fallback era
  (P-INT64) is gone. The demo's fallback is exactly its pre-GPU path
  (embers and dust in the bucket meshes, no `GpuSim` created), chosen
  once at build time from `caps.compute` and reported as
  `particles=cpu` vs `particles=gpu` (the caps evidence line carries
  `int64=` as an informational adapter fact). The two paths are proven
  slot-identical (`coverage_compute.rs`) and their expanded quads render
  bit-identically (`coverage_gpu_particles_draw.rs`).

## Recipe 3: running on Android

The engine owns the event-loop glue in `rusty::platform`, so an app does
not reimplement the platform entry on either platform:

- Desktop: `rusty::platform::run_native(|| MyApp::new())` —
  `EventLoop::new()`, then the factory, then `run_app`.
- Android: `rusty::platform::run_android(app, || MyApp::new())` —
  `EventLoop::builder()` + `with_android_app(app)` + `build()`, then the
  factory, then `run_app`.

The factory runs **after** the event loop is built, on the main thread.
Both return `Result<(), String>` naming the failing step —
`"event loop: …"` / `"run: …"` — and the caller keeps its own
exit/report policy (the walk/demo `fail(&e)` shape). `run_native` is
desktop-only by design (`#[cfg(not(target_os = "android"))]`): on
Android there is no loop to create until the platform hands over an
`AndroidApp`, which is `run_android`'s argument.

The one thing the engine cannot do for you is export the entry symbol:
android-activity resolves the unmangled `android_main` in the library
the manifest's `android.app.lib_name` meta-data names, so the symbol
must live in the **app's cdylib crate** (walk's lib is `libmain`). The
whole Android entry in the app is:

```rust
#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
pub fn android_main(app: rusty::platform::AndroidApp) {
    rusty::platform::run_android(app, || MyApp::new())
        .unwrap_or_else(|e| fail(&e)); // your exit/report policy
}
```

(`rusty` re-exports `AndroidApp` on Android and enables winit's
`android-native-activity` feature target-gated for its own dep, so
`cargo check -p rusty --target aarch64-linux-android` passes without
relying on an example's feature unification.)

Touch replaces mouse and keyboard through the same `InputState`:
`rusty::input::touch` turns winit touch events into stick axes / look
deltas / a tap-jump edge, folded in with `apply_touch` (Recipe 1 §3;
walk's `touch_step` is the production shape — left-half stick to walk,
right-half drag to look, right-half tap to jump).

The reference packaging is walk's: `examples/walk/android/AndroidManifest.xml`
(package `com.example.rusty.walk`, a `NativeActivity` activity, `hasCode="false"`,
`lib_name` = `main`) plus `tools/make_android_apk.sh`, which builds
`libmain.so` with `cargo ndk`, stages/signs the APK and writes
`/tmp/walk.apk` by default:

```sh
sh tools/make_android_apk.sh            # from the repo root
adb install -r /tmp/walk.apk
adb shell am start -n com.example.rusty.walk/android.app.NativeActivity
adb logcat -d | grep walk:              # stdout goes to logcat
```

Without a device, the compile-level proof is
`cargo check -p rusty --target aarch64-linux-android` and the same for
`-p walk`; with one, the walk process printing `walk: t=…s pos=(…) …`
evidence lines to logcat while alive is the device proof.

On the Android test device (2026-12-15): the APK installs, launches, stays alive and
prints `walk: t=1s..8s pos=(0.0,-0.0,28.0) grounded=true`; the world is
visible on screen (screenshot captured). One trap worth knowing if you
add a `MESH`-visibility binding layout: declaring a stage the device did
not enable fails `create_bind_group_layout` even on adapters that never
run mesh pipelines (Adreno has no `EXPERIMENTAL_MESH_SHADER`). The
velocity/params layout now adds `MESH` visibility only when the device
enabled the feature (`velocity_layout_visibility`); on desktop/CI with
the feature enabled the layout is unchanged.

## Recipe 4: custom shader materials

Your own WGSL, drawn through the engine's scene pass: register the shader
once, then point a `Material` at it. Invalid WGSL and unknown handles
degrade instead of breaking the frame — the material falls back to the
ordinary forward (lit scene) pipeline.

### 1. Register the shader (plugin or app)

The source you register is the engine prelude
(`rusty::render::custom_shader::PRELUDE`) plus your own `vs_main` /
`fs_main`. In a plugin that is one call on the engine the `App` hands
you (the `plugin_demo` shape):

```rust
use rusty::render::custom_shader::PRELUDE;

const BODY: &str = r#"
@vertex
fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
  return std_vertex(inst, input);
}

@fragment
fn fs_main(input: VertexOutput) -> FragmentOutput {
  var out: FragmentOutput;
  let band = fract(input.world.z * 0.06);
  let stripe = select(0.45, 1.15, band < 0.5);
  out.color = vec4<f32>(material.tint.rgb * stripe * input.color.rgb, 1.0);
  out.velocity = motion_vector(input.world);
  return out;
}
"#;

// Inside Plugin::build(&self, app: &mut App) — a failed registration
// registers nothing, so the demo looks the handle up by name later and
// falls back to a plain material when it is absent:
let _ = app.engine.register_custom_shader(
    "tint_stripes", &format!("{PRELUDE}\n{BODY}"));
```

`Engine::register_custom_shader(name, wgsl)` (delegating to
`Renderer::register_custom_shader`) validates under wgpu error scopes
around both the shader module and the pipelines: syntax errors, a missing
`vs_main`/`fs_main`, or a type/layout mismatch in either variant return
`Err("custom shader '<name>': …")` and register nothing — an existing
same-name pair is left untouched. Two variants are built from the one
module under a single error scope: the opaque-phase pipeline and a
transparent variant mirroring the scene transparent pipeline (depth
writes off, `LessEqual` compare; same targets/blend/vertex layout/layout/
MSAA/pipeline cache). Re-registering a name that succeeded before
replaces both pipelines in place and returns the same handle.
`Engine::custom_shader_handle(name)` / `renderer.custom_shader_handle(name)`
resolve a name back to its handle.

### 2. Select it on a material

```rust
let mat = engine.renderer.add_material(
    Material::new(TexId::Flat)
        .tinted([1.9, 0.55, 0.18, 1.0])
        .custom_shader(handle),
);
```

The pipelines are built with the scene pipeline's state — same pipeline
layout, vertex layout, two colour targets (colour + velocity), depth
state and 4× MSAA (the transparent variant mirrors the scene transparent
pipeline: depth writes off, `LessEqual`) — so a custom draw binds the
same four groups as a scene draw: globals, this material, per-draw
params at the draw's original slot, and the flag-off instance group.

### 3. What the prelude gives you

- **Uniforms**: the whole of group 0 comes from the shared
  scene-lighting chunk (`shaders/scene_lighting.wgsl`, see below):
  `camera` (`view_proj`, `prev_view_proj`, `camera_pos`, `sun_dir`, fog,
  `time`, resolution, `light_count`), `light_block` (the shadow
  view-projection and point lights), the shadow map/sampler, the IBL
  params + irradiance/prefiltered cubes + sampler, and the cluster
  params/lights/lists (bindings 0–10, all bound every frame by the scene
  pipeline layout custom pipelines build on). Then `material` (`tint`,
  `roughness`, `metallic`, `emissive`, `alpha`, `splat_flag`,
  `override_flag`, `wind`, `emissive_rgb`, `uv_transform`),
  `draw_params` (`velocity` xyz = per-draw translation velocity in
  units/s with dt in `w`, the column-major `model`, `model_on.x`), and
  `instance`/`instance_matrices` at group 3 (flag-off for view draws).
- **Interfaces**: `VertexInput` (pos/normal/uv/tangent/colour at
  locations 0–4), `VertexOutput` (clip plus world/normal/uv/tangent/
  light_uv/colour at 0–5) and `FragmentOutput` (`color` at 0,
  `velocity` at 1 — both targets are always written).
- **Helpers**: `std_vertex(inst, input)` — the engine's standard vertex
  path (instance/model transform, clip, light UV), so depth pre-pass,
  shadow pass and post consumers agree with your colour pass;
  `std_vertex_wind(inst, input)` — the same path plus the standard
  wind sway, gated on `material.wind.x` (see §4); and
  `motion_vector(world)` — the scene shader's exact screen-space
  velocity formula, so TAA reprojects custom draws like scene draws.
  Write `out.velocity = motion_vector(input.world)`. Writing your own
  `vs_main` instead? Call the chunk's `wind_displace(world,
  material.wind)` yourself (gated on `material.wind.x > 0.5` the same
  way) to opt into exactly the standard sway.
- **Lighting**: `shade_lit(albedo, world, normal, light_uv, roughness,
  metallic, emission)` — the engine's full lit-fragment calculation
  (IBL/hemisphere ambient, sun lambert + specular, clustered-or-forward
  point lights, your emissive term, sun-shadow modulation, fog), plus
  `shadow_attenuation` / `fog_amount` / `screen_uv` if you want the
  pieces. The chunk is the single source of truth: `scene.wgsl`,
  `scene_wind.wgsl` and this prelude all assemble from
  `shaders/scene_lighting.wgsl`, so a custom shader calling `shade_lit`
  cannot drift from the standard material's math — and the chunk's
  `wind_displace` is likewise the one wind displacement both
  `scene_wind.wgsl` and `std_vertex_wind` call. The sun-shadow term
  follows the renderer's runtime toggle (`Renderer::shadows_enabled`,
  the camera block's `shadows_on` flag): off means no shadow
  contribution for custom and standard materials alike. The lit pattern for a
  plain (untextured) material:

  ```wgsl
  @fragment fn fs_main(input: VertexOutput) -> FragmentOutput {
    let albedo = material.tint; // or textureSample(...) — see below
    let n = normalize(input.normal);
    var o : FragmentOutput;
    o.color = vec4<f32>(shade_lit(albedo, input.world, n, input.light_uv,
        material.roughness, material.metallic,
        (albedo.rgb * material.emissive_rgb.w + material.emissive_rgb.rgb) * material.emissive),
        albedo.a * material.alpha);
    o.velocity = motion_vector(input.world);
    return o;
  }
  ```

  `normal` is the final shaded normal (any normal mapping already
  applied and normalised), `world`/`light_uv` come from `std_vertex`,
  and `emission` is the material emissive term — pass your own
  effect's term there, or add to the `shade_lit` result (a rim term,
  say). For a `TexId::Flat` material this pattern differs from the
  standard pipeline only by the Flat normal map's TBN tilt (measured:
  ≤20/255 max byte diff, 1.56 mean frame-wide in
  `coverage_custom_shader_lit`); sampling the material's normal slot and
  applying TBN yourself reproduces the standard frame bit-identically
  (also proven there).

  **Textured pattern** — start from
  `rusty::render::custom_shader::PRELUDE_TEXTURED` instead of `PRELUDE`:
  it is `PRELUDE` plus the group-1 texture bindings (albedo 0, normal
  1, sampler 2, terrain splat slots 4..=13, override albedo/normal
  14/15) and three helpers that reproduce `scene.wgsl`'s
  override/splat/plain sampling exactly:
  `material_uv(uv)` applies the material's `uv_transform`;
  `material_albedo(uv)` is the override-aware sample `* material.tint`
  (the per-vertex colour multiply stays at the call site, as in the
  scene shader); `material_normal(uv)` is the override-aware
  tangent-space normal *before* TBN. The names `albedo_tex`,
  `normal_tex`, `linear_sampler`, `override_albedo_tex`,
  `override_normal_tex`, `material_uv`, `material_albedo` and
  `material_normal` are reserved in a `PRELUDE_TEXTURED` shader — do not
  redeclare them (registration fails instead of shadowing). Registration
  is the same one call, with the textured prelude:

  ```rust
  use rusty::render::custom_shader::PRELUDE_TEXTURED;

  let _ = app.engine.register_custom_shader(
      "textured_lit", &format!("{PRELUDE_TEXTURED}\n{BODY}"));
  ```

  ```wgsl
  @vertex fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
    return std_vertex(inst, input);
  }

  @fragment fn fs_main(input: VertexOutput) -> FragmentOutput {
    var albedo = material_albedo(input.uv);
    var nm = material_normal(input.uv);
    albedo *= input.color;
    if albedo.a * material.alpha < 0.02 { discard; }
    var n = normalize(input.normal);
    let t = normalize(input.tangent - n * dot(n, input.tangent));
    let b = cross(n, t);
    let tbn = mat3x3<f32>(t, b, n);
    n = normalize(tbn * nm);
    let color = shade_lit(albedo, input.world, n, input.light_uv,
        material.roughness, material.metallic,
        (albedo.rgb * material.emissive_rgb.w + material.emissive_rgb.rgb) * material.emissive);
    var velocity = motion_vector(input.world);
    return FragmentOutput(vec4<f32>(color, albedo.a * material.alpha), velocity);
  }
  ```

  With that fragment head a textured custom material renders
  bit-identically to the standard material on the same `Material`
  (proven in `coverage_custom_shader_textures` on a real `TexId::Sand`
  albedo — including a non-identity `uv_transform` and per-material
  texture overrides registered through `add_material_override`, both
  inherited through the helpers). The helpers take the raw
  interpolated UV and apply the transform themselves; call them from
  the fragment stage. They also carry the terrain splat branch: its
  slots (group 1, bindings 4..=13 — the four albedo/normal layer pairs,
  the weights texture and the 80-byte `SplatParams` block) are exposed,
  and `material_albedo`/`material_normal` follow `scene.wgsl`'s
  override → splat → plain order — the splat branch samples the weights
  at the raw UV and the layers at `splat.uv_scale`, blends the four
  tinted layers without `material.tint`, and returns the weighted-sum
  tangent normal *un-normalised* (the caller's `normalize(tbn * nm)`
  does that, as in the scene shader). A custom splat material renders
  bit-identically to the standard splat material (proven in the same
  suite).

### 4. Blending, and what is NOT supported

- **Blending / the transparent pass (§A2-blend).** Routing follows the
  material alone: a valid custom material that `is_transparent`
  (`blend` set, `alpha` < 1, or tint alpha < 1) joins the transparent
  pass — sorted back-to-front by model translation together with the
  ordinary transparent draws, drawn after the opaque phase through the
  custom transparent pipeline with depth writes off, so the WGSL
  fragment alpha is the blend alpha and transparent custom draws are
  skipped in the depth pre-pass like ordinary transparent draws. An
  opaque custom material stays in the opaque phase (submission order,
  depth writes on). Use `discard` for cutouts.
- **Wind (§A2-wind).** Routing skips the wind pipeline for custom
  draws — a custom material stays on its custom pipeline even when
  `Material::wind(amplitude, frequency)` is set, so the *shader*
  applies the sway: call `std_vertex_wind(inst, input)` instead of
  `std_vertex`, or `wind_displace(world, material.wind)` from your own
  `vs_main`. The enabled flag, amplitude and frequency come from the
  material (`material.wind`); with the flag off, `std_vertex_wind` is
  exactly `std_vertex`. The displacement is the shared chunk's
  `wind_displace` — the standard wind material's exact sway (proven
  bit-identical in `coverage_custom_shader_wind`, including under a
  per-draw model). Like the standard wind pipeline, shadows do not
  sway (the shadow pass keeps the unswayed vertex path).
- **Mesh-shader and cull-indirect routing.** Opaque custom draws ride
  the mesh-shader path when it is armed (`Renderer::mesh_enabled`) and
  the draw is unblocked — not wind-flagged, within the draw-table
  capacity, and carrying a mesh-data group. Their mesh variant keeps the
  engine's task/mesh stages and uses the custom `fs_main` as the
  fragment stage, so the vertex math is still the prelude's `std_vertex`
  the raster path uses. Transparent, wind-flagged and skinned custom
  draws stay raster (`draws_fallback` on an armed frame), and a custom
  instanced entry routes through its mesh variant when the adapter's
  task-grid limit fits; a wind-flagged instanced custom entry stays
  raster because a standard instanced entry never sways while
  `std_vertex_wind` does. Custom draws still skip the cull-indirect
  records (direct `draw_indexed` / `draw_mesh_tasks`); when any valid
  custom draw is present — or any transparent draw — the frame bypasses
  cull indirect records (pixels unchanged, culling saving lost).
- **Instancing (§A2-instancing).** The instanced queue honours
  `custom_shader`: an entry whose material carries a valid handle draws
  through the custom pipeline with its instance group bound at group 3,
  so the per-instance matrix applies — as long as your `vs_main` passes
  the instance index into the prelude helper:

  ```wgsl
  @vertex fn vs_main(@builtin(instance_index) inst: u32, input: VertexInput) -> VertexOutput {
    return std_vertex(inst, input); // instance branch picks instance_matrices[inst]
  }
  ```

  (`std_vertex_wind(inst, input)` likewise applies the instance transform
  first, then the sway — the one way to get wind *and* instancing; the
  standard instanced path never sways.) A transparent custom material
  instanced uses the transparent variant (depth writes off) but stays
  unsorted in the instanced phase; an ordinary transparent instanced
  material keeps the legacy behaviour (scene pipeline, depth writes on).
  An unknown handle degrades to the scene pipeline, byte-identically (proven
  in `coverage_custom_shader_instancing`, where a textured lit custom
  shader reproduces the standard instanced material bit-identically and a
  vertex stage ignoring `inst` visibly collapses the instances). A
  non-wind custom instanced entry with a valid handle rides the mesh
  path when it is armed and fits the adapter's task-grid limit
  (counted `instanced_routed`); a wind-flagged instanced custom entry
  stays raster (`instanced_fallback`), because the mesh stage has no
  wind math while `std_vertex_wind` sways. What remains unsupported:
  per-instance velocity/motion — the entry's velocity slot is zeroed,
  like standard instanced draws.
- **Custom vertex displacement.** Depth/shadow/SSAO/DoF keep the
  standard vertex path; displacing beyond `std_vertex` (or the
  sanctioned `std_vertex_wind`/`wind_displace` sway) desyncs them.
- **Lights and textures.** Lighting is the engine's, via `shade_lit`
  (§3 above) — sun, point/clustered lights, IBL, shadows and fog all
  come from the shared chunk. What is *not* supported: lights of your
  own beyond the engine's scene lights (no extra shadow-casting lights,
  no per-material light lists), and the mesh-shader path for
  transparent, wind-flagged or skinned custom draws (opaque custom
  draws ride it; above). Textures (§3): the
  base `PRELUDE` declares no texture bindings of its own, but the
  material group's texture slots are bound by the pipeline layout, so a
  custom shader may declare its own —
  `@group(1) @binding(0) var albedo_tex : texture_2d<f32>;`,
  `@group(1) @binding(1) var normal_tex : texture_2d<f32>;`,
  `@group(1) @binding(2) var linear_sampler : sampler;` — and sample its
  albedo/normal there (apply any normal map/TBN yourself, then pass the
  result as `shade_lit`'s `normal`). `PRELUDE_TEXTURED` spells that out
  for the standard path: override-aware albedo/normal sampling with the
  material's uv transform and tint, bit-identical to the standard
  material (the textured pattern in §3). The terrain splat branch is
  reproduced too (slots 4..=13 are exposed through the same helpers;
  §3 above); what still stays on the raster pipelines is the mesh path
  for transparent, wind-flagged and skinned custom draws, and instanced
  transparent custom draws stay unsorted (above).

## What proves it

- `crates/rusty/tests/coverage_recipes.rs` —
  `gameplay_loop_composes_input_physics_events_audio_ui_and_save` and
  `dynamic_mesh_recipe_updates_vertices_and_renders` compose the seams
  above against a real offscreen `Engine` and assert on recorded audio,
  collision-event handles, rendered pixels and byte-identical RON
  round-trips.
- Per-seam depth lives in the neighbouring suites:
  `coverage_input` (input/touch/gamepad), `coverage_physics_events`
  (sensors and event pairs), `coverage_audio_clips` (clip playback),
  `coverage_world_save` (snapshot validation), `coverage_draw_model`
  (per-draw models vs baked vertices), `coverage_transparency`.
- Recipe 3 (Android): the platform error-wording unit test in
  `crates/rusty/src/platform.rs`, the android-target `cargo check`s for
  `rusty` and `walk`, and the walk APK exercised on a Android test device (entry
  symbol exported from `libmain.so`; `walk: t=… grounded=true` lines in
  logcat while alive; screenshot captured).
- Recipe 4 (custom shaders): `crates/rusty/tests/coverage_custom_shader.rs`
  (colour/tint/model/depth, invalid-WGSL errors, unknown-handle degrade
  in both phases, transparent back-to-front blending + shared sort with
  ordinary transparent draws + depth-pre-pass skip, opaque-phase
  control, engine lookup/replace, instanced use, prelude-formula pin),
  `coverage_custom_shader_lit.rs` (exact plain-branch lit reproduction
  bit-identical + measured bounds for the simple pattern),
  `coverage_custom_shader_wind.rs` (wind opt-in bit-identical), and
  `coverage_custom_shader_textures.rs` (`PRELUDE_TEXTURED` textured lit
  bit-identical on a real albedo texture, uv-transform and
  per-material-override variants, terrain splat parity, prelude opt-in
  pin, reserved-name rejection, `PRELUDE`-only contract),
  `coverage_custom_shader_instancing.rs` (instanced custom ≡ standard
  instanced bit-identical with rotation/scale instance matrices +
  no-instance-vertex and ordinary-model controls, striped own-effect,
  transparent-variant blending with depth-write-off probe, legacy
  ordinary-transparent depth-write-on control, unknown-handle degrade,
  custom instanced entry routed through the mesh path when armed, pixels
  identical to mesh-off, `std_vertex_wind` instance+sway),
  `coverage_mesh.rs` (standard and custom opaque draws pixel-identical on
  the mesh path with visible geometry, wind/transparent custom draws
  staying raster);
  plus `examples/plugin_demo`
  (the plugin registers `tint_stripes` in
  `build`; evidence `shader=tint_stripes`; the cube renders striped
  through the custom pipeline).

## Recipe 5: GPU skinning (draw the compute output directly)

Pose a skinned mesh entirely on the GPU and draw the compute output —
no CPU readback, no per-frame vertex upload. The pass
(`render::anim::GpuSkin`) transforms position/normal through the bone
blend (the exact `anim::skin` oracle math) and copies uv/tangent/colour
through a shared 64-byte record; the renderer draws that buffer through
its skinned pipelines.

```rust
use rusty::render::anim::GpuSkin;
use rusty::render::mesh::Vertex;
use rusty::render::renderer::Draw;

// Once (or whenever the mesh/skeleton shape changes): build the pass for
// the rest mesh's vertex count and the skeleton's bone count, upload the
// rest attributes (full Vertex records — colour alpha is dropped, the
// skinned layout reads alpha 1.0) and the per-vertex weights, then
// register the mesh under its indices with the posed bounds.
let caps = /* the engine's Capabilities */;
let mut skin = GpuSkin::new(&device, &queue, &caps, rest.len() as u32, bones.len() as u32);
skin.set_rest(&rest);                       // &[Vertex]; short slices default
skin.set_weights(&indices4, &values4);      // [[u32; 4]] / [[f32; 4]] per vertex
let mesh = renderer.add_skinned_mesh(&indices, &skin, posed_bounds);

// Per frame: upload the current world bone matrices, run the pass, draw
// with an ordinary Draw (model applies on top of the pose).
skin.set_bones(&world_bones);
skin.skin();
view.draws.push(Draw { mesh, material, model });
```

Notes and degradations (also in the `render::anim`/`render::renderer`
module docs):

- Re-posing is `set_bones` + `skin()` only — the vertex buffer handle
  never changes, so no re-registration. `set_input(positions, normals)`
  remains the pos/normal-only upload seam (c/d lanes default).
- Depth pre-pass and shadow draws use the same skinned layout, so a
  posed caster shadows from its posed geometry.
- Wind and custom shaders are ignored on skinned draws (no wind variant
  exists for the record layout; a custom pipeline would misread it) —
  the skinned scene/transparent pipeline draws them instead.
- The instanced queue does not support skinned meshes, and the
  ray-tracing path skips them (their CPU mirror is empty).
- Any skinned draw bypasses the cull's indirect records for the frame
  (direct draws, pixels unchanged).

Worked example and the CPU fallback pattern — the demo's two courtyard
banners (`examples/demo/src/main.rs`, card B2-skin-b) do exactly this, with
the decision taken once at build time from `engine.caps.compute` and
carried per banner as `skin: Option<GpuSkin>` / `gpu_mesh: Option<u32>`:

- Compute available: `rest` is the strip's local bind pose (the mount is
  **not** baked in), `add_skinned_mesh` registers it under bounds inflated
  from the rest AABB (30% of each axis extent + 10% of the longest extent
  + 4 ups per side — the flat-in-Y strip needs the longest-extent term to
  cover its Y bend), and each frame is `set_bones(&posed)` + `skin()` with
  the draw carrying `Draw { mesh: gpu_mesh, model }`. The demo prints
  `skinning=gpu` in its evidence line.
- No compute: the same `posed` matrices feed the CPU `skin()` oracle into
  a dynamic mesh with `model` baked into the vertices, drawn at
  `Mat4::IDENTITY` (`skinning=cpu`). Both lists that consume the banner —
  the scene draws and the shadow casters — take the chosen `(mesh, model)`
  pair from one helper, so the paths cannot drift apart.

Second and third worked consumers — the animation character and the walk
herd (card B2-skin-c) — take the same one-time decision from
`engine.caps.compute` at build time, each with one honest difference:

- **Animation** (`examples/animation/src/main.rs`): the character's rest
  vertices are the bind-local records the CPU oracle consumes
  (positions/normals/uvs/tangents, white colour); the skinned mesh
  registers under the bind-local AABB inflated by the same formula
  (30%/axis + 10% longest + 4 ups), and the character draws at identity
  in both the scene and shadow lists through one `draw_mesh()` pair.
  Per frame on the GPU path: `set_bones(&posed)` + `skin()` only — no
  CPU skin, no vertex rebuild, no upload. Evidence: a startup
  `caps compute=` line and `skinning=gpu|cpu` per second and on the
  final line.
- **Walk** (`examples/walk/src/animal.rs`): each animal builds its own
  `GpuSkin` over the local bind pose; the world transform
  (`translation(pos) * rotation_z(yaw)`, defined once in a
  `world_matrix` helper) moves from the CPU vertex bake into
  `Draw.model`, rewritten per frame by `Herd::update` as the animal
  moves. Bounds are the local bind AABB inflated by the same formula,
  unit-tested to cover every posed vertex across both clips; animals
  remain non-shadow-casters, so the bounds feed only the cull.
  Evidence has the identical shape (`caps compute=` at startup,
  `skinning=` per second and final).
- No compute: both examples keep their previous CPU paths unchanged
  (dynamic mesh + `skin()` oracle; walk's baked world transform,
  animation's world-space upload; identity draws) — `skinning=cpu`.

Pixel note: the posed geometry is identical either way (the equivalence
test above; the demo's wide/pool captures are byte-identical with the fit
held neutral). The one visible delta of the GPU path is indirect:
registering real bounds admits the banners into the shadow fit (the CPU
dynamic meshes carry empty bounds), so the fitted shadow box follows the
banner mounts and the courtyard shadow texel grid shifts — a few percent
of pixels at shadow edges, measured per BMP in the CHANGELOG. The walk
and animation consumers (B2-skin-c) follow the same shape: `walk.bmp`
is byte-identical (animals cast no shadows, so no fit change reaches
the frame), while `animation.bmp` moves by 25 px (max Δ73, bbox
x479–493 y345–366 of 960×600, deterministic across captures) — the
character is a shadow caster whose CPU dynamic mesh carried empty
bounds, so the fit skipped it and the registered real bounds now frame
the fitted map; the GPU/CPU pose drift (~1e-4 per vertex from FMA
contraction — an empty-bounds probe differs from the CPU baseline by
30 px in the same region, same-surface shadow flips, no silhouette
pixels) flips the remaining PCF comparisons at the self-shadow
boundary. Numbers per BMP in the CHANGELOG.

Proven by `crates/rusty/tests/coverage_gpu_skinning_draw.rs`: posed
skinned frames match the CPU-oracle control bit-for-bit (shadow edges
aside), moving bones move the render, models/depth/shadows/transparency
and the SSAO depth pre-pass all agree, and the custom-shader fallback is
byte-identical to the plain skinned draw. The readback seam
(`GpuSkin::skinned`/`skin_into`) stays proven by `coverage_compute.rs`.
