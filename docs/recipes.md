# Recipes

Two complete, copy-pasteable patterns built only from the engine's public
seams. Each is exercised end-to-end by an executable test in
`crates/rusty/tests/coverage_recipes.rs` — the snippets below use the same
calls as the test, so if a seam breaks, the test breaks with it.

- **A gameplay loop** — input → scheduled system → physics body → sensor
  pickup → sound + HUD → save. Proven by
  `gameplay_loop_composes_input_physics_events_audio_ui_and_save`.
- **Dynamic / streaming meshes** — allocate a GPU mesh once, rewrite its
  vertices every frame, draw it with the identity model. Proven by
  `dynamic_mesh_recipe_updates_vertices_and_renders`.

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
