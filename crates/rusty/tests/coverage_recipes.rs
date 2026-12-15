//! Executable recipes (plan §A9 gameplay loop + §A4 dynamic meshes): the two
//! patterns `docs/recipes.md` teaches, proven end-to-end against the public
//! seams — input → scheduled system → physics → sensor event → audio → HUD
//! overlay → RON save/restore, and a dynamic GPU mesh whose vertices are
//! rewritten per frame.
//!
//! The player is a dynamic body with gravity scaled to zero, velocity-set by
//! impulse each fixed step: deterministic, and on the path that emits
//! collision events. A kinematic-position-based body driven through a fixed
//! sensor emits none in rapier 0.36 (verified against raw rapier3d — see
//! `docs/recipes.md` "Limits"); kinematic bodies are the character-query
//! path (`move_character` / shape casts), not the event path.

use std::sync::{Arc, Mutex};

use rusty::asset::texture::TexId;
use rusty::audio::backend::{AudioBackend, NullAudio, PlayRequest};
use rusty::audio::synth::Sfx;
use rusty::ecs::World;
use rusty::ecs::component::{Component, Name, RigidBody, Transform};
use rusty::engine::Engine;
use rusty::input::touch::TouchState;
use rusty::input::{Button, InputState, Key};
use rusty::math::{Mat4, Vec3};
use rusty::physics::backend::BodyHandle;
use rusty::render::backend::Camera;
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::overlay::OverlayCmds;
use rusty::render::renderer::{Draw, Material};
use rusty::render::ui::{Rect, Ui};
use rusty::settings::Settings;

/// Serialise GPU device creation across this test binary.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Game score: the custom component the recipe persists in the world snapshot.
#[derive(Clone, Debug, PartialEq)]
struct Score {
    score: u32,
}

impl Component for Score {
    fn to_ron(&self) -> String {
        format!("(score: {})", self.score)
    }
    fn from_ron(text: &str) -> Option<Self> {
        let inner = text.trim().trim_start_matches('(').trim_end_matches(')');
        let part = inner.strip_prefix("score:")?;
        Some(Score {
            score: part.trim_end_matches(')').trim().parse().ok()?,
        })
    }
    fn clone_box(&self) -> Box<dyn Component> {
        Box::new(self.clone())
    }
    fn equal(&self, other: &dyn Component) -> bool {
        self.to_ron() == other.to_ron()
    }
    fn properties() -> Vec<rusty::reflect::PropertyDesc> {
        vec![rusty::reflect::PropertyDesc::new(
            "score",
            rusty::reflect::TypeKind::U32,
        )]
    }
    fn name(&self) -> &'static str {
        "Score"
    }
}

/// What the movement system wants the player's velocity to be, in engine
/// units per second. The fixed-step driver turns it into an impulse.
#[derive(Clone, Debug, PartialEq)]
struct Drive {
    velocity: Vec3,
}

impl Component for Drive {
    fn to_ron(&self) -> String {
        format!(
            "(velocity: ({}, {}, {}))",
            self.velocity.x, self.velocity.y, self.velocity.z
        )
    }
    fn from_ron(text: &str) -> Option<Self> {
        let inner = text.trim().trim_start_matches('(').trim_end_matches(')');
        let part = inner
            .strip_prefix("velocity:")?
            .trim()
            .trim_start_matches('(');
        let mut nums = part.trim_end_matches(')').split(',');
        let v = Vec3::new(
            nums.next()?.trim().parse().ok()?,
            nums.next()?.trim().parse().ok()?,
            nums.next()?.trim().parse().ok()?,
        );
        Some(Drive { velocity: v })
    }
    fn clone_box(&self) -> Box<dyn Component> {
        Box::new(self.clone())
    }
    fn equal(&self, other: &dyn Component) -> bool {
        self.to_ron() == other.to_ron()
    }
    fn properties() -> Vec<rusty::reflect::PropertyDesc> {
        vec![]
    }
    fn name(&self) -> &'static str {
        "Drive"
    }
}

/// An audio backend recording every one-shot, forwarding to [`NullAudio`]
/// (the same double shape as `coverage_audio_clips.rs`).
struct RecordingPlays {
    inner: NullAudio,
    plays: Arc<Mutex<Vec<PlayRequest>>>,
}

impl AudioBackend for RecordingPlays {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn enabled(&self) -> bool {
        self.inner.enabled()
    }
    fn volume(&self) -> f32 {
        self.inner.volume()
    }
    fn set_volume(&mut self, volume: f32) {
        self.inner.set_volume(volume)
    }
    fn set_listener(&mut self, position: Vec3, right: Vec3, forward: Vec3) {
        self.inner.set_listener(position, right, forward)
    }
    fn play(&mut self, request: PlayRequest) {
        self.plays.lock().unwrap().push(request);
        self.inner.play(request);
    }
    fn set_loop(&mut self, id: Sfx, on: bool, gain: f32) {
        self.inner.set_loop(id, on, gain)
    }
    fn reap(&mut self) {
        self.inner.reap()
    }
    fn stop_all(&mut self) {
        self.inner.stop_all()
    }
    fn render_block(&mut self, out: &mut [f32]) {
        self.inner.render_block(out)
    }
    fn samples_played(&self) -> u64 {
        self.inner.samples_played()
    }
    fn voice_count(&self) -> usize {
        self.inner.voice_count()
    }
}

/// The recipe, end to end: hold W → the scheduled system writes a drive
/// velocity → the driver impulses the dynamic player → the sensor reports
/// `Started` → score, pickup sound, HUD button, overlay render → world +
/// settings RON round-trips.
#[test]
fn gameplay_loop_composes_input_physics_events_audio_ui_and_save() {
    let _gpu = gpu_lock();
    let step = 1.0 / 60.0;
    let mut engine = Engine::new(None, None, 160, 120, step, 1);
    let plays = Arc::new(Mutex::new(Vec::new()));
    engine.set_audio_backend(Some(Box::new(RecordingPlays {
        inner: NullAudio::new(),
        plays: Arc::clone(&plays),
    })));

    // --- World setup: player entity (Transform + dynamic RigidBody with
    // --- gravity off + Score + Drive), bound to a physics body. ----------
    engine.world.register_component::<Score>("Score");
    engine.world.register_component::<Drive>("Drive");
    let player = engine.world.spawn("player");
    engine.world.insert(
        player,
        Transform {
            position: Vec3::new(0.0, 0.0, 2.0),
            ..Transform::default()
        },
    );
    engine.world.insert(
        player,
        RigidBody {
            mass: 1.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 0.0,
            kinematic: false,
        },
    );
    engine.world.insert(player, Score { score: 0 });
    engine.world.insert(
        player,
        Drive {
            velocity: Vec3::ZERO,
        },
    );

    let _floor = engine.add_box(Vec3::new(0.0, 0.0, -5.0), Vec3::new(500.0, 500.0, 5.0), 0.0);
    let player_handle = engine.add_body(Vec3::new(0.0, 0.0, 2.0), Vec3::new(2.0, 2.0, 2.0), 1.0);
    let sensor_handle =
        engine.add_sensor(Vec3::new(50.0, 0.0, 2.0), Vec3::new(10.0, 10.0, 10.0), 0.0);
    engine
        .physics_as_rapier()
        .expect("built-in physics backend")
        .bind(player, player_handle);

    // --- The scheduled movement system: reads a per-frame input snapshot
    // --- (shared with the driver, the way a windowed loop hands
    // --- `engine.input` state to its systems) and writes the desired
    // --- velocity. Forward is +X at yaw 0. -------------------------------
    let input_snapshot = Arc::new(Mutex::new(InputState::new()));
    let snapshot = Arc::clone(&input_snapshot);
    engine
        .world
        .schedule_system("player_move", vec![], move |world, _dt, _scheduler| {
            let input = snapshot.lock().unwrap();
            let forward = if input.is_down(Key::W) { 60.0 } else { 0.0 };
            if let Some(drive) = world.get_mut::<Drive>(player) {
                drive.velocity = Vec3::new(forward, 0.0, 0.0);
            }
        });

    // --- Input hooks: held key + edge, typed text, gamepad, touch. -------
    engine.input.state_mut().down.push(Key::W);
    engine.input.state_mut().pressed.push(Key::Space);
    engine.input.state_mut().text.push_str("gg");
    engine.input.set_gamepad_button(4, true);
    assert!(engine.input.state().was_pressed(Key::Space));
    assert_eq!(engine.input.state().text, "gg");
    assert!(engine.input.state().gamepad_button_down(4));

    // Touch: left-half stick drag folds into the gamepad axes; a right-half
    // tap queues the jump (Space) edge — walk's Android wiring.
    let mut touch = TouchState::new(160.0, 120.0);
    let _ = touch.down(20.0, 60.0, 1, 0.0);
    let stick = touch.move_(80.0, 60.0, 1, 0.1);
    engine.input.state_mut().apply_touch(&stick);
    assert!(
        engine.input.state().gamepad_axes[0] > 0.4,
        "touch stick did not fold into the axes: {:?}",
        engine.input.state().gamepad_axes
    );
    let _ = touch.down(140.0, 60.0, 2, 0.0);
    let tap = touch.up(141.0, 61.0, 2, 0.1);
    assert!(tap.jump, "a quick right-half tap must fire the jump edge");
    engine.input.state_mut().apply_touch(&tap);
    assert!(engine.input.state().was_pressed(Key::Space));

    engine.input.state_mut().mouse_position = (60.0, 20.0);
    engine.input.state_mut().buttons_pressed.push(Button::Left);

    // --- Drive: refresh the snapshot, run one fixed step, apply the
    // --- system's drive velocity as an impulse (mass 1, no damping, no
    // --- gravity: the body glides at exactly the wanted velocity), drain
    // --- events. The impulse lands before the NEXT step, so read the
    // --- Drive from the world the system just wrote. ---------------------
    let mut picked_up = false;
    for _ in 0..600 {
        *input_snapshot.lock().unwrap() = engine.input.state().clone();
        engine.simulate(step);
        let want = engine
            .world
            .get::<Drive>(player)
            .map(|d| d.velocity)
            .unwrap_or(Vec3::ZERO);
        let rapier = engine
            .physics_as_rapier()
            .expect("built-in physics backend");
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
        if hit {
            picked_up = true;
            break;
        }
    }
    assert!(picked_up, "the player never triggered the pickup sensor");
    let player_pos = engine
        .body_position(player_handle)
        .expect("player body position");
    assert!(
        player_pos.x > 38.0,
        "player stopped before the sensor span 40..60: {player_pos:?}"
    );

    // --- React: score + pickup sound through the audio seam. -------------
    engine
        .world
        .get_mut::<Score>(player)
        .expect("score component")
        .score += 1;
    engine.play_sfx(Sfx::Pickup, player_pos, 0.8, 1.0);
    assert_eq!(
        engine.world.get::<Score>(player).map(|s| s.score),
        Some(1),
        "score did not increment on the pickup"
    );
    {
        let recorded = plays.lock().unwrap();
        assert_eq!(
            recorded.len(),
            1,
            "the pickup play never reached the backend"
        );
        assert_eq!(recorded[0].id, Sfx::Pickup);
        assert_eq!(recorded[0].position, player_pos);
        assert_eq!(recorded[0].gain, 0.8);
        assert_eq!(recorded[0].rate, 1.0);
    }

    // --- HUD: immediate-mode button over OverlayCmds, then a real
    // --- overlay render that changes the frame. --------------------------
    let button_rect = Rect {
        x: 8.0,
        y: 8.0,
        w: 120.0,
        h: 36.0,
    };
    let mut ui = Ui::new();
    let mut cmds = OverlayCmds::new(160.0, 120.0);
    let mouse = engine.input.state().mouse_position;
    let clicked = engine.input.state().button_pressed(Button::Left);
    ui.begin_frame(mouse, clicked);
    assert!(
        ui.button(&mut cmds, button_rect, "Start"),
        "a click inside the button did not fire"
    );
    ui.begin_frame((1000.0, 1000.0), true);
    assert!(
        !ui.button(&mut cmds, button_rect, "Start"),
        "a click outside the button fired"
    );
    assert!(
        !cmds.vertices.is_empty(),
        "the button drew no overlay vertices"
    );

    engine.build_overlay();
    let mut plain_view = engine.build_scene_view();
    plain_view.time = 0.0;
    engine.render_view_with_overlay(plain_view, &mut OverlayCmds::new(160.0, 120.0));
    let plain = engine.read_pixels().expect("plain offscreen frame");
    let mut ui_view = engine.build_scene_view();
    ui_view.time = 0.0;
    engine.render_view_with_overlay(ui_view, &mut cmds);
    let with_ui = engine.read_pixels().expect("overlay offscreen frame");
    assert!(
        with_ui.iter().any(|&b| b != 0),
        "the overlay frame is entirely black"
    );
    assert_ne!(
        plain, with_ui,
        "the overlay draw did not reach the rendered frame"
    );

    // --- Save: world snapshot + settings RON round-trip. -----------------
    let world_ron = engine.world.to_ron();
    let restored = World::from_ron_with(&world_ron, |w| {
        w.register_component::<Score>("Score");
        w.register_component::<Drive>("Drive");
    })
    .expect("world snapshot restores");
    let restored_player = restored
        .entities()
        .into_iter()
        .find(|e| {
            restored
                .get::<Name>(*e)
                .is_some_and(|n| n.value == "player")
        })
        .expect("restored player entity");
    assert_eq!(
        restored.get::<Score>(restored_player).map(|s| s.score),
        Some(1),
        "the score did not survive the snapshot"
    );
    assert_eq!(
        restored.to_ron(),
        world_ron,
        "the restored world does not serialise byte-identically"
    );

    let settings = Settings {
        invert_y: true,
        move_speed: Settings::default().move_speed + 40.0,
        ..Settings::default()
    };
    let settings_ron = settings.to_ron();
    let restored_settings = Settings::from_ron(&settings_ron).expect("settings restore");
    assert_eq!(restored_settings.invert_y, settings.invert_y);
    assert!(
        (restored_settings.move_speed - settings.move_speed).abs() < 1e-4,
        "move_speed drifted: {} vs {}",
        restored_settings.move_speed,
        settings.move_speed
    );
    assert_eq!(
        restored_settings.to_ron(),
        settings_ron,
        "restored settings do not serialise byte-identically"
    );
}

/// Disable the post chain so frames are a pure function of the draws
/// (mirrors `coverage_draw_model.rs`).
fn isolate(renderer: &mut rusty::render::renderer::Renderer) {
    renderer.taa_enabled = false;
    renderer.fxaa_enabled = false;
    renderer.dof_enabled = false;
    renderer.ssao_enabled = false;
    renderer.ssr_enabled = false;
    renderer.bloom_iterations = 0;
    renderer.bloom_intensity = 0.0;
    renderer.vignette = 0.0;
    renderer.exposure = 1.0;
}

/// Mean x of the pixels that differ from the empty-scene control frame, and
/// how many there are. Robust to the sky gradient because the control shares
/// camera, time and post settings — only the draws differ.
fn changed_centroid_x(frame: &[u8], control: &[u8], width: u32) -> (f64, usize) {
    let mut sum = 0usize;
    let mut count = 0usize;
    for (i, px) in frame.chunks(4).enumerate() {
        if px != &control[i * 4..i * 4 + 4] {
            sum += (i as u32 % width) as usize;
            count += 1;
        }
    }
    let mean = if count == 0 {
        0.0
    } else {
        sum as f64 / count as f64
    };
    (mean, count)
}

/// The dynamic-mesh recipe: allocate once with headroom, upload vertices +
/// indices, draw with the identity model; then rewrite the vertices (the
/// same buffer) to move the cube and draw again. The moved cube's changed
/// pixels must follow the rewrite — twice, so a one-shot upload cannot pass.
#[test]
fn dynamic_mesh_recipe_updates_vertices_and_renders() {
    let _gpu = gpu_lock();
    let (w, h) = (128u32, 96u32);
    let mut engine = Engine::new(None, None, w, h, 1.0 / 60.0, 1);
    isolate(&mut engine.renderer);
    // Yaw π looks down -X with +Z up, so world +Y is screen-right: the
    // rewrite below moves the cube along Y and the centroid must follow.
    engine.camera = Camera::new(
        Vec3::new(80.0, 0.0, 0.0),
        std::f32::consts::PI,
        0.0,
        w as f32 / h as f32,
    );

    let mat = engine.renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.9, 0.25, 0.1, 1.0])
            .rough(0.9),
    );
    let mesh_id = engine
        .renderer
        .add_mesh(GpuMesh::dynamic(&engine.gpu.device, 24, 36));

    // The per-frame rewrite (cube example's `upload_cube` shape): rebuild
    // the CPU vertices at the new centre, upload into the same buffers.
    // `MeshBuilder::cube` takes the full size, so scale 28 = half-extent 14.
    let upload = |engine: &mut Engine, center: Vec3| {
        let mut builder = MeshBuilder::new();
        builder.cube(center, Vec3::new(28.0, 28.0, 28.0));
        let mesh = &mut engine.renderer.meshes[mesh_id as usize];
        mesh.update_vertices(&engine.gpu.queue, &builder.vertices);
        mesh.update_indices(&engine.gpu.queue, &builder.indices);
        mesh.set_index_count(builder.indices.len() as u32);
    };
    let render_frame = |engine: &mut Engine, with_mesh: bool| -> Vec<u8> {
        let mut view = engine.build_scene_view();
        view.time = 0.0;
        if with_mesh {
            view.draws.push(Draw {
                mesh: mesh_id,
                material: mat,
                model: Mat4::IDENTITY,
            });
        }
        engine.render_view(view);
        engine.read_pixels().expect("offscreen frame")
    };

    let control = render_frame(&mut engine, false);

    upload(&mut engine, Vec3::new(0.0, -25.0, 0.0));
    let left = render_frame(&mut engine, true);
    let (centroid_left, count_left) = changed_centroid_x(&left, &control, w);

    upload(&mut engine, Vec3::new(0.0, 25.0, 0.0));
    let right = render_frame(&mut engine, true);
    let (centroid_right, count_right) = changed_centroid_x(&right, &control, w);

    // Second rewrite back to the start: the mesh must track again.
    upload(&mut engine, Vec3::new(0.0, -25.0, 0.0));
    let left_again = render_frame(&mut engine, true);
    let (centroid_again, _) = changed_centroid_x(&left_again, &control, w);

    assert!(
        count_left > 100 && count_right > 100,
        "the dynamic cube barely drew (left {count_left}px, right {count_right}px)"
    );
    assert!(
        centroid_right > centroid_left + 10.0,
        "rewriting the vertices did not move the cube on screen: \
         left centroid {centroid_left:.1}, right {centroid_right:.1}"
    );
    assert!(
        (centroid_again - centroid_left).abs() < 3.0,
        "the second rewrite did not move the cube back: \
         first {centroid_left:.1}, again {centroid_again:.1}"
    );

    // The CPU mirror tracks the last upload, and the allocation is the
    // headroom the recipe asked for (updates past capacity are clipped,
    // never a realloc — see mesh.rs `update_vertices`).
    let mesh = &engine.renderer.meshes[mesh_id as usize];
    assert_eq!(mesh.vertex_capacity(), 24);
    assert_eq!(mesh.cpu_positions.len(), 24);
    assert!(
        mesh.cpu_positions
            .iter()
            .all(|p| (-39.0..=-11.0).contains(&p[1])),
        "cpu mirror does not match the last upload: {:?}",
        &mesh.cpu_positions[..3]
    );
}
