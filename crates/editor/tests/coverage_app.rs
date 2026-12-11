//! Coverage for the editor's application surface: the argument parser, the
//! app lifecycle (tick, render, readback, upload, profiler), selection
//! validation, the undo/redo hooks, scene new/open/save, the resize hook, the
//! wgpu 30 screen descriptor, the winit→egui event conversion, the key map and
//! both frame drivers.
//!
//! These are the library entry points `main.rs` calls; driving them here covers
//! the same lines the windowed and offscreen loops cover, without needing a
//! live window.

use editor::app::{self, Args, EditorApp};
use rusty::Engine;

const W: u32 = 320;
const H: u32 = 240;

/// An offscreen app with a seeded scene, ready to be driven.
/// Construction is serialised across the whole test binary. Each app opens a
/// wgpu 31 engine device and a wgpu 30 UI device, and the harness runs tests on
/// several threads; simultaneous device creations segfaulted under lavapipe, the
/// software Vulkan implementation the CI runner falls back to. The lock changes
/// when the devices are built, never what the tests assert.
fn app_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn app() -> EditorApp {
    let _guard = app_lock();
    let engine = Engine::new(None, None, W, H, 1.0 / 60.0, 1);
    let mut a = EditorApp::new(engine, (W, H), true, None);
    seed(&mut a);
    a
}

/// The scene the seeded app starts with: Root → Cube, Light.
fn seed(a: &mut EditorApp) {
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    let cube = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Cube",
        Some(root),
    );
    editor::scene_ops::set_position(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        cube,
        rusty::math::Vec3::new(2.0, 0.0, 0.0),
    );
    a.select(Some(cube));
    a.undo.clear();
    a.dirty = false;
}

// ---------------------------------------------------------------------------
// Args
// ---------------------------------------------------------------------------

#[test]
fn args_parse_every_flag() {
    let args = Args::parse_from(
        [
            "--offscreen",
            "--frames",
            "7",
            "--screenshot",
            "/tmp/x.bmp",
            "--scene",
            "/tmp/x.ron",
            "--width",
            "800",
            "--height",
            "600",
        ]
        .iter()
        .map(std::string::ToString::to_string),
    );
    assert!(args.offscreen);
    assert_eq!(args.frames, 7);
    assert_eq!(args.screenshot.as_deref(), Some("/tmp/x.bmp"));
    assert_eq!(args.scene.as_deref(), Some("/tmp/x.ron"));
    assert_eq!(args.width, 800);
    assert_eq!(args.height, 600);
}

#[test]
fn args_fall_back_to_defaults_when_everything_is_absent_or_malformed() {
    let args = Args::parse_from(
        [
            "--frames",
            "not-a-number",
            "--width",
            "0",
            "--height",
            "-5",
            "--unknown",
        ]
        .iter()
        .map(std::string::ToString::to_string),
    );
    assert!(!args.offscreen);
    assert_eq!(args.frames, 1, "a malformed frame count falls back to 1");
    assert_eq!(args.width, 1, "a zero width clamps to one pixel");
    assert_eq!(
        args.height,
        app::DEFAULT_HEIGHT,
        "a negative height fails to parse and falls back to the default"
    );
    assert!(args.screenshot.is_none());
    assert!(args.scene.is_none());
}

#[test]
fn args_ignore_a_flag_with_no_value_after_it() {
    let args = Args::parse_from(
        ["--frames", "--screenshot", "--scene", "--width", "--height"]
            .iter()
            .map(std::string::ToString::to_string),
    );
    // Each flag consumes the next token as its value, so half the flag names
    // are eaten as values and never matched: `--screenshot` becomes the frame
    // count, `--width` becomes the scene path, and the two numeric flags fall
    // back to their defaults.
    assert_eq!(args.frames, 1, "--screenshot is not a number");
    assert!(
        args.screenshot.is_none(),
        "--screenshot was eaten as a value"
    );
    assert_eq!(args.scene.as_deref(), Some("--width"));
    assert_eq!(args.width, app::DEFAULT_WIDTH, "--height is not a number");
    assert_eq!(args.height, app::DEFAULT_HEIGHT, "--height had no value");
}

// ---------------------------------------------------------------------------
// Lifecycle: tick, render, readback, upload, profiler
// ---------------------------------------------------------------------------

#[test]
fn tick_honours_play_pause_and_the_time_scale() {
    let mut a = app();
    a.viewport.playing = false;
    a.viewport.time_scale = 3.0;
    a.tick();
    assert_eq!(
        a.engine.clock.time.time_scale, 0.0,
        "a paused viewport freezes the clock"
    );

    a.viewport.playing = true;
    a.tick();
    assert_eq!(
        a.engine.clock.time.time_scale, 3.0,
        "a playing viewport runs at the time scale"
    );
}

#[test]
fn render_readback_upload_and_profiler_produce_real_frames() {
    let mut a = app();
    a.render_scene();
    let rgba = a.readback_scene();
    assert_eq!(
        rgba.len(),
        (W as usize) * (H as usize) * 4,
        "the readback is one RGBA8 pixel per viewport pixel"
    );

    a.upload_viewport();
    assert!(
        a.viewport_tex.is_some(),
        "the readback became an egui texture"
    );

    let before = a.profiler.len();
    a.record_profiler_frame();
    assert_eq!(a.profiler.len(), before + 1, "a frame was recorded");
    assert_eq!(a.frame_count, 1, "the frame counter advanced");
}

#[test]
fn a_full_offscreen_frame_runs_every_stage() {
    let mut a = app();
    let mut dock = editor::app::tab::build_dock_state();
    a.tick();
    a.render_scene();
    a.upload_viewport();
    a.record_profiler_frame();
    app::run_windowed_frame(&mut a, &mut dock, 1.0, &mut Vec::new(), W, H);
    assert!(a.frame_count >= 1);
}

#[test]
fn run_windowed_frame_returns_early_on_a_zero_sized_target() {
    let mut a = app();
    let mut dock = editor::app::tab::build_dock_state();
    let frames = a.frame_count;
    app::run_windowed_frame(&mut a, &mut dock, 1.0, &mut Vec::new(), 0, H);
    app::run_windowed_frame(&mut a, &mut dock, 1.0, &mut Vec::new(), W, 0);
    assert_eq!(a.frame_count, frames, "a zero-sized frame does nothing");
}

#[test]
fn run_windowed_frame_feeds_collected_winit_events_into_egui() {
    let mut a = app();
    let mut dock = editor::app::tab::build_dock_state();
    let mut events = Vec::new();
    events.push(winit::event::Event::WindowEvent {
        window_id: winit::window::WindowId::dummy(),
        event: winit::event::WindowEvent::CursorMoved {
            device_id: winit::event::DeviceId::dummy(),
            position: winit::dpi::PhysicalPosition { x: 64.0, y: 32.0 },
        },
    });
    events.push(winit::event::Event::WindowEvent {
        window_id: winit::window::WindowId::dummy(),
        event: winit::event::WindowEvent::MouseInput {
            device_id: winit::event::DeviceId::dummy(),
            state: winit::event::ElementState::Pressed,
            button: winit::event::MouseButton::Left,
        },
    });
    // An event that converts to nothing must be skipped without panicking.
    events.push(winit::event::Event::WindowEvent {
        window_id: winit::window::WindowId::dummy(),
        event: winit::event::WindowEvent::HoveredFileCancelled,
    });
    app::run_windowed_frame(&mut a, &mut dock, 2.0, &mut events, W, H);
}

#[test]
fn render_egui_paints_a_frame_into_an_offscreen_target() {
    let mut a = app();
    // The offscreen app already owns a wgpu 30 render target; render into it
    // rather than building a second one.
    let view = a.screen_view.clone().expect("the offscreen target exists");

    let ctx = a.ctx.clone();
    let output = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(W as f32, H as f32),
            )),
            ..Default::default()
        },
        |ui| {
            ui.label("render target");
        },
    );
    app::render_egui(&mut a, output, &view, (W, H), 1.0, [0.0, 0.0, 0.0, 1.0]);
    // The frame was submitted; reading the target back is not the point here.
    let _ = a
        .ui_device
        .poll(egui_wgpu::wgpu::PollType::wait_indefinitely());
}

// ---------------------------------------------------------------------------
// Selection, undo/redo, scene files
// ---------------------------------------------------------------------------

#[test]
fn select_inspector_selection_and_selected_center_agree() {
    let mut a = app();
    let root = a.engine.scene.nodes()[0];
    let cube = a.engine.scene.nodes()[1];

    a.select(Some(cube));
    assert_eq!(a.inspector_selection(), Some(cube));
    let centre = a.selected_center();
    assert_eq!(centre.x, 2.0, "the centre is the cube's world position");

    a.select(None);
    assert_eq!(
        a.selected_center(),
        rusty::math::Vec3::ZERO,
        "no selection centres on the origin"
    );

    // A selection naming a despawned node still reports the origin.
    a.select(Some(root));
    a.engine.scene.despawn(root);
    assert_eq!(
        a.selected_center(),
        rusty::math::Vec3::ZERO,
        "a stale selection centres on the origin"
    );
}

#[test]
fn validate_selection_clears_a_dangling_selection_and_keeps_a_live_one() {
    let mut a = app();
    let root = a.engine.scene.nodes()[0];
    a.select(Some(root));
    a.validate_selection();
    assert_eq!(a.selected, Some(root), "a live selection survives");

    a.engine.scene.despawn(root);
    a.validate_selection();
    assert_eq!(a.selected, None, "a dangling selection is cleared");

    a.select(None);
    a.validate_selection();
    assert_eq!(a.selected, None, "no selection is a no-op");
}

#[test]
fn undo_and_redo_mark_the_scene_dirty() {
    let mut a = app();
    let root = a.engine.scene.nodes()[0];
    let before = a.engine.scene.nodes().len();

    a.undo();
    assert!(a.dirty, "undo marks the scene dirty");
    a.redo();
    assert!(a.dirty, "redo marks the scene dirty");

    // A command pushed through the stack is undone and restored.
    editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Added",
        Some(root),
    );
    assert_eq!(a.engine.scene.nodes().len(), before + 1);
    a.undo();
    assert_eq!(
        a.engine.scene.nodes().len(),
        before,
        "undo removed the added node"
    );
    a.redo();
    assert_eq!(a.engine.scene.nodes().len(), before + 1);
}

#[test]
fn new_scene_clears_everything() {
    let mut a = app();
    a.dirty = true;
    a.scene_path = Some("/tmp/nowhere.ron".to_string());
    a.new_scene();
    assert!(a.engine.scene.nodes().is_empty(), "the scene is empty");
    assert_eq!(a.selected, None, "the selection is cleared");
    assert_eq!(a.scene_path, None, "the scene path is cleared");
    assert!(!a.dirty, "the dirty flag is cleared");
}

#[test]
fn save_scene_reports_a_missing_path_and_writes_when_given_one() {
    let mut a = app();
    let err = a.save_scene(None).expect_err("no path is an error");
    assert!(err.contains("no scene path"), "the error names the cause");

    let path = std::env::temp_dir().join("editor_app_save.ron");
    let text = path.to_str().unwrap().to_string();
    a.save_scene(Some(&text)).expect("saved");
    assert_eq!(a.scene_path.as_deref(), Some(text.as_str()));
    assert!(!a.dirty, "saving clears the dirty flag");
    assert!(path.exists(), "the file was written");

    // With a scene path set, saving without an explicit path uses it.
    a.dirty = true;
    a.save_scene(None).expect("saved to the current path");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn open_scene_loads_a_saved_scene_and_reports_a_missing_file() {
    let mut a = app();
    let path = std::env::temp_dir().join("editor_app_open.ron");
    let text = path.to_str().unwrap().to_string();
    a.save_scene(Some(&text)).expect("saved");

    let err = a
        .open_scene("/tmp/definitely-not-here.ron")
        .expect_err("missing");
    assert!(!err.is_empty(), "the error explains the failure");

    a.open_scene(&text).expect("opened");
    assert_eq!(a.scene_path.as_deref(), Some(text.as_str()));
    assert!(!a.dirty, "opening clears the dirty flag");
    let _ = std::fs::remove_file(&path);
}

// ---------------------------------------------------------------------------
// Resize, screen descriptor, event and key conversion
// ---------------------------------------------------------------------------

#[test]
fn resize_ui_rebuilds_the_scene_target_and_clamps_to_one_pixel() {
    let mut a = app();
    app::resize_ui(&mut a, 640, 480);
    assert_eq!(a.viewport_size, (640, 480));
    assert_eq!(a.scene_view.texture().width(), 640);

    app::resize_ui(&mut a, 0, 0);
    assert_eq!(a.viewport_size, (1, 1), "a zero size clamps to one pixel");
}

#[test]
fn wgpu30_screen_descriptor_carries_the_size_and_scale() {
    let d = app::wgpu30_screen_descriptor((800, 600), 2.0);
    assert_eq!(d.size_in_pixels, [800, 600]);
    assert_eq!(d.pixels_per_point, 2.0);
}

#[test]
fn winit_to_egui_converts_every_event_it_cares_about() {
    let scale = 2.0;
    let id = winit::window::WindowId::dummy();
    let dev = winit::event::DeviceId::dummy();
    let mut last_pos = egui::pos2(0.0, 0.0);

    let moved = winit::event::WindowEvent::CursorMoved {
        device_id: dev,
        position: winit::dpi::PhysicalPosition { x: 100.0, y: 50.0 },
    };
    match app::winit_to_egui(&moved, scale, &mut last_pos) {
        Some(egui::Event::PointerMoved(p)) => {
            assert_eq!(p, egui::pos2(50.0, 25.0), "positions are divided by scale");
        }
        other => panic!("CursorMoved did not convert: {other:?}"),
    }
    // The move is remembered for the clicks below.
    assert_eq!(last_pos, egui::pos2(50.0, 25.0));

    let line = winit::event::WindowEvent::MouseWheel {
        device_id: dev,
        delta: winit::event::MouseScrollDelta::LineDelta(0.0, -1.5),
        phase: winit::event::TouchPhase::Moved,
    };
    match app::winit_to_egui(&line, scale, &mut last_pos) {
        Some(egui::Event::MouseWheel { delta, .. }) => {
            assert_eq!(delta, egui::vec2(0.0, -1.5));
        }
        other => panic!("a line wheel did not convert: {other:?}"),
    }

    let pixel = winit::event::WindowEvent::MouseWheel {
        device_id: dev,
        delta: winit::event::MouseScrollDelta::PixelDelta(winit::dpi::PhysicalPosition::new(
            0.0, 20.0,
        )),
        phase: winit::event::TouchPhase::Moved,
    };
    match app::winit_to_egui(&pixel, scale, &mut last_pos) {
        Some(egui::Event::MouseWheel { delta, .. }) => {
            assert_eq!(
                delta,
                egui::vec2(0.0, 10.0),
                "pixel deltas are divided by scale"
            );
        }
        other => panic!("a pixel wheel did not convert: {other:?}"),
    }

    for (button, expected) in [
        (
            winit::event::MouseButton::Left,
            egui::PointerButton::Primary,
        ),
        (
            winit::event::MouseButton::Right,
            egui::PointerButton::Secondary,
        ),
        (
            winit::event::MouseButton::Middle,
            egui::PointerButton::Middle,
        ),
        (
            winit::event::MouseButton::Other(7),
            egui::PointerButton::Extra1,
        ),
    ] {
        let input = winit::event::WindowEvent::MouseInput {
            device_id: dev,
            state: winit::event::ElementState::Pressed,
            button,
        };
        match app::winit_to_egui(&input, scale, &mut last_pos) {
            Some(egui::Event::PointerButton {
                button: b,
                pressed,
                pos,
                ..
            }) => {
                assert_eq!(b, expected);
                assert!(pressed);
                // Regression: winit carries no position on MouseInput, and
                // egui hit-tests with this pos verbatim. Reporting (0,0)
                // teleported every windowed click to the top-left corner.
                assert_eq!(
                    pos, last_pos,
                    "the click must carry the last cursor position, not (0,0)"
                );
            }
            other => panic!("{button:?} did not convert: {other:?}"),
        }
    }

    let released = winit::event::WindowEvent::MouseInput {
        device_id: dev,
        state: winit::event::ElementState::Released,
        button: winit::event::MouseButton::Left,
    };
    match app::winit_to_egui(&released, scale, &mut last_pos) {
        Some(egui::Event::PointerButton { pressed, pos, .. }) => {
            assert!(!pressed);
            assert_eq!(pos, last_pos);
        }
        other => panic!("a release did not convert: {other:?}"),
    }

    let focused = winit::event::WindowEvent::Focused(true);
    match app::winit_to_egui(&focused, scale, &mut last_pos) {
        Some(egui::Event::WindowFocused(true)) => {}
        other => panic!("Focused did not convert: {other:?}"),
    }

    // An event the converter does not care about yields nothing.
    let other = winit::event::WindowEvent::HoveredFileCancelled;
    assert!(app::winit_to_egui(&other, scale, &mut last_pos).is_none());
    let _ = id;
}

#[test]
fn egui_key_maps_every_named_and_character_key_it_cares_about() {
    use winit::keyboard::{Key as WinitKey, NamedKey};

    let named = [
        (NamedKey::Space, egui::Key::Space),
        (NamedKey::Enter, egui::Key::Enter),
        (NamedKey::Tab, egui::Key::Tab),
        (NamedKey::Escape, egui::Key::Escape),
        (NamedKey::Backspace, egui::Key::Backspace),
        (NamedKey::ArrowUp, egui::Key::ArrowUp),
        (NamedKey::ArrowDown, egui::Key::ArrowDown),
        (NamedKey::ArrowLeft, egui::Key::ArrowLeft),
        (NamedKey::ArrowRight, egui::Key::ArrowRight),
        (NamedKey::Shift, egui::Key::ShiftLeft),
        (NamedKey::Control, egui::Key::ControlLeft),
        (NamedKey::Alt, egui::Key::AltLeft),
    ];
    for (from, to) in named {
        assert_eq!(
            app::egui_key(&WinitKey::Named(from)),
            Some(to),
            "{from:?} did not map"
        );
    }

    for c in b"AZ" {
        let ch = (*c as char).to_string();
        let expected = match ch.as_str() {
            "A" => Some(egui::Key::A),
            "Z" => Some(egui::Key::Z),
            _ => None,
        };
        assert_eq!(app::egui_key(&WinitKey::Character(ch.into())), expected);
    }

    // Every letter the map covers, plus one it does not.
    for letter in "ABCDEFGHIJKLMNPQRSTUVWXYZ".chars() {
        assert!(
            app::egui_key(&WinitKey::Character(letter.to_string().into())).is_some(),
            "{letter} did not map"
        );
    }
    assert!(app::egui_key(&WinitKey::Character("1".to_string().into())).is_none());
    assert!(app::egui_key(&WinitKey::Named(NamedKey::F13)).is_none());
}

// winit's `KeyEvent` carries a crate-private `platform_specific` field, so a
// `WindowEvent::KeyboardInput` cannot be built outside the winit crate. The
// keyboard arm of `winit_to_egui` is therefore covered by the `egui_key` map
// above and by the conversion arms asserted in `coverage_ui.rs`; the arm itself
// is exercised only by a real window.
// ---------------------------------------------------------------------------
// The windowed event seam
// ---------------------------------------------------------------------------

#[test]
fn windowed_event_closes_on_close_requested() {
    let mut a = app();
    let mut events = Vec::new();
    let exit = app::windowed_event(
        &mut a,
        winit::window::WindowId::dummy(),
        winit::event::WindowEvent::CloseRequested,
        &mut events,
    );
    assert!(exit, "CloseRequested exits the loop");
    assert_eq!(events.len(), 1, "the event was queued for egui");
}

#[test]
fn windowed_event_resizes_and_clamps_a_zero_sized_window() {
    let mut a = app();
    let mut events = Vec::new();
    let size = winit::event::WindowEvent::Resized(winit::dpi::PhysicalSize::new(640, 480));
    let exit = app::windowed_event(&mut a, winit::window::WindowId::dummy(), size, &mut events);
    assert!(!exit, "a resize does not exit");
    assert_eq!(
        a.viewport_size,
        (640, 480),
        "the viewport followed the window"
    );
    assert_eq!(events.len(), 1);

    let zero = winit::event::WindowEvent::Resized(winit::dpi::PhysicalSize::new(0, 0));
    app::windowed_event(&mut a, winit::window::WindowId::dummy(), zero, &mut events);
    assert_eq!(
        a.viewport_size,
        (1, 1),
        "a zero-sized window clamps to one pixel"
    );
}

#[test]
fn windowed_event_forwards_every_other_event_to_the_engine() {
    let mut a = app();
    let mut events = Vec::new();
    for event in [
        winit::event::WindowEvent::Focused(true),
        winit::event::WindowEvent::Occluded(false),
        winit::event::WindowEvent::CursorMoved {
            device_id: winit::event::DeviceId::dummy(),
            position: winit::dpi::PhysicalPosition::new(10.0, 10.0),
        },
        winit::event::WindowEvent::MouseWheel {
            device_id: winit::event::DeviceId::dummy(),
            delta: winit::event::MouseScrollDelta::LineDelta(0.0, 1.0),
            phase: winit::event::TouchPhase::Moved,
        },
    ] {
        let exit =
            app::windowed_event(&mut a, winit::window::WindowId::dummy(), event, &mut events);
        assert!(!exit, "only CloseRequested exits");
    }
    assert_eq!(events.len(), 4, "every event was queued for egui");
}
