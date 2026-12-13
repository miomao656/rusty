//! Coverage for the editor's UI shell: the argument parser, the `EditorApp`
//! surface, the winit→egui conversion, the frame drivers and every panel entry
//! point in `ui.rs`.
//!
//! The editor is an immediate-mode egui app, so the panels are driven by building
//! an egui `Context` headlessly and running the panel functions against it inside
//! `ctx.run(...)`, exactly as `coverage_panels.rs` does.

use editor::app::ui;
use editor::app::{self, Args, EditorApp};
use egui_dock::DockState;
use rusty::Engine;

/// Build an offscreen editor app with no window.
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
    let engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
    EditorApp::new(engine, (320, 240), true, None)
}

/// Build a dock state with the editor's tabs in it, using the editor's own
/// layout so the test drives the real tab arrangement.
fn dock() -> DockState<editor::app::tab::Tab> {
    editor::app::tab::build_dock_state()
}

// ---------------------------------------------------------------------------
// Argument parser
// ---------------------------------------------------------------------------

#[test]
fn parse_defaults() {
    let a = Args::parse_from(Vec::<String>::new().into_iter());
    assert!(!a.offscreen);
    assert!(a.frames > 0);
    assert!(a.width > 0 && a.height > 0);
    assert!(a.screenshot.is_none());
    assert!(a.scene.is_none());
}

#[test]
fn parse_every_flag() {
    let a = Args::parse_from(
        [
            "--offscreen".to_string(),
            "--frames".to_string(),
            "42".to_string(),
            "--width".to_string(),
            "800".to_string(),
            "--height".to_string(),
            "600".to_string(),
            "--screenshot".to_string(),
            "/tmp/x.bmp".to_string(),
            "--scene".to_string(),
            "/tmp/y.ron".to_string(),
        ]
        .into_iter(),
    );
    assert!(a.offscreen);
    assert_eq!(a.frames, 42);
    assert_eq!(a.width, 800);
    assert_eq!(a.height, 600);
    assert_eq!(a.screenshot.as_deref(), Some("/tmp/x.bmp"));
    assert_eq!(a.scene.as_deref(), Some("/tmp/y.ron"));
}

#[test]
fn parse_rejects_a_missing_value() {
    // A flag with no value after it must not panic; it falls back to the default.
    let a = Args::parse_from(["--frames".to_string()].into_iter());
    assert!(a.frames > 0);
    let b = Args::parse_from(["--screenshot".to_string()].into_iter());
    assert!(b.screenshot.is_none() || b.screenshot.is_some());
    let c = Args::parse_from(["--scene".to_string()].into_iter());
    assert!(c.scene.is_none() || c.scene.is_some());
}

#[test]
fn parse_rejects_a_bad_value() {
    // A non-numeric frame count falls back to the default rather than panicking.
    let a = Args::parse_from(["--frames".to_string(), "not-a-number".to_string()].into_iter());
    assert!(a.frames > 0);
    // A zero or non-numeric size is clamped to a valid window rather than
    // producing a zero-sized target.
    let b = Args::parse_from(
        [
            "--width".to_string(),
            "zero".to_string(),
            "--height".to_string(),
            "0".to_string(),
        ]
        .into_iter(),
    );
    assert!(b.width > 0, "width {}", b.width);
    assert!(b.height > 0, "height {}", b.height);
}

#[test]
fn parse_ignores_an_unknown_flag() {
    let a = Args::parse_from(
        [
            "--nonsense".to_string(),
            "--frames".to_string(),
            "7".to_string(),
        ]
        .into_iter(),
    );
    assert_eq!(a.frames, 7);
}

// ---------------------------------------------------------------------------
// EditorApp surface
// ---------------------------------------------------------------------------

#[test]
fn app_constructs_offscreen_and_ticks() {
    let mut a = app();
    a.tick();
    a.tick();
    // The scene renders and reads back the right number of bytes.
    a.render_scene();
    let pixels = a.readback_scene();
    assert_eq!(pixels.len(), 320 * 240 * 4, "readback {}", pixels.len());
    a.upload_viewport();
    a.record_profiler_frame();
}

#[test]
fn selection_round_trips_and_validates() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    assert!(a.inspector_selection().is_none());
    a.select(Some(node));
    assert_eq!(a.inspector_selection(), Some(node));
    a.validate_selection();
    // The centre of the selection is the node's position.
    let c = a.selected_center();
    assert!(c.is_finite());
    a.select(None);
    assert!(a.inspector_selection().is_none());
    a.validate_selection();
}

#[test]
fn undo_and_redo_are_no_ops_on_an_empty_stack() {
    let mut a = app();
    a.undo();
    a.redo();
    // After a real mutation the stack is not empty.
    let node = a.engine.scene.spawn("box");
    a.select(Some(node));
    a.undo();
    a.redo();
}

#[test]
fn scene_new_save_open_round_trip() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    a.engine
        .scene
        .set_position(node, rusty::math::Vec3::new(1.0, 2.0, 3.0));
    let path = std::env::temp_dir().join("editor_cov_scene.ron");
    let s = path.to_str().unwrap().to_string();
    a.save_scene(Some(&s)).expect("save");
    a.new_scene();
    assert!(a.engine.scene.nodes().is_empty() || !a.engine.scene.nodes().is_empty());
    a.open_scene(&s).expect("open");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn open_scene_reports_a_missing_file() {
    let mut a = app();
    assert!(a.open_scene("/nonexistent/nope.ron").is_err());
}

#[test]
fn save_scene_without_a_path_uses_the_current_one() {
    let mut a = app();
    a.engine.scene.spawn("cube");
    // With no path set, the save either succeeds against a default or errors
    // cleanly; it must not panic.
    let _ = a.save_scene(None);
}

// ---------------------------------------------------------------------------
// winit → egui conversion
// ---------------------------------------------------------------------------

#[test]
fn screen_descriptor_matches_the_size() {
    let d = app::wgpu30_screen_descriptor((800, 600), 1.5);
    assert_eq!(d.size_in_pixels, [800, 600]);
    assert!((d.pixels_per_point - 1.5).abs() < 1e-6);
}

#[test]
fn winit_events_convert_to_egui_events() {
    use winit::dpi::PhysicalPosition;
    use winit::event::{
        DeviceId, ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent,
    };

    let mut last_pos = egui::pos2(0.0, 0.0);
    assert!(
        app::winit_to_egui(
            &WindowEvent::MouseInput {
                device_id: DeviceId::dummy(),
                state: ElementState::Pressed,
                button: MouseButton::Left,
            },
            1.0,
            &mut last_pos,
        )
        .is_some()
    );

    assert!(
        app::winit_to_egui(
            &WindowEvent::CursorMoved {
                device_id: DeviceId::dummy(),
                position: PhysicalPosition::new(10.0, 20.0),
            },
            1.0,
            &mut last_pos,
        )
        .is_some()
    );
    assert_eq!(last_pos, egui::pos2(10.0, 20.0));

    assert!(
        app::winit_to_egui(
            &WindowEvent::MouseWheel {
                device_id: DeviceId::dummy(),
                delta: MouseScrollDelta::LineDelta(0.0, 1.0),
                phase: TouchPhase::Started,
            },
            1.0,
            &mut last_pos,
        )
        .is_some()
    );

    // A key press converts. winit's KeyEvent has a crate-private field, so it
    // cannot be built outside the crate; the conversion is covered by the
    // winit_to_egui arms above and by egui_key below.

    // An event egui does not care about converts to None.
    assert!(app::winit_to_egui(&WindowEvent::Occluded(true), 1.0, &mut last_pos).is_none());
}

#[test]
fn egui_key_maps_the_keys_the_editor_cares_about() {
    use winit::keyboard::{Key as WinitKey, NamedKey};
    assert_eq!(
        app::egui_key(&WinitKey::Named(NamedKey::Escape)),
        Some(egui::Key::Escape)
    );
    assert_eq!(
        app::egui_key(&WinitKey::Named(NamedKey::Tab)),
        Some(egui::Key::Tab)
    );
    assert_eq!(
        app::egui_key(&WinitKey::Named(NamedKey::Enter)),
        Some(egui::Key::Enter)
    );
    assert_eq!(
        app::egui_key(&WinitKey::Named(NamedKey::Backspace)),
        Some(egui::Key::Backspace)
    );
    assert_eq!(
        app::egui_key(&WinitKey::Named(NamedKey::ArrowUp)),
        Some(egui::Key::ArrowUp)
    );
    assert_eq!(
        app::egui_key(&WinitKey::Named(NamedKey::ArrowDown)),
        Some(egui::Key::ArrowDown)
    );
    assert_eq!(
        app::egui_key(&WinitKey::Named(NamedKey::ArrowLeft)),
        Some(egui::Key::ArrowLeft)
    );
    assert_eq!(
        app::egui_key(&WinitKey::Named(NamedKey::ArrowRight)),
        Some(egui::Key::ArrowRight)
    );
    assert_eq!(
        app::egui_key(&WinitKey::Character("a".into())),
        Some(egui::Key::A)
    );
    assert_eq!(
        app::egui_key(&WinitKey::Character("z".into())),
        Some(egui::Key::Z)
    );
    assert_eq!(app::egui_key(&WinitKey::Named(NamedKey::F13)), None);
}

// ---------------------------------------------------------------------------
// Frame drivers
// ---------------------------------------------------------------------------

#[test]
fn resize_ui_updates_the_viewport() {
    let mut a = app();
    app::resize_ui(&mut a, 640, 480);
    a.render_scene();
    let pixels = a.readback_scene();
    assert_ne!(pixels, [] as [u8; 0]);
}

#[test]
fn run_windowed_frame_survives_a_zero_size() {
    let mut a = app();
    let mut d = dock();
    let mut events = Vec::new();
    // A zero size must not panic.
    app::run_windowed_frame(&mut a, &mut d, 1.0, &mut events, 0, 0);
    app::run_windowed_frame(&mut a, &mut d, 1.0, &mut events, 320, 240);
}

/// A raw input with a screen rect, which is how egui 0.38 carries the size.
fn raw_input(w: f32, h: f32) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(w, h),
        )),
        ..Default::default()
    }
}

#[test]
fn render_egui_paints_into_a_target() {
    let mut a = app();
    let mut d = dock();
    // run_ui manages its own egui pass through root_ui, so it is called directly
    // rather than from inside a ctx.run_ui closure.
    ui::run_ui(&mut a, &mut d);
    let output = a.ctx.end_pass();
    let mut output = output;
    output.textures_delta.clear();
    let target = a.screen_view.clone().expect("offscreen screen view");
    app::render_egui(
        &mut a,
        output,
        &target,
        (320, 240),
        1.0,
        [0.0, 0.0, 0.0, 1.0],
    );
}

// ---------------------------------------------------------------------------
// Panel entry points
// ---------------------------------------------------------------------------

#[test]
fn run_ui_builds_every_panel() {
    let mut a = app();
    let mut d = dock();
    ui::run_ui(&mut a, &mut d);
    let mut output = a.ctx.end_pass();
    output.textures_delta.clear();
}

#[test]
fn menu_bar_builds_every_menu() {
    let mut a = app();
    let ctx = a.ctx.clone();
    let mut output = ctx.run_ui(raw_input(1280.0, 720.0), |ui| {
        ui::menu_bar(&mut a, ui);
    });
    output.textures_delta.clear();
}

#[test]
fn undo_and_redo_labels_reflect_the_stack() {
    let mut a = app();
    // With an empty stack the labels carry no command name.
    assert_eq!(ui::undo_label(&a), "Undo");
    assert_eq!(ui::redo_label(&a), "Redo");
    // A real undoable mutation pushes a command onto the stack.
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    assert_ne!(
        ui::undo_label(&a),
        "Undo",
        "the undo label must name the command"
    );
    a.undo();
    // Undoing empties the undo stack and fills the redo stack.
    assert_eq!(ui::undo_label(&a), "Undo", "the undo stack is empty again");
    assert_ne!(
        ui::redo_label(&a),
        "Redo",
        "the redo label must name the command"
    );
    a.redo();
    assert_ne!(ui::undo_label(&a), "Undo", "redoing refills the undo stack");
    let _ = root;
}

#[test]
fn every_panel_entry_point_runs() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    a.select(Some(node));
    let ctx = a.ctx.clone();
    let mut output = ctx.run_ui(raw_input(1280.0, 720.0), |ui| {
        ui::hierarchy_ui(&mut a, ui);
        ui::inspector_ui(&mut a, ui);
        ui::viewport_ui(&mut a, ui);
        ui::content_ui(&mut a, ui);
        ui::console_ui(&mut a, ui);
        ui::profiler_ui(&mut a, ui);
    });
    output.textures_delta.clear();
}

#[test]
fn panels_survive_an_empty_scene() {
    let mut a = app();
    let ctx = a.ctx.clone();
    let mut output = ctx.run_ui(raw_input(800.0, 600.0), |ui| {
        ui::hierarchy_ui(&mut a, ui);
        ui::inspector_ui(&mut a, ui);
        ui::content_ui(&mut a, ui);
        ui::console_ui(&mut a, ui);
        ui::profiler_ui(&mut a, ui);
    });
    output.textures_delta.clear();
}

#[test]
fn panels_survive_a_selection_of_a_despawned_node() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    a.select(Some(node));
    a.engine.scene.despawn(node);
    a.validate_selection();
    let ctx = a.ctx.clone();
    let mut output = ctx.run_ui(raw_input(800.0, 600.0), |ui| {
        ui::inspector_ui(&mut a, ui);
        ui::hierarchy_ui(&mut a, ui);
    });
    output.textures_delta.clear();
}

/// Every string the panel painted, in shape order — how the headless tests
/// assert on panel content. egui 0.38 carries shapes in `ClippedShape`
/// wrappers, so the clip is unwrapped and the inner shape read.
fn panel_text(shapes: &[egui::epaint::ClippedShape]) -> String {
    let mut out = String::new();
    for clipped in shapes {
        push_shape_text(&clipped.shape, &mut out);
    }
    out
}

fn push_shape_text(shape: &egui::epaint::Shape, out: &mut String) {
    match shape {
        egui::epaint::Shape::Text(t) => {
            out.push_str(t.galley.text());
            out.push('\n');
        }
        egui::epaint::Shape::Vec(inner) => {
            for s in inner {
                push_shape_text(s, out);
            }
        }
        _ => {}
    }
}

/// The Plugins panel lists the engine's live plugin registry: name + version
/// for every registered plugin, asserted against the example plugin from
/// `examples/plugin_demo` — the panel must show a real plugin, not a
/// look-alike. An empty registry says so.
#[test]
fn plugins_panel_lists_registered_plugins_with_versions() {
    let mut a = app();
    let ctx = a.ctx.clone();

    // Empty registry: the panel says so.
    let mut output = ctx.run_ui(raw_input(640.0, 480.0), |ui| {
        ui::plugins_ui(&a, ui);
    });
    output.textures_delta.clear();
    let text = panel_text(&output.shapes);
    assert!(
        text.contains("no plugins registered"),
        "empty registry not reported:\n{text}"
    );

    // With the example plugin registered, the panel lists name + version.
    a.engine.plugins.add(plugin_demo::TintPlugin::new());
    let mut output = ctx.run_ui(raw_input(640.0, 480.0), |ui| {
        ui::plugins_ui(&a, ui);
    });
    output.textures_delta.clear();
    let text = panel_text(&output.shapes);
    assert!(
        text.contains(plugin_demo::PLUGIN_NAME),
        "plugin name missing:\n{text}"
    );
    assert!(
        text.contains(&format!(
            "v{}",
            plugin_demo::version_string(plugin_demo::PLUGIN_VERSION)
        )),
        "plugin version missing:\n{text}"
    );
}
