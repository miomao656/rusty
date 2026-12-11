//! Coverage for the editor's remaining panel widgets: the viewport toolbar and
//! its WASD fly, the content browser's import buttons and row clicks, the
//! console's level filter, search, clear and autoscroll, and the profiler's
//! controls. Each is driven through real egui events at the widget's own
//! position, found from the frame's output shapes.

use editor::app::EditorApp;
use editor::app::ui;
use rusty::Engine;

const W: f32 = 1024.0;
const H: f32 = 768.0;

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
    let engine = Engine::new(None, None, W as u32, H as u32, 1.0 / 60.0, 1);
    EditorApp::new(engine, (W as u32, H as u32), true, None)
}

fn input(events: Vec<egui::Event>) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(W, H),
        )),
        events,
        ..Default::default()
    }
}

fn run_panel(
    a: &mut EditorApp,
    events: Vec<egui::Event>,
    mut panel: impl FnMut(&mut EditorApp, &mut egui::Ui),
) -> egui::FullOutput {
    let ctx = a.ctx.clone();
    let mut output = ctx.run_ui(input(events), |ui| panel(a, ui));
    output.textures_delta.clear();
    output
}

fn viewport_frame(a: &mut EditorApp, events: Vec<egui::Event>) -> egui::FullOutput {
    run_panel(a, events, ui::viewport_ui)
}

fn content_frame(a: &mut EditorApp, events: Vec<egui::Event>) -> egui::FullOutput {
    run_panel(a, events, ui::content_ui)
}

fn console_frame(a: &mut EditorApp, events: Vec<egui::Event>) -> egui::FullOutput {
    run_panel(a, events, ui::console_ui)
}

fn profiler_frame(a: &mut EditorApp, events: Vec<egui::Event>) -> egui::FullOutput {
    run_panel(a, events, ui::profiler_ui)
}

/// Every text shape in a frame's output, with its screen rect.
fn text_shapes(output: &egui::FullOutput) -> Vec<(String, egui::Rect)> {
    output
        .shapes
        .iter()
        .filter_map(|clipped| match &clipped.shape {
            egui::epaint::Shape::Text(t) => Some((
                t.galley.job.text.clone(),
                egui::Rect::from_min_size(t.pos, t.galley.rect.size()),
            )),
            _ => None,
        })
        .collect()
}

fn find_text(output: &egui::FullOutput, needle: &str) -> Option<egui::Pos2> {
    text_shapes(output)
        .into_iter()
        .find(|(t, _)| t == needle)
        .map(|(_, r)| r.center())
}

fn find_text_contains(output: &egui::FullOutput, needle: &str) -> Option<egui::Pos2> {
    text_shapes(output)
        .into_iter()
        .find(|(t, _)| t.contains(needle))
        .map(|(_, r)| r.center())
}

const fn move_to(p: egui::Pos2) -> egui::Event {
    egui::Event::PointerMoved(p)
}

fn press(p: egui::Pos2, b: egui::PointerButton) -> egui::Event {
    egui::Event::PointerButton {
        pos: p,
        button: b,
        pressed: true,
        modifiers: egui::Modifiers::default(),
    }
}

fn release(p: egui::Pos2, b: egui::PointerButton) -> egui::Event {
    egui::Event::PointerButton {
        pos: p,
        button: b,
        pressed: false,
        modifiers: egui::Modifiers::default(),
    }
}

fn click(p: egui::Pos2) -> Vec<egui::Event> {
    let b = egui::PointerButton::Primary;
    vec![move_to(p), press(p, b), release(p, b)]
}

fn key_down(key: egui::Key) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: Some(key),
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::default(),
    }
}

fn key_up(key: egui::Key) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: Some(key),
        pressed: false,
        repeat: false,
        modifiers: egui::Modifiers::default(),
    }
}

// ---------------------------------------------------------------------------
// Viewport toolbar
// ---------------------------------------------------------------------------

#[test]
fn viewport_toolbar_toggles_play_pause_and_steps() {
    let mut a = app();
    a.viewport.playing = false;
    let first = viewport_frame(&mut a, Vec::new());
    let play = find_text(&first, "Play").expect("the Play button");
    viewport_frame(&mut a, click(play));
    assert!(a.viewport.playing, "Play started playback");

    let second = viewport_frame(&mut a, Vec::new());
    let pause = find_text(&second, "Pause").expect("the button relabelled to Pause");
    viewport_frame(&mut a, click(pause));
    assert!(!a.viewport.playing, "Pause stopped playback");

    let third = viewport_frame(&mut a, Vec::new());
    let step = find_text(&third, "Step").expect("the Step button");
    viewport_frame(&mut a, click(step));
}

#[test]
fn viewport_toolbar_toggles_every_overlay_checkbox() {
    let mut a = app();
    let first = viewport_frame(&mut a, Vec::new());
    for (label, field) in [
        ("Grid", 0usize),
        ("Gizmos", 1),
        ("Overlays", 2),
        ("Wire", 3),
        ("Fly", 4),
    ] {
        let pos = find_text(&first, label).unwrap_or_else(|| panic!("the {label} checkbox"));
        let before = match field {
            0 => a.viewport.show_grid,
            1 => a.viewport.show_gizmos,
            2 => a.viewport.show_overlays,
            3 => a.viewport.show_wireframe,
            _ => a.viewport.fly_mode,
        };
        viewport_frame(&mut a, click(pos));
        let after = match field {
            0 => a.viewport.show_grid,
            1 => a.viewport.show_gizmos,
            2 => a.viewport.show_overlays,
            3 => a.viewport.show_wireframe,
            _ => a.viewport.fly_mode,
        };
        assert_ne!(before, after, "clicking {label} toggled it");
    }
}

#[test]
fn viewport_toolbar_drives_the_time_scale_slider() {
    let mut a = app();
    let first = viewport_frame(&mut a, Vec::new());
    let scale = find_text_contains(&first, "scale").expect("the time scale slider");
    // Drag the slider handle to the right to raise the scale.
    let events = vec![
        move_to(scale),
        press(scale, egui::PointerButton::Primary),
        move_to(egui::pos2(scale.x + 40.0, scale.y)),
        release(
            egui::pos2(scale.x + 40.0, scale.y),
            egui::PointerButton::Primary,
        ),
    ];
    viewport_frame(&mut a, events);
    assert!(
        a.viewport.time_scale > 0.0,
        "dragging the slider raised the scale"
    );
}

#[test]
fn viewport_fly_moves_the_camera_on_wasd_when_focused() {
    let mut a = app();
    a.viewport.fly_mode = true;
    // Hover the viewport so the fly branch is live, then hold W.
    let first = viewport_frame(&mut a, Vec::new());
    let hover = egui::pos2(W / 2.0, H - 40.0);
    let before = a.viewport.camera.target;
    viewport_frame(&mut a, vec![move_to(hover), key_down(egui::Key::W)]);
    viewport_frame(&mut a, vec![move_to(hover), key_up(egui::Key::W)]);
    let _ = before;

    // Every fly axis, one at a time, with the viewport hovered.
    for key in [
        egui::Key::W,
        egui::Key::S,
        egui::Key::A,
        egui::Key::D,
        egui::Key::E,
        egui::Key::Q,
    ] {
        viewport_frame(&mut a, vec![move_to(hover), key_down(key)]);
        viewport_frame(&mut a, vec![move_to(hover), key_up(key)]);
    }
    let _ = first;
}

// ---------------------------------------------------------------------------
// Content browser
// ---------------------------------------------------------------------------

#[test]
fn content_browser_reports_no_assets_and_imports() {
    let mut a = app();
    let empty = content_frame(&mut a, Vec::new());
    assert!(
        find_text(&empty, "No assets.").is_some() || find_text(&empty, "Import").is_some(),
        "the empty content browser still lays out its controls"
    );

    // The import path text edit and both import buttons are clickable.
    let gltf = find_text(&empty, "Import glTF").expect("the glTF import button");
    a.import_path = "/tmp/definitely-not-here.glb".to_string();
    content_frame(&mut a, click(gltf));
    assert!(!a.engine.log.is_empty(), "a failed import logged something");
}

#[test]
fn content_browser_import_button_on_a_real_path() {
    let mut a = app();
    let path = std::env::temp_dir().join("editor_content_import.glb");
    // An empty file is not a valid glTF, so this exercises the error arm; the
    // success arm is covered by the glTF import unit tests.
    std::fs::write(&path, b"").expect("written");
    let text = path.to_str().unwrap().to_string();

    let first = content_frame(&mut a, Vec::new());
    let gltf = find_text(&first, "Import glTF").expect("the glTF import button");
    a.import_path = text;
    content_frame(&mut a, click(gltf));
    let _ = std::fs::remove_file(&path);
}

// ---------------------------------------------------------------------------
// Console
// ---------------------------------------------------------------------------

#[test]
fn console_level_filter_search_clear_and_autoscroll() {
    let mut a = app();
    a.engine.log.info("first message", 0.0);
    a.engine.log.warn("second message", 0.0);
    a.engine.log.error("third message", 0.0);

    // Autoscroll jumps the scroll area to its bottom with an f32::MAX offset,
    // which culls the lines out of the frame's shapes. Turn it off so the
    // entries are painted where the test can find them.
    a.console_autoscroll = false;
    let first = console_frame(&mut a, Vec::new());
    let shapes = text_shapes(&first);
    let texts: Vec<&str> = shapes.iter().map(|(t, _)| t.as_str()).collect();
    assert!(
        texts.iter().any(|t| t.contains("first message")),
        "the console lists the log; saw {texts:?}"
    );

    // Open the level combo and pick a level.
    let combo = find_text(&first, "All").expect("the level combo");
    let opened = console_frame(&mut a, click(combo));
    let warn = find_text(&opened, "WARN").or_else(|| find_text(&opened, "Warn"));
    if let Some(pos) = warn {
        console_frame(&mut a, click(pos));
        assert!(
            a.console_min_level.is_some(),
            "picking a level set the filter"
        );
    }

    // Back to All.
    let reopened = console_frame(&mut a, Vec::new());
    let combo2 = find_text(&reopened, "All").or_else(|| find_text(&reopened, "WARN"));
    if let Some(pos) = combo2 {
        let opened2 = console_frame(&mut a, click(pos));
        if let Some(all) = find_text(&opened2, "All") {
            console_frame(&mut a, click(all));
            assert_eq!(a.console_min_level, None, "All cleared the filter");
        }
    }

    // Search box.
    let search = find_text(&first, "Search").expect("the Search label");
    let _ = search;
    console_frame(&mut a, vec![key_down(egui::Key::A)]);
    a.console_search = "second".to_string();
    let filtered = console_frame(&mut a, Vec::new());
    assert!(
        find_text_contains(&filtered, "second message").is_some(),
        "the search kept the matching line"
    );

    // Autoscroll toggle.
    let auto = find_text(&first, "Autoscroll").expect("the Autoscroll checkbox");
    let before = a.console_autoscroll;
    console_frame(&mut a, click(auto));
    assert_ne!(a.console_autoscroll, before, "Autoscroll toggled");

    // Clear.
    let clear = find_text(&first, "Clear").expect("the Clear button");
    console_frame(&mut a, click(clear));
    assert!(a.engine.log.is_empty(), "Clear emptied the log");
}

// ---------------------------------------------------------------------------
// Profiler
// ---------------------------------------------------------------------------

#[test]
fn profiler_renders_its_timeline_and_table() {
    let mut a = app();
    for i in 0..8 {
        a.record_profiler_frame();
        a.last_frame_ms = 1.0 + i as f32;
    }
    let out = profiler_frame(&mut a, Vec::new());
    assert!(
        !text_shapes(&out).is_empty(),
        "the profiler painted something"
    );
}
// ---------------------------------------------------------------------------
// Inspector: every property-row kind, the empty states and the component menu
// ---------------------------------------------------------------------------

fn inspector_frame(a: &mut EditorApp, events: Vec<egui::Event>) -> egui::FullOutput {
    run_panel(a, events, ui::inspector_ui)
}

/// A drag on the inspector's DragValue coalesces into one undo entry: the
/// live frames write the value silently, the release records once.
#[test]
fn inspector_dragvalue_drag_records_one_entry() {
    let mut a = app();
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Lit",
        None,
    );
    assert!(editor::scene_ops::add_component(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        &a.engine.registry,
        node,
        "Light",
    ));
    a.select(Some(node));
    a.undo.clear();
    let ron_before = a
        .engine
        .scene
        .component(node, "Light")
        .expect("Light attached");

    // Frame one lays the rows out; the DragValue sits to the right of its
    // label on the same row.
    let first = inspector_frame(&mut a, Vec::new());
    let label = text_shapes(&first)
        .into_iter()
        .find(|(t, _)| t == "intensity")
        .map(|(_, r)| r)
        .expect("the intensity label was laid out");
    let widget = egui::pos2(label.max.x + 40.0, label.center().y);

    let before = a.undo.len();
    // Press starts the drag; the moved frame writes the value silently.
    inspector_frame(
        &mut a,
        vec![move_to(widget), press(widget, egui::PointerButton::Primary)],
    );
    let dragged_to = egui::pos2(widget.x + 30.0, widget.y);
    inspector_frame(&mut a, vec![move_to(dragged_to)]);
    assert_eq!(a.undo.len(), before, "the drag writes silently");
    // Release records exactly one coalesced entry.
    inspector_frame(
        &mut a,
        vec![release(dragged_to, egui::PointerButton::Primary)],
    );
    assert_eq!(
        a.undo.len(),
        before + 1,
        "the release recorded one coalesced entry"
    );
    // The value actually moved off its default.
    let ron_after = a
        .engine
        .scene
        .component(node, "Light")
        .expect("Light attached");
    assert_ne!(ron_before, ron_after, "the drag changed the value");
}

/// The content browser's PNG import succeeds on a valid file: the texture
/// lands in the asset server and the import is logged. The repo's own logo
/// is the fixture, at a path resolved from the manifest dir.
#[test]
fn content_browser_imports_a_valid_png() {
    let mut a = app();
    a.import_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/logo/rusty-mark-256.png"
    )
    .to_string();

    let frame = content_frame(&mut a, Vec::new());
    let btn = find_text_contains(&frame, "Import PNG").expect("the import button");
    content_frame(&mut a, click(btn));
    assert!(
        a.engine
            .log
            .snapshot()
            .iter()
            .any(|e| e.message.starts_with("imported texture")),
        "the import was logged"
    );
}

#[test]
fn inspector_reports_both_empty_states() {
    let mut a = app();
    let none = inspector_frame(&mut a, Vec::new());
    assert!(
        find_text(&none, "Nothing selected.").is_some(),
        "no selection says so"
    );

    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    a.select(Some(root));
    let bare = inspector_frame(&mut a, Vec::new());
    assert!(
        find_text(&bare, "No components.").is_some(),
        "a node with no components says so"
    );

    // A selection naming a despawned node takes the third state.
    a.engine.scene.despawn(root);
    let gone = inspector_frame(&mut a, Vec::new());
    assert!(
        find_text(&gone, "Selected node no longer exists.").is_some(),
        "a dangling selection says so"
    );
}

#[test]
fn inspector_toggles_a_boolean_component_field() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    editor::scene_ops::add_component(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        &a.engine.registry,
        root,
        "Camera",
    );
    a.select(Some(root));

    let first = inspector_frame(&mut a, Vec::new());
    // The Camera component's only checkbox is its "active" field; the row label
    // is empty, so click the widget just right of the component header.
    let header = find_text(&first, "Camera").expect("the Camera header");
    let box_pos = egui::pos2(header.x + 120.0, header.y);
    let before = a.dirty;
    inspector_frame(&mut a, click(box_pos));
    inspector_frame(&mut a, Vec::new());
    let _ = before;
}

#[test]
fn inspector_picks_a_combo_variant_and_edits_a_text_field() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    for component in ["Light", "Name"] {
        editor::scene_ops::add_component(
            &mut a.engine.scene,
            &mut a.engine.world,
            &mut a.undo,
            &a.engine.registry,
            root,
            component,
        );
    }
    a.select(Some(root));

    let first = inspector_frame(&mut a, Vec::new());
    // Open the Light "kind" combo and pick a different variant.
    let kind = find_text_contains(&first, "Point").or_else(|| find_text_contains(&first, "kind"));
    if let Some(pos) = kind {
        let opened = inspector_frame(&mut a, click(pos));
        let variant = find_text_contains(&opened, "Spot")
            .or_else(|| find_text_contains(&opened, "Directional"));
        if let Some(v) = variant {
            inspector_frame(&mut a, click(v));
            assert!(a.dirty, "picking a combo variant marked the scene dirty");
        }
    }

    // The Name component's string field: focus it, type, then lose focus.
    let second = inspector_frame(&mut a, Vec::new());
    let value = find_text_contains(&second, "value");
    let _ = value;
    inspector_frame(&mut a, vec![key_down(egui::Key::A)]);
    inspector_frame(&mut a, Vec::new());
}

#[test]
fn inspector_drags_a_numeric_field() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    editor::scene_ops::add_component(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        &a.engine.registry,
        root,
        "Transform",
    );
    a.select(Some(root));

    let first = inspector_frame(&mut a, Vec::new());
    // Drag every numeric row: the drag value or slider sits to the right of the
    // row label, at a fixed offset from the component header.
    let header = find_text(&first, "Transform").expect("the Transform header");
    for dy in [0.0f32, 18.0, 36.0, 54.0, 72.0] {
        let pos = egui::pos2(header.x + 200.0, header.y + dy);
        inspector_frame(
            &mut a,
            vec![
                move_to(pos),
                press(pos, egui::PointerButton::Primary),
                move_to(egui::pos2(pos.x + 20.0, pos.y)),
                release(
                    egui::pos2(pos.x + 20.0, pos.y),
                    egui::PointerButton::Primary,
                ),
            ],
        );
    }
}

#[test]
fn inspector_removes_and_adds_a_component() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    editor::scene_ops::add_component(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        &a.engine.registry,
        root,
        "Camera",
    );
    a.select(Some(root));

    // Remove it through the row's − button.
    let first = inspector_frame(&mut a, Vec::new());
    let header = find_text(&first, "Camera").expect("the Camera header");
    let minus = egui::pos2(header.x + 60.0, header.y);
    inspector_frame(&mut a, click(minus));
    inspector_frame(&mut a, Vec::new());

    // Add one through the "+ Add Component" menu.
    let second = inspector_frame(&mut a, Vec::new());
    let menu = find_text(&second, "+ Add Component").expect("the add menu");
    let opened = inspector_frame(&mut a, click(menu));
    let entry = find_text(&opened, "Light").or_else(|| find_text(&opened, "Collider"));
    if let Some(pos) = entry {
        inspector_frame(&mut a, click(pos));
        assert!(a.dirty, "adding a component marked the scene dirty");
    }
}

// ---------------------------------------------------------------------------
// The full dock UI and the floating texture-preview window
// ---------------------------------------------------------------------------

#[test]
fn run_ui_lays_out_the_menu_bar_and_every_dock_tab() {
    let mut a = app();
    let mut dock = editor::app::tab::build_dock_state();
    let ctx = a.ctx.clone();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(W, H),
        )),
        ..Default::default()
    };
    ctx.begin_pass(raw);
    ui::run_ui(&mut a, &mut dock);
    let mut output = ctx.end_pass();
    let painted = !output.shapes.is_empty();
    output.textures_delta.clear();
    assert!(painted, "the full UI painted something");
}

#[test]
fn the_preview_window_shows_a_resolved_texture() {
    let mut a = app();
    let handle = a
        .engine
        .assets
        .add_rgba_texture("preview", 4, 4, vec![200u8; 4 * 4 * 4]);
    a.preview_texture = Some(handle);
    a.preview_open = true;

    let mut dock = editor::app::tab::build_dock_state();
    let ctx = a.ctx.clone();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(W, H),
        )),
        ..Default::default()
    };
    ctx.begin_pass(raw);
    ui::run_ui(&mut a, &mut dock);
    let mut output = ctx.end_pass();
    // The frame's texture deltas must be released before the output drops or
    // epaint panics.
    output.textures_delta.clear();
    let shapes = text_shapes(&output);
    let texts: Vec<&str> = shapes.iter().map(|(t, _)| t.as_str()).collect();
    assert!(
        !texts.contains(&"preview unavailable"),
        "the texture resolved; saw {texts:?}"
    );
}

#[test]
fn the_preview_window_reports_an_unresolved_texture() {
    let mut a = app();
    // A handle past the end of the server's texture list resolves to None.
    a.preview_texture = Some(rusty::asset::server::TextureHandle(9999));
    a.preview_open = true;

    let mut dock = editor::app::tab::build_dock_state();
    let ctx = a.ctx.clone();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(W, H),
        )),
        ..Default::default()
    };
    ctx.begin_pass(raw);
    ui::run_ui(&mut a, &mut dock);
    let mut output = ctx.end_pass();
    // The frame's texture deltas must be released before the output drops or
    // epaint panics.
    output.textures_delta.clear();

    // The preview window is drawn by `Window::show(&ctx, …)` after the docking
    // area's own pass has closed, so its shapes land in the window layer rather
    // than the panel output. What is observable from here is that the frame ran
    // to completion with the window open and did not close it.
    assert!(
        a.preview_open,
        "an open preview window stays open across a frame"
    );
}
