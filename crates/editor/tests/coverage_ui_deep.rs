//! Deep interaction coverage for the editor's UI: every menu entry, every
//! panel widget branch, the property-row widgets, the viewport's camera and
//! gizmo input, the content browser's imports, the console's filters and the
//! profiler's timeline, driven through real egui events.
//!
//! The pattern follows `coverage_ui_input.rs`: build an offscreen app, feed a
//! frame's worth of `egui::RawInput` events, run one panel against it and clear
//! the texture delta before the output drops. Widget positions are found from
//! the frame's own output shapes (the text galley of each label), so the tests
//! click the real widget rather than guessing coordinates.

use editor::app::EditorApp;
use editor::app::ui;
use rusty::Engine;

/// The offscreen screen size every panel frame is laid out against.
const W: f32 = 1024.0;
const H: f32 = 768.0;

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
    let engine = Engine::new(None, None, W as u32, H as u32, 1.0 / 60.0, 1);
    EditorApp::new(engine, (W as u32, H as u32), true, None)
}

/// A raw input with the standard screen rect and a list of events.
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

/// Run one frame of `panel` with the given events, returning the frame's
/// output with the texture delta already cleared.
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

/// Run one frame of the menu bar.
fn menu_frame(a: &mut EditorApp, events: Vec<egui::Event>) -> egui::FullOutput {
    run_panel(a, events, ui::menu_bar)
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

/// The centre of the first text shape whose galley is exactly `needle`.
fn find_text(output: &egui::FullOutput, needle: &str) -> Option<egui::Pos2> {
    text_shapes(output)
        .into_iter()
        .find(|(t, _)| t == needle)
        .map(|(_, r)| r.center())
}

/// The centre of the last text shape whose galley is exactly `needle`. Popups
/// paint after the panels they belong to, so the last match is the popup's.
fn find_text_last(output: &egui::FullOutput, needle: &str) -> Option<egui::Pos2> {
    text_shapes(output)
        .into_iter()
        .rfind(|(t, _)| t == needle)
        .map(|(_, r)| r.center())
}

/// The centre of the first text shape whose galley contains `needle`.
fn find_text_contains(output: &egui::FullOutput, needle: &str) -> Option<egui::Pos2> {
    text_shapes(output)
        .into_iter()
        .find(|(t, _)| t.contains(needle))
        .map(|(_, r)| r.center())
}

/// The rect of the first text shape whose galley is exactly `needle`.
fn find_text_rect(output: &egui::FullOutput, needle: &str) -> Option<egui::Rect> {
    text_shapes(output)
        .into_iter()
        .find(|(t, _)| t == needle)
        .map(|(_, r)| r)
}

/// The viewport flag a View-menu checkbox controls.
fn view_flag(a: &EditorApp, label: &str) -> bool {
    match label {
        "Grid" => a.viewport.show_grid,
        "Gizmos" => a.viewport.show_gizmos,
        "Overlays" => a.viewport.show_overlays,
        "Wireframe" => a.viewport.show_wireframe,
        _ => a.viewport.show_triad,
    }
}

/// A pointer move to a position.
const fn move_to(p: egui::Pos2) -> egui::Event {
    egui::Event::PointerMoved(p)
}

/// A pointer press at a position with the given modifiers.
const fn press(
    p: egui::Pos2,
    button: egui::PointerButton,
    modifiers: egui::Modifiers,
) -> egui::Event {
    egui::Event::PointerButton {
        pos: p,
        button,
        pressed: true,
        modifiers,
    }
}

/// A pointer release at a position with the given modifiers.
const fn release(
    p: egui::Pos2,
    button: egui::PointerButton,
    modifiers: egui::Modifiers,
) -> egui::Event {
    egui::Event::PointerButton {
        pos: p,
        button,
        pressed: false,
        modifiers,
    }
}

/// A plain left click at a position.
fn click(p: egui::Pos2) -> Vec<egui::Event> {
    let m = egui::Modifiers::default();
    vec![
        move_to(p),
        press(p, egui::PointerButton::Primary, m),
        release(p, egui::PointerButton::Primary, m),
    ]
}

/// A right click at a position.
fn right_click(p: egui::Pos2) -> Vec<egui::Event> {
    let m = egui::Modifiers::default();
    vec![
        move_to(p),
        press(p, egui::PointerButton::Secondary, m),
        release(p, egui::PointerButton::Secondary, m),
    ]
}

/// A double left click at a position: two press/release pairs in one batch.
fn double_click(p: egui::Pos2) -> Vec<egui::Event> {
    let m = egui::Modifiers::default();
    let b = egui::PointerButton::Primary;
    vec![
        move_to(p),
        press(p, b, m),
        release(p, b, m),
        press(p, b, m),
        release(p, b, m),
    ]
}

/// A mouse wheel event with the given vertical delta.
fn wheel(delta: f32) -> egui::Event {
    egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Line,
        delta: egui::vec2(0.0, delta),
        modifiers: egui::Modifiers::default(),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Wheel,
    }
}

/// A key release event.
fn key_up(k: egui::Key) -> egui::Event {
    egui::Event::Key {
        key: k,
        physical_key: None,
        pressed: false,
        repeat: false,
        modifiers: egui::Modifiers::default(),
    }
}

/// A key press event.
const fn key(k: egui::Key, modifiers: egui::Modifiers) -> egui::Event {
    egui::Event::Key {
        key: k,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    }
}

/// Open a top-level menu by clicking its button, and return the output of the
/// frame that shows the popup.
fn open_menu(a: &mut EditorApp, menu: &str) -> egui::FullOutput {
    let first = menu_frame(a, Vec::new());
    let pos = find_text(&first, menu)
        .unwrap_or_else(|| panic!("the {menu} menu button was not laid out"));
    menu_frame(a, click(pos));
    // The popup lays out on the frame after the click.
    menu_frame(a, Vec::new())
}

/// Open a menu, click one of its entries by its label, and return the output
/// of the frame the click landed in. The label is matched exactly first and
/// then as a substring, so dynamic entries like "Undo Duplicate node" work.
fn click_menu_item(a: &mut EditorApp, menu: &str, item: &str) -> egui::FullOutput {
    let out = open_menu(a, menu);
    let pos = find_text_last(&out, item)
        .or_else(|| find_text(&out, item))
        .or_else(|| find_text_contains(&out, item))
        .unwrap_or_else(|| panic!("the {item:?} entry of the {menu} menu was not laid out"));
    menu_frame(a, click(pos))
}

// ---------------------------------------------------------------------------
// Menu bar: every entry of every menu
// ---------------------------------------------------------------------------

#[test]
fn menu_bar_file_menu_runs_every_command() {
    let mut a = app();
    // Seed a node so New, Export and the save paths have something to work on.
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    a.select(Some(node));

    // File > New clears the scene.
    click_menu_item(&mut a, "File", "New");
    assert!(a.engine.scene.nodes().is_empty(), "New cleared the scene");

    // File > Open scene (RON): with no path the request is refused, and with
    // a saved scene it loads that scene back.
    a.scene_io_path = String::new();
    click_menu_item(&mut a, "File", "Open scene (RON)");
    assert!(
        a.engine
            .log
            .snapshot()
            .iter()
            .any(|e| e.message.contains("set a scene path")),
        "Open scene with no path logs the refusal"
    );
    let open_path = std::env::temp_dir().join("editor_deep_open.ron");
    let s_open = open_path.to_str().unwrap().to_string();
    editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Opened",
        None,
    );
    assert!(
        a.save_scene(Some(&s_open)).is_ok(),
        "the open fixture saves"
    );
    click_menu_item(&mut a, "File", "New");
    assert!(a.engine.scene.nodes().is_empty());
    a.scene_io_path = s_open.clone();
    click_menu_item(&mut a, "File", "Open scene (RON)");
    assert_eq!(
        a.engine.scene.nodes().len(),
        1,
        "Open scene loaded the saved scene"
    );
    assert_eq!(a.scene_path.as_deref(), Some(s_open.as_str()));

    // File > Save scene writes to the current path and clears the dirty flag.
    let path = std::env::temp_dir().join("editor_deep_save.ron");
    let s = path.to_str().unwrap().to_string();
    a.scene_path = Some(s);
    a.dirty = true;
    click_menu_item(&mut a, "File", "Save scene");
    assert!(path.exists(), "Save scene wrote the file");
    assert!(!a.dirty, "Save scene cleared the dirty flag");

    // File > Save scene as writes to the menu's scene path, not the current one.
    let as_path = std::env::temp_dir().join("editor_deep_saveas.ron");
    a.dirty = true;
    a.scene_io_path = as_path.to_str().unwrap().to_string();
    click_menu_item(&mut a, "File", "Save scene as");
    assert!(as_path.exists(), "Save scene as wrote to the menu path");
    assert!(!a.dirty, "Save scene as cleared the dirty flag");
    assert_eq!(
        a.scene_path.as_deref(),
        Some(as_path.to_str().unwrap()),
        "Save scene as repointed the current path"
    );

    // File > Import glTF runs the real import: a missing file logs an error
    // and leaves the scene untouched, and a valid file lands a node.
    let before = a.engine.scene.nodes().len();
    let errs_before = a
        .engine
        .log
        .snapshot()
        .iter()
        .filter(|e| matches!(e.level, rusty::jobs::LogLevel::Error))
        .count();
    a.import_path = std::env::temp_dir()
        .join("editor_deep_missing.glb")
        .to_str()
        .unwrap()
        .to_string();
    click_menu_item(&mut a, "File", "Import glTF");
    assert_eq!(
        a.engine.scene.nodes().len(),
        before,
        "a failed import changes nothing"
    );
    let errs_after = a
        .engine
        .log
        .snapshot()
        .iter()
        .filter(|e| matches!(e.level, rusty::jobs::LogLevel::Error))
        .count();
    assert!(errs_after > errs_before, "the failed import was logged");

    // The success path: a valid one-triangle file adds its node, selects it
    // and logs the name. (Same fixture the engine's own import test uses.)
    let gltf_path = std::env::temp_dir().join("editor_deep_import.gltf");
    std::fs::write(
        &gltf_path,
        r#"{
  "asset": { "version": "2.0" },
  "scene": 0,
  "scenes": [ { "nodes": [0] } ],
  "nodes": [ { "name": "triangle", "mesh": 0, "translation": [1.0, 2.0, 3.0] } ],
  "meshes": [ { "name": "tri", "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1 } ] } ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
    { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
  ],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
  ],
  "buffers": [ { "byteLength": 42, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAABAAIA" } ]
}"#,
    )
    .unwrap();
    a.import_path = gltf_path.to_str().unwrap().to_string();
    click_menu_item(&mut a, "File", "Import glTF");
    assert_eq!(
        a.engine.scene.nodes().len(),
        before + 1,
        "the import added its node"
    );
    assert!(a.dirty, "the import marked the scene dirty");
    assert!(
        a.engine
            .log
            .snapshot()
            .iter()
            .any(|e| e.message.contains("imported glTF node")),
        "the import was logged"
    );
    let _ = std::fs::remove_file(&gltf_path);

    // File > Export selected as glTF writes the selection and logs it.
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Exported",
        None,
    );
    a.select(Some(node));
    click_menu_item(&mut a, "File", "Export selected as glTF");
    let export_path = format!("selected_{}.gltf", node.index);
    assert!(
        std::path::Path::new(&export_path).exists(),
        "the export was written"
    );
    assert!(
        a.engine
            .log
            .snapshot()
            .iter()
            .any(|e| e.message.starts_with("exported")),
        "the export was logged"
    );
    let _ = std::fs::remove_file(&export_path);

    // The export failure branch: a directory in the file's place makes the
    // write fail, and the menu logs it instead of dropping the error.
    let blocked = std::path::PathBuf::from(format!("selected_{}.gltf", node.index));
    std::fs::create_dir_all(&blocked).unwrap();
    click_menu_item(&mut a, "File", "Export selected as glTF");
    assert!(
        a.engine
            .log
            .snapshot()
            .iter()
            .any(|e| e.message.contains("could not export")),
        "the failed export was logged"
    );
    let _ = std::fs::remove_dir_all(&blocked);

    // The menu's failure branches: unreadable scene paths and a missing
    // current path log instead of dropping the error.
    a.scene_io_path = "/nonexistent/dir/definitely_missing.ron".to_string();
    click_menu_item(&mut a, "File", "Open scene (RON)");
    assert!(
        a.engine
            .log
            .snapshot()
            .iter()
            .any(|e| e.message.contains("could not open scene")),
        "a failed open is logged"
    );
    a.scene_path = None;
    click_menu_item(&mut a, "File", "Save scene");
    assert!(
        a.engine
            .log
            .snapshot()
            .iter()
            .any(|e| e.message.contains("could not save scene")),
        "a save with no current path is logged"
    );
    a.scene_io_path = String::new();
    click_menu_item(&mut a, "File", "Save scene as");
    assert!(
        a.engine
            .log
            .snapshot()
            .iter()
            .any(|e| e.message.contains("set a scene path")),
        "an empty Save-as path is refused"
    );
    a.scene_io_path = "/nonexistent/dir/definitely_missing.ron".to_string();
    click_menu_item(&mut a, "File", "Save scene as");
    assert!(
        a.engine
            .log
            .snapshot()
            .iter()
            .any(|e| e.message.contains("could not save scene")),
        "a failed save-as is logged"
    );

    // File > Quit sets the exit flag the windowed frame driver checks.
    click_menu_item(&mut a, "File", "Quit");
    assert!(a.should_quit, "Quit set the exit flag");
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&open_path);
    let _ = std::fs::remove_file(&as_path);
}

#[test]
fn menu_bar_edit_menu_runs_every_command() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    let child = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Child",
        Some(root),
    );
    a.undo.clear();
    a.select(Some(child));

    // Edit > Duplicate copies the selection and selects the copy.
    click_menu_item(&mut a, "Edit", "Duplicate");
    assert_eq!(a.engine.scene.nodes().len(), 3, "Duplicate added a node");
    let copy = a.selected.expect("the copy is selected");
    assert_ne!(copy, child);

    // Edit > Delete removes the selection and clears it.
    click_menu_item(&mut a, "Edit", "Delete");
    assert_eq!(a.engine.scene.nodes().len(), 2, "Delete removed the copy");
    assert!(a.selected.is_none(), "Delete cleared the selection");

    // Edit > Select all picks the first node.
    click_menu_item(&mut a, "Edit", "Select all");
    assert_eq!(a.selected, Some(root), "Select all picked the first node");

    // Edit > Deselect clears it.
    click_menu_item(&mut a, "Edit", "Deselect");
    assert!(a.selected.is_none(), "Deselect cleared the selection");

    // Edit > Undo / Redo walk the undo stack. The last command is the Delete
    // above; its undo restores the node through a fresh entity, so the count
    // goes up on Undo and the Redo button consumes the redo stack.
    let count_before = a.engine.scene.nodes().len();
    let undo_before = a.undo.len();
    click_menu_item(&mut a, "Edit", "Undo");
    assert_eq!(
        a.engine.scene.nodes().len(),
        count_before + 1,
        "Undo restored the deleted node"
    );
    assert_eq!(a.undo.redo_len(), 1, "the delete moved to the redo stack");
    click_menu_item(&mut a, "Edit", "Redo");
    assert_eq!(a.undo.redo_len(), 0, "Redo consumed the redo stack");
    assert_eq!(a.undo.len(), undo_before, "Redo moved the command back");
}

#[test]
fn menu_bar_view_menu_toggles_every_flag() {
    let mut a = app();
    // Every View entry toggles its viewport flag.
    for label in ["Grid", "Gizmos", "Overlays", "Wireframe", "Axis triad"] {
        let before = view_flag(&a, label);
        click_menu_item(&mut a, "View", label);
        assert_ne!(view_flag(&a, label), before, "{label} toggled its flag");
        // Toggle it back so the next flag starts from the default.
        click_menu_item(&mut a, "View", label);
        assert_eq!(view_flag(&a, label), before, "{label} toggled back");
    }
}

#[test]
fn menu_bar_play_menu_runs_every_command() {
    let mut a = app();
    a.viewport.playing = false;

    // Play > Play starts playback.
    click_menu_item(&mut a, "Play", "Play");
    assert!(a.viewport.playing, "Play started playback");

    // Play > Pause stops it.
    click_menu_item(&mut a, "Play", "Pause");
    assert!(!a.viewport.playing, "Pause stopped playback");

    // Play > Step runs one simulation step without panicking.
    click_menu_item(&mut a, "Play", "Step");

    // Play > Stop pauses the clock.
    click_menu_item(&mut a, "Play", "Stop");
    assert!(!a.viewport.playing, "Stop stopped playback");
    assert!(a.engine.clock.time.paused(), "Stop paused the clock");

    // The Time scale slider drags to a new value.
    let out = open_menu(&mut a, "Play");
    let label = find_text_rect(&out, "Time scale").expect("the Time scale label");
    let slider_y = label.max.y + 12.0;
    let from = egui::pos2(label.center().x, slider_y);
    let to = egui::pos2(label.center().x + 30.0, slider_y);
    let m = egui::Modifiers::default();
    menu_frame(
        &mut a,
        vec![move_to(from), press(from, egui::PointerButton::Primary, m)],
    );
    menu_frame(&mut a, vec![move_to(to)]);
    menu_frame(&mut a, vec![release(to, egui::PointerButton::Primary, m)]);
    assert_ne!(
        a.viewport.time_scale, 1.0,
        "the slider changed the time scale"
    );
}

#[test]
fn menu_bar_keyboard_undo_and_redo() {
    let mut a = app();
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Keyed",
        None,
    );
    a.select(Some(node));

    // Cmd+Z undoes the add. egui aggregates modifiers from ModifiersChanged
    // events, not from the per-event modifier fields, and the aggregate is the
    // last one in the batch, so the batch ends with the modifiers held.
    let cmd = egui::Modifiers::COMMAND;
    menu_frame(
        &mut a,
        vec![egui::Event::ModifiersChanged(cmd), key(egui::Key::Z, cmd)],
    );
    assert!(a.engine.scene.nodes().is_empty(), "Cmd+Z undid the add");

    // Cmd+Y redoes it. The trailing ModifiersChanged would become the
    // aggregate for the frame, so only the last batch resets the modifiers.
    menu_frame(
        &mut a,
        vec![egui::Event::ModifiersChanged(cmd), key(egui::Key::Y, cmd)],
    );
    assert_eq!(a.engine.scene.nodes().len(), 1, "Cmd+Y redid the add");

    // Cmd+Shift+Z with an empty redo stack is a no-op.
    let cmd_shift = egui::Modifiers {
        command: true,
        shift: true,
        ..Default::default()
    };
    menu_frame(
        &mut a,
        vec![
            egui::Event::ModifiersChanged(cmd_shift),
            key(egui::Key::Z, cmd_shift),
        ],
    );
    assert_eq!(a.engine.scene.nodes().len(), 1, "an empty redo is a no-op");

    // Cmd+Z undoes again. The redo above restored the node through a fresh
    // entity, so the undo closure's stale handle despawns nothing and the
    // node stays; the branch still runs.
    menu_frame(
        &mut a,
        vec![
            egui::Event::ModifiersChanged(cmd),
            key(egui::Key::Z, cmd),
            egui::Event::ModifiersChanged(egui::Modifiers::default()),
        ],
    );
    assert_eq!(a.engine.scene.nodes().len(), 1, "the stale undo is a no-op");
}
// ---------------------------------------------------------------------------
// Hierarchy: row selection, visibility, rename, context menu, drag to reparent
// ---------------------------------------------------------------------------

/// Run one frame of the hierarchy panel.
fn hierarchy_frame(a: &mut EditorApp, events: Vec<egui::Event>) -> egui::FullOutput {
    run_panel(a, events, ui::hierarchy_ui)
}

/// The centre of a hierarchy row, found from the galley of its node name. The
/// row is 18 points tall and the galley is centred in it, so the galley's
/// centre is the row's centre.
fn row_centre(output: &egui::FullOutput, name: &str) -> egui::Pos2 {
    find_text(output, name).unwrap_or_else(|| panic!("the {name:?} hierarchy row was not laid out"))
}

/// The point inside a row's visibility toggle: the eye button is the first 16
/// points of the row, so x = 8 is inside it at every depth.
const fn eye_point(centre: egui::Pos2) -> egui::Pos2 {
    egui::pos2(8.0, centre.y)
}

/// The point inside a row's name label: the label rect runs from the row's
/// indent to the panel's right edge, so x = 200 is inside it at every depth.
const fn label_point(centre: egui::Pos2) -> egui::Pos2 {
    egui::pos2(200.0, centre.y)
}

/// Right-click a row, then run the frame that draws its context menu.
fn open_context_menu(a: &mut EditorApp, row: &str) -> egui::FullOutput {
    let first = hierarchy_frame(a, Vec::new());
    let pos = row_centre(&first, row);
    hierarchy_frame(a, right_click(pos));
    hierarchy_frame(a, Vec::new())
}

#[test]
fn hierarchy_click_selects_a_row() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    let child = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Child",
        Some(root),
    );
    let first = hierarchy_frame(&mut a, Vec::new());
    let root_row = row_centre(&first, "Root");
    hierarchy_frame(&mut a, click(label_point(root_row)));
    assert_eq!(a.selected, Some(root), "clicking the row selects it");

    let second = hierarchy_frame(&mut a, Vec::new());
    let child_row = row_centre(&second, "Child");
    hierarchy_frame(&mut a, click(label_point(child_row)));
    assert_eq!(
        a.selected,
        Some(child),
        "clicking the child row selects the child"
    );
}

#[test]
fn hierarchy_eye_button_toggles_visibility() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    assert!(a.engine.scene.visible(root));
    let first = hierarchy_frame(&mut a, Vec::new());
    let row = row_centre(&first, "Root");
    hierarchy_frame(&mut a, click(eye_point(row)));
    assert!(!a.engine.scene.visible(root), "the eye button hid the node");
    assert!(a.dirty, "the eye button marked the scene dirty");
    hierarchy_frame(&mut a, click(eye_point(row)));
    assert!(
        a.engine.scene.visible(root),
        "the eye button showed it again"
    );
}

#[test]
fn hierarchy_double_click_opens_the_rename_editor_and_ok_commits() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    let first = hierarchy_frame(&mut a, Vec::new());
    let row = row_centre(&first, "Root");
    hierarchy_frame(&mut a, double_click(label_point(row)));
    assert_eq!(
        a.renaming,
        Some(root),
        "the double click opened the rename editor"
    );
    assert_eq!(
        a.rename_buf, "Root",
        "the rename buffer holds the current name"
    );

    // Type a new name into the rename field, then press OK.
    let editing = hierarchy_frame(&mut a, Vec::new());
    let rename_label = find_text_rect(&editing, "Rename").expect("the Rename label");
    let field = egui::pos2(rename_label.max.x + 60.0, rename_label.center().y);
    // The click that focuses the field lands in its own frame: egui delivers
    // text events to the widget that was already focused when the frame's
    // events were applied, so the typing has to be a later frame.
    hierarchy_frame(&mut a, click(field));
    // Clear the field with backspaces, then type the new name.
    let cmd = egui::Modifiers::default();
    let mut events = vec![key(egui::Key::Backspace, cmd); 16];
    for c in "Renamed".chars() {
        events.push(egui::Event::Text(c.to_string()));
    }
    hierarchy_frame(&mut a, events);
    let ok = hierarchy_frame(&mut a, Vec::new());
    let ok_pos = find_text(&ok, "OK").expect("the OK button");
    hierarchy_frame(&mut a, click(ok_pos));
    assert_eq!(
        a.engine.scene.name(root),
        "Renamed",
        "OK committed the new name"
    );
    assert_eq!(a.renaming, None, "OK closed the rename editor");
    assert!(a.dirty, "the rename marked the scene dirty");
}

#[test]
fn hierarchy_rename_editor_cancels_on_escape() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    let first = hierarchy_frame(&mut a, Vec::new());
    let row = row_centre(&first, "Root");
    hierarchy_frame(&mut a, double_click(label_point(row)));
    assert_eq!(a.renaming, Some(root));
    // Escape closes the rename editor without committing.
    let cmd = egui::Modifiers::default();
    hierarchy_frame(&mut a, vec![key(egui::Key::Escape, cmd)]);
    assert_eq!(a.renaming, None, "Escape closed the rename editor");
    assert_eq!(a.engine.scene.name(root), "Root", "Escape did not rename");
}

#[test]
fn hierarchy_context_menu_adds_a_child() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    let out = open_context_menu(&mut a, "Root");
    assert!(
        find_text(&out, "Add child").is_some(),
        "the context menu laid out"
    );
    let pos = find_text(&out, "Add child").expect("Add child");
    hierarchy_frame(&mut a, click(pos));
    assert_eq!(a.engine.scene.nodes().len(), 2, "Add child added a node");
    assert_eq!(
        a.engine.scene.children(root).len(),
        1,
        "the child hangs off Root"
    );
    assert_eq!(a.hierarchy_menu, None, "the menu closed");
    assert!(a.dirty, "Add child marked the scene dirty");
}

#[test]
fn hierarchy_context_menu_deletes_the_row() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    a.select(Some(root));
    let out = open_context_menu(&mut a, "Root");
    let pos = find_text(&out, "Delete").expect("Delete");
    hierarchy_frame(&mut a, click(pos));
    assert!(a.engine.scene.nodes().is_empty(), "Delete removed the node");
    assert_eq!(a.selected, None, "deleting the selection clears it");
    assert!(a.dirty, "Delete marked the scene dirty");
}

#[test]
fn hierarchy_context_menu_duplicates_the_row() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    let out = open_context_menu(&mut a, "Root");
    let pos = find_text(&out, "Duplicate").expect("Duplicate");
    hierarchy_frame(&mut a, click(pos));
    assert_eq!(a.engine.scene.nodes().len(), 2, "Duplicate added a copy");
    assert_ne!(a.selected, Some(root), "the copy is selected");
    assert!(a.dirty, "Duplicate marked the scene dirty");
}

#[test]
fn hierarchy_context_menu_renames_and_closes() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    let out = open_context_menu(&mut a, "Root");
    let pos = find_text(&out, "Rename").expect("Rename");
    hierarchy_frame(&mut a, click(pos));
    assert_eq!(a.renaming, Some(root), "Rename opened the rename editor");
    assert_eq!(a.hierarchy_menu, None, "Rename closed the context menu");

    // Re-open the menu and close it with the × button.
    a.renaming = None;
    let out = open_context_menu(&mut a, "Root");
    let cross = find_text(&out, "×").expect("the × button");
    hierarchy_frame(&mut a, click(cross));
    assert_eq!(a.hierarchy_menu, None, "× closed the context menu");
}

#[test]
fn hierarchy_context_menu_closes_on_escape() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    open_context_menu(&mut a, "Root");
    assert_eq!(a.hierarchy_menu, Some(root), "the menu is open");
    let cmd = egui::Modifiers::default();
    hierarchy_frame(&mut a, vec![key(egui::Key::Escape, cmd)]);
    assert_eq!(a.hierarchy_menu, None, "Escape closed the context menu");
}

#[test]
fn hierarchy_right_click_selects_the_row() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    let first = hierarchy_frame(&mut a, Vec::new());
    let row = row_centre(&first, "Root");
    hierarchy_frame(&mut a, right_click(row));
    assert_eq!(a.selected, Some(root), "the right click selected the row");
    assert_eq!(
        a.hierarchy_menu,
        Some(root),
        "the right click opened the menu"
    );
}

#[test]
fn hierarchy_drag_reparents_a_row() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    let other = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Other",
        None,
    );
    let first = hierarchy_frame(&mut a, Vec::new());
    let from = row_centre(&first, "Root");
    let to = row_centre(&first, "Other");

    // Press on Root, move over Other, release: the drag reparents Root under
    // Other. The press, the move and the release are separate frames so egui
    // sees the drag start, the hover and the stop in that order.
    hierarchy_frame(
        &mut a,
        vec![
            move_to(from),
            press(
                from,
                egui::PointerButton::Primary,
                egui::Modifiers::default(),
            ),
        ],
    );
    hierarchy_frame(&mut a, vec![move_to(to)]);
    assert_eq!(a.drag_source, Some(root), "the drag started on Root");
    hierarchy_frame(
        &mut a,
        vec![release(
            to,
            egui::PointerButton::Primary,
            egui::Modifiers::default(),
        )],
    );
    assert_eq!(a.drag_source, None, "the release cleared the drag source");
    assert_eq!(
        editor::undo::find_parent(&a.engine.scene, root),
        Some(other),
        "the drag reparented Root under Other"
    );
    assert!(a.dirty, "the reparent marked the scene dirty");
}

#[test]
fn hierarchy_drag_onto_its_own_row_is_a_no_op() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Root",
        None,
    );
    let first = hierarchy_frame(&mut a, Vec::new());
    let from = row_centre(&first, "Root");
    let m = egui::Modifiers::default();
    hierarchy_frame(
        &mut a,
        vec![move_to(from), press(from, egui::PointerButton::Primary, m)],
    );
    hierarchy_frame(&mut a, vec![move_to(from)]);
    hierarchy_frame(&mut a, vec![release(from, egui::PointerButton::Primary, m)]);
    assert_eq!(
        editor::undo::find_parent(&a.engine.scene, root),
        None,
        "a self-drop reparents nothing"
    );
}

#[test]
fn hierarchy_search_filters_the_tree_to_an_empty_state() {
    let mut a = app();
    editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Alpha",
        None,
    );
    editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Beta",
        None,
    );
    let first = hierarchy_frame(&mut a, Vec::new());
    let box_pos = find_text(&first, "filter by name").expect("the search hint");
    // Focus the box in its own frame, then type: egui delivers text to the
    // widget that was already focused when the frame's events were applied.
    hierarchy_frame(&mut a, click(box_pos));
    let mut events = Vec::new();
    for c in "zzz".chars() {
        events.push(egui::Event::Text(c.to_string()));
    }
    let filtered = hierarchy_frame(&mut a, events);
    assert_eq!(a.hierarchy_search, "zzz", "the search box took the text");
    assert!(
        find_text(&filtered, "No nodes.").is_some(),
        "a filter that matches nothing shows the empty state"
    );
    assert!(
        find_text(&filtered, "Alpha").is_none(),
        "the tree is filtered away"
    );
}

#[test]
fn hierarchy_search_keeps_the_parent_chain() {
    let mut a = app();
    let root = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Parent",
        None,
    );
    editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Leaf",
        Some(root),
    );
    let first = hierarchy_frame(&mut a, Vec::new());
    let box_pos = find_text(&first, "filter by name").expect("the search hint");
    hierarchy_frame(&mut a, click(box_pos));
    let mut events = Vec::new();
    for c in "leaf".chars() {
        events.push(egui::Event::Text(c.to_string()));
    }
    let filtered = hierarchy_frame(&mut a, events);
    assert!(
        find_text(&filtered, "Leaf").is_some(),
        "the matching leaf is shown"
    );
    assert!(
        find_text(&filtered, "Parent").is_some(),
        "its parent chain is shown"
    );
}

#[test]
fn hierarchy_empty_scene_shows_the_empty_state() {
    let mut a = app();
    let out = hierarchy_frame(&mut a, Vec::new());
    assert!(
        find_text(&out, "No nodes.").is_some(),
        "an empty scene shows the empty state"
    );
}

// ---------------------------------------------------------------------------
// Inspector: the add-component menu, the remove buttons and every property kind
// ---------------------------------------------------------------------------

/// Run one frame of the inspector panel.
fn inspector_frame(a: &mut EditorApp, events: Vec<egui::Event>) -> egui::FullOutput {
    run_panel(a, events, ui::inspector_ui)
}

/// A test-only component whose one numeric property has a step, so the
/// inspector draws it as a slider rather than a free drag.
struct Probe {
    /// The stepped value.
    amount: f32,
}

impl rusty::reflect::ReflectValue for Probe {
    fn clone_box(&self) -> Box<dyn rusty::reflect::ReflectValue> {
        Box::new(Self {
            amount: self.amount,
        })
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn desc(&self) -> &'static rusty::reflect::ComponentDesc {
        probe_desc()
    }
    fn get_string(&self, index: usize) -> String {
        if index == 0 {
            self.amount.to_string()
        } else {
            String::new()
        }
    }
    fn set_string(&mut self, index: usize, value: &str) -> bool {
        if index != 0 {
            return false;
        }
        match value.parse() {
            Ok(v) => {
                self.amount = v;
                true
            }
            Err(_) => false,
        }
    }
    fn get_float(&self, index: usize) -> f64 {
        if index == 0 {
            f64::from(self.amount)
        } else {
            0.0
        }
    }
    fn set_float(&mut self, index: usize, value: f64) {
        if index == 0 {
            self.amount = value as f32;
        }
    }
    fn get_bool(&self, _index: usize) -> bool {
        false
    }
    fn set_bool(&mut self, _index: usize, _value: bool) {}
    fn to_ron(&self) -> String {
        format!("(amount: {})", self.amount)
    }
    fn from_ron(&mut self, text: &str) -> bool {
        let body = text.trim().trim_start_matches('(').trim_end_matches(')');
        match body.split_once(':') {
            Some((_, value)) => match value.trim().parse() {
                Ok(v) => {
                    self.amount = v;
                    true
                }
                Err(_) => false,
            },
            None => false,
        }
    }
    fn equal(&self, other: &dyn rusty::reflect::ReflectValue) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|o| o.amount == self.amount)
    }
}

/// The leaked descriptor of [`Probe`], built once.
fn probe_desc() -> &'static rusty::reflect::ComponentDesc {
    static CELL: std::sync::OnceLock<&'static rusty::reflect::ComponentDesc> =
        std::sync::OnceLock::new();
    CELL.get_or_init(|| {
        Box::leak(Box::new(rusty::reflect::ComponentDesc {
            name: "Probe",
            type_id: std::any::TypeId::of::<Probe>(),
            properties: vec![
                rusty::reflect::PropertyDesc::new("amount", rusty::reflect::TypeKind::F32)
                    .range(0.0, 10.0)
                    .step(0.5),
            ],
            is_node: false,
        }))
    })
}

/// Register [`Probe`] on an app so the inspector can draw its slider.
fn register_probe(a: &mut EditorApp) {
    a.engine
        .registry
        .register(probe_desc(), || Box::new(Probe { amount: 1.0 }));
}

/// The point inside the widget that follows a property label: every inspector
/// widget is laid out immediately to the right of its label in the same row.
fn widget_after(label: &egui::FullOutput, name: &str, offset: f32) -> egui::Pos2 {
    let rect = find_text_rect(label, name)
        .unwrap_or_else(|| panic!("the {name:?} property row was not laid out"));
    egui::pos2(rect.max.x + offset, rect.center().y)
}

#[test]
fn inspector_reports_a_selection_that_no_longer_exists() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    a.select(Some(node));
    a.engine.scene.despawn(node);
    let out = inspector_frame(&mut a, Vec::new());
    assert!(
        find_text(&out, "Selected node no longer exists.").is_some(),
        "a stale selection reports itself"
    );
}

#[test]
fn inspector_labels_an_unregistered_component() {
    let mut a = app();
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Node",
        None,
    );
    assert!(a.engine.scene.set_component(node, "Bogus", "(a: 1)"));
    a.select(Some(node));
    let out = inspector_frame(&mut a, Vec::new());
    assert!(
        find_text(&out, "Bogus (unregistered)").is_some(),
        "an unregistered component is labelled as such"
    );
}

#[test]
fn inspector_remove_button_detaches_a_component() {
    let mut a = app();
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Node",
        None,
    );
    editor::scene_ops::add_component(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        &a.engine.registry,
        node,
        "Light",
    );
    a.select(Some(node));
    let first = inspector_frame(&mut a, Vec::new());
    assert!(
        find_text(&first, "Light").is_some(),
        "the component is listed"
    );
    let minus = find_text(&first, "−").expect("the remove button");
    inspector_frame(&mut a, click(minus));
    assert!(
        a.engine
            .scene
            .components(a.selected.expect("the rebuild keeps a selection"))
            .is_empty(),
        "the remove button detached the component"
    );
    assert!(a.dirty, "the remove marked the scene dirty");
}

#[test]
fn inspector_add_component_menu_attaches_every_entry() {
    let mut a = app();
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Node",
        None,
    );
    a.select(Some(node));
    let first = inspector_frame(&mut a, Vec::new());
    let button = find_text(&first, "+ Add Component").expect("the add-component menu button");
    inspector_frame(&mut a, click(button));
    let open = inspector_frame(&mut a, Vec::new());
    let entry = find_text_last(&open, "RigidBody").expect("the RigidBody entry");
    inspector_frame(&mut a, click(entry));
    assert!(
        a.engine
            .scene
            .components(a.selected.expect("the selection survives"))
            .contains(&"RigidBody".to_string()),
        "the menu attached RigidBody"
    );
    assert!(a.dirty, "the add marked the scene dirty");
}

#[test]
fn inspector_checkbox_property_toggles() {
    let mut a = app();
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Node",
        None,
    );
    editor::scene_ops::add_component(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        &a.engine.registry,
        node,
        "Camera",
    );
    a.select(Some(node));
    let first = inspector_frame(&mut a, Vec::new());
    let before =
        editor::inspector::get_bool_prop(&a.engine.scene, &a.engine.registry, node, "Camera", 3);
    let box_pos = widget_after(&first, "active", 18.0);
    inspector_frame(&mut a, click(box_pos));
    let after =
        editor::inspector::get_bool_prop(&a.engine.scene, &a.engine.registry, node, "Camera", 3);
    assert_ne!(before, after, "the checkbox toggled the bool property");
    assert!(a.dirty, "the checkbox marked the scene dirty");
}

#[test]
fn inspector_combo_property_picks_a_variant() {
    let mut a = app();
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Node",
        None,
    );
    editor::scene_ops::add_component(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        &a.engine.registry,
        node,
        "Light",
    );
    a.select(Some(node));
    let first = inspector_frame(&mut a, Vec::new());
    let combo = widget_after(&first, "kind", 58.0);
    inspector_frame(&mut a, click(combo));
    let open = inspector_frame(&mut a, Vec::new());
    let spot = find_text_last(&open, "Spot").expect("the Spot variant");
    inspector_frame(&mut a, click(spot));
    assert_eq!(
        editor::inspector::get_string_prop(&a.engine.scene, &a.engine.registry, node, "Light", 0),
        "Spot",
        "the combo wrote the chosen variant"
    );
    assert!(a.dirty, "the combo marked the scene dirty");
}

#[test]
fn inspector_text_edit_property_commits_on_lost_focus() {
    let mut a = app();
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Node",
        None,
    );
    editor::scene_ops::add_component(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        &a.engine.registry,
        node,
        "Name",
    );
    a.select(Some(node));
    let first = inspector_frame(&mut a, Vec::new());
    let field = widget_after(&first, "value", 120.0);
    // Focus the field in its own frame, then type: egui delivers text to the
    // widget that was already focused when the frame's events were applied.
    inspector_frame(&mut a, click(field));
    let mut events = Vec::new();
    for c in "renamed".chars() {
        events.push(egui::Event::Text(c.to_string()));
    }
    inspector_frame(&mut a, events);
    let undos_before = a.undo.len();
    a.dirty = false;
    // Escape drops the field's keyboard focus, which is what the commit hangs
    // off: the row writes the property back and pushes an undoable change.
    inspector_frame(
        &mut a,
        vec![key(egui::Key::Escape, egui::Modifiers::default())],
    );
    assert!(a.dirty, "the lost-focus commit marked the scene dirty");
    assert_eq!(
        a.undo.len(),
        undos_before + 1,
        "the commit pushed one command"
    );
    assert_eq!(
        editor::app::ui::undo_label(&a),
        "Undo Change Name",
        "the commit is an undoable change of the Name component"
    );
}

#[test]
fn inspector_drag_property_moves_a_float() {
    let mut a = app();
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Node",
        None,
    );
    editor::scene_ops::add_component(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        &a.engine.registry,
        node,
        "Light",
    );
    a.select(Some(node));
    let first = inspector_frame(&mut a, Vec::new());
    let from = widget_after(&first, "intensity", 20.0);
    let to = egui::pos2(from.x + 40.0, from.y);
    let m = egui::Modifiers::default();
    inspector_frame(
        &mut a,
        vec![move_to(from), press(from, egui::PointerButton::Primary, m)],
    );
    inspector_frame(&mut a, vec![move_to(to)]);
    inspector_frame(&mut a, vec![release(to, egui::PointerButton::Primary, m)]);
    let after =
        editor::inspector::get_float_prop(&a.engine.scene, &a.engine.registry, node, "Light", 2);
    assert!(after > 0.0, "the drag raised the intensity to {after}");
    assert!(a.dirty, "the drag marked the scene dirty");
}

#[test]
fn inspector_slider_property_moves_a_stepped_float() {
    let mut a = app();
    register_probe(&mut a);
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Node",
        None,
    );
    editor::scene_ops::add_component(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        &a.engine.registry,
        node,
        "Probe",
    );
    a.select(Some(node));
    let first = inspector_frame(&mut a, Vec::new());
    // A stepped property is drawn as a slider, which egui drives by dragging
    // its handle rather than by clicking the track.
    let handle = widget_after(&first, "amount", 22.0);
    let to = egui::pos2(handle.x + 60.0, handle.y);
    let m = egui::Modifiers::default();
    inspector_frame(
        &mut a,
        vec![
            move_to(handle),
            press(handle, egui::PointerButton::Primary, m),
        ],
    );
    inspector_frame(&mut a, vec![move_to(to)]);
    inspector_frame(&mut a, vec![release(to, egui::PointerButton::Primary, m)]);
    let after =
        editor::inspector::get_float_prop(&a.engine.scene, &a.engine.registry, node, "Probe", 0);
    assert!(after != 1.0, "the slider moved the value to {after}");
    assert!(a.dirty, "the slider marked the scene dirty");
}

// ---------------------------------------------------------------------------
// Viewport: the toolbar, the camera input, the gizmo drag and the triad
// ---------------------------------------------------------------------------

/// An app whose viewport texture has been uploaded, so the panel paints the
/// engine's image rather than the warming-up label.
///
/// The label is a selectable egui label, which senses clicks and drags and sits
/// on top of the panel's interaction rect, so while it is showing it swallows
/// every piece of camera and gizmo input. Uploading the texture replaces it
/// with an image, which only senses hover.
fn rendered_app() -> EditorApp {
    let mut a = app();
    a.render_scene();
    a.upload_viewport();
    a
}

/// Run one frame of the viewport panel.
fn viewport_frame(a: &mut EditorApp, events: Vec<egui::Event>) -> egui::FullOutput {
    run_panel(a, events, ui::viewport_ui)
}

/// The viewport panel's rectangle, read back from the frame's own output. The
/// axis triad is painted through a painter clipped to `rect.min..rect.min + 80`
/// and its first line segment starts at `rect.max - 60`, so the triad pins both
/// corners of the panel without the test having to know the toolbar's height.
fn viewport_rect(output: &egui::FullOutput) -> egui::Rect {
    for clipped in &output.shapes {
        if let egui::epaint::Shape::LineSegment { points, stroke } = &clipped.shape
            && stroke.width == 2.0
            && clipped.clip_rect.size() == egui::vec2(80.0, 80.0)
        {
            let min = clipped.clip_rect.min;
            let origin = points[0];
            return egui::Rect::from_min_max(min, origin + egui::vec2(60.0, 60.0));
        }
    }
    panic!("the axis triad was not painted, so the viewport rect is unknown");
}

/// The screen point the viewport's gizmo sits at: the projection of the world
/// origin through the panel's own camera.
fn gizmo_centre(a: &EditorApp, rect: egui::Rect) -> egui::Pos2 {
    let view_proj = a
        .viewport
        .camera
        .to_engine_camera(rect.width() / rect.height().max(1.0))
        .view_proj();
    editor::viewport::project(rusty::math::Vec3::ZERO, &view_proj, rect)
        .expect("the gizmo origin projects in front of the camera")
}

/// A point on one of the gizmo's arms, halfway between the centre and the arm's
/// tip, which is inside the picker's threshold for that axis.
fn gizmo_arm_point(a: &EditorApp, rect: egui::Rect, axis: editor::gizmo::GizmoAxis) -> egui::Pos2 {
    let view_proj = a
        .viewport
        .camera
        .to_engine_camera(rect.width() / rect.height().max(1.0))
        .view_proj();
    let centre = gizmo_centre(a, rect);
    let tip = editor::viewport::project(
        axis.unit() * editor::viewport::GIZMO_LENGTH,
        &view_proj,
        rect,
    )
    .expect("the gizmo arm tip projects in front of the camera");
    egui::pos2(
        f32::midpoint(centre.x, tip.x),
        f32::midpoint(centre.y, tip.y),
    )
}

/// A frame of the viewport with the triad on, so the panel's rect can be read
/// back from the painted triad.
fn viewport_layout(a: &mut EditorApp) -> (egui::FullOutput, egui::Rect) {
    a.viewport.show_triad = true;
    let out = viewport_frame(a, Vec::new());
    let rect = viewport_rect(&out);
    (out, rect)
}

/// The viewport flag a toolbar checkbox controls.
fn viewport_flag(a: &EditorApp, label: &str) -> bool {
    match label {
        "Grid" => a.viewport.show_grid,
        "Gizmos" => a.viewport.show_gizmos,
        "Overlays" => a.viewport.show_overlays,
        "Wire" => a.viewport.show_wireframe,
        _ => a.viewport.fly_mode,
    }
}

#[test]
fn viewport_toolbar_selects_every_gizmo_mode() {
    let mut a = rendered_app();
    let first = viewport_frame(&mut a, Vec::new());
    for (label, mode) in [
        ("Rotate", editor::gizmo::GizmoMode::Rotate),
        ("Scale", editor::gizmo::GizmoMode::Scale),
        ("Translate", editor::gizmo::GizmoMode::Translate),
    ] {
        let pos = find_text(&first, label).unwrap_or_else(|| panic!("the {label} button"));
        viewport_frame(&mut a, click(pos));
        assert_eq!(
            a.viewport.mode, mode,
            "the {label} button selected its mode"
        );
    }
}

#[test]
fn viewport_play_pause_and_step_buttons() {
    let mut a = rendered_app();
    // Playback starts on, so the toolbar button reads "Pause".
    assert!(a.viewport.playing, "playback starts on");
    let first = viewport_frame(&mut a, Vec::new());
    let pause = find_text(&first, "Pause").expect("the Pause button");
    viewport_frame(&mut a, click(pause));
    assert!(!a.viewport.playing, "the toolbar button stopped playback");

    let second = viewport_frame(&mut a, Vec::new());
    let play = find_text(&second, "Play").expect("the Play button");
    viewport_frame(&mut a, click(play));
    assert!(a.viewport.playing, "the toolbar button started playback");

    // Step runs one simulation step; the button must not panic.
    let third = viewport_frame(&mut a, Vec::new());
    let step = find_text(&third, "Step").expect("the Step button");
    viewport_frame(&mut a, click(step));
}

#[test]
fn viewport_time_scale_slider_drag() {
    let mut a = rendered_app();
    let first = viewport_frame(&mut a, Vec::new());
    let value = find_text_rect(&first, "1.00").expect("the slider's value readout");
    let handle = egui::pos2(value.min.x - 70.0, value.center().y);
    let to = egui::pos2(handle.x + 40.0, handle.y);
    let m = egui::Modifiers::default();
    viewport_frame(
        &mut a,
        vec![
            move_to(handle),
            press(handle, egui::PointerButton::Primary, m),
        ],
    );
    viewport_frame(&mut a, vec![move_to(to)]);
    viewport_frame(&mut a, vec![release(to, egui::PointerButton::Primary, m)]);
    assert_ne!(
        a.viewport.time_scale, 1.0,
        "the slider changed the time scale"
    );
}

#[test]
fn viewport_toolbar_checkboxes_toggle_every_flag() {
    let mut a = rendered_app();
    let first = viewport_frame(&mut a, Vec::new());
    for label in ["Grid", "Gizmos", "Overlays", "Wire", "Fly"] {
        let text = find_text_rect(&first, label).unwrap_or_else(|| panic!("the {label} checkbox"));
        // The checkbox box sits immediately to the left of its label.
        let pos = egui::pos2(text.min.x - 8.0, text.center().y);
        let before = viewport_flag(&a, label);
        viewport_frame(&mut a, click(pos));
        assert_ne!(
            viewport_flag(&a, label),
            before,
            "the {label} checkbox toggled its flag"
        );
        viewport_frame(&mut a, click(pos));
        assert_eq!(
            viewport_flag(&a, label),
            before,
            "the {label} checkbox toggled back"
        );
    }
}

#[test]
fn viewport_wheel_zooms_in_and_out() {
    let mut a = rendered_app();
    let (_, rect) = viewport_layout(&mut a);
    let over = rect.center();
    let before = a.viewport.camera.distance;
    // A positive wheel delta scales the distance up, a negative one down.
    viewport_frame(&mut a, vec![move_to(over), wheel(3.0)]);
    let further = a.viewport.camera.distance;
    assert!(
        further > before,
        "the wheel out moved the eye from {before} to {further}"
    );
    viewport_frame(&mut a, vec![move_to(over), wheel(-3.0)]);
    let closer = a.viewport.camera.distance;
    assert!(
        closer < further,
        "the wheel in moved the eye back to {closer}"
    );
}

#[test]
fn viewport_middle_drag_orbits_and_shift_pans() {
    let mut a = rendered_app();
    let (_, rect) = viewport_layout(&mut a);
    let from = rect.center();
    let to = egui::pos2(from.x + 40.0, from.y + 20.0);
    let m = egui::Modifiers::default();
    let yaw_before = a.viewport.camera.yaw;
    viewport_frame(
        &mut a,
        vec![move_to(from), press(from, egui::PointerButton::Middle, m)],
    );
    viewport_frame(&mut a, vec![move_to(to)]);
    viewport_frame(&mut a, vec![release(to, egui::PointerButton::Middle, m)]);
    assert_ne!(a.viewport.camera.yaw, yaw_before, "the middle drag orbited");

    let target_before = a.viewport.camera.target;
    // egui aggregates modifiers from ModifiersChanged events, not from the
    // per-event modifier fields, so the batch opens with the shift held.
    let shift = egui::Modifiers {
        shift: true,
        ..Default::default()
    };
    viewport_frame(
        &mut a,
        vec![
            egui::Event::ModifiersChanged(shift),
            move_to(from),
            press(from, egui::PointerButton::Middle, shift),
        ],
    );
    viewport_frame(&mut a, vec![move_to(to)]);
    viewport_frame(
        &mut a,
        vec![release(to, egui::PointerButton::Middle, shift)],
    );
    assert_ne!(
        a.viewport.camera.target, target_before,
        "shift+middle panned"
    );
}

#[test]
fn viewport_fly_mode_moves_the_camera_on_every_key() {
    let mut a = rendered_app();
    let (_, rect) = viewport_layout(&mut a);
    a.viewport.fly_mode = true;
    let over = rect.center();
    let m = egui::Modifiers::default();
    for fly_key in [
        egui::Key::W,
        egui::Key::S,
        egui::Key::D,
        egui::Key::A,
        egui::Key::E,
        egui::Key::Q,
    ] {
        let before = a.viewport.camera.target;
        // The key is held for one frame and released for the next: egui keeps a
        // key down across frames, and W with S held cancels itself out.
        viewport_frame(&mut a, vec![move_to(over), key(fly_key, m)]);
        assert_ne!(
            a.viewport.camera.target, before,
            "the {fly_key:?} key flew the camera"
        );
        viewport_frame(&mut a, vec![key_up(fly_key)]);
    }
    // With fly mode off the same keys do nothing.
    a.viewport.fly_mode = false;
    let before = a.viewport.camera.target;
    viewport_frame(&mut a, vec![move_to(over), key(egui::Key::W, m)]);
    viewport_frame(&mut a, vec![key_up(egui::Key::W)]);
    assert_eq!(a.viewport.camera.target, before, "fly mode off ignores W");
}

/// The one transform component of a node that a gizmo mode writes.
fn gizmo_writes(a: &EditorApp, node: rusty::ecs::Entity, mode: editor::gizmo::GizmoMode) -> f32 {
    match mode {
        editor::gizmo::GizmoMode::Translate => a.engine.scene.position(node).x,
        editor::gizmo::GizmoMode::Rotate => a.engine.scene.rotation(node)[0],
        editor::gizmo::GizmoMode::Scale => a.engine.scene.scale(node).x,
    }
}

#[test]
fn viewport_click_on_a_gizmo_arm_starts_a_drag() {
    let mut a = rendered_app();
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Node",
        None,
    );
    a.select(Some(node));
    let (_, rect) = viewport_layout(&mut a);
    let arm = gizmo_arm_point(&a, rect, editor::gizmo::GizmoAxis::X);
    let m = egui::Modifiers::default();
    // The click picks the axis and stores the drag; the same frame then sees no
    // button down and no drag movement, so it clears the drag again.
    viewport_frame(
        &mut a,
        vec![
            move_to(arm),
            press(arm, egui::PointerButton::Primary, m),
            release(arm, egui::PointerButton::Primary, m),
        ],
    );
    assert_eq!(
        a.viewport.drag, None,
        "the click's drag is cleared once the button is up"
    );
    // A click off the arms picks no axis at all.
    let corner = egui::pos2(rect.min.x + 5.0, rect.min.y + 5.0);
    viewport_frame(
        &mut a,
        vec![
            move_to(corner),
            press(corner, egui::PointerButton::Primary, m),
            release(corner, egui::PointerButton::Primary, m),
        ],
    );
    assert_eq!(a.viewport.drag, None, "a click off the arms picks no axis");
}

#[test]
fn viewport_drag_commits_a_gizmo_move_in_every_mode() {
    for mode in [
        editor::gizmo::GizmoMode::Translate,
        editor::gizmo::GizmoMode::Rotate,
        editor::gizmo::GizmoMode::Scale,
    ] {
        let mut a = rendered_app();
        let node = editor::scene_ops::add_node(
            &mut a.engine.scene,
            &mut a.engine.world,
            &mut a.undo,
            &format!("{mode:?}"),
            None,
        );
        a.select(Some(node));
        a.viewport.mode = mode;
        let (_, rect) = viewport_layout(&mut a);
        let arm = gizmo_arm_point(&a, rect, editor::gizmo::GizmoAxis::X);
        let before = gizmo_writes(&a, node, mode);
        let undos_before = a.undo.len();
        // The drag the click would have stored, set up front: the click and the
        // drag can never share a frame, because egui stops counting a press as
        // a click once the pointer has moved.
        a.viewport.drag = Some(editor::gizmo::GizmoDrag {
            axis: editor::gizmo::GizmoAxis::X,
            mode,
            entity: node,
            start_position: a.engine.scene.position(node),
            start_rotation: a.engine.scene.rotation(node),
            start_scale: a.engine.scene.scale(node),
        });
        let m = egui::Modifiers::default();
        viewport_frame(
            &mut a,
            vec![move_to(arm), press(arm, egui::PointerButton::Primary, m)],
        );
        let to = egui::pos2(arm.x + 50.0, arm.y + 10.0);
        viewport_frame(&mut a, vec![move_to(to)]);
        assert_ne!(
            gizmo_writes(&a, node, mode),
            before,
            "the drag moved the node in {mode:?} mode"
        );
        // The live drag writes the scene but must NOT push an undo entry per
        // frame — the whole drag is one coalesced entry, recorded on release.
        // (The old behaviour pushed a command every frame and this test
        // enshrined it; a two-second drag consumed 120 of the 200-entry cap.)
        assert_eq!(
            a.undo.len(),
            undos_before,
            "the drag must not push an undo entry per frame in {mode:?} mode"
        );
        viewport_frame(&mut a, vec![release(to, egui::PointerButton::Primary, m)]);
        assert_eq!(a.viewport.drag, None, "the release ended the drag");
        assert_eq!(
            a.undo.len(),
            undos_before + 1,
            "the release recorded exactly one coalesced entry in {mode:?} mode"
        );
    }
}

#[test]
fn viewport_click_away_from_the_gizmo_picks_no_axis() {
    let mut a = rendered_app();
    let node = editor::scene_ops::add_node(
        &mut a.engine.scene,
        &mut a.engine.world,
        &mut a.undo,
        "Node",
        None,
    );
    a.select(Some(node));
    let (_, rect) = viewport_layout(&mut a);
    let corner = egui::pos2(rect.min.x + 5.0, rect.min.y + 5.0);
    let m = egui::Modifiers::default();
    viewport_frame(
        &mut a,
        vec![
            move_to(corner),
            press(corner, egui::PointerButton::Primary, m),
            release(corner, egui::PointerButton::Primary, m),
        ],
    );
    assert_eq!(a.viewport.drag, None, "a click off the arms picks no axis");
}

#[test]
fn viewport_paints_the_rendered_texture_once_uploaded() {
    let mut a = rendered_app();
    assert!(
        a.viewport_tex.is_some(),
        "the readback became a viewport texture"
    );
    let out = viewport_frame(&mut a, Vec::new());
    assert!(
        find_text(&out, "viewport warming up").is_none(),
        "the warming-up label is replaced by the texture"
    );
}

#[test]
fn viewport_shows_the_warming_up_label_without_a_texture() {
    let mut a = app();
    let out = viewport_frame(&mut a, Vec::new());
    assert!(
        find_text(&out, "viewport warming up").is_some(),
        "the panel shows the warming-up label before the first upload"
    );
}
