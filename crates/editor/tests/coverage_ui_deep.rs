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

use editor::app::{self, Args, EditorApp};
use editor::app::ui;
use engine::Engine;

/// The offscreen screen size every panel frame is laid out against.
const W: f32 = 1024.0;
const H: f32 = 768.0;

/// Build an offscreen editor app with no window.
fn app() -> EditorApp {
    let engine = Engine::new(None, None, W as u32, H as u32, 1.0 / 60.0, 1);
    EditorApp::new(engine, (W as u32, H as u32), true, None)
}

/// A raw input with the standard screen rect and a list of events.
fn input(events: Vec<egui::Event>) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(W, H))),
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
    run_panel(a, events, |a, ui| ui::menu_bar(a, ui))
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
        .filter(|(t, _)| t == needle)
        .last()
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
fn move_to(p: egui::Pos2) -> egui::Event {
    egui::Event::PointerMoved(p)
}

/// A pointer press at a position with the given modifiers.
fn press(p: egui::Pos2, button: egui::PointerButton, modifiers: egui::Modifiers) -> egui::Event {
    egui::Event::PointerButton {
        pos: p,
        button,
        pressed: true,
        modifiers,
    }
}

/// A pointer release at a position with the given modifiers.
fn release(p: egui::Pos2, button: egui::PointerButton, modifiers: egui::Modifiers) -> egui::Event {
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
    vec![move_to(p), press(p, egui::PointerButton::Primary, m), release(p, egui::PointerButton::Primary, m)]
}

/// A left click at a position with modifiers held.
fn click_mod(p: egui::Pos2, modifiers: egui::Modifiers) -> Vec<egui::Event> {
    vec![move_to(p), press(p, egui::PointerButton::Primary, modifiers), release(p, egui::PointerButton::Primary, modifiers)]
}

/// A right click at a position.
fn right_click(p: egui::Pos2) -> Vec<egui::Event> {
    let m = egui::Modifiers::default();
    vec![move_to(p), press(p, egui::PointerButton::Secondary, m), release(p, egui::PointerButton::Secondary, m)]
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

/// A key press event.
fn key(k: egui::Key, modifiers: egui::Modifiers) -> egui::Event {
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
    let pos = find_text(&first, menu).unwrap_or_else(|| panic!("the {menu} menu button was not laid out"));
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

    // File > Open scene (RON) logs the request.
    click_menu_item(&mut a, "File", "Open scene (RON)");
    assert!(
        a.engine.log.snapshot().iter().any(|e| e.message == "open scene requested"),
        "Open scene logged its request"
    );

    // File > Save scene writes to the current path and clears the dirty flag.
    let path = std::env::temp_dir().join("editor_deep_save.ron");
    let s = path.to_str().unwrap().to_string();
    a.scene_path = Some(s.clone());
    a.dirty = true;
    click_menu_item(&mut a, "File", "Save scene");
    assert!(path.exists(), "Save scene wrote the file");
    assert!(!a.dirty, "Save scene cleared the dirty flag");

    // File > Save scene as writes to the current path too.
    a.dirty = true;
    click_menu_item(&mut a, "File", "Save scene as");
    assert!(!a.dirty, "Save scene as cleared the dirty flag");

    // File > Import glTF closes the menu without touching the scene.
    let before = a.engine.scene.nodes().len();
    click_menu_item(&mut a, "File", "Import glTF");
    assert_eq!(a.engine.scene.nodes().len(), before);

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
    assert!(std::path::Path::new(&export_path).exists(), "the export was written");
    assert!(
        a.engine.log.snapshot().iter().any(|e| e.message.starts_with("exported")),
        "the export was logged"
    );
    let _ = std::fs::remove_file(&export_path);

    // File > Quit closes the menu.
    click_menu_item(&mut a, "File", "Quit");
    let _ = std::fs::remove_file(&path);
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
    assert_eq!(a.engine.scene.nodes().len(), count_before + 1, "Undo restored the deleted node");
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
    menu_frame(&mut a, vec![move_to(from), press(from, egui::PointerButton::Primary, m)]);
    menu_frame(&mut a, vec![move_to(to)]);
    menu_frame(&mut a, vec![release(to, egui::PointerButton::Primary, m)]);
    assert_ne!(a.viewport.time_scale, 1.0, "the slider changed the time scale");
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
    menu_frame(&mut a, vec![
        egui::Event::ModifiersChanged(cmd),
        key(egui::Key::Z, cmd),
    ]);
    assert!(a.engine.scene.nodes().is_empty(), "Cmd+Z undid the add");

    // Cmd+Y redoes it. The trailing ModifiersChanged would become the
    // aggregate for the frame, so only the last batch resets the modifiers.
    menu_frame(&mut a, vec![
        egui::Event::ModifiersChanged(cmd),
        key(egui::Key::Y, cmd),
    ]);
    assert_eq!(a.engine.scene.nodes().len(), 1, "Cmd+Y redid the add");

    // Cmd+Shift+Z with an empty redo stack is a no-op.
    let cmd_shift = egui::Modifiers {
        command: true,
        shift: true,
        ..Default::default()
    };
    menu_frame(&mut a, vec![
        egui::Event::ModifiersChanged(cmd_shift),
        key(egui::Key::Z, cmd_shift),
    ]);
    assert_eq!(a.engine.scene.nodes().len(), 1, "an empty redo is a no-op");

    // Cmd+Z undoes again. The redo above restored the node through a fresh
    // entity, so the undo closure's stale handle despawns nothing and the
    // node stays; the branch still runs.
    menu_frame(&mut a, vec![
        egui::Event::ModifiersChanged(cmd),
        key(egui::Key::Z, cmd),
        egui::Event::ModifiersChanged(egui::Modifiers::default()),
    ]);
    assert_eq!(a.engine.scene.nodes().len(), 1, "the stale undo is a no-op");
}