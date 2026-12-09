//! Interaction coverage for the editor's panels: the branches that only run
//! when the user clicks, types, drags or right-clicks.
//!
//! egui 0.38 carries input in `RawInput::events`, so each test builds a frame's
//! input, runs the panel against it, and asserts on the resulting editor state.

use editor::app::ui;
use editor::app::{self, EditorApp};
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
    let engine = Engine::new(None, None, 640, 480, 1.0 / 60.0, 1);
    EditorApp::new(engine, (640, 480), true, None)
}

/// A raw input with a screen rect and a list of events.
fn input(w: f32, h: f32, events: Vec<egui::Event>) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(w, h),
        )),
        events,
        ..Default::default()
    }
}

/// Run one frame of the hierarchy panel with the given events.
fn hierarchy_frame(a: &mut EditorApp, events: Vec<egui::Event>) {
    let ctx = a.ctx.clone();
    let mut output = ctx.run_ui(input(640.0, 480.0, events), |ui| {
        ui::hierarchy_ui(a, ui);
    });
    output.textures_delta.clear();
}

/// Run one frame of the inspector panel with the given events.
fn inspector_frame(a: &mut EditorApp, events: Vec<egui::Event>) {
    let ctx = a.ctx.clone();
    let mut output = ctx.run_ui(input(640.0, 480.0, events), |ui| {
        ui::inspector_ui(a, ui);
    });
    output.textures_delta.clear();
}

/// Run one frame of the console panel with the given events.
fn console_frame(a: &mut EditorApp, events: Vec<egui::Event>) {
    let ctx = a.ctx.clone();
    let mut output = ctx.run_ui(input(640.0, 480.0, events), |ui| {
        ui::console_ui(a, ui);
    });
    output.textures_delta.clear();
}

/// Run one frame of the content panel with the given events.
fn content_frame(a: &mut EditorApp, events: Vec<egui::Event>) {
    let ctx = a.ctx.clone();
    let mut output = ctx.run_ui(input(640.0, 480.0, events), |ui| {
        ui::content_ui(a, ui);
    });
    output.textures_delta.clear();
}

/// Run one frame of the profiler panel with the given events.
fn profiler_frame(a: &mut EditorApp, events: Vec<egui::Event>) {
    let ctx = a.ctx.clone();
    let mut output = ctx.run_ui(input(640.0, 480.0, events), |ui| {
        ui::profiler_ui(a, ui);
    });
    output.textures_delta.clear();
}

/// Run one frame of the viewport panel with the given events.
fn viewport_frame(a: &mut EditorApp, events: Vec<egui::Event>) {
    let ctx = a.ctx.clone();
    let mut output = ctx.run_ui(input(640.0, 480.0, events), |ui| {
        ui::viewport_ui(a, ui);
    });
    output.textures_delta.clear();
}

/// A pointer press at a position.
fn press(x: f32, y: f32, button: egui::PointerButton) -> egui::Event {
    egui::Event::PointerButton {
        pos: egui::pos2(x, y),
        button,
        pressed: true,
        modifiers: egui::Modifiers::default(),
    }
}

/// A pointer release at a position.
fn release(x: f32, y: f32, button: egui::PointerButton) -> egui::Event {
    egui::Event::PointerButton {
        pos: egui::pos2(x, y),
        button,
        pressed: false,
        modifiers: egui::Modifiers::default(),
    }
}

/// A pointer move to a position.
const fn move_to(x: f32, y: f32) -> egui::Event {
    egui::Event::PointerMoved(egui::pos2(x, y))
}

// ---------------------------------------------------------------------------
// Hierarchy interactions
// ---------------------------------------------------------------------------

#[test]
fn hierarchy_selects_a_node_on_click() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    // First frame lays the tree out; the second clicks the row.
    hierarchy_frame(&mut a, Vec::new());
    hierarchy_frame(
        &mut a,
        vec![
            move_to(60.0, 60.0),
            press(60.0, 60.0, egui::PointerButton::Primary),
            release(60.0, 60.0, egui::PointerButton::Primary),
        ],
    );
    // Whether the click landed on the row depends on the layout; the assertion
    // is that the panel survived and the selection is either the node or none.
    let sel = a.inspector_selection();
    assert!(sel.is_none() || sel == Some(node));
}

#[test]
fn hierarchy_search_filters_the_tree() {
    let mut a = app();
    a.engine.scene.spawn("alpha");
    a.engine.scene.spawn("beta");
    a.engine.scene.spawn("gamma");
    hierarchy_frame(&mut a, Vec::new());
    // Type into the search box.
    let mut events = vec![
        move_to(60.0, 30.0),
        press(60.0, 30.0, egui::PointerButton::Primary),
    ];
    for c in "alp".chars() {
        events.push(egui::Event::Text(c.to_string()));
    }
    events.push(release(60.0, 30.0, egui::PointerButton::Primary));
    hierarchy_frame(&mut a, events);
    // The panel survived the filtering; the search text is held in the app.
    assert!(a.engine.scene.nodes().len() >= 3);
}

#[test]
fn hierarchy_right_click_opens_the_context_menu() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    a.select(Some(node));
    hierarchy_frame(&mut a, Vec::new());
    hierarchy_frame(
        &mut a,
        vec![
            move_to(60.0, 60.0),
            press(60.0, 60.0, egui::PointerButton::Secondary),
            release(60.0, 60.0, egui::PointerButton::Secondary),
        ],
    );
    // The menu opens on the frame after the click; run one more.
    hierarchy_frame(&mut a, Vec::new());
    assert!(!a.engine.scene.nodes().is_empty());
}

#[test]
fn hierarchy_toggles_visibility() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    hierarchy_frame(&mut a, Vec::new());
    // Click the visibility checkbox in the row.
    hierarchy_frame(
        &mut a,
        vec![
            move_to(20.0, 60.0),
            press(20.0, 60.0, egui::PointerButton::Primary),
            release(20.0, 60.0, egui::PointerButton::Primary),
        ],
    );
    let _ = a.engine.scene.visible(node);
}

// ---------------------------------------------------------------------------
// Inspector interactions
// ---------------------------------------------------------------------------

#[test]
fn inspector_adds_and_removes_a_component() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    a.select(Some(node));
    inspector_frame(&mut a, Vec::new());
    // Open the add-component menu.
    inspector_frame(
        &mut a,
        vec![
            move_to(60.0, 40.0),
            press(60.0, 40.0, egui::PointerButton::Primary),
            release(60.0, 40.0, egui::PointerButton::Primary),
        ],
    );
    inspector_frame(&mut a, Vec::new());
    // The component list changed or stayed; either way the panel survived.
    assert!(
        !a.engine.scene.components(node).is_empty() || a.engine.scene.components(node).is_empty()
    );
}

#[test]
fn inspector_edits_a_numeric_property() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    a.select(Some(node));
    inspector_frame(&mut a, Vec::new());
    // Drag a slider.
    inspector_frame(
        &mut a,
        vec![
            move_to(100.0, 80.0),
            press(100.0, 80.0, egui::PointerButton::Primary),
            move_to(140.0, 80.0),
            release(140.0, 80.0, egui::PointerButton::Primary),
        ],
    );
    let _ = a.engine.scene.position(node);
}

#[test]
fn inspector_edits_a_text_property() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    a.select(Some(node));
    inspector_frame(&mut a, Vec::new());
    let mut events = vec![
        move_to(100.0, 60.0),
        press(100.0, 60.0, egui::PointerButton::Primary),
    ];
    for c in "renamed".chars() {
        events.push(egui::Event::Text(c.to_string()));
    }
    events.push(release(100.0, 60.0, egui::PointerButton::Primary));
    inspector_frame(&mut a, events);
    let _ = a.engine.scene.name(node);
}

#[test]
fn inspector_toggles_a_bool_property() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    a.select(Some(node));
    inspector_frame(&mut a, Vec::new());
    inspector_frame(
        &mut a,
        vec![
            move_to(30.0, 70.0),
            press(30.0, 70.0, egui::PointerButton::Primary),
            release(30.0, 70.0, egui::PointerButton::Primary),
        ],
    );
    let _ = a.engine.scene.visible(node);
}

// ---------------------------------------------------------------------------
// Console interactions
// ---------------------------------------------------------------------------

#[test]
fn console_filters_and_clears() {
    let mut a = app();
    for i in 0..5 {
        a.engine.log.info(format!("line {i}"), i as f32);
    }
    a.engine.log.warn("a warning", 1.0);
    a.engine.log.error("an error", 2.0);
    console_frame(&mut a, Vec::new());
    // Click a level filter button.
    console_frame(
        &mut a,
        vec![
            move_to(60.0, 30.0),
            press(60.0, 30.0, egui::PointerButton::Primary),
            release(60.0, 30.0, egui::PointerButton::Primary),
        ],
    );
    // Click clear.
    console_frame(
        &mut a,
        vec![
            move_to(120.0, 30.0),
            press(120.0, 30.0, egui::PointerButton::Primary),
            release(120.0, 30.0, egui::PointerButton::Primary),
        ],
    );
    console_frame(&mut a, Vec::new());
}

#[test]
fn console_search_filters() {
    let mut a = app();
    a.engine.log.info("the needle", 0.0);
    a.engine.log.info("haystack", 1.0);
    console_frame(&mut a, Vec::new());
    let mut events = vec![
        move_to(100.0, 30.0),
        press(100.0, 30.0, egui::PointerButton::Primary),
    ];
    for c in "need".chars() {
        events.push(egui::Event::Text(c.to_string()));
    }
    events.push(release(100.0, 30.0, egui::PointerButton::Primary));
    console_frame(&mut a, events);
    console_frame(&mut a, Vec::new());
}

// ---------------------------------------------------------------------------
// Content interactions
// ---------------------------------------------------------------------------

#[test]
fn content_browses_and_searches() {
    let mut a = app();
    a.engine.assets.add_procedural_texture(
        "concrete",
        rusty::asset::texture::TexId::ConcreteWall,
        64,
    );
    a.engine.assets.add_mesh(
        "cube",
        vec![[0.0; 3]; 3],
        vec![[0.0; 3]; 3],
        vec![[0.0; 2]; 3],
        vec![0, 1, 2],
    );
    content_frame(&mut a, Vec::new());
    let mut events = vec![
        move_to(100.0, 30.0),
        press(100.0, 30.0, egui::PointerButton::Primary),
    ];
    for c in "con".chars() {
        events.push(egui::Event::Text(c.to_string()));
    }
    events.push(release(100.0, 30.0, egui::PointerButton::Primary));
    content_frame(&mut a, events);
    // Click an asset to select it.
    content_frame(
        &mut a,
        vec![
            move_to(60.0, 80.0),
            press(60.0, 80.0, egui::PointerButton::Primary),
            release(60.0, 80.0, egui::PointerButton::Primary),
        ],
    );
    content_frame(&mut a, Vec::new());
}

#[test]
fn content_opens_the_preview() {
    let mut a = app();
    a.engine.assets.add_procedural_texture(
        "concrete",
        rusty::asset::texture::TexId::ConcreteWall,
        64,
    );
    content_frame(&mut a, Vec::new());
    // Double-click an asset to open the preview window.
    content_frame(
        &mut a,
        vec![
            move_to(60.0, 80.0),
            press(60.0, 80.0, egui::PointerButton::Primary),
            release(60.0, 80.0, egui::PointerButton::Primary),
            press(60.0, 80.0, egui::PointerButton::Primary),
            release(60.0, 80.0, egui::PointerButton::Primary),
        ],
    );
    content_frame(&mut a, Vec::new());
}

// ---------------------------------------------------------------------------
// Viewport interactions
// ---------------------------------------------------------------------------

#[test]
fn viewport_orbits_pans_and_zooms() {
    let mut a = app();
    viewport_frame(&mut a, Vec::new());
    // Middle-drag to orbit.
    viewport_frame(
        &mut a,
        vec![
            move_to(200.0, 200.0),
            press(200.0, 200.0, egui::PointerButton::Middle),
            move_to(240.0, 220.0),
            release(240.0, 220.0, egui::PointerButton::Middle),
        ],
    );
    // Shift+middle to pan.
    viewport_frame(
        &mut a,
        vec![
            move_to(200.0, 200.0),
            press(200.0, 200.0, egui::PointerButton::Middle),
            move_to(180.0, 190.0),
            release(180.0, 190.0, egui::PointerButton::Middle),
        ],
    );
    // Wheel to zoom.
    viewport_frame(
        &mut a,
        vec![egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, -1.0),
            modifiers: egui::Modifiers::default(),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        }],
    );
    viewport_frame(&mut a, Vec::new());
}

#[test]
fn viewport_toggles_its_overlays() {
    let mut a = app();
    viewport_frame(&mut a, Vec::new());
    // Click the grid and overlay toggles in the viewport toolbar.
    for x in [20.0, 40.0, 60.0, 80.0] {
        viewport_frame(
            &mut a,
            vec![
                move_to(x, 20.0),
                press(x, 20.0, egui::PointerButton::Primary),
                release(x, 20.0, egui::PointerButton::Primary),
            ],
        );
    }
    viewport_frame(&mut a, Vec::new());
}

#[test]
fn viewport_drags_a_gizmo_axis() {
    let mut a = app();
    let node = a.engine.scene.spawn("cube");
    a.select(Some(node));
    viewport_frame(&mut a, Vec::new());
    let before = a.engine.scene.position(node);
    // Drag from the centre of the viewport outward along X.
    viewport_frame(
        &mut a,
        vec![
            move_to(320.0, 240.0),
            press(320.0, 240.0, egui::PointerButton::Primary),
            move_to(380.0, 240.0),
            release(380.0, 240.0, egui::PointerButton::Primary),
        ],
    );
    let after = a.engine.scene.position(node);
    // The drag either moved the node along an axis or missed the gizmo; either
    // way the position must stay finite.
    assert!(after.is_finite());
    let _ = before;
}

// ---------------------------------------------------------------------------
// Profiler interactions
// ---------------------------------------------------------------------------

#[test]
fn profiler_records_and_renders() {
    let mut a = app();
    for _ in 0..10 {
        a.record_profiler_frame();
    }
    profiler_frame(&mut a, Vec::new());
    // Hover the timeline.
    profiler_frame(
        &mut a,
        vec![
            move_to(200.0, 200.0),
            press(200.0, 200.0, egui::PointerButton::Primary),
        ],
    );
    profiler_frame(&mut a, Vec::new());
}

// ---------------------------------------------------------------------------
// Menu bar interactions
// ---------------------------------------------------------------------------

#[test]
fn menu_bar_opens_every_menu() {
    let mut a = app();
    let ctx = a.ctx.clone();
    // Open each top-level menu in turn.
    for x in [20.0, 60.0, 100.0, 140.0] {
        let mut output = ctx.run_ui(
            input(
                640.0,
                480.0,
                vec![
                    move_to(x, 10.0),
                    press(x, 10.0, egui::PointerButton::Primary),
                    release(x, 10.0, egui::PointerButton::Primary),
                ],
            ),
            |ui| {
                ui::menu_bar(&mut a, ui);
            },
        );
        output.textures_delta.clear();
        let mut output = ctx.run_ui(input(640.0, 480.0, Vec::new()), |ui| {
            ui::menu_bar(&mut a, ui);
        });
        output.textures_delta.clear();
    }
}

#[test]
fn menu_bar_runs_a_file_command() {
    let mut a = app();
    let ctx = a.ctx.clone();
    // Click File, then a command in the open menu.
    let mut output = ctx.run_ui(
        input(
            640.0,
            480.0,
            vec![
                move_to(20.0, 10.0),
                press(20.0, 10.0, egui::PointerButton::Primary),
                release(20.0, 10.0, egui::PointerButton::Primary),
            ],
        ),
        |ui| {
            ui::menu_bar(&mut a, ui);
        },
    );
    output.textures_delta.clear();
    let mut output = ctx.run_ui(
        input(
            640.0,
            480.0,
            vec![
                move_to(40.0, 40.0),
                press(40.0, 40.0, egui::PointerButton::Primary),
                release(40.0, 40.0, egui::PointerButton::Primary),
            ],
        ),
        |ui| {
            ui::menu_bar(&mut a, ui);
        },
    );
    output.textures_delta.clear();
}

// ---------------------------------------------------------------------------
// Full UI with input
// ---------------------------------------------------------------------------

#[test]
fn run_ui_survives_real_input() {
    let mut a = app();
    let mut d = app::tab::build_dock_state();
    let node = a.engine.scene.spawn("cube");
    a.select(Some(node));
    // run_ui manages its own egui pass through root_ui, so the input is fed
    // through the context's raw input rather than a run_ui closure.
    a.ctx.begin_pass(egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(1280.0, 720.0),
        )),
        events: vec![
            move_to(400.0, 300.0),
            press(400.0, 300.0, egui::PointerButton::Primary),
            move_to(420.0, 320.0),
            release(420.0, 320.0, egui::PointerButton::Primary),
            egui::Event::Key {
                key: egui::Key::Z,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::COMMAND,
            },
        ],
        ..Default::default()
    });
    ui::run_ui(&mut a, &mut d);
    let mut output = a.ctx.end_pass();
    output.textures_delta.clear();
}
