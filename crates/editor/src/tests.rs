//! The ten tests the editor spec requires, run with `cargo test -p editor`.
//!
//! The logic tests (dock layout, undo/redo, inspector rows, hierarchy, console,
//! profiler, content browser, gizmo drag) drive the pure models without a GPU.
//! The offscreen test builds a real engine and runs the headless loop, proving
//! the evidence path writes a non-empty BMP.

use rusty::Engine;
use rusty::asset::server::AssetServer;
use rusty::audio::Clip;
use rusty::ecs::World;
use rusty::jobs::{Log, LogLevel};
use rusty::math::Vec3;
use rusty::reflect::{ComponentDesc, PropertyDesc, TypeKind};
use rusty::scene::SceneGraph;

use crate::Tab;
use crate::app::EditorApp;
use crate::console;
use crate::content;
use crate::gizmo;
use crate::hierarchy;
use crate::inspector;
use crate::profiler_model::{FrameRecord, ProfilerHistory, Scope};
use crate::scene_ops;
use crate::screenshot;
use crate::tab;
use crate::undo::{CAP, Command, CommandStack};
use crate::viewport;

/// Build a small offscreen editor app for the tests that need a full app.
///
/// Construction is serialised. Each app opens its own wgpu 31 engine device and
/// its own wgpu 30 UI device, and the test harness runs tests on several threads
/// by default; three simultaneous device creations segfaulted under lavapipe, the
/// software Vulkan implementation the CI runner falls back to. The lock changes
/// when the devices are built, never what the tests assert.
fn app_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn offscreen_app() -> EditorApp {
    let _guard = app_lock();
    let engine = Engine::new(None, None, 640, 480, 1.0 / 60.0, 2);
    EditorApp::new(engine, (640, 480), true, None)
}

/// Test 1: the dock state starts with the four expected tabs in the expected
/// order, and the full layout holds all seven panels.
#[test]
fn dock_state_starts_with_the_four_expected_tabs_in_order() {
    assert_eq!(
        tab::seed_tabs(),
        vec![Tab::Hierarchy, Tab::Viewport, Tab::Inspector, Tab::Content]
    );
    let dock = tab::build_dock_state();
    let mut present = tab::surface_tabs(&dock);
    present.sort_by_key(|t| t.order());
    assert_eq!(present, tab::all_tabs(), "all seven panels are docked");
    // The four seed tabs are all present in the built dock.
    for seed in tab::seed_tabs() {
        assert!(present.contains(&seed), "{seed:?} is docked");
    }
}

/// Test 2: undo/redo of add node, and the 200-entry cap over 250 operations.
#[test]
fn undo_redo_add_node_and_cap_at_two_hundred() {
    let mut scene = SceneGraph::new();
    let mut world = World::new();
    let mut stack = CommandStack::new();

    let node = scene_ops::add_node(&mut scene, &mut world, &mut stack, "hero", None);
    assert_eq!(scene.nodes().len(), 1);
    assert_eq!(scene.name(node), "hero");

    stack.undo(&mut scene, &mut world);
    assert_eq!(scene.nodes().len(), 0, "undo removed the node");

    stack.redo(&mut scene, &mut world);
    assert_eq!(scene.nodes().len(), 1, "redo restored the node");
    assert_eq!(scene.name(scene.nodes()[0]), "hero");

    // 250 operations cap the stack at 200.
    let mut cap_stack = CommandStack::new();
    for i in 0..250 {
        cap_stack.push(Command::new(format!("op{i}"), |_, _| {}, |_, _| {}));
    }
    assert_eq!(cap_stack.len(), CAP);
    assert_eq!(CAP, 200);
}

/// Test 3: the inspector builds one row per property and the row kinds match
/// the descriptor kinds.
#[test]
fn inspector_rows_match_descriptor_kinds() {
    let desc = ComponentDesc {
        name: "TestComponent",
        type_id: std::any::TypeId::of::<u8>(),
        properties: vec![
            PropertyDesc::new("health", TypeKind::F32)
                .range(0.0, 100.0)
                .step(0.5),
            PropertyDesc::new("alive", TypeKind::Bool),
            PropertyDesc::new("label", TypeKind::String),
        ],
        is_node: false,
    };

    let rows = inspector::build_rows("TestComponent", &desc);
    assert_eq!(rows.len(), 3, "one row per property");
    assert_eq!(rows[0].name, "health");
    assert_eq!(
        rows[0].kind,
        inspector::RowKind::Slider,
        "bounded stepped numeric is a slider"
    );
    assert_eq!(rows[1].name, "alive");
    assert_eq!(rows[1].kind, inspector::RowKind::Checkbox);
    assert_eq!(rows[2].name, "label");
    assert_eq!(rows[2].kind, inspector::RowKind::TextEdit);

    // An unbounded numeric is a drag, and a hidden property is skipped.
    let desc2 = ComponentDesc {
        name: "Other",
        type_id: std::any::TypeId::of::<u8>(),
        properties: vec![
            PropertyDesc::new("speed", TypeKind::F32),
            PropertyDesc::new("secret", TypeKind::F32).hidden(),
        ],
        is_node: false,
    };
    let rows2 = inspector::build_rows("Other", &desc2);
    assert_eq!(rows2.len(), 1, "the hidden property is skipped");
    assert_eq!(rows2[0].kind, inspector::RowKind::Drag);
}

/// Test 4: selecting a node in the hierarchy sets the inspector's selection.
#[test]
fn selecting_a_node_sets_the_inspector_selection() {
    let mut app = offscreen_app();
    let node = scene_ops::add_node(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        "pick",
        None,
    );
    assert_eq!(app.inspector_selection(), None);
    app.select(Some(node));
    assert_eq!(app.inspector_selection(), Some(node));
    // The hierarchy marks the selected node.
    let rows = hierarchy::hierarchy_rows(&app.engine.scene, "", app.selected);
    assert!(rows.iter().any(|r| r.selected && r.entity == node));
}

/// Test 5: renaming a node updates the hierarchy label and the scene.
#[test]
fn renaming_a_node_updates_the_hierarchy_label_and_the_scene() {
    let mut app = offscreen_app();
    let node = scene_ops::add_node(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        "old",
        None,
    );
    assert_eq!(hierarchy::label(&app.engine.scene, node), "old");

    scene_ops::rename_node(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        node,
        "new",
    );
    assert_eq!(app.engine.scene.name(node), "new", "the scene was renamed");
    assert_eq!(
        hierarchy::label(&app.engine.scene, node),
        "new",
        "the label follows"
    );
    let rows = hierarchy::hierarchy_rows(&app.engine.scene, "", app.selected);
    assert!(rows.iter().any(|r| r.entity == node && r.name == "new"));
}

/// Test 6: the console renders the last 50 log entries and filters by level.
#[test]
fn console_renders_the_last_fifty_and_filters_by_level() {
    let log = Log::new(2048);
    for i in 0..60 {
        let level = if i % 3 == 0 {
            LogLevel::Warn
        } else {
            LogLevel::Info
        };
        log.push(level, format!("line {i}"), i as f32);
    }
    assert_eq!(log.len(), 60);

    // Unfiltered: the last 50 entries.
    let view = console::console_view(&log, None, "", true);
    assert_eq!(view.entries.len(), console::VIEW_LIMIT);
    assert_eq!(view.entries.len(), 50);
    assert_eq!(view.entries.last().unwrap().message, "line 59");
    assert_eq!(view.entries.first().unwrap().message, "line 10");

    // Filtered by Warn: only Warn entries within the last 50 window.
    let warned = console::console_view(&log, Some(LogLevel::Warn), "", true);
    assert_ne!(warned.entries, [] as [rusty::jobs::LogEntry; 0]);
    assert!(warned.entries.iter().all(|e| e.level >= LogLevel::Warn));
    // Every warned entry is one of the last 50.
    let window_start = 60 - 50;
    assert!(warned.entries.iter().all(|e| {
        let n: u32 = e
            .message
            .split_whitespace()
            .last()
            .unwrap()
            .parse()
            .unwrap();
        n >= window_start as u32
    }));

    // Search filters by substring.
    let searched = console::console_view(&log, None, "line 5", true);
    assert!(
        searched
            .entries
            .iter()
            .all(|e| e.message.contains("line 5"))
    );
}

/// Test 7: the profiler timeline holds N frames and the average/peak table
/// matches the samples pushed.
#[test]
fn profiler_timeline_holds_n_frames_and_table_matches() {
    let mut history = ProfilerHistory::new(10);
    for frame in 0..25 {
        let mut record = FrameRecord::new(frame, 8.0 + frame as f32);
        record.cpu.push(Scope {
            name: "scene".into(),
            ms: 2.0,
            gpu: false,
        });
        if frame % 2 == 0 {
            record.cpu.push(Scope {
                name: "shadow".into(),
                ms: 4.0,
                gpu: false,
            });
        }
        history.push(record);
    }
    // The timeline holds at most its cap.
    assert_eq!(history.len(), 10);
    assert!(history.len() <= history.cap);

    // The average/peak table matches the samples: "scene" ran in every kept
    // frame at 2 ms, "shadow" in half of them at 4 ms.
    let stats = history.stats();
    let scene = stats.iter().find(|s| s.name == "scene").unwrap();
    assert_eq!(scene.count, 10);
    assert!((scene.average_ms - 2.0).abs() < 1e-4);
    assert!((scene.peak_ms - 2.0).abs() < 1e-4);
    let shadow = stats.iter().find(|s| s.name == "shadow").unwrap();
    assert!(shadow.count > 0 && shadow.count < 10);
    assert!((shadow.average_ms - 4.0).abs() < 1e-4);
    assert!((shadow.peak_ms - 4.0).abs() < 1e-4);
}

/// Test 8: the content browser lists every registered asset and the search box
/// filters.
#[test]
fn content_browser_lists_every_asset_and_search_filters() {
    let mut assets = AssetServer::new();
    assets.add_procedural_texture("rust", rusty::asset::texture::TexId::Rust, 32);
    assets.add_mesh("cube", vec![], vec![], vec![], vec![]);
    assets.add_clip(
        "blaster",
        Clip {
            name: "blaster",
            samples: vec![],
            seconds: 0.0,
        },
    );

    let rows = content::content_rows(&assets, "");
    let names: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
    assert!(names.contains(&"rust"), "the texture is listed");
    assert!(
        names.contains(&"blaster"),
        "the clip is listed by its own name"
    );
    assert!(
        rows.iter().any(|r| r.kind == content::AssetKind::Mesh),
        "the mesh is listed"
    );
    assert_eq!(
        rows.iter()
            .filter(|r| r.kind == content::AssetKind::Texture)
            .count(),
        1
    );

    // The search box filters by case-insensitive substring.
    let filtered = content::content_rows(&assets, "RUST");
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].name, "rust");
    let none = content::content_rows(&assets, "zzz");
    assert_eq!(none, [] as [editor::content::AssetRow; 0]);
}

/// Test 9: dragging the X arrow of a translate gizmo changes the node's
/// position by the drag delta projected onto X, and nothing else.
#[test]
fn gizmo_drag_x_moves_only_x() {
    let mut scene = SceneGraph::new();
    let node = scene.spawn("node");
    scene.set_position(node, Vec3::new(1.0, 2.0, 3.0));
    scene.set_rotation(node, [0.0, 0.0, 0.0, 1.0]);
    scene.set_scale(node, Vec3::new(1.0, 1.0, 1.0));

    // A drag that moves on all three axes; only the X component should land.
    let drag = Vec3::new(4.0, -7.0, 9.0);
    gizmo::apply_translate_drag(&mut scene, node, gizmo::GizmoAxis::X, drag);

    let pos = scene.position(node);
    assert!(
        (pos.x - 5.0).abs() < 1e-4,
        "x moved by the drag's x: {}",
        pos.x
    );
    assert!((pos.y - 2.0).abs() < 1e-4, "y untouched: {}", pos.y);
    assert!((pos.z - 3.0).abs() < 1e-4, "z untouched: {}", pos.z);
    // Rotation and scale are untouched by a translate drag.
    assert_eq!(scene.rotation(node), [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(scene.scale(node), Vec3::new(1.0, 1.0, 1.0));

    // The pure projection matches: only the axis component survives.
    let delta = gizmo::gizmo_translate_delta(gizmo::GizmoAxis::X, drag);
    assert!((delta - Vec3::new(4.0, 0.0, 0.0)).length() < 1e-4);
}

/// Test 10: the offscreen path runs N frames and writes a non-empty BMP.
#[test]
fn offscreen_path_runs_n_frames_and_writes_a_nonempty_bmp() {
    let path = std::env::temp_dir().join("editor_offscreen_test.bmp");
    let _ = std::fs::remove_file(&path);
    let args = crate::Args {
        offscreen: true,
        frames: 5,
        screenshot: Some(path.to_str().unwrap().to_string()),
        scene: None,
        width: 640,
        height: 480,
    };
    let _guard = app_lock();
    crate::run_offscreen(&args);

    assert!(path.exists(), "the screenshot was written");
    let bytes = std::fs::metadata(&path).expect("metadata");
    assert!(bytes.len() > 0, "the BMP is non-empty");
    let contents = std::fs::read(&path).expect("read");
    assert_eq!(&contents[0..2], b"BM", "it is a BMP");
    let _ = std::fs::remove_file(&path);
}

/// The BMP writer produces a valid header for a known image, independent of the
/// GPU path.
#[test]
fn bmp_writer_matches_the_screenshot_module() {
    let width = 4u32;
    let height = 4u32;
    let rgba = vec![128u8; (width * height * 4) as usize];
    let path = std::env::temp_dir().join("editor_bmp_unit.bmp");
    screenshot::write_bmp(path.to_str().unwrap(), width, height, &rgba).expect("written");
    let contents = std::fs::read(&path).expect("read");
    let _ = std::fs::remove_file(&path);
    assert_eq!(&contents[0..2], b"BM");
    let expected = 54 + ((width * 3).div_ceil(4) * 4) * height;
    assert_eq!(contents.len(), expected as usize);
}

/// The viewport's screen-space gizmo pick and drag projection are self-consistent.
#[test]
fn viewport_gizmo_helpers_agree() {
    // A point along the camera's right vector projects to the right of the
    // centre, which is what the gizmo pick relies on.
    let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
    let cam = viewport::OrbitCamera::default();
    let view_proj = cam
        .to_engine_camera(rect.width() / rect.height())
        .view_proj();
    let centre = viewport::project(Vec3::ZERO, &view_proj, rect).expect("centre projects");
    let right = cam.right();
    let right_tip = viewport::project(right, &view_proj, rect).expect("right tip projects");
    assert!(
        right_tip.x > centre.x,
        "the camera's right vector points right on screen: {right_tip:?} vs {centre:?}"
    );

    // A screen drag maps to a world delta along the camera basis.
    let up = right.cross(cam.dir()).normalized();
    let world = viewport::screen_drag_to_world(
        egui::vec2(10.0, 0.0),
        rect,
        cam.distance,
        right,
        up,
        cam.fov_y,
    );
    assert!(world.length() > 0.0);
    // Dragging right moves the world delta along the camera's right vector.
    assert!(world.dot(right) > 0.0);
}
