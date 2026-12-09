//! The editor's user interface: the menu bar, the docking area and the six
//! panels.
//!
//! [`run_ui`] draws the menu bar across the top and the [`DockArea`] below it.
//! The [`EditorTabViewer`] dispatches each dock tab to its panel function. The
//! panels read and write [`EditorApp`] directly, so selection, undo and the
//! scene stay in one place.

use egui_dock::{DockArea, DockState, TabViewer};
use rusty::ecs::Entity;
use rusty::jobs::LogLevel;
use rusty::math::Vec3;

use crate::app::EditorApp;
use crate::console;
use crate::content;
use crate::gizmo::GizmoMode;
use crate::hierarchy;
use crate::inspector;
use crate::profiler_model::FRAME_BUDGET_MS;
// `super::tab` resolves to the crate root's `tab` module in the binary and to
// `crate::app::tab` when this file is compiled as part of the library surface.
use super::tab::Tab;
use crate::viewport;

/// Run one frame of the editor UI: the menu bar across the top, the docking
/// area below it.
pub fn run_ui(app: &mut EditorApp, dock: &mut DockState<Tab>) {
    let ctx = app.ctx.clone();
    ctx.root_ui(|ui| {
        egui::Panel::top("menu_bar").show(ui, |ui| menu_bar(app, ui));
        egui::CentralPanel::default().show(ui, |ui| {
            let viewer = &mut EditorTabViewer { app };
            DockArea::new(dock)
                .style(egui_dock::Style::from_egui(ui.style().as_ref()))
                .show_inside(ui, viewer);
        });
    });
    // The preview window floats above the docking area when open.
    if app.preview_open
        && let Some(handle) = app.preview_texture
    {
        egui::Window::new("Texture preview")
            .open(&mut app.preview_open)
            .show(&ctx, |ui| {
                if let Some(data) = app.engine.assets.texture(handle) {
                    let image = egui::ColorImage::from_rgba_unmultiplied(
                        [data.width as usize, data.height as usize],
                        &data.rgba,
                    );
                    let tex = ui
                        .ctx()
                        .load_texture("preview", image, egui::TextureOptions::LINEAR);
                    ui.image(&tex);
                } else {
                    ui.label("preview unavailable");
                }
            });
    }
}

/// The tab viewer that dispatches each dock tab to its panel.
pub struct EditorTabViewer<'a> {
    /// The application every panel reads and writes.
    pub app: &'a mut EditorApp,
}

impl TabViewer for EditorTabViewer<'_> {
    type Tab = Tab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::unique(tab.title())
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        tab.title().into()
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match *tab {
            Tab::Hierarchy => hierarchy_ui(self.app, ui),
            Tab::Viewport => viewport_ui(self.app, ui),
            Tab::Inspector => inspector_ui(self.app, ui),
            Tab::Content => content_ui(self.app, ui),
            Tab::Console => console_ui(self.app, ui),
            Tab::Profiler => profiler_ui(self.app, ui),
        }
    }
}

/// The menu bar: File, Edit, View and Play menus, plus the undo/redo shortcuts.
pub fn menu_bar(app: &mut EditorApp, ui: &mut egui::Ui) {
    // Undo/redo shortcuts, checked before the menus so they work anywhere.
    let undo_requested =
        ui.input(|i| i.key_pressed(egui::Key::Z) && i.modifiers.command && !i.modifiers.shift);
    let redo_requested = ui.input(|i| {
        (i.key_pressed(egui::Key::Z) && i.modifiers.command && i.modifiers.shift)
            || (i.key_pressed(egui::Key::Y) && i.modifiers.command)
    });
    if undo_requested {
        app.undo();
    }
    if redo_requested {
        app.redo();
    }

    ui.horizontal(|ui| {
        ui.menu_button("File", |ui| {
            if ui.button("New").clicked() {
                app.new_scene();
                ui.close();
            }
            if ui.button("Open scene (RON)").clicked() {
                app.engine
                    .log
                    .info("open scene requested", app.engine.clock.time.elapsed);
                ui.close();
            }
            if ui.button("Save scene").clicked() {
                let _ = app.save_scene(None);
                ui.close();
            }
            if ui.button("Save scene as").clicked() {
                let _ = app.save_scene(None);
                ui.close();
            }
            if ui.button("Import glTF").clicked() {
                ui.close();
            }
            if ui.button("Export selected as glTF").clicked() {
                if let Some(e) = app.selected {
                    let json = crate::gltf_export::export_gltf(&app.engine.scene, e);
                    let path = format!("selected_{}.gltf", e.index);
                    let _ = std::fs::write(&path, json);
                    app.engine
                        .log
                        .info(format!("exported {path}"), app.engine.clock.time.elapsed);
                }
                ui.close();
            }
            ui.separator();
            if ui.button("Quit").clicked() {
                ui.close();
            }
        });
        ui.menu_button("Edit", |ui| {
            if ui
                .add_enabled(!app.undo.is_empty(), egui::Button::new(undo_label(app)))
                .clicked()
            {
                app.undo();
                ui.close();
            }
            if ui
                .add_enabled(!app.undo.redo_len() > 0, egui::Button::new(redo_label(app)))
                .clicked()
            {
                app.redo();
                ui.close();
            }
            ui.separator();
            if ui.button("Duplicate").clicked() {
                if let Some(e) = app.selected {
                    let copy = crate::scene_ops::duplicate_node(
                        &mut app.engine.scene,
                        &mut app.engine.world,
                        &mut app.undo,
                        e,
                    );
                    app.select(Some(copy));
                    app.dirty = true;
                }
                ui.close();
            }
            if ui.button("Delete").clicked() {
                if let Some(e) = app.selected {
                    crate::scene_ops::delete_node(
                        &mut app.engine.scene,
                        &mut app.engine.world,
                        &mut app.undo,
                        e,
                    );
                    app.select(None);
                    app.dirty = true;
                }
                ui.close();
            }
            if ui.button("Select all").clicked() {
                if let Some(first) = app.engine.scene.nodes().first().copied() {
                    app.select(Some(first));
                }
                ui.close();
            }
            if ui.button("Deselect").clicked() {
                app.select(None);
                ui.close();
            }
        });
        ui.menu_button("View", |ui| {
            ui.checkbox(&mut app.viewport.show_grid, "Grid");
            ui.checkbox(&mut app.viewport.show_gizmos, "Gizmos");
            ui.checkbox(&mut app.viewport.show_overlays, "Overlays");
            ui.checkbox(&mut app.viewport.show_wireframe, "Wireframe");
            ui.checkbox(&mut app.viewport.show_triad, "Axis triad");
        });
        ui.menu_button("Play", |ui| {
            if ui.button("Play").clicked() {
                app.viewport.playing = true;
                ui.close();
            }
            if ui.button("Pause").clicked() {
                app.viewport.playing = false;
                ui.close();
            }
            if ui.button("Step").clicked() {
                app.engine.simulate(app.engine.step);
                ui.close();
            }
            if ui.button("Stop").clicked() {
                app.viewport.playing = false;
                app.engine.clock.time.set_paused(true);
                ui.close();
            }
            ui.separator();
            ui.label("Time scale");
            ui.add(egui::Slider::new(&mut app.viewport.time_scale, 0.0..=4.0));
        });
    });
}

/// The label of the undo menu entry.
pub fn undo_label(app: &EditorApp) -> String {
    match app.undo.undo_label() {
        Some(label) => format!("Undo {label}"),
        None => "Undo".to_string(),
    }
}

/// The label of the redo menu entry.
pub fn redo_label(app: &EditorApp) -> String {
    match app.undo.redo_label() {
        Some(label) => format!("Redo {label}"),
        None => "Redo".to_string(),
    }
}

// ---------------------------------------------------------------------------
// Hierarchy
// ---------------------------------------------------------------------------

/// The hierarchy panel: a search box over a tree of scene nodes with visibility
/// toggles, selection, rename on double click, a right-click menu and drag to
/// reparent.
pub fn hierarchy_ui(app: &mut EditorApp, ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        ui.label("Search");
        ui.add(egui::TextEdit::singleline(&mut app.hierarchy_search).hint_text("filter by name"));
    });
    ui.separator();

    let rows = hierarchy::hierarchy_rows(&app.engine.scene, &app.hierarchy_search, app.selected);
    if rows.is_empty() {
        ui.label("No nodes.");
        return;
    }

    let mut delete_target = None;
    let mut duplicate_target = None;
    let mut rename_target = None;
    let mut add_child_target = None;
    let mut reparent: Option<(Entity, Entity)> = None;

    egui::ScrollArea::vertical().show(ui, |ui| {
        for row in rows {
            let response = ui.allocate_response(
                egui::vec2(ui.available_width(), 18.0),
                egui::Sense::click_and_drag(),
            );
            let rect = response.rect;
            let indent = 12.0 * row.depth as f32;

            // Visibility toggle.
            let eye_rect = egui::Rect::from_min_size(rect.min, egui::vec2(16.0, rect.height()));
            let eye_response = ui.put(eye_rect, egui::Button::new(visibility_glyph(row.visible)));
            if eye_response.clicked() {
                crate::scene_ops::set_visible(
                    &mut app.engine.scene,
                    &mut app.engine.world,
                    &mut app.undo,
                    row.entity,
                    !row.visible,
                );
                app.dirty = true;
            }

            // Selection and rename-on-double-click.
            let text_rect = egui::Rect::from_min_max(
                egui::pos2(rect.min.x + indent + 18.0, rect.min.y),
                egui::pos2(rect.max.x, rect.max.y),
            );
            let label_response = ui.put(
                text_rect,
                egui::Label::new(hierarchy::label(&app.engine.scene, row.entity)).selectable(true),
            );
            if label_response.clicked() {
                app.select(Some(row.entity));
            }
            if label_response.double_clicked() {
                app.renaming = Some(row.entity);
                app.rename_buf = app.engine.scene.name(row.entity);
            }

            // The eye button and the name label tile the row from edge to edge, so
            // egui hands the pointer to one of them and never to the row's own
            // allocation. Every row interaction therefore reads from whichever of
            // the two owns the pointer this frame.
            //
            // The drop target uses `contains_pointer`, not `hovered`: while a drag
            // is active egui reports the *dragged* widget as hovered, so `hovered`
            // would pin the drop target to the row the drag started on.
            let pointer_inside =
                eye_response.contains_pointer() || label_response.contains_pointer();
            let drag_started = eye_response.drag_started() || label_response.drag_started();
            let drag_stopped = eye_response.drag_stopped() || label_response.drag_stopped();
            let secondary_clicked =
                eye_response.secondary_clicked() || label_response.secondary_clicked();

            // Drag to reparent: this row is the drag source when its drag starts,
            // and the drop target is whichever row is hovered when the drag ends.
            if drag_started {
                app.drag_source = Some(row.entity);
                app.drag_hover = Some(row.entity);
            }
            if app.drag_source.is_some() && pointer_inside {
                app.drag_hover = Some(row.entity);
            }
            if drag_stopped {
                if let Some(source) = app.drag_source
                    && let Some(target) = app.drag_hover
                    && source != target
                {
                    reparent = Some((source, target));
                }
                app.drag_source = None;
                app.drag_hover = None;
            }

            // Right click opens the context menu for this row.
            if secondary_clicked {
                app.select(Some(row.entity));
                app.hierarchy_menu = Some(row.entity);
            }

            // Highlight the drop target during a drag.
            if app.drag_source.is_some()
                && app.drag_hover == Some(row.entity)
                && row.entity != app.drag_source.unwrap()
            {
                ui.painter().rect_stroke(
                    rect,
                    egui::CornerRadius::same(2),
                    egui::Stroke::new(1.0, egui::Color32::from_rgb(120, 200, 250)),
                    egui::StrokeKind::Middle,
                );
            }
        }
    });

    // Context menu for the right-clicked row.
    if let Some(entity) = app.hierarchy_menu {
        let action = ui
            .horizontal(|ui| {
                ui.label(format!("{}:", app.engine.scene.name(entity)));
                let mut action = None;
                if ui.button("Add child").clicked() {
                    action = Some(("add", entity));
                }
                if ui.button("Delete").clicked() {
                    action = Some(("delete", entity));
                }
                if ui.button("Duplicate").clicked() {
                    action = Some(("duplicate", entity));
                }
                if ui.button("Rename").clicked() {
                    action = Some(("rename", entity));
                }
                if ui.button("×").clicked() {
                    action = Some(("close", entity));
                }
                action
            })
            .inner;
        match action {
            Some(("add", entity)) => add_child_target = Some(entity),
            Some(("delete", entity)) => delete_target = Some(entity),
            Some(("duplicate", entity)) => duplicate_target = Some(entity),
            Some(("rename", entity)) => rename_target = Some(entity),
            Some(("close", _)) => app.hierarchy_menu = None,
            _ => {}
        }
        if action.is_none() && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            app.hierarchy_menu = None;
        }
    }

    // Rename editor, shown when a node is being renamed.
    if let Some(entity) = app.renaming {
        let mut buf = app.rename_buf.clone();
        let response = ui.horizontal(|ui| {
            ui.label("Rename");
            ui.text_edit_singleline(&mut buf);
            if ui.button("OK").clicked() {
                crate::scene_ops::rename_node(
                    &mut app.engine.scene,
                    &mut app.engine.world,
                    &mut app.undo,
                    entity,
                    &buf,
                );
                app.dirty = true;
                app.renaming = None;
            }
        });
        if response.response.clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            app.renaming = None;
        }
        app.rename_buf = buf;
    }

    if let Some((source, target)) = reparent {
        crate::scene_ops::reparent_node(
            &mut app.engine.scene,
            &mut app.engine.world,
            &mut app.undo,
            source,
            Some(target),
        );
        app.dirty = true;
    }
    if let Some(entity) = delete_target {
        crate::scene_ops::delete_node(
            &mut app.engine.scene,
            &mut app.engine.world,
            &mut app.undo,
            entity,
        );
        if app.selected == Some(entity) {
            app.select(None);
        }
        app.dirty = true;
    }
    if let Some(entity) = duplicate_target {
        let copy = crate::scene_ops::duplicate_node(
            &mut app.engine.scene,
            &mut app.engine.world,
            &mut app.undo,
            entity,
        );
        app.select(Some(copy));
        app.dirty = true;
    }
    if let Some(entity) = rename_target {
        app.renaming = Some(entity);
        app.rename_buf = app.engine.scene.name(entity);
        app.hierarchy_menu = None;
    }
    if let Some(parent) = add_child_target {
        let child = crate::scene_ops::add_node(
            &mut app.engine.scene,
            &mut app.engine.world,
            &mut app.undo,
            "Child",
            Some(parent),
        );
        app.select(Some(child));
        app.dirty = true;
        app.hierarchy_menu = None;
    }
}

/// The glyph drawn in the visibility toggle.
const fn visibility_glyph(visible: bool) -> &'static str {
    if visible {
        "\u{1F441}"
    } else {
        "\u{1F441}\u{200D}\u{1F5E1}"
    }
}

// ---------------------------------------------------------------------------
// Inspector
// ---------------------------------------------------------------------------

/// The inspector panel: every component of the selected node, one row per
/// property, an add-component menu and a remove button per component.
pub fn inspector_ui(app: &mut EditorApp, ui: &mut egui::Ui) {
    let Some(entity) = app.selected else {
        ui.label("Nothing selected.");
        return;
    };
    if !app.engine.scene.contains(entity) {
        ui.label("Selected node no longer exists.");
        return;
    }

    ui.label(format!("Node: {}", app.engine.scene.name(entity)));
    ui.separator();

    let mut remove_target = None;
    let mut add_target = None;

    let components = inspector::component_names(&app.engine.scene, entity);
    if components.is_empty() {
        ui.label("No components.");
    }
    for component in &components {
        let Some(desc) = app.engine.registry.desc_of(component) else {
            ui.label(format!("{component} (unregistered)"));
            continue;
        };
        let header = ui.horizontal(|ui| {
            ui.strong(component);
            if ui.small_button("−").clicked() {
                remove_target = Some(component.clone());
            }
        });
        let _ = header;

        let rows = inspector::build_rows(component, desc);
        for row in rows {
            property_row(app, ui, entity, component, &row);
        }
        ui.add_space(4.0);
    }

    ui.separator();
    ui.menu_button("+ Add Component", |ui| {
        for desc in app.engine.registry.all() {
            if ui.button(desc.name).clicked() {
                add_target = Some(desc.name.to_string());
                ui.close();
            }
        }
    });

    if let Some(component) = remove_target {
        let new_entity = inspector::component_names(&app.engine.scene, entity);
        let _ = new_entity;
        let result = crate::scene_ops::remove_component(
            &mut app.engine.scene,
            &mut app.engine.world,
            &mut app.undo,
            entity,
            &component,
        );
        app.select(Some(result));
        app.dirty = true;
    }
    if let Some(component) = add_target
        && inspector::add_default(app, entity, &component)
    {
        app.dirty = true;
    }
}

/// Draw one property row, dispatching on its kind.
fn property_row(
    app: &mut EditorApp,
    ui: &mut egui::Ui,
    entity: rusty::ecs::Entity,
    component: &str,
    row: &inspector::PropRow,
) {
    let registry = &app.engine.registry;
    ui.horizontal(|ui| {
        ui.add(egui::Label::new(&row.name).wrap_mode(egui::TextWrapMode::Truncate));
        let desc = &row.desc;
        match row.kind {
            inspector::RowKind::Checkbox => {
                let mut value = inspector::get_bool_prop(
                    &app.engine.scene,
                    registry,
                    entity,
                    component,
                    row.index,
                );
                if ui.checkbox(&mut value, "").changed() {
                    inspector::set_bool_prop(
                        &mut app.engine.scene,
                        &mut app.engine.world,
                        &mut app.undo,
                        registry,
                        entity,
                        component,
                        row.index,
                        value,
                    );
                    app.dirty = true;
                }
            }
            inspector::RowKind::Combo => {
                let current = inspector::get_string_prop(
                    &app.engine.scene,
                    registry,
                    entity,
                    component,
                    row.index,
                );
                let mut current = current;
                egui::ComboBox::from_id_salt(("combo", component, row.index))
                    .selected_text(&current)
                    .show_ui(ui, |ui| {
                        for variant in desc.variants {
                            if ui.selectable_label(current == *variant, *variant).clicked() {
                                inspector::set_string_prop(
                                    &mut app.engine.scene,
                                    &mut app.engine.world,
                                    &mut app.undo,
                                    registry,
                                    entity,
                                    component,
                                    row.index,
                                    variant,
                                );
                                app.dirty = true;
                                current = variant.to_string();
                            }
                        }
                    });
            }
            inspector::RowKind::TextEdit => {
                let mut value = inspector::get_string_prop(
                    &app.engine.scene,
                    registry,
                    entity,
                    component,
                    row.index,
                );
                if ui.text_edit_singleline(&mut value).lost_focus() {
                    inspector::set_string_prop(
                        &mut app.engine.scene,
                        &mut app.engine.world,
                        &mut app.undo,
                        registry,
                        entity,
                        component,
                        row.index,
                        &value,
                    );
                    app.dirty = true;
                }
            }
            inspector::RowKind::Drag | inspector::RowKind::Slider => {
                let mut value = inspector::get_float_prop(
                    &app.engine.scene,
                    registry,
                    entity,
                    component,
                    row.index,
                ) as f32;
                let changed = if row.kind == inspector::RowKind::Slider && desc.max > desc.min {
                    ui.add(egui::Slider::new(
                        &mut value,
                        desc.min as f32..=desc.max as f32,
                    ))
                    .changed()
                } else {
                    ui.add(egui::DragValue::new(&mut value).speed(if desc.step > 0.0 {
                        desc.step as f32
                    } else {
                        0.01
                    }))
                    .changed()
                };
                if changed {
                    inspector::set_float_prop(
                        &mut app.engine.scene,
                        &mut app.engine.world,
                        &mut app.undo,
                        registry,
                        entity,
                        component,
                        row.index,
                        f64::from(value),
                    );
                    app.dirty = true;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Viewport
// ---------------------------------------------------------------------------

/// The viewport panel: a toolbar over the engine's rendered texture, with camera
/// and gizmo input and an axis triad in the corner.
pub fn viewport_ui(app: &mut EditorApp, ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        for mode in [GizmoMode::Translate, GizmoMode::Rotate, GizmoMode::Scale] {
            if ui
                .selectable_label(app.viewport.mode == mode, mode.label())
                .clicked()
            {
                app.viewport.mode = mode;
            }
        }
        ui.separator();
        if ui
            .button(if app.viewport.playing {
                "Pause"
            } else {
                "Play"
            })
            .clicked()
        {
            app.viewport.playing = !app.viewport.playing;
        }
        if ui.button("Step").clicked() {
            app.engine.simulate(app.engine.step);
        }
        ui.separator();
        ui.label("Time");
        ui.add(egui::Slider::new(&mut app.viewport.time_scale, 0.0..=4.0).text("scale"));
        ui.separator();
        ui.checkbox(&mut app.viewport.show_grid, "Grid");
        ui.checkbox(&mut app.viewport.show_gizmos, "Gizmos");
        ui.checkbox(&mut app.viewport.show_overlays, "Overlays");
        ui.checkbox(&mut app.viewport.show_wireframe, "Wire");
        ui.checkbox(&mut app.viewport.fly_mode, "Fly");
    });

    let rect = ui.available_rect_before_wrap();
    let id = egui::Id::unique("viewport_panel");
    let response = ui.interact(rect, id, egui::Sense::click_and_drag());
    if let Some(handle) = app.viewport_tex.as_ref() {
        ui.put(
            rect,
            egui::Image::from_texture(handle).fit_to_exact_size(rect.size()),
        );
    } else {
        ui.put(rect, egui::Label::new("viewport warming up"));
    }

    handle_viewport_input(app, ui, &response, rect);
    if app.viewport.show_triad {
        draw_triad(app, ui, rect);
    }
}

/// Handle camera and gizmo input over the viewport rectangle.
fn handle_viewport_input(
    app: &mut EditorApp,
    ui: &mut egui::Ui,
    response: &egui::Response,
    rect: egui::Rect,
) {
    if !response.hovered() && app.viewport.drag.is_none() {
        return;
    }

    // Wheel zoom.
    let scroll = ui.input(|i| i.smooth_scroll_delta().y);
    if scroll != 0.0 && response.hovered() {
        let factor = if scroll > 0.0 { 1.1 } else { 1.0 / 1.1 };
        app.viewport.camera.zoom(factor);
    }

    // Middle mouse: orbit, or pan with shift held.
    let middle =
        response.dragged() && ui.input(|i| i.pointer.button_down(egui::PointerButton::Middle));
    if middle {
        let delta = ui.input(|i| {
            i.pointer
                .press_origin()
                .and_then(|o| i.pointer.latest_pos().map(|p| p - o))
        });
        if let Some(delta) = delta {
            if ui.input(|i| i.modifiers.shift) {
                app.viewport.camera.pan(-delta.x * 0.01, delta.y * 0.01);
            } else {
                app.viewport.camera.orbit(-delta.x * 0.01, -delta.y * 0.01);
            }
        }
    }

    // WASD fly when the viewport has focus.
    if app.viewport.fly_mode && response.hovered() {
        let mut forward = 0.0;
        let mut right = 0.0;
        let mut up = 0.0;
        ui.input(|i| {
            if i.key_down(egui::Key::W) {
                forward += 1.0;
            }
            if i.key_down(egui::Key::S) {
                forward -= 1.0;
            }
            if i.key_down(egui::Key::D) {
                right += 1.0;
            }
            if i.key_down(egui::Key::A) {
                right -= 1.0;
            }
            if i.key_down(egui::Key::E) {
                up += 1.0;
            }
            if i.key_down(egui::Key::Q) {
                up -= 1.0;
            }
        });
        if forward != 0.0 || right != 0.0 || up != 0.0 {
            let speed = app.viewport.camera.distance * 0.02;
            app.viewport
                .camera
                .fly(forward * speed, right * speed, up * speed);
        }
    }

    // Left mouse: gizmo drag.
    if let Some(cursor) = ui.input(|i| i.pointer.latest_pos()) {
        if response.clicked() && app.selected.is_some() {
            let view_proj = app
                .viewport
                .camera
                .to_engine_camera(rect.width() / rect.height().max(1.0))
                .view_proj();
            let center_world = app.selected_center();
            if let Some(center_screen) = viewport::project(center_world, &view_proj, rect)
                && let Some(axis) =
                    viewport::pick_gizmo_axis(cursor, center_screen, &view_proj, rect, 24.0)
                && let Some(entity) = app.selected
            {
                let scene = &app.engine.scene;
                app.viewport.drag = Some(crate::gizmo::GizmoDrag {
                    axis,
                    mode: app.viewport.mode,
                    entity,
                    start_position: scene.position(entity),
                    start_rotation: scene.rotation(entity),
                    start_scale: scene.scale(entity),
                });
            }
        }
        if let Some(drag) = app.viewport.drag {
            if response.dragged()
                || ui.input(|i| i.pointer.button_down(egui::PointerButton::Primary))
            {
                // Accumulate the drag; committed on release.
                let delta = ui.input(|i| i.pointer.press_origin().map_or_default(|o| cursor - o));
                let right = app.viewport.camera.right();
                let up = right.cross(app.viewport.camera.dir()).normalized();
                let world_delta = viewport::screen_drag_to_world(
                    delta,
                    rect,
                    app.viewport.camera.distance,
                    right,
                    up,
                    app.viewport.camera.fov_y,
                );
                let angle = delta.x * 0.01;
                let scale_factor = delta.y.mul_add(-0.01, 1.0);
                // Show the live drag by writing it straight to the scene.
                let mut scene =
                    std::mem::replace(&mut app.engine.scene, rusty::scene::SceneGraph::new());
                viewport::commit_gizmo_drag(
                    &mut scene,
                    &mut app.engine.world,
                    &mut app.undo,
                    &drag,
                    world_delta,
                    angle,
                    scale_factor,
                );
                app.engine.scene = scene;
            } else {
                // Release: the drag is already applied; push one undo entry by
                // re-committing through the scene ops is unnecessary, so just clear.
                app.viewport.drag = None;
            }
        }
    }
}

/// Draw the axis triad in the corner of the viewport.
fn draw_triad(app: &EditorApp, ui: &mut egui::Ui, rect: egui::Rect) {
    let cam = app
        .viewport
        .camera
        .to_engine_camera(rect.width() / rect.height().max(1.0));
    let view_proj = cam.view_proj();
    let origin = egui::pos2(rect.max.x - 60.0, rect.max.y - 60.0);
    let scale = 40.0;
    let paint = ui.painter_at(egui::Rect::from_min_size(rect.min, egui::vec2(80.0, 80.0)));
    for (axis, color) in [
        (Vec3::X, egui::Color32::from_rgb(230, 80, 80)),
        (Vec3::Y, egui::Color32::from_rgb(90, 230, 90)),
        (Vec3::Z, egui::Color32::from_rgb(100, 150, 250)),
    ] {
        let tip = view_proj.transform_point(axis * 1.0);
        let dir = egui::vec2(tip.x, -tip.y);
        let end = origin + dir * scale;
        paint.line_segment([origin, end], egui::Stroke::new(2.0, color));
    }
}

// ---------------------------------------------------------------------------
// Content browser
// ---------------------------------------------------------------------------

/// The content browser: a search box over every registered asset, import
/// buttons and a texture preview on double click.
pub fn content_ui(app: &mut EditorApp, ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        ui.label("Search");
        ui.add(egui::TextEdit::singleline(&mut app.content_search).hint_text("filter assets"));
    });
    ui.horizontal(|ui| {
        ui.label("Import from");
        ui.add(egui::TextEdit::singleline(&mut app.import_path).hint_text("path"));
        if ui.button("Import PNG").clicked() {
            match content::import_png(&mut app.engine.assets, &app.import_path) {
                Ok(handle) => {
                    app.engine.log.info(
                        format!("imported texture {}", app.engine.assets.name_of(handle)),
                        app.engine.clock.time.elapsed,
                    );
                }
                Err(e) => app.engine.log.error(e, app.engine.clock.time.elapsed),
            }
        }
        if ui.button("Import glTF").clicked() {
            match content::import_gltf(
                &mut app.engine.assets,
                &mut app.engine.scene,
                &mut app.engine.world,
                &app.import_path,
            ) {
                Ok(node) => {
                    app.select(Some(node));
                    app.dirty = true;
                    app.engine.log.info(
                        format!("imported glTF node {}", app.engine.scene.name(node)),
                        app.engine.clock.time.elapsed,
                    );
                }
                Err(e) => app.engine.log.error(e, app.engine.clock.time.elapsed),
            }
        }
    });
    ui.separator();

    let rows = content::content_rows(&app.engine.assets, &app.content_search);
    if rows.is_empty() {
        ui.label("No assets.");
        return;
    }
    let mut preview = None;
    let mut spawn = None;
    egui::ScrollArea::vertical().show(ui, |ui| {
        for row in rows {
            let response =
                ui.selectable_label(false, format!("{} [{}]", row.name, row.kind.label()));
            if response.double_clicked()
                && let Some(handle) = row.texture
            {
                preview = Some(handle);
            }
            if response.clicked()
                && let Some(mesh) = row.mesh
            {
                spawn = Some(mesh);
            }
        }
    });
    if let Some(handle) = preview {
        app.preview_texture = Some(handle);
        app.preview_open = true;
    }
    if let Some(mesh) = spawn {
        // Drag a mesh onto the viewport to spawn it: clicking spawns a node that
        // references the mesh.
        let node = crate::scene_ops::add_node(
            &mut app.engine.scene,
            &mut app.engine.world,
            &mut app.undo,
            &format!("mesh_{}", mesh.0),
            None,
        );
        app.engine.scene.set_component(
            node,
            "MeshHandle",
            &format!("(mesh: {}, material: 0)", mesh.0),
        );
        app.select(Some(node));
        app.dirty = true;
    }
}

// ---------------------------------------------------------------------------
// Console
// ---------------------------------------------------------------------------

/// The console panel: the last entries colour-coded by level, with a level
/// filter, a search box, a clear button and an autoscroll toggle.
pub fn console_ui(app: &mut EditorApp, ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        ui.label("Level");
        egui::ComboBox::from_id_salt("console_level")
            .selected_text(match app.console_min_level {
                None => "All",
                Some(level) => level.label(),
            })
            .show_ui(ui, |ui| {
                if ui
                    .selectable_label(app.console_min_level.is_none(), "All")
                    .clicked()
                {
                    app.console_min_level = None;
                }
                for level in [
                    LogLevel::Trace,
                    LogLevel::Info,
                    LogLevel::Warn,
                    LogLevel::Error,
                ] {
                    if ui
                        .selectable_label(app.console_min_level == Some(level), level.label())
                        .clicked()
                    {
                        app.console_min_level = Some(level);
                    }
                }
            });
        ui.label("Search");
        ui.add(egui::TextEdit::singleline(&mut app.console_search).hint_text("filter"));
        if ui.button("Clear").clicked() {
            app.engine.log.clear();
        }
        ui.checkbox(&mut app.console_autoscroll, "Autoscroll");
    });
    ui.separator();

    let view = console::console_view(
        &app.engine.log,
        app.console_min_level,
        &app.console_search,
        app.console_autoscroll,
    );
    let mut scroll = egui::ScrollArea::vertical();
    if view.autoscroll {
        // Jump to the bottom so the newest line stays in view.
        scroll = scroll.vertical_scroll_offset(f32::MAX);
    }
    scroll.show(ui, |ui| {
        for entry in &view.entries {
            let color = egui::Color32::from_rgba_unmultiplied(
                (console::level_color(entry.level)[0] * 255.0) as u8,
                (console::level_color(entry.level)[1] * 255.0) as u8,
                (console::level_color(entry.level)[2] * 255.0) as u8,
                255,
            );
            ui.horizontal(|ui| {
                ui.colored_label(color, format!("{:>5}", entry.level.label()));
                ui.colored_label(color, &entry.message);
            });
        }
    });
}

// ---------------------------------------------------------------------------
// Profiler
// ---------------------------------------------------------------------------

/// The profiler panel: a stacked-bar timeline, an average/peak table and a
/// frame-time graph with a 16 ms budget line.
pub fn profiler_ui(app: &mut EditorApp, ui: &mut egui::Ui) {
    ui.label(format!(
        "Frames held: {} / {}   Peak frame: {:.2} ms",
        app.profiler.len(),
        app.profiler.cap,
        app.profiler.peak_frame_ms()
    ));
    ui.separator();

    // Timeline: stacked bars, one column per frame.
    let timeline_height = 120.0;
    let (rect, _response) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), timeline_height),
        egui::Sense::hover(),
    );
    let paint = ui.painter_at(rect);
    let frame_count = app.profiler.len().max(1);
    let column_width = rect.width() / frame_count as f32;
    let max_ms = app
        .profiler
        .frames
        .iter()
        .map(|f| f.cpu.iter().map(|s| s.ms).sum::<f32>())
        .fold(0.0f32, f32::max)
        .max(1.0);
    let palette = [
        egui::Color32::from_rgb(90, 160, 240),
        egui::Color32::from_rgb(240, 160, 90),
        egui::Color32::from_rgb(120, 220, 120),
        egui::Color32::from_rgb(220, 120, 200),
        egui::Color32::from_rgb(220, 220, 120),
    ];
    for (i, frame) in app.profiler.frames.iter().enumerate() {
        let x = (i as f32).mul_add(column_width, rect.min.x);
        let mut y = rect.max.y;
        for (s, scope) in frame.cpu.iter().enumerate() {
            let h = (scope.ms / max_ms) * rect.height();
            let color = palette[s % palette.len()];
            paint.rect_filled(
                egui::Rect::from_min_size(
                    egui::pos2(x, y - h),
                    egui::vec2(column_width.max(1.0), h),
                ),
                egui::CornerRadius::ZERO,
                color,
            );
            y -= h;
        }
    }

    ui.separator();
    // Average/peak table.
    egui::ScrollArea::vertical()
        .max_height(160.0)
        .show(ui, |ui| {
            egui::Grid::new("profiler_table")
                .striped(true)
                .show(ui, |ui| {
                    ui.strong("Scope");
                    ui.strong("Avg ms");
                    ui.strong("Peak ms");
                    ui.strong("Count");
                    ui.end_row();
                    for stat in app.profiler.stats() {
                        ui.label(&stat.name);
                        ui.label(format!("{:.3}", stat.average_ms));
                        ui.label(format!("{:.3}", stat.peak_ms));
                        ui.label(stat.count.to_string());
                        ui.end_row();
                    }
                });
        });

    ui.separator();
    // Frame-time graph with the budget line.
    let graph_height = 100.0;
    let (rect, _response) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), graph_height),
        egui::Sense::hover(),
    );
    let paint = ui.painter_at(rect);
    let times = app.profiler.frame_times(app.profiler.cap);
    let max_ms = times
        .iter()
        .copied()
        .fold(0.0f32, f32::max)
        .max(FRAME_BUDGET_MS * 1.5);
    // Budget line.
    let budget_y = (FRAME_BUDGET_MS / max_ms).mul_add(-rect.height(), rect.max.y);
    paint.line_segment(
        [
            egui::pos2(rect.min.x, budget_y),
            egui::pos2(rect.max.x, budget_y),
        ],
        egui::Stroke::new(1.0, egui::Color32::from_rgb(240, 80, 80)),
    );
    // Frame bars.
    let column_width = rect.width() / times.len().max(1) as f32;
    for (i, ms) in times.iter().enumerate() {
        let x = (i as f32).mul_add(column_width, rect.min.x);
        let h = (*ms / max_ms) * rect.height();
        let color = if *ms > FRAME_BUDGET_MS {
            egui::Color32::from_rgb(240, 120, 80)
        } else {
            egui::Color32::from_rgb(120, 200, 240)
        };
        paint.rect_filled(
            egui::Rect::from_min_size(
                egui::pos2(x, rect.max.y - h),
                egui::vec2(column_width.max(1.0), h),
            ),
            egui::CornerRadius::ZERO,
            color,
        );
    }
}
