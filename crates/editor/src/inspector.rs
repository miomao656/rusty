//! The reflection-driven inspector.
//!
//! The inspector is built entirely from the engine's [`Registry`]: for the
//! selected entity it lists every attached component, and for each component it
//! walks the descriptor's [`PropertyDesc`]s to draw one row per property. The
//! row kind is a pure function of the descriptor kind, so [`build_rows`] can be
//! tested without a GPU or a scene.
//!
//! Editing a row reads the component's current RON out of the scene, rebuilds a
//! live [`ReflectValue`] from the registry, pokes the property through
//! `set_float` / `set_bool` / `set_string`, serialises back to RON and writes it
//! with [`crate::scene_ops::set_component_ron`], which marks the scene dirty and
//! pushes an undoable command.

use rusty::ecs::Entity;
use rusty::reflect::{ComponentDesc, PropertyDesc, Registry, TypeKind};
use rusty::scene::SceneGraph;

use crate::scene_ops;

/// The widget a property row draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowKind {
    /// A numeric field drawn as drag + slider.
    Drag,
    /// A bounded numeric field drawn as a slider.
    Slider,
    /// A bool drawn as a checkbox.
    Checkbox,
    /// An enum drawn as a combo of variants.
    Combo,
    /// A string drawn as a text edit.
    TextEdit,
}

/// One inspector row: a single property of a single component.
#[derive(Clone, Debug)]
pub struct PropRow {
    /// The property's field name.
    pub name: String,
    /// The widget to draw.
    pub kind: RowKind,
    /// The property's index within the component's descriptor.
    pub index: usize,
    /// The descriptor, for min/max/step/variants.
    pub desc: PropertyDesc,
}

/// Map a property descriptor to the widget kind the inspector draws.
///
/// Bool → checkbox, enum → combo, string → text edit, a bounded numeric with a
/// step → slider, any other numeric or vector kind → drag.
#[must_use]
pub fn row_kind(desc: &PropertyDesc) -> RowKind {
    match desc.kind {
        TypeKind::Bool => RowKind::Checkbox,
        TypeKind::Enum => RowKind::Combo,
        TypeKind::String => RowKind::TextEdit,
        _ if desc.kind.numeric() => {
            if desc.step > 0.0 && desc.min < desc.max {
                RowKind::Slider
            } else {
                RowKind::Drag
            }
        }
        _ => RowKind::Drag,
    }
}

/// Build one row per visible property of a component descriptor.
///
/// Hidden properties are skipped. The rows are returned in declaration order.
#[must_use]
pub fn build_rows(_component: &str, desc: &ComponentDesc) -> Vec<PropRow> {
    desc.properties
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.hidden)
        .map(|(index, p)| PropRow {
            name: p.name.to_string(),
            kind: row_kind(p),
            index,
            desc: p.clone(),
        })
        .collect()
}

/// The component names attached to `entity`, in attach order.
#[must_use]
pub fn component_names(scene: &SceneGraph, entity: Entity) -> Vec<String> {
    scene.components(entity)
}

/// Read the live value of `component` on `entity` as a [`ReflectValue`], loaded
/// from the scene's RON. Returns `None` when the component is not registered or
/// its RON does not parse.
#[must_use]
pub fn live_value(
    scene: &SceneGraph,
    registry: &Registry,
    entity: Entity,
    component: &str,
) -> Option<Box<dyn rusty::reflect::ReflectValue>> {
    let desc = registry.desc_of(component)?;
    let mut value = registry.spawn(desc.type_id)?;
    let ron = scene.component(entity, component)?;
    if value.from_ron(&ron) {
        Some(value)
    } else {
        None
    }
}

/// Write a float property back to the scene, marking it dirty and pushing an
/// undoable command. Returns true when the write landed.
#[allow(clippy::too_many_arguments)] // One reflected write: scene, world, undo, registry, target, field, value.
pub fn set_float_prop(
    scene: &mut SceneGraph,
    world: &mut rusty::ecs::World,
    stack: &mut crate::undo::CommandStack,
    registry: &Registry,
    entity: Entity,
    component: &str,
    index: usize,
    value: f64,
) -> bool {
    let Some(mut live) = live_value(scene, registry, entity, component) else {
        return false;
    };
    live.set_float(index, value);
    let ron = live.to_ron();
    scene_ops::set_component_ron(scene, world, stack, entity, component, &ron)
}

/// Set a float property without pushing an undo command — for the live phase
/// of a drag, which records one coalesced entry on release instead of one per
/// frame.
pub fn set_float_prop_silent(
    scene: &mut SceneGraph,
    registry: &Registry,
    entity: Entity,
    component: &str,
    index: usize,
    value: f64,
) -> bool {
    let Some(mut live) = live_value(scene, registry, entity, component) else {
        return false;
    };
    live.set_float(index, value);
    let ron = live.to_ron();
    scene.set_component(entity, component, &ron)
}

/// Write a bool property back to the scene.
#[allow(clippy::too_many_arguments)] // One reflected write: scene, world, undo, registry, target, field, value.
pub fn set_bool_prop(
    scene: &mut SceneGraph,
    world: &mut rusty::ecs::World,
    stack: &mut crate::undo::CommandStack,
    registry: &Registry,
    entity: Entity,
    component: &str,
    index: usize,
    value: bool,
) -> bool {
    let Some(mut live) = live_value(scene, registry, entity, component) else {
        return false;
    };
    live.set_bool(index, value);
    let ron = live.to_ron();
    scene_ops::set_component_ron(scene, world, stack, entity, component, &ron)
}

/// Write a string property back to the scene.
#[allow(clippy::too_many_arguments)] // One reflected write: scene, world, undo, registry, target, field, value.
pub fn set_string_prop(
    scene: &mut SceneGraph,
    world: &mut rusty::ecs::World,
    stack: &mut crate::undo::CommandStack,
    registry: &Registry,
    entity: Entity,
    component: &str,
    index: usize,
    value: &str,
) -> bool {
    let Some(mut live) = live_value(scene, registry, entity, component) else {
        return false;
    };
    live.set_string(index, value);
    let ron = live.to_ron();
    scene_ops::set_component_ron(scene, world, stack, entity, component, &ron)
}

/// Read a property's current value as a string, for the text edit and combo.
#[must_use]
pub fn get_string_prop(
    scene: &SceneGraph,
    registry: &Registry,
    entity: Entity,
    component: &str,
    index: usize,
) -> String {
    live_value(scene, registry, entity, component).map_or_default(|v| v.get_string(index))
}

/// Read a property's current value as a float, for the drag and slider.
#[must_use]
pub fn get_float_prop(
    scene: &SceneGraph,
    registry: &Registry,
    entity: Entity,
    component: &str,
    index: usize,
) -> f64 {
    live_value(scene, registry, entity, component).map_or(0.0, |v| v.get_float(index))
}

/// Read a property's current value as a bool, for the checkbox.
#[must_use]
pub fn get_bool_prop(
    scene: &SceneGraph,
    registry: &Registry,
    entity: Entity,
    component: &str,
    index: usize,
) -> bool {
    live_value(scene, registry, entity, component).is_some_and(|v| v.get_bool(index))
}

/// Attach a default instance of `component_name` to `entity`, using the
/// registry's factory to build the default RON value. Returns true when the
/// component is registered and attached.
pub fn add_default(app: &mut crate::app::EditorApp, entity: Entity, component_name: &str) -> bool {
    crate::scene_ops::add_component(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        &app.engine.registry,
        entity,
        component_name,
    )
}
