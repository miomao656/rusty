//! Scene mutations wrapped in undoable commands.
//!
//! Every edit the editor makes goes through one of these functions. Each one
//! applies the change to the [`SceneGraph`] (and the mirrored ECS entity), then
//! pushes a [`Command`] whose `undo` and `redo` closures restore the before and
//! after state. The closures capture plain data — entity handles, transforms and
//! component RON — so they never borrow the scene across the call.
//!
//! [`SceneGraph`] can add and replace a component by name but has no
//! remove-component API, so removing a component (and undoing an add) rebuilds
//! the node from a [`NodeSnapshot`]. Rebuilding hands out a fresh entity, so the
//! functions that rebuild return the new entity and the editor repoints its
//! selection at it.

use rusty::ecs::{Entity, World};
use rusty::math::Vec3;
use rusty::reflect::Registry;
use rusty::scene::SceneGraph;

use crate::undo::{Command, CommandStack, NodeSnapshot, find_parent};

/// Spawn a root or child node, mirror it into the ECS world, and push the
/// undoable add command. Returns the new node's entity.
pub fn add_node(
    scene: &mut SceneGraph,
    world: &mut World,
    stack: &mut CommandStack,
    name: &str,
    parent: Option<Entity>,
) -> Entity {
    let entity = spawn_node(
        scene,
        world,
        name,
        Vec3::ZERO,
        [0.0, 0.0, 0.0, 1.0],
        Vec3::ONE,
        true,
    );
    if let Some(parent) = parent {
        scene.parent(entity, parent);
    }
    let snapshot = NodeSnapshot::capture(scene, entity);
    let after = snapshot.clone();
    stack.push(Command::new(
        format!("Add {name}"),
        move |scene, world| {
            despawn_node(scene, world, snapshot.entity);
        },
        move |scene, world| {
            restore_node(scene, world, &after);
        },
    ));
    entity
}

/// Delete a node and detach its children, pushing the undoable delete command.
///
/// The node's children survive as roots, matching [`SceneGraph::despawn`].
pub fn delete_node(
    scene: &mut SceneGraph,
    world: &mut World,
    stack: &mut CommandStack,
    entity: Entity,
) {
    let snapshot = NodeSnapshot::capture(scene, entity);
    let children = scene.children(entity);
    let before = snapshot.clone();
    stack.push(Command::new(
        format!("Delete {}", snapshot.name),
        move |scene, world| {
            let new = restore_node(scene, world, &before);
            for child in &children {
                scene.parent(*child, new);
            }
        },
        move |scene, world| {
            despawn_node(scene, world, entity);
        },
    ));
    despawn_node(scene, world, entity);
}

/// Duplicate a node as a sibling with the same transform and components, and
/// push the undoable add command. Returns the new node's entity.
pub fn duplicate_node(
    scene: &mut SceneGraph,
    world: &mut World,
    stack: &mut CommandStack,
    entity: Entity,
) -> Entity {
    let snapshot = NodeSnapshot::capture(scene, entity);
    let parent = find_parent(scene, entity);
    let copy = spawn_node(
        scene,
        world,
        &snapshot.name,
        snapshot.position,
        snapshot.rotation,
        snapshot.scale,
        snapshot.visible,
    );
    for (name, ron) in &snapshot.components {
        scene.set_component(copy, name, ron);
    }
    if let Some(parent) = parent {
        scene.parent(copy, parent);
    }
    let after = NodeSnapshot::capture(scene, copy);
    stack.push(Command::new(
        format!("Duplicate {}", snapshot.name),
        move |scene, world| {
            despawn_node(scene, world, copy);
        },
        move |scene, world| {
            restore_node(scene, world, &after);
        },
    ));
    copy
}

/// Rename a node in the scene and its mirrored `Name` component, pushing the
/// undoable rename command.
pub fn rename_node(
    scene: &mut SceneGraph,
    world: &mut World,
    stack: &mut CommandStack,
    entity: Entity,
    new_name: &str,
) {
    let old_name = scene.name(entity);
    if old_name == new_name {
        return;
    }
    scene.set_name(entity, new_name);
    if let Some(we) = world_entity_of(scene, entity)
        && let Some(name) = world.get_mut::<rusty::ecs::Name>(we)
    {
        name.value = new_name.to_string();
    }
    let (old, new) = (old_name, new_name.to_string());
    stack.push(Command::new(
        format!("Rename {old}"),
        move |scene, _world| {
            scene.set_name(entity, &old);
        },
        move |scene, _world| {
            scene.set_name(entity, &new);
        },
    ));
}

/// Reparent a node under a new parent, pushing the undoable reparent command.
pub fn reparent_node(
    scene: &mut SceneGraph,
    _world: &mut World,
    stack: &mut CommandStack,
    child: Entity,
    new_parent: Option<Entity>,
) {
    let old_parent = find_parent(scene, child);
    if old_parent == new_parent {
        return;
    }
    if let Some(parent) = new_parent {
        scene.parent(child, parent);
    }
    let (old, new) = (old_parent, new_parent);
    stack.push(Command::new(
        "Reparent".to_string(),
        move |scene, _world| {
            if let Some(parent) = old {
                scene.parent(child, parent);
            }
        },
        move |scene, _world| {
            if let Some(parent) = new {
                scene.parent(child, parent);
            }
        },
    ));
}

/// Set a node's local translation, pushing the undoable move command.
pub fn set_position(
    scene: &mut SceneGraph,
    _world: &mut World,
    stack: &mut CommandStack,
    entity: Entity,
    position: Vec3,
) {
    let old = scene.position(entity);
    if old == position {
        return;
    }
    scene.set_position(entity, position);
    stack.push(Command::new(
        "Move".to_string(),
        move |scene, _world| {
            scene.set_position(entity, old);
        },
        move |scene, _world| {
            scene.set_position(entity, position);
        },
    ));
}

/// Set a node's local rotation, pushing the undoable rotate command.
pub fn set_rotation(
    scene: &mut SceneGraph,
    _world: &mut World,
    stack: &mut CommandStack,
    entity: Entity,
    rotation: [f32; 4],
) {
    let old = scene.rotation(entity);
    if old == rotation {
        return;
    }
    scene.set_rotation(entity, rotation);
    stack.push(Command::new(
        "Rotate".to_string(),
        move |scene, _world| {
            scene.set_rotation(entity, old);
        },
        move |scene, _world| {
            scene.set_rotation(entity, rotation);
        },
    ));
}

/// Set a node's local scale, pushing the undoable scale command.
pub fn set_scale(
    scene: &mut SceneGraph,
    _world: &mut World,
    stack: &mut CommandStack,
    entity: Entity,
    scale: Vec3,
) {
    let old = scene.scale(entity);
    if old == scale {
        return;
    }
    scene.set_scale(entity, scale);
    stack.push(Command::new(
        "Scale".to_string(),
        move |scene, _world| {
            scene.set_scale(entity, old);
        },
        move |scene, _world| {
            scene.set_scale(entity, scale);
        },
    ));
}

/// Show or hide a node, pushing the undoable visibility command.
pub fn set_visible(
    scene: &mut SceneGraph,
    _world: &mut World,
    stack: &mut CommandStack,
    entity: Entity,
    visible: bool,
) {
    let old = scene.visible(entity);
    if old == visible {
        return;
    }
    scene.set_visible(entity, visible);
    stack.push(Command::new(
        "Visibility".to_string(),
        move |scene, _world| {
            scene.set_visible(entity, old);
        },
        move |scene, _world| {
            scene.set_visible(entity, visible);
        },
    ));
}

/// Attach a component with a default RON value built from the registry, and
/// push the undoable add-component command.
pub fn add_component(
    scene: &mut SceneGraph,
    _world: &mut World,
    stack: &mut CommandStack,
    registry: &Registry,
    entity: Entity,
    component_name: &str,
) -> bool {
    let Some(desc) = registry.desc_of(component_name) else {
        return false;
    };
    let Some(value) = registry.spawn(desc.type_id) else {
        return false;
    };
    let ron = value.to_ron();
    add_component_ron(scene, _world, stack, entity, component_name, &ron)
}

/// Attach or replace a component with an explicit RON value, pushing the
/// undoable add-component command.
pub fn add_component_ron(
    scene: &mut SceneGraph,
    _world: &mut World,
    stack: &mut CommandStack,
    entity: Entity,
    component_name: &str,
    ron: &str,
) -> bool {
    let before = NodeSnapshot::capture(scene, entity);
    if !scene.set_component(entity, component_name, ron) {
        return false;
    }
    let after = NodeSnapshot::capture(scene, entity);
    stack.push(ComponentCommand::new(
        before,
        after,
        format!("Add {component_name}"),
    ));
    true
}

/// Remove a component by name, rebuilding the node and pushing the undoable
/// remove-component command. Returns the node's (possibly new) entity.
pub fn remove_component(
    scene: &mut SceneGraph,
    world: &mut World,
    stack: &mut CommandStack,
    entity: Entity,
    component_name: &str,
) -> Entity {
    let before = NodeSnapshot::capture(scene, entity);
    let after_components: Vec<(String, String)> = before
        .components
        .iter()
        .filter(|(n, _)| n != component_name)
        .cloned()
        .collect();
    let mut after = before.clone();
    after.components = after_components;
    let new_entity = rebuild_node(scene, world, &before, &after);
    stack.push(ComponentCommand::new(
        before,
        after,
        format!("Remove {component_name}"),
    ));
    new_entity
}

/// Replace one component's RON value (a property change), pushing the
/// undoable change-property command.
pub fn set_component_ron(
    scene: &mut SceneGraph,
    _world: &mut World,
    stack: &mut CommandStack,
    entity: Entity,
    component_name: &str,
    ron: &str,
) -> bool {
    let before = NodeSnapshot::capture(scene, entity);
    if !scene.set_component(entity, component_name, ron) {
        return false;
    }
    let after = NodeSnapshot::capture(scene, entity);
    stack.push(ComponentCommand::new(
        before,
        after,
        format!("Change {component_name}"),
    ));
    true
}

/// A command that swaps a node's whole component set between two snapshots.
///
/// Used by add, remove and change-property: the `undo` closure restores the
/// before snapshot and the `redo` closure restores the after snapshot, both by
/// rebuilding the node so the component set matches exactly.
struct ComponentCommand;

impl ComponentCommand {
    /// Build the undoable command from the two snapshots.
    #[allow(clippy::new_ret_no_self)] // The command carries two closures, so it cannot be `Self`.
    fn new(before: NodeSnapshot, after: NodeSnapshot, label: String) -> Command {
        let undo_before = before.clone();
        let undo_after = after.clone();
        let redo_before = before;
        let redo_after = after;
        Command::new(
            label,
            move |scene, world| {
                rebuild_to(scene, world, &undo_before, &undo_after);
            },
            move |scene, world| {
                rebuild_to(scene, world, &redo_before, &redo_after);
            },
        )
    }
}

/// Rebuild the node so its state matches `target`, using `current` to locate
/// the node to replace. Returns the node's entity after the rebuild.
fn rebuild_to(
    scene: &mut SceneGraph,
    world: &mut World,
    current: &NodeSnapshot,
    target: &NodeSnapshot,
) -> Entity {
    rebuild_node(scene, world, current, target)
}

/// Rebuild `current`'s node so it matches `target`, returning the new entity.
///
/// The old node is despawned and a fresh node is spawned with the target's
/// name, transform, visibility, parent and components. The old node's children
/// are re-attached to the new node.
fn rebuild_node(
    scene: &mut SceneGraph,
    world: &mut World,
    current: &NodeSnapshot,
    target: &NodeSnapshot,
) -> Entity {
    let children = scene.children(current.entity);
    let old_world = world_entity_of(scene, current.entity);
    despawn_node(scene, world, current.entity);
    let new_entity = restore_node(scene, world, target);
    for child in &children {
        scene.parent(*child, new_entity);
    }
    if let Some(old_world) = old_world {
        let _ = old_world;
    }
    new_entity
}

/// Spawn a node in the scene and mirror it into the world with a `Transform`
/// and `Name`. Returns the scene entity.
fn spawn_node(
    scene: &mut SceneGraph,
    world: &mut World,
    name: &str,
    position: Vec3,
    rotation: [f32; 4],
    scale: Vec3,
    visible: bool,
) -> Entity {
    let entity = scene.spawn(name);
    let world_entity = world.spawn(name);
    world.insert(
        world_entity,
        rusty::ecs::Transform {
            position,
            rotation,
            scale,
        },
    );
    world.insert(
        world_entity,
        rusty::ecs::Name {
            value: name.to_string(),
        },
    );
    scene.set_world_entity(entity, world_entity);
    scene.set_position(entity, position);
    scene.set_rotation(entity, rotation);
    scene.set_scale(entity, scale);
    scene.set_visible(entity, visible);
    entity
}

/// Despawn a node and its mirrored ECS entity.
fn despawn_node(scene: &mut SceneGraph, world: &mut World, entity: Entity) {
    let world_entity = world_entity_of(scene, entity);
    scene.despawn(entity);
    if let Some(we) = world_entity {
        world.despawn(we);
    }
}

/// Recreate a node from a snapshot, mirroring it into the world, and return the
/// new scene entity.
fn restore_node(scene: &mut SceneGraph, world: &mut World, snapshot: &NodeSnapshot) -> Entity {
    let entity = spawn_node(
        scene,
        world,
        &snapshot.name,
        snapshot.position,
        snapshot.rotation,
        snapshot.scale,
        snapshot.visible,
    );
    for (name, ron) in &snapshot.components {
        scene.set_component(entity, name, ron);
    }
    if let Some(parent) = snapshot.parent
        && scene.contains(parent)
    {
        scene.parent(entity, parent);
    }
    entity
}

/// The mirrored ECS entity of a scene node, if any.
fn world_entity_of(scene: &SceneGraph, entity: Entity) -> Option<Entity> {
    scene.world_entity(entity)
}

/// The world-space bounding box centre of a node, used by the viewport to place
/// the selection highlight and the gizmo.
#[must_use]
pub fn world_center(scene: &SceneGraph, entity: Entity) -> Vec3 {
    scene.world_transform(entity).transform_point(Vec3::ZERO)
}

/// The world-space scale of a node, read off the scale of its world transform
/// matrix (the length of each basis column).
#[must_use]
pub fn world_scale(scene: &SceneGraph, entity: Entity) -> Vec3 {
    let m = scene.world_transform(entity);
    let sx = Vec3::new(m.m[0], m.m[1], m.m[2]).length();
    let sy = Vec3::new(m.m[4], m.m[5], m.m[6]).length();
    let sz = Vec3::new(m.m[8], m.m[9], m.m[10]).length();
    Vec3::new(sx, sy, sz)
}
