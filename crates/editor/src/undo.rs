//! The undo/redo command stack.
//!
//! Every scene mutation pushes a [`Command`] carrying an `undo` and a `redo`
//! closure over the scene graph and the ECS world. [`CommandStack::undo`] and
//! [`CommandStack::redo`] run those closures and move the command between the
//! two stacks. The undo stack is capped at [`CommandStack::cap`] entries; the
//! oldest command is dropped when the cap is exceeded, and any redo history is
//! cleared whenever a new command is pushed.

use rusty::ecs::{Entity, World};
use rusty::math::Vec3;
use rusty::scene::SceneGraph;

/// The maximum number of undo entries kept.
pub const CAP: usize = 200;

/// One undoable edit: an `undo` closure and a `redo` closure, both over the
/// scene graph and the ECS world.
pub struct Command {
    /// Human-readable label, shown in the Edit menu.
    pub label: String,
    /// Reverse the edit.
    pub undo: CommandBody,
    /// Re-apply the edit.
    pub redo: CommandBody,
}

/// One direction of an undo command: the scene graph and the ECS world.
pub type CommandBody = Box<dyn FnMut(&mut SceneGraph, &mut World)>;

impl Command {
    /// A command from explicit undo/redo closures.
    pub fn new(
        label: impl Into<String>,
        undo: impl FnMut(&mut SceneGraph, &mut World) + 'static,
        redo: impl FnMut(&mut SceneGraph, &mut World) + 'static,
    ) -> Self {
        Self {
            label: label.into(),
            undo: Box::new(undo),
            redo: Box::new(redo),
        }
    }
}

/// A snapshot of a node's editable state, captured before or after an edit so
/// an undo or redo closure can restore it without holding a borrow of the
/// scene.
#[derive(Clone, Debug)]
pub struct NodeSnapshot {
    /// The node's entity handle.
    pub entity: Entity,
    /// The node's name.
    pub name: String,
    /// The node's parent, if any.
    pub parent: Option<Entity>,
    /// Local translation.
    pub position: Vec3,
    /// Local rotation, x y z w.
    pub rotation: [f32; 4],
    /// Local scale.
    pub scale: Vec3,
    /// Visibility flag.
    pub visible: bool,
    /// Component name to RON value pairs, in attach order.
    pub components: Vec<(String, String)>,
}

impl NodeSnapshot {
    /// Capture the editable state of `entity` from `scene`.
    #[must_use]
    pub fn capture(scene: &SceneGraph, entity: Entity) -> Self {
        Self {
            entity,
            name: scene.name(entity),
            parent: find_parent(scene, entity),
            position: scene.position(entity),
            rotation: scene.rotation(entity),
            scale: scene.scale(entity),
            visible: scene.visible(entity),
            components: {
                let names = scene.components(entity);
                names
                    .into_iter()
                    .map(|n| {
                        let ron = scene.component(entity, &n).unwrap_or_default();
                        (n, ron)
                    })
                    .collect()
            },
        }
    }
}

/// The parent of `entity`, found by scanning every node's children.
///
/// [`SceneGraph`] exposes `parent` only as a setter, so the editor derives the
/// parent by looking for the node that lists `entity` among its children.
#[must_use]
pub fn find_parent(scene: &SceneGraph, entity: Entity) -> Option<Entity> {
    scene
        .nodes()
        .into_iter()
        .find(|&node| scene.children(node).contains(&entity))
}

/// The undo/redo stack.
#[derive(Default)]
pub struct CommandStack {
    undo_stack: Vec<Command>,
    redo_stack: Vec<Command>,
    /// Maximum number of undo entries kept.
    pub cap: usize,
}

impl CommandStack {
    /// A new, empty stack capped at [`CAP`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            cap: CAP,
        }
    }

    /// Push a command onto the undo stack, clearing the redo stack and
    /// dropping the oldest entry when the cap is exceeded.
    pub fn push(&mut self, command: Command) {
        self.redo_stack.clear();
        self.undo_stack.push(command);
        if self.undo_stack.len() > self.cap {
            let excess = self.undo_stack.len() - self.cap;
            self.undo_stack.drain(0..excess);
        }
    }

    /// Undo the most recent command, moving it to the redo stack.
    pub fn undo(&mut self, scene: &mut SceneGraph, world: &mut World) -> Option<String> {
        let mut command = self.undo_stack.pop()?;
        (command.undo)(scene, world);
        self.redo_stack.push(command);
        Some(self.redo_stack.last().map_or_default(|c| c.label.clone()))
    }

    /// Redo the most recently undone command, moving it back to the undo stack.
    pub fn redo(&mut self, scene: &mut SceneGraph, world: &mut World) -> Option<String> {
        let mut command = self.redo_stack.pop()?;
        (command.redo)(scene, world);
        self.undo_stack.push(command);
        Some(self.undo_stack.last().map_or_default(|c| c.label.clone()))
    }

    /// Number of commands available to undo.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.undo_stack.len()
    }

    /// True when there is nothing to undo.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.undo_stack.is_empty()
    }

    /// Number of commands available to redo.
    #[must_use]
    pub const fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// The label of the command that would be undone next, if any.
    #[must_use]
    pub fn undo_label(&self) -> Option<&str> {
        self.undo_stack.last().map(|c| c.label.as_str())
    }

    /// The label of the command that would be redone next, if any.
    #[must_use]
    pub fn redo_label(&self) -> Option<&str> {
        self.redo_stack.last().map(|c| c.label.as_str())
    }

    /// Drop all history.
    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }
}
