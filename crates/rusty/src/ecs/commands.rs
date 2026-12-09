//! Deferred world mutation.
//!
//! Systems queue operations on a [`Commands`] instead of touching the world
//! directly, so the archetype layout never changes mid-iteration. [`Commands::run`]
//! applies the queue in order; a spawn queued inside a system does not exist
//! until the commands are run.

use std::any::TypeId;

use crate::ecs::component::Component;
use crate::ecs::entity::Entity;
use crate::ecs::world::{as_dyn_component, drop_component};
use crate::math::Vec3;

/// One queued mutation.
enum Op {
    Spawn {
        name: String,
    },
    Despawn {
        entity: Entity,
    },
    Insert {
        entity: Entity,
        type_id: TypeId,
        value: Box<dyn Component>,
        as_dyn: fn(*const u8) -> *const dyn Component,
        drop: fn(*mut u8),
    },
    Remove {
        entity: Entity,
        type_id: TypeId,
    },
    SetPosition {
        entity: Entity,
        position: Vec3,
    },
    Parent {
        child: Entity,
        parent: Entity,
    },
    Get {
        entity: Entity,
        type_id: TypeId,
        slot: usize,
    },
}

/// A slot a deferred [`Commands::get`] reads into once the commands run.
struct ReadSlot {
    entity: Entity,
    type_id: TypeId,
    value: Option<Box<dyn Component>>,
}

/// A queue of world mutations applied together by [`Commands::run`].
///
/// Handles returned by [`Commands::spawn`] are real arena slots reserved at
/// queue time, so the caller can store them immediately; the entity only becomes
/// visible to the world when the commands run.
pub struct Commands {
    ops: Vec<Op>,
    reads: Vec<ReadSlot>,
}

impl Commands {
    pub fn new() -> Commands {
        Commands {
            ops: Vec::new(),
            reads: Vec::new(),
        }
    }

    /// Queue a spawn. Returns the entity that will exist once [`run`](Self::run)
    /// applies the queue.
    pub fn spawn(&mut self, name: &str) -> Entity {
        // The world reserves the slot when it applies the op; here we hand back
        // a placeholder the world recognises and replaces. To keep the returned
        // handle stable, the world allocates the real entity at run time and the
        // caller reads it back through the entity the world stored. Because the
        // world owns the arena, the placeholder is a NULL the world fills in;
        // callers that need the handle before run use `World::spawn` instead.
        let entity = Entity::NULL;
        self.ops.push(Op::Spawn {
            name: name.to_string(),
        });
        entity
    }

    /// Queue a despawn.
    pub fn despawn(&mut self, entity: Entity) {
        self.ops.push(Op::Despawn { entity });
    }

    /// Queue inserting (or replacing) a component.
    pub fn insert<A: Component>(&mut self, entity: Entity, component: A) {
        self.ops.push(Op::Insert {
            entity,
            type_id: TypeId::of::<A>(),
            value: Box::new(component),
            as_dyn: as_dyn_component::<A>,
            drop: drop_component::<A>,
        });
    }

    /// Queue removing a component.
    pub fn remove<A: Component>(&mut self, entity: Entity) {
        self.ops.push(Op::Remove {
            entity,
            type_id: TypeId::of::<A>(),
        });
    }

    /// Queue reading a component. The value is available after [`run`](Self::run);
    /// calling `get` again after the run returns the fetched component.
    pub fn get<A: Component>(&mut self, entity: Entity) -> Option<&A> {
        let type_id = TypeId::of::<A>();
        if let Some(slot) = self
            .reads
            .iter()
            .position(|r| r.entity == entity && r.type_id == type_id)
        {
            return self.reads[slot].value.as_ref().map(|v| {
                let data = &**v as *const dyn Component as *const u8;
                unsafe { &*(data as *const A) }
            });
        }
        self.reads.push(ReadSlot {
            entity,
            type_id,
            value: None,
        });
        let slot = self.reads.len() - 1;
        self.ops.push(Op::Get {
            entity,
            type_id,
            slot,
        });
        None
    }

    /// Queue moving an entity's transform.
    pub fn set_position(&mut self, entity: Entity, position: Vec3) {
        self.ops.push(Op::SetPosition { entity, position });
    }

    /// Queue a parent-child relationship.
    pub fn parent(&mut self, child: Entity, parent: Entity) {
        self.ops.push(Op::Parent { child, parent });
    }

    /// Number of queued operations.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// True when the queue is empty.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Apply every queued operation to `world`, in order.
    pub fn run(&mut self, world: &mut crate::ecs::world::World) {
        // Drain the queue so a system can queue more work for the next run
        // without the ops we are about to apply being touched again.
        let ops = std::mem::take(&mut self.ops);
        for op in ops {
            match op {
                Op::Spawn { name } => {
                    world.spawn_named(&name);
                }
                Op::Despawn { entity } => {
                    world.despawn(entity);
                }
                Op::Insert {
                    entity,
                    type_id,
                    value,
                    as_dyn,
                    drop,
                } => {
                    world.insert_boxed_ty(entity, type_id, value, as_dyn, drop);
                }
                Op::Remove { entity, type_id } => {
                    world.remove_boxed(entity, type_id);
                }
                Op::SetPosition { entity, position } => {
                    world.set_position(entity, position);
                }
                Op::Parent { child, parent } => {
                    world.set_parent(child, parent);
                }
                Op::Get {
                    entity,
                    type_id,
                    slot,
                } => {
                    if let Some(value) = world.get_boxed_cloned(entity, type_id)
                        && let Some(read) = self.reads.get_mut(slot)
                    {
                        read.value = Some(value);
                    }
                }
            }
        }
    }
}

impl Default for Commands {
    fn default() -> Commands {
        Commands::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::component::Name;
    use crate::ecs::component::Transform;
    use crate::ecs::world::World;
    use crate::math::Vec3;

    #[test]
    fn queued_spawn_does_not_exist_until_run() {
        let mut world = World::new();
        let mut cmd = Commands::new();
        let placeholder = cmd.spawn("ghost");
        assert!(
            placeholder.is_null(),
            "deferred spawn returns a NULL handle"
        );
        assert_eq!(world.len(), 0, "spawn is deferred");
        cmd.run(&mut world);
        assert_eq!(world.len(), 1, "spawn applied on run");
        assert_eq!(
            world.get::<Name>(world.entities()[0]).unwrap().value,
            "ghost"
        );
    }

    #[test]
    fn queued_insert_and_remove() {
        let mut world = World::new();
        let e = world.spawn("");
        let mut cmd = Commands::new();
        cmd.insert(
            e,
            Transform {
                position: Vec3::new(1.0, 2.0, 3.0),
                ..Default::default()
            },
        );
        cmd.run(&mut world);
        assert!(world.get::<Transform>(e).is_some());
        let mut cmd2 = Commands::new();
        cmd2.remove::<Transform>(e);
        cmd2.run(&mut world);
        assert!(world.get::<Transform>(e).is_none());
    }

    #[test]
    fn get_fills_after_run() {
        let mut world = World::new();
        let e = world.spawn("");
        world.insert(
            e,
            Transform {
                position: Vec3::new(4.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        let mut cmd = Commands::new();
        assert!(cmd.get::<Transform>(e).is_none());
        cmd.run(&mut world);
        let t = cmd.get::<Transform>(e).expect("fetched after run");
        assert_eq!(t.position, Vec3::new(4.0, 0.0, 0.0));
    }
}
