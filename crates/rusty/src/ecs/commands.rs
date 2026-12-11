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
/// [`Commands::spawn`] returns [`Entity::NULL`]: the arena belongs to the
/// world, and the slot is reserved when the queue is applied, so there is no
/// handle to hand back at queue time. A system that must act on the entity in
/// the same frame should use `World::spawn`; a queued spawn is for work that
/// only needs to exist by the next run. Ops queued against [`Entity::NULL`]
/// fail loudly at run time rather than silently doing nothing.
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

    /// Queue a spawn. Returns [`Entity::NULL`]: the world owns the arena and
    /// reserves the slot when [`run`](Self::run) applies the queue, so there
    /// is no real handle at queue time. Use `World::spawn` when the caller
    /// needs the entity itself; see the type-level docs.
    pub fn spawn(&mut self, name: &str) -> Entity {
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

    /// Queue reading a component.
    ///
    /// The returned value is the one fetched by the most recent [`run`](Self::run)
    /// (`None` before the first). Every call also queues a fresh fetch, so a
    /// [`Commands`] reused across frames never serves data older than its last
    /// run — the old behaviour cached a slot forever and never re-queued, which
    /// froze the value at whatever the first run had seen.
    pub fn get<A: Component>(&mut self, entity: Entity) -> Option<&A> {
        let type_id = TypeId::of::<A>();
        let slot = match self
            .reads
            .iter()
            .position(|r| r.entity == entity && r.type_id == type_id)
        {
            Some(slot) => slot,
            None => {
                self.reads.push(ReadSlot {
                    entity,
                    type_id,
                    value: None,
                });
                self.reads.len() - 1
            }
        };
        // Always re-queue: the cached value is only as fresh as the last run,
        // and the world may have changed since.
        self.ops.push(Op::Get {
            entity,
            type_id,
            slot,
        });
        self.reads[slot].value.as_ref().map(|v| {
            let stored = std::mem::size_of_val(&**v);
            debug_assert_eq!(
                stored,
                std::mem::size_of::<A>(),
                "read slot keyed by TypeId must hold exactly one A"
            );
            let data = &**v as *const dyn Component as *const u8;
            unsafe { &*(data as *const A) }
        })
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

    /// A reused `Commands` must never serve frozen data: each `get` re-queues
    /// the fetch, so the value follows the world across runs. The old code
    /// cached the first fetched value forever and never re-queued.
    #[test]
    fn get_requeues_so_a_reused_commands_is_not_stale() {
        let mut world = World::new();
        let e = world.spawn("");
        world.insert(
            e,
            Transform {
                position: Vec3::new(1.0, 0.0, 0.0),
                ..Default::default()
            },
        );
        let mut cmd = Commands::new();
        cmd.get::<Transform>(e);
        cmd.run(&mut world);
        assert_eq!(cmd.get::<Transform>(e).unwrap().position.x, 1.0);

        // The world changes outside the command queue...
        world.set_position(e, Vec3::new(9.0, 0.0, 0.0));
        // ...and the reused Commands picks the change up on its next run.
        cmd.get::<Transform>(e); // re-queues the fetch
        cmd.run(&mut world);
        assert_eq!(
            cmd.get::<Transform>(e).unwrap().position.x,
            9.0,
            "the second run refetched instead of serving the frozen value"
        );
    }
}
