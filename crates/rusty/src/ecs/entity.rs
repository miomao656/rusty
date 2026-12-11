//! Generational entity handles and the arena that mints them.
//!
//! An [`Entity`] is a small `(index, generation)` pair. The index selects a
//! slot in the arena; the generation records how many times that slot has been
//! recycled. Spawning reuses a freed index and bumps its generation, so a stale
//! handle kept by a system never aliases the new entity that occupies the slot.

/// A lightweight handle to an entity.
///
/// Copyable and comparable. Two entities are equal only when both the index and
/// the generation match, which is what makes recycled slots safe to hold onto.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Entity {
    /// Slot index into the arena.
    pub index: u32,
    /// Bumped every time the slot is recycled, so stale handles never alias.
    pub generation: u32,
}

impl Entity {
    /// The handle that refers to nothing.
    pub const NULL: Entity = Entity {
        index: u32::MAX,
        generation: 0,
    };

    /// True when this handle refers to no entity.
    #[inline]
    pub fn is_null(self) -> bool {
        self.index == u32::MAX
    }

    /// The arena slot index.
    #[inline]
    pub fn index(self) -> u32 {
        self.index
    }

    /// The recycle counter for this slot.
    #[inline]
    pub fn generation(self) -> u32 {
        self.generation
    }
}

/// The slot allocator behind [`Entity`].
///
/// `generations[i]` is the current generation of slot `i`; `free` lists slots
/// whose generation has been bumped and are ready to be handed out again. A
/// fresh slot starts at generation 0; recycling increments it, which is what
/// distinguishes a new entity from a stale handle to the old one.
#[derive(Default)]
pub struct GenerationalArena {
    generations: Vec<u32>,
    free: Vec<u32>,
    next: u32,
}

impl GenerationalArena {
    pub fn new() -> GenerationalArena {
        GenerationalArena {
            generations: Vec::new(),
            free: Vec::new(),
            next: 0,
        }
    }

    /// Allocate a slot, reusing a freed one when available.
    ///
    /// The returned entity is live until [`GenerationalArena::release`] is
    /// called; the caller decides when that happens (the world commits the
    /// spawn once the entity's components are in place).
    pub fn alloc(&mut self) -> Entity {
        if let Some(index) = self.free.pop() {
            Entity {
                index,
                generation: self.generations[index as usize],
            }
        } else {
            let index = self.next;
            self.next += 1;
            self.generations.push(0);
            Entity {
                index,
                generation: 0,
            }
        }
    }

    /// Reserve a slot without committing it, for deferred spawns.
    ///
    /// Identical to [`alloc`](Self::alloc): the slot is owned by the returned
    /// entity from this point until it is released.
    pub fn reserve(&mut self) -> Entity {
        self.alloc()
    }

    /// Retire an entity: bump its generation and return the slot to the free
    /// list so the next [`alloc`](Self::alloc) hands it out with a new
    /// generation.
    ///
    /// The generation wraps at 2^32 recycles of one slot, which would in
    /// principle let a stale handle alias a live one (ABA). Not reachable
    /// through `World`: `despawn` guards on the location map and `is_live`,
    /// so a recycled slot's stale handle fails the containment check long
    /// before 2^32 recycles could bring the generation back around.
    pub fn release(&mut self, entity: Entity) {
        let i = entity.index as usize;
        if i < self.generations.len() {
            self.generations[i] = self.generations[i].wrapping_add(1);
            self.free.push(entity.index);
        }
    }

    /// True when `entity` still names a slot that has not been recycled past
    /// it. The world uses this alongside its location map to answer
    /// `contains`.
    pub fn is_live(&self, entity: Entity) -> bool {
        let i = entity.index as usize;
        i < self.generations.len() && self.generations[i] == entity.generation
    }

    /// Number of slots ever handed out (live plus free).
    pub fn capacity(&self) -> usize {
        self.generations.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_entity_is_null() {
        assert!(Entity::NULL.is_null());
        assert_eq!(Entity::NULL.index, u32::MAX);
        assert!(
            !Entity {
                index: 0,
                generation: 0
            }
            .is_null()
        );
    }

    #[test]
    fn alloc_hands_out_distinct_entities() {
        let mut arena = GenerationalArena::new();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..100 {
            let e = arena.alloc();
            assert!(seen.insert(e), "duplicate entity {e:?}");
        }
        assert_eq!(seen.len(), 100);
    }

    #[test]
    fn release_then_alloc_recycles_with_a_new_generation() {
        let mut arena = GenerationalArena::new();
        let first = arena.alloc();
        let second = arena.alloc();
        arena.release(first);
        assert!(!arena.is_live(first));
        let recycled = arena.alloc();
        assert_eq!(recycled.index, first.index);
        assert_ne!(recycled.generation, first.generation);
        assert_ne!(
            recycled, first,
            "stale handle must not alias the new entity"
        );
        assert!(arena.is_live(recycled));
        assert!(arena.is_live(second));
    }
}
