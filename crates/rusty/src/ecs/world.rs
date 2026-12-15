//! The archetype world: storage, queries, deferred commands and the schedule.
//!
//! Entities live in archetypes — one contiguous block per distinct component
//! set. Adding or removing a component migrates the entity to the matching
//! archetype. Queries are cached and rebuilt only when the layout changes, so a
//! system that queries every frame reuses the previous result. Mutations made
//! from inside a system go through [`Commands`] and apply on run.
//!
//! # World snapshots
//!
//! [`World::to_ron`] writes the whole world — every entity's components and
//! its parent link — as a versioned RON document ([`WorldSnapshot`],
//! [`WORLD_SNAPSHOT_VERSION`] today), and [`World::from_ron`] /
//! [`World::from_ron_with`] read one back. Each entity snapshot lists
//! `(component name, component RON)` pairs sorted by name plus `parent`, the
//! index of the parent entity inside the snapshot. The output is canonical:
//! entities are ordered by their (sorted) component list, tie-broken by
//! entity index, so the text depends on world *content*, not on archetype,
//! spawn or insertion order, and two calls on the same world are identical.
//!
//! Versioning mirrors settings files: a snapshot that omits `version`
//! defaults to 1, version 0 and any newer version are rejected by name, and
//! malformed RON is rejected as a parse error. Loading validates the whole
//! snapshot before building anything — an unknown component name, a
//! duplicate component entry on one entity, component RON its parser
//! rejects, or a parent index out of range or pointing at the entity itself
//! each fail with an error naming the snapshot entity index and the
//! component or field at fault.
//!
//! Custom components join a snapshot by calling
//! [`World::register_component`] with the same name on the saving world and,
//! through the `from_ron_with` closure, on the loading world; the name is
//! the snapshot identity (a component's [`Component::name`] should return
//! it too, so `insert_boxed` can find the type). A component whose name is
//! empty has no snapshot identity and is skipped by `to_ron`. A parent link
//! whose parent entity no longer exists is written as no parent.
//!
//! A snapshot covers ECS components and parent links only. It is *not* the
//! scene graph — `Engine::save_scene`/`load_scene` cover nodes — and it does
//! not rebuild rapier bodies or other non-ECS state: a game saves
//! `world.to_ron()` next to its scene file and re-binds its physics/backend
//! state after loading. Restored [`Entity`] handles are fresh ones (the
//! snapshot stores no handles); component data and parent relationships are
//! preserved, and applications resolve entities again by their `Name`
//! component.

use std::any::TypeId;
use std::collections::HashMap;

use crate::ecs::commands::Commands;
use crate::ecs::component::{
    Animator, Camera, Collider, Component, Light, MeshHandle, Name, ParticleSystem, RigidBody,
    Skeleton, Transform,
};
use crate::ecs::entity::{Entity, GenerationalArena};
use crate::ecs::query::{Query1, Query2};
use crate::ecs::schedule::Schedule;
use crate::jobs::Scheduler;
use crate::math::Vec3;
use crate::reflect::{ComponentDesc, ReflectValue, Registry};
use serde::{Deserialize, Serialize};

/// Register one built-in component's descriptor with the registry: leak it,
/// then hand the registry a factory that builds a default value wrapped for
/// reflection. The world's own type registration (size, name, parser) lives
/// in [`register_builtin_types`], which needs no registry.
macro_rules! register_builtin {
    ($registry:expr, $t:ty, $is_node:expr) => {{
        static CELL: std::sync::OnceLock<&'static ComponentDesc> = std::sync::OnceLock::new();
        let desc: &'static ComponentDesc = *CELL.get_or_init(|| {
            Box::leak(Box::new(ComponentDesc {
                name: <$t>::NAME,
                type_id: std::any::TypeId::of::<$t>(),
                properties: <$t>::properties(),
                is_node: $is_node,
            }))
        });
        $registry.register(desc, || {
            let d: &'static ComponentDesc = CELL.get().copied().unwrap();
            Box::new(ComponentValue::<$t> {
                value: <$t>::default(),
                desc: d,
            })
        });
    }};
}

/// One archetype: a contiguous block holding every entity with the same
/// component set.
struct Archetype {
    /// The component types this archetype stores, sorted by [`TypeId`].
    layout: Vec<TypeId>,
    /// Byte offset of each component within a record.
    offsets: Vec<usize>,
    /// Size of each component in bytes.
    sizes: Vec<usize>,
    /// Bytes per entity record.
    stride: usize,
    /// Largest component alignment in this archetype. The stride is a multiple
    /// of it, so every record starts aligned exactly like the block base — and
    /// the base itself is checked in debug builds (see [`Archetype::base`]).
    max_align: usize,
    /// The entities stored here, in row order.
    entities: Vec<Entity>,
    /// The contiguous storage: `entities.len() * stride` bytes.
    block: Vec<u8>,
}

impl Archetype {
    /// Base of the record storage, for the typed derefs.
    ///
    /// The stride is a multiple of `max_align`, so every record starts aligned
    /// exactly like this base — but the base itself comes from a `Vec<u8>`,
    /// whose alignment Rust does not guarantee (the global allocator happens to
    /// return at least 16-byte-aligned memory, which covers every component
    /// that exists today). A `#[repr(align(N))]` component with N beyond the
    /// allocator's base would be silent UB; this turns it into a loud debug
    /// failure instead. The real fix, if ever needed, is allocating the block
    /// with `Layout::from_size_align`.
    #[inline]
    fn base(&self) -> *const u8 {
        debug_assert_eq!(
            self.block.as_ptr().align_offset(self.max_align),
            0,
            "archetype block base is not aligned to the largest component \
             alignment ({}); a component with #[repr(align)] beyond the \
             allocator's base alignment would be UB here",
            self.max_align
        );
        self.block.as_ptr()
    }

    /// Mutable base of the record storage, same alignment contract as [`base`](Self::base).
    #[inline]
    fn base_mut(&mut self) -> *mut u8 {
        debug_assert_eq!(
            self.block.as_ptr().align_offset(self.max_align),
            0,
            "archetype block base is not aligned to the largest component \
             alignment ({}); a component with #[repr(align)] beyond the \
             allocator's base alignment would be UB here",
            self.max_align
        );
        self.block.as_mut_ptr()
    }
}

/// A cached [`Query1`] result, valid until the layout changes.
struct CachedQ1 {
    generation: u64,
    entities: Vec<Entity>,
    ptrs: Vec<*mut ()>,
}

/// A cached [`Query2`] result, valid until the layout changes.
struct CachedQ2 {
    generation: u64,
    entities: Vec<Entity>,
    a: Vec<*mut ()>,
    b: Vec<*mut ()>,
}

/// Rebuild a `&dyn Component` fat pointer from the raw bytes of a stored
/// component of type `A`.
///
/// Registered per type id so the world can hand back a trait object without
/// knowing the concrete type at the call site.
pub(crate) fn as_dyn_component<A: Component>(ptr: *const u8) -> *const dyn Component {
    unsafe { &*(ptr as *const A) as *const dyn Component }
}

/// Drop a stored component of type `A` in place, freeing any heap data it owns.
///
/// Registered per type id so the world can release a record's heap-allocated
/// fields (`String`, `Vec`) when the entity is despawned or the component is
/// removed or replaced.
pub(crate) fn drop_component<A: Component>(ptr: *mut u8) {
    unsafe {
        std::ptr::drop_in_place(ptr as *mut A);
    }
}

/// Rebuild a boxed component of type `C` from the RON its own
/// [`Component::to_ron`] produced — the parser half of a snapshot restore.
fn parse_component<C: Component>(text: &str) -> Option<Box<dyn Component>> {
    C::from_ron(text).map(|v| Box::new(v) as Box<dyn Component>)
}

/// A snapshot component parser: rebuild a boxed component from its saved
/// RON text, or `None` when the text is not valid component RON.
type ComponentParser = fn(&str) -> Option<Box<dyn Component>>;

/// The world: entities, archetypes, queries, commands and the schedule.
pub struct World {
    arena: GenerationalArena,
    /// entity -> (archetype id, row).
    loc: HashMap<Entity, (u32, u32)>,
    archetypes: Vec<Archetype>,
    /// sorted component set -> archetype id.
    layout_index: HashMap<Vec<TypeId>, u32>,
    /// The archetype with no components.
    empty: u32,
    /// Bumped on every structural change; queries rebuild when it changes.
    layout_gen: u64,
    q1: HashMap<TypeId, CachedQ1>,
    q2: HashMap<(TypeId, TypeId), CachedQ2>,
    /// Size of each component type, recorded on first insert.
    comp_size: HashMap<TypeId, usize>,
    /// Each component's alignment, recorded when its type is registered. The
    /// archetype layout pads every slot to it, so a deref through a cached raw
    /// pointer is never misaligned.
    comp_align: HashMap<TypeId, usize>,
    /// Rebuild a `&dyn Component` fat pointer from stored bytes, per type.
    comp_as_dyn: HashMap<TypeId, fn(*const u8) -> *const dyn Component>,
    /// Drop a stored component in place, per type, freeing any heap it owns.
    comp_drop: HashMap<TypeId, fn(*mut u8)>,
    /// Stable name -> type id, so the inspector can add a boxed component
    /// without knowing the Rust type.
    name_to_type: HashMap<&'static str, TypeId>,
    /// Type id -> stable snapshot name, so a snapshot can name a stored
    /// component without knowing its Rust type.
    comp_name: HashMap<TypeId, &'static str>,
    /// Snapshot name -> rebuild-from-RON parser, registered alongside
    /// [`World::register_component`] (and for every built-in), so a snapshot
    /// restores components by name.
    comp_parse: HashMap<&'static str, ComponentParser>,
    parents: HashMap<Entity, Entity>,
    schedule: Schedule,
}

/// The world snapshot format version written by [`World::to_ron`] and
/// accepted by [`World::from_ron`]. A snapshot naming a newer version is
/// rejected by name; a snapshot that omits `version` takes this version
/// through [`WorldSnapshot`]'s `Default`.
pub const WORLD_SNAPSHOT_VERSION: u32 = 1;

/// The on-disk shape of a [`World`]: a format version plus one
/// [`EntitySnapshot`] per live entity, in canonical order (see the module
/// doc). Hand-written snapshots may omit fields; every field defaults.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldSnapshot {
    /// Format version; [`WORLD_SNAPSHOT_VERSION`] today.
    pub version: u32,
    /// One entry per live entity, in canonical order.
    pub entities: Vec<EntitySnapshot>,
}

impl Default for WorldSnapshot {
    fn default() -> WorldSnapshot {
        WorldSnapshot {
            version: WORLD_SNAPSHOT_VERSION,
            entities: Vec::new(),
        }
    }
}

/// One entity in a [`WorldSnapshot`]: its components as `(name, RON)` pairs
/// sorted by name, and `parent`, the index of the parent entity in the
/// snapshot's `entities` list when it has one.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EntitySnapshot {
    /// `(component name, component RON)` pairs, sorted by name.
    pub components: Vec<(String, String)>,
    /// Index into the snapshot's entity list, or `None` for no parent.
    pub parent: Option<u32>,
}

impl World {
    pub fn new() -> World {
        let mut world = World {
            arena: GenerationalArena::new(),
            loc: HashMap::new(),
            archetypes: Vec::new(),
            layout_index: HashMap::new(),
            empty: 0,
            layout_gen: 0,
            q1: HashMap::new(),
            q2: HashMap::new(),
            comp_size: HashMap::new(),
            comp_align: HashMap::new(),
            comp_as_dyn: HashMap::new(),
            comp_drop: HashMap::new(),
            name_to_type: HashMap::new(),
            comp_name: HashMap::new(),
            comp_parse: HashMap::new(),
            parents: HashMap::new(),
            schedule: Schedule::new(),
        };
        // The empty archetype holds entities with no components.
        world.archetypes.push(Archetype {
            layout: Vec::new(),
            offsets: Vec::new(),
            sizes: Vec::new(),
            stride: 0,
            max_align: 1,
            entities: Vec::new(),
            block: Vec::new(),
        });
        world.layout_index.insert(Vec::new(), 0);
        world
    }

    // -----------------------------------------------------------------------
    // Entity lifecycle.
    // -----------------------------------------------------------------------

    /// Spawn an entity, giving it a [`Name`] when `name` is non-empty.
    pub fn spawn(&mut self, name: &str) -> Entity {
        let entity = self.arena.alloc();
        let empty_id = self.empty;
        let row = {
            let arch = &mut self.archetypes[empty_id as usize];
            let row = arch.entities.len();
            arch.entities.push(entity);
            row
        };
        self.loc.insert(entity, (empty_id, row as u32));
        if !name.is_empty() {
            self.insert(
                entity,
                Name {
                    value: name.to_string(),
                },
            );
        }
        self.layout_gen += 1;
        entity
    }

    /// Spawn an entity by name; used by deferred commands.
    pub fn spawn_named(&mut self, name: &str) -> Entity {
        self.spawn(name)
    }

    /// True when `entity` names a live entity.
    pub fn contains(&self, entity: Entity) -> bool {
        self.loc.contains_key(&entity) && self.arena.is_live(entity)
    }

    /// Remove an entity and free its slot.
    pub fn despawn(&mut self, entity: Entity) {
        if let Some(&(arch_id, row)) = self.loc.get(&entity) {
            self.drop_record_at(arch_id, row);
            self.remove_raw(arch_id, row);
            self.loc.remove(&entity);
            self.parents.remove(&entity);
            self.arena.release(entity);
            self.layout_gen += 1;
        }
    }

    /// Every live entity, in archetype order.
    pub fn entities(&self) -> Vec<Entity> {
        let mut out = Vec::with_capacity(self.loc.len());
        for arch in &self.archetypes {
            out.extend_from_slice(&arch.entities);
        }
        out
    }

    /// Number of live entities.
    pub fn len(&self) -> usize {
        self.loc.len()
    }

    /// True when no entities are live.
    pub fn is_empty(&self) -> bool {
        self.loc.is_empty()
    }

    // -----------------------------------------------------------------------
    // Component access.
    // -----------------------------------------------------------------------

    /// Insert or replace a component, migrating the entity if needed.
    pub fn insert<A: Component>(&mut self, entity: Entity, component: A) {
        let type_id = TypeId::of::<A>();
        self.register_type_info(
            type_id,
            component.name(),
            std::mem::size_of::<A>(),
            std::mem::align_of::<A>(),
            as_dyn_component::<A>,
            drop_component::<A>,
        );
        let bytes = to_bytes(&component);
        // Hand the component's heap-allocated fields to the archetype block:
        // forgetting it here stops the local from freeing them, and the block
        // releases them via the registered drop when the record goes away.
        std::mem::forget(component);
        self.insert_raw(entity, type_id, &bytes);
    }

    /// Remove a component, migrating the entity if needed.
    pub fn remove<A: Component>(&mut self, entity: Entity) {
        self.remove_type(entity, TypeId::of::<A>());
    }

    /// Read a component.
    pub fn get<A: Component>(&self, entity: Entity) -> Option<&A> {
        let type_id = TypeId::of::<A>();
        let &(arch_id, row) = self.loc.get(&entity)?;
        let arch = &self.archetypes[arch_id as usize];
        let ci = arch.layout.iter().position(|t| *t == type_id)?;
        let ptr = unsafe {
            arch.base()
                .add(row as usize * arch.stride + arch.offsets[ci])
                .cast::<A>()
        };
        Some(unsafe { &*ptr })
    }

    /// Mutably read a component.
    pub fn get_mut<A: Component>(&mut self, entity: Entity) -> Option<&mut A> {
        let type_id = TypeId::of::<A>();
        let &(arch_id, row) = self.loc.get(&entity)?;
        let arch = &mut self.archetypes[arch_id as usize];
        let ci = arch.layout.iter().position(|t| *t == type_id)?;
        let ptr = unsafe {
            arch.base_mut()
                .add(row as usize * arch.stride + arch.offsets[ci])
                .cast::<A>()
        };
        Some(unsafe { &mut *ptr })
    }

    /// Set an entity's transform position, inserting a [`Transform`] if needed.
    pub fn set_position(&mut self, entity: Entity, position: Vec3) {
        if let Some(t) = self.get_mut::<Transform>(entity) {
            t.position = position;
        } else {
            self.insert(
                entity,
                Transform {
                    position,
                    ..Default::default()
                },
            );
        }
        self.layout_gen += 1;
    }

    /// Record a parent-child relationship.
    pub fn set_parent(&mut self, child: Entity, parent: Entity) {
        self.parents.insert(child, parent);
    }

    /// The parent of `child`, if any.
    pub fn parent_of(&self, child: Entity) -> Option<Entity> {
        self.parents.get(&child).copied()
    }

    /// The names of `entity`'s components, sorted by name.
    ///
    /// Empty for an entity with no components, for an entity whose
    /// components have no registered snapshot name, and for a dead entity.
    #[must_use]
    pub fn component_names(&self, entity: Entity) -> Vec<&'static str> {
        if !self.contains(entity) {
            return Vec::new();
        }
        let Some(&(arch_id, _row)) = self.loc.get(&entity) else {
            return Vec::new();
        };
        let arch = &self.archetypes[arch_id as usize];
        let mut names: Vec<&'static str> = arch
            .layout
            .iter()
            .filter_map(|t| self.comp_name.get(t).copied())
            .filter(|n| !n.is_empty())
            .collect();
        names.sort_unstable();
        names
    }

    // -----------------------------------------------------------------------
    // Type-erased mutation, used by Commands and the inspector.
    // -----------------------------------------------------------------------

    /// Record a component type's size, name, fat-pointer rebuild function and
    /// drop function so the inspector can add, read and remove it without
    /// naming the Rust type.
    fn register_type_info(
        &mut self,
        type_id: TypeId,
        name: &'static str,
        size: usize,
        align: usize,
        as_dyn: fn(*const u8) -> *const dyn Component,
        drop: fn(*mut u8),
    ) {
        self.comp_size.entry(type_id).or_insert(size);
        self.comp_align.entry(type_id).or_insert(align.max(1));
        self.comp_as_dyn.entry(type_id).or_insert(as_dyn);
        self.comp_drop.entry(type_id).or_insert(drop);
        self.name_to_type.entry(name).or_insert(type_id);
        self.comp_name.entry(type_id).or_insert(name);
    }

    /// Register a component type for snapshots (and boxed insertion) under
    /// `name`: its size/alignment, trait-object rebuild and drop functions,
    /// its snapshot parser, and both name maps.
    ///
    /// `name` is the type's snapshot identity, so it must match on the
    /// saving and loading worlds. A component's [`Component::name`] should
    /// return the same name — that is what [`World::insert_boxed`] infers
    /// the type from — while snapshot restore inserts by this name directly
    /// and does not consult `name()`. Registering is idempotent. The
    /// built-in components are registered by [`register_builtins`] (and by
    /// `from_ron` on its fresh world); a game component must be registered
    /// here explicitly, once per world that saves or loads it — merely
    /// inserting it with [`World::insert`] records its type but no parser,
    /// so a snapshot naming it fails to load as an unknown component.
    pub fn register_component<C: Component>(&mut self, name: &'static str) {
        let type_id = TypeId::of::<C>();
        self.register_type_info(
            type_id,
            name,
            std::mem::size_of::<C>(),
            std::mem::align_of::<C>(),
            as_dyn_component::<C>,
            drop_component::<C>,
        );
        // `register_type_info` keeps the first name it was handed (a typed
        // `insert` may have recorded the trait default "" before this
        // registration); the explicit registration wins for its own maps.
        self.comp_name.insert(type_id, name);
        self.name_to_type.insert(name, type_id);
        self.comp_parse.insert(name, parse_component::<C>);
    }

    /// Insert a boxed component, inferring its type from [`Component::name`].
    ///
    /// The type must already be registered (by [`World::insert`] or
    /// [`register_builtins`]); the built-ins are, so the inspector can add any
    /// of them by dropping in a default value.
    pub fn insert_boxed(&mut self, entity: Entity, value: Box<dyn Component>) {
        let type_id = *self
            .name_to_type
            .get(value.name())
            .unwrap_or_else(|| panic!("component type '{}' is not registered", value.name()));
        self.comp_size
            .entry(type_id)
            .or_insert_with(|| std::mem::size_of_val(value.as_ref()));
        self.comp_align
            .entry(type_id)
            .or_insert_with(|| std::mem::align_of_val(value.as_ref()).max(1));
        let bytes = to_bytes_dyn(value.as_ref());
        std::mem::forget(value);
        self.insert_raw(entity, type_id, &bytes);
    }

    /// Insert a boxed component by type id, registering its size, fat-pointer
    /// rebuild and drop functions. Used by [`Commands`].
    pub fn insert_boxed_ty(
        &mut self,
        entity: Entity,
        type_id: TypeId,
        value: Box<dyn Component>,
        as_dyn: fn(*const u8) -> *const dyn Component,
        drop: fn(*mut u8),
    ) {
        self.register_type_info(
            type_id,
            value.name(),
            std::mem::size_of_val(value.as_ref()),
            std::mem::align_of_val(value.as_ref()),
            as_dyn,
            drop,
        );
        let bytes = to_bytes_dyn(value.as_ref());
        std::mem::forget(value);
        self.insert_raw(entity, type_id, &bytes);
    }

    /// Remove a component by type id.
    pub fn remove_boxed(&mut self, entity: Entity, type_id: TypeId) {
        self.remove_type(entity, type_id);
    }

    /// The entity's first component, as a trait object.
    pub fn get_boxed(&self, entity: Entity) -> Option<&dyn Component> {
        let &(arch_id, row) = self.loc.get(&entity)?;
        let arch = &self.archetypes[arch_id as usize];
        let type_id = *arch.layout.first()?;
        self.component_ref(arch_id, row, type_id)
    }

    /// A specific component of the entity, as a trait object.
    pub fn get_boxed_ty(&self, entity: Entity, type_id: TypeId) -> Option<&dyn Component> {
        let &(arch_id, row) = self.loc.get(&entity)?;
        self.component_ref(arch_id, row, type_id)
    }

    /// Clone a component out of the world by type id.
    pub fn get_boxed_cloned(&self, entity: Entity, type_id: TypeId) -> Option<Box<dyn Component>> {
        self.get_boxed_ty(entity, type_id).map(|c| c.clone_box())
    }

    /// True when the entity's component of `type_id` equals `other`, for the
    /// inspector's dirty tracking.
    pub fn equal_boxed(&self, entity: Entity, type_id: TypeId, other: &dyn Component) -> bool {
        self.get_boxed_ty(entity, type_id)
            .map(|c| c.equal(other))
            .unwrap_or(false)
    }

    /// Rebuild a `&dyn Component` from the stored bytes of one component.
    fn component_ref(&self, arch_id: u32, row: u32, type_id: TypeId) -> Option<&dyn Component> {
        let arch = &self.archetypes[arch_id as usize];
        let ci = arch.layout.iter().position(|t| *t == type_id)?;
        let as_dyn = *self.comp_as_dyn.get(&type_id)?;
        let ptr = unsafe {
            arch.base()
                .add(row as usize * arch.stride + arch.offsets[ci])
        };
        Some(unsafe { &*as_dyn(ptr) })
    }

    // -----------------------------------------------------------------------
    // World snapshots: save and restore the whole world as RON.
    // -----------------------------------------------------------------------

    /// Serialise this world as a canonical, deterministic RON snapshot
    /// ([`WorldSnapshot`]); see the module doc for the format, the ordering
    /// rule and what a snapshot does not cover.
    ///
    /// Pretty RON, in the settings-file style. Serialisation cannot fail
    /// for a well-formed snapshot; the error branch writes a comment line
    /// instead of panicking, which the reader then reports as a parse
    /// error (the `scene::serialize` pattern). Stored components with no
    /// snapshot name (the trait's empty default) are skipped, and a parent
    /// link to an entity that no longer exists is written as no parent.
    #[must_use]
    pub fn to_ron(&self) -> String {
        let mut rows: Vec<(Entity, Vec<(String, String)>)> = self
            .entities()
            .into_iter()
            .map(|e| (e, self.component_rows(e)))
            .collect();
        rows.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.index.cmp(&b.0.index)));
        let position: HashMap<Entity, u32> = rows
            .iter()
            .enumerate()
            .map(|(i, (e, _))| (*e, i as u32))
            .collect();
        let entities = rows
            .iter()
            .map(|(entity, components)| EntitySnapshot {
                components: components.clone(),
                parent: self
                    .parents
                    .get(entity)
                    .and_then(|p| position.get(p).copied()),
            })
            .collect();
        let snapshot = WorldSnapshot {
            version: WORLD_SNAPSHOT_VERSION,
            entities,
        };
        match ron::ser::to_string_pretty(&snapshot, ron::ser::PrettyConfig::default()) {
            Ok(text) => text,
            Err(e) => format!("// world snapshot could not be written: {e}\n"),
        }
    }

    /// Read a world back from RON written by [`World::to_ron`], with the
    /// built-in component types registered on the fresh world.
    ///
    /// # Errors
    ///
    /// Returns a message naming the problem when the text is not valid RON,
    /// when its version is 0 or newer than [`WORLD_SNAPSHOT_VERSION`], or
    /// when the snapshot fails validation (see [`World::from_ron_with`]).
    /// A game with custom components should use `from_ron_with` so its
    /// components are registered on the restored world.
    pub fn from_ron(text: &str) -> Result<World, String> {
        Self::from_ron_with(text, |_| {})
    }

    /// Read a world back from RON, running `register` on the fresh world
    /// after the built-ins are registered — the seam for custom components:
    /// `|w| w.register_component::<Health>("Health")`.
    ///
    /// The whole snapshot is validated before any entity is built: every
    /// component name must be known to the world (a built-in, or registered
    /// by `register`), no entity may list the same component twice, every
    /// component's RON must parse, and every parent index must be in range
    /// and not the entity itself. Any problem returns `Err` naming the
    /// snapshot entity index and the component or field at fault; no
    /// partial world escapes.
    ///
    /// # Errors
    ///
    /// Returns a message naming the problem when the text is not valid RON;
    /// when its `version` is 0 or newer than [`WORLD_SNAPSHOT_VERSION`] (a
    /// missing `version` defaults to 1); or on any validation failure
    /// above.
    pub fn from_ron_with(text: &str, register: impl FnOnce(&mut World)) -> Result<World, String> {
        let snapshot: WorldSnapshot =
            ron::from_str(text).map_err(|e| format!("world snapshot is not valid RON: {e}"))?;
        if snapshot.version > WORLD_SNAPSHOT_VERSION {
            return Err(format!(
                "world snapshot version {} is newer than the supported version {WORLD_SNAPSHOT_VERSION}",
                snapshot.version
            ));
        }
        if snapshot.version == 0 {
            return Err(format!(
                "world snapshot version 0 is not supported (expected {WORLD_SNAPSHOT_VERSION})"
            ));
        }
        let mut world = World::new();
        register_builtin_types(&mut world);
        register(&mut world);
        // Validate the whole snapshot before building anything, so a bad
        // snapshot never yields a partial world.
        let count = snapshot.entities.len();
        for (index, entity) in snapshot.entities.iter().enumerate() {
            let mut seen: Vec<&str> = Vec::with_capacity(entity.components.len());
            for (name, ron_text) in &entity.components {
                if seen.contains(&name.as_str()) {
                    return Err(format!("entity {index}: duplicate component '{name}'"));
                }
                seen.push(name.as_str());
                let Some(parser) = world.comp_parse.get(name.as_str()).copied() else {
                    return Err(format!(
                        "entity {index}: unknown component '{name}' (not a built-in and not registered with register_component)"
                    ));
                };
                if parser(ron_text).is_none() {
                    return Err(format!(
                        "entity {index}: component '{name}' does not parse from its saved RON"
                    ));
                }
            }
            if let Some(parent) = entity.parent {
                if parent as usize >= count {
                    return Err(format!(
                        "entity {index}: parent index {parent} is out of range (snapshot has {count} entities)"
                    ));
                }
                if parent as usize == index {
                    return Err(format!(
                        "entity {index}: parent index {parent} is the entity itself"
                    ));
                }
            }
        }
        // Spawn in snapshot order with no implicit Name; the Name component,
        // when the entity has one, arrives from the snapshot's own list.
        let mut handles: Vec<Entity> = Vec::with_capacity(count);
        for _ in &snapshot.entities {
            handles.push(world.spawn(""));
        }
        for (index, entity) in snapshot.entities.iter().enumerate() {
            let handle = handles[index];
            for (name, ron_text) in &entity.components {
                // Validation above proved each of these lookups, but they
                // stay `Err` branches rather than panics regardless.
                let Some(type_id) = world.name_to_type.get(name.as_str()).copied() else {
                    return Err(format!("entity {index}: unknown component '{name}'"));
                };
                let Some(parser) = world.comp_parse.get(name.as_str()).copied() else {
                    return Err(format!("entity {index}: unknown component '{name}'"));
                };
                let Some(as_dyn) = world.comp_as_dyn.get(&type_id).copied() else {
                    return Err(format!(
                        "entity {index}: component '{name}' has no registered type in this world"
                    ));
                };
                let Some(drop) = world.comp_drop.get(&type_id).copied() else {
                    return Err(format!(
                        "entity {index}: component '{name}' has no registered type in this world"
                    ));
                };
                let Some(value) = parser(ron_text) else {
                    return Err(format!(
                        "entity {index}: component '{name}' does not parse from its saved RON"
                    ));
                };
                world.insert_boxed_ty(handle, type_id, value, as_dyn, drop);
            }
        }
        for (index, entity) in snapshot.entities.iter().enumerate() {
            if let Some(parent) = entity.parent {
                world.set_parent(handles[index], handles[parent as usize]);
            }
        }
        Ok(world)
    }

    /// One entity's snapshot rows: `(name, RON)` per stored component,
    /// sorted by name. Components with no snapshot name are skipped (see
    /// [`World::to_ron`]).
    fn component_rows(&self, entity: Entity) -> Vec<(String, String)> {
        let Some(&(arch_id, row)) = self.loc.get(&entity) else {
            return Vec::new();
        };
        let arch = &self.archetypes[arch_id as usize];
        let mut rows: Vec<(String, String)> = arch
            .layout
            .iter()
            .filter_map(|type_id| {
                let name = self
                    .comp_name
                    .get(type_id)
                    .copied()
                    .filter(|n| !n.is_empty())?;
                let component = self.component_ref(arch_id, row, *type_id)?;
                Some((name.to_string(), component.to_ron()))
            })
            .collect();
        rows.sort();
        rows
    }

    // -----------------------------------------------------------------------
    // Queries.
    // -----------------------------------------------------------------------

    /// Every entity with an `A`. Rebuilt only when the layout changes.
    pub fn query1<A: Component>(&mut self) -> Query1<A> {
        let type_id = TypeId::of::<A>();
        if let Some(cached) = self.q1.get(&type_id)
            && cached.generation == self.layout_gen
        {
            return Query1 {
                entities: cached.entities.clone(),
                components: cached.ptrs.iter().map(|p| p.cast::<A>()).collect(),
            };
        }
        let mut entities = Vec::new();
        let mut ptrs = Vec::new();
        for arch in self.archetypes.iter() {
            if let Some(ci) = arch.layout.iter().position(|t| *t == type_id) {
                let base = arch.base();
                for (r, &e) in arch.entities.iter().enumerate() {
                    entities.push(e);
                    ptrs.push(unsafe {
                        base.add(r * arch.stride + arch.offsets[ci])
                            .cast::<()>()
                            .cast_mut()
                    });
                }
            }
        }
        self.q1.insert(
            type_id,
            CachedQ1 {
                generation: self.layout_gen,
                entities: entities.clone(),
                ptrs: ptrs.clone(),
            },
        );
        Query1 {
            entities,
            components: ptrs.iter().map(|p| p.cast::<A>()).collect(),
        }
    }

    /// Every entity with both an `A` and a `B`, as aligned pairs.
    pub fn query2<A: Component, B: Component>(&mut self) -> Query2<A, B> {
        let ta = TypeId::of::<A>();
        let tb = TypeId::of::<B>();
        let key = (ta, tb);
        if let Some(cached) = self.q2.get(&key)
            && cached.generation == self.layout_gen
        {
            return Query2 {
                entities: cached.entities.clone(),
                a: cached.a.iter().map(|p| p.cast::<A>()).collect(),
                b: cached.b.iter().map(|p| p.cast::<B>()).collect(),
            };
        }
        let mut entities = Vec::new();
        let mut a_ptrs = Vec::new();
        let mut b_ptrs = Vec::new();
        for arch in self.archetypes.iter() {
            if let (Some(ca), Some(cb)) = (
                arch.layout.iter().position(|t| *t == ta),
                arch.layout.iter().position(|t| *t == tb),
            ) {
                let base = arch.base();
                for (r, &e) in arch.entities.iter().enumerate() {
                    entities.push(e);
                    a_ptrs.push(unsafe {
                        base.add(r * arch.stride + arch.offsets[ca])
                            .cast::<()>()
                            .cast_mut()
                    });
                    b_ptrs.push(unsafe {
                        base.add(r * arch.stride + arch.offsets[cb])
                            .cast::<()>()
                            .cast_mut()
                    });
                }
            }
        }
        self.q2.insert(
            key,
            CachedQ2 {
                generation: self.layout_gen,
                entities: entities.clone(),
                a: a_ptrs.clone(),
                b: b_ptrs.clone(),
            },
        );
        Query2 {
            entities,
            a: a_ptrs.iter().map(|p| p.cast::<A>()).collect(),
            b: b_ptrs.iter().map(|p| p.cast::<B>()).collect(),
        }
    }

    // -----------------------------------------------------------------------
    // Commands and schedule.
    // -----------------------------------------------------------------------

    /// A fresh deferred-command queue.
    pub fn commands(&mut self) -> Commands {
        Commands::new()
    }

    /// Apply a deferred command queue.
    pub fn run_commands(&mut self, commands: &mut Commands) {
        commands.run(self);
    }

    /// Add a system that runs after `after`; the schedule's primary entry
    /// point.
    pub fn schedule_system<F>(&mut self, name: &str, after: Vec<String>, run: F)
    where
        F: FnMut(&mut World, f32, &mut Scheduler) + Send + Sync + 'static,
    {
        self.schedule.add(name, after, Vec::new(), run);
    }

    /// Add a system with both ordering constraints: it runs after every name
    /// in `after` and before every name in `before`.
    pub fn schedule_system_ordered<F>(
        &mut self,
        name: &str,
        after: Vec<String>,
        before: Vec<String>,
        run: F,
    ) where
        F: FnMut(&mut World, f32, &mut Scheduler) + Send + Sync + 'static,
    {
        self.schedule.add(name, after, before, run);
    }

    /// The current schedule.
    pub fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    /// Run every scheduled system once, in dependency order, sharing one
    /// scheduler. A cyclic schedule runs nothing rather than panicking
    /// mid-frame — and says so, once, instead of failing silently forever.
    pub fn run_scheduled(&mut self, dt: f32, scheduler: &mut Scheduler) {
        let order = match self.schedule.order() {
            Ok(order) => order,
            Err(names) => {
                // A schedule that runs nothing, every frame, with no diagnostic
                // is indistinguishable from a broken engine. Report the names.
                let message = format!("schedule cycle among {names:?}; no systems ran");
                if self.schedule.cycle_error.as_deref() != Some(message.as_str()) {
                    self.schedule.cycle_error = Some(message.clone());
                    eprintln!("rusty: {message}");
                }
                return;
            }
        };
        for idx in order {
            let noop: crate::ecs::schedule::SystemBody =
                Box::new(|_: &mut World, _: f32, _: &mut Scheduler| {});
            let mut run = std::mem::replace(&mut self.schedule.systems[idx].run, noop);
            // The system runs behind a no-op so a re-entrant call cannot recurse
            // into the schedule. The no-op has to be swapped back afterwards,
            // and it must be swapped back even if the system panics: restoring
            // on the line after the call meant one panicking frame left the
            // no-op installed and deleted that system for the rest of the
            // process, silently.
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let f: &mut (dyn FnMut(&mut World, f32, &mut Scheduler) + Send + Sync) = &mut run;
                f(self, dt, scheduler);
            }));
            self.schedule.systems[idx].run = run;
            if outcome.is_err() {
                // The system is back in place and the frame continues; the next
                // frame runs it again. Record and report the name once per
                // distinct system so a per-frame panicker does not flood the
                // console.
                let name = self.schedule.systems[idx].name.clone();
                if self.schedule.last_panicked.as_deref() != Some(name.as_str()) {
                    self.schedule.last_panicked = Some(name.clone());
                    eprintln!(
                        "rusty: scheduled system '{name}' panicked; it was restored and the frame continues"
                    );
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Internals.
    // -----------------------------------------------------------------------

    /// Find or create the archetype for a sorted component set.
    fn archetype_for(&mut self, layout: Vec<TypeId>) -> u32 {
        if let Some(&id) = self.layout_index.get(&layout) {
            return id;
        }
        let mut offsets = Vec::with_capacity(layout.len());
        let mut sizes = Vec::with_capacity(layout.len());
        let mut stride = 0usize;
        let mut max_align = 1usize;
        for &t in &layout {
            let size = *self
                .comp_size
                .get(&t)
                .expect("component size recorded before archetype build");
            let align = *self
                .comp_align
                .get(&t)
                .expect("component alignment recorded before archetype build");
            // Pad the slot up to the component's alignment so a deref through a
            // cached raw pointer is never misaligned.
            let pad = (align - (stride % align)) % align;
            stride += pad;
            offsets.push(stride);
            sizes.push(size);
            stride += size;
            max_align = max_align.max(align);
        }
        // The stride is a multiple of the largest alignment, so every row starts
        // aligned exactly like the first.
        let stride_pad = (max_align - (stride % max_align)) % max_align;
        stride += stride_pad;
        let id = self.archetypes.len() as u32;
        self.archetypes.push(Archetype {
            layout: layout.clone(),
            offsets,
            sizes,
            stride,
            max_align,
            entities: Vec::new(),
            block: Vec::new(),
        });
        self.layout_index.insert(layout, id);
        id
    }

    /// Insert raw bytes for `type_id`, migrating the entity to the target
    /// archetype.
    fn insert_raw(&mut self, entity: Entity, type_id: TypeId, bytes: &[u8]) {
        let &(arch_id, row) = self.loc.get(&entity).expect("insert on a missing entity");
        let src_layout = self.archetypes[arch_id as usize].layout.clone();
        let mut target_layout = src_layout.clone();
        if !target_layout.contains(&type_id) {
            target_layout.push(type_id);
            target_layout.sort();
        }
        let target_id = self.archetype_for(target_layout);

        if target_id == arch_id {
            // Already present: drop the old value's heap data, then overwrite.
            let arch = &mut self.archetypes[arch_id as usize];
            let ci = arch.layout.iter().position(|t| *t == type_id).unwrap();
            let off = row as usize * arch.stride + arch.offsets[ci];
            if let Some(drop_fn) = self.comp_drop.get(&type_id) {
                let ptr = unsafe { arch.block.as_mut_ptr().add(off) };
                drop_fn(ptr);
            }
            arch.block[off..off + bytes.len()].copy_from_slice(bytes);
            return;
        }

        // Snapshot the source record, then move into the target archetype.
        let (_src_stride, src_offsets, src_rec) = {
            let src = &self.archetypes[arch_id as usize];
            let stride = src.stride;
            (
                stride,
                src.offsets.clone(),
                src.block[row as usize * stride..(row as usize + 1) * stride].to_vec(),
            )
        };
        let target = &mut self.archetypes[target_id as usize];
        let new_row = target.entities.len();
        target.block.resize((new_row + 1) * target.stride, 0);
        let dst_rec = new_row * target.stride;
        for (ti, &t) in target.layout.iter().enumerate() {
            if let Some(si) = src_layout.iter().position(|x| *x == t) {
                let size = target.sizes[ti];
                let d = dst_rec + target.offsets[ti];
                let s = src_offsets[si];
                target.block[d..d + size].copy_from_slice(&src_rec[s..s + size]);
            }
        }
        let ci = target.layout.iter().position(|t| *t == type_id).unwrap();
        let d = dst_rec + target.offsets[ci];
        target.block[d..d + bytes.len()].copy_from_slice(bytes);
        target.entities.push(entity);

        self.remove_raw(arch_id, row);
        self.loc.insert(entity, (target_id, new_row as u32));
        self.layout_gen += 1;
    }

    /// Remove the component `type_id` from `entity`, migrating if needed.
    fn remove_type(&mut self, entity: Entity, type_id: TypeId) {
        let Some((arch_id, row)) = self.loc.get(&entity).copied() else {
            return;
        };
        let src_layout = self.archetypes[arch_id as usize].layout.clone();
        if !src_layout.contains(&type_id) {
            return;
        }
        let mut target_layout = src_layout.clone();
        target_layout.retain(|t| *t != type_id);
        let target_id = self.archetype_for(target_layout);
        if target_id == arch_id {
            return;
        }

        // Free the removed component's heap data in the source record; the
        // other components move to the target archetype unchanged.
        {
            let arch = &self.archetypes[arch_id as usize];
            let ci = arch.layout.iter().position(|t| *t == type_id).unwrap();
            if let Some(drop_fn) = self.comp_drop.get(&type_id) {
                let ptr = unsafe {
                    arch.block
                        .as_ptr()
                        .add(row as usize * arch.stride + arch.offsets[ci])
                        as *mut u8
                };
                drop_fn(ptr);
            }
        }

        let (_src_stride, src_offsets, src_rec) = {
            let src = &self.archetypes[arch_id as usize];
            let stride = src.stride;
            (
                stride,
                src.offsets.clone(),
                src.block[row as usize * stride..(row as usize + 1) * stride].to_vec(),
            )
        };
        let target = &mut self.archetypes[target_id as usize];
        let new_row = target.entities.len();
        target.block.resize((new_row + 1) * target.stride, 0);
        let dst_rec = new_row * target.stride;
        for (ti, &t) in target.layout.iter().enumerate() {
            if let Some(si) = src_layout.iter().position(|x| *x == t) {
                let size = target.sizes[ti];
                let d = dst_rec + target.offsets[ti];
                let s = src_offsets[si];
                target.block[d..d + size].copy_from_slice(&src_rec[s..s + size]);
            }
        }
        target.entities.push(entity);

        self.remove_raw(arch_id, row);
        self.loc.insert(entity, (target_id, new_row as u32));
        self.layout_gen += 1;
    }

    /// Drop every component stored in one record, freeing their heap data.
    fn drop_record_at(&self, arch_id: u32, row: u32) {
        let arch = &self.archetypes[arch_id as usize];
        let rec = row as usize * arch.stride;
        for (ci, &t) in arch.layout.iter().enumerate() {
            if let Some(drop_fn) = self.comp_drop.get(&t) {
                let ptr = unsafe { arch.block.as_ptr().add(rec + arch.offsets[ci]) as *mut u8 };
                drop_fn(ptr);
            }
        }
    }

    /// Swap-remove the entity at `row` from `arch_id`, fixing up locations.
    fn remove_raw(&mut self, arch_id: u32, row: u32) {
        let arch = &mut self.archetypes[arch_id as usize];
        let last = arch.entities.len() - 1;
        let row = row as usize;
        if row != last {
            let stride = arch.stride;
            arch.block
                .copy_within(last * stride..last * stride + stride, row * stride);
            let moved = arch.entities[last];
            arch.entities[row] = moved;
            self.loc.insert(moved, (arch_id, row as u32));
        }
        arch.entities.pop();
        arch.block.truncate(arch.entities.len() * arch.stride);
    }
}

impl Default for World {
    fn default() -> World {
        World::new()
    }
}

/// Register every built-in component with the reflection registry so the
/// inspector can see, spawn and serialise them, and with the world for
/// snapshot save/restore (see [`register_builtin_types`]).
pub fn register_builtins(registry: &mut Registry, world: &mut World) {
    register_builtin_types(world);
    register_builtin!(registry, Transform, true);
    register_builtin!(registry, Name, false);
    register_builtin!(registry, MeshHandle, false);
    register_builtin!(registry, Light, false);
    register_builtin!(registry, Camera, false);
    register_builtin!(registry, RigidBody, false);
    register_builtin!(registry, Collider, false);
    register_builtin!(registry, ParticleSystem, false);
    register_builtin!(registry, Skeleton, false);
    register_builtin!(registry, Animator, false);
}

/// Register the ten built-in component types with a world alone: size,
/// alignment, trait-object rebuild/drop, snapshot name and RON parser for
/// each. Factored out of [`register_builtins`] (which additionally fills the
/// reflection registry) so [`World::from_ron`] can prepare a fresh world
/// for snapshot restore without a registry.
pub(crate) fn register_builtin_types(world: &mut World) {
    world.register_component::<Transform>(Transform::NAME);
    world.register_component::<Name>(Name::NAME);
    world.register_component::<MeshHandle>(MeshHandle::NAME);
    world.register_component::<Light>(Light::NAME);
    world.register_component::<Camera>(Camera::NAME);
    world.register_component::<RigidBody>(RigidBody::NAME);
    world.register_component::<Collider>(Collider::NAME);
    world.register_component::<ParticleSystem>(ParticleSystem::NAME);
    world.register_component::<Skeleton>(Skeleton::NAME);
    world.register_component::<Animator>(Animator::NAME);
}

// ---------------------------------------------------------------------------
// Reflection bridge: wrap a Component so the Registry can hand it out as a
// ReflectValue.
// ---------------------------------------------------------------------------

/// Per-field property access for the inspector, indexed by the order in
/// [`Component::properties`].
trait Props {
    fn prop_string(&self, index: usize) -> String;
    fn prop_set_string(&mut self, index: usize, value: &str) -> bool;
    fn prop_float(&self, index: usize) -> f64;
    fn prop_set_float(&mut self, index: usize, value: f64);
    fn prop_bool(&self, index: usize) -> bool;
    fn prop_set_bool(&mut self, index: usize, value: bool);
}

/// A [`Component`] wrapped so the registry can clone, describe and serialise it
/// as a [`ReflectValue`].
struct ComponentValue<C: Component> {
    value: C,
    desc: &'static ComponentDesc,
}

impl<C: Component + Clone + Props> ReflectValue for ComponentValue<C> {
    fn clone_box(&self) -> Box<dyn ReflectValue> {
        Box::new(ComponentValue {
            value: self.value.clone(),
            desc: self.desc,
        })
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn desc(&self) -> &'static ComponentDesc {
        self.desc
    }
    fn get_string(&self, index: usize) -> String {
        self.value.prop_string(index)
    }
    fn set_string(&mut self, index: usize, value: &str) -> bool {
        self.value.prop_set_string(index, value)
    }
    fn get_float(&self, index: usize) -> f64 {
        self.value.prop_float(index)
    }
    fn set_float(&mut self, index: usize, value: f64) {
        self.value.prop_set_float(index, value)
    }
    fn get_bool(&self, index: usize) -> bool {
        self.value.prop_bool(index)
    }
    fn set_bool(&mut self, index: usize, value: bool) {
        self.value.prop_set_bool(index, value)
    }
    fn to_ron(&self) -> String {
        self.value.to_ron()
    }
    fn from_ron(&mut self, text: &str) -> bool {
        match C::from_ron(text) {
            Some(v) => {
                self.value = v;
                true
            }
            None => false,
        }
    }
    fn equal(&self, other: &dyn ReflectValue) -> bool {
        self.value.to_ron() == other.to_ron()
    }
}

// ---------------------------------------------------------------------------
// Property accessors for each built-in.
// ---------------------------------------------------------------------------

fn parse_f32(s: &str) -> Option<f32> {
    s.trim().parse().ok()
}

fn parse_vec3(s: &str) -> Option<Vec3> {
    let nums: Vec<f32> = s
        .split([',', ' ', '(', ')', '[', ']'])
        .filter(|t| !t.is_empty())
        .filter_map(parse_f32)
        .collect();
    if nums.len() >= 3 {
        Some(Vec3::new(nums[0], nums[1], nums[2]))
    } else {
        None
    }
}

fn fmt_vec3(v: Vec3) -> String {
    format!("({}, {}, {})", v.x, v.y, v.z)
}

impl Props for Transform {
    fn prop_string(&self, index: usize) -> String {
        match index {
            0 => fmt_vec3(self.position),
            1 => format!(
                "({}, {}, {}, {})",
                self.rotation[0], self.rotation[1], self.rotation[2], self.rotation[3]
            ),
            2 => fmt_vec3(self.scale),
            _ => String::new(),
        }
    }
    fn prop_set_string(&mut self, index: usize, value: &str) -> bool {
        match index {
            0 => match parse_vec3(value) {
                Some(v) => {
                    self.position = v;
                    true
                }
                None => false,
            },
            1 => {
                let nums: Vec<f32> = value
                    .split([',', ' ', '(', ')'])
                    .filter(|t| !t.is_empty())
                    .filter_map(parse_f32)
                    .collect();
                if nums.len() >= 4 {
                    self.rotation = [nums[0], nums[1], nums[2], nums[3]];
                    true
                } else {
                    false
                }
            }
            2 => match parse_vec3(value) {
                Some(v) => {
                    self.scale = v;
                    true
                }
                None => false,
            },
            _ => false,
        }
    }
    fn prop_float(&self, _index: usize) -> f64 {
        0.0
    }
    fn prop_set_float(&mut self, _index: usize, _value: f64) {}
    fn prop_bool(&self, _index: usize) -> bool {
        false
    }
    fn prop_set_bool(&mut self, _index: usize, _value: bool) {}
}

impl Props for Name {
    fn prop_string(&self, index: usize) -> String {
        if index == 0 {
            self.value.clone()
        } else {
            String::new()
        }
    }
    fn prop_set_string(&mut self, index: usize, value: &str) -> bool {
        if index == 0 {
            self.value = value.to_string();
            true
        } else {
            false
        }
    }
    fn prop_float(&self, _index: usize) -> f64 {
        0.0
    }
    fn prop_set_float(&mut self, _index: usize, _value: f64) {}
    fn prop_bool(&self, _index: usize) -> bool {
        false
    }
    fn prop_set_bool(&mut self, _index: usize, _value: bool) {}
}

impl Props for MeshHandle {
    fn prop_string(&self, index: usize) -> String {
        match index {
            0 => self.mesh.to_string(),
            1 => self.material.to_string(),
            _ => String::new(),
        }
    }
    fn prop_set_string(&mut self, index: usize, value: &str) -> bool {
        match index {
            0 => match value.trim().parse() {
                Ok(v) => {
                    self.mesh = v;
                    true
                }
                Err(_) => false,
            },
            1 => match value.trim().parse() {
                Ok(v) => {
                    self.material = v;
                    true
                }
                Err(_) => false,
            },
            _ => false,
        }
    }
    fn prop_float(&self, index: usize) -> f64 {
        match index {
            0 => self.mesh as f64,
            1 => self.material as f64,
            _ => 0.0,
        }
    }
    fn prop_set_float(&mut self, index: usize, value: f64) {
        match index {
            0 => self.mesh = value as u32,
            1 => self.material = value as u32,
            _ => {}
        }
    }
    fn prop_bool(&self, _index: usize) -> bool {
        false
    }
    fn prop_set_bool(&mut self, _index: usize, _value: bool) {}
}

impl Props for Light {
    fn prop_string(&self, index: usize) -> String {
        match index {
            0 => self.kind.label().to_string(),
            1 => fmt_vec3(Vec3::new(self.color[0], self.color[1], self.color[2])),
            2 => self.intensity.to_string(),
            3 => self.radius.to_string(),
            _ => String::new(),
        }
    }
    fn prop_set_string(&mut self, index: usize, value: &str) -> bool {
        match index {
            0 => match value.trim() {
                "Point" => {
                    self.kind = crate::ecs::component::LightKind::Point;
                    true
                }
                "Spot" => {
                    self.kind = crate::ecs::component::LightKind::Spot;
                    true
                }
                "Directional" => {
                    self.kind = crate::ecs::component::LightKind::Directional;
                    true
                }
                _ => false,
            },
            1 => match parse_vec3(value) {
                Some(v) => {
                    self.color = [v.x, v.y, v.z];
                    true
                }
                None => false,
            },
            2 => match parse_f32(value) {
                Some(v) => {
                    self.intensity = v;
                    true
                }
                None => false,
            },
            3 => match parse_f32(value) {
                Some(v) => {
                    self.radius = v;
                    true
                }
                None => false,
            },
            _ => false,
        }
    }
    fn prop_float(&self, index: usize) -> f64 {
        match index {
            2 => self.intensity as f64,
            3 => self.radius as f64,
            _ => 0.0,
        }
    }
    fn prop_set_float(&mut self, index: usize, value: f64) {
        match index {
            2 => self.intensity = value as f32,
            3 => self.radius = value as f32,
            _ => {}
        }
    }
    fn prop_bool(&self, _index: usize) -> bool {
        false
    }
    fn prop_set_bool(&mut self, _index: usize, _value: bool) {}
}

impl Props for Camera {
    fn prop_string(&self, index: usize) -> String {
        match index {
            0 => self.fov_y.to_string(),
            1 => self.near.to_string(),
            2 => self.far.to_string(),
            3 => self.active.to_string(),
            _ => String::new(),
        }
    }
    fn prop_set_string(&mut self, index: usize, value: &str) -> bool {
        match index {
            0 => match parse_f32(value) {
                Some(v) => {
                    self.fov_y = v;
                    true
                }
                None => false,
            },
            1 => match parse_f32(value) {
                Some(v) => {
                    self.near = v;
                    true
                }
                None => false,
            },
            2 => match parse_f32(value) {
                Some(v) => {
                    self.far = v;
                    true
                }
                None => false,
            },
            3 => match value.trim() {
                "true" => {
                    self.active = true;
                    true
                }
                "false" => {
                    self.active = false;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
    fn prop_float(&self, index: usize) -> f64 {
        match index {
            0 => self.fov_y as f64,
            1 => self.near as f64,
            2 => self.far as f64,
            _ => 0.0,
        }
    }
    fn prop_set_float(&mut self, index: usize, value: f64) {
        match index {
            0 => self.fov_y = value as f32,
            1 => self.near = value as f32,
            2 => self.far = value as f32,
            _ => {}
        }
    }
    fn prop_bool(&self, index: usize) -> bool {
        index == 3 && self.active
    }
    fn prop_set_bool(&mut self, index: usize, value: bool) {
        if index == 3 {
            self.active = value;
        }
    }
}

impl Props for RigidBody {
    fn prop_string(&self, index: usize) -> String {
        match index {
            0 => self.mass.to_string(),
            1 => self.linear_damping.to_string(),
            2 => self.angular_damping.to_string(),
            3 => self.gravity_scale.to_string(),
            4 => self.kinematic.to_string(),
            _ => String::new(),
        }
    }
    fn prop_set_string(&mut self, index: usize, value: &str) -> bool {
        match index {
            0 => match parse_f32(value) {
                Some(v) => {
                    self.mass = v;
                    true
                }
                None => false,
            },
            1 => match parse_f32(value) {
                Some(v) => {
                    self.linear_damping = v;
                    true
                }
                None => false,
            },
            2 => match parse_f32(value) {
                Some(v) => {
                    self.angular_damping = v;
                    true
                }
                None => false,
            },
            3 => match parse_f32(value) {
                Some(v) => {
                    self.gravity_scale = v;
                    true
                }
                None => false,
            },
            4 => match value.trim() {
                "true" => {
                    self.kinematic = true;
                    true
                }
                "false" => {
                    self.kinematic = false;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
    fn prop_float(&self, index: usize) -> f64 {
        match index {
            0 => self.mass as f64,
            1 => self.linear_damping as f64,
            2 => self.angular_damping as f64,
            3 => self.gravity_scale as f64,
            _ => 0.0,
        }
    }
    fn prop_set_float(&mut self, index: usize, value: f64) {
        match index {
            0 => self.mass = value as f32,
            1 => self.linear_damping = value as f32,
            2 => self.angular_damping = value as f32,
            3 => self.gravity_scale = value as f32,
            _ => {}
        }
    }
    fn prop_bool(&self, index: usize) -> bool {
        index == 4 && self.kinematic
    }
    fn prop_set_bool(&mut self, index: usize, value: bool) {
        if index == 4 {
            self.kinematic = value;
        }
    }
}

impl Props for Collider {
    fn prop_string(&self, index: usize) -> String {
        match index {
            0 => self.shape.label().to_string(),
            1 => fmt_vec3(self.half_extents),
            2 => self.radius.to_string(),
            _ => String::new(),
        }
    }
    fn prop_set_string(&mut self, index: usize, value: &str) -> bool {
        match index {
            0 => match value.trim() {
                "Box" => {
                    self.shape = crate::ecs::component::ColliderShape::Box;
                    true
                }
                "Sphere" => {
                    self.shape = crate::ecs::component::ColliderShape::Sphere;
                    true
                }
                "Capsule" => {
                    self.shape = crate::ecs::component::ColliderShape::Capsule;
                    true
                }
                "Trimesh" => {
                    self.shape = crate::ecs::component::ColliderShape::Trimesh;
                    true
                }
                _ => false,
            },
            1 => match parse_vec3(value) {
                Some(v) => {
                    self.half_extents = v;
                    true
                }
                None => false,
            },
            2 => match parse_f32(value) {
                Some(v) => {
                    self.radius = v;
                    true
                }
                None => false,
            },
            _ => false,
        }
    }
    fn prop_float(&self, index: usize) -> f64 {
        match index {
            2 => self.radius as f64,
            _ => 0.0,
        }
    }
    fn prop_set_float(&mut self, index: usize, value: f64) {
        if index == 2 {
            self.radius = value as f32;
        }
    }
    fn prop_bool(&self, _index: usize) -> bool {
        false
    }
    fn prop_set_bool(&mut self, _index: usize, _value: bool) {}
}

impl Props for ParticleSystem {
    fn prop_string(&self, index: usize) -> String {
        match index {
            0 => self.max_particles.to_string(),
            1 => self.emit_rate.to_string(),
            2 => self.lifetime.to_string(),
            3 => fmt_vec3(self.gravity),
            4 => format!(
                "({}, {}, {}, {})",
                self.color[0], self.color[1], self.color[2], self.color[3]
            ),
            _ => String::new(),
        }
    }
    fn prop_set_string(&mut self, index: usize, value: &str) -> bool {
        match index {
            0 => match value.trim().parse() {
                Ok(v) => {
                    self.max_particles = v;
                    true
                }
                Err(_) => false,
            },
            1 => match parse_f32(value) {
                Some(v) => {
                    self.emit_rate = v;
                    true
                }
                None => false,
            },
            2 => match parse_f32(value) {
                Some(v) => {
                    self.lifetime = v;
                    true
                }
                None => false,
            },
            3 => match parse_vec3(value) {
                Some(v) => {
                    self.gravity = v;
                    true
                }
                None => false,
            },
            4 => {
                let nums: Vec<f32> = value
                    .split([',', ' ', '(', ')'])
                    .filter(|t| !t.is_empty())
                    .filter_map(parse_f32)
                    .collect();
                if nums.len() >= 4 {
                    self.color = [nums[0], nums[1], nums[2], nums[3]];
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }
    fn prop_float(&self, index: usize) -> f64 {
        match index {
            0 => self.max_particles as f64,
            1 => self.emit_rate as f64,
            2 => self.lifetime as f64,
            _ => 0.0,
        }
    }
    fn prop_set_float(&mut self, index: usize, value: f64) {
        match index {
            0 => self.max_particles = value as u32,
            1 => self.emit_rate = value as f32,
            2 => self.lifetime = value as f32,
            _ => {}
        }
    }
    fn prop_bool(&self, _index: usize) -> bool {
        false
    }
    fn prop_set_bool(&mut self, _index: usize, _value: bool) {}
}

impl Props for Skeleton {
    fn prop_string(&self, index: usize) -> String {
        match index {
            0 => self.root.to_string(),
            1 => self.bone_count.to_string(),
            _ => String::new(),
        }
    }
    fn prop_set_string(&mut self, index: usize, value: &str) -> bool {
        match index {
            0 => match value.trim().parse() {
                Ok(v) => {
                    self.root = v;
                    true
                }
                Err(_) => false,
            },
            1 => match value.trim().parse() {
                Ok(v) => {
                    self.bone_count = v;
                    true
                }
                Err(_) => false,
            },
            _ => false,
        }
    }
    fn prop_float(&self, index: usize) -> f64 {
        match index {
            0 => self.root as f64,
            1 => self.bone_count as f64,
            _ => 0.0,
        }
    }
    fn prop_set_float(&mut self, index: usize, value: f64) {
        match index {
            0 => self.root = value as u32,
            1 => self.bone_count = value as u32,
            _ => {}
        }
    }
    fn prop_bool(&self, _index: usize) -> bool {
        false
    }
    fn prop_set_bool(&mut self, _index: usize, _value: bool) {}
}

impl Props for Animator {
    fn prop_string(&self, index: usize) -> String {
        match index {
            0 => self.clips.join(", "),
            1 => self.speed.to_string(),
            2 => self.playing.to_string(),
            3 => self.r#loop.to_string(),
            _ => String::new(),
        }
    }
    fn prop_set_string(&mut self, index: usize, value: &str) -> bool {
        match index {
            0 => {
                self.clips = value
                    .split([',', ' '])
                    .filter(|t| !t.is_empty())
                    .map(|t| t.to_string())
                    .collect();
                true
            }
            1 => match parse_f32(value) {
                Some(v) => {
                    self.speed = v;
                    true
                }
                None => false,
            },
            2 => match value.trim() {
                "true" => {
                    self.playing = true;
                    true
                }
                "false" => {
                    self.playing = false;
                    true
                }
                _ => false,
            },
            3 => match value.trim() {
                "true" => {
                    self.r#loop = true;
                    true
                }
                "false" => {
                    self.r#loop = false;
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }
    fn prop_float(&self, index: usize) -> f64 {
        match index {
            1 => self.speed as f64,
            _ => 0.0,
        }
    }
    fn prop_set_float(&mut self, index: usize, value: f64) {
        if index == 1 {
            self.speed = value as f32;
        }
    }
    fn prop_bool(&self, index: usize) -> bool {
        match index {
            2 => self.playing,
            3 => self.r#loop,
            _ => false,
        }
    }
    fn prop_set_bool(&mut self, index: usize, value: bool) {
        match index {
            2 => self.playing = value,
            3 => self.r#loop = value,
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Byte helpers.
// ---------------------------------------------------------------------------

fn to_bytes<C: Component>(c: &C) -> Vec<u8> {
    unsafe {
        let size = std::mem::size_of_val(c);
        let mut v = Vec::with_capacity(size);
        std::ptr::copy_nonoverlapping(c as *const C as *const u8, v.as_mut_ptr(), size);
        v.set_len(size);
        v
    }
}

fn to_bytes_dyn(c: &dyn Component) -> Vec<u8> {
    unsafe {
        let size = std::mem::size_of_val(c);
        let mut v = Vec::with_capacity(size);
        std::ptr::copy_nonoverlapping(c as *const dyn Component as *const u8, v.as_mut_ptr(), size);
        v.set_len(size);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::component::{MeshHandle, Name, Transform};
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};

    /// Test 1: spawn 100, despawn 50, spawn 50. Every live entity is distinct
    /// and no stale handle equals a live one.
    #[test]
    fn generational_entities_never_alias() {
        let mut world = World::new();
        let first: Vec<Entity> = (0..100).map(|i| world.spawn(&format!("e{i}"))).collect();
        for &e in &first[..50] {
            world.despawn(e);
        }
        let second: Vec<Entity> = (0..50).map(|i| world.spawn(&format!("f{i}"))).collect();

        let live = world.entities();
        assert_eq!(live.len(), 100);
        let mut seen = HashSet::new();
        for &e in &live {
            assert!(seen.insert(e), "duplicate live entity {e:?}");
        }
        // The 50 despawned handles are stale: none may name a live entity.
        for &stale in &first[..50] {
            assert!(!world.contains(stale), "stale entity still reported live");
            assert!(!live.contains(&stale), "stale entity aliases a live one");
        }
        // The recycled slots now hold the second batch.
        for &e in &second {
            assert!(world.contains(e), "recycled entity missing");
        }
    }

    /// Test 2: 1000 entities, add a component to 500, remove it from 250.
    /// query1 returns exactly the right entities, with no duplicates.
    #[test]
    fn archetype_migration_query_is_exact() {
        let mut world = World::new();
        let all: Vec<Entity> = (0..1000).map(|i| world.spawn(&format!("e{i}"))).collect();
        for &e in &all[..500] {
            world.insert(
                e,
                MeshHandle {
                    mesh: 1,
                    material: 2,
                },
            );
        }
        for &e in &all[..250] {
            world.remove::<MeshHandle>(e);
        }

        let q = world.query1::<MeshHandle>();
        assert_eq!(q.entities.len(), 250);
        let mut seen = HashSet::new();
        for &e in &q.entities {
            assert!(seen.insert(e), "duplicate entity {e:?}");
            assert!(all[250..500].contains(&e), "unexpected entity {e:?}");
        }
        for &e in &all[250..500] {
            assert!(seen.contains(&e), "missing entity {e:?}");
        }
    }

    /// Test 3: query2 returns aligned (entity, A, B) triples.
    #[test]
    fn query2_returns_aligned_pairs() {
        let mut world = World::new();
        let mut entities = Vec::new();
        for i in 0..10 {
            let e = world.spawn("");
            world.insert(
                e,
                Transform {
                    position: Vec3::new(i as f32, 0.0, 0.0),
                    ..Default::default()
                },
            );
            world.insert(
                e,
                Name {
                    value: format!("n{i}"),
                },
            );
            entities.push(e);
        }
        let q = world.query2::<Transform, Name>();
        assert_eq!(q.entities.len(), 10);
        let mut seen = HashSet::new();
        for (e, a, b) in q.iter() {
            assert!(seen.insert(e), "duplicate entity {e:?}");
            let idx: usize = b.value[1..].parse().unwrap();
            assert_eq!(
                a.position.x, idx as f32,
                "Transform and Name misaligned for {e:?}"
            );
        }
        assert_eq!(seen.len(), 10);
        for &e in &entities {
            assert!(seen.contains(&e), "entity {e:?} missing from query2");
        }
    }

    /// Test 6: run_scheduled runs every system exactly once, in order.
    #[test]
    fn run_scheduled_runs_each_system_once_in_order() {
        let mut world = World::new();
        let mut scheduler = Scheduler::new(1);
        let log = Arc::new(Mutex::new(Vec::new()));
        for name in ["a", "b", "c"] {
            let log = log.clone();
            let name = name.to_string();
            let sys_name = name.clone();
            world.schedule_system(&sys_name, vec![], move |_w, _dt, _s| {
                log.lock().unwrap().push(name.clone());
            });
        }
        world.run_scheduled(1.0 / 60.0, &mut scheduler);
        assert_eq!(*log.lock().unwrap(), vec!["a", "b", "c"]);
        world.run_scheduled(1.0 / 60.0, &mut scheduler);
        assert_eq!(*log.lock().unwrap(), vec!["a", "b", "c", "a", "b", "c"]);
    }

    /// A `before` constraint orders a system ahead of the named one — the
    /// parameter `Schedule::add` always took, unreachable through the public
    /// API until `schedule_system_ordered` existed.
    #[test]
    fn before_constraints_order_through_the_public_api() {
        let mut world = World::new();
        let mut scheduler = Scheduler::new(1);
        let log = Arc::new(Mutex::new(Vec::new()));
        let l1 = log.clone();
        world.schedule_system_ordered(
            "first",
            vec![],
            vec!["second".to_string()],
            move |_w, _d, _s| {
                l1.lock().unwrap().push("first".to_string());
            },
        );
        let l2 = log.clone();
        world.schedule_system("second", vec![], move |_w, _d, _s| {
            l2.lock().unwrap().push("second".to_string());
        });
        world.run_scheduled(1.0 / 60.0, &mut scheduler);
        assert_eq!(
            *log.lock().unwrap(),
            vec!["first".to_string(), "second".to_string()],
            "before ordered first ahead of second without an after edge"
        );
    }

    /// A cyclic schedule runs nothing — and says so. The names of the systems
    /// involved are recorded on the schedule instead of vanishing into a
    /// silent `return` that is indistinguishable from a broken engine.
    #[test]
    fn cyclic_schedule_is_reported_not_silent() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut world = World::new();
        let mut scheduler = Scheduler::new(1);
        let ran = Arc::new(AtomicBool::new(false));
        for (name, after) in [("a", "b"), ("b", "a")] {
            let ran = ran.clone();
            world.schedule_system(name, vec![after.to_string()], move |_w, _d, _s| {
                ran.store(true, Ordering::SeqCst);
            });
        }
        world.run_scheduled(1.0 / 60.0, &mut scheduler);
        world.run_scheduled(1.0 / 60.0, &mut scheduler);
        assert!(
            !ran.load(Ordering::SeqCst),
            "a cyclic schedule runs nothing"
        );
        let err = world
            .schedule
            .cycle_error
            .as_deref()
            .expect("the cycle is reported");
        assert!(err.contains('a') && err.contains('b'), "{err}");
    }

    /// A panicking system is restored, reported by name, and runs again on the
    /// next frame — it is not silently deleted, and the failure is not silent.
    #[test]
    fn panicking_system_is_restored_and_reported() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut world = World::new();
        let mut scheduler = Scheduler::new(1);
        let runs = Arc::new(AtomicUsize::new(0));
        let counter = runs.clone();
        world.schedule_system("boom", vec![], move |_w, _d, _s| {
            if counter.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("first frame only");
            }
        });
        world.run_scheduled(1.0 / 60.0, &mut scheduler);
        world.run_scheduled(1.0 / 60.0, &mut scheduler);
        assert_eq!(runs.load(Ordering::SeqCst), 2, "ran again after the panic");
        assert_eq!(world.schedule.last_panicked.as_deref(), Some("boom"));
    }

    /// Test 8: register_builtins puts every built-in name in the registry, and
    /// registry.spawn(type_id) produces a value whose to_ron parses back.
    #[test]
    fn register_builtins_populates_the_registry() {
        let mut registry = Registry::new();
        let mut world = World::new();
        register_builtins(&mut registry, &mut world);

        let builtins = [
            "Transform",
            "Name",
            "MeshHandle",
            "Light",
            "Camera",
            "RigidBody",
            "Collider",
            "ParticleSystem",
            "Skeleton",
            "Animator",
        ];
        for name in builtins {
            let id = registry
                .id_of(name)
                .unwrap_or_else(|| panic!("{name} not registered"));
            let value = registry.spawn(id).expect("factory produced a value");
            let text = value.to_ron();
            assert!(!text.is_empty(), "{name} produced empty RON");
        }

        // A spawned Transform's RON parses back through the component.
        let tid = registry.id_of("Transform").unwrap();
        let text = registry.spawn(tid).unwrap().to_ron();
        assert!(
            Transform::from_ron(&text).is_some(),
            "registry Transform RON did not parse: {text}"
        );
        let nid = registry.id_of("Name").unwrap();
        let text = registry.spawn(nid).unwrap().to_ron();
        assert!(
            Name::from_ron(&text).is_some(),
            "registry Name RON did not parse: {text}"
        );
    }

    /// Test 10: despawn removes the entity from every query.
    #[test]
    fn despawn_removes_from_every_query() {
        let mut world = World::new();
        let mut entities = Vec::new();
        for i in 0..5 {
            let e = world.spawn(&format!("e{i}"));
            world.insert(e, Transform::default());
            world.insert(
                e,
                MeshHandle {
                    mesh: i,
                    material: 0,
                },
            );
            entities.push(e);
        }
        assert_eq!(world.query1::<Transform>().entities.len(), 5);
        assert_eq!(world.query1::<MeshHandle>().entities.len(), 5);
        assert_eq!(world.query2::<Transform, MeshHandle>().entities.len(), 5);

        world.despawn(entities[0]);
        world.despawn(entities[1]);

        assert_eq!(world.query1::<Transform>().entities.len(), 3);
        assert_eq!(world.query1::<MeshHandle>().entities.len(), 3);
        assert_eq!(world.query2::<Transform, MeshHandle>().entities.len(), 3);
        let t = world.query1::<Transform>();
        assert!(!t.entities.contains(&entities[0]));
        assert!(!t.entities.contains(&entities[1]));
    }
}
