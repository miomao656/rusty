//! Scene graph: the node hierarchy, local and world transforms, visibility and
//! the string-valued components the editor edits.
//!
//! The graph owns the hierarchy and the transform data; the ECS world owns
//! component storage. [`SceneGraph::spawn`] allocates a generational
//! `Entity` itself, because it has no world to ask, while [`SceneGraph::load`]
//! and [`SceneGraph::import_gltf`] take a `&mut ecs::World`, spawn the node's
//! entity there and record it through [`SceneGraph::set_world_entity`]. The
//! graph's own allocator is always pushed past every index the world has
//! handed out, so a graph-spawned node can never collide with a world-spawned
//! one.

use crate::asset::TextureData;
use crate::asset::server::AssetServer;
use crate::ecs;
use crate::ecs::component::{
    MeshHandle as EcsMeshHandle, Name as EcsName, Transform as EcsTransform,
};
use crate::math::{Mat4, Vec3, Vec4};
use crate::scene::gltf::{self, GltfImport};
use crate::scene::serialize::{NodeFile, SceneFile, VERSION, from_ron, to_ron};

/// Identity rotation, x y z w.
const IDENTITY_ROTATION: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// True when `a` and `b` name the same entity, index and generation alike.
fn same(a: ecs::Entity, b: ecs::Entity) -> bool {
    a.index == b.index && a.generation == b.generation
}

/// One scene node: identity, hierarchy, local transform and components.
#[derive(Clone, Debug)]
struct Node {
    /// The entity this node is known by inside the graph.
    entity: ecs::Entity,
    /// The entity the same node has in the ECS world, when one was spawned.
    world_entity: Option<ecs::Entity>,
    /// Node name.
    name: String,
    /// Parent node, or `None` for a root.
    parent: Option<ecs::Entity>,
    /// Child nodes, in attach order.
    children: Vec<ecs::Entity>,
    /// Local translation.
    position: Vec3,
    /// Local rotation, x y z w.
    rotation: [f32; 4],
    /// Local scale.
    scale: Vec3,
    /// False hides the node and its subtree.
    visible: bool,
    /// Component name to RON value pairs, in attach order.
    components: Vec<(String, String)>,
}

impl Node {
    /// A node at the origin with identity rotation, unit scale and no components.
    fn new(entity: ecs::Entity, name: &str) -> Node {
        Node {
            entity,
            world_entity: None,
            name: name.to_string(),
            parent: None,
            children: Vec::new(),
            position: Vec3::ZERO,
            rotation: IDENTITY_ROTATION,
            scale: Vec3::ONE,
            visible: true,
            components: Vec::new(),
        }
    }

    /// The node's local transform as a matrix: translate, then rotate, then scale.
    fn local_matrix(&self) -> Mat4 {
        Mat4::translation(self.position)
            * rotation_matrix(self.rotation)
            * Mat4::scaling(self.scale)
    }
}

/// The scene graph: every node, its place in the hierarchy and its transform.
#[derive(Debug, Default)]
pub struct SceneGraph {
    /// Node slots indexed by entity index; `None` is a freed slot.
    nodes: Vec<Option<Node>>,
    /// Generation per slot index, bumped whenever a slot is freed.
    generations: Vec<u32>,
    /// Next slot index the graph will hand out.
    next_index: u32,
    /// Plugin-registered scene formats, keyed by file extension.
    pub formats: crate::scene::format::FormatRegistry,
}

impl SceneGraph {
    /// An empty graph.
    pub fn new() -> SceneGraph {
        SceneGraph::default()
    }

    /// Slot index of `e` when it is a live node, else `None`.
    fn live_index(&self, e: ecs::Entity) -> Option<usize> {
        let i = e.index as usize;
        let node = self.nodes.get(i)?;
        if node.as_ref().map(|n| same(n.entity, e)).unwrap_or(false) {
            Some(i)
        } else {
            None
        }
    }

    /// The live node at `e`, if any.
    fn node(&self, e: ecs::Entity) -> Option<&Node> {
        self.live_index(e).and_then(|i| self.nodes[i].as_ref())
    }

    /// The live node at `e`, mutably, if any.
    fn node_mut(&mut self, e: ecs::Entity) -> Option<&mut Node> {
        let i = self.live_index(e)?;
        self.nodes[i].as_mut()
    }

    /// Hand out a fresh generational entity and an empty slot for it.
    fn alloc(&mut self, name: &str) -> ecs::Entity {
        let index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        let slot = index as usize;
        if self.generations.len() <= slot {
            self.generations.resize(slot + 1, 0);
        }
        let entity = ecs::Entity {
            index,
            generation: self.generations[slot],
        };
        self.nodes.push(Some(Node::new(entity, name)));
        entity
    }

    /// Push the graph allocator past every index the world has handed out, so
    /// graph-spawned nodes never reuse a world-spawned entity.
    fn reserve_past(&mut self, e: ecs::Entity) {
        let slot = e.index as usize + 1;
        if self.next_index < e.index.saturating_add(1) {
            self.next_index = e.index.saturating_add(1);
        }
        if self.generations.len() < slot {
            self.generations.resize(slot, 0);
        }
    }

    /// Spawn a root node named `name` and return its entity.
    ///
    /// The entity is allocated by the graph, not by the ECS world: `spawn` has
    /// no world to ask. The caller owns syncing it into the world and records
    /// the result with [`SceneGraph::set_world_entity`].
    pub fn spawn(&mut self, name: &str) -> ecs::Entity {
        self.alloc(name)
    }

    /// Remove a node, free its slot and detach its children.
    ///
    /// The node's children survive as roots. The mirrored ECS entity is left
    /// for the caller to despawn, because `despawn` has no world to ask.
    pub fn despawn(&mut self, e: ecs::Entity) {
        let Some(i) = self.live_index(e) else { return };
        let Some(node) = self.nodes[i].take() else {
            return;
        };
        self.generations[i] = self.generations[i].wrapping_add(1);
        if let Some(parent) = node.parent
            && let Some(pi) = self.live_index(parent)
            && let Some(parent_node) = self.nodes[pi].as_mut()
        {
            parent_node.children.retain(|c| !same(*c, e));
        }
        for child in &node.children {
            if let Some(ci) = self.live_index(*child)
                && let Some(child_node) = self.nodes[ci].as_mut()
            {
                child_node.parent = None;
            }
        }
    }

    /// True when `e` is a live node of this graph.
    pub fn contains(&self, e: ecs::Entity) -> bool {
        self.live_index(e).is_some()
    }

    /// The node's name, or the empty string for an unknown entity.
    pub fn name(&self, e: ecs::Entity) -> String {
        self.node(e).map(|n| n.name.clone()).unwrap_or_default()
    }

    /// Rename a node. Unknown entities are ignored.
    pub fn set_name(&mut self, e: ecs::Entity, name: &str) {
        if let Some(node) = self.node_mut(e) {
            node.name = name.to_string();
        }
    }

    /// Reparent `child` under `parent`. Returns false when the call was
    /// ignored — unknown node, self-parenting, or a cycle — so callers can
    /// avoid recording work that never happened.
    ///
    /// The child is detached from its old parent first. The cycle guard reads
    /// the hierarchy bottom-up: the call is refused when `child` is `parent`
    /// or above it — i.e. when `parent` sits inside `child`'s own subtree, the
    /// only arrangement that would close a cycle. Moving a node *under one of
    /// its ancestors* is legal and stays allowed.
    pub fn parent(&mut self, child: ecs::Entity, parent: ecs::Entity) -> bool {
        if !self.contains(child) || !self.contains(parent) || same(child, parent) {
            return false;
        }
        if self.is_ancestor_of(parent, child) {
            return false;
        }
        if let Some(old) = self.node(child).and_then(|n| n.parent)
            && let Some(oi) = self.live_index(old)
            && let Some(old_parent) = self.nodes[oi].as_mut()
        {
            old_parent.children.retain(|c| !same(*c, child));
        }
        if let Some(node) = self.node_mut(child) {
            node.parent = Some(parent);
        }
        if let Some(parent_node) = self.node_mut(parent)
            && !parent_node.children.iter().any(|c| same(*c, child))
        {
            parent_node.children.push(child);
        }
        true
    }

    /// Detach `child` from its parent, making it a root. Returns false when
    /// the node is unknown or already a root.
    pub fn detach(&mut self, child: ecs::Entity) -> bool {
        if !self.contains(child) {
            return false;
        }
        let Some(old) = self.node(child).and_then(|n| n.parent) else {
            return false;
        };
        if let Some(node) = self.node_mut(child) {
            node.parent = None;
        }
        if let Some(oi) = self.live_index(old)
            && let Some(old_parent) = self.nodes[oi].as_mut()
        {
            old_parent.children.retain(|c| !same(*c, child));
        }
        true
    }

    /// True when `ancestor` is `of` or above it in the hierarchy.
    fn is_ancestor_of(&self, of: ecs::Entity, ancestor: ecs::Entity) -> bool {
        let mut current = Some(of);
        while let Some(e) = current {
            if same(e, ancestor) {
                return true;
            }
            current = self.node(e).and_then(|n| n.parent);
        }
        false
    }

    /// Direct children of `e`, in attach order.
    pub fn children(&self, e: ecs::Entity) -> Vec<ecs::Entity> {
        self.node(e).map(|n| n.children.clone()).unwrap_or_default()
    }

    /// Every live node, in slot order.
    pub fn nodes(&self) -> Vec<ecs::Entity> {
        self.nodes.iter().flatten().map(|n| n.entity).collect()
    }

    /// Local translation of `e`.
    pub fn position(&self, e: ecs::Entity) -> Vec3 {
        self.node(e).map(|n| n.position).unwrap_or(Vec3::ZERO)
    }

    /// Set the local translation of `e`.
    pub fn set_position(&mut self, e: ecs::Entity, p: Vec3) {
        if let Some(node) = self.node_mut(e) {
            node.position = p;
        }
    }

    /// Local rotation of `e` as a quaternion, x y z w.
    pub fn rotation(&self, e: ecs::Entity) -> [f32; 4] {
        self.node(e)
            .map(|n| n.rotation)
            .unwrap_or(IDENTITY_ROTATION)
    }

    /// Set the local rotation of `e`, x y z w.
    pub fn set_rotation(&mut self, e: ecs::Entity, r: [f32; 4]) {
        if let Some(node) = self.node_mut(e) {
            node.rotation = r;
        }
    }

    /// Local scale of `e`.
    pub fn scale(&self, e: ecs::Entity) -> Vec3 {
        self.node(e).map(|n| n.scale).unwrap_or(Vec3::ONE)
    }

    /// Set the local scale of `e`.
    pub fn set_scale(&mut self, e: ecs::Entity, s: Vec3) {
        if let Some(node) = self.node_mut(e) {
            node.scale = s;
        }
    }

    /// World transform of `e`: every ancestor's transform composed down from
    /// the root, then this node's own. Unknown entities give the identity.
    pub fn world_transform(&self, e: ecs::Entity) -> Mat4 {
        self.world_transform_of(e).unwrap_or(Mat4::IDENTITY)
    }

    /// Recursive world transform, or `None` for an unknown entity.
    fn world_transform_of(&self, e: ecs::Entity) -> Option<Mat4> {
        let node = self.node(e)?;
        let local = node.local_matrix();
        match node.parent {
            Some(parent) => Some(self.world_transform_of(parent)? * local),
            None => Some(local),
        }
    }

    /// True when the node renders.
    pub fn visible(&self, e: ecs::Entity) -> bool {
        self.node(e).map(|n| n.visible).unwrap_or(false)
    }

    /// Show or hide a node.
    pub fn set_visible(&mut self, e: ecs::Entity, v: bool) {
        if let Some(node) = self.node_mut(e) {
            node.visible = v;
        }
    }

    /// Attach a component value to a node, replacing one of the same name.
    ///
    /// Returns false for an unknown entity.
    pub fn set_component(&mut self, e: ecs::Entity, name: &str, ron: &str) -> bool {
        match self.node_mut(e) {
            None => false,
            Some(node) => {
                match node.components.iter_mut().find(|(k, _)| k == name) {
                    Some(slot) => slot.1 = ron.to_string(),
                    None => node.components.push((name.to_string(), ron.to_string())),
                }
                true
            }
        }
    }

    /// The RON value of component `name` on `e`, or `None`.
    pub fn component(&self, e: ecs::Entity, name: &str) -> Option<String> {
        self.node(e)?
            .components
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.clone())
    }

    /// Names of every component on `e`, in attach order.
    pub fn components(&self, e: ecs::Entity) -> Vec<String> {
        self.node(e)
            .map(|n| n.components.iter().map(|(k, _)| k.clone()).collect())
            .unwrap_or_default()
    }

    /// The ECS-world entity mirrored for this node, if the node has one.
    pub fn world_entity(&self, e: ecs::Entity) -> Option<ecs::Entity> {
        self.node(e).and_then(|n| n.world_entity)
    }

    /// Record the ECS-world entity that mirrors this node.
    pub fn set_world_entity(&mut self, e: ecs::Entity, world_entity: ecs::Entity) {
        if let Some(node) = self.node_mut(e) {
            node.world_entity = Some(world_entity);
        }
    }

    /// The scene file describing every live node, roots first by slot order.
    fn scene_file(&self) -> SceneFile {
        let live = self.nodes();
        let nodes = live
            .iter()
            .filter_map(|e| self.node(*e))
            .map(|node| NodeFile {
                name: node.name.clone(),
                parent: node
                    .parent
                    .filter(|p| self.contains(*p))
                    .map(|p| p.index as usize),
                position: [node.position.x, node.position.y, node.position.z],
                rotation: node.rotation,
                scale: [node.scale.x, node.scale.y, node.scale.z],
                visible: node.visible,
                components: node.components.clone(),
            })
            .collect();
        SceneFile {
            version: VERSION,
            nodes,
        }
    }

    /// Write the scene to RON at `path`.
    ///
    /// # Errors
    ///
    /// Returns a message naming the problem when the file cannot be written.
    pub fn save(&self, path: &str) -> Result<(), String> {
        std::fs::write(path, to_ron(&self.scene_file()))
            .map_err(|e| format!("could not write scene {path}: {e}"))
    }

    /// Replace the whole scene with the RON file at `path`.
    ///
    /// Every node currently in the graph is removed first. Each file node gets
    /// an entity from `world`, a `Transform` and a `Name` component, and the
    /// entity is recorded as the node's mirror.
    ///
    /// # Errors
    ///
    /// Returns a message naming the problem when the file cannot be read or is
    /// not a well-formed scene.
    pub fn load(
        &mut self,
        path: &str,
        world: &mut ecs::World,
        _assets: &mut AssetServer,
    ) -> Result<(), String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("could not read scene {path}: {e}"))?;
        let file = from_ron(&text)?;
        self.clear();
        let mut entities = Vec::with_capacity(file.nodes.len());
        for node_file in &file.nodes {
            let entity = world.spawn(&node_file.name);
            self.reserve_past(entity);
            world.insert(
                entity,
                EcsTransform {
                    position: Vec3::new(
                        node_file.position[0],
                        node_file.position[1],
                        node_file.position[2],
                    ),
                    rotation: node_file.rotation,
                    scale: Vec3::new(node_file.scale[0], node_file.scale[1], node_file.scale[2]),
                },
            );
            world.insert(
                entity,
                EcsName {
                    value: node_file.name.clone(),
                },
            );
            let node = self.attach(
                entity,
                &node_file.name,
                Vec3::new(
                    node_file.position[0],
                    node_file.position[1],
                    node_file.position[2],
                ),
                node_file.rotation,
                Vec3::new(node_file.scale[0], node_file.scale[1], node_file.scale[2]),
            );
            self.set_world_entity(node, entity);
            self.set_visible(node, node_file.visible);
            entities.push(node);
        }
        for (i, node_file) in file.nodes.iter().enumerate() {
            if let Some(parent) = node_file.parent
                && let Some(parent_entity) = entities.get(parent)
            {
                self.parent(entities[i], *parent_entity);
            }
            for (name, value) in &node_file.components {
                self.set_component(entities[i], name, value);
            }
        }
        Ok(())
    }

    /// Import the glTF file at `path` as a subtree and return its root node.
    ///
    /// Every glTF mesh is registered with `assets` and every glTF node gets an
    /// entity from `world` carrying a `Transform`, a `Name` and, when the node
    /// has a mesh, a `MeshHandle` component.
    ///
    /// Every image is registered with `assets` as an in-memory texture under
    /// its image name (cached by name, so a second import reuses the slot).
    /// A mesh whose material carries a `baseColorTexture` gets the texture's
    /// handle in `MeshHandle::material` — the index the deferred renderer
    /// seam will bind — and every materialled node carries a `Material`
    /// component naming its material.
    ///
    /// # Errors
    ///
    /// Returns a message naming the problem when the file cannot be read, is
    /// not valid glTF, or contains no nodes.
    pub fn import_gltf(
        &mut self,
        path: &str,
        world: &mut ecs::World,
        assets: &mut AssetServer,
    ) -> Result<ecs::Entity, String> {
        let import: GltfImport = gltf::parse(path)?;
        if import.nodes.is_empty() {
            return Err(format!("glTF file {path} contains no nodes"));
        }
        let mut meshes = Vec::with_capacity(import.meshes.len());
        for mesh in &import.meshes {
            meshes.push(assets.add_mesh(
                &mesh.name,
                mesh.positions.clone(),
                mesh.normals.clone(),
                mesh.uvs.clone(),
                mesh.indices.clone(),
            ));
        }
        // Every image becomes a texture, keyed by name.
        let mut image_handles = Vec::with_capacity(import.images.len());
        for image in &import.images {
            image_handles.push(assets.add_bytes_texture(
                &image.name,
                TextureData {
                    width: image.width,
                    height: image.height,
                    rgba: image.rgba.clone(),
                    has_alpha: image.rgba.chunks(4).any(|px| px[3] != 255),
                    // PNG and JPEG are sRGB by specification.
                    srgb: true,
                },
            ));
        }
        let mut entities = Vec::with_capacity(import.nodes.len());
        for node_file in &import.nodes {
            let entity = world.spawn(&node_file.name);
            self.reserve_past(entity);
            world.insert(
                entity,
                EcsTransform {
                    position: Vec3::new(
                        node_file.translation[0],
                        node_file.translation[1],
                        node_file.translation[2],
                    ),
                    rotation: node_file.rotation,
                    scale: Vec3::new(node_file.scale[0], node_file.scale[1], node_file.scale[2]),
                },
            );
            world.insert(
                entity,
                EcsName {
                    value: node_file.name.clone(),
                },
            );
            // The material behind this node's mesh, by name.
            let material = node_file.mesh.and_then(|mi| {
                let name = import.meshes.get(mi)?.material.as_deref()?;
                import.materials.iter().find(|m| m.name == name)
            });
            if let Some(mi) = node_file.mesh
                && let Some(mesh) = meshes.get(mi).copied()
            {
                let texture = material
                    .and_then(|m| m.texture.as_deref())
                    .and_then(|name| import.images.iter().position(|img| img.name == name))
                    .and_then(|ii| image_handles.get(ii).copied());
                world.insert(
                    entity,
                    EcsMeshHandle {
                        mesh: mesh.0,
                        material: texture.map(|h| h.0).unwrap_or(0),
                    },
                );
            }
            let node = self.attach(
                entity,
                &node_file.name,
                Vec3::new(
                    node_file.translation[0],
                    node_file.translation[1],
                    node_file.translation[2],
                ),
                node_file.rotation,
                Vec3::new(node_file.scale[0], node_file.scale[1], node_file.scale[2]),
            );
            self.set_world_entity(node, entity);
            if let Some(m) = material {
                self.set_component(node, "Material", &format!("\"{}\"", m.name));
            }
            entities.push(node);
        }
        for (i, node_file) in import.nodes.iter().enumerate() {
            if let Some(parent) = node_file.parent
                && let Some(parent_entity) = entities.get(parent)
            {
                self.parent(entities[i], *parent_entity);
            }
        }
        let root = import
            .nodes
            .iter()
            .position(|n| n.parent.is_none())
            .unwrap_or(0);
        Ok(entities[root])
    }

    /// Drop every node, keeping the slot generations so stale entities stay stale.
    fn clear(&mut self) {
        for i in 0..self.nodes.len() {
            if self.nodes[i].take().is_some() {
                self.generations[i] = self.generations[i].wrapping_add(1);
            }
        }
        self.next_index = self.next_index.max(self.nodes.len() as u32);
    }

    /// Attach an already-allocated entity to a fresh node slot with a given
    /// local transform.
    ///
    /// Used by `load` and `import_gltf`, where the ECS world owns the entity
    /// and the graph only owns the hierarchy and the transform around it.
    fn attach(
        &mut self,
        entity: ecs::Entity,
        name: &str,
        position: Vec3,
        rotation: [f32; 4],
        scale: Vec3,
    ) -> ecs::Entity {
        let slot = entity.index as usize;
        if self.nodes.len() <= slot {
            self.nodes.resize(slot + 1, None);
        }
        if self.generations.len() <= slot {
            self.generations.resize(slot + 1, 0);
        }
        self.generations[slot] = entity.generation;
        let mut node = Node::new(entity, name);
        node.position = position;
        node.rotation = rotation;
        node.scale = scale;
        self.nodes[slot] = Some(node);
        entity
    }
}

/// Rotation matrix of a quaternion in x y z w order, normalised first.
/// A degenerate quaternion gives the identity.
fn rotation_matrix(r: [f32; 4]) -> Mat4 {
    let [x, y, z, w] = r;
    let norm = (x * x + y * y + z * z + w * w).sqrt();
    if norm < 1e-8 {
        return Mat4::IDENTITY;
    }
    let (x, y, z, w) = (x / norm, y / norm, z / norm, w / norm);
    Mat4::new_cols(
        Vec4::new(
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + z * w),
            2.0 * (x * z - y * w),
            0.0,
        ),
        Vec4::new(
            2.0 * (x * y - z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + x * w),
            0.0,
        ),
        Vec4::new(
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y),
            0.0,
        ),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    )
}

impl SceneGraph {
    /// Register a scene format. A later format for the same extension replaces
    /// an earlier one, so a plugin can override the built-in RON format.
    pub fn add_format(&mut self, format: Box<dyn crate::scene::format::SceneFormat>) {
        self.formats.add(format);
    }

    /// Find the format that claims `extension`.
    pub fn format(&self, extension: &str) -> Option<&dyn crate::scene::format::SceneFormat> {
        self.formats.find(extension)
    }

    /// Save through whichever format claims `path`'s extension.
    pub fn save_as(&mut self, path: &str) -> Result<(), String> {
        let ext = std::path::Path::new(path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("ron")
            .to_string();
        let format = self
            .formats
            .take(&ext)
            .ok_or_else(|| format!("no scene format for .{ext}"))?;
        let result = format.save(self, path);
        self.formats.put(format);
        result
    }

    /// Load through whichever format claims `path`'s extension.
    pub fn load_as(
        &mut self,
        path: &str,
        world: &mut crate::ecs::World,
        assets: &mut crate::asset::AssetServer,
    ) -> Result<(), String> {
        let ext = std::path::Path::new(path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("ron")
            .to_string();
        let format = self
            .formats
            .take(&ext)
            .ok_or_else(|| format!("no scene format for .{ext}"))?;
        let result = format.load(self, path, world, assets);
        self.formats.put(format);
        result
    }

    /// Every registered format extension, sorted.
    pub fn format_extensions(&self) -> Vec<String> {
        self.formats.extensions()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::AssetServer;
    use crate::ecs::World;

    /// Build a chain of `depth` nodes, each parented to the previous one.
    fn chain(graph: &mut SceneGraph, depth: usize) -> Vec<ecs::Entity> {
        let mut entities = Vec::with_capacity(depth);
        for i in 0..depth {
            let e = graph.spawn(&format!("link{i}"));
            if let Some(parent) = entities.last() {
                graph.parent(e, *parent);
            }
            entities.push(e);
        }
        entities
    }

    /// Transform one node by a translation, a yaw and a scale.
    fn move_node(graph: &mut SceneGraph, e: ecs::Entity, i: usize) {
        graph.set_position(e, Vec3::new(i as f32, 0.5 * i as f32, 0.0));
        graph.set_rotation(e, [0.0, 0.0, (i as f32) * 0.1, 1.0]);
        graph.set_scale(e, Vec3::new(1.0 + i as f32 * 0.1, 1.0, 1.0));
    }

    /// `parent` reports whether it applied: true for a real reparent, false
    /// for self-parenting, a cycle, and unknown nodes.
    #[test]
    fn parent_reports_whether_it_applied() {
        let mut g = SceneGraph::new();
        let chain = chain(&mut g, 3); // a <- b <- c
        // A real reparent applies.
        let d = g.spawn("d");
        assert!(g.parent(d, chain[0]));
        // Self-parenting and cycles do not.
        assert!(!g.parent(chain[0], chain[0]));
        assert!(!g.parent(chain[0], chain[2]), "cycle refused");
        // Unknown nodes do not.
        let ghost = g.spawn("ghost");
        g.despawn(ghost);
        assert!(!g.parent(ghost, chain[0]));
        assert!(!g.parent(d, ghost));
    }

    /// `detach` makes a node a root and reports whether anything changed.
    #[test]
    fn detach_makes_a_root() {
        let mut g = SceneGraph::new();
        let chain = chain(&mut g, 3);
        assert!(g.detach(chain[2]));
        assert!(g.children(chain[1]).is_empty());
        // Detaching again changes nothing: the node is already a root.
        assert!(!g.detach(chain[2]));
        // A detached node's world transform no longer inherits the old
        // parent's.
        g.set_position(chain[1], Vec3::new(100.0, 0.0, 0.0));
        let p = g.world_transform(chain[2]).transform_point(Vec3::ZERO);
        assert!(
            p.x.abs() < 1e-6,
            "detached node still inherits the old parent's transform: {p:?}"
        );
        // An unknown node detaches nothing.
        let ghost = g.spawn("ghost2");
        g.despawn(ghost);
        assert!(!g.detach(ghost));
    }

    /// The world transform of the deepest node equals every parent's composed.
    #[test]
    fn world_transform_composes_the_whole_chain() {
        let mut graph = SceneGraph::new();
        let entities = chain(&mut graph, 10);
        for (i, e) in entities.iter().enumerate() {
            move_node(&mut graph, *e, i + 1);
        }
        let deepest = *entities.last().unwrap();
        let mut expected = Mat4::IDENTITY;
        for e in &entities {
            let node = graph.node(*e).unwrap();
            expected = expected * node.local_matrix();
        }
        let actual = graph.world_transform(deepest);
        for a in 0..16 {
            assert!(
                (actual.m[a] - expected.m[a]).abs() < 1e-5,
                "element {a}: {} vs {}",
                actual.m[a],
                expected.m[a]
            );
        }
        // A root node sees only its own transform.
        let root_matrix = graph.node(entities[0]).unwrap().local_matrix();
        assert_eq!(graph.world_transform(entities[0]), root_matrix);
    }

    /// Position, rotation and scale round-trip, and visibility hides a node.
    #[test]
    fn transforms_and_visibility_round_trip() {
        let mut graph = SceneGraph::new();
        let e = graph.spawn("box");
        assert_eq!(graph.position(e), Vec3::ZERO);
        assert_eq!(graph.rotation(e), IDENTITY_ROTATION);
        assert_eq!(graph.scale(e), Vec3::ONE);
        assert!(graph.visible(e));

        let p = Vec3::new(1.5, -2.25, 7.0);
        let r = [
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
        ];
        let s = Vec3::new(2.0, 3.0, 4.0);
        graph.set_position(e, p);
        graph.set_rotation(e, r);
        graph.set_scale(e, s);
        graph.set_visible(e, false);

        assert_eq!(graph.position(e), p);
        assert_eq!(graph.rotation(e), r);
        assert_eq!(graph.scale(e), s);
        assert!(!graph.visible(e));
        assert_eq!(graph.name(e), "box");
        graph.set_name(e, "crate");
        assert_eq!(graph.name(e), "crate");
    }

    /// A five-node scene with two components each survives save and load.
    #[test]
    fn scene_round_trips_through_ron() {
        let mut graph = SceneGraph::new();
        let entities = chain(&mut graph, 5);
        for (i, e) in entities.iter().enumerate() {
            move_node(&mut graph, *e, i + 1);
            graph.set_visible(*e, i != 2);
            graph.set_component(*e, "mesh", &format!("cube_{i}"));
            graph.set_component(*e, "light", &format!("on, intensity {}", i + 1));
        }
        let path = std::env::temp_dir().join("engine_scene_round_trip.ron");
        graph.save(path.to_str().unwrap()).expect("scene saved");

        let mut loaded = SceneGraph::new();
        let mut world = World::new();
        let mut assets = AssetServer::new();
        loaded
            .load(path.to_str().unwrap(), &mut world, &mut assets)
            .expect("scene loaded");
        let _ = std::fs::remove_file(&path);

        let nodes = loaded.nodes();
        assert_eq!(nodes.len(), 5);
        for (i, e) in nodes.iter().enumerate() {
            assert_eq!(loaded.name(*e), format!("link{i}"));
            assert_eq!(loaded.position(*e), graph.position(entities[i]));
            assert_eq!(loaded.rotation(*e), graph.rotation(entities[i]));
            assert_eq!(loaded.scale(*e), graph.scale(entities[i]));
            assert_eq!(loaded.visible(*e), graph.visible(entities[i]));
            assert_eq!(loaded.component(*e, "mesh"), Some(format!("cube_{i}")));
            assert_eq!(
                loaded.component(*e, "light"),
                Some(format!("on, intensity {}", i + 1))
            );
            assert_eq!(
                loaded.components(*e),
                vec!["mesh".to_string(), "light".to_string()]
            );
            let expected_parent = if i == 0 { None } else { Some(nodes[i - 1]) };
            let parent = loaded.node(*e).unwrap().parent;
            assert_eq!(parent.map(|p| p.index), expected_parent.map(|p| p.index));
            assert_eq!(
                loaded.world_transform(*e),
                graph.world_transform(entities[i])
            );
        }
        assert_eq!(loaded.children(nodes[0]), vec![nodes[1]]);
    }

    /// Despawn frees the slot, detaches the children and invalidates the entity.
    #[test]
    fn despawn_frees_the_slot() {
        let mut graph = SceneGraph::new();
        let entities = chain(&mut graph, 3);
        let middle = entities[1];
        graph.despawn(middle);
        assert!(!graph.contains(middle));
        assert_eq!(graph.nodes().len(), 2);
        assert_eq!(graph.node(entities[2]).unwrap().parent, None);
        assert!(graph.contains(entities[0]));
        assert_eq!(graph.children(entities[0]), Vec::new());
        let stale = ecs::Entity {
            index: entities[0].index,
            generation: entities[0].generation + 1,
        };
        assert!(!graph.contains(stale));
        assert_eq!(graph.name(stale), "");
    }

    /// A glTF import becomes a subtree with a mesh component on the root.
    #[test]
    fn gltf_import_builds_a_subtree() {
        let text = crate::scene::gltf::tests::TRIANGLE_GLTF;
        let path = std::env::temp_dir().join("engine_scene_import.gltf");
        std::fs::write(&path, text).expect("temp glTF written");
        let mut graph = SceneGraph::new();
        let mut world = World::new();
        let mut assets = AssetServer::new();
        let root = graph
            .import_gltf(path.to_str().unwrap(), &mut world, &mut assets)
            .expect("glTF imported");
        let _ = std::fs::remove_file(&path);

        assert!(graph.contains(root));
        assert_eq!(graph.name(root), "triangle");
        assert_eq!(graph.position(root), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(graph.world_entity(root), Some(root));
        assert_eq!(assets.meshes().len(), 1);
        let mesh = assets.mesh(assets.find_mesh("tri").unwrap()).unwrap();
        assert_eq!(mesh.positions.len(), 3);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
    }
}
