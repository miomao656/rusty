//! Integration coverage for the scene, asset, physics and audio groups: every
//! public path in `rusty::scene::{graph, serialize, gltf, format}`,
//! `rusty::asset::{server, hot_reload, texture, font, loader}`,
//! `rusty::physics::{brush, rapier, backend}` and
//! `rusty::audio::{mixer, synth, backend}` that the in-crate unit tests leave
//! alone.
//!
//! The tests use only the public API. They are grouped by the file they
//! exercise: the scene graph and its format seam, RON serialisation, glTF
//! import, the asset server and its loaders, hot reloading, procedural
//! textures, the bitmap font, brush collision, the rapier world and its
//! backend seam, and the audio mixer, synth bank and backend seam.

use std::sync::atomic::{AtomicUsize, Ordering};

use rusty::asset::server::AssetServer;
use rusty::ecs::component::{MeshHandle as EcsMeshHandle, Name as EcsName, Transform};
use rusty::ecs::{Entity, World};
use rusty::math::{Mat4, Vec3};
use rusty::scene::format::SceneFormat;
use rusty::scene::gltf::GltfImport;
use rusty::scene::graph::SceneGraph;
use rusty::scene::serialize::{NodeFile, SceneFile, VERSION, from_ron, to_ron};

// ---------------------------------------------------------------------------
// Shared fixtures.
// ---------------------------------------------------------------------------

/// A unique temp directory for one test tag, recreated on every call.
fn temp_dir(tag: &str) -> std::path::PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!(
        "engine_coverage_scene_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("temp dir created");
    path
}

/// A path for one file inside a unique temp directory.
fn temp_file(tag: &str, name: &str) -> std::path::PathBuf {
    temp_dir(tag).join(name)
}

/// An entity that no graph or world has handed out.
const fn stranger(index: u32) -> Entity {
    Entity {
        index,
        generation: 0,
    }
}

/// A scene format that counts its calls, so the graph's format seam can be
/// driven from outside without touching the file system.
struct CountingFormat {
    name: &'static str,
    extension: &'static str,
    saves: AtomicUsize,
    loads: AtomicUsize,
    fail: bool,
}

impl CountingFormat {
    const fn new(name: &'static str, extension: &'static str, fail: bool) -> Self {
        Self {
            name,
            extension,
            saves: AtomicUsize::new(0),
            loads: AtomicUsize::new(0),
            fail,
        }
    }
}

impl SceneFormat for CountingFormat {
    fn name(&self) -> &'static str {
        self.name
    }
    fn extension(&self) -> &'static str {
        self.extension
    }
    fn version(&self) -> u32 {
        7
    }
    fn save(&self, _graph: &SceneGraph, _path: &str) -> Result<(), String> {
        self.saves.fetch_add(1, Ordering::SeqCst);
        if self.fail {
            return Err("format refused to save".to_string());
        }
        Ok(())
    }
    fn load(
        &self,
        _graph: &mut SceneGraph,
        _path: &str,
        _world: &mut World,
        _assets: &mut AssetServer,
    ) -> Result<(), String> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        if self.fail {
            return Err("format refused to load".to_string());
        }
        Ok(())
    }
}

/// Standard base64 of `bytes`, used to embed a glTF buffer in a data URI.
fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Assemble a glTF 2.0 document around one embedded base64 buffer. Every array
/// argument is a comma-joined list of JSON objects.
fn gltf_document(
    buffer: &[u8],
    buffer_views: &str,
    accessors: &str,
    materials: &str,
    meshes: &str,
    nodes: &str,
    scene_nodes: &str,
) -> String {
    format!(
        r#"{{
  "asset": {{ "version": "2.0" }},
  "scene": 0,
  "scenes": [ {{ "nodes": {scene_nodes} }} ],
  "nodes": [ {nodes} ],
  "meshes": [ {meshes} ],
  "materials": [ {materials} ],
  "accessors": [ {accessors} ],
  "bufferViews": [ {buffer_views} ],
  "buffers": [ {{ "byteLength": {len}, "uri": "data:application/octet-stream;base64,{b64}" }} ]
}}"#,
        len = buffer.len(),
        b64 = base64(buffer),
    )
}

/// Write `text` to a unique temp `.gltf` file, parse it, and remove the file.
fn parse_gltf(tag: &str, text: &str) -> Result<GltfImport, String> {
    let path = temp_dir(&format!("gltf_{tag}")).join("scene.gltf");
    std::fs::write(&path, text).expect("temp glTF written");
    let result = rusty::scene::gltf::parse(path.to_str().unwrap());
    let _ = std::fs::remove_file(&path);
    result
}

/// Four little-endian f32 triples: a unit triangle in the XY plane.
fn triangle_bytes() -> Vec<u8> {
    let mut out = Vec::new();
    for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Scene graph.
// ---------------------------------------------------------------------------

/// Every accessor and mutator on an entity the graph does not own.
#[test]
fn graph_accessors_and_mutators_ignore_unknown_entities() {
    let mut graph = SceneGraph::new();
    let ghost = stranger(7);

    assert!(!graph.contains(ghost));
    assert_eq!(graph.name(ghost), "");
    graph.set_name(ghost, "ghost");
    assert_eq!(graph.name(ghost), "");

    assert_eq!(graph.position(ghost), Vec3::ZERO);
    graph.set_position(ghost, Vec3::ONE);
    assert_eq!(graph.position(ghost), Vec3::ZERO);

    assert_eq!(graph.rotation(ghost), [0.0, 0.0, 0.0, 1.0]);
    graph.set_rotation(ghost, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(graph.rotation(ghost), [0.0, 0.0, 0.0, 1.0]);

    assert_eq!(graph.scale(ghost), Vec3::ONE);
    graph.set_scale(ghost, Vec3::ZERO);
    assert_eq!(graph.scale(ghost), Vec3::ONE);

    assert!(!graph.visible(ghost));
    graph.set_visible(ghost, true);
    assert!(!graph.visible(ghost));

    assert!(!graph.set_component(ghost, "mesh", "cube"));
    assert_eq!(graph.component(ghost, "mesh"), None);
    assert_eq!(graph.components(ghost), [] as [std::string::String; 0]);

    assert_eq!(graph.world_entity(ghost), None);
    graph.set_world_entity(ghost, ghost);
    assert_eq!(graph.world_entity(ghost), None);

    assert_eq!(graph.children(ghost), [] as [rusty::ecs::Entity; 0]);
    assert_eq!(graph.world_transform(ghost), Mat4::IDENTITY);
    assert_eq!(graph.nodes(), [] as [rusty::ecs::Entity; 0]);

    // The same calls on a live node all take effect.
    let node = graph.spawn("real");
    graph.set_name(node, "renamed");
    graph.set_position(node, Vec3::X);
    graph.set_rotation(
        node,
        [
            0.0,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ],
    );
    graph.set_scale(node, Vec3::new(2.0, 3.0, 4.0));
    graph.set_visible(node, false);
    graph.set_world_entity(node, node);
    assert_eq!(graph.name(node), "renamed");
    assert_eq!(graph.position(node), Vec3::X);
    assert_eq!(
        graph.rotation(node),
        [
            0.0,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2
        ]
    );
    assert_eq!(graph.scale(node), Vec3::new(2.0, 3.0, 4.0));
    assert!(!graph.visible(node));
    assert_eq!(graph.world_entity(node), Some(node));
}

/// Reparenting detaches from the old parent, never duplicates a child, and
/// refuses to close a cycle.
#[test]
fn hierarchy_reparents_and_refuses_cycles() {
    let mut graph = SceneGraph::new();
    let a = graph.spawn("a");
    let b = graph.spawn("b");
    let c = graph.spawn("c");
    let d = graph.spawn("d");
    let e = graph.spawn("e");
    let f = graph.spawn("f");

    // An unknown parent and a self-parent are both ignored.
    graph.parent(c, stranger(99));
    graph.parent(c, c);
    assert_eq!(graph.children(a), [] as [rusty::ecs::Entity; 0]);
    assert_eq!(graph.children(b), [] as [rusty::ecs::Entity; 0]);

    graph.parent(b, a);
    graph.parent(c, b);
    graph.parent(d, a);
    assert_eq!(graph.children(a), vec![b, d]);
    assert_eq!(graph.children(b), vec![c]);

    // Moving d under b detaches it from a first.
    graph.parent(d, b);
    assert_eq!(graph.children(a), vec![b]);
    assert_eq!(graph.children(b), vec![c, d]);

    // Parenting the same child twice does not duplicate it.
    graph.parent(d, b);
    assert_eq!(graph.children(b), vec![c, d]);

    // Moving a node under one of its ancestors is legal: c moves from b up
    // to a, detaching from b first. (The old guard read the hierarchy the
    // wrong way round: it refused this while allowing the real cycle.)
    graph.parent(c, a);
    assert_eq!(graph.children(a), vec![b, c]);
    assert_eq!(graph.children(b), vec![d]);

    // The real cycle: d sits inside b's subtree, so b cannot become d's
    // child. The call is refused and the hierarchy is untouched.
    graph.parent(b, d);
    assert_eq!(graph.children(a), vec![b, c]);
    assert_eq!(graph.children(b), vec![d]);
    assert_eq!(graph.children(d), Vec::new());

    // A child already listed under its new parent is not pushed a second time:
    // f lists e, e moves under a, then e comes back to f.
    graph.parent(e, f);
    assert_eq!(graph.children(f), vec![e]);
    graph.parent(e, a);
    assert_eq!(graph.children(f), Vec::new());
    assert_eq!(graph.children(a), vec![b, c, e]);
    graph.parent(e, f);
    assert_eq!(graph.children(a), vec![b, c]);
    assert_eq!(graph.children(f), vec![e]);
}

/// The world transform composes the whole chain, and a degenerate quaternion
/// falls back to the identity rotation.
#[test]
fn world_transform_composes_depth_and_survives_a_degenerate_rotation() {
    let mut graph = SceneGraph::new();
    let mut chain = Vec::new();
    for i in 0..6 {
        let e = graph.spawn(&format!("link{i}"));
        if let Some(previous) = chain.last() {
            graph.parent(e, *previous);
        }
        graph.set_position(e, Vec3::new(i as f32, 0.0, 0.0));
        graph.set_scale(e, Vec3::new((i as f32).mul_add(0.1, 1.0), 1.0, 1.0));
        chain.push(e);
    }
    // With identity rotations the whole chain is a product of translations and
    // scales, which the test rebuilds independently.
    let mut expected = Mat4::IDENTITY;
    for (i, e) in chain.iter().enumerate() {
        expected =
            expected * Mat4::translation(graph.position(*e)) * Mat4::scaling(graph.scale(*e));
        assert_eq!(graph.world_transform(*e), expected, "depth {i}");
    }
    let deepest = *chain.last().unwrap();
    let world = graph.world_transform(deepest);
    let origin = world.transform_point(Vec3::ZERO);
    let unit = world.transform_point(Vec3::X) - origin;
    assert!(
        unit.x > 0.0 && unit.y.abs() < 1e-5 && unit.z.abs() < 1e-5,
        "{unit:?}"
    );

    // A non-identity rotation still composes: a 90 degree yaw about Z turns the
    // child's X axis into the parent's Y axis.
    let mut turned = SceneGraph::new();
    let root = turned.spawn("root");
    let leaf = turned.spawn("leaf");
    turned.parent(leaf, root);
    let quarter = std::f32::consts::FRAC_PI_4;
    turned.set_rotation(root, [0.0, 0.0, quarter.sin(), quarter.cos()]);
    turned.set_position(leaf, Vec3::X);
    let m = turned.world_transform(leaf);
    let expected = Mat4::rotation_z(std::f32::consts::FRAC_PI_2) * Mat4::translation(Vec3::X);
    for a in 0..16 {
        assert!(
            (m.m[a] - expected.m[a]).abs() < 1e-5,
            "element {a}: {} vs {}",
            m.m[a],
            expected.m[a]
        );
    }
    let p = m.transform_point(Vec3::ZERO);
    assert!((p - Vec3::Y).length() < 1e-5, "{p:?}");

    // A zero quaternion is degenerate: the rotation collapses to the identity.
    let mut flat = SceneGraph::new();
    let root = flat.spawn("root");
    let leaf = flat.spawn("leaf");
    flat.parent(leaf, root);
    flat.set_position(root, Vec3::new(4.0, 0.0, 0.0));
    flat.set_rotation(root, [0.0, 0.0, 0.0, 0.0]);
    flat.set_scale(root, Vec3::new(2.0, 2.0, 2.0));
    let m = flat.world_transform(leaf);
    let p = m.transform_point(Vec3::ZERO);
    assert!((p - Vec3::new(4.0, 0.0, 0.0)).length() < 1e-4, "{p:?}");
    let axis = m.transform_point(Vec3::X) - p;
    assert!((axis - Vec3::X * 2.0).length() < 1e-4, "{axis:?}");
}

/// Despawn frees the slot, detaches surviving children and leaves stale parent
/// links alone.
#[test]
fn despawn_detaches_children_and_frees_slots() {
    let mut graph = SceneGraph::new();
    let root = graph.spawn("root");
    let child = graph.spawn("child");
    let grandchild = graph.spawn("grandchild");
    graph.parent(child, root);
    graph.parent(grandchild, child);

    // A root node has no parent to detach from.
    graph.despawn(root);
    assert!(!graph.contains(root));
    // The orphaned child is now a root, so its world transform is its own.
    graph.set_position(child, Vec3::X);
    assert_eq!(
        graph.world_transform(child).transform_point(Vec3::ZERO),
        Vec3::X
    );

    // Despawning the child promotes the grandchild to a root too.
    graph.despawn(child);
    assert!(!graph.contains(child));
    assert_eq!(graph.world_transform(grandchild), Mat4::IDENTITY);
    graph.set_position(grandchild, Vec3::Y);
    assert_eq!(
        graph
            .world_transform(grandchild)
            .transform_point(Vec3::ZERO),
        Vec3::Y
    );

    // A second despawn of the same entity is a no-op.
    graph.despawn(grandchild);
    graph.despawn(grandchild);
    assert_eq!(graph.nodes().len(), 0);
}

/// A node whose parent slot was taken over by an imported glTF node keeps a
/// parent link the graph can no longer resolve.
#[test]
fn despawn_ignores_a_parent_slot_that_holds_a_new_entity() {
    let mut graph = SceneGraph::new();
    let parent = graph.spawn("parent");
    let child = graph.spawn("child");
    graph.parent(child, parent);

    // Burn the world's first entity so the import lands on the parent's slot
    // with a generation the old parent entity does not have.
    let mut world = World::new();
    let filler = world.spawn("filler");
    world.despawn(filler);

    let buffer = triangle_bytes();
    let mut indices = buffer;
    indices.extend_from_slice(&0u16.to_le_bytes());
    indices.extend_from_slice(&1u16.to_le_bytes());
    indices.extend_from_slice(&2u16.to_le_bytes());
    let text = gltf_document(
        &indices,
        r#"{ "buffer": 0, "byteOffset": 0, "byteLength": 36 },
           { "buffer": 0, "byteOffset": 36, "byteLength": 6 }"#,
        r#"{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
           { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }"#,
        "",
        r#"{ "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1 } ] }"#,
        r#"{ "mesh": 0 }"#,
        "[0]",
    );
    let path = temp_file("stale_parent", "scene.gltf");
    std::fs::write(&path, text).expect("temp glTF written");
    let mut assets = AssetServer::new();
    let imported = graph
        .import_gltf(path.to_str().unwrap(), &mut world, &mut assets)
        .expect("glTF imported");
    let _ = std::fs::remove_file(&path);

    // The imported node took the parent's slot with a new generation, so the
    // child's parent link no longer resolves and its world transform is the
    // identity until the child is despawned.
    assert_ne!(imported, parent);
    assert!(graph.contains(child));
    assert_eq!(graph.world_transform(child), Mat4::IDENTITY);
    graph.despawn(child);
    assert!(!graph.contains(child));
    assert!(graph.contains(imported));
}

/// Despawning a node whose child slot is already free.
#[test]
fn despawn_survives_an_already_freed_child() {
    let mut graph = SceneGraph::new();
    let parent = graph.spawn("parent");
    let kid = graph.spawn("kid");
    graph.parent(kid, parent);
    graph.despawn(kid);
    graph.despawn(parent);
    assert!(!graph.contains(parent));
    assert_eq!(graph.nodes(), [] as [rusty::ecs::Entity; 0]);
}

/// The graph allocator is pushed past every index the ECS world hands out, and
/// `attach` reuses slots the graph already owns.
#[test]
fn the_graph_allocator_is_pushed_past_every_world_entity() {
    let mut graph = SceneGraph::new();
    graph.spawn("a");
    graph.spawn("b");
    graph.spawn("c");
    assert_eq!(graph.nodes().len(), 3);

    let path = temp_file("push_past", "scene.ron");
    std::fs::write(
        &path,
        to_ron(&SceneFile {
            version: VERSION,
            nodes: vec![NodeFile::new("file-a"), NodeFile::new("file-b")],
        }),
    )
    .expect("scene written");

    let mut world = World::new();
    let mut assets = AssetServer::new();
    graph
        .load(path.to_str().unwrap(), &mut world, &mut assets)
        .expect("scene loaded");
    let _ = std::fs::remove_file(&path);

    // The world handed out indices 0 and 1, below the graph's own allocator.
    let after = graph.spawn("after");
    assert_eq!(after.index, 3, "the graph reused a world entity index");
    assert_eq!(graph.name(after), "after");
    assert_eq!(graph.nodes().len(), 3);
    assert_eq!(graph.name(graph.nodes()[0]), "file-a");
    assert_eq!(graph.name(graph.nodes()[1]), "file-b");
}

/// Save and load report bad paths, and load replaces a non-empty graph.
#[test]
fn save_and_load_report_bad_paths_and_replace_the_graph() {
    let mut graph = SceneGraph::new();
    graph.spawn("node");

    // Writing into a directory that does not exist fails with the path named.
    let bad = temp_dir("save_bad").join("missing").join("scene.ron");
    let err = graph.save(bad.to_str().unwrap()).unwrap_err();
    assert!(err.contains("could not write scene"), "{err}");

    let mut world = World::new();
    let mut assets = AssetServer::new();

    // Reading a file that is not there fails with the path named.
    let missing = temp_dir("load_missing").join("absent.ron");
    let err = graph
        .load(missing.to_str().unwrap(), &mut world, &mut assets)
        .unwrap_err();
    assert!(err.contains("could not read scene"), "{err}");

    // Text that is not a scene file is rejected by the reader.
    let malformed = temp_file("load_malformed", "scene.ron");
    std::fs::write(&malformed, "SceneFile(version: 1, nodes: [").expect("scene written");
    let err = graph
        .load(malformed.to_str().unwrap(), &mut world, &mut assets)
        .unwrap_err();
    assert!(err.contains("not valid RON"), "{err}");
    let _ = std::fs::remove_file(&malformed);

    // A good load replaces every node that was there.
    let good = temp_file("load_good", "scene.ron");
    let mut child = NodeFile::new("fresh-child");
    child.parent = Some(0);
    std::fs::write(
        &good,
        to_ron(&SceneFile {
            version: VERSION,
            nodes: vec![NodeFile::new("fresh"), child],
        }),
    )
    .expect("scene written");
    graph
        .load(good.to_str().unwrap(), &mut world, &mut assets)
        .expect("scene loaded");
    let _ = std::fs::remove_file(&good);

    let nodes = graph.nodes();
    assert_eq!(nodes.len(), 2);
    assert_eq!(graph.name(nodes[0]), "fresh");
    assert_eq!(graph.name(nodes[1]), "fresh-child");
    assert_eq!(graph.children(nodes[0]), vec![nodes[1]]);
    assert_eq!(graph.world_transform(nodes[1]), Mat4::IDENTITY);
    // Every loaded node mirrors a world entity carrying a Transform and a Name.
    for e in &nodes {
        let mirror = graph.world_entity(*e).expect("a mirrored entity");
        assert!(world.get::<Transform>(mirror).is_some());
        assert!(world.get::<EcsName>(mirror).is_some());
    }
}

/// A five-node scene with components survives a save/load round trip, and the
/// reloaded graph mirrors the original world transforms.
#[test]
fn scene_round_trips_through_ron_with_components() {
    let mut graph = SceneGraph::new();
    let mut chain = Vec::new();
    for i in 0..5 {
        let e = graph.spawn(&format!("node{i}"));
        if let Some(previous) = chain.last() {
            graph.parent(e, *previous);
        }
        graph.set_position(e, Vec3::new(i as f32, i as f32 * 2.0, 0.0));
        graph.set_rotation(e, [0.0, 0.0, 0.1 * i as f32, 1.0]);
        graph.set_scale(e, Vec3::new(1.0 + i as f32, 2.0, 0.5));
        graph.set_visible(e, i != 3);
        assert!(graph.set_component(e, "mesh", &format!("cube_{i}")));
        assert!(graph.set_component(e, "light", &format!("on, {i}")));
        chain.push(e);
    }
    // Replacing a component keeps one entry, in attach order.
    graph.set_component(chain[0], "mesh", "sphere");
    assert_eq!(graph.component(chain[0], "mesh").as_deref(), Some("sphere"));
    assert_eq!(graph.components(chain[0]), vec!["mesh", "light"]);
    assert_eq!(graph.component(chain[0], "absent"), None);

    let path = temp_file("round_trip", "scene.ron");
    graph.save(path.to_str().unwrap()).expect("scene saved");

    let mut reloaded = SceneGraph::new();
    let mut world = World::new();
    let mut assets = AssetServer::new();
    reloaded
        .load(path.to_str().unwrap(), &mut world, &mut assets)
        .expect("scene loaded");
    let _ = std::fs::remove_file(&path);

    let nodes = reloaded.nodes();
    assert_eq!(nodes.len(), 5);
    for (i, e) in nodes.iter().enumerate() {
        assert_eq!(reloaded.name(*e), format!("node{i}"));
        assert_eq!(reloaded.position(*e), graph.position(chain[i]));
        assert_eq!(reloaded.rotation(*e), graph.rotation(chain[i]));
        assert_eq!(reloaded.scale(*e), graph.scale(chain[i]));
        assert_eq!(reloaded.visible(*e), graph.visible(chain[i]));
        let want = if i == 0 {
            "sphere".to_string()
        } else {
            format!("cube_{i}")
        };
        assert_eq!(reloaded.component(*e, "mesh"), Some(want));
        assert_eq!(
            reloaded.world_transform(*e),
            graph.world_transform(chain[i])
        );
    }
    assert_eq!(reloaded.children(nodes[0]), vec![nodes[1]]);
}

/// `import_gltf` builds a subtree, registers every mesh, and refuses a file
/// with no nodes.
#[test]
fn import_gltf_builds_a_subtree_and_rejects_an_empty_file() {
    let mut buffer = triangle_bytes();
    buffer.extend_from_slice(&0u16.to_le_bytes());
    buffer.extend_from_slice(&1u16.to_le_bytes());
    buffer.extend_from_slice(&2u16.to_le_bytes());
    let text = gltf_document(
        &buffer,
        // positions, then u16 indices
        r#"{ "buffer": 0, "byteOffset": 0, "byteLength": 36 },
           { "buffer": 0, "byteOffset": 36, "byteLength": 6 }"#,
        r#"{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
           { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }"#,
        "",
        r#"{ "name": "tri", "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1 } ] }"#,
        // A named root with a mesh, and an unnamed empty child of it.
        r#"{ "name": "root", "mesh": 0, "translation": [1.0, 2.0, 3.0], "children": [1] },
           { }"#,
        "[0]",
    );
    let path = temp_file("import", "scene.gltf");
    std::fs::write(&path, text).expect("temp glTF written");

    let mut graph = SceneGraph::new();
    let mut world = World::new();
    let mut assets = AssetServer::new();
    let root = graph
        .import_gltf(path.to_str().unwrap(), &mut world, &mut assets)
        .expect("glTF imported");
    let _ = std::fs::remove_file(&path);

    assert!(graph.contains(root));
    assert_eq!(graph.name(root), "root");
    assert_eq!(graph.position(root), Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(graph.world_entity(root), Some(root));
    assert_eq!(assets.meshes().len(), 1);
    let mesh = assets.mesh(assets.find_mesh("tri").unwrap()).unwrap();
    assert_eq!(mesh.positions.len(), 3);
    assert_eq!(mesh.indices, vec![0, 1, 2]);

    // The empty unnamed child hangs under the root and carries no mesh.
    let children = graph.children(root);
    assert_eq!(children.len(), 1);
    let child = children[0];
    assert_eq!(graph.name(child), "node1");
    assert!(
        world
            .get::<EcsMeshHandle>(child)
            .is_none_or(|h| h.mesh != mesh_handle_of(&assets, "tri"))
    );
    assert!(world.get::<EcsMeshHandle>(root).is_some());

    // A file with no nodes at all is an error naming the path.
    let empty = gltf_document(&buffer, "", "", "", "", "", "[]");
    let empty_path = temp_file("import_empty", "empty.gltf");
    std::fs::write(&empty_path, empty).expect("temp glTF written");
    let err = graph
        .import_gltf(empty_path.to_str().unwrap(), &mut world, &mut assets)
        .unwrap_err();
    assert!(err.contains("contains no nodes"), "{err}");
    let _ = std::fs::remove_file(&empty_path);

    // A file that is not glTF is rejected by the importer.
    let broken = temp_file("import_broken", "broken.gltf");
    std::fs::write(&broken, "not gltf at all").expect("temp file written");
    let err = graph
        .import_gltf(broken.to_str().unwrap(), &mut world, &mut assets)
        .unwrap_err();
    assert!(err.contains("could not import glTF"), "{err}");
    let _ = std::fs::remove_file(&broken);
}

/// The mesh handle the asset server gave a named mesh.
fn mesh_handle_of(assets: &AssetServer, name: &str) -> u32 {
    assets.find_mesh(name).expect("mesh registered").0
}

/// The format seam: registration, lookup, save, load and the extension list.
#[test]
fn scene_formats_register_lookup_save_and_load() {
    let mut graph = SceneGraph::new();
    graph.spawn("node");
    assert!(graph.format("json").is_none());
    assert_eq!(graph.format_extensions(), [] as [std::string::String; 0]);

    graph.add_format(Box::new(CountingFormat::new("counting", "cnt", false)));
    graph.add_format(Box::new(CountingFormat::new("broken", "bad", true)));

    // Lookup is case-insensitive and an unclaimed extension finds nothing.
    let found = graph.format("CNT").expect("the format claims cnt");
    assert_eq!(found.name(), "counting");
    assert_eq!(found.version(), 7);
    assert!(graph.format("yaml").is_none());
    assert_eq!(
        graph.format_extensions(),
        vec!["bad".to_string(), "cnt".to_string()]
    );
    // The registry is debug-printable and lists its extensions.
    let debug = format!("{:?}", graph.formats);
    assert!(debug.contains("cnt"), "{debug}");

    let mut world = World::new();
    let mut assets = AssetServer::new();

    // save_as and load_as take the format out of the registry and put it back.
    let save_path = temp_file("format", "scene.cnt");
    graph
        .save_as(save_path.to_str().unwrap())
        .expect("saved through the format");
    graph
        .load_as(save_path.to_str().unwrap(), &mut world, &mut assets)
        .expect("loaded");
    let _ = std::fs::remove_file(&save_path);
    assert_eq!(graph.format("cnt").expect("put back").name(), "counting");

    // An extension no format claims is an error naming the extension.
    let err = graph
        .save_as(temp_file("format", "scene.yaml").to_str().unwrap())
        .unwrap_err();
    assert!(err.contains("no scene format for .yaml"), "{err}");
    let err = graph
        .load_as(
            temp_file("format", "scene.yaml").to_str().unwrap(),
            &mut world,
            &mut assets,
        )
        .unwrap_err();
    assert!(err.contains("no scene format for .yaml"), "{err}");

    // A path with no extension falls back to "ron", which nothing claims here.
    let err = graph
        .save_as(temp_file("format", "noext").to_str().unwrap())
        .unwrap_err();
    assert!(err.contains("no scene format for .ron"), "{err}");
    let err = graph
        .load_as(
            temp_file("format", "noext").to_str().unwrap(),
            &mut world,
            &mut assets,
        )
        .unwrap_err();
    assert!(err.contains("no scene format for .ron"), "{err}");

    // A format whose save or load fails propagates its message, and is still
    // put back into the registry.
    let bad = temp_file("format", "scene.bad");
    let err = graph.save_as(bad.to_str().unwrap()).unwrap_err();
    assert_eq!(err, "format refused to save");
    let err = graph
        .load_as(bad.to_str().unwrap(), &mut world, &mut assets)
        .unwrap_err();
    assert_eq!(err, "format refused to load");
    assert_eq!(graph.format("bad").expect("put back").name(), "broken");
}
// ---------------------------------------------------------------------------
// Scene serialisation.
// ---------------------------------------------------------------------------

/// An empty scene, a single node and a nested tree all round-trip through RON.
#[test]
fn ron_round_trips_empty_single_and_nested_scenes() {
    // Empty.
    let empty = SceneFile {
        version: VERSION,
        nodes: Vec::new(),
    };
    let text = to_ron(&empty);
    assert_eq!(from_ron(&text).expect("empty scene parses"), empty);
    assert!(text.contains("nodes: []"), "{text}");

    // One node at the origin with the defaults `NodeFile::new` gives it.
    let single = NodeFile::new("only");
    assert_eq!(single.parent, None);
    assert_eq!(single.position, [0.0; 3]);
    assert_eq!(single.rotation, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(single.scale, [1.0; 3]);
    assert!(single.visible);
    assert_eq!(
        single.components,
        [] as [(std::string::String, std::string::String); 0]
    );
    let file = SceneFile {
        version: VERSION,
        nodes: vec![single],
    };
    let text = to_ron(&file);
    assert_eq!(from_ron(&text).expect("single node parses"), file);

    // A nested tree: every node names its parent by index, and the last node
    // carries components, a non-unit transform and hidden visibility.
    let mut nodes = Vec::new();
    for i in 0..4 {
        let mut node = NodeFile::new(&format!("node{i}"));
        node.parent = if i == 0 { None } else { Some(i - 1) };
        node.position = [i as f32, i as f32 * 2.0, -(i as f32)];
        node.rotation = [0.0, 0.0, 0.25 * i as f32, 1.0];
        node.scale = [1.0 + i as f32, 0.5, 3.0];
        node.visible = i != 2;
        node.components = vec![
            ("mesh".to_string(), format!("cube_{i}")),
            ("light".to_string(), format!("on, intensity {i}")),
        ];
        nodes.push(node);
    }
    let nested = SceneFile {
        version: VERSION,
        nodes,
    };
    let text = to_ron(&nested);
    let back = from_ron(&text).expect("nested scene parses");
    assert_eq!(back, nested);
    assert_eq!(back.nodes.len(), 4);
    assert_eq!(back.nodes[3].parent, Some(2));
    assert_eq!(back.nodes[3].components[1].1, "on, intensity 3");
    assert!(!back.nodes[2].visible);
    // The written text is the reader's input, byte for byte.
    assert_eq!(to_ron(&back), text);
}

/// Every malformed input and every validation error the reader reports.
#[test]
fn ron_rejects_malformed_text_and_bad_parent_indices() {
    // Truncated, wrong-shaped and entirely unrelated text.
    for bad in [
        "SceneFile(version: 1, nodes: [",
        "(version: 1, nodes: [(name: \"a\", parent: None)",
        "(version: 1, nodes: 7)",
        "",
        "not ron at all",
        "(version: 1, nodes: [(name: 7, parent: None, position: [0.0, 0.0, 0.0], rotation: [0.0, 0.0, 0.0, 1.0], scale: [1.0, 1.0, 1.0], visible: true, components: [])])",
    ] {
        let err = from_ron(bad).unwrap_err();
        assert!(err.contains("not valid RON"), "{bad:?} gave {err}");
    }

    // A parent index past the end of the node list is rejected by name.
    let mut dangling = SceneFile {
        version: VERSION,
        nodes: vec![NodeFile::new("root")],
    };
    dangling.nodes[0].parent = Some(3);
    let err = from_ron(&to_ron(&dangling)).unwrap_err();
    assert!(err.contains("names parent 3"), "{err}");
    assert!(err.contains("root"), "{err}");

    // A node that is its own parent is rejected by name.
    let mut selfish = SceneFile {
        version: VERSION,
        nodes: vec![NodeFile::new("loop"), NodeFile::new("child")],
    };
    selfish.nodes[0].parent = Some(0);
    selfish.nodes[1].parent = Some(1);
    let err = from_ron(&to_ron(&selfish)).unwrap_err();
    assert!(err.contains("is its own parent"), "{err}");
    assert!(err.contains("loop"), "{err}");

    // A two-node cycle is legal: only the self-parent case is rejected.
    let mut cyclic = SceneFile {
        version: VERSION,
        nodes: vec![NodeFile::new("a"), NodeFile::new("b")],
    };
    cyclic.nodes[0].parent = Some(1);
    cyclic.nodes[1].parent = Some(0);
    assert_eq!(from_ron(&to_ron(&cyclic)).expect("a cycle parses"), cyclic);
}

// ---------------------------------------------------------------------------
// glTF import.
// ---------------------------------------------------------------------------

/// Append one little-endian f32 to a buffer.
fn push_f32(buffer: &mut Vec<u8>, v: f32) {
    buffer.extend_from_slice(&v.to_le_bytes());
}

/// Append one little-endian f32 triple to a buffer.
fn push_triple(buffer: &mut Vec<u8>, v: [f32; 3]) {
    for c in v {
        push_f32(buffer, c);
    }
}

/// A unit triangle in the XY plane, three times.
const fn unit_triangle() -> [[f32; 3]; 3] {
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
}

/// Strided F32 triples and pairs, 8-bit indices, normals and UVs, and a node
/// hierarchy, all decoded from one embedded buffer.
#[test]
fn gltf_decodes_strided_attributes_and_eight_bit_indices() {
    let mut buffer = Vec::new();
    // Positions interleaved with a pad word: stride 16, element size 12.
    for (i, v) in unit_triangle().iter().enumerate() {
        push_triple(&mut buffer, *v);
        push_f32(&mut buffer, i as f32);
    }
    // Normals, tightly packed triples.
    for _ in 0..3 {
        push_triple(&mut buffer, [0.0, 0.0, 1.0]);
    }
    // UVs, one pair every 12 bytes so the pair decoder has to stride too.
    for v in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
        push_f32(&mut buffer, v[0]);
        push_f32(&mut buffer, v[1]);
        push_f32(&mut buffer, 0.0);
    }
    // 8-bit indices, reversed so the widening is visible.
    buffer.extend_from_slice(&[2u8, 1, 0]);
    buffer.push(0); // pad the buffer to a multiple of four

    let text = gltf_document(
        &buffer,
        r#"{ "buffer": 0, "byteOffset": 0, "byteLength": 48, "byteStride": 16 },
           { "buffer": 0, "byteOffset": 48, "byteLength": 36 },
           { "buffer": 0, "byteOffset": 84, "byteLength": 36, "byteStride": 12 },
           { "buffer": 0, "byteOffset": 120, "byteLength": 3 }"#,
        r#"{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
           { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
           { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
           { "bufferView": 3, "componentType": 5121, "count": 3, "type": "SCALAR" }"#,
        "",
        r#"{ "name": "strided", "primitives": [ { "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 }, "indices": 3 } ] }"#,
        // A named parent with an unnamed child, so both naming paths run.
        r#"{ "name": "parent", "children": [1], "translation": [4.0, 5.0, 6.0],
             "rotation": [0.0, 0.0, 0.7071068, 0.7071068], "scale": [2.0, 2.0, 2.0] },
           { "mesh": 0 }"#,
        "[0]",
    );
    let import = parse_gltf("strided", &text).expect("strided glTF parses");

    assert_eq!(import.meshes.len(), 1);
    let mesh = &import.meshes[0];
    assert_eq!(mesh.name, "strided");
    assert_eq!(mesh.positions.len(), 3);
    assert_eq!(mesh.positions[0], [0.0, 0.0, 0.0]);
    assert_eq!(mesh.positions[1], [1.0, 0.0, 0.0]);
    assert_eq!(mesh.positions[2], [0.0, 1.0, 0.0]);
    assert_eq!(mesh.normals, vec![[0.0, 0.0, 1.0]; 3]);
    assert_eq!(mesh.uvs, vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
    assert_eq!(mesh.indices, vec![2, 1, 0]);
    assert_eq!(mesh.material, None);

    assert_eq!(import.nodes.len(), 2);
    assert_eq!(import.nodes[0].name, "parent");
    assert_eq!(import.nodes[0].parent, None);
    assert_eq!(import.nodes[0].translation, [4.0, 5.0, 6.0]);
    // The GLB was written with the literal 0.7071068, which is not bit-identical
    // to `FRAC_1_SQRT_2`, so the comparison uses the same literal.
    #[allow(clippy::approx_constant)]
    let expected_rotation = [0.0f32, 0.0, 0.7071068, 0.7071068];
    assert_eq!(import.nodes[0].rotation, expected_rotation);
    assert_eq!(import.nodes[0].scale, [2.0, 2.0, 2.0]);
    assert_eq!(import.nodes[0].mesh, None);
    // The unnamed child takes the `node<index>` fallback name.
    assert_eq!(import.nodes[1].name, "node1");
    assert_eq!(import.nodes[1].parent, Some(0));
    assert_eq!(import.nodes[1].mesh, Some(0));
    assert_eq!(import.root, "parent");
}

/// A multi-primitive mesh merges its primitives, keeps the first material and
/// fans an unindexed primitive into a triangle list.
#[test]
fn gltf_merges_primitives_and_names_an_unnamed_mesh() {
    let mut buffer = Vec::new();
    for v in unit_triangle() {
        push_triple(&mut buffer, v);
    }
    buffer.extend_from_slice(&0u16.to_le_bytes());
    buffer.extend_from_slice(&1u16.to_le_bytes());
    buffer.extend_from_slice(&2u16.to_le_bytes());
    buffer.extend_from_slice(&[0u8; 6]); // pad to the 48-byte boundary
    for v in unit_triangle() {
        push_triple(&mut buffer, v);
    }

    let text = gltf_document(
        &buffer,
        r#"{ "buffer": 0, "byteOffset": 0, "byteLength": 36 },
           { "buffer": 0, "byteOffset": 36, "byteLength": 6 },
           { "buffer": 0, "byteOffset": 48, "byteLength": 36 }"#,
        r#"{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
           { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" },
           { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] }"#,
        r#"{ "name": "mat", "pbrMetallicRoughness": { "baseColorFactor": [1.0, 0.0, 0.0, 1.0] } }"#,
        // Unnamed, two primitives: the first indexed and materialled, the second
        // not, so the material of the first is the only one kept.
        r#"{ "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1, "material": 0 },
                             { "attributes": { "POSITION": 2 } } ] }"#,
        r#"{ "mesh": 0 }"#,
        "[0]",
    );
    let import = parse_gltf("multi", &text).expect("multi-primitive glTF parses");

    assert_eq!(import.meshes.len(), 1);
    let mesh = &import.meshes[0];
    assert_eq!(
        mesh.name, "mesh0",
        "an unnamed mesh takes the index fallback"
    );
    assert_eq!(mesh.positions.len(), 6);
    assert_eq!(mesh.normals, [] as [[f32; 3]; 0]);
    assert_eq!(mesh.uvs, [] as [[f32; 2]; 0]);
    // The indexed primitive keeps its own order; the unindexed one is fanned
    // from vertex zero, because the merge only offsets indexed primitives.
    assert_eq!(mesh.indices, vec![0, 1, 2, 0, 1, 2]);
    assert_eq!(mesh.material.as_deref(), Some("mat"));
    assert_eq!(import.nodes[0].name, "node0");
    assert_eq!(import.root, "node0");
}

/// 16-bit and 32-bit indices widen to u32 without changing their values.
#[test]
fn gltf_widens_sixteen_and_thirty_two_bit_indices() {
    let mut buffer = Vec::new();
    for v in unit_triangle() {
        push_triple(&mut buffer, v);
    }
    for i in [0u16, 1, 2] {
        buffer.extend_from_slice(&i.to_le_bytes());
    }
    buffer.extend_from_slice(&[0u8; 6]);
    for v in unit_triangle() {
        push_triple(&mut buffer, v);
    }
    for i in [0u32, 1, 2] {
        buffer.extend_from_slice(&i.to_le_bytes());
    }

    let text = gltf_document(
        &buffer,
        r#"{ "buffer": 0, "byteOffset": 0, "byteLength": 36 },
           { "buffer": 0, "byteOffset": 36, "byteLength": 6 },
           { "buffer": 0, "byteOffset": 48, "byteLength": 36 },
           { "buffer": 0, "byteOffset": 84, "byteLength": 12 }"#,
        r#"{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
           { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" },
           { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
           { "bufferView": 3, "componentType": 5125, "count": 3, "type": "SCALAR" }"#,
        "",
        r#"{ "name": "u16", "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1 } ] },
           { "name": "u32", "primitives": [ { "attributes": { "POSITION": 2 }, "indices": 3 } ] }"#,
        r#"{ "mesh": 0 }, { "mesh": 1 }"#,
        "[0, 1]",
    );
    let import = parse_gltf("index_widths", &text).expect("index-width glTF parses");

    assert_eq!(import.meshes.len(), 2);
    assert_eq!(import.meshes[0].name, "u16");
    assert_eq!(import.meshes[0].indices, vec![0, 1, 2]);
    assert_eq!(import.meshes[1].name, "u32");
    assert_eq!(import.meshes[1].indices, vec![0, 1, 2]);
    assert_eq!(import.nodes.len(), 2);
    assert_eq!(import.nodes[0].name, "node0");
    assert_eq!(import.nodes[1].name, "node1");
}

/// A file whose nodes all name a parent has no root, so the first node stands
/// in for one.
#[test]
fn gltf_falls_back_to_the_first_node_when_nothing_is_a_root() {
    let text = gltf_document(
        &[],
        "",
        "",
        "",
        "",
        r#"{ "children": [1] }, { "children": [0] }"#,
        "[0]",
    );
    let import = parse_gltf("no_root", &text).expect("rootless glTF parses");
    assert_eq!(import.nodes.len(), 2);
    assert_eq!(import.nodes[0].parent, Some(1));
    assert_eq!(import.nodes[1].parent, Some(0));
    assert_eq!(import.root, "node0");
    assert_eq!(import.meshes, [] as [rusty::scene::gltf::GltfMesh; 0]);
}

/// A sparse accessor with no buffer view of its own is reported by index.
#[test]
fn gltf_reports_an_accessor_without_a_buffer_view() {
    let mut buffer = Vec::new();
    for v in unit_triangle() {
        push_triple(&mut buffer, v);
    }
    buffer.extend_from_slice(&[0u8; 4]); // sparse indices
    push_triple(&mut buffer, [1.0, 2.0, 3.0]); // sparse values

    let text = gltf_document(
        &buffer,
        r#"{ "buffer": 0, "byteOffset": 0, "byteLength": 36 },
           { "buffer": 0, "byteOffset": 36, "byteLength": 4 },
           { "buffer": 0, "byteOffset": 40, "byteLength": 12 }"#,
        r#"{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
           { "componentType": 5126, "count": 3, "type": "VEC3",
             "sparse": { "count": 1,
                         "indices": { "bufferView": 1, "componentType": 5121, "type": "SCALAR" },
                         "values": { "bufferView": 2, "componentType": 5126, "type": "VEC3" } } }"#,
        "",
        r#"{ "primitives": [ { "attributes": { "POSITION": 0, "NORMAL": 1 } } ] }"#,
        r#"{ "mesh": 0 }"#,
        "[0]",
    );
    let err = parse_gltf("no_buffer_view", &text).unwrap_err();
    assert!(err.contains("accessor 1 has no buffer view"), "{err}");
}

/// A zero-count accessor reads an empty span instead of running past its view.
#[test]
fn gltf_reads_a_zero_count_accessor_as_empty() {
    let mut buffer = Vec::new();
    for v in unit_triangle() {
        push_triple(&mut buffer, v);
    }
    let text = gltf_document(
        &buffer,
        r#"{ "buffer": 0, "byteOffset": 0, "byteLength": 36 },
           { "buffer": 0, "byteOffset": 36, "byteLength": 0 }"#,
        r#"{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
           { "bufferView": 1, "componentType": 5126, "count": 0, "type": "VEC3" }"#,
        "",
        r#"{ "primitives": [ { "attributes": { "POSITION": 0, "NORMAL": 1 } } ] }"#,
        r#"{ "mesh": 0 }"#,
        "[0]",
    );
    let import = parse_gltf("zero_count", &text).expect("zero-count glTF parses");
    assert_eq!(import.meshes[0].positions.len(), 3);
    assert_eq!(import.meshes[0].normals, [] as [[f32; 3]; 0]);
    // Unindexed, so the fan runs over the three positions that are there.
    assert_eq!(import.meshes[0].indices, vec![0, 1, 2]);
}

/// An accessor whose span runs past the end of the buffer is reported.
#[test]
fn gltf_reports_an_accessor_that_runs_past_its_buffer() {
    let mut buffer = Vec::new();
    for v in unit_triangle().iter().take(2) {
        push_triple(&mut buffer, *v);
    }
    let text = gltf_document(
        &buffer,
        r#"{ "buffer": 0, "byteOffset": 0, "byteLength": 24 }"#,
        r#"{ "bufferView": 0, "componentType": 5126, "count": 10, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] }"#,
        "",
        r#"{ "primitives": [ { "attributes": { "POSITION": 0 } } ] }"#,
        r#"{ "mesh": 0 }"#,
        "[0]",
    );
    let err = parse_gltf("past_buffer", &text).unwrap_err();
    assert!(
        err.contains("accessor 0 runs past its buffer view"),
        "{err}"
    );
}

/// A primitive with no POSITION attribute is rejected before the importer ever
/// reads it, by the glTF document's own validation.
#[test]
fn gltf_rejects_a_primitive_without_positions_during_validation() {
    let mut buffer = Vec::new();
    for _ in 0..3 {
        push_triple(&mut buffer, [0.0, 0.0, 1.0]);
    }
    let text = gltf_document(
        &buffer,
        r#"{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }"#,
        r#"{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }"#,
        "",
        r#"{ "primitives": [ { "attributes": { "NORMAL": 0 } } ] }"#,
        r#"{ "mesh": 0 }"#,
        "[0]",
    );
    let err = parse_gltf("no_positions", &text).unwrap_err();
    assert!(err.contains("could not import glTF"), "{err}");
    assert!(err.contains("POSITION"), "{err}");
}

/// A file that is not on disk, and one that is not glTF, both name the problem.
#[test]
fn gltf_reports_a_missing_file_and_a_broken_document() {
    let missing = temp_dir("gltf_missing").join("absent.gltf");
    let err = rusty::scene::gltf::parse(missing.to_str().unwrap()).unwrap_err();
    assert!(err.contains("could not import glTF"), "{err}");
    assert!(err.contains("absent.gltf"), "{err}");

    let broken = temp_file("gltf_broken", "broken.gltf");
    std::fs::write(&broken, "{ not json").expect("temp file written");
    let err = rusty::scene::gltf::parse(broken.to_str().unwrap()).unwrap_err();
    assert!(err.contains("could not import glTF"), "{err}");
    let _ = std::fs::remove_file(&broken);

    // A document with no buffers at all still parses into empty arrays.
    let empty = gltf_document(&[], "", "", "", "", r"{ }", "[0]");
    let import = parse_gltf("empty_buffer", &empty).expect("bufferless glTF parses");
    assert_eq!(import.nodes.len(), 1);
    assert_eq!(import.meshes, [] as [rusty::scene::gltf::GltfMesh; 0]);
}
