//! Integration coverage for the editor's panel and support modules.
//!
//! The editor's panel and support modules live in the crate's library surface
//! (`src/lib.rs`), so this integration test drives them through `editor::`. Each
//! test builds the smallest state that exercises one function or branch and
//! asserts on the resulting scene, undo stack or panel model. The egui panels
//! themselves live in `ui.rs` (owned by another lane); these tests drive the pure
//! models and the viewport/inspector support code those panels call into.

use editor::app::EditorApp;
use editor::app::tab;
use editor::console;
use editor::content;
use editor::gizmo;
use editor::gltf_export;
use editor::hierarchy;
use editor::inspector;
use editor::profiler_model;
use editor::scene_ops;
use editor::screenshot;
use editor::undo;
use editor::viewport;
use editor::watcher;

use rusty::ecs::{Entity, World};
use rusty::math::Vec3;
use rusty::reflect::Registry;
use rusty::scene::SceneGraph;

use editor::undo::{CAP, Command, CommandStack, NodeSnapshot};
use rusty::Engine;

/// A bare scene graph, world and undo stack for the pure scene-op tests.
fn scene_world() -> (SceneGraph, World, CommandStack) {
    (SceneGraph::new(), World::new(), CommandStack::new())
}

/// A registry holding every built-in component, without building a GPU engine.
///
/// [`rusty::ecs::register_builtins`] fills the registry's descriptors and
/// factories; the throwaway world only receives the ECS type info, which the
/// scene-op and inspector tests do not need.
fn builtin_registry() -> Registry {
    let mut registry = Registry::new();
    let mut world = World::new();
    rusty::ecs::register_builtins(&mut registry, &mut world);
    registry
}

/// Build a real offscreen editor app for the tests that need the full app.
/// Construction is serialised across the whole test binary. Each app opens a
/// wgpu 31 engine device and a wgpu 30 UI device, and the harness runs tests on
/// several threads; simultaneous device creations segfaulted under lavapipe, the
/// software Vulkan implementation the CI runner falls back to. The lock changes
/// when the devices are built, never what the tests assert.
/// Alias of `app_lock` for the engine-building helpers, so a reader sees the
/// same name the engine's own tests use.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    app_lock()
}

fn app_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn offscreen_app() -> EditorApp {
    let _guard = app_lock();
    let engine = Engine::new(None, None, 640, 480, 1.0 / 60.0, 2);
    EditorApp::new(engine, (640, 480), true, None)
}

// ---------------------------------------------------------------------------
// scene_ops: every scene mutation and its undo counterpart.
// ---------------------------------------------------------------------------

/// Count the live nodes whose name is `name`.
fn count_named(scene: &SceneGraph, name: &str) -> usize {
    scene
        .nodes()
        .iter()
        .filter(|n| scene.name(**n) == name)
        .count()
}

#[test]
fn add_node_makes_a_root_and_a_child_and_round_trips_through_undo() {
    let (mut scene, mut world, mut stack) = scene_world();
    let root = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Root", None);
    let child = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Child", Some(root));

    assert_eq!(scene.nodes().len(), 2);
    assert_eq!(scene.name(root), "Root");
    assert_eq!(scene.name(child), "Child");
    assert_eq!(undo::find_parent(&scene, child), Some(root));
    // The node is mirrored into the ECS world with a Transform and Name.
    let we = scene.world_entity(child).expect("world entity");
    assert!(world.get::<rusty::ecs::Transform>(we).is_some());
    assert_eq!(world.get::<rusty::ecs::Name>(we).unwrap().value, "Child");
    assert_eq!(stack.len(), 2);
    assert_eq!(stack.undo_label(), Some("Add Child"));

    // Undo the child, then the root; redo both.
    stack.undo(&mut scene, &mut world);
    assert_eq!(scene.nodes().len(), 1, "undo removed the child");
    stack.undo(&mut scene, &mut world);
    assert_eq!(scene.nodes().len(), 0, "undo removed the root");
    stack.redo(&mut scene, &mut world);
    stack.redo(&mut scene, &mut world);
    assert_eq!(scene.nodes().len(), 2, "redo restored both");
    assert_eq!(stack.redo_len(), 0);
}

#[test]
fn delete_node_detaches_children_and_round_trips() {
    let (mut scene, mut world, mut stack) = scene_world();
    let root = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Root", None);
    let a = scene_ops::add_node(&mut scene, &mut world, &mut stack, "A", Some(root));
    let b = scene_ops::add_node(&mut scene, &mut world, &mut stack, "B", Some(root));

    // Delete a leaf.
    scene_ops::delete_node(&mut scene, &mut world, &mut stack, b);
    assert!(!scene.contains(b));
    assert_eq!(scene.children(root), vec![a]);
    stack.undo(&mut scene, &mut world);
    assert_eq!(count_named(&scene, "B"), 1, "undo restored the leaf");
    assert_eq!(stack.redo_len(), 1, "the command moved to the redo stack");
    // Redoing the delete runs its redo closure (despawn of the captured entity).
    stack.redo(&mut scene, &mut world);
    assert_eq!(stack.redo_len(), 0, "the redo closure ran");

    // Delete the root: its children survive as roots.
    scene_ops::delete_node(&mut scene, &mut world, &mut stack, root);
    assert!(!scene.contains(root));
    assert_eq!(undo::find_parent(&scene, a), None, "child became a root");
    stack.undo(&mut scene, &mut world);
    assert_eq!(count_named(&scene, "Root"), 1, "undo restored the root");
    assert_eq!(stack.redo_len(), 1);
}

/// Regression (review P1-3): rebuild-style commands captured the original
/// entity, so a second undo→redo cycle despawned a dead slot — nodes survived
/// an undo, or a redo duplicated them. Every cycle must operate on the node
/// that actually exists now, and the node count must never drift.
#[test]
fn undo_redo_cycles_never_lose_or_duplicate_nodes() {
    let (mut scene, mut world, mut stack) = scene_world();

    // Add: two full cycles, exactly one node at a time.
    scene_ops::add_node(&mut scene, &mut world, &mut stack, "A", None);
    for cycle in 0..2 {
        stack.undo(&mut scene, &mut world);
        assert_eq!(
            count_named(&scene, "A"),
            0,
            "cycle {cycle}: undo removed it"
        );
        stack.redo(&mut scene, &mut world);
        assert_eq!(
            count_named(&scene, "A"),
            1,
            "cycle {cycle}: redo restored exactly one"
        );
    }

    // Delete: delete→undo→redo→undo, contents checked at every step. The old
    // code's redo despawned the stale captured handle, so the restored node
    // survived the redo.
    let node = scene_ops::add_node(&mut scene, &mut world, &mut stack, "B", None);
    stack.clear();
    scene_ops::delete_node(&mut scene, &mut world, &mut stack, node);
    assert_eq!(count_named(&scene, "B"), 0);
    stack.undo(&mut scene, &mut world);
    assert_eq!(count_named(&scene, "B"), 1, "undo restored it");
    stack.redo(&mut scene, &mut world);
    assert_eq!(
        count_named(&scene, "B"),
        0,
        "redo deleted the restored node, not a stale handle"
    );
    stack.undo(&mut scene, &mut world);
    assert_eq!(
        count_named(&scene, "B"),
        1,
        "the second undo restored it again"
    );

    // Duplicate: two cycles, and the source is never touched.
    let src = scene_ops::add_node(&mut scene, &mut world, &mut stack, "C", None);
    stack.clear();
    scene_ops::duplicate_node(&mut scene, &mut world, &mut stack, src);
    for cycle in 0..2 {
        stack.undo(&mut scene, &mut world);
        assert_eq!(
            count_named(&scene, "C"),
            1,
            "cycle {cycle}: undo removed the copy, source survives"
        );
        stack.redo(&mut scene, &mut world);
        assert_eq!(
            count_named(&scene, "C"),
            2,
            "cycle {cycle}: redo restored exactly one copy"
        );
    }
}

#[test]
fn duplicate_node_copies_transform_components_and_parent() {
    let (mut scene, mut world, mut stack) = scene_world();
    let registry = builtin_registry();
    let root = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Root", None);
    let src = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Src", Some(root));
    scene_ops::set_position(
        &mut scene,
        &mut world,
        &mut stack,
        src,
        Vec3::new(1.0, 2.0, 3.0),
    );
    scene_ops::set_scale(
        &mut scene,
        &mut world,
        &mut stack,
        src,
        Vec3::new(2.0, 2.0, 2.0),
    );
    scene_ops::add_component(
        &mut scene,
        &mut world,
        &mut stack,
        &registry,
        src,
        "MeshHandle",
    );

    let copy = scene_ops::duplicate_node(&mut scene, &mut world, &mut stack, src);
    assert_ne!(copy, src);
    assert_eq!(scene.name(copy), "Src", "the copy keeps the name");
    assert_eq!(scene.position(copy), Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(scene.scale(copy), Vec3::new(2.0, 2.0, 2.0));
    assert_eq!(
        undo::find_parent(&scene, copy),
        Some(root),
        "sibling under the same parent"
    );
    assert!(
        scene.component(copy, "MeshHandle").is_some(),
        "components copied"
    );
    assert_eq!(stack.undo_label(), Some("Duplicate Src"));

    stack.undo(&mut scene, &mut world);
    assert!(!scene.contains(copy), "undo removed the copy");
    assert_eq!(count_named(&scene, "Src"), 1);
    stack.redo(&mut scene, &mut world);
    assert_eq!(count_named(&scene, "Src"), 2, "redo restored the copy");
    assert_eq!(stack.redo_len(), 0);

    // Duplicating a root node (no parent) skips the re-parent branch.
    let root_copy = scene_ops::duplicate_node(&mut scene, &mut world, &mut stack, root);
    assert_eq!(
        undo::find_parent(&scene, root_copy),
        None,
        "a root copy stays a root"
    );
}

#[test]
fn rename_node_is_a_noop_when_unchanged_and_updates_the_world_name() {
    let (mut scene, mut world, mut stack) = scene_world();
    let node = scene_ops::add_node(&mut scene, &mut world, &mut stack, "old", None);
    let we = scene.world_entity(node).unwrap();
    stack.clear();

    // Renaming to the same name pushes nothing.
    scene_ops::rename_node(&mut scene, &mut world, &mut stack, node, "old");
    assert_eq!(stack.len(), 0, "a no-op rename pushes no command");

    scene_ops::rename_node(&mut scene, &mut world, &mut stack, node, "new");
    assert_eq!(scene.name(node), "new");
    assert_eq!(
        world.get::<rusty::ecs::Name>(we).unwrap().value,
        "new",
        "the ECS Name follows"
    );
    assert_eq!(stack.undo_label(), Some("Rename old"));

    stack.undo(&mut scene, &mut world);
    assert_eq!(scene.name(node), "old");
    stack.redo(&mut scene, &mut world);
    assert_eq!(scene.name(node), "new");

    // Renaming a node with no mirrored ECS entity skips the world update.
    let bare = scene.spawn("bare");
    scene_ops::rename_node(&mut scene, &mut world, &mut stack, bare, "renamed");
    assert_eq!(scene.name(bare), "renamed");

    // Renaming a node whose world entity has no Name component skips the write.
    // An empty spawn name inserts no Name, so the world entity stays nameless.
    let nameless = scene.spawn("nameless");
    let we = world.spawn("");
    scene.set_world_entity(nameless, we);
    scene_ops::rename_node(&mut scene, &mut world, &mut stack, nameless, "renamed2");
    assert_eq!(scene.name(nameless), "renamed2");
}

#[test]
fn reparent_node_covers_every_parent_branch() {
    let (mut scene, mut world, mut stack) = scene_world();
    let root = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Root", None);
    let other = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Other", None);
    let child = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Child", Some(root));

    // A root node (old parent None) reparented under a child (new parent Some).
    scene_ops::reparent_node(&mut scene, &mut world, &mut stack, other, Some(child));
    assert_eq!(undo::find_parent(&scene, other), Some(child));
    stack.undo(&mut scene, &mut world);
    // The undo closure's `old` is None, so it leaves `other` where the redo put it.
    stack.redo(&mut scene, &mut world);
    assert_eq!(undo::find_parent(&scene, other), Some(child));

    // A child (old parent Some) reparented to a root (new parent None).
    scene_ops::reparent_node(&mut scene, &mut world, &mut stack, child, None);
    stack.undo(&mut scene, &mut world);
    assert_eq!(
        undo::find_parent(&scene, child),
        Some(root),
        "undo re-attaches to the old parent"
    );
    stack.redo(&mut scene, &mut world);

    // Reparenting to the current parent is a no-op.
    let current = undo::find_parent(&scene, child);
    let before = stack.len();
    scene_ops::reparent_node(&mut scene, &mut world, &mut stack, child, current);
    assert_eq!(stack.len(), before, "a same-parent reparent pushes nothing");
}

#[test]
fn set_position_rotation_scale_visibility_each_round_trip() {
    let (mut scene, mut world, mut stack) = scene_world();
    let node = scene_ops::add_node(&mut scene, &mut world, &mut stack, "n", None);
    stack.clear();

    // Position: no-op then change.
    let pos0 = scene.position(node);
    scene_ops::set_position(&mut scene, &mut world, &mut stack, node, pos0);
    assert_eq!(stack.len(), 0, "an unchanged position pushes nothing");
    scene_ops::set_position(
        &mut scene,
        &mut world,
        &mut stack,
        node,
        Vec3::new(4.0, 5.0, 6.0),
    );
    assert_eq!(scene.position(node), Vec3::new(4.0, 5.0, 6.0));
    stack.undo(&mut scene, &mut world);
    assert_eq!(scene.position(node), Vec3::ZERO);
    stack.redo(&mut scene, &mut world);
    assert_eq!(scene.position(node), Vec3::new(4.0, 5.0, 6.0));

    // Rotation.
    let rot = [
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
    ];
    let rot0 = scene.rotation(node);
    scene_ops::set_rotation(&mut scene, &mut world, &mut stack, node, rot0);
    assert_eq!(stack.len(), 1, "an unchanged rotation pushes nothing");
    scene_ops::set_rotation(&mut scene, &mut world, &mut stack, node, rot);
    assert_eq!(scene.rotation(node), rot);
    stack.undo(&mut scene, &mut world);
    assert_eq!(scene.rotation(node), [0.0, 0.0, 0.0, 1.0]);
    stack.redo(&mut scene, &mut world);
    assert_eq!(scene.rotation(node), rot);

    // Scale.
    scene_ops::set_scale(
        &mut scene,
        &mut world,
        &mut stack,
        node,
        Vec3::new(3.0, 3.0, 3.0),
    );
    assert_eq!(scene.scale(node), Vec3::new(3.0, 3.0, 3.0));
    stack.undo(&mut scene, &mut world);
    assert_eq!(scene.scale(node), Vec3::ONE);
    stack.redo(&mut scene, &mut world);
    assert_eq!(scene.scale(node), Vec3::new(3.0, 3.0, 3.0));

    // Visibility.
    scene_ops::set_visible(&mut scene, &mut world, &mut stack, node, true);
    assert_eq!(stack.len(), 3, "an unchanged visibility pushes nothing");
    scene_ops::set_visible(&mut scene, &mut world, &mut stack, node, false);
    assert!(!scene.visible(node));
    stack.undo(&mut scene, &mut world);
    assert!(scene.visible(node));
    stack.redo(&mut scene, &mut world);
    assert!(!scene.visible(node));
}

#[test]
fn add_component_uses_the_registry_and_rejects_unknown_names() {
    let (mut scene, mut world, mut stack) = scene_world();
    let registry = builtin_registry();
    let node = scene_ops::add_node(&mut scene, &mut world, &mut stack, "n", None);
    stack.clear();

    // An unregistered component name is rejected.
    assert!(!scene_ops::add_component(
        &mut scene,
        &mut world,
        &mut stack,
        &registry,
        node,
        "NoSuchComponent"
    ));
    assert_eq!(stack.len(), 0);

    // A registered component attaches with its default RON.
    assert!(scene_ops::add_component(
        &mut scene,
        &mut world,
        &mut stack,
        &registry,
        node,
        "MeshHandle"
    ));
    assert_eq!(
        scene.component(node, "MeshHandle").unwrap(),
        "(mesh: 0, material: 0)"
    );
    assert_eq!(stack.undo_label(), Some("Add MeshHandle"));
    // Undo of an add removes the component again — on whichever entity the
    // node lives under now (a rebuild hands out a fresh one). The old code
    // rebuilt to the after snapshot here, so the component "survived" its own
    // undo; the test used to enshrine that.
    stack.undo(&mut scene, &mut world);
    let after_undo = scene.nodes()[0];
    assert_eq!(
        scene.nodes().len(),
        1,
        "undo rebuilt in place, no duplicate"
    );
    assert!(
        scene.component(after_undo, "MeshHandle").is_none(),
        "undo of an add removes the component"
    );
    stack.redo(&mut scene, &mut world);
    assert_eq!(
        scene.nodes().len(),
        1,
        "redo rebuilt in place, no duplicate"
    );
    assert!(scene.component(scene.nodes()[0], "MeshHandle").is_some());
    // And the whole cycle runs again without drifting.
    stack.undo(&mut scene, &mut world);
    assert!(
        scene.component(scene.nodes()[0], "MeshHandle").is_none(),
        "second undo also removes it"
    );
}

#[test]
fn add_component_ron_and_set_component_ron_cover_success_and_failure() {
    let (mut scene, mut world, mut stack) = scene_world();
    let node = scene_ops::add_node(&mut scene, &mut world, &mut stack, "n", None);
    stack.clear();

    // A valid RON write lands.
    assert!(scene_ops::add_component_ron(
        &mut scene,
        &mut world,
        &mut stack,
        node,
        "MeshHandle",
        "(mesh: 3, material: 1)"
    ));
    assert_eq!(
        scene.component(node, "MeshHandle").unwrap(),
        "(mesh: 3, material: 1)"
    );
    assert_eq!(stack.undo_label(), Some("Add MeshHandle"));

    // A write to a node that no longer exists fails.
    let ghost = Entity::NULL;
    assert!(!scene_ops::add_component_ron(
        &mut scene,
        &mut world,
        &mut stack,
        ghost,
        "MeshHandle",
        "(mesh: 0, material: 0)"
    ));

    // set_component_ron replaces an existing component's value.
    assert!(scene_ops::set_component_ron(
        &mut scene,
        &mut world,
        &mut stack,
        node,
        "MeshHandle",
        "(mesh: 9, material: 2)"
    ));
    assert_eq!(
        scene.component(node, "MeshHandle").unwrap(),
        "(mesh: 9, material: 2)"
    );
    assert_eq!(stack.undo_label(), Some("Change MeshHandle"));
    // Undo of a change restores the BEFORE value. The old code rebuilt to the
    // after value here — the change was not undoable at all — and the test
    // used to assert that.
    stack.undo(&mut scene, &mut world);
    assert_eq!(
        scene.component(scene.nodes()[0], "MeshHandle").unwrap(),
        "(mesh: 3, material: 1)",
        "undo restores the value from before the change"
    );
    stack.redo(&mut scene, &mut world);
    assert_eq!(
        scene.component(scene.nodes()[0], "MeshHandle").unwrap(),
        "(mesh: 9, material: 2)",
        "redo re-applies the change"
    );

    // set_component_ron on a missing node fails.
    assert!(!scene_ops::set_component_ron(
        &mut scene,
        &mut world,
        &mut stack,
        ghost,
        "MeshHandle",
        "(mesh: 0, material: 0)"
    ));
}

#[test]
fn remove_component_rebuilds_the_node_and_round_trips() {
    let (mut scene, mut world, mut stack) = scene_world();
    let registry = builtin_registry();
    let node = scene_ops::add_node(&mut scene, &mut world, &mut stack, "n", None);
    scene_ops::add_component(
        &mut scene,
        &mut world,
        &mut stack,
        &registry,
        node,
        "MeshHandle",
    );
    scene_ops::add_component(&mut scene, &mut world, &mut stack, &registry, node, "Light");

    let new_entity =
        scene_ops::remove_component(&mut scene, &mut world, &mut stack, node, "MeshHandle");
    // The rebuild hands out a fresh entity; MeshHandle is gone, Light remains.
    assert!(scene.component(new_entity, "MeshHandle").is_none());
    assert!(scene.component(new_entity, "Light").is_some());
    assert_eq!(stack.undo_label(), Some("Remove MeshHandle"));

    stack.undo(&mut scene, &mut world);
    let after_undo = scene.nodes()[0];
    assert!(
        scene.component(after_undo, "MeshHandle").is_some(),
        "undo of a remove restores the component"
    );
    assert_eq!(
        scene.nodes().len(),
        1,
        "undo rebuilt in place, no duplicate"
    );
    stack.redo(&mut scene, &mut world);
    assert!(
        scene.component(scene.nodes()[0], "MeshHandle").is_none(),
        "redo removes it again"
    );
    assert_eq!(
        scene.nodes().len(),
        1,
        "redo rebuilt in place, no duplicate"
    );
}

#[test]
fn rebuild_keeps_children_and_survives_a_deleted_parent_snapshot() {
    let (mut scene, mut world, mut stack) = scene_world();
    let registry = builtin_registry();
    let root = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Root", None);
    let node = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Node", Some(root));
    let kid = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Kid", Some(node));
    scene_ops::add_component(
        &mut scene,
        &mut world,
        &mut stack,
        &registry,
        node,
        "MeshHandle",
    );

    // Removing the component rebuilds `node`; its child must follow the new entity.
    let new_entity =
        scene_ops::remove_component(&mut scene, &mut world, &mut stack, node, "MeshHandle");
    assert_eq!(
        undo::find_parent(&scene, kid),
        Some(new_entity),
        "the child re-attached to the rebuilt node"
    );

    // Undoing an add-component whose parent was deleted exercises `restore_node`
    // with a snapshot parent that is no longer in the scene. A separate stack
    // deletes the root so the main stack's undo hits that path.
    scene_ops::add_component(
        &mut scene, &mut world, &mut stack, &registry, new_entity, "Light",
    );
    let mut side = CommandStack::new();
    scene_ops::delete_node(&mut scene, &mut world, &mut side, root);
    stack.undo(&mut scene, &mut world);
    assert_eq!(stack.redo_len(), 1, "the undo ran with the parent absent");
}

#[test]
fn despawn_handles_a_node_without_a_world_entity() {
    let (mut scene, mut world, mut stack) = scene_world();
    // A node spawned directly through the scene graph has no mirrored ECS entity.
    let orphan = scene.spawn("orphan");
    assert_eq!(scene.world_entity(orphan), None);
    scene_ops::delete_node(&mut scene, &mut world, &mut stack, orphan);
    assert!(
        !scene.contains(orphan),
        "delete tolerates a missing world entity"
    );
    stack.undo(&mut scene, &mut world);
    assert_eq!(count_named(&scene, "orphan"), 1, "undo restored the orphan");
}

#[test]
fn world_center_and_scale_read_the_world_transform() {
    let (mut scene, mut world, mut stack) = scene_world();
    let parent = scene_ops::add_node(&mut scene, &mut world, &mut stack, "p", None);
    let child = scene_ops::add_node(&mut scene, &mut world, &mut stack, "c", Some(parent));
    scene_ops::set_position(
        &mut scene,
        &mut world,
        &mut stack,
        parent,
        Vec3::new(1.0, 0.0, 0.0),
    );
    scene_ops::set_position(
        &mut scene,
        &mut world,
        &mut stack,
        child,
        Vec3::new(0.0, 2.0, 0.0),
    );
    scene_ops::set_scale(
        &mut scene,
        &mut world,
        &mut stack,
        child,
        Vec3::new(2.0, 2.0, 2.0),
    );

    let center = scene_ops::world_center(&scene, child);
    assert!(
        (center - Vec3::new(1.0, 2.0, 0.0)).length() < 1e-4,
        "center is {center:?}"
    );
    let scale = scene_ops::world_scale(&scene, child);
    assert!(
        (scale - Vec3::new(2.0, 2.0, 2.0)).length() < 1e-3,
        "scale is {scale:?}"
    );
}

// ---------------------------------------------------------------------------
// undo: the command stack, snapshots and parent lookup.
// ---------------------------------------------------------------------------

#[test]
fn command_stack_tracks_labels_redo_and_clear() {
    let (mut scene, mut world, mut stack) = scene_world();
    assert!(stack.is_empty());
    assert_eq!(stack.len(), 0);
    assert_eq!(stack.redo_len(), 0);
    assert_eq!(stack.undo_label(), None);
    assert_eq!(stack.redo_label(), None);

    // Undo and redo on empty stacks return None.
    assert_eq!(stack.undo(&mut scene, &mut world), None);
    assert_eq!(stack.redo(&mut scene, &mut world), None);

    let node = scene_ops::add_node(&mut scene, &mut world, &mut stack, "a", None);
    scene_ops::set_position(
        &mut scene,
        &mut world,
        &mut stack,
        node,
        Vec3::new(1.0, 0.0, 0.0),
    );
    assert_eq!(stack.undo_label(), Some("Move"));

    let label = stack.undo(&mut scene, &mut world).unwrap();
    assert_eq!(label, "Move");
    assert_eq!(stack.redo_label(), Some("Move"));
    assert_eq!(stack.undo_label(), Some("Add a"));

    let label = stack.redo(&mut scene, &mut world).unwrap();
    assert_eq!(label, "Move");

    // Pushing a new command clears the redo history.
    stack.undo(&mut scene, &mut world);
    assert_eq!(stack.redo_len(), 1);
    scene_ops::set_position(
        &mut scene,
        &mut world,
        &mut stack,
        node,
        Vec3::new(0.0, 1.0, 0.0),
    );
    assert_eq!(stack.redo_len(), 0, "a push clears the redo stack");

    stack.clear();
    assert!(stack.is_empty());
    assert_eq!(stack.redo_len(), 0);
}

#[test]
fn command_stack_drops_the_oldest_entry_at_the_cap() {
    let (mut scene, mut world, mut stack) = scene_world();
    for i in 0..(CAP + 5) {
        stack.push(Command::new(format!("op{i}"), |_, _| {}, |_, _| {}));
    }
    assert_eq!(stack.len(), CAP);
    // The newest command survives; the oldest five were drained.
    assert_eq!(stack.undo_label(), Some(format!("op{}", CAP + 4).as_str()));
    let first_undone = stack.undo(&mut scene, &mut world).unwrap();
    assert_eq!(first_undone, format!("op{}", CAP + 4));
    // Undoing the whole cap reaches the oldest surviving command.
    while !stack.is_empty() {
        stack.undo(&mut scene, &mut world);
    }
    assert_eq!(stack.redo_len(), CAP);
}

#[test]
fn node_snapshot_captures_every_field() {
    let (mut scene, mut world, mut stack) = scene_world();
    let registry = builtin_registry();
    let root = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Root", None);
    let node = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Node", Some(root));
    scene_ops::set_position(
        &mut scene,
        &mut world,
        &mut stack,
        node,
        Vec3::new(1.0, 2.0, 3.0),
    );
    scene_ops::set_rotation(
        &mut scene,
        &mut world,
        &mut stack,
        node,
        [0.0, 1.0, 0.0, 0.0],
    );
    scene_ops::set_scale(
        &mut scene,
        &mut world,
        &mut stack,
        node,
        Vec3::new(2.0, 2.0, 2.0),
    );
    scene_ops::set_visible(&mut scene, &mut world, &mut stack, node, false);
    scene_ops::add_component(
        &mut scene,
        &mut world,
        &mut stack,
        &registry,
        node,
        "MeshHandle",
    );

    let snap = NodeSnapshot::capture(&scene, node);
    assert_eq!(snap.entity, node);
    assert_eq!(snap.name, "Node");
    assert_eq!(snap.parent, Some(root));
    assert_eq!(snap.position, Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(snap.rotation, [0.0, 1.0, 0.0, 0.0]);
    assert_eq!(snap.scale, Vec3::new(2.0, 2.0, 2.0));
    assert!(!snap.visible);
    assert_eq!(snap.components.len(), 1);
    assert_eq!(snap.components[0].0, "MeshHandle");
}

#[test]
fn find_parent_returns_none_for_a_root() {
    let (mut scene, _world, _stack) = scene_world();
    let root = scene.spawn("root");
    let child = scene.spawn("child");
    scene.parent(child, root);
    assert_eq!(undo::find_parent(&scene, child), Some(root));
    assert_eq!(undo::find_parent(&scene, root), None);
}

// ---------------------------------------------------------------------------
// gizmo: axis maths, quaternion helpers and the three gizmo mesh builders.
// ---------------------------------------------------------------------------

#[test]
fn gizmo_mode_labels_and_axis_units() {
    assert_eq!(gizmo::GizmoMode::default(), gizmo::GizmoMode::Translate);
    assert_eq!(gizmo::GizmoMode::Translate.label(), "Translate");
    assert_eq!(gizmo::GizmoMode::Rotate.label(), "Rotate");
    assert_eq!(gizmo::GizmoMode::Scale.label(), "Scale");

    assert_eq!(gizmo::GizmoAxis::X.unit(), Vec3::X);
    assert_eq!(gizmo::GizmoAxis::Y.unit(), Vec3::Y);
    assert_eq!(gizmo::GizmoAxis::Z.unit(), Vec3::Z);
    assert_eq!(
        gizmo::GizmoAxis::ALL,
        [
            gizmo::GizmoAxis::X,
            gizmo::GizmoAxis::Y,
            gizmo::GizmoAxis::Z
        ]
    );
}

#[test]
fn gizmo_translate_delta_and_apply_drag_project_onto_the_axis() {
    // The delta keeps only the component along the axis.
    let drag = Vec3::new(4.0, -7.0, 9.0);
    assert!(
        (gizmo::gizmo_translate_delta(gizmo::GizmoAxis::X, drag) - Vec3::new(4.0, 0.0, 0.0))
            .length()
            < 1e-4
    );
    assert!(
        (gizmo::gizmo_translate_delta(gizmo::GizmoAxis::Y, drag) - Vec3::new(0.0, -7.0, 0.0))
            .length()
            < 1e-4
    );
    assert!(
        (gizmo::gizmo_translate_delta(gizmo::GizmoAxis::Z, drag) - Vec3::new(0.0, 0.0, 9.0))
            .length()
            < 1e-4
    );

    // apply_translate_drag moves the node on the axis only, for Y and Z too.
    let mut scene = SceneGraph::new();
    let node = scene.spawn("n");
    scene.set_position(node, Vec3::new(1.0, 2.0, 3.0));
    gizmo::apply_translate_drag(&mut scene, node, gizmo::GizmoAxis::Y, drag);
    assert!((scene.position(node) - Vec3::new(1.0, -5.0, 3.0)).length() < 1e-4);
    gizmo::apply_translate_drag(&mut scene, node, gizmo::GizmoAxis::Z, drag);
    assert!((scene.position(node) - Vec3::new(1.0, -5.0, 12.0)).length() < 1e-4);
}

#[test]
fn quaternion_helpers_multiply_and_normalise() {
    // rotate_about builds a unit quaternion for each axis.
    let qx = gizmo::rotate_about(gizmo::GizmoAxis::X, std::f32::consts::FRAC_PI_2);
    assert!((qx[0] - (std::f32::consts::FRAC_PI_2 * 0.5).sin()).abs() < 1e-4);
    let qy = gizmo::rotate_about(gizmo::GizmoAxis::Y, 1.0);
    let qz = gizmo::rotate_about(gizmo::GizmoAxis::Z, 1.0);
    assert!(qy[1].abs() > 0.0 && qz[2].abs() > 0.0);

    // quat_mul of a rotation with itself is a valid quaternion product.
    let prod = gizmo::quat_mul(qx, qx);
    assert!(prod[3].abs() <= 1.0);
    // Multiplying by the identity leaves a quaternion unchanged.
    let identity = [0.0, 0.0, 0.0, 1.0];
    let same = gizmo::quat_mul(qx, identity);
    for i in 0..4 {
        assert!((same[i] - qx[i]).abs() < 1e-4);
    }

    // quat_normalize scales to unit length and falls back to identity when degenerate.
    let norm = gizmo::quat_normalize([0.0, 0.0, 2.0, 0.0]);
    assert!((norm[2] - 1.0).abs() < 1e-4);
    assert_eq!(
        gizmo::quat_normalize([0.0, 0.0, 0.0, 0.0]),
        [0.0, 0.0, 0.0, 1.0]
    );
}

#[test]
fn gizmo_mesh_builders_produce_geometry_and_tolerate_zero_length() {
    let translate = gizmo::translate_gizmo_mesh(1.5, 0.06);
    assert!(!translate.is_empty());
    assert!(translate.index_count().is_multiple_of(3));

    let rotate = gizmo::rotate_gizmo_mesh(1.5, 0.06, 8);
    assert!(!rotate.is_empty());

    let scale = gizmo::scale_gizmo_mesh(1.5, 0.09);
    assert!(!scale.is_empty());

    let wire = gizmo::wireframe_cube_mesh(0.03);
    assert!(!wire.is_empty());
    // Twelve edges, each a six-face box: 12 * 6 quads * 4 vertices.
    assert_eq!(wire.vertex_count(), 12 * 6 * 4);

    let grid = gizmo::grid_mesh(3, 0.06);
    assert!(!grid.is_empty());
    // 7 lines each way (x and z), each a quad of 4 vertices.
    assert_eq!(grid.vertex_count(), 7 * 2 * 4);

    // A zero-length gizmo drives box_between's degenerate early return.
    let degenerate = gizmo::translate_gizmo_mesh(0.0, 0.06);
    assert!(!degenerate.is_empty(), "the tip pyramids still build");
}

// ---------------------------------------------------------------------------
// console: the log view model and level colours.
// ---------------------------------------------------------------------------

#[test]
fn console_view_filters_by_level_search_and_window() {
    use rusty::jobs::{Log, LogLevel};
    let log = Log::new(2048);
    for i in 0..60 {
        let level = if i % 3 == 0 {
            LogLevel::Warn
        } else {
            LogLevel::Info
        };
        log.push(level, format!("line {i}"), i as f32);
    }

    // Unfiltered: the last VIEW_LIMIT entries, autoscroll passed through.
    let view = console::console_view(&log, None, "", true);
    assert_eq!(view.entries.len(), console::VIEW_LIMIT);
    assert!(view.autoscroll);
    assert_eq!(view.entries.last().unwrap().message, "line 59");

    // A minimum level keeps only that level and above.
    let warned = console::console_view(&log, Some(LogLevel::Warn), "", false);
    assert_ne!(warned.entries, [] as [rusty::jobs::LogEntry; 0]);
    assert!(warned.entries.iter().all(|e| e.level >= LogLevel::Warn));
    assert!(!warned.autoscroll);

    // A search substring filters case-insensitively.
    let searched = console::console_view(&log, None, "LINE 5", true);
    assert_ne!(searched.entries, [] as [rusty::jobs::LogEntry; 0]);
    assert!(
        searched
            .entries
            .iter()
            .all(|e| e.message.to_lowercase().contains("line 5"))
    );

    // A log shorter than the window returns everything.
    let small = Log::new(16);
    small.push(LogLevel::Info, "only".to_string(), 0.0);
    let view = console::console_view(&small, None, "", true);
    assert_eq!(view.entries.len(), 1);
}

#[test]
fn level_color_maps_every_level() {
    use rusty::jobs::LogLevel;
    assert_eq!(console::level_color(LogLevel::Trace)[3], 1.0);
    assert_eq!(console::level_color(LogLevel::Info)[3], 1.0);
    assert_eq!(console::level_color(LogLevel::Warn)[3], 1.0);
    assert_eq!(console::level_color(LogLevel::Error)[3], 1.0);
    // The four levels are visually distinct.
    let trace = console::level_color(LogLevel::Trace);
    let error = console::level_color(LogLevel::Error);
    assert_ne!(trace, error);
}

// ---------------------------------------------------------------------------
// hierarchy: the tree model, filtering and labels.
// ---------------------------------------------------------------------------

#[test]
fn hierarchy_rows_walk_the_tree_and_filter_by_descendant() {
    let mut scene = SceneGraph::new();
    let root = scene.spawn("Root");
    let child = scene.spawn("Child");
    let grandchild = scene.spawn("Grandchild");
    let _other = scene.spawn("Other");
    scene.parent(child, root);
    scene.parent(grandchild, child);
    scene.set_visible(child, false);

    // No filter: every node, roots first, indented by depth.
    let rows = hierarchy::hierarchy_rows(&scene, "", Some(child));
    let names: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, vec!["Root", "Child", "Grandchild", "Other"]);
    assert_eq!(rows[0].depth, 0);
    assert_eq!(rows[1].depth, 1);
    assert_eq!(rows[2].depth, 2);
    assert!(rows[1].selected, "the selected node is marked");
    assert!(!rows[0].selected);
    assert!(!rows[1].visible, "visibility is carried through");
    assert_eq!(rows[1].parent, Some(root));

    // A filter matching a descendant reveals the whole parent chain.
    let rows = hierarchy::hierarchy_rows(&scene, "grand", None);
    let names: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, vec!["Root", "Child", "Grandchild"]);

    // A filter matching nothing returns no rows.
    assert_eq!(
        hierarchy::hierarchy_rows(&scene, "zzz", None),
        [] as [editor::hierarchy::HierarchyRow; 0]
    );

    // matches is case-insensitive and empty matches everything.
    assert!(hierarchy::matches("Root", ""));
    assert!(hierarchy::matches("Root", "root"));
    assert!(hierarchy::matches("Root", "OO"));
    assert!(!hierarchy::matches("Root", "xyz"));
}

#[test]
fn hierarchy_label_falls_back_to_the_entity_index() {
    let mut scene = SceneGraph::new();
    let named = scene.spawn("Named");
    assert_eq!(hierarchy::label(&scene, named), "Named");
    let unnamed = scene.spawn("");
    assert_eq!(
        hierarchy::label(&scene, unnamed),
        format!("Node #{}", unnamed.index)
    );
}

// ---------------------------------------------------------------------------
// profiler_model: the bounded timeline, its aggregates and frame times.
// ---------------------------------------------------------------------------

#[test]
fn profiler_history_caps_frames_and_aggregates_cpu_and_gpu() {
    use profiler_model::{FrameRecord, ProfilerHistory, Scope};

    let mut history = ProfilerHistory::new(3);
    assert_eq!(history.cap, 3);
    assert_eq!(history.len(), 0);
    assert_eq!(
        history.peak_frame_ms(),
        0.0,
        "an empty history peaks at zero"
    );

    for frame in 0..5 {
        let mut record = FrameRecord::new(frame, 8.0 + frame as f32);
        record.cpu.push(Scope {
            name: "scene".into(),
            ms: 2.0,
            gpu: false,
        });
        if frame % 2 == 0 {
            record.gpu.push(Scope {
                name: "shadow".into(),
                ms: 4.0,
                gpu: true,
            });
        }
        history.push(record);
    }
    // The timeline holds at most its cap, dropping the oldest frames.
    assert_eq!(history.len(), 3);
    assert_eq!(history.frames[0].frame, 2);

    // samples chains CPU then GPU.
    let samples: Vec<&str> = history.frames[0]
        .samples()
        .map(|s| s.name.as_str())
        .collect();
    assert!(samples.contains(&"scene"));

    // stats reports CPU and GPU of the same name separately, sorted by average.
    let stats = history.stats();
    let scene = stats.iter().find(|s| s.name == "scene" && !s.gpu).unwrap();
    assert_eq!(scene.count, 3);
    assert!((scene.average_ms - 2.0).abs() < 1e-4);
    let shadow = stats.iter().find(|s| s.name == "shadow" && s.gpu).unwrap();
    assert!(shadow.count > 0);
    assert!((shadow.average_ms - 4.0).abs() < 1e-4);
    // Sorted by average descending: shadow (4.0) before scene (2.0).
    assert!(stats[0].average_ms >= stats[1].average_ms);

    // frame_times returns the last N; asking for more than held returns all.
    let times = history.frame_times(2);
    assert_eq!(times.len(), 2);
    assert_eq!(history.frame_times(100).len(), history.len());
    assert!((history.peak_frame_ms() - 12.0).abs() < 1e-4);
}

#[test]
fn profiler_history_new_clamps_the_cap_and_sorts_survives_nan() {
    use profiler_model::{FrameRecord, ProfilerHistory, Scope};

    // A zero cap is clamped to one frame.
    let history = ProfilerHistory::new(0);
    assert_eq!(history.cap, 1);

    // A NaN sample makes average_ms NaN, exercising the sort's unordered arm.
    let mut history = ProfilerHistory::new(4);
    let mut a = FrameRecord::new(0, 1.0);
    a.cpu.push(Scope {
        name: "nan".into(),
        ms: f32::NAN,
        gpu: false,
    });
    let mut b = FrameRecord::new(1, 1.0);
    b.cpu.push(Scope {
        name: "fine".into(),
        ms: 5.0,
        gpu: false,
    });
    history.push(a);
    history.push(b);
    let stats = history.stats();
    assert_eq!(stats.len(), 2);
    // The finite scope is ordered before the NaN one without panicking.
    assert!(stats.iter().any(|s| s.name == "fine"));
    assert!(stats.iter().any(|s| s.name == "nan"));
}

// ---------------------------------------------------------------------------
// content: the asset browser model and the import paths.
// ---------------------------------------------------------------------------

#[test]
fn content_rows_list_every_asset_kind_and_filter() {
    use rusty::asset::server::AssetServer;
    use rusty::audio::Clip;

    let mut assets = AssetServer::new();
    assets.add_procedural_texture("rust", rusty::asset::texture::TexId::Rust, 32);
    assets.add_mesh("cube", vec![], vec![], vec![], vec![]);
    assets.add_clip(
        "blaster",
        Clip {
            name: "blaster",
            samples: vec![],
            seconds: 0.0,
        },
    );

    let rows = content::content_rows(&assets, "");
    let names: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
    assert!(names.contains(&"rust"));
    assert!(names.contains(&"blaster"));
    assert!(rows.iter().any(|r| r.kind == content::AssetKind::Mesh));
    assert_eq!(
        rows.iter()
            .filter(|r| r.kind == content::AssetKind::Texture)
            .count(),
        1
    );

    // The search box filters case-insensitively.
    assert_eq!(content::content_rows(&assets, "RUST").len(), 1);
    assert_eq!(
        content::content_rows(&assets, "zzz"),
        [] as [editor::content::AssetRow; 0]
    );

    // matches is case-insensitive and empty matches everything.
    assert!(content::matches("Anything", ""));
    assert!(content::matches("Rust", "RUS"));
    assert!(!content::matches("Rust", "xyz"));

    // AssetKind labels.
    assert_eq!(content::AssetKind::Texture.label(), "texture");
    assert_eq!(content::AssetKind::Mesh.label(), "mesh");
    assert_eq!(content::AssetKind::Clip.label(), "clip");

    // A mesh row is keyed by its handle index; a clip by its own name.
    let mesh_row = rows
        .iter()
        .find(|r| r.kind == content::AssetKind::Mesh)
        .unwrap();
    assert!(mesh_row.name.starts_with("mesh_"));
    let clip_row = rows
        .iter()
        .find(|r| r.kind == content::AssetKind::Clip)
        .unwrap();
    assert_eq!(clip_row.name, "blaster");
}

#[test]
fn content_import_png_and_gltf_succeed_and_report_errors() {
    use rusty::asset::server::AssetServer;

    let dir = std::env::temp_dir().join("editor_content_import");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // A real PNG on disk imports as a texture.
    let png_path = dir.join("pixel.png");
    let pixels = vec![255u8; 4 * 2 * 2];
    image::save_buffer(&png_path, &pixels, 2, 2, image::ExtendedColorType::Rgba8).unwrap();
    let mut assets = AssetServer::new();
    let handle = content::import_png(&mut assets, png_path.to_str().unwrap()).expect("png imports");
    assert_ne!(assets.name_of(handle), "");

    // A missing PNG reports an error.
    assert!(content::import_png(&mut assets, dir.join("missing.png").to_str().unwrap()).is_err());

    // A glTF produced by the exporter imports back as a scene node.
    let mut scene = SceneGraph::new();
    let mut world = World::new();
    let node = scene.spawn("exported");
    let gltf_path = dir.join("node.gltf");
    std::fs::write(&gltf_path, gltf_export::export_gltf(&scene, node)).unwrap();
    let imported = content::import_gltf(
        &mut assets,
        &mut scene,
        &mut world,
        gltf_path.to_str().unwrap(),
    )
    .expect("gltf imports");
    assert!(scene.contains(imported));

    // A missing glTF reports an error.
    assert!(
        content::import_gltf(
            &mut assets,
            &mut scene,
            &mut world,
            dir.join("missing.gltf").to_str().unwrap()
        )
        .is_err()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// screenshot: the BMP writer's success and error paths.
// ---------------------------------------------------------------------------

#[test]
fn write_bmp_reports_short_buffers_and_unwritable_paths() {
    let dir = std::env::temp_dir().join("editor_screenshot_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // A buffer shorter than width * height * 4 is rejected.
    let err = screenshot::write_bmp(dir.join("small.bmp").to_str().unwrap(), 4, 4, &[0u8; 8])
        .unwrap_err();
    assert!(err.contains("expected at least"), "{err}");

    // A path whose parent is a regular file cannot be created.
    let blocker = dir.join("blocker");
    std::fs::write(&blocker, b"x").unwrap();
    let err = screenshot::write_bmp(
        blocker.join("nested.bmp").to_str().unwrap(),
        1,
        1,
        &[0u8; 4],
    )
    .unwrap_err();
    assert!(err.contains("could not create screenshot"), "{err}");

    // A bare relative filename has an empty parent, skipping create_dir_all.
    let bare_rel = "editor_bare_relative.bmp";
    let _ = std::fs::remove_file(bare_rel);
    screenshot::write_bmp(bare_rel, 2, 2, &[1u8; 16]).expect("bare relative writes");
    assert!(std::path::Path::new(bare_rel).exists());
    let _ = std::fs::remove_file(bare_rel);

    // A path whose parent is None (the root) skips create_dir_all entirely.
    assert!(screenshot::write_bmp("/", 1, 1, &[0u8; 4]).is_err());

    // The write-error arm needs a target that opens but rejects the write.
    // `/dev/full` is that device on Linux and reports ENOSPC, so the arm is
    // asserted wherever it exists. `/dev/urandom` is not: it accepts every byte
    // written to it, and whether opening it for writing succeeds depends on the
    // platform, which is why this test used to pass on macOS and fail on the
    // Linux runner.
    #[cfg(unix)]
    if std::path::Path::new("/dev/full").exists() {
        let err = screenshot::write_bmp("/dev/full", 1, 1, &[3u8; 4]).unwrap_err();
        assert!(err.contains("could not write"), "{err}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// watcher: the filesystem watch, change detection and reload signal.
// ---------------------------------------------------------------------------

/// Poll `watcher` until it reports a change, waiting up to `tries` * 100 ms for
/// the asynchronous filesystem event to arrive.
fn wait_for_change(watcher: &mut watcher::ContentWatcher, tries: u32) -> bool {
    for _ in 0..tries {
        if watcher.poll() {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    watcher.poll()
}

/// `poll_settled` reports a burst of changes once, after the quiet period, and
/// stays silent until the next change arrives.
#[test]
fn poll_settled_reports_a_burst_once_after_the_quiet_period() {
    let dir = std::env::temp_dir().join("editor_watcher_settled_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut watcher = watcher::ContentWatcher::new();
    watcher.watch(dir.to_str().unwrap()).expect("watch starts");

    // Nothing has changed: nothing settles.
    assert!(!watcher.poll_settled(0.0));

    // A change with a zero quiet period settles immediately — and only once.
    //
    // The backend registers asynchronously: a write that lands before the
    // watch is live is lost. Rewrite until something reports.
    let file = dir.join("a.txt");
    let mut reported = false;
    for attempt in 0..3u32 {
        std::fs::write(&file, format!("one {attempt}")).unwrap();
        if wait_for_change(&mut watcher, 30) {
            reported = true;
            break;
        }
    }
    assert!(reported, "the create arrived");
    assert!(watcher.poll_settled(0.0), "settles immediately");
    assert!(!watcher.poll_settled(0.0), "and only once per burst");

    // With a real quiet period, the report waits for the file system to go
    // quiet, then fires — and not again until the next change.
    std::fs::write(&file, b"two").unwrap();
    for _ in 0..30 {
        if watcher.poll() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert!(
        !watcher.poll_settled(0.3),
        "still inside the quiet period, no report"
    );
    std::thread::sleep(std::time::Duration::from_millis(350));
    assert!(watcher.poll_settled(0.3), "quiet elapsed, reports once");
    assert!(
        !watcher.poll_settled(0.3),
        "no second report for the same burst"
    );

    watcher.unwatch();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn content_watcher_tracks_create_modify_remove_and_unwatches() {
    let dir = std::env::temp_dir().join("editor_watcher_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // A fresh watcher watches nothing and reports no change.
    let mut watcher = watcher::ContentWatcher::new();
    assert_eq!(watcher.root(), None);
    assert!(!watcher.poll(), "no receiver means no change");
    assert_eq!(watcher.since_last_change(), None);
    assert_eq!(watcher::ContentWatcher::default().root(), None);

    // Watching a real directory succeeds and records the root.
    watcher.watch(dir.to_str().unwrap()).expect("watch starts");
    assert_eq!(watcher.root(), Some(std::path::Path::new(&dir)));

    // Creating a file is a change.
    let file = dir.join("asset.txt");
    std::fs::write(&file, b"one").unwrap();
    assert!(wait_for_change(&mut watcher, 30), "a create is a change");
    assert!(watcher.since_last_change().is_some());

    // Modifying a file is a change.
    std::fs::write(&file, b"two").unwrap();
    assert!(wait_for_change(&mut watcher, 30), "a modify is a change");

    // Drain any residual events before the rename so the rename event is isolated.
    std::thread::sleep(std::time::Duration::from_millis(200));
    watcher.poll();

    // Renaming a file is not a create/modify/remove, exercising poll's
    // non-change Ok(_) arm. Poll repeatedly to drain the rename event whatever
    // kind the backend reports it as.
    let renamed = dir.join("renamed.txt");
    std::fs::rename(&file, &renamed).unwrap();
    for _ in 0..6 {
        std::thread::sleep(std::time::Duration::from_millis(100));
        watcher.poll();
    }

    // Removing a file is a change.
    std::fs::remove_file(&renamed).unwrap();
    assert!(wait_for_change(&mut watcher, 30), "a remove is a change");

    // A metadata-only change and a directory rename may surface as events that
    // are not create/modify/remove, exercising poll's Ok(_) arm.
    std::fs::write(&renamed, b"three").unwrap();
    wait_for_change(&mut watcher, 30);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&renamed).unwrap().permissions();
        perms.set_mode(0o600);
        std::fs::set_permissions(&renamed, perms).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(200));
        watcher.poll();
    }
    let subdir = dir.join("sub");
    std::fs::create_dir(&subdir).unwrap();
    wait_for_change(&mut watcher, 30);
    std::fs::rename(&subdir, dir.join("sub2")).unwrap();
    for _ in 0..4 {
        std::thread::sleep(std::time::Duration::from_millis(100));
        watcher.poll();
    }

    // Unwatches clears the root and stops reporting.
    watcher.unwatch();
    assert_eq!(watcher.root(), None);
    assert!(!watcher.poll());

    // Watching a path that cannot be watched reports an error.
    let mut bad = watcher::ContentWatcher::new();
    let missing = std::env::temp_dir()
        .join("editor_watcher_missing_root_xyz")
        .join("deep");
    let _ = std::fs::remove_dir_all(missing.parent().unwrap());
    assert!(bad.watch(missing.to_str().unwrap()).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// gltf_export: the exporter's node-kind branches and name fallback.
// ---------------------------------------------------------------------------

#[test]
fn export_gltf_covers_mesh_handles_and_the_empty_name_fallback() {
    let mut scene = SceneGraph::new();

    // A node with no MeshHandle exports the unit-cube geometry.
    let plain = scene.spawn("plain");
    let json = gltf_export::export_gltf(&scene, plain);
    assert!(json.contains("\"name\": \"plain\""));
    assert!(
        json.contains("\"byteLength\": 720"),
        "the unit cube buffer is 720 bytes"
    );

    // A node with a MeshHandle drives parse_mesh_handle and the scene mesh lookup.
    let meshed = scene.spawn("meshed");
    scene.set_component(meshed, "MeshHandle", "(mesh: 2, material: 1)");
    let json = gltf_export::export_gltf(&scene, meshed);
    assert!(json.contains("\"name\": \"meshed\""));
    // The scene still falls back to the unit cube because no geometry is registered.
    assert!(json.contains("\"byteLength\": 720"));

    // An empty node name falls back to "node".
    let unnamed = scene.spawn("");
    let json = gltf_export::export_gltf(&scene, unnamed);
    assert!(json.contains("\"name\": \"node\""));

    // A MeshHandle whose mesh field is missing drives parse_u32_field's
    // find-None arm; the exporter still falls back to the unit cube.
    let no_mesh = scene.spawn("no_mesh");
    scene.set_component(no_mesh, "MeshHandle", "(material: 1)");
    assert!(gltf_export::export_gltf(&scene, no_mesh).contains("\"byteLength\": 720"));

    // A MeshHandle with a mesh key but no colon drives the colon-None arm.
    let no_colon = scene.spawn("no_colon");
    scene.set_component(no_colon, "MeshHandle", "(mesh)");
    assert!(gltf_export::export_gltf(&scene, no_colon).contains("\"byteLength\": 720"));
}

// ---------------------------------------------------------------------------
// viewport: the orbit camera, projection, gizmo picking and scene-view build.
// ---------------------------------------------------------------------------

/// A small offscreen engine for the viewport scene-view tests. Construction is
/// serialised: see the lock at the top of this file.
fn engine_for_viewport() -> Engine {
    let _gpu = gpu_lock();
    Engine::new(None, None, 64, 64, 1.0 / 60.0, 1)
}

#[test]
fn orbit_camera_orbits_pans_zooms_and_flies() {
    let mut cam = viewport::OrbitCamera::default();
    let start_target = cam.target;
    let start_dist = cam.distance;

    // dir, eye and right are consistent unit vectors.
    assert!((cam.dir().length() - 1.0).abs() < 1e-4);
    assert!((cam.right().length() - 1.0).abs() < 1e-4);
    let eye = cam.eye();
    assert!((eye - (cam.target - cam.dir() * cam.distance)).length() < 1e-4);

    // orbit changes yaw and clamps pitch at the poles.
    cam.orbit(0.3, 0.2);
    assert!(cam.yaw.abs() > 0.0);
    cam.orbit(0.0, 10.0);
    assert!(cam.pitch <= 1.5);
    cam.orbit(0.0, -10.0);
    assert!(cam.pitch >= -1.5);

    // pan moves the target along the camera basis.
    cam.pan(1.0, 1.0);
    assert!((cam.target - start_target).length() > 0.0);

    // zoom scales the distance and clamps to a sane range.
    cam.zoom(2.0);
    assert!(cam.distance > start_dist);
    cam.zoom(0.0001);
    assert!(cam.distance >= 0.1);
    cam.zoom(1.0e9);
    assert!(cam.distance <= 5000.0);

    // fly moves the target along the camera basis.
    let before = cam.target;
    cam.fly(1.0, 0.0, 0.0);
    assert!((cam.target - before).length() > 0.0);

    // to_engine_camera produces a camera with the given aspect.
    let engine_cam = cam.to_engine_camera(1.5);
    let _ = engine_cam.view_proj();
}

#[test]
fn project_returns_none_behind_the_eye_and_picks_gizmo_axes() {
    let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
    let cam = viewport::OrbitCamera::default();
    let view_proj = cam
        .to_engine_camera(rect.width() / rect.height())
        .view_proj();

    // A point at the origin projects to the centre of the screen.
    let centre = viewport::project(Vec3::ZERO, &view_proj, rect).expect("centre projects");
    assert!(centre.x > 0.0 && centre.x < rect.width());

    // A point well behind the eye does not project.
    let behind = cam.eye() - cam.dir() * 100.0;
    assert!(viewport::project(behind, &view_proj, rect).is_none());

    // Picking near an arm's tip selects that axis.
    let x_tip = viewport::project(Vec3::X * viewport::GIZMO_LENGTH, &view_proj, rect)
        .expect("tip projects");
    let axis = viewport::pick_gizmo_axis(x_tip, centre, &view_proj, rect, 24.0);
    assert_eq!(axis, Some(gizmo::GizmoAxis::X));

    // A cursor far from every arm picks nothing.
    let far = egui::pos2(rect.width() - 1.0, rect.height() - 1.0);
    assert!(viewport::pick_gizmo_axis(far, centre, &view_proj, rect, 2.0).is_none());

    // A degenerate segment (centre equal to the tip) exercises the zero-length
    // arm of point_segment_distance.
    let degenerate = viewport::pick_gizmo_axis(x_tip, x_tip, &view_proj, rect, 24.0);
    assert_eq!(degenerate, Some(gizmo::GizmoAxis::X));

    // A camera positioned so every gizmo tip is behind the eye makes project
    // return None for each tip, exercising pick_gizmo_axis's continue arm.
    let behind = viewport::OrbitCamera {
        target: Vec3::new(6.0, 0.0, 0.0),
        yaw: 0.0,
        pitch: 0.0,
        distance: 1.0,
        ..viewport::OrbitCamera::default()
    };
    let behind_vp = behind.to_engine_camera(1.0).view_proj();
    assert!(viewport::pick_gizmo_axis(centre, centre, &behind_vp, rect, 1000.0).is_none());
}

#[test]
fn screen_drag_to_world_scales_with_distance_and_fov() {
    let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
    let cam = viewport::OrbitCamera::default();
    let right = cam.right();
    let up = right.cross(cam.dir()).normalized();
    let world = viewport::screen_drag_to_world(
        egui::vec2(10.0, 0.0),
        rect,
        cam.distance,
        right,
        up,
        cam.fov_y,
    );
    assert!(world.length() > 0.0);
    assert!(
        world.dot(right) > 0.0,
        "dragging right moves along the camera right vector"
    );
    // A zero-height rect is clamped, not divided by zero.
    let flat = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 0.0));
    let world = viewport::screen_drag_to_world(
        egui::vec2(0.0, 10.0),
        flat,
        cam.distance,
        right,
        up,
        cam.fov_y,
    );
    assert!(world.length().is_finite());
}

/// The rejection branches: a reparent onto a descendant, a detach of a root,
/// and a no-op move all change nothing and record no command.
#[test]
fn reparent_refusals_record_nothing() {
    let (mut scene, mut world, mut stack) = scene_world();
    let root = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Root", None);
    let child = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Child", Some(root));
    let grand = scene_ops::add_node(&mut scene, &mut world, &mut stack, "Grand", Some(child));
    stack.clear();
    // root under its own descendant: a cycle, refused.
    assert!(!scene_ops::reparent_node(
        &mut scene,
        &mut world,
        &mut stack,
        root,
        Some(grand)
    ));
    // A root detached to root: nothing to detach, refused.
    assert!(!scene_ops::reparent_node(
        &mut scene, &mut world, &mut stack, root, None
    ));
    // The parent it already has: refused.
    assert!(!scene_ops::reparent_node(
        &mut scene,
        &mut world,
        &mut stack,
        child,
        Some(root)
    ));
    assert_eq!(stack.len(), 0, "no command for a refused reparent");
    // The legal detach still works and records.
    assert!(scene_ops::reparent_node(
        &mut scene, &mut world, &mut stack, child, None
    ));
    assert_eq!(stack.len(), 1);
}

/// record_move/record_rotate/record_scale skip equal values and record
/// changed ones — the coalesced drag entries hinge on this.
#[test]
fn record_transform_commands_skip_unchanged_values() {
    let (mut scene, mut world, mut stack) = scene_world();
    let n = scene_ops::add_node(&mut scene, &mut world, &mut stack, "n", None);
    stack.clear();
    scene_ops::record_move(&mut stack, n, Vec3::ONE, Vec3::ONE);
    scene_ops::record_rotate(&mut stack, n, [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
    scene_ops::record_scale(&mut stack, n, Vec3::ONE, Vec3::ONE);
    assert_eq!(stack.len(), 0, "equal values record nothing");
    scene_ops::record_move(&mut stack, n, Vec3::ONE, Vec3::X);
    scene_ops::record_rotate(
        &mut stack,
        n,
        [0.0, 0.0, 0.0, 1.0],
        [
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
        ],
    );
    scene_ops::record_scale(&mut stack, n, Vec3::ONE, Vec3::new(2.0, 1.0, 1.0));
    assert_eq!(stack.len(), 3, "changed values record");
}

#[test]
fn apply_gizmo_drag_writes_back_for_every_mode() {
    let (mut scene, mut world, mut stack) = scene_world();
    let node = scene_ops::add_node(&mut scene, &mut world, &mut stack, "n", None);
    scene_ops::set_position(
        &mut scene,
        &mut world,
        &mut stack,
        node,
        Vec3::new(1.0, 1.0, 1.0),
    );
    scene_ops::set_scale(&mut scene, &mut world, &mut stack, node, Vec3::ONE);

    let drag = |mode| gizmo::GizmoDrag {
        axis: gizmo::GizmoAxis::X,
        mode,
        entity: node,
        start_position: Vec3::new(1.0, 1.0, 1.0),
        start_rotation: [0.0, 0.0, 0.0, 1.0],
        start_scale: Vec3::ONE,
    };

    // Translate moves the node along the axis.
    viewport::apply_gizmo_drag(
        &mut scene,
        &drag(gizmo::GizmoMode::Translate),
        Vec3::new(2.0, 0.0, 0.0),
        0.0,
        1.0,
    );
    assert!((scene.position(node).x - 3.0).abs() < 1e-4);

    // Rotate changes the node's rotation.
    viewport::apply_gizmo_drag(
        &mut scene,
        &drag(gizmo::GizmoMode::Rotate),
        Vec3::ZERO,
        1.0,
        1.0,
    );
    assert_ne!(scene.rotation(node), [0.0, 0.0, 0.0, 1.0]);

    // Scale changes the node's scale along the axis.
    viewport::apply_gizmo_drag(
        &mut scene,
        &drag(gizmo::GizmoMode::Scale),
        Vec3::ZERO,
        0.0,
        2.0,
    );
    assert!((scene.scale(node).x - 2.0).abs() < 1e-4);
}

#[test]
fn build_scene_view_covers_grid_visibility_lights_and_selection() {
    let mut engine = engine_for_viewport();
    let mut vp = viewport::Viewport::default();

    // An empty scene with the grid on draws just the grid.
    let view = vp.build_scene_view(&mut engine, None);
    assert_eq!(view.draws.len(), 1, "only the grid");
    assert_eq!(view.lights, [] as [rusty::render::PointLightGpu; 0]);

    // Turning the grid off removes that draw.
    vp.show_grid = false;
    let view = vp.build_scene_view(&mut engine, None);
    assert_eq!(view.draws.len(), 0);

    // A visible node adds a cube draw; an invisible node is skipped.
    let visible = engine.scene.spawn("vis");
    engine.scene.set_visible(visible, true);
    let hidden = engine.scene.spawn("hid");
    engine.scene.set_visible(hidden, false);
    let view = vp.build_scene_view(&mut engine, None);
    assert_eq!(view.draws.len(), 1, "only the visible node");

    // A Light component contributes a point light.
    engine.scene.set_component(
        visible,
        "Light",
        "(kind: Point, color: (1, 0.5, 0.25), intensity: 3, radius: 8)",
    );
    let view = vp.build_scene_view(&mut engine, None);
    assert_eq!(view.lights.len(), 1);
    assert!((view.lights[0].radius - 8.0).abs() < 1e-4);

    // Malformed Light RONs are skipped without panicking, covering the parser's
    // failure arms.
    engine
        .scene
        .set_component(visible, "Light", "(kind: Point, intensity: 3, radius: 8)");
    assert_eq!(
        vp.build_scene_view(&mut engine, None).lights,
        [] as [rusty::render::PointLightGpu; 0]
    );
    engine.scene.set_component(
        visible,
        "Light",
        "(kind: Point, color: (1, 0.5, 0.25), radius: 8)",
    );
    assert_eq!(
        vp.build_scene_view(&mut engine, None).lights,
        [] as [rusty::render::PointLightGpu; 0]
    );
    engine.scene.set_component(
        visible,
        "Light",
        "(kind: Point, color: (1, 0.5, 0.25), intensity: abc, radius: 8)",
    );
    assert_eq!(
        vp.build_scene_view(&mut engine, None).lights,
        [] as [rusty::render::PointLightGpu; 0]
    );
    engine.scene.set_component(
        visible,
        "Light",
        "(kind: Point, color: (1, 0.5), intensity: 3, radius: 8)",
    );
    assert_eq!(
        vp.build_scene_view(&mut engine, None).lights,
        [] as [rusty::render::PointLightGpu; 0]
    );
    // radius missing drives parse_f32_field's find-None arm.
    engine.scene.set_component(
        visible,
        "Light",
        "(kind: Point, color: (1, 0.5, 0.25), intensity: 3)",
    );
    assert_eq!(
        vp.build_scene_view(&mut engine, None).lights,
        [] as [rusty::render::PointLightGpu; 0]
    );
    // radius present but with no colon drives the colon-None arm.
    engine.scene.set_component(
        visible,
        "Light",
        "(kind: Point, color: (1, 0.5, 0.25), intensity: 3, radius)",
    );
    assert_eq!(
        vp.build_scene_view(&mut engine, None).lights,
        [] as [rusty::render::PointLightGpu; 0]
    );
    // color without a paren drives parse_vec3_field's open-None arm.
    engine.scene.set_component(
        visible,
        "Light",
        "(kind: Point, color: 5, intensity: 3, radius: 8)",
    );
    assert_eq!(
        vp.build_scene_view(&mut engine, None).lights,
        [] as [rusty::render::PointLightGpu; 0]
    );
    // color with an open paren but no close drives the close-None arm.
    engine
        .scene
        .set_component(visible, "Light", "(kind: Point, color: (1, 0.5, 0.25");
    assert_eq!(
        vp.build_scene_view(&mut engine, None).lights,
        [] as [rusty::render::PointLightGpu; 0]
    );
    // color with a non-numeric x drives the x parse-fail arm.
    engine.scene.set_component(
        visible,
        "Light",
        "(kind: Point, color: (x, 0.5, 0.25), intensity: 3, radius: 8)",
    );
    assert_eq!(
        vp.build_scene_view(&mut engine, None).lights,
        [] as [rusty::render::PointLightGpu; 0]
    );
    // color with only one component drives the y None arm.
    engine.scene.set_component(
        visible,
        "Light",
        "(kind: Point, color: (1), intensity: 3, radius: 8)",
    );
    assert_eq!(
        vp.build_scene_view(&mut engine, None).lights,
        [] as [rusty::render::PointLightGpu; 0]
    );
    // color with a non-numeric y drives the y parse-fail arm.
    engine.scene.set_component(
        visible,
        "Light",
        "(kind: Point, color: (1, y), intensity: 3, radius: 8)",
    );
    assert_eq!(
        vp.build_scene_view(&mut engine, None).lights,
        [] as [rusty::render::PointLightGpu; 0]
    );
    // color with a non-numeric z drives the z parse-fail arm.
    engine.scene.set_component(
        visible,
        "Light",
        "(kind: Point, color: (1, 0.5, z), intensity: 3, radius: 8)",
    );
    assert_eq!(
        vp.build_scene_view(&mut engine, None).lights,
        [] as [rusty::render::PointLightGpu; 0]
    );
    engine.scene.set_component(
        visible,
        "Light",
        "(kind: Point, color: (1, 0.5, 0.25), intensity: 3, radius: 8)",
    );

    // Selection with the wireframe and gizmos on draws the highlight and gizmo.
    vp.show_grid = true;
    vp.show_wireframe = true;
    vp.show_gizmos = true;
    let view = vp.build_scene_view(&mut engine, Some(visible));
    // grid + visible cube + wireframe + 3 gizmo axis draws.
    assert_eq!(view.draws.len(), 6);

    // Turning the wireframe and gizmos off leaves grid + cube.
    vp.show_wireframe = false;
    vp.show_gizmos = false;
    let view = vp.build_scene_view(&mut engine, Some(visible));
    assert_eq!(view.draws.len(), 2);

    // Each gizmo mode selects a different mesh but still draws three axis tints.
    vp.show_gizmos = true;
    vp.mode = gizmo::GizmoMode::Rotate;
    let rotate = vp.build_scene_view(&mut engine, Some(visible));
    vp.mode = gizmo::GizmoMode::Scale;
    let scale = vp.build_scene_view(&mut engine, Some(visible));
    assert_eq!(rotate.draws.len(), scale.draws.len());

    // A selection that is not in the scene is ignored.
    let ghost = Entity::NULL;
    let view = vp.build_scene_view(&mut engine, Some(ghost));
    assert_eq!(view.draws.len(), 2, "grid + cube only");
}

// ---------------------------------------------------------------------------
// inspector: row kinds, live values, property accessors and add-default.
// ---------------------------------------------------------------------------

#[test]
fn row_kind_maps_every_descriptor_kind() {
    use rusty::reflect::{PropertyDesc, TypeKind};
    // Bool -> checkbox, enum -> combo, string -> text edit.
    assert_eq!(
        inspector::row_kind(&PropertyDesc::new("b", TypeKind::Bool)),
        inspector::RowKind::Checkbox
    );
    assert_eq!(
        inspector::row_kind(&PropertyDesc::new("e", TypeKind::Enum).variants(&["A", "B"])),
        inspector::RowKind::Combo
    );
    assert_eq!(
        inspector::row_kind(&PropertyDesc::new("s", TypeKind::String)),
        inspector::RowKind::TextEdit
    );
    // A bounded stepped numeric is a slider.
    assert_eq!(
        inspector::row_kind(
            &PropertyDesc::new("h", TypeKind::F32)
                .range(0.0, 100.0)
                .step(0.5)
        ),
        inspector::RowKind::Slider
    );
    // An unbounded numeric is a drag.
    assert_eq!(
        inspector::row_kind(&PropertyDesc::new("v", TypeKind::F32)),
        inspector::RowKind::Drag
    );
    // A non-numeric, non-bool/enum/string kind is a drag.
    assert_eq!(
        inspector::row_kind(&PropertyDesc::new("c", TypeKind::Color)),
        inspector::RowKind::Drag
    );
    assert_eq!(
        inspector::row_kind(&PropertyDesc::new("o", TypeKind::Other)),
        inspector::RowKind::Drag
    );
}

#[test]
fn build_rows_skips_hidden_properties() {
    use rusty::reflect::{ComponentDesc, PropertyDesc, TypeKind};
    let desc = ComponentDesc {
        name: "Test",
        type_id: std::any::TypeId::of::<u8>(),
        properties: vec![
            PropertyDesc::new("a", TypeKind::F32),
            PropertyDesc::new("secret", TypeKind::F32).hidden(),
            PropertyDesc::new("b", TypeKind::Bool),
        ],
        is_node: false,
    };
    let rows = inspector::build_rows("Test", &desc);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].name, "a");
    assert_eq!(rows[1].name, "b");
    assert_eq!(rows[0].index, 0);
    assert_eq!(rows[1].index, 2, "the index is the declaration position");
}

#[test]
fn inspector_live_values_and_property_accessors() {
    let mut scene = SceneGraph::new();
    let registry = builtin_registry();
    let node = scene.spawn("n");

    // An unregistered component has no live value.
    assert!(inspector::live_value(&scene, &registry, node, "NoSuch").is_none());
    // A registered component that is not attached has no live value.
    assert!(inspector::live_value(&scene, &registry, node, "MeshHandle").is_none());
    // A malformed RON fails to parse, so there is no live value.
    scene.set_component(node, "MeshHandle", "not a mesh handle");
    assert!(inspector::live_value(&scene, &registry, node, "MeshHandle").is_none());

    // A valid component yields a live value and readable properties.
    scene.set_component(node, "MeshHandle", "(mesh: 4, material: 1)");
    let live = inspector::live_value(&scene, &registry, node, "MeshHandle").expect("live value");
    assert_eq!(live.get_float(0), 4.0);
    assert_eq!(
        inspector::get_float_prop(&scene, &registry, node, "MeshHandle", 0),
        4.0
    );
    assert_eq!(
        inspector::get_string_prop(&scene, &registry, node, "MeshHandle", 0),
        "4"
    );

    // Missing components read back as defaults.
    assert_eq!(
        inspector::get_float_prop(&scene, &registry, node, "Light", 0),
        0.0
    );
    assert_eq!(
        inspector::get_string_prop(&scene, &registry, node, "Light", 0),
        ""
    );
    assert!(!inspector::get_bool_prop(
        &scene, &registry, node, "Light", 0
    ));

    // component_names lists the attached components in order.
    scene.set_component(
        node,
        "Light",
        "(kind: Point, color: (1, 1, 1), intensity: 1, radius: 1)",
    );
    let names = inspector::component_names(&scene, node);
    assert_eq!(names, vec!["MeshHandle".to_string(), "Light".to_string()]);
}

#[test]
fn inspector_property_writers_cover_success_and_failure() {
    let mut scene = SceneGraph::new();
    let mut world = World::new();
    let mut stack = CommandStack::new();
    let registry = builtin_registry();
    let node = scene.spawn("n");
    scene.set_component(node, "MeshHandle", "(mesh: 1, material: 0)");
    scene.set_component(
        node,
        "Camera",
        "(fov_y: 1.0, near: 0.1, far: 100.0, active: false)",
    );
    scene.set_component(node, "Name", "(value: \"old\")");

    // set_float_prop on a missing component fails.
    assert!(!inspector::set_float_prop(
        &mut scene, &mut world, &mut stack, &registry, node, "Light", 0, 5.0
    ));
    // set_float_prop on a present component lands.
    assert!(inspector::set_float_prop(
        &mut scene,
        &mut world,
        &mut stack,
        &registry,
        node,
        "MeshHandle",
        0,
        7.0
    ));
    assert_eq!(
        inspector::get_float_prop(&scene, &registry, node, "MeshHandle", 0),
        7.0
    );

    // set_bool_prop on the Camera's active flag, and on a missing component.
    assert!(inspector::set_bool_prop(
        &mut scene, &mut world, &mut stack, &registry, node, "Camera", 3, true
    ));
    assert!(inspector::get_bool_prop(
        &scene, &registry, node, "Camera", 3
    ));
    assert!(!inspector::set_bool_prop(
        &mut scene, &mut world, &mut stack, &registry, node, "Light", 0, true
    ));

    // set_string_prop on the Name's value, and on a missing component.
    assert!(inspector::set_string_prop(
        &mut scene, &mut world, &mut stack, &registry, node, "Name", 0, "new"
    ));
    assert_eq!(
        inspector::get_string_prop(&scene, &registry, node, "Name", 0),
        "new"
    );
    assert!(!inspector::set_string_prop(
        &mut scene, &mut world, &mut stack, &registry, node, "Light", 0, "x"
    ));
}

#[test]
fn inspector_add_default_attaches_a_component_through_the_app() {
    let mut app = offscreen_app();
    let node = scene_ops::add_node(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        "n",
        None,
    );
    assert!(inspector::add_default(&mut app, node, "MeshHandle"));
    assert!(app.engine.scene.component(node, "MeshHandle").is_some());
    // An unregistered component is rejected.
    assert!(!inspector::add_default(&mut app, node, "NoSuchComponent"));
}

// ---------------------------------------------------------------------------
// Dock tabs: every variant's title and sort key, and the layout builder
// ---------------------------------------------------------------------------

#[test]
fn every_tab_has_a_title_and_a_distinct_sort_key() {
    let all = tab::all_tabs();
    assert_eq!(all.len(), 7, "seven panels");

    // Every variant maps to a non-empty, distinct title.
    let mut titles: Vec<&str> = Vec::new();
    for t in all.iter() {
        let title = t.title();
        assert!(!title.is_empty(), "{t:?} has an empty title");
        assert!(!titles.contains(&title), "{t:?} reuses the title {title:?}");
        titles.push(title);
    }
    assert_eq!(
        titles,
        vec![
            "Hierarchy",
            "Viewport",
            "Inspector",
            "Content",
            "Console",
            "Profiler",
            "Plugins"
        ]
    );

    // Every variant maps to a distinct sort key, and the keys run 0..7.
    let mut keys: Vec<u8> = all.iter().map(|t| t.order()).collect();
    keys.sort_unstable();
    assert_eq!(keys, (0..7).collect::<Vec<u8>>(), "sort keys are 0..7");
}

#[test]
fn the_seed_is_the_four_primary_panels_in_order() {
    use editor::app::tab::Tab;
    assert_eq!(
        tab::seed_tabs(),
        vec![Tab::Hierarchy, Tab::Viewport, Tab::Inspector, Tab::Content]
    );
}

#[test]
fn build_dock_state_lays_out_all_seven_panels_in_one_leaf_each() {
    use editor::app::tab::Tab;

    let dock = tab::build_dock_state();
    let mut present = tab::surface_tabs(&dock);
    present.sort_by_key(|t| t.order());
    assert_eq!(present, tab::all_tabs(), "all seven panels are docked");

    // No panel appears twice: the layout splits each one into its own leaf.
    let mut seen: Vec<Tab> = Vec::new();
    for t in tab::surface_tabs(&dock) {
        assert!(!seen.contains(&t), "{t:?} is docked twice");
        seen.push(t);
    }
    assert_eq!(seen.len(), 7);
}
