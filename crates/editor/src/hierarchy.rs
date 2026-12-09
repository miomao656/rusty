//! The hierarchy panel's data model.
//!
//! The tree of rows is built purely from the [`SceneGraph`] so it can be tested
//! without a GPU: roots are walked in slot order, children recursively, and the
//! search box filters by case-insensitive name substring. Selection, visibility
//! toggles and rename all round-trip through the scene.

use rusty::ecs::Entity;
use rusty::scene::SceneGraph;

use crate::undo::find_parent;

/// One visible row of the hierarchy tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HierarchyRow {
    /// The node this row represents.
    pub entity: Entity,
    /// Indentation depth, 0 for roots.
    pub depth: usize,
    /// The node's name.
    pub name: String,
    /// Whether the node is visible.
    pub visible: bool,
    /// Whether this row is the selected node.
    pub selected: bool,
    /// The node's parent, for the drag-to-reparent drop target.
    pub parent: Option<Entity>,
}

/// True when `name` matches the filter, which is case-insensitive and empty
/// matches everything.
#[must_use]
pub fn matches(name: &str, filter: &str) -> bool {
    filter.is_empty() || name.to_lowercase().contains(&filter.to_lowercase())
}

/// Build the visible hierarchy rows: every node whose name matches `filter`,
/// or whose any descendant matches, indented by depth.
///
/// A node is shown when it matches the filter itself or when any of its
/// descendants match, so searching for a child reveals its parent chain.
#[must_use]
pub fn hierarchy_rows(
    scene: &SceneGraph,
    filter: &str,
    selected: Option<Entity>,
) -> Vec<HierarchyRow> {
    let mut rows = Vec::new();
    let roots: Vec<Entity> = scene
        .nodes()
        .into_iter()
        .filter(|e| find_parent(scene, *e).is_none())
        .collect();
    for root in roots {
        walk(scene, root, 0, filter, selected, &mut rows);
    }
    rows
}

/// Recursively add `entity` and its matching descendants to `rows`.
fn walk(
    scene: &SceneGraph,
    entity: Entity,
    depth: usize,
    filter: &str,
    selected: Option<Entity>,
    rows: &mut Vec<HierarchyRow>,
) -> bool {
    let name = scene.name(entity);
    let self_match = matches(&name, filter);
    let mut child_rows = Vec::new();
    let mut any_child_match = false;
    for child in scene.children(entity) {
        let mut scratch = Vec::new();
        if walk(scene, child, depth + 1, filter, selected, &mut scratch) {
            any_child_match = true;
            child_rows.extend(scratch);
        }
    }
    if !self_match && !any_child_match {
        return false;
    }
    rows.push(HierarchyRow {
        entity,
        depth,
        name,
        visible: scene.visible(entity),
        selected: selected == Some(entity),
        parent: find_parent(scene, entity),
    });
    rows.extend(child_rows);
    true
}

/// The label the hierarchy draws for `entity`: its name, or a placeholder when
/// the name is empty.
#[must_use]
pub fn label(scene: &SceneGraph, entity: Entity) -> String {
    let name = scene.name(entity);
    if name.is_empty() {
        format!("Node #{}", entity.index)
    } else {
        name
    }
}
