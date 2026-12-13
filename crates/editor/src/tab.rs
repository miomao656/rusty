//! The dock tabs and the layout of the editor's docking area.
//!
//! Every panel in the editor is a [`Tab`]. The main dock surface is seeded
//! with the four primary panels — [Tab::Hierarchy], [Tab::Viewport],
//! [Tab::Inspector] and [Tab::Content] — in that order, then split into the
//! two-row grid the spec draws: hierarchy / viewport / inspector on top,
//! content / console / profiler / plugins on the bottom. Every tab can be
//! dragged, closed and re-docked like any other `egui_dock` tab.

use egui_dock::{DockState, NodeIndex, Split, Tree};

/// One dockable panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tab {
    /// Scene node tree.
    Hierarchy,
    /// The engine's 3D viewport with gizmos.
    Viewport,
    /// Reflection-driven component inspector.
    Inspector,
    /// Asset browser.
    Content,
    /// Log console.
    Console,
    /// Profiler timeline.
    Profiler,
    /// The engine's live plugin registry, with versions.
    Plugins,
}

impl Tab {
    /// The window title shown on the tab.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Hierarchy => "Hierarchy",
            Self::Viewport => "Viewport",
            Self::Inspector => "Inspector",
            Self::Content => "Content",
            Self::Console => "Console",
            Self::Profiler => "Profiler",
            Self::Plugins => "Plugins",
        }
    }

    /// A stable sort key, used to assert a deterministic tab order in tests.
    #[must_use]
    pub const fn order(self) -> u8 {
        match self {
            Self::Hierarchy => 0,
            Self::Viewport => 1,
            Self::Inspector => 2,
            Self::Content => 3,
            Self::Console => 4,
            Self::Profiler => 5,
            Self::Plugins => 6,
        }
    }
}

/// The four tabs that seed the main dock area, in their expected order.
///
/// The bottom strip (Console, Profiler and Plugins) is split off from this
/// seed by [`build_dock_state`], so the main area starts with exactly these
/// four.
#[must_use]
pub fn seed_tabs() -> Vec<Tab> {
    vec![Tab::Hierarchy, Tab::Viewport, Tab::Inspector, Tab::Content]
}

/// Every panel tab, in layout order.
#[must_use]
pub fn all_tabs() -> Vec<Tab> {
    vec![
        Tab::Hierarchy,
        Tab::Viewport,
        Tab::Inspector,
        Tab::Content,
        Tab::Console,
        Tab::Profiler,
        Tab::Plugins,
    ]
}

/// Build the editor's dock state: the four seed tabs arranged into the
/// two-row grid, with Console, Profiler and Plugins split into the bottom
/// strip.
///
/// The dock is seeded with a single Hierarchy leaf and then split, so every
/// panel lands in its own leaf exactly once. The resulting layout is
/// ```text
/// ┌───────────┬──────────────────────┬───────────┐
/// │ Hierarchy │       Viewport       │ Inspector │
/// ├───────────┼──────────────────────┼───────────┤
/// │  Content  │  Console   │ Profiler │  Plugins  │
/// └───────────┴───────────┴──────────┴───────────┘
/// ```
#[must_use]
pub fn build_dock_state() -> DockState<Tab> {
    let mut dock = DockState::new(vec![Tab::Hierarchy]);
    layout(&mut dock);
    dock
}

/// Rearrange a freshly seeded dock state into the editor grid.
///
/// Each `split_tabs` call keeps the parent leaf's tabs and adds a new sibling
/// leaf, so the dock is seeded with a single tab and every other panel is
/// split out as its own leaf.
fn layout(dock: &mut DockState<Tab>) {
    let tree: &mut Tree<Tab> = dock.main_surface_mut();
    let root = NodeIndex::root();

    // root = [Hierarchy]. Split Viewport out to its right.
    let [_hier, view] = tree.split_tabs(root, Split::Right, 0.22, vec![Tab::Viewport]);
    // Split Inspector out to Viewport's right: Hierarchy | (Viewport | Inspector).
    let [_view, _inspector] = tree.split_tabs(view, Split::Right, 0.78, vec![Tab::Inspector]);

    // Split the whole top row from a bottom strip seeded with Content.
    let [_top, bottom] = tree.split_tabs(root, Split::Below, 0.72, vec![Tab::Content]);
    // bottom = [Content]. Split Console out to its right, then Profiler.
    let [_content, console] = tree.split_tabs(bottom, Split::Right, 0.34, vec![Tab::Console]);
    let [_console, profiler] = tree.split_tabs(console, Split::Right, 0.5, vec![Tab::Profiler]);
    // Split Plugins out to Profiler's right: the plugin registry gets a home
    // without moving the six existing panels.
    let [_profiler, _plugins] = tree.split_tabs(profiler, Split::Right, 0.5, vec![Tab::Plugins]);
}

/// Collect every tab in the main surface, in tree traversal order.
#[must_use]
pub fn surface_tabs(dock: &DockState<Tab>) -> Vec<Tab> {
    dock.main_surface().tabs().copied().collect()
}
