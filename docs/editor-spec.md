# Lane spec — the editor (`crates/editor`)

You own the whole `crates/editor` crate: `Cargo.toml` (already written),
`src/main.rs` and whatever modules you add under `src/`.
Do not touch anything outside `crates/editor/`.

Read first: `crates/engine/src/lib.rs`, `crates/engine/src/engine.rs` (the API
you drive), `crates/engine/src/ecs/mod.rs`, `crates/engine/src/scene/mod.rs`,
`crates/engine/src/asset/mod.rs`, `crates/engine/src/render/mod.rs`,
`crates/engine/src/reflect.rs`, `crates/engine/src/input.rs`,
`crates/engine/src/jobs.rs` (the `Log` the console reads),
`crates/engine/src/render/overlay.rs`.

Dependencies are already declared: `engine`, `egui` 0.38, `egui_dock` 0.23,
`egui-wgpu` 0.38, `egui_extras` 0.38, `wgpu`, `winit`, `bytemuck`, `pollster`,
`ron`, `serde`, `image`, `notify`.

## What the editor is

A docking, immediate-mode scene editor in the mould of Unreal's or Blender's:
a hierarchy on the left, a 3D viewport in the middle, a reflection-driven
inspector on the right, and a bottom strip with a content browser, a console
and a profiler timeline. The viewport is the engine's own wgpu surface, embedded
in an egui panel.

## Layout

```
┌────────────┬────────────────────────────────┬────────────┐
│ Hierarchy  │           Viewport             │ Inspector  │
│ (tree)     │  (engine render + gizmos)      │ (reflect)  │
├────────────┼────────────────────────────────┼────────────┤
│ Content    │  Console / Profiler timeline   │ Properties │
└────────────┴────────────────────────────────┴────────────┘
```

Use `egui_dock::DockState` with four tabs in the main area and a bottom area.
Every panel is a tab that can be dragged, closed and re-docked.

## Required panels

### Hierarchy
- Tree of scene nodes, indented by parent/child, with visibility toggles and
  rename on double click.
- Selecting a node selects it everywhere: the inspector shows its components,
  the viewport highlights it.
- Right click: add child, delete, duplicate, rename.
- Drag to reparent.
- A search box filters by name.

### Inspector
- Built entirely from `crate::reflect::Registry`: for the selected entity, list
  every attached component, and for each component list its `PropertyDesc`s.
- Numeric properties get a drag + slider with the descriptor's min/max/step.
- Bool properties get a checkbox. Enum properties get a combo of variants.
- String properties get a text edit.
- A `+ Add Component` button lists every registered component name.
- A remove button per component.
- Changes apply immediately and mark the scene dirty.

### Viewport
- Renders through the engine: camera orbit/pan/zoom with the middle mouse,
  fly mode with WASD when the viewport has focus.
- A ground grid with 1-unit and 10-unit lines.
- Gizmos: translate (three axis arrows), rotate (three rings), scale (three
  cubes). Dragging a gizmo axis writes back to the selected node's Transform.
- Selection highlight: a wireframe box around the selected node.
- Overlays: bounding boxes, light radii, camera frustums, all toggleable.
- A view cube or axis triad in the corner.
- Play/pause/step buttons and a time scale slider, driving `Engine::clock`.

### Content browser
- Lists every asset the `AssetServer` knows: textures, meshes, clips.
- Double click a texture to open a preview window.
- Import buttons: PNG, glTF. Importing a glTF adds a node to the scene.
- Drag a mesh onto the viewport to spawn it.

### Console
- Reads `Engine::log` every frame, colour-coded by `LogLevel`.
- Filter by level, a search box, a clear button, and an autoscroll toggle.

### Profiler
- A timeline of `Profiler::samples` and `Profiler::gpu_samples` over the last
  N frames, drawn as stacked bars.
- A table of average and peak per scope name.
- A frame-time graph with a 16 ms budget line.

## Menu bar

- File: New, Open scene (RON), Save scene, Save scene as, Import glTF,
  Export selected as glTF, Quit.
- Edit: Undo, Redo, Duplicate, Delete, Select all, Deselect.
- View: toggle each panel, toggle grid, toggle gizmos, toggle overlays,
  toggle wireframe.
- Play: Play, Pause, Step, Stop, time scale.

## Undo/redo

A command stack over the scene: every mutation (add node, delete node, move,
rename, add component, remove component, change property) pushes a command with
an `undo` closure. Ctrl+Z undoes, Ctrl+Shift+Z redoes. The stack caps at 200
entries.

## Window and loop

- One winit window, one wgpu surface, egui rendered through `egui-wgpu`.
- The viewport panel asks the engine to render into a texture, then egui paints
  that texture into the panel.
- Fixed-timestep simulation at 1/60 s, rendering as fast as the swapchain allows.
- `--offscreen --frames N --screenshot PATH` runs headless: no window, the
  engine renders into an offscreen target, and the editor UI is still built and
  laid out so the screenshot shows the panels. This is the evidence path.
- `--scene PATH` loads a scene on start.

## Tests (cargo test -p editor)

1. The dock state starts with the four expected tabs in the expected order.
2. Undo/redo: add a node, undo removes it, redo restores it; 250 operations
   cap the stack at 200.
3. The inspector builds one row per property for a component with three
   properties, and the row kinds match the descriptor kinds.
4. Selecting a node in the hierarchy sets the inspector's selection.
5. Renaming a node updates the hierarchy label and the scene.
6. The console renders the last 50 log entries and filters by level.
7. The profiler timeline holds N frames and the average/peak table matches the
   samples you pushed.
8. The content browser lists every registered asset and the search box filters.
9. Gizmo drag: dragging the X arrow of a translate gizmo changes the node's
   position by the drag delta projected onto X, and nothing else.
10. The offscreen path runs N frames and writes a non-empty BMP.

## Verify and report

```sh
export PATH="$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/bin:$PATH"
cargo test -p editor 2>&1 | tail -25
cargo build -p editor 2>&1 | tail -5
cargo run -p editor --release -q -- --offscreen --frames 120 --screenshot art/editor.bmp 2>&1 | tail -5
```
All three clean, and `art/editor.bmp` must exist and be non-empty. Commit:
`git add -A && git -c user.email=agent@local -c user.name=agent commit -m "feat(editor): docking egui editor with hierarchy, inspector, viewport, content, console, profiler"`.
Report the exact final cargo test line, the panel count, and a Docs: line.