# Architecture decision records

Each record is one decision, the forces behind it, and what it rules out. New
decisions append a record; old records are never edited, only superseded.

## ADR-0001 — wgpu over a native API

**Decision.** Render through wgpu 31, not Metal, Vulkan or OpenGL directly.

**Forces.** One backend description across macOS, Linux and Windows; a compute
pipeline, ray tracing and mesh shaders all exposed from one API; the engine must
run on the machines people actually have, not only on a discrete GPU.

**Rules out.** Hand-written Metal or Vulkan paths, which would double the
renderer and fork every capability question.

## ADR-0002 — hand-rolled archetype ECS over bevy_ecs or hecs

**Decision.** Write the ECS, using archetype storage with generational entities.

**Forces.** The editor's inspector must enumerate, edit and serialise any
component at runtime. bevy_ecs and hecs both type-erase components behind a
`TypeId` and downcast on access, which fights an inspector that wants declared
property metadata. A hand-rolled ECS can carry that metadata on the component
itself.

**Rules out.** bevy_ecs, hecs, and any ECS whose component registry is separate
from its storage.

## ADR-0003 — hand-rolled reflection over a proc-macro crate

**Decision.** Reflection is a trait plus a registry, written by hand.

**Forces.** A proc-macro crate adds a build dependency, a compile-time cost and
a second language to learn, and it cannot describe a type it has not seen. The
engine has about fifteen component types; hand-writing their descriptors is
cheaper than maintaining a macro, and the editor gets exact control over field
names, ranges, steps and hints.

**Rules out.** `derive_reflect`, `bevy_reflect`, and any macro-driven approach.

## ADR-0004 — egui with egui_dock over a custom UI or a web front end

**Decision.** The editor is egui 0.38 with egui_dock 0.23.

**Forces.** Docking panels, text editing, scrolling and drag-and-drop are all
solved; the editor is immediate mode, which matches an engine that rebuilds its
scene view every frame; and it is pure Rust, so there is no second runtime.

**Rules out.** A hand-written widget toolkit (weeks of work for features egui
already has) and a Tauri or browser front end (two runtimes and a protocol).

## ADR-0005 — rapier3d over a hand-rolled physics engine

**Decision.** Physics is rapier3d 0.36, behind the `PhysicsBackend` trait.

**Forces.** Deterministic rigid bodies, a character controller with step-up and
slide, and ray and shape casts are years of work to get right. The trait means
the engine never names rapier, so a game can swap it out.

**Rules out.** Hand-rolled integration, and naming rapier anywhere outside
`physics/rapier.rs`.

## ADR-0006 — every optional technology is a negotiated feature

**Decision.** Ray tracing, mesh shaders, GPU culling, clustered lighting, TAA,
SSAO, SSR, bloom, DOF, FXAA, exposure, GPU particles, GPU skinning, hot reload,
physics, audio, glTF and the overlay are all `Feature` variants behind a
`FeatureGate`.

**Forces.** wgpu gates ray tracing and mesh shaders behind experimental feature
flags that not every adapter sets. A renderer that assumes them fails on the
machines that matter. Negotiating at startup means every pass has a fallback and
the failure mode is "slower", not "broken".

**Rules out.** `cfg`-time feature flags for GPU capabilities, and any pass that
assumes a feature without asking.

## ADR-0007 — the engine owns the winit window

**Decision.** `Engine` holds `Option<winit::window::Window>` as a field.

**Forces.** `winit::window::Window` is not `Clone`, and its `Drop` closes the
window. An engine that took the window by value and dropped it destroyed the
surface the moment construction returned.

**Rules out.** Passing the window by value and letting the caller keep a handle.

## ADR-0008 — `SceneView` owns its lists

**Decision.** `SceneView` holds `Vec<Draw>`, `Vec<Draw>` and `Vec<PointLightGpu>`
rather than borrowed slices.

**Forces.** The engine builds the view and then renders it, and a borrowed view
would hold a mutable borrow of the engine across the render call. Owning the
lists costs one allocation per frame and removes the borrow entirely.

**Rules out.** `SceneView<'a>` with borrowed slices.

## ADR-0009 — coverage is a gate, not a report

**Decision.** The engine and the editor are held to 100% region, function and
line coverage under `cargo llvm-cov`, enforced by the integration-test files in
`crates/engine/tests/coverage_*.rs`.

**Forces.** A coverage number that is only reported drifts downward. Making it
a gate means a new path that is not tested fails the build.

**Rules out.** Coverage as an advisory metric, and unit tests that exist to
touch a line without asserting anything about it.

## ADR-0010 — headless is the evidence path

**Decision.** Every binary accepts `--offscreen --frames N --screenshot PATH`
and exits zero, printing its measurements.

**Forces.** A GUI application is hard to verify from a script. The headless path
runs the same simulation and the same renderer, reads the pixels back, and
writes a BMP, so "it works" is a command output rather than a screenshot someone
took by hand.

**Rules out.** Verifying by opening a window and looking at it.