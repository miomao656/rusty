#![allow(dead_code)]
//! Library surface for the editor's panel and support modules, so the
//! integration test suite in `tests/` can drive them. The binary in `main.rs`
//! declares the same modules for its own use.

pub mod app;
pub mod console;
pub mod content;
pub mod gltf_export;
pub mod gizmo;
pub mod hierarchy;
pub mod inspector;
pub mod profiler_model;
pub mod scene_ops;
pub mod screenshot;
pub mod undo;
pub mod viewport;
pub mod watcher;
