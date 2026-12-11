//! engine — a modern Rust game engine.
//!
//! The crate is organised as a set of subsystems that the [`Engine`] ties
//! together:
//!
//! - [`math`] vectors, matrices, quaternions, transforms, planes, rays, boxes,
//!   frusta, colours and curves.
//! - [`ecs`] an archetype entity-component system with runtime-registered
//!   components, queries, deferred commands and a dependency-ordered schedule.
//! - [`reflect`] the reflection layer the editor's inspector is built on.
//! - [`scene`] the scene graph, RON serialisation and glTF import.
//! - [`asset`] the asset server: typed handles, procedural sources and hot
//!   reloading through a filesystem watcher.
//! - [`render`] the wgpu 31 renderer: cascaded shadow maps, clustered forward
//!   lighting, atmospheric sky and IBL, a GPU post stack, GPU-driven culling,
//!   meshlet and task-shader draws, ray-traced shadows and reflections, GPU
//!   particles and GPU skeletal skinning.
//! - [`physics`] rapier rigid bodies plus the convex brush world for static
//!   level geometry.
//! - [`audio`] a cpal mixer over a synthesised sound bank.
//! - [`jobs`], [`time`], [`input`] the supporting systems.
//!
//! Every subsystem degrades instead of failing: a GPU without ray tracing gets
//! the rasterisation path, a machine without an audio device runs silent, and a
//! missing asset shows as a placeholder rather than a panic.

pub mod asset;
pub mod audio;
pub mod ecs;
pub mod engine;
pub mod input;
pub mod jobs;
pub mod math;
pub mod physics;
pub mod plugin;
pub mod reflect;
pub mod render;
pub mod rng;
pub mod scene;
pub mod settings;
pub mod time;

pub use crate::engine::Engine;
pub use math::{Mat4, Vec2, Vec3, Vec4};

#[cfg(test)]
pub(crate) mod testsupport {
    /// Serialise GPU device creation across the crate's unit tests.
    ///
    /// Every `Engine::new` opens a wgpu instance, requests an adapter and
    /// creates a device. The test harness runs tests on several threads, and
    /// simultaneous device creations segfaulted under lavapipe — the software
    /// Vulkan implementation the CI runner falls back to when it has no GPU.
    /// Taking this guard changes when the device is built, never what a test
    /// asserts.
    pub(crate) fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }
}
