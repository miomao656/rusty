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
//! - [`asset`] the asset server: typed handles, procedural and file texture
//!   sources (PNG import with a cached, hot-reloaded path, plus async
//!   worker-thread prefetch with placeholder handles) and hot reloading
//!   through a filesystem watcher.
//! - [`render`] the wgpu 31 renderer: one orthographic shadow map with PCF,
//!   flat forward lighting (up to 16 lights), an atmospheric sky whose colours
//!   and sun come from `SkySettings` — the same settings build the irradiance
//!   and prefiltered cubemaps behind an optional, flag-gated image-based
//!   lighting term — and a post
//!   chain of bright extract, separable bloom, ACES/Reinhard/filmic tonemap,
//!   vignette, exposure, a depth-of-field gather blur, a hemisphere-kernel
//!   ambient-occlusion multiply and a screen-space reflection ray march — all
//!   driven by a single-sample depth pre-pass — a velocity-buffer temporal
//!   resolve (per-frame sub-pixel jitter, motion-vector reprojection with a
//!   neighborhood clamp and history accumulation) — and an FXAA
//!   edge-antialiasing resolve. Ray-traced shadows/reflections ship on two
//!   paths behind `Renderer::rt_enabled` and the feature gate: the CPU-side
//!   reference ([`render::rt`]: BLAS/TLAS built from the frame's meshes +
//!   trace evaluation) and, where the device exposes ray-tracing pipelines
//!   (wgpu 31: Vulkan), the GPU path ([`render::gpu_rt`]: wgpu acceleration
//!   structures + a ray-tracing-pipeline probe tracing the same rays
//!   ([`render::rt::probe_rays`] feeds both), evidence only — the pixels come
//!   from the raster forward pass either way, so flag-off frames are
//!   byte-identical and the probe changes none; a CPU-only adapter reports
//!   the features inactive and the Metal adapter keeps the CPU path). CPU reference
//!   implementations of the cluster grid and meshlet clustering exist and
//!   are tested, but they are diagnostics, not the render path. The compute
//!   foundation
//!   ([`render::compute`]), the GPU particle simulation
//!   ([`render::particles::GpuSim`], proven slot-for-slot against the CPU
//!   reference, whose expanded billboard quads
//!   (`GpuSim::expand_quads` → `Renderer::add_gpu_mesh`) draw as an
//!   ordinary mesh — proven GPU≡CPU in
//!   `tests/coverage_gpu_particles_draw.rs`; the demo's embers use it on
//!   compute-capable devices whose adapter advertises `SHADER_INT64` (the
//!   compute shader's xorshift64 emission state needs 64-bit integers —
//!   adapters without it, e.g. Adreno Vulkan, keep the feature inactive and
//!   take the CPU fallback; its dust and the fallback stay CPU + dynamic
//!   mesh),
//!   GPU skinning ([`render::anim::GpuSkin`], proven
//!   component for component against the CPU `skin()` oracle, whose
//!   64-byte-record compute output the renderer also draws directly
//!   through `Renderer::add_skinned_mesh` with no readback — the demo's
//!   banners, the animation character and walk's animals draw through it
//!   (CPU `skin()` fallback where compute is unavailable)) — and GPU culling
//!   ([`render::cull::GpuCull`], index-set-equal to the CPU frustum test and
//!   pixel-identical to direct draws, with a conservative depth-based
//!   occlusion half; the frame knobs are off by default)
//!   and clustered lighting ([`render::lightgrid::GpuLightGrid`], light lists
//!   index-set-equal to the CPU cluster-grid reference, the scene shader's
//!   flag-gated path un-clamped past the forward loop's 16 lights; the frame
//!   knob is off by default) ship, as do mesh/task-shader draws
//!   ([`render::meshpass`], task+mesh stages pixel-identical to the raster
//!   path for the same draws; the frame knob is off by default and the path
//!   degrades to raster where the adapter lacks the feature).
//!   The HUD overlay also carries pure text layout
//!   ([`render::text_layout`]: measure/wrap/layout over the bitmap font,
//!   drawn via `OverlayCmds::text_block`/`text_wrapped`) and a minimal
//!   immediate-mode UI ([`render::ui`]: `Rect` hit-testing plus
//!   button/toggle/slider widgets over `OverlayCmds`, mouse/click fed in
//!   per frame).
//!   The GPU instancing seam ([`render::renderer::Renderer::
//!   add_instance_transforms`] + [`render::renderer::Renderer::
//!   queue_instanced_draw`]) lets one draw carry N instance transforms
//!   uploaded once and fetched per vertex through `@builtin(instance_index)`;
//!   the flag-off path is byte-identical to the pre-seam frames.
//!   Materials also carry two import seams: a per-material texture override
//!   ([`render::renderer::Material::override_textures`] +
//!   [`render::renderer::Renderer::add_material_override`], uploaded bytes
//!   replacing the `TexId` slot) and a vertex-colour attribute (white by
//!   default, multiplied into albedo) that glTF `COLOR_0` fills.
//! - [`physics`] rapier rigid bodies plus the convex brush world for static
//!   level geometry, behind the `PhysicsBackend` seam with collision-event
//!   draining, sensor (trigger) colliders and static trimesh colliders
//!   (`Shape::Trimesh`, fed by the terrain collider strips).
//! - [`player`] a CPU-only first-person player controller: input → look,
//!   move, jump and view bob through the rapier capsule character controller.
//! - [`terrain`] a seeded procedural heightfield: height, normal, slope and
//!   splat-weight queries over a PCG32-seeded fbm/ridged field, plus a
//!   shared-vertex mesh output for the renderer and collider strips
//!   (`collider_strips`/`collider_trimesh`) for the physics seam. The renderer's splat path
//!   (`Material::splat` + `Renderer::add_splat_material`) draws it with four
//!   blended, normal-mapped layers from a CPU-generated weights texture;
//!   `Renderer::add_splat_material_layers` replaces any layer's `TexId`
//!   slot with uploaded file-texture bytes (the default `None` layers keep
//!   the procedural path byte-identical).
//! - [`vegetation`] seeded procedural scatter over a [`terrain::Heightfield`]:
//!   tree/grass/rock instance plans honouring height, slope and water-line
//!   rules, merged world-space meshes per kind for the renderer (transforms
//!   bake at build time — the GPU instancing seam exists now, but merged
//!   meshes keep one draw per kind and need no per-frame instance uploads),
//!   and the flag-gated wind-sway hook ([`render::renderer::Material::wind`],
//!   off by default) the scene shader's vertex stage reads.
//! - [`audio`] a cpal mixer over a synthesised sound bank, plus WAV file
//!   clips played by handle through the same seam.
//! - [`jobs`], [`time`], [`input`] the supporting systems.
//! - [`platform`] the engine-owned native entry: desktop `run_native` and
//!   Android `run_android` (from the app cdylib's `android_main` symbol) —
//!   the event-loop glue any app needs, so examples stop reimplementing it.
//!
//! Every subsystem degrades instead of failing: a machine without an audio
//! device runs silent, a missing asset shows as a placeholder rather than a
//! panic, and the renderer's optional technologies are negotiated through the
//! feature gate instead of assumed.

pub mod asset;
pub mod audio;
pub mod ecs;
pub mod engine;
pub mod input;
pub mod jobs;
pub mod math;
pub mod physics;
pub mod platform;
pub mod player;
pub mod plugin;
pub mod reflect;
pub mod render;
pub mod rng;
pub mod scene;
pub mod settings;
pub mod terrain;
pub mod time;
pub mod vegetation;

pub use crate::engine::Engine;
pub use crate::player::PlayerController;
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
