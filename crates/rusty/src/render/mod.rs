//! Renderer: wgpu backend, meshes, materials, shadows, clustered lighting,
//! sky and IBL, the post stack, GPU-driven culling, ray tracing, particles,
//! skeletal animation, gizmo overlay, custom shader materials
//! ([`custom_shader`]) and the profiler.

pub mod anim;
pub mod backend;
pub mod camera;
pub mod cluster;
pub mod compute;
pub mod cull;
pub mod custom_shader;
pub mod features;
pub mod gpu_rt;
pub mod lightgrid;
pub mod material;
pub mod mesh;
pub mod meshlet;
pub mod meshpass;
pub mod overlay;
pub mod particles;
pub mod passes;
pub mod post;
pub mod profiler;
pub mod raytrace;
pub mod render_graph;
pub mod renderer;
pub mod rt;
pub mod sky;
pub mod text_layout;
pub mod ui;

pub use backend::{Camera, Gpu};
pub use custom_shader::{CustomShader, PRELUDE};
pub use overlay::{Overlay, OverlayCmds};
pub use renderer::{
    Draw, DynamicRes, InstanceParams, Material, PointLightGpu, QualityPreset, Renderer, SceneView,
    is_transparent,
};
pub use text_layout::{Align, TextBlock, TextMetrics};
pub use ui::{Rect, Ui};
