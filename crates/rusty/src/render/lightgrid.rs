//! Clustered forward lighting: the GPU light-list build and its CPU bridge.
//!
//! A compute pass builds the per-cluster light lists the scene shader's
//! clustered point-light path reads: one invocation per cluster tests the
//! cluster's volume against every light of the frame and appends the
//! overlapping light indices to the cluster's list. The lists are the GPU
//! sibling of [`ClusterGrid::cull_lights`] — the same grid shape
//! (16×16 screen tiles × 16 logarithmic depth slices, the CPU reference's
//! [`ClusterSettings::default`]), the same per-light sphere test, the same
//! ascending-light-index list order — so the two paths agree index-set for
//! index-set (`tests/coverage_lighting.rs`).
//!
//! # Design decisions (recorded, per the task card)
//!
//! - **Grid dims: the CPU reference's, not the card's suggested 32 linear
//!   slices.** Acceptance criterion 3 requires the compute-built lists to
//!   equal [`ClusterGrid::cull_lights`]'s for the same lights/camera, and
//!   that reference is log-sliced over `[1, 10_000]` with 16 slices. The
//!   grid is therefore 16×16 tiles × 16 log slices — 4096 clusters —
//!   identical to [`ClusterSettings::default`]; [`GRID_TILES`]/[`GRID_SLICES`]
//!   are pinned to it by a test.
//! - **Build: one invocation per cluster, tested against all lights**
//!   (O(clusters × lights) = 4096 × N; fine at these counts, per the card).
//!   The per-cluster test replicates the CPU's per-light test inverted: the
//!   light's slice range must contain the cluster's slice and its texture-
//!   space tile range the cluster's tile, with the same centre-depth NDC
//!   extent (`radius * p / depth`), the same behind-camera and depth-range
//!   rejects, and the same off-screen early-out.
//! - **List entries are light indices, not pre-scaled colours.** The card
//!   suggested `(light_index, intensity-scaled color)` per entry; the
//!   lighting math needs each light's position and radius for the distance
//!   falloff anyway, so the entries carry only the index and the full light
//!   records live in one storage buffer the scene shader reads by index —
//!   one upload, no duplicated state. The buffer holds every light of the
//!   frame (no 16-light clamp) up to [`MAX_CLUSTERED_LIGHTS`].
//! - **Per-cluster capacity [`MAX_CLUSTER_LIGHTS`]:** counts clamp at the
//!   capacity; a pathological scene of hugely overlapping lights saturates
//!   the list (standard fixed-capacity clustered lighting). The lists are
//!   fixed-size per cluster, so the scene shader's loop bound is a compile-
//!   time constant.
//! - **Radius check:** a light contributes to the clusters whose slice range
//!   intersects `[z - r, z + r]` in view depth (via the same
//!   `depth_to_slice` as the CPU) and whose tile the light's NDC extent
//!   covers — the CPU's test, mirrored.
//!
//! The frame wiring lives in [`Renderer`](crate::render::renderer::Renderer):
//! the `clustered_lighting_enabled` knob (default off, so frames stay
//! byte-identical) runs [`GpuLightGrid::record`] in the frame encoder before
//! the scene pass, and the scene shader's flag-gated clustered path reads
//! the lists.

use crate::engine::Capabilities;
use crate::math::{Mat4, Vec3};
use crate::render::compute;
use bytemuck::{Pod, Zeroable};
use std::mem::size_of;

/// Tiles per screen axis of the cluster grid. Must match the WGSL constants
/// in `shaders/lightgrid.wgsl` and `shaders/scene.wgsl`, and
/// [`crate::render::cluster::ClusterSettings::default`]'s `xy_tiles` — a
/// test pins the last.
pub const GRID_TILES: u32 = 16;
/// Depth slices of the cluster grid (logarithmic over `[1, 10_000]`, the
/// CPU reference's scheme). Must match the WGSL constants and
/// `ClusterSettings::default`'s `z_slices`.
pub const GRID_SLICES: u32 = 16;
/// Total clusters: `GRID_SLICES * GRID_TILES²` = 4096.
pub const GRID_CLUSTERS: u32 = GRID_SLICES * GRID_TILES * GRID_TILES;
/// Lights the clustered path covers per frame (the light-record buffer's
/// capacity). Lights past it are dropped from the clustered path; the
/// forward path still clamps at the renderer's `MAX_LIGHTS`.
pub const MAX_CLUSTERED_LIGHTS: usize = 64;
/// Light-list entries per cluster. Must match the WGSL `ClusterList`.
pub const MAX_CLUSTER_LIGHTS: usize = 64;

/// The compute pass's uniform block: the view-projection (the light
/// positions go through it for the NDC/depth test), the projection row
/// lengths `p00`/`p11` the CPU reference recovers the same way, and the
/// light count the shader bounds-checks against. 80 bytes.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct LightGridUniform {
    pub vp: [f32; 16],
    pub p00: f32,
    pub p11: f32,
    pub light_count: u32,
    pub _pad: u32,
}

/// One light's clustered-path record: position xyz + radius, colour rgb +
/// intensity — two vec4s, 32 bytes, mirroring the WGSL `ClusterLightData`.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct ClusterLightData {
    pub position: [f32; 4],
    pub color: [f32; 4],
}

/// One cluster's light list: the entry count (clamped to
/// [`MAX_CLUSTER_LIGHTS`]) plus the light indices in ascending order.
/// 272 bytes, mirroring the WGSL `ClusterList`.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct ClusterList {
    pub count: u32,
    pub _pad: [u32; 3],
    pub indices: [u32; MAX_CLUSTER_LIGHTS],
}

/// The scene pass's flag block: `enabled` gates the clustered point-light
/// path; off, the forward loop runs and the frame is byte-identical.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct ClusterLightParams {
    pub enabled: f32,
    pub _pad: [f32; 3],
}

/// The GPU clustered-lighting pass: the buffers, bind group and pipeline the
/// frame (or the equivalence test) drives. [`GpuLightGrid::record`] writes
/// the uniform and light records and dispatches into a caller's encoder —
/// the frame path runs it in the frame encoder before the scene pass — and
/// [`GpuLightGrid::run`] wraps that in its own encoder and submit for
/// standalone use. [`GpuLightGrid::cluster_lists`] reads the lists back
/// through the [`compute`] foundation for the CPU-reference test.
pub struct GpuLightGrid {
    device: wgpu::Device,
    queue: wgpu::Queue,
    workgroup: u32,
    uniform: wgpu::Buffer,
    lights: wgpu::Buffer,
    lists: wgpu::Buffer,
    params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipeline: wgpu::ComputePipeline,
}

impl GpuLightGrid {
    /// Build the pass: buffers, bind group and pipeline. `caps` supplies the
    /// adapter workgroup maximum that [`compute::compute_workgroup_size`]
    /// clamps the shader's `@workgroup_size` with, as in [`GpuCull`].
    ///
    /// [`GpuCull`]: crate::render::cull::GpuCull
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, caps: &Capabilities) -> GpuLightGrid {
        let workgroup = compute::compute_workgroup_size(caps.max_compute_workgroup_size);
        let uniform =
            compute::uniform_buffer(device, size_of::<LightGridUniform>() as u64, "light grid");
        let lights = compute::storage_buffer(
            device,
            MAX_CLUSTERED_LIGHTS as u64 * size_of::<ClusterLightData>() as u64,
            "clustered lights",
        );
        let lists = compute::storage_buffer(
            device,
            GRID_CLUSTERS as u64 * size_of::<ClusterList>() as u64,
            "cluster light lists",
        );
        let params = compute::uniform_buffer(
            device,
            size_of::<ClusterLightParams>() as u64,
            "clustered params",
        );

        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light grid layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("light grid pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light grid bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lists.as_entire_binding(),
                },
            ],
        });
        // The workgroup edge is baked into the source: `@workgroup_size` is
        // fixed at compile time and the adapter may cap it below 64.
        let source = include_str!("shaders/lightgrid.wgsl")
            .replace("@WORKGROUP_SIZE@", &workgroup.to_string());
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light grid compute"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(source)),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("light grid pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("light_grid"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        GpuLightGrid {
            device: device.clone(),
            queue: queue.clone(),
            workgroup,
            uniform,
            lights,
            lists,
            params,
            bind_group,
            pipeline,
        }
    }

    /// Record the light-list build for `vp` and the frame's lights into
    /// `encoder`: the view-projection and projection row lengths, the light
    /// records (up to [`MAX_CLUSTERED_LIGHTS`]), then one dispatch over
    /// [`GRID_CLUSTERS`] invocations. The uniform and record uploads are
    /// queue-ordered ahead of the encoder's submit, like the renderer's
    /// other per-frame writes.
    pub fn record(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        vp: Mat4,
        lights: &[ClusterLightData],
    ) {
        let count = lights.len().min(MAX_CLUSTERED_LIGHTS);
        // The projection row lengths, recovered exactly as
        // `ClusterGrid::cull_lights` does: row 0 of vp = P00 * (view row 0),
        // and view rows are unit vectors.
        let p00 = Vec3::new(vp.at(0, 0), vp.at(0, 1), vp.at(0, 2)).length();
        let p11 = Vec3::new(vp.at(1, 0), vp.at(1, 1), vp.at(1, 2)).length();
        let uniform = LightGridUniform {
            vp: vp.m,
            p00,
            p11,
            light_count: count as u32,
            _pad: 0,
        };
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        self.queue
            .write_buffer(&self.lights, 0, bytemuck::cast_slice(&lights[..count]));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("light grid"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        compute::dispatch_workgroups(&mut pass, GRID_CLUSTERS, self.workgroup);
    }

    /// Run the pass standalone: its own encoder, the [`GpuLightGrid::record`]
    /// dispatch, one submit. The frame path uses `record` instead.
    pub fn run(&mut self, vp: Mat4, lights: &[ClusterLightData]) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("light grid compute"),
            });
        self.record(&mut encoder, vp, lights);
        self.queue.submit([encoder.finish()]);
    }

    /// The light-record buffer the scene pass binds (group 0, binding 9).
    #[must_use]
    pub fn lights_buffer(&self) -> &wgpu::Buffer {
        &self.lights
    }

    /// The light-list buffer the scene pass binds (group 0, binding 10).
    #[must_use]
    pub fn lists_buffer(&self) -> &wgpu::Buffer {
        &self.lists
    }

    /// The scene pass's flag buffer (group 0, binding 8); the renderer writes
    /// `enabled` per frame.
    #[must_use]
    pub fn params_buffer(&self) -> &wgpu::Buffer {
        &self.params
    }

    /// The per-cluster light lists from the last run: for every cluster, its
    /// `count` light indices in ascending order. The readback seam the
    /// CPU-reference test reads through.
    #[must_use]
    pub fn cluster_lists(&self) -> Vec<Vec<u32>> {
        let bytes = compute::readback(
            &self.device,
            &self.queue,
            &self.lists,
            GRID_CLUSTERS as u64 * size_of::<ClusterList>() as u64,
        );
        bytemuck::cast_slice::<u8, ClusterList>(&bytes)
            .iter()
            .map(|list| {
                let count = (list.count as usize).min(MAX_CLUSTER_LIGHTS);
                list.indices[..count].to_vec()
            })
            .collect()
    }
}

/// The cluster grid constants pin to the CPU reference's defaults: the GPU
/// grid must be the same shape [`ClusterGrid::cull_lights`] culls against.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::cluster::{ClusterGrid, ClusterSettings};

    #[test]
    fn grid_constants_pin_to_the_cpu_reference_defaults() {
        let settings = ClusterSettings::default();
        assert_eq!(settings.xy_tiles, GRID_TILES);
        assert_eq!(settings.z_slices, GRID_SLICES);
        assert_eq!(
            ClusterGrid::new(settings, 64, 64).cluster_count(),
            GRID_CLUSTERS
        );
    }

    /// The Rust-side record layouts match the sizes the WGSL mirrors assume:
    /// an 80-byte uniform, 32-byte light records and 272-byte cluster lists
    /// (two vec4s; a count, three pads and 64 u32 indices).
    #[test]
    fn light_grid_records_match_the_wgsl_layouts() {
        assert_eq!(size_of::<LightGridUniform>(), 80);
        assert_eq!(size_of::<ClusterLightData>(), 32);
        assert_eq!(size_of::<ClusterList>(), 16 + MAX_CLUSTER_LIGHTS * 4);
        assert_eq!(size_of::<ClusterLightParams>(), 16);
        for size in [
            size_of::<LightGridUniform>(),
            size_of::<ClusterLightData>(),
            size_of::<ClusterList>(),
            size_of::<ClusterLightParams>(),
        ] {
            assert_eq!(size % 16, 0, "size {size} is not 16-byte aligned");
        }
    }
}
