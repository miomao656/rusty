//! The mesh-shader draw path (`Feature::MeshShaders`): a task stage
//! dispatching one task per draw and a mesh stage emitting the draw's
//! triangles into the scene pass's MSAA target, producing the same pixels
//! as the raster vertex+fragment path for the same draws.
//!
//! The path is flag-gated (`Renderer::mesh_enabled`, off by default) and
//! caps-relative: [`MeshPass::new`] returns `None` where the device lacks
//! `EXPERIMENTAL_MESH_SHADER` (the backend requests it where the adapter
//! answers it), where the adapter is a software rasterizer (lavapipe's LLVM
//! aborted building this pipeline, CI run 49291790666 — the degrade rule
//! beats "the caps happen to advertise it"), or where the adapter's
//! mesh-output limits are smaller than the shader's workgroup arrays, and
//! the renderer then draws the scene through the untouched raster path —
//! the degrade rule, no panics.
//!
//! What rides where:
//!
//! * the **task stage** reads one [`MeshDrawRecord`] per draw slot from a
//!   per-frame storage table through a dynamic offset (the slot's offset is
//!   recorded with the draw command, the engine's velocity-group pattern)
//!   and returns the mesh-workgroup grid size;
//! * the **mesh stage** reads the draw's vertices and indices from the
//!   per-mesh storage group (the mesh buffers carry `STORAGE` usage beside
//!   `VERTEX`/`INDEX`; the raster path's usage is unchanged), applies the
//!   instance transform exactly as `scene.wgsl`'s `vs_main` does, and writes
//!   the vertex outputs and triangle indices;
//! * the **fragment stage** is `scene.wgsl`'s fragment math duplicated
//!   verbatim (`shaders/mesh.wgsl` — this repo has no WGSL imports), pinned
//!   pixel-identical by `tests/coverage_mesh.rs`.
//!
//! The mesh stage's camera and light-block reads ride group 4 (the task/
//! mesh-visible group) beside the draw table: group 0's visibility covers
//! the raster stages only, and TASK/MESH visibility on a new group is the
//! only way the task/mesh stages can see them without the mesh feature
//! (which the raster layouts must not require). Both bind the same buffers
//! the fragment stage reads through group 0, so the values are identical.
//!
//! Scope, stated honestly: the path replaces the scene pass's draws
//! (`SceneView::draws` and the instanced queue). The shadow pass, the
//! depth-resolve pre-pass and the sky stay on their raster pipelines; wind-
//! flagged draws stay raster (the mesh stage mirrors the non-wind vertex
//! math); frames with the GPU-culling knob on stay raster (the mesh path
//! does not consume the cull's indirect records); instanced entries whose
//! task grid would exceed the adapter's `max_task_workgroup_total_count`
//! fall back to raster per entry. Every fallback keeps the pixels correct —
//! the raster path is the reference.

use bytemuck::{Pod, Zeroable};

/// One draw slot's record in the per-frame mesh table. `instance_count` is
/// the instanced entry's count, 0 for the view's own draws.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct MeshDrawRecord {
    /// Vertices in the draw's mesh.
    pub vertex_count: u32,
    /// Indices in the draw's mesh (the raster path draws them indexed).
    pub index_count: u32,
    /// Instances for an instanced-queue entry; 0 for a view draw.
    pub instance_count: u32,
    /// Padding to the dynamic-offset stride.
    pub pad0: u32,
}

/// The table's record stride: the dynamic-offset alignment (256 bytes, the
/// engine's velocity-group stride — Metal rejects smaller offsets).
pub const TABLE_STRIDE: u64 = 256;

/// Table capacity in draw slots. Slots past the capacity fall back to the
/// raster path (documented degrade; the velocity buffer's draw cap is the
/// same number, so the two knobs never disagree about "too many draws").
pub const TABLE_MAX_DRAWS: usize = 2048;

/// Primitives per mesh workgroup, mirrored from `shaders/mesh.wgsl`'s
/// `PRIMS_PER_WG` (three vertices each: 63 ≤ the 64-vertex output array).
/// The WGSL array sizes are compile-time; [`MeshPass::new`] refuses adapters
/// whose mesh-output limits are smaller than these.
pub const PRIMS_PER_WG: u32 = 21;
/// Vertices in the mesh shader's output array (`MAX_VERTS` in the WGSL).
pub const MAX_VERTS: u32 = 64;

/// The frame's mesh-path evidence (the card's "prove the path ran" seam):
/// `ran` is true exactly when mesh tasks were dispatched, and the counters
/// say what went where. Default = the path never ran.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeshReport {
    /// Mesh tasks were dispatched this frame.
    pub ran: bool,
    /// View draws issued as mesh tasks.
    pub draws_routed: u32,
    /// View draws issued through the raster path while the path was armed
    /// (wind-flagged, past the table capacity, or missing their mesh-data
    /// group).
    pub draws_fallback: u32,
    /// Instanced-queue entries issued as mesh tasks.
    pub instanced_routed: u32,
    /// Instanced-queue entries issued through the raster path while armed
    /// (past the table capacity or past the task-grid limit).
    pub instanced_fallback: u32,
    /// Total task workgroups dispatched (one per routed draw/entry).
    pub task_workgroups: u32,
}

/// The mesh-shader draw path: pipeline, mesh-only layouts, the per-frame
/// table and the workgroup clamp. Built only where the device can run it.
pub struct MeshPass {
    /// The mesh pipeline: task + mesh + the scene's fragment math, matching
    /// the scene pass's targets, blend, depth and MSAA state.
    pub pipeline: wgpu::RenderPipeline,
    /// The group-3 layout (instance params + matrices, MESH visibility).
    /// The renderer builds the per-instance and flag-off bind groups
    /// against it.
    pub instance_layout: wgpu::BindGroupLayout,
    /// The group-5 layout (per-mesh vertex/index storage, MESH visibility).
    pub mesh_data_layout: wgpu::BindGroupLayout,
    table_bind_group: wgpu::BindGroup,
    table_buffer: wgpu::Buffer,
    /// The adapter's `max_task_workgroup_total_count`: the instanced
    /// entries whose task grid would exceed it fall back to raster.
    pub max_task_workgroups: u32,
}

impl MeshPass {
    /// Build the path, or `None` where the device cannot run it: no
    /// `EXPERIMENTAL_MESH_SHADER`, a software-rasterizer adapter (the
    /// shared `render::backend::software_rasterizer` detection), or
    /// mesh-output limits smaller than the shader's workgroup arrays
    /// ([`PRIMS_PER_WG`] / [`MAX_VERTS`]).
    pub fn new(
        gpu: &crate::render::backend::Gpu,
        global_layout: &wgpu::BindGroupLayout,
        material_layout: &wgpu::BindGroupLayout,
        velocity_layout: &wgpu::BindGroupLayout,
        camera_buffer: &wgpu::Buffer,
        light_buffer: &wgpu::Buffer,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Option<MeshPass> {
        let device = &gpu.device;
        let msaa_samples = gpu.msaa_samples;
        let depth_format = gpu.depth_format;
        if !device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER)
        {
            return None;
        }
        // The software-rasterizer guard: a software adapter never builds the
        // mesh path even where its caps advertise the feature — lavapipe's
        // LLVM codegen aborted on this pipeline (CI run 49291790666), and
        // the degrade rule beats the caps. Shared with the caps fold
        // (`Capabilities::software_rasterizer`) and the coverage tests' skip.
        if crate::render::backend::software_rasterizer(&gpu.adapter.get_info().name) {
            return None;
        }
        let limits = device.limits();
        if limits.max_mesh_output_vertices < MAX_VERTS
            || limits.max_mesh_output_primitives < PRIMS_PER_WG
        {
            return None;
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesh shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "shaders/mesh.wgsl"
            ))),
        });
        let instance_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mesh instance layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        // Bindings 1-2 are the mesh stage's camera and light-block reads
        // (see the module doc): the same buffers the fragment stage reads
        // through group 0, visible to the task/mesh stages only.
        let table_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mesh table layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::TASK | wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let mesh_data_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mesh draw data layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::MESH,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let table_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh draw table"),
            size: TABLE_STRIDE * TABLE_MAX_DRAWS as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let table_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mesh draw table"),
            layout: &table_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    // A dynamic-offset storage binding binds a `min_binding_
                    // size`-style window, not the whole buffer (the velocity
                    // group's pattern): the whole 512 KiB would leave zero
                    // room for the per-draw offset. The slot's offset is
                    // supplied at `set_bind_group`.
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &table_buffer,
                        offset: 0,
                        size: Some(std::num::NonZeroU64::new(16).unwrap()),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: light_buffer.as_entire_binding(),
                },
            ],
        });
        let pipeline = device.create_mesh_pipeline(&wgpu::MeshPipelineDescriptor {
            label: Some("scene mesh"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("scene mesh layout"),
                    bind_group_layouts: &[
                        Some(global_layout),
                        Some(material_layout),
                        Some(velocity_layout),
                        Some(&instance_layout),
                        Some(&table_layout),
                        Some(&mesh_data_layout),
                    ],
                    immediate_size: 0,
                }),
            ),
            task: Some(wgpu::TaskState {
                module: &module,
                entry_point: Some("ts_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            mesh: wgpu::MeshState {
                module: &module,
                entry_point: Some("ms_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            // The scene pass's raster state verbatim: triangle list, back
            // faces culled, the same depth and the same 4x MSAA the scene
            // pipeline uses — the mesh workgroups rasterize into the same
            // samples as the vertex path's.
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: msaa_samples,
                mask: !0,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::SrcAlpha,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rg16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            multiview: None,
            cache,
        });
        Some(MeshPass {
            pipeline,
            instance_layout,
            mesh_data_layout,
            table_bind_group,
            table_buffer,
            max_task_workgroups: limits.max_task_workgroup_total_count,
        })
    }

    /// The per-frame table bind group: set at group 4 with the draw slot's
    /// `slot * TABLE_STRIDE` dynamic offset.
    pub fn table_bind_group(&self) -> &wgpu::BindGroup {
        &self.table_bind_group
    }

    /// Upload the frame's draw records (one per slot, in slot order). Slots
    /// past the capacity are dropped — their draws fall back to raster.
    pub fn sync_table(&self, queue: &wgpu::Queue, records: &[MeshDrawRecord]) {
        let n = records.len().min(TABLE_MAX_DRAWS);
        queue.write_buffer(&self.table_buffer, 0, bytemuck::cast_slice(&records[..n]));
    }

    /// The task grid size a record implies (the task shader's formula, on
    /// the CPU): `chunks * max(instances, 1)`. Used for the instanced
    /// entries' limit check against [`MeshPass::max_task_workgroups`].
    pub fn task_grid_size(record: &MeshDrawRecord) -> u32 {
        let prims = record.index_count / 3;
        let chunks = prims.div_ceil(PRIMS_PER_WG);
        chunks.saturating_mul(record.instance_count.max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_is_16_bytes_in_a_256_byte_stride() {
        assert_eq!(std::mem::size_of::<MeshDrawRecord>(), 16);
        assert_eq!(TABLE_STRIDE, 256);
    }

    #[test]
    fn task_grid_size_matches_the_shader_formula() {
        // 21 prims fit one workgroup; 22 need two.
        let r = MeshDrawRecord {
            vertex_count: 66,
            index_count: 66,
            instance_count: 0,
            pad0: 0,
        };
        assert_eq!(MeshPass::task_grid_size(&r), 2); // 22 prims → 2 chunks
        let r2 = MeshDrawRecord {
            vertex_count: 63,
            index_count: 63,
            instance_count: 0,
            pad0: 0,
        };
        assert_eq!(MeshPass::task_grid_size(&r2), 1);
        // Instances multiply the grid; a 0 count means one instance.
        let r3 = MeshDrawRecord {
            vertex_count: 63,
            index_count: 63,
            instance_count: 8,
            pad0: 0,
        };
        assert_eq!(MeshPass::task_grid_size(&r3), 8);
        // Saturating: a pathological count cannot wrap past the limit check.
        let r4 = MeshDrawRecord {
            vertex_count: u32::MAX,
            index_count: u32::MAX,
            instance_count: u32::MAX,
            pad0: 0,
        };
        let _ = MeshPass::task_grid_size(&r4);
    }

    #[test]
    fn report_defaults_to_never_ran() {
        let r = MeshReport::default();
        assert!(!r.ran);
        assert_eq!(r.task_workgroups, 0);
        assert_eq!(r.draws_routed + r.draws_fallback, 0);
    }
}
