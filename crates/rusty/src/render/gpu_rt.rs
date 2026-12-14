//! GPU ray tracing: acceleration structures built through wgpu from the
//! scene meshes, and a ray-tracing-pipeline probe that traces the same shadow
//! and reflection rays the CPU reference ([`crate::render::rt`]) evaluates.
//!
//! The structures mirror the CPU path's build one-for-one: one BLAS per
//! referenced mesh (built from dedicated `BLAS_INPUT` buffers uploaded from
//! the mesh's CPU mirror — [`crate::render::mesh::GpuMesh`] keeps it in step;
//! dedicated rather than the mesh's own buffers because `BLAS_INPUT` needs an
//! acceleration-structure feature the mesh buffers must not require), one TLAS
//! instance per contributing draw with the draw's model as the instance
//! transform. The probe ([`shaders/rt.wgsl`](super::shaders)) dispatches one
//! ray-generation invocation per sample point — the CPU path's own sample
//! points, lifted and aimed by the same [`crate::render::rt::probe_rays`]
//! helper the CPU evaluation uses — and writes one hit word per sample into a
//! storage buffer the renderer reads back.
//!
//! This is evidence and stats, not a pixel path: the frame's pixels always
//! come from the raster forward pass, so arming the path never changes a
//! frame. It runs only behind [`Renderer::rt_enabled`] and only where the
//! device exposes `EXPERIMENTAL_RAY_TRACING_PIPELINES` (wgpu 31: Vulkan —
//! the Metal adapter and lavapipe CI never have it, and the CPU
//! [`crate::render::rt`] path remains the behavior there). Where both paths
//! exist they trace identical rays against identical geometry, so the counts
//! agree up to traversal precision; the agreement is pinned by
//! `cpu_gpu_count_agreement` in `tests/coverage_rt.rs`.
//!
//! The builds are per-frame (BLASes cached per mesh handle, their input
//! geometry re-uploaded from the mesh's mirror each frame so dynamic meshes
//! stay in step) — the probe is a measurement pass gated behind a default-off
//! flag, not a per-frame rendering cost to optimise.

use crate::math::{Mat4, Vec3};
use crate::render::backend::Gpu;
use crate::render::mesh::GpuMesh;
use crate::render::renderer::Draw;
use crate::render::rt::{self, ProbeRays};
use bytemuck::{Pod, Zeroable};

/// One sample's two probe rays in GPU storage layout — the exact mirror of
/// `RtSample` in `shaders/rt.wgsl` (pinned by
/// `gpu_rt_sample_layout_matches_the_shader`): `vec4` fields at 16-byte
/// alignment, `w` unused, the struct padded to the shader's 112-byte stride.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuRtSample {
    /// Non-zero when the CPU reference traces this sample's shadow ray.
    pub shadow_active: u32,
    _pad0: [u32; 3],
    /// Shadow-ray origin (world space); `w` unused.
    pub shadow_origin: [f32; 4],
    /// Shadow-ray direction (unit, world space); `w` unused.
    pub shadow_dir: [f32; 4],
    /// Shadow-ray `tmax` (the CPU's sun distance minus its self-hit slack).
    pub shadow_tmax: f32,
    /// Non-zero when the CPU reference traces this sample's reflection ray.
    pub reflect_active: u32,
    _pad1: [u32; 2],
    /// Reflection-ray origin (world space); `w` unused.
    pub reflect_origin: [f32; 4],
    /// Reflection-ray direction (unit, world space); `w` unused.
    pub reflect_dir: [f32; 4],
    /// Reflection-ray `tmax` ([`rt::REFLECTION_MAX_T`]).
    pub reflect_tmax: f32,
    _pad2: [u32; 3],
}

/// One frame's GPU ray-tracing probe: how many sample points the GPU counted
/// shadowed and reflected, and the structure sizes behind them. The GPU
/// twin of [`rt::RtReport`]; `ran` is true exactly when a probe traced rays
/// and read the counts back.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuRtReport {
    /// True once a probe ran (structures built, rays traced, counts read).
    pub ran: bool,
    /// Sample points whose shadow ray hit geometry (GPU counts).
    pub shadowed: u32,
    /// Sample points whose reflection ray hit geometry (GPU counts).
    pub reflections: u32,
    /// Sample points evaluated (one per contributing draw).
    pub samples: u32,
    /// BLAS count (one per referenced mesh with triangles).
    pub blas_count: u32,
    /// TLAS instance count (one per contributing draw).
    pub tlas_instances: u32,
}

/// The renderer's GPU ray-tracing path: the pipeline, the bind group, the
/// scratch buffers and the per-mesh BLAS cache. `None` wherever the device
/// lacks `EXPERIMENTAL_RAY_TRACING_PIPELINES` or the ray limits are too small
/// to trace anything — the degrade rule's GPU leg.
pub struct GpuRt {
    pipeline: wgpu::RayTracingPipeline,
    bind_group: wgpu::BindGroup,
    /// The frame's TLAS, reused across frames (instances updated in place).
    tlas: wgpu::Tlas,
    /// Instance capacity of [`Self::tlas`]; grown (recreated) on demand.
    tlas_capacity: u32,
    /// One cached BLAS + its BLAS-input geometry per mesh handle, parallel to
    /// the renderer's mesh list. The geometry lives in dedicated `BLAS_INPUT`
    /// buffers uploaded from the mesh's CPU mirror rather than the mesh's own
    /// vertex/index buffers, because `BLAS_INPUT` requires an
    /// acceleration-structure feature on the device and the mesh buffers exist
    /// on every device (a usage flag there would couple every mesh to the RT
    /// feature); this path is the only consumer, and it only exists where the
    /// feature is present.
    blas_cache: Vec<Option<MeshBlas>>,
    /// The frame's sample buffer (recreated at the exact size when it grows).
    samples: wgpu::Buffer,
    /// Per-sample hit words (bit 0 shadow, bit 1 reflection).
    results: wgpu::Buffer,
    /// `MAP_READ` copy of [`Self::results`] for the synchronous readback.
    staging: wgpu::Buffer,
}

/// One mesh's cached BLAS and its BLAS-input geometry: a positions buffer
/// (`Float32x3`, 12-byte stride) and an index buffer (`u32`), both
/// `BLAS_INPUT`, uploaded from the mesh's CPU mirror each frame the mesh is
/// drawn (dynamic meshes re-bake at the same length, so the upload is
/// unconditional, not length-keyed). Recreated when the mesh outgrows the
/// cached counts (the BLAS create descriptor limits what can be built into
/// it).
#[derive(Clone)]
struct MeshBlas {
    blas: wgpu::Blas,
    positions: wgpu::Buffer,
    indices: wgpu::Buffer,
    vertex_count: u32,
    index_count: u32,
}

/// One mesh's built BLAS, cloned out of the cache for the frame's build
/// (the clones are cheap device-handle clones, so the build entries borrow
/// locals rather than the cache).
struct BuiltBlas {
    mesh_index: usize,
    blas: wgpu::Blas,
    positions: wgpu::Buffer,
    indices: wgpu::Buffer,
    size: wgpu::BlasTriangleGeometrySizeDescriptor,
}

impl GpuRt {
    /// Build the path, or `None` where the device cannot run it: no
    /// `EXPERIMENTAL_RAY_TRACING_PIPELINES`, or any ray limit the probe needs
    /// is zero (the negotiated device's limits are exactly what was
    /// requested — `render::backend` requests the adapter's ray limits where
    /// it negotiates the feature).
    pub fn new(gpu: &Gpu) -> Option<GpuRt> {
        let device = &gpu.device;
        if !device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES)
        {
            return None;
        }
        let limits = device.limits();
        if limits.max_ray_dispatch_count == 0
            || limits.max_ray_recursion_depth == 0
            || limits.max_tlas_instance_count == 0
            || limits.max_blas_primitive_count == 0
            || limits.max_blas_geometry_count == 0
        {
            return None;
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt probe"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "shaders/rt.wgsl"
            ))),
        });
        let sample_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt probe layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::RAY_GENERATION,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::RAY_GENERATION,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::RAY_GENERATION,
                    ty: wgpu::BindingType::AccelerationStructure {
                        vertex_return: false,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt probe layout"),
            bind_group_layouts: &[Some(&sample_layout)],
            immediate_size: 0,
        });
        // One intersection group: every BLAS is triangles, and the closest-hit
        // stage only records the hit in the payload.
        let pipeline = device.create_ray_tracing_pipeline(&wgpu::RayTracingPipelineDescriptor {
            label: Some("rt probe"),
            layout: Some(&layout),
            ray_generation: wgpu::RayTracingStage {
                module: &module,
                entry_point: Some("rt_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            miss: wgpu::RayTracingStage {
                module: &module,
                entry_point: Some("rt_miss"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            intersections: &[wgpu::RayTracingIntersectionDescriptor::Triangle {
                closest_hit: wgpu::RayTracingStage {
                    module: &module,
                    entry_point: Some("rt_closest_hit"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                any_hit: None,
            }],
            // The ray-generation stage traces at depth 0; nothing recurses.
            max_recursion_depth: 1,
            cache: None,
        });
        // The first frame's buffers: minimal until the first non-empty frame.
        let tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("rt tlas"),
            max_instances: 1,
            flags: wgpu::AccelerationStructureFlags::empty(),
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let samples = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt samples"),
            size: 4,
            // COPY_DST rides along: the queue uploads the frame's rays.
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let results = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt results"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt results staging"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt probe bind group"),
            layout: &sample_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: samples.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: results.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tlas.as_binding(),
                },
            ],
        });
        Some(GpuRt {
            pipeline,
            bind_group,
            tlas,
            tlas_capacity: 1,
            blas_cache: Vec::new(),
            samples,
            results,
            staging,
        })
    }

    /// (Re)create the bind group over the current buffers and TLAS.
    fn rebuild_bind_group(&mut self, device: &wgpu::Device) {
        let layout = self.pipeline.get_bind_group_layout(0);
        self.bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt probe bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.samples.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.results.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.tlas.as_binding(),
                },
            ],
        });
    }

    /// Run one frame's probe: build the frame's acceleration structures from
    /// the draws' meshes, trace the sample points' rays through them, and read
    /// the hit counts back. `points` are the CPU path's own sample points
    /// (`render::rt::RtStructures::points`); the rays are derived by the same
    /// [`rt::probe_rays`] helper the CPU evaluation uses, so both paths trace
    /// identical rays. Degrades (returns the default report) where there is
    /// nothing to trace.
    pub fn run(
        &mut self,
        gpu: &Gpu,
        meshes: &[GpuMesh],
        draws: &[Draw],
        points: &[Vec3],
        sun_dir: Vec3,
        eye: Vec3,
    ) -> GpuRtReport {
        let device = &gpu.device;
        let rays: Vec<GpuRtSample> = points
            .iter()
            .map(|&p| {
                let ProbeRays {
                    origin,
                    shadow,
                    reflect,
                } = rt::probe_rays(p, sun_dir, eye);
                let v4 = |v: Vec3| [v.x, v.y, v.z, 0.0];
                GpuRtSample {
                    shadow_active: u32::from(shadow.is_some()),
                    shadow_origin: v4(origin),
                    shadow_dir: shadow.map_or([0.0; 4], |(d, _)| v4(d)),
                    shadow_tmax: shadow.map_or(0.0, |(_, t)| t),
                    reflect_active: u32::from(reflect.is_some()),
                    reflect_origin: v4(origin),
                    reflect_dir: reflect.map_or([0.0; 4], |(d, _)| v4(d)),
                    reflect_tmax: reflect.map_or(0.0, |(_, t)| t),
                    _pad0: [0; 3],
                    _pad1: [0; 2],
                    _pad2: [0; 3],
                }
            })
            .collect();
        if rays.is_empty() {
            return GpuRtReport::default();
        }

        // One BLAS per referenced mesh with triangles, cached per mesh handle,
        // its input geometry re-uploaded from the mesh's mirror each frame
        // (dynamic meshes stay in step). The CPU path's own degrade: a draw
        // past the mesh list, or a mesh without triangles, contributes
        // nothing. The handles are cloned out (cheap device-handle clones) so
        // the rest of the frame does not borrow the cache.
        self.blas_cache.resize(meshes.len(), None);
        let mut built: Vec<BuiltBlas> = Vec::new();
        let mut instances: Vec<(usize, Mat4)> = Vec::with_capacity(draws.len());
        for draw in draws {
            let Some(mesh) = meshes.get(draw.mesh as usize) else {
                continue;
            };
            let idx = draw.mesh as usize;
            if mesh.cpu_indices.len() < 3 || mesh.cpu_positions.is_empty() {
                continue;
            }
            let vertex_count = mesh.cpu_positions.len() as u32;
            let index_count = mesh.cpu_indices.len() as u32;
            // Recreate the BLAS + geometry when the mesh outgrows the cache
            // (the create descriptor limits what can be built into the BLAS).
            let stale = self.blas_cache[idx]
                .as_ref()
                .is_none_or(|e| e.vertex_count < vertex_count || e.index_count < index_count);
            if stale {
                self.blas_cache[idx] = Some(MeshBlas {
                    blas: device.create_blas(
                        &wgpu::CreateBlasDescriptor {
                            label: Some("rt blas"),
                            flags: wgpu::AccelerationStructureFlags::empty(),
                            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                        },
                        wgpu::BlasGeometrySizeDescriptors::Triangles {
                            descriptors: vec![wgpu::BlasTriangleGeometrySizeDescriptor {
                                vertex_format: wgpu::VertexFormat::Float32x3,
                                vertex_count,
                                index_format: Some(wgpu::IndexFormat::Uint32),
                                index_count: Some(index_count),
                                flags: wgpu::AccelerationStructureGeometryFlags::empty(),
                            }],
                        },
                    ),
                    positions: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("rt blas positions"),
                        size: (vertex_count as u64 * 12).max(4),
                        usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    indices: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("rt blas indices"),
                        size: (index_count as u64 * 4).max(4),
                        usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    vertex_count,
                    index_count,
                });
            }
            {
                let entry = self.blas_cache[idx].as_ref().expect("just ensured");
                gpu.queue.write_buffer(
                    &entry.positions,
                    0,
                    bytemuck::cast_slice(&mesh.cpu_positions),
                );
                gpu.queue
                    .write_buffer(&entry.indices, 0, bytemuck::cast_slice(&mesh.cpu_indices));
            }
            let entry = self.blas_cache[idx].as_ref().expect("just ensured");
            instances.push((idx, draw.model));
            built.push(BuiltBlas {
                mesh_index: idx,
                blas: entry.blas.clone(),
                positions: entry.positions.clone(),
                indices: entry.indices.clone(),
                size: wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: wgpu::VertexFormat::Float32x3,
                    vertex_count,
                    index_format: Some(wgpu::IndexFormat::Uint32),
                    index_count: Some(index_count),
                    flags: wgpu::AccelerationStructureGeometryFlags::empty(),
                },
            });
        }
        if built.is_empty() {
            return GpuRtReport::default();
        }

        // The TLAS: one instance per contributing draw, the draw's model as
        // the instance transform (rows × columns, row-major — the first three
        // rows of the column-major Mat4). Trailing slots are cleared so a
        // shrunken frame does not trace stale instances.
        let mut tlas_recreated = false;
        if instances.len() as u32 > self.tlas_capacity {
            let capacity = (instances.len() as u32).max(self.tlas_capacity * 2);
            self.tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
                label: Some("rt tlas"),
                max_instances: capacity,
                flags: wgpu::AccelerationStructureFlags::empty(),
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            });
            self.tlas_capacity = capacity;
            tlas_recreated = true;
        }
        for i in 0..self.tlas_capacity as usize {
            self.tlas[i] = None;
        }
        for (i, &(_, model)) in instances.iter().enumerate() {
            let blas = &built[i].blas;
            // The instance transform: the model's first three rows, each row
            // contiguous (rows × columns, row-major).
            let transform = [
                model.at(0, 0),
                model.at(0, 1),
                model.at(0, 2),
                model.at(0, 3),
                model.at(1, 0),
                model.at(1, 1),
                model.at(1, 2),
                model.at(1, 3),
                model.at(2, 0),
                model.at(2, 1),
                model.at(2, 2),
                model.at(2, 3),
            ];
            self.tlas[i] = Some(wgpu::TlasInstance::new(
                blas,
                transform,
                // Custom index: the sample index, within the 24-bit limit.
                i as u32,
                0xff,
                0,
                wgpu::AccelerationStructureInstanceFlags::empty(),
            ));
        }

        // The frame's buffers: samples at the exact size, results and staging
        // grown to fit. The bind group is rebuilt whenever a bound resource
        // changed (buffers grown or the TLAS recreated).
        let sample_bytes = (rays.len() * std::mem::size_of::<GpuRtSample>()) as u64;
        let result_bytes = (rays.len() * 4) as u64;
        if sample_bytes > self.samples.size() || result_bytes > self.results.size() {
            self.samples = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rt samples"),
                size: sample_bytes.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.results = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rt results"),
                size: result_bytes.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rt results staging"),
                size: result_bytes.max(4),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            tlas_recreated = true;
        }
        if tlas_recreated {
            self.rebuild_bind_group(device);
        }
        gpu.queue
            .write_buffer(&self.samples, 0, bytemuck::cast_slice(&rays));

        // One encoder: build the structures, trace the rays, copy the counts
        // out. The build precedes the pass in the same encoder, so the TLAS
        // is built before the shader reads it (wgpu's build-before-use rule).
        // Deduplicate BLAS builds: a mesh drawn twice builds once; the
        // instances still reference the shared BLAS. The built entries borrow
        // the cloned locals, not the cache.
        let mut seen = vec![false; meshes.len()];
        let mut build_entries: Vec<wgpu::BlasBuildEntry<'_>> = Vec::new();
        for b in &built {
            if seen[b.mesh_index] {
                continue;
            }
            seen[b.mesh_index] = true;
            build_entries.push(wgpu::BlasBuildEntry {
                blas: &b.blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                    wgpu::BlasTriangleGeometry {
                        size: &b.size,
                        vertex_buffer: &b.positions,
                        first_vertex: 0,
                        // Float32x3 at the 12-byte position stride.
                        vertex_stride: 12,
                        index_buffer: Some(&b.indices),
                        first_index: Some(0),
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    },
                ]),
            });
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rt probe"),
        });
        encoder.build_acceleration_structures(build_entries.iter(), [&self.tlas]);
        {
            let mut pass = encoder.begin_ray_tracing_pass(&wgpu::RayTracingPassDescriptor {
                label: Some("rt probe pass"),
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.trace_rays(rays.len() as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.results, 0, &self.staging, 0, result_bytes);
        gpu.queue.submit([encoder.finish()]);

        // Synchronous readback (the same pattern the offscreen screenshot
        // uses): map, wait, sum the hit bits. Every slot the copy reads was
        // written by this frame's dispatch (one result word per sample).
        let slice = self.staging.slice(..result_bytes);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let _ = receiver.recv();
        let mapped = slice.get_mapped_range().expect("mapped readback buffer");
        let words: &[u32] = bytemuck::cast_slice(&mapped);
        let shadowed = words.iter().filter(|w| *w & 1 != 0).count();
        let reflections = words.iter().filter(|w| *w & 2 != 0).count();
        drop(mapped);
        self.staging.unmap();

        GpuRtReport {
            ran: true,
            shadowed: shadowed.try_into().unwrap_or(u32::MAX),
            reflections: reflections.try_into().unwrap_or(u32::MAX),
            samples: rays.len().try_into().unwrap_or(u32::MAX),
            blas_count: build_entries.len().try_into().unwrap_or(u32::MAX),
            tlas_instances: instances.len().try_into().unwrap_or(u32::MAX),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The probe shader parses and validates against naga 31 on every
    /// platform. Validated through naga directly with full capabilities:
    /// `Device::create_shader_module` validates against the *device's*
    /// capabilities, and the Metal device never carries
    /// `EXPERIMENTAL_RAY_TRACING_PIPELINES` (the renderer declines to build
    /// the path there before touching the shader) — the backend-capability
    /// check is Vulkan adapter's evidence, not a shader property. A WGSL error in
    /// `shaders/rt.wgsl` fails here everywhere.
    #[test]
    fn rt_probe_shader_compiles_against_naga_31() {
        let src = include_str!("shaders/rt.wgsl");
        let module = wgpu::naga::front::wgsl::parse_str(src).expect("the probe shader parses");
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .expect("the probe shader validates");
    }

    /// The storage layout the shader sees: 112-byte stride, the `vec4` fields
    /// at 16-byte alignment, the scalar fields where `shaders/rt.wgsl`'s
    /// `RtSample` puts them. A layout drift here silently desyncs the probe
    /// from the CPU reference, so the offsets are pinned, not assumed.
    #[test]
    fn gpu_rt_sample_layout_matches_the_shader() {
        assert_eq!(
            std::mem::size_of::<GpuRtSample>(),
            112,
            "the WGSL struct's stride is 112 bytes"
        );
        assert_eq!(
            std::mem::align_of::<GpuRtSample>(),
            4,
            "repr(C) aligns to the widest scalar member"
        );
        let s = GpuRtSample {
            shadow_active: 0x1111_1111,
            _pad0: [0x2222_2222; 3],
            shadow_origin: [3.0; 4],
            shadow_dir: [4.0; 4],
            shadow_tmax: 5.0,
            reflect_active: 0x6666_6666,
            _pad1: [0x7777_7777; 2],
            reflect_origin: [8.0; 4],
            reflect_dir: [9.0; 4],
            reflect_tmax: 10.0,
            _pad2: [0xaaaa_aaaa; 3],
        };
        let bytes = bytemuck::bytes_of(&s);
        // WGSL offsets: shadow_active 0, shadow_origin 16, shadow_dir 32,
        // shadow_tmax 48, reflect_active 52, reflect_origin 64, reflect_dir
        // 80, reflect_tmax 96.
        assert_eq!(&bytes[0..4], &0x1111_1111u32.to_ne_bytes());
        assert_eq!(
            &bytes[16..32],
            bytemuck::cast_slice::<f32, u8>(&[3.0f32; 4])
        );
        assert_eq!(
            &bytes[32..48],
            bytemuck::cast_slice::<f32, u8>(&[4.0f32; 4])
        );
        assert_eq!(&bytes[48..52], &5.0f32.to_ne_bytes());
        assert_eq!(&bytes[52..56], &0x6666_6666u32.to_ne_bytes());
        assert_eq!(
            &bytes[64..80],
            bytemuck::cast_slice::<f32, u8>(&[8.0f32; 4])
        );
        assert_eq!(
            &bytes[80..96],
            bytemuck::cast_slice::<f32, u8>(&[9.0f32; 4])
        );
        assert_eq!(&bytes[96..100], &10.0f32.to_ne_bytes());
    }
}
