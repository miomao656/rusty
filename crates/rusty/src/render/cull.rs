//! GPU frustum culling: a compute pass that tests the frame's draws against
//! the camera frustum and drives the scene pass through an indirect draw
//! buffer.
//!
//! The pass is the GPU sibling of [`Frustum::intersects_aabb`]: one
//! invocation per draw takes the draw's world AABB — [`GpuMesh::bounds`]
//! ([`crate::render::mesh::GpuMesh`]) transformed by the draw's model matrix
//! through [`world_bounds`] — and the six planes [`Frustum::from_view_proj`]
//! extracts from the view-projection, with the same positive-vertex test and
//! the same inclusive (`>= 0`) edge. Visible draws get a
//! `DrawIndexedIndirectArgs` record carrying exactly the parameters the
//! direct path's `draw_indexed(0..index_count, 0, 0..1)` issues; culled draws
//! get zeroes and draw nothing.
//! Two output modes, selected by [`GpuCull::set_compaction`]: **fixed slot**
//! (off — one record per draw slot, culled slots zero) and **compacted** (on —
//! a visible-only list: compacted records + a parallel source-slot buffer + a
//! device-side count, scattered in source-slot order by a single-workgroup
//! prefix sum). See the design decisions below.
//!
//! # Design decisions (recorded, per the task card)
//!
//! - **Granularity: per draw** (`SceneView::draws` entries), not per cluster.
//!   Per-cluster culling inside meshlet meshes is out of scope; the CPU
//!   [`cull_clusters`](crate::render::meshlet::cull_clusters) stays the
//!   per-cluster reference.
//! - **AABB source: mesh bounds × model matrix.** `Draw` carries no AABB and
//!   `SceneView` gets no parallel list: [`world_bounds`] transforms the
//!   mesh's bounds by the draw's model, so there is nothing to keep in sync
//!   and no public struct changes. An empty box (a dynamic mesh before its
//!   first upload) is drawn, never culled — culling never hides geometry.
//! - **Indirect args: wgpu 31's five-u32 layout.** The task card assumed
//!   `u32 × 4`; the vendored source
//!   (`wgpu-types-31.0.1/src/render.rs`, `DrawIndexedIndirectArgs`) is
//!   `index_count, instance_count, first_index, base_vertex (i32),
//!   first_instance` — 20 bytes per record, which [`CullArgs`] mirrors
//!   (`base_vertex` is u32 here and always 0, so the bytes are identical).
//!   The API is `RenderPass::multi_draw_indexed_indirect` (wgpu 31's name for
//!   the indexed form; the card's `multi_draw_index_indirect` does not
//!   exist), called with `count = 1` per draw at the draw's fixed slot.
//! - **Compaction: visible-only list, prefix-summed, slot-keyed consumption.**
//!   The compacted mode (the card's follow-up) drops the zero records and the
//!   fixed-slot assumption: the `cull` entry writes a visibility flag per
//!   draw, a second entry (one workgroup, `compact`) prefix-sums the flags
//!   and scatters the visible records into `cargs[rank]` with the source
//!   slot in a parallel `slots[rank]`, and the visible total into a
//!   device-side `count`. **Scheme: prefix sum, not an atomic counter
//!   append** — atomics make the append order nondeterministic (the card's
//!   question, answered: no, fixed workgroup order does not save it), while
//!   a single-workgroup Hillis-Steele scan over at most 2048 flags is
//!   deterministic by construction and needs no atomic support on any
//!   backend (no shipped shader in this crate uses one). The list comes out
//!   in source-slot order, so consumption iterates it as-is.
//! - **Per-draw state stays keyed by source slot.** The scene pass needs
//!   per-draw state (material bind group, velocity dynamic offset,
//!   vertex/index buffers) that wgpu freezes at call time, so the CPU reads
//!   the count + slot list back ([`GpuCull::read_compacted`]) and issues one
//!   `multi_draw_indexed_indirect` per visible slot at its compacted
//!   position, with that slot's frozen state. The source slot rides in the
//!   parallel `slots` buffer, NOT in the record: `first_index`/`base_vertex`
//!   feed the GPU draw itself (offsetting them would draw the wrong
//!   geometry), so the record stays a pure geometry payload. Order never
//!   matters for pixels: the visible set is what renders, in source order —
//!   the same order the fixed-slot path draws.
//! - **Device-side count consumption: `multi_draw_indexed_indirect_count`,
//!   feature-gated, degrading to fixed slot.** wgpu 31's name for the
//!   count-based indexed form is verified in the vendored source
//!   (`wgpu-31.0.1/src/api/render_pass.rs`), and it requires
//!   `Features::MULTI_DRAW_INDIRECT_COUNT` (wgpu-core rejects the draw
//!   without it). The feature is Vulkan-only (gated on
//!   `VK_EXT_draw_indirect_count`); the Metal HAL's count draws are TODO
//!   no-ops, so the Metal adapter never exposes it. The engine negotiates
//!   the feature additively (`render::backend`); without it the compaction
//!   knob degrades to fixed-slot records (the card's degrade rule) — the
//!   engine never fails a frame over it. The count buffer is written
//!   device-side either way; [`GpuCull::read_compacted`] reads it (and the
//!   slot list) through the [`compute`] readback seam.
//! - **Shadow draws are not culled** (the shadow fit box already bounds
//!   them), and draws past [`MAX_CULL_DRAWS`] fall back to direct draws —
//!   the pass never culls what it did not test.
//!
//! The frame wiring lives in [`Renderer`](crate::render::renderer::Renderer):
//! the `cull_enabled` knob (default off, so frames stay byte-identical) runs
//! [`GpuCull::record`] in the frame encoder before the scene pass and the
//! scene/depth passes issue the indirect records.

use crate::engine::Capabilities;
use crate::math::{Aabb, Mat4, Vec3};
use crate::render::{camera::Frustum, compute};
use bytemuck::{Pod, Zeroable};
use std::mem::size_of;

/// The draws the cull pass covers per frame, matching the velocity buffer's
/// cap. Draws past the cap are drawn directly (never culled untested).
pub const MAX_CULL_DRAWS: usize = 2048;

/// The cull pass's uniform block: the six frustum planes as
/// `(normal.xyz, distance.w)` — the exact shape [`Plane::signed_distance`]
/// evaluates (`normal . p + distance`, normal unit length) — the draw count
/// the shader bounds-checks against, and the compaction flag (0: fixed-slot
/// records, nonzero: visible-only list). Mirrored in `shaders/cull.wgsl`;
/// the pads mirror the WGSL side's 16-byte vector alignment (a `vec3` field
/// would re-align to 16 and grow the block — the trap the crate's uniform
/// tests exist for). 128 bytes.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct CullUniform {
    pub planes: [[f32; 4]; 6],
    pub draw_count: u32,
    pub compact: u32,
    pub _pad: [u32; 6],
}

/// One draw's cull input: its world AABB and the index count its indirect
/// record carries. vec4 fields with explicit u32 pads — the WGSL mirror's
/// vectors are vec4 for the same 16-byte alignment reason. 48 bytes.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct DrawBounds {
    pub aabb_min: [f32; 4],
    pub index_count: u32,
    pub _pad: [u32; 3],
    pub aabb_max: [f32; 4],
}

/// One indirect draw record: wgpu 31's [`DrawIndexedIndirectArgs`] layout,
/// five u32s. See the module docs for the card's `u32 × 4` assumption.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct CullArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: u32,
    pub first_instance: u32,
}

/// The world AABB of a draw: the mesh's bounds transformed by the model
/// matrix — the eight corners through [`Mat4::transform_point`], re-min/maxed
/// (a rotation grows the box, which the min/max absorbs). An empty box stays
/// empty; the shader keeps empty boxes (culling never hides geometry).
#[must_use]
pub fn world_bounds(bounds: &Aabb, model: Mat4) -> Aabb {
    if bounds.is_empty() {
        return Aabb::empty();
    }
    let mut out = Aabb::empty();
    for x in [bounds.min.x, bounds.max.x] {
        for y in [bounds.min.y, bounds.max.y] {
            for z in [bounds.min.z, bounds.max.z] {
                out.merge_point(model.transform_point(Vec3::new(x, y, z)));
            }
        }
    }
    out
}

/// The GPU frustum cull pass: the buffers, bind group and pipeline the frame
/// (or the equivalence test) drives. [`GpuCull::record`] writes the
/// uniform and per-draw inputs and dispatches into a caller's encoder — the
/// frame path runs it in the frame encoder before the scene pass — and
/// [`GpuCull::run`] wraps that in its own encoder and submit for standalone
/// use. [`GpuCull::visible_draws`] reads the records back through the
/// [`compute`] foundation: a draw is visible exactly when its record's
/// `index_count` is non-zero.
pub struct GpuCull {
    device: wgpu::Device,
    queue: wgpu::Queue,
    workgroup: u32,
    uniform: wgpu::Buffer,
    draws: wgpu::Buffer,
    args: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipeline: wgpu::ComputePipeline,
    /// Compacted mode: the compacted record list, the parallel source-slot
    /// list and the device-side visible count. Allocated always (a few KB),
    /// used only when compacting. The per-draw flag buffer lives in the bind
    /// group only — no Rust-side reader.
    cargs: wgpu::Buffer,
    slots: wgpu::Buffer,
    count: wgpu::Buffer,
    compact_pipeline: wgpu::ComputePipeline,
    /// Whether the next [`GpuCull::record`] compacts (see
    /// [`GpuCull::set_compaction`]).
    compact: bool,
    /// How many draws the last [`GpuCull::record`] covered;
    /// [`GpuCull::visible_draws`] reads that many records back.
    last_count: usize,
}

impl GpuCull {
    /// Build the pass: buffers, bind group and pipeline. `caps` supplies the
    /// adapter workgroup maximum that [`compute::compute_workgroup_size`]
    /// clamps the shader's `@workgroup_size` with, as in [`GpuSkin`].
    ///
    /// [`GpuSkin`]: crate::render::anim::GpuSkin
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, caps: &Capabilities) -> GpuCull {
        let workgroup = compute::compute_workgroup_size(caps.max_compute_workgroup_size);
        let uniform =
            compute::uniform_buffer(device, size_of::<CullUniform>() as u64, "cull planes");
        let draws = compute::storage_buffer(
            device,
            MAX_CULL_DRAWS as u64 * size_of::<DrawBounds>() as u64,
            "cull draws",
        );
        // The indirect records: storage for the compute pass, INDIRECT for
        // the render pass, COPY_SRC so the equivalence test can read them
        // back. `compute::storage_buffer` lacks INDIRECT, so this buffer is
        // created directly.
        let args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cull indirect args"),
            size: MAX_CULL_DRAWS as u64 * size_of::<CullArgs>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // The compacted mode's buffers: the flag list, the compacted records
        // (INDIRECT — the render pass consumes them, COPY_SRC for the
        // readback), the parallel source slots and the device-side count.
        let flags = compute::storage_buffer(device, MAX_CULL_DRAWS as u64 * 4, "cull flags");
        let cargs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cull compacted args"),
            size: MAX_CULL_DRAWS as u64 * size_of::<CullArgs>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let slots = compute::storage_buffer(device, MAX_CULL_DRAWS as u64 * 4, "cull slots");
        let count = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cull visible count"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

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
            label: Some("cull layout"),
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
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cull pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cull bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: draws.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: args.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: flags.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cargs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: slots.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: count.as_entire_binding(),
                },
            ],
        });
        // The workgroup edge is baked into the source: `@workgroup_size` is
        // fixed at compile time and the adapter may cap it below 64.
        let source =
            include_str!("shaders/cull.wgsl").replace("@WORKGROUP_SIZE@", &workgroup.to_string());
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cull compute"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(source)),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cull pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("cull"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        // The compaction entry: same module and layout, different entry.
        let compact_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cull compact pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("compact"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        GpuCull {
            device: device.clone(),
            queue: queue.clone(),
            workgroup,
            uniform,
            draws,
            args,
            bind_group,
            pipeline,
            cargs,
            slots,
            count,
            compact_pipeline,
            compact: false,
            last_count: 0,
        }
    }

    /// Record the cull for `vp` and the frame's draws into `encoder`: the
    /// frustum planes from [`Frustum::from_view_proj`], the per-draw world
    /// AABBs and index counts, then one dispatch over
    /// `draws.len().min(MAX_CULL_DRAWS)` invocations. The uniform and input
    /// uploads are queue-ordered ahead of the encoder's submit, like the
    /// renderer's other per-frame writes. Draws past the cap are not tested
    /// — the caller draws them directly.
    ///
    /// In compacted mode ([`GpuCull::set_compaction`]) a second dispatch —
    /// the single-workgroup prefix sum — follows in the same pass, so the
    /// compacted list is complete when the dispatch returns.
    pub fn record(&mut self, encoder: &mut wgpu::CommandEncoder, vp: Mat4, draws: &[(Aabb, u32)]) {
        let count = draws.len().min(MAX_CULL_DRAWS);
        let frustum = Frustum::from_view_proj(vp);
        let mut uniform = CullUniform {
            planes: [[0.0; 4]; 6],
            draw_count: count as u32,
            compact: self.compact as u32,
            _pad: [0; 6],
        };
        for (slot, plane) in uniform.planes.iter_mut().zip(frustum.planes.iter()) {
            *slot = [
                plane.normal.x,
                plane.normal.y,
                plane.normal.z,
                plane.distance,
            ];
        }
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        let input: Vec<DrawBounds> = draws
            .iter()
            .take(MAX_CULL_DRAWS)
            .map(|(bounds, index_count)| DrawBounds {
                aabb_min: [bounds.min.x, bounds.min.y, bounds.min.z, 0.0],
                index_count: *index_count,
                _pad: [0; 3],
                aabb_max: [bounds.max.x, bounds.max.y, bounds.max.z, 0.0],
            })
            .collect();
        self.queue
            .write_buffer(&self.draws, 0, bytemuck::cast_slice(&input));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cull"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        compute::dispatch_workgroups(&mut pass, count as u32, self.workgroup);
        if self.compact {
            // The prefix-sum compaction: one workgroup over the whole set,
            // ordered after the flag write by the pass's dispatch order.
            pass.set_pipeline(&self.compact_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.last_count = count;
    }

    /// Run the pass standalone: its own encoder, the [`GpuCull::record`]
    /// dispatch, one submit. The frame path uses `record` instead.
    pub fn run(&mut self, vp: Mat4, draws: &[(Aabb, u32)]) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cull compute"),
            });
        self.record(&mut encoder, vp, draws);
        self.queue.submit([encoder.finish()]);
    }

    /// The indirect record buffer the render pass consumes.
    #[must_use]
    pub fn args_buffer(&self) -> &wgpu::Buffer {
        &self.args
    }

    /// Select the output mode for the next [`GpuCull::record`]: `true`
    /// compacts the visible draws into a visible-only list (the `count` +
    /// `cargs` + `slots` buffers), `false` writes one fixed-slot record per
    /// draw. The mode is a per-frame uniform write, so switching costs
    /// nothing; the renderer picks it from the compaction knob and the
    /// adapter's `MULTI_DRAW_INDIRECT_COUNT` support each frame.
    pub fn set_compaction(&mut self, compact: bool) {
        self.compact = compact;
    }

    /// The compacted record buffer: `count` records, each a full
    /// `DrawIndexedIndirectArgs` for a visible draw, in source-slot order.
    /// Only meaningful after a compacted [`GpuCull::record`].
    #[must_use]
    pub fn compacted_args_buffer(&self) -> &wgpu::Buffer {
        &self.cargs
    }

    /// Read back the compacted list after a compacted run: the device-side
    /// visible count and the source slots in compacted (source) order — the
    /// CPU-side seam the per-draw state lookup keys on. Two small blocking
    /// readbacks through the [`compute`] foundation (the count first, then
    /// that many slots). Only valid in compacted mode.
    #[must_use]
    pub fn read_compacted(&self) -> (u32, Vec<u32>) {
        let bytes = compute::readback(&self.device, &self.queue, &self.count, 4);
        let count = bytemuck::cast_slice::<u8, u32>(&bytes)[0];
        if count == 0 {
            return (0, Vec::new());
        }
        let size = count as u64 * size_of::<u32>() as u64;
        let bytes = compute::readback(&self.device, &self.queue, &self.slots, size);
        (count, bytemuck::cast_slice::<u8, u32>(&bytes).to_vec())
    }

    /// The visible draw indices from the last run, in draw order — the
    /// readback seam the equivalence test reads through. Fixed-slot mode: a
    /// draw is visible exactly when its record's `index_count` is non-zero.
    /// Compacted mode: the read-back slot list (source order — the prefix
    /// sum scatters in source order, so the list is deterministic).
    #[must_use]
    pub fn visible_draws(&self) -> Vec<u32> {
        if self.compact {
            if self.last_count == 0 {
                return Vec::new();
            }
            return self.read_compacted().1;
        }
        if self.last_count == 0 {
            return Vec::new();
        }
        let bytes = compute::readback(
            &self.device,
            &self.queue,
            &self.args,
            self.last_count as u64 * size_of::<CullArgs>() as u64,
        );
        bytemuck::cast_slice::<u8, CullArgs>(&bytes)
            .iter()
            .enumerate()
            .filter(|(_, record)| record.index_count != 0)
            .map(|(i, _)| i as u32)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::deg;
    use wgpu::util::DrawIndexedIndirectArgs;

    /// The Rust-side record layouts match the sizes the WGSL mirrors assume:
    /// 112-byte uniform, 32-byte draw input, and 20-byte indirect records —
    /// byte-identical to wgpu 31's `DrawIndexedIndirectArgs` (the card's
    /// `u32 × 4` assumption corrected against the vendored source).
    #[test]
    fn cull_records_match_the_wgsl_and_wgpu_layouts() {
        // The WGSL side's vec4 fields and explicit pads put the uniform at
        // 128 bytes and the draw input at 48 (a `vec3` would re-align to 16).
        assert_eq!(size_of::<CullUniform>(), 128);
        assert_eq!(size_of::<DrawBounds>(), 48);
        assert_eq!(size_of::<CullArgs>(), 20);
        assert_eq!(
            size_of::<CullArgs>(),
            size_of::<DrawIndexedIndirectArgs>(),
            "the indirect record must be wgpu's DrawIndexedIndirectArgs"
        );
        // Same bytes for the same values (base_vertex 0 is 0 in either type).
        let mine = CullArgs {
            index_count: 36,
            instance_count: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        };
        let theirs = DrawIndexedIndirectArgs {
            index_count: 36,
            instance_count: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        };
        assert_eq!(bytemuck::bytes_of(&mine), bytemuck::bytes_of(&theirs));
    }

    /// The world AABB: a translated box moves rigidly; a rotated box grows by
    /// the corner transform (a unit half-extent cube spun 45° reaches
    /// `√2 · 0.5` on each axis); an empty box stays empty.
    #[test]
    fn world_bounds_transforms_the_mesh_box() {
        let unit = Aabb::new(Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, 0.5, 0.5));
        let moved = world_bounds(&unit, Mat4::translation(Vec3::new(10.0, -2.0, 4.0)));
        assert_eq!(
            moved,
            Aabb::new(Vec3::new(9.5, -2.5, 3.5), Vec3::new(10.5, -1.5, 4.5))
        );
        let spun = world_bounds(&unit, Mat4::rotation_z(deg(45.0)));
        let reach = 0.5 * 2.0f32.sqrt();
        assert!((spun.max.x - reach).abs() < 1e-4, "spun max {:?}", spun);
        assert!((spun.min.x + reach).abs() < 1e-4, "spun min {:?}", spun);
        assert!((spun.max.y - reach).abs() < 1e-4, "spun max y {:?}", spun);
        assert_eq!(world_bounds(&Aabb::empty(), Mat4::IDENTITY), Aabb::empty());
    }
}
