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
//! The **occlusion half** ([`GpuCull::record_with_occlusion`]) runs a second
//! compute entry (`occlude` in `shaders/cull.wgsl`) before the frustum test:
//! one workgroup per draw projects the draw's world AABB through the frame's
//! view-projection and tests its screen-space footprint against THIS frame's
//! depth resolve (the renderer's depth pre-pass wrote it earlier in the same
//! encoder — same-frame depth, no latency, no camera staleness). A draw is
//! flagged occluded only when every footprint pixel carries a depth strictly
//! in front of the draw's nearest depth minus a margin; every doubt (empty
//! AABB, corner behind the camera, off-target or over-budget footprint, any
//! pixel the draw could show) keeps it. The `cull` entry ANDs the flags into
//! the frustum test, so occluded draws never reach the indirect list in
//! either output mode.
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
//! - **Occlusion mechanism: depth-based, not hardware queries.** wgpu 31
//!   does expose occlusion queries — `Device::create_query_set`
//!   (`wgpu-31.0.1/src/api/device.rs:682`), `QueryType::Occlusion`
//!   (`wgpu-types-31.0.1/src/lib.rs`, no feature gate),
//!   `RenderPass::begin_occlusion_query`/`end_occlusion_query`
//!   (`wgpu-31.0.1/src/api/render_pass.rs:557`/`:564`) with
//!   `RenderPassDescriptor::occlusion_query_set` (`:671`), and
//!   `CommandEncoder::resolve_query_set` (`src/api/command_encoder.rs:259`);
//!   the Metal HAL implements them over Metal visibility-result buffers
//!   (`wgpu-hal-31.0.1/src/metal/device.rs:2143`, `metal/command.rs:800`).
//!   They are rejected for this pass because (a) the result resolves to a
//!   buffer only at pass end, so consuming it in a compute pass costs a
//!   cross-frame latency plus a camera-staleness gate — the depth path below
//!   is same-frame and exact; (b) a query is a pass-scoped "any fragment
//!   passed" bit, not a per-AABB region test, so per-draw conservatism would
//!   need one query set (and resolve) per draw with backend-dependent region
//!   semantics; (c) the depth resolve the renderer already maintains is a
//!   conservative-by-construction source (every doubt keeps the draw) with no
//!   backend surface to degrade on. The frame wiring lives in
//!   [`Renderer`](crate::render::renderer::Renderer): the
//!   `cull_occlusion_enabled` knob (default off) forces the depth pre-pass,
//!   and the occlusion+frustum compute run after it, before the scene pass.
//! - **Conservative bias (the card's rule).** `occlude` flags a draw only on
//!   proof: an empty AABB, a corner behind the camera, a footprint entirely
//!   off-target, a footprint past [`OCCLUSION_MAX_FOOTPRINT`] (a per-draw scan
//!   budget — skipping the test only loses a culling opportunity) and any
//!   single pixel at or behind the draw's nearest depth (minus
//!   [`OCCLUSION_Z_MARGIN`]) all keep it. A false-keep is free; a
//!   false-occlusion is a visual bug.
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

/// The occlusion depth mapping: the engine's depth resolve stores the raw
/// NDC z (`[-1, 1]` — no `[0, 1]` remap; measured on the stored depth and
/// decoded the same way in `ssao.wgsl`/`dof.wgsl`), and the engine's
/// projections map NDC z to `[-1, 1]` (`Mat4::perspective`/`ortho`) — so the
/// mapping is the identity: `buffer_depth = z_scale * ndc + z_bias` with
/// scale 1 and bias 0.
pub const OCCLUSION_Z_SCALE: f32 = 1.0;
pub const OCCLUSION_Z_BIAS: f32 = 0.0;

/// The conservative margin in buffer-depth units: a pixel occludes the draw
/// only when its depth is strictly in front by more than this. Guards the
/// float rounding between the corner-projected nearest depth and the
/// rasterized one (the draw's own front face sits exactly on the threshold).
pub const OCCLUSION_Z_MARGIN: f32 = 1e-4;

/// The per-draw scan budget in pixels (256²). A footprint past it skips the
/// occlusion test (the draw is kept — the frustum cull is the fallback); the
/// budget bounds the worst-case frame cost of the one-workgroup-per-draw scan.
pub const OCCLUSION_MAX_FOOTPRINT: u32 = 256 * 256;

/// The cull pass's uniform block: the six frustum planes as
/// `(normal.xyz, distance.w)` — the exact shape [`Plane::signed_distance`]
/// evaluates (`normal . p + distance`, normal unit length) — the draw count
/// the shader bounds-checks against, the compaction flag (0: fixed-slot
/// records, nonzero: visible-only list) and the occlusion half's inputs: the
/// frame's view-projection (column-major, mirrors [`Mat4::m`] and WGSL's
/// `mat4x4`), the `occlude` switch the `cull` entry honors, the depth-resolve
/// size and the z mapping (`z_scale * ndc + z_bias`, the engine's `[-1, 1]`
/// NDC to `[0, 1]` buffer range), the conservative z margin and the per-draw
/// footprint budget. Mirrored in `shaders/cull.wgsl`; the pads mirror the
/// WGSL side's 16-byte vector alignment (a `vec3` field would re-align to 16
/// and grow the block — the trap the crate's uniform tests exist for).
/// 224 bytes.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct CullUniform {
    /// Column-major, mirroring [`Mat4::m`] (`m[col * 4 + row]`) and WGSL's
    /// `mat4x4<f32>` — the occlusion entry projects the AABB corners through it.
    pub vp: [[f32; 4]; 4],
    pub planes: [[f32; 4]; 6],
    pub draw_count: u32,
    pub compact: u32,
    /// Nonzero: the `cull` entry ANDs the occlusion flags into the frustum test.
    pub occlude: u32,
    /// The depth-resolve size the `occlude` entry samples (0 when unused).
    pub depth_w: u32,
    pub depth_h: u32,
    /// `buffer_depth = z_scale * ndc_z + z_bias` — the identity: the resolve
    /// stores the raw NDC z (see [`OCCLUSION_Z_SCALE`]).
    pub z_scale: f32,
    pub z_bias: f32,
    /// The conservative margin (see [`OCCLUSION_Z_MARGIN`]).
    pub z_margin: f32,
    /// The per-draw scan budget (see [`OCCLUSION_MAX_FOOTPRINT`]).
    pub max_footprint: u32,
    pub _pad: [u32; 7],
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
    /// The bind group layout, kept as a field so
    /// [`GpuCull::set_occlusion_source`] can rebuild the group around a new
    /// depth view (wgpu 31's `BindGroup` exposes no layout getter).
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    /// Compacted mode: the compacted record list, the parallel source-slot
    /// list and the device-side visible count. Allocated always (a few KB),
    /// used only when compacting. The per-draw flag buffer lives in the bind
    /// group only — no Rust-side reader.
    cargs: wgpu::Buffer,
    slots: wgpu::Buffer,
    count: wgpu::Buffer,
    /// The compacted-mode per-draw visibility flag (the prefix sum's input).
    /// Kept as a field so [`GpuCull::set_occlusion_source`] can rebuild the
    /// bind group around it.
    flags: wgpu::Buffer,
    compact_pipeline: wgpu::ComputePipeline,
    /// The per-draw occlusion flag the `occlude` entry writes and the `cull`
    /// entry reads (1 = flagged hidden). Allocated always (a few KB); only
    /// [`GpuCull::record_with_occlusion`] writes it.
    occ_flags: wgpu::Buffer,
    /// The occlusion entry's pipeline (same module and layout as the cull).
    occlusion_pipeline: wgpu::ComputePipeline,
    /// The depth view the occlusion bind group samples. A 1×1 dummy until the
    /// renderer installs the real resolve via [`GpuCull::set_occlusion_source`]
    /// (construction order: the pass exists before the depth resolve does).
    occ_view: wgpu::TextureView,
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
        // The occlusion half: the per-draw flag and the depth view the
        // bind group samples. The dummy 1×1 depth stands in until the
        // renderer installs the real resolve (`set_occlusion_source`); the
        // `occlude` entry never runs on it (the knob gates the dispatch).
        let occ_flags =
            compute::storage_buffer(device, MAX_CULL_DRAWS as u64 * 4, "cull occlusion flags");
        let occ_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cull occlusion dummy depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let occ_view = occ_depth.create_view(&wgpu::TextureViewDescriptor::default());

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
                storage_entry(7, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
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
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: occ_flags.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&occ_view),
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
        // The occlusion entry: same module and layout, different entry.
        let occlusion_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cull occlusion pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("occlude"),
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
            layout,
            pipeline,
            cargs,
            slots,
            count,
            flags,
            compact_pipeline,
            occ_flags,
            occlusion_pipeline,
            occ_view,
            compact: false,
            last_count: 0,
        }
    }

    /// Install the depth view the occlusion entry samples (the renderer's
    /// depth resolve; the bind group is rebuilt around it). Called once after
    /// the renderer's first resolve exists and again after every resize
    /// recreates it — the bind group freezes the view at creation.
    pub fn set_occlusion_source(&mut self, view: &wgpu::TextureView) {
        self.occ_view = view.clone();
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: self.uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: self.draws.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: self.args.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: self.flags.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: self.cargs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: self.slots.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: self.count.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: self.occ_flags.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&self.occ_view),
            },
        ];
        self.bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cull bind group"),
            layout: &self.layout,
            entries: &entries,
        });
    }

    /// Write the frame's uniform block (frustum planes from
    /// [`Frustum::from_view_proj`], the view-projection, the occlusion switch
    /// and depth parameters) and the per-draw world AABBs, returning the draw
    /// count the dispatches cover. The uploads are queue-ordered ahead of the
    /// encoder's submit, like the renderer's other per-frame writes.
    fn write_inputs(
        &mut self,
        vp: Mat4,
        draws: &[(Aabb, u32)],
        occlude: bool,
        depth: Option<(u32, u32)>,
    ) -> usize {
        let count = draws.len().min(MAX_CULL_DRAWS);
        let frustum = Frustum::from_view_proj(vp);
        // Column-major reshape: `Mat4::m` is `[col * 4 + row]`, the uniform's
        // `[[f32; 4]; 4]` indexes `[col][row]` — the same bytes WGSL's
        // `mat4x4` expects.
        let vp_cols: [[f32; 4]; 4] = core::array::from_fn(|c| {
            [
                vp.m[c * 4],
                vp.m[c * 4 + 1],
                vp.m[c * 4 + 2],
                vp.m[c * 4 + 3],
            ]
        });
        let mut uniform = CullUniform {
            vp: vp_cols,
            planes: [[0.0; 4]; 6],
            draw_count: count as u32,
            compact: self.compact as u32,
            occlude: occlude as u32,
            depth_w: depth.map(|(w, _)| w).unwrap_or(0),
            depth_h: depth.map(|(_, h)| h).unwrap_or(0),
            z_scale: OCCLUSION_Z_SCALE,
            z_bias: OCCLUSION_Z_BIAS,
            z_margin: OCCLUSION_Z_MARGIN,
            max_footprint: OCCLUSION_MAX_FOOTPRINT,
            _pad: [0; 7],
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
        count
    }

    /// Record the cull for `vp` and the frame's draws into `encoder`: the
    /// frustum planes, the per-draw world AABBs and index counts, then one
    /// dispatch over `draws.len().min(MAX_CULL_DRAWS)` invocations. The
    /// occlusion flags are ignored (the `occlude` switch is off), so the pass
    /// is exactly the frustum-only path. Draws past the cap are not tested —
    /// the caller draws them directly.
    ///
    /// In compacted mode ([`GpuCull::set_compaction`]) a second dispatch —
    /// the single-workgroup prefix sum — follows in the same pass, so the
    /// compacted list is complete when the dispatch returns.
    pub fn record(&mut self, encoder: &mut wgpu::CommandEncoder, vp: Mat4, draws: &[(Aabb, u32)]) {
        let count = self.write_inputs(vp, draws, false, None);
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

    /// Record the occlusion half and the frustum cull for `vp` and the
    /// frame's draws into `encoder`, in one compute pass: the `occlude` entry
    /// (one workgroup per draw) tests each draw's AABB footprint against the
    /// depth resolve the bind group samples — which must already hold this
    /// frame's depth (the renderer's pre-pass wrote it earlier in the same
    /// encoder) — then the `cull` entry ANDs the flags into the frustum test.
    /// Compaction, when selected, follows in the same pass.
    pub fn record_with_occlusion(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        vp: Mat4,
        draws: &[(Aabb, u32)],
        depth_size: (u32, u32),
    ) {
        let count = self.write_inputs(vp, draws, true, Some(depth_size));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cull occlusion"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.bind_group, &[]);
        // Occlusion first: one workgroup per draw — the invocation count is
        // the draw count times the workgroup edge, so `gid.x / WG` recovers
        // the draw index.
        pass.set_pipeline(&self.occlusion_pipeline);
        compute::dispatch_workgroups(&mut pass, (count as u32) * self.workgroup, self.workgroup);
        // Then the frustum cull, reading the flags the entry above wrote
        // (dispatch order within a pass is the execution order).
        pass.set_pipeline(&self.pipeline);
        compute::dispatch_workgroups(&mut pass, count as u32, self.workgroup);
        if self.compact {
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

    /// The number of draws the last [`GpuCull::record_with_occlusion`] flagged
    /// occluded — the evidence count (`culled_by_occlusion`). A blocking
    /// readback of the flag buffer (at most [`MAX_CULL_DRAWS`] × 4 bytes);
    /// call it after the frame's submit so the copy sees the dispatches.
    #[must_use]
    pub fn read_occlusion_count(&self) -> u32 {
        if self.last_count == 0 {
            return 0;
        }
        let bytes = compute::readback(
            &self.device,
            &self.queue,
            &self.occ_flags,
            self.last_count as u64 * 4,
        );
        bytemuck::cast_slice::<u8, u32>(&bytes)
            .iter()
            .filter(|flag| **flag != 0)
            .count() as u32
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
    /// 224-byte uniform, 48-byte draw input, and 20-byte indirect records —
    /// byte-identical to wgpu 31's `DrawIndexedIndirectArgs` (the card's
    /// `u32 × 4` assumption corrected against the vendored source).
    #[test]
    fn cull_records_match_the_wgsl_and_wgpu_layouts() {
        // The WGSL side's mat4x4/vec4 fields and explicit pads put the uniform
        // at 224 bytes (64 vp + 96 planes + 44 scalars + 20 pad) and the draw
        // input at 48 (a `vec3` would re-align to 16).
        assert_eq!(size_of::<CullUniform>(), 224);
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
