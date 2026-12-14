//! Immediate-mode overlay: the HUD.
//!
//! The game pushes rectangles and text into a CPU vertex list every frame; the
//! overlay uploads it and draws it with an orthographic pixel-space pipeline
//! after the 3D scene has been composited.
//!
//! The drawing logic lives in [`OverlayCmds`] so it can be tested without a GPU;
//! [`Overlay`] owns the GPU resources and derefs to the command list.
//!
//! Beyond single-line [`OverlayCmds::text`] (which honours `\n`), lay-out and
//! alignment live in [`super::text_layout`] (`measure`/`wrap`/`layout`) and
//! are drawn here via [`OverlayCmds::text_block`] /
//! [`OverlayCmds::text_wrapped`]; immediate-mode widgets live in
//! [`super::ui`]. All of them emit through the same glyph path, so existing
//! callers' output is unchanged.

use super::text_layout::{Align, TextBlock, layout};
use crate::asset::font;
use crate::render::renderer::Renderer;
use bytemuck::{Pod, Zeroable};

/// One overlay vertex: pixel position, atlas uv, colour and glyph flag.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct OverlayVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub kind: f32,
    pub pad: [f32; 3],
}

impl OverlayVertex {
    fn quad(x: f32, y: f32, uv: [f32; 2], color: [f32; 4]) -> OverlayVertex {
        OverlayVertex {
            pos: [x, y],
            uv,
            color,
            kind: 0.0,
            pad: [0.0; 3],
        }
    }
    fn glyph(x: f32, y: f32, uv: [f32; 2], color: [f32; 4]) -> OverlayVertex {
        OverlayVertex {
            pos: [x, y],
            uv,
            color,
            kind: 1.0,
            pad: [0.0; 3],
        }
    }
}

fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<OverlayVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 8,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 16,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 32,
                shader_location: 3,
                format: wgpu::VertexFormat::Float32,
            },
        ],
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct OverlayParams {
    resolution: [f32; 2],
    pad: [f32; 2],
}

/// The CPU-side command list: rectangles and glyphs in pixel space.
#[derive(Clone, Debug)]
pub struct OverlayCmds {
    pub vertices: Vec<OverlayVertex>,
    pub indices: Vec<u32>,
    pub width: f32,
    pub height: f32,
    pub capacity_vertices: usize,
    pub capacity_indices: usize,
}

impl OverlayCmds {
    pub fn new(width: f32, height: f32) -> OverlayCmds {
        OverlayCmds {
            vertices: Vec::with_capacity(4096),
            indices: Vec::with_capacity(8192),
            width,
            height,
            capacity_vertices: 1 << 16,
            capacity_indices: 1 << 16,
        }
    }

    /// Start a new frame in pixel space with the origin at the top left.
    pub fn begin(&mut self, width: f32, height: f32) {
        self.vertices.clear();
        self.indices.clear();
        self.width = width;
        self.height = height;
    }

    pub fn width(&self) -> f32 {
        self.width
    }

    pub fn height(&self) -> f32 {
        self.height
    }

    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    pub fn vertex_count(&self) -> u32 {
        self.vertices.len() as u32
    }

    pub fn index_count(&self) -> u32 {
        self.indices.len() as u32
    }

    /// Filled rectangle.
    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [f32; 4]) {
        if self.vertices.len() + 4 > self.capacity_vertices {
            return;
        }
        let base = self.vertices.len() as u32;
        self.vertices
            .push(OverlayVertex::quad(x, y, [0.0, 0.0], color));
        self.vertices
            .push(OverlayVertex::quad(x + w, y, [1.0, 0.0], color));
        self.vertices
            .push(OverlayVertex::quad(x + w, y + h, [1.0, 1.0], color));
        self.vertices
            .push(OverlayVertex::quad(x, y + h, [0.0, 1.0], color));
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Four thin rectangles forming an outline.
    pub fn rect_outline(&mut self, x: f32, y: f32, w: f32, h: f32, t: f32, color: [f32; 4]) {
        self.rect(x, y, w, t, color);
        self.rect(x, y + h - t, w, t, color);
        self.rect(x, y + t, t, h - 2.0 * t, color);
        self.rect(x + w - t, y + t, t, h - 2.0 * t, color);
    }

    /// A horizontal meter: a dark track plus a filled portion.
    #[allow(clippy::too_many_arguments)] // A meter is one rectangle pair; a rect struct would not read better.
    pub fn bar(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        fill: f32,
        color: [f32; 4],
        back: [f32; 4],
    ) {
        self.rect(x, y, w, h, back);
        self.rect(x, y, w * fill.clamp(0.0, 1.0), h, color);
    }

    /// Text at a baseline-left position. Returns the width consumed.
    pub fn text(
        &mut self,
        x: f32,
        mut y: f32,
        s: &str,
        scale: f32,
        color: [f32; 4],
        spacing: f32,
    ) -> f32 {
        let mut pen = x;
        for ch in s.chars() {
            if ch == '\n' {
                pen = x;
                y += font::CELL_H as f32 * scale;
                continue;
            }
            let uv = font::uv_for(ch);
            // The UV span already covers one whole cell, so the on-screen width
            // is just the cell width times the scale.
            let gw = font::CELL_W as f32 * scale;
            let gh = font::CELL_H as f32 * scale;
            if self.vertices.len() + 4 <= self.capacity_vertices {
                let base = self.vertices.len() as u32;
                let x0 = pen;
                let y0 = y;
                self.vertices
                    .push(OverlayVertex::glyph(x0, y0, [uv.u0, uv.v0], color));
                self.vertices
                    .push(OverlayVertex::glyph(x0 + gw, y0, [uv.u1, uv.v0], color));
                self.vertices.push(OverlayVertex::glyph(
                    x0 + gw,
                    y0 + gh,
                    [uv.u1, uv.v1],
                    color,
                ));
                self.vertices
                    .push(OverlayVertex::glyph(x0, y0 + gh, [uv.u0, uv.v1], color));
                self.indices.extend_from_slice(&[
                    base,
                    base + 1,
                    base + 2,
                    base,
                    base + 2,
                    base + 3,
                ]);
            }
            pen += uv.advance * scale + spacing;
        }
        pen - x - spacing
    }

    /// Text centred on `cx`.
    pub fn text_centered(
        &mut self,
        cx: f32,
        y: f32,
        s: &str,
        scale: f32,
        color: [f32; 4],
        spacing: f32,
    ) {
        let w = font::text_width(s, scale, spacing);
        self.text(cx - w * 0.5, y, s, scale, color, spacing);
    }

    /// Text right-aligned to `x`.
    pub fn text_right(
        &mut self,
        x: f32,
        y: f32,
        s: &str,
        scale: f32,
        color: [f32; 4],
        spacing: f32,
    ) {
        let w = font::text_width(s, scale, spacing);
        self.text(x - w, y, s, scale, color, spacing);
    }

    /// Text with a one-pixel shadow, for readability over bright geometry.
    pub fn text_shadowed(
        &mut self,
        x: f32,
        y: f32,
        s: &str,
        scale: f32,
        color: [f32; 4],
        spacing: f32,
    ) {
        let shadow = [0.0, 0.0, 0.0, color[3] * 0.7];
        self.text(x + 1.0, y + 1.0, s, scale, shadow, spacing);
        self.text(x, y, s, scale, color, spacing);
    }

    pub fn text_centered_shadowed(
        &mut self,
        cx: f32,
        y: f32,
        s: &str,
        scale: f32,
        color: [f32; 4],
        spacing: f32,
    ) {
        let w = font::text_width(s, scale, spacing);
        self.text_shadowed(cx - w * 0.5, y, s, scale, color, spacing);
    }

    pub fn text_right_shadowed(
        &mut self,
        x: f32,
        y: f32,
        s: &str,
        scale: f32,
        color: [f32; 4],
        spacing: f32,
    ) {
        let w = font::text_width(s, scale, spacing);
        self.text_shadowed(x - w, y, s, scale, color, spacing);
    }

    /// Draw a laid-out [`TextBlock`]: each line is aligned inside the
    /// block's width box anchored at `x` (`Left`: `x`; `Center`:
    /// `x + (block.width - line_width) * 0.5`; `Right`:
    /// `x + block.width - line_width`), lines advance by
    /// `font::CELL_H * scale`, and text goes through the same glyph path as
    /// [`OverlayCmds::text`].
    ///
    /// Returns the height consumed — `lines * CELL_H * scale`, equal to
    /// `block.height` for blocks from [`layout`] at this scale — so callers
    /// can stack the next block directly underneath. An empty-string block
    /// (one empty line) draws nothing and returns one line height; a block
    /// with no lines at all draws nothing and returns 0.
    #[allow(clippy::too_many_arguments)]
    pub fn text_block(
        &mut self,
        x: f32,
        y: f32,
        block: &TextBlock,
        scale: f32,
        color: [f32; 4],
        spacing: f32,
        align: Align,
    ) -> f32 {
        let line_h = font::CELL_H as f32 * scale;
        let mut cy = y;
        for line in &block.lines {
            let lw = font::text_width(line, scale, spacing);
            let lx = match align {
                Align::Left => x,
                Align::Center => x + (block.width - lw) * 0.5,
                Align::Right => x + block.width - lw,
            };
            self.text(lx, cy, line, scale, color, spacing);
            cy += line_h;
        }
        cy - y
    }

    /// Wrap `s` to `max_width` (see [`super::text_layout::wrap`]) and draw
    /// the result aligned inside that width box at `x`; returns the height
    /// consumed, as [`OverlayCmds::text_block`].
    #[allow(clippy::too_many_arguments)]
    pub fn text_wrapped(
        &mut self,
        x: f32,
        y: f32,
        max_width: f32,
        s: &str,
        scale: f32,
        color: [f32; 4],
        spacing: f32,
        align: Align,
    ) -> f32 {
        let block = layout(s, Some(max_width), scale, spacing);
        self.text_block(x, y, &block, scale, color, spacing, align)
    }

    /// Crosshair: four ticks and a centre dot.
    pub fn crosshair(&mut self, cx: f32, cy: f32, size: f32, gap: f32, color: [f32; 4]) {
        let t = 2.0;
        self.rect(cx - size, cy - t * 0.5, size - gap, t, color);
        self.rect(cx + gap, cy - t * 0.5, size - gap, t, color);
        self.rect(cx - t * 0.5, cy - size, t, size - gap, color);
        self.rect(cx - t * 0.5, cy + gap, t, size - gap, color);
        self.rect(cx - 1.0, cy - 1.0, 2.0, 2.0, color);
    }
}

/// The GPU-backed HUD renderer.
pub struct Overlay {
    pub cmds: OverlayCmds,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    capacity_vertices: u64,
    capacity_indices: u64,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    params: wgpu::Buffer,
}

impl std::ops::Deref for Overlay {
    type Target = OverlayCmds;
    fn deref(&self) -> &OverlayCmds {
        &self.cmds
    }
}

impl std::ops::DerefMut for Overlay {
    fn deref_mut(&mut self) -> &mut OverlayCmds {
        &mut self.cmds
    }
}

impl Overlay {
    /// Build the overlay pipeline against the renderer's font atlas.
    pub fn new(renderer: &Renderer) -> Overlay {
        let device = &renderer.gpu.device;
        let capacity_vertices = 1u64 << 16;
        let capacity_indices = 1u64 << 16;

        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay vertices"),
            size: capacity_vertices * std::mem::size_of::<OverlayVertex>() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay indices"),
            size: capacity_indices * 4,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay params"),
            size: std::mem::size_of::<OverlayParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("overlay layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("overlay"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&renderer.font_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&renderer.font_sampler),
                },
            ],
        });

        // One shader module for both stages — the same file, as everywhere
        // else — and the renderer's pipeline cache, so the HUD's compilation
        // lands in the serialized blob too.
        let overlay_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("overlay shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "shaders/overlay.wgsl"
            ))),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("overlay layout"),
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: 0,
                }),
            ),
            vertex: wgpu::VertexState {
                module: &overlay_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(vertex_layout())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &overlay_module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: renderer.gpu.surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: renderer.pipeline_cache.as_ref(),
        });

        Overlay {
            cmds: OverlayCmds::new(0.0, 0.0),
            vertex_buffer,
            index_buffer,
            capacity_vertices,
            capacity_indices,
            pipeline,
            bind_group,
            params,
        }
    }

    /// Upload and draw. Called after the composite pass, into the same target.
    pub fn draw(&mut self, renderer: &mut Renderer, target: &wgpu::TextureView) {
        if self.cmds.vertices.is_empty() {
            return;
        }
        let device = renderer.gpu.device.clone();
        let queue = renderer.gpu.queue.clone();

        queue.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&OverlayParams {
                resolution: [self.cmds.width, self.cmds.height],
                pad: [0.0, 0.0],
            }),
        );
        let vertex_count = self
            .cmds
            .vertices
            .len()
            .min(self.capacity_vertices as usize);
        let index_count = self.cmds.indices.len().min(self.capacity_indices as usize);
        queue.write_buffer(
            &self.vertex_buffer,
            0,
            bytemuck::cast_slice(&self.cmds.vertices[..vertex_count]),
        );
        queue.write_buffer(
            &self.index_buffer,
            0,
            bytemuck::cast_slice(&self.cmds.indices[..index_count]),
        );

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("overlay encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..index_count as u32, 0, 0..1);
        }
        queue.submit([encoder.finish()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_vertex_is_48_bytes() {
        assert_eq!(std::mem::size_of::<OverlayVertex>(), 48);
        let layout = vertex_layout();
        assert_eq!(layout.array_stride, 48);
        assert_eq!(layout.attributes.len(), 4);
    }

    #[test]
    fn rect_emits_two_triangles() {
        let mut o = OverlayCmds::new(800.0, 600.0);
        o.rect(10.0, 20.0, 30.0, 40.0, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(o.vertices.len(), 4);
        assert_eq!(o.indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(o.vertices[0].pos, [10.0, 20.0]);
        assert_eq!(o.vertices[2].pos, [40.0, 60.0]);
        assert_eq!(o.vertices[0].kind, 0.0);
        assert_eq!(o.width(), 800.0);
        assert_eq!(o.height(), 600.0);
    }

    #[test]
    fn text_emits_one_glyph_per_character() {
        let mut o = OverlayCmds::new(800.0, 600.0);
        let w = o.text(0.0, 0.0, "AB", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0);
        assert_eq!(o.vertices.len(), 8);
        assert!(w > 0.0);
        assert!(o.vertices.iter().all(|v| v.kind == 1.0));
        let before = o.vertices.len();
        o.text(0.0, 0.0, "A\nB", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0);
        assert_eq!(o.vertices.len(), before + 8);
    }

    #[test]
    fn bar_fill_is_clamped() {
        let mut o = OverlayCmds::new(800.0, 600.0);
        o.bar(
            0.0,
            0.0,
            100.0,
            8.0,
            2.0,
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        );
        assert_eq!(o.vertices.len(), 8);
        // The fill is clamped to the full track width.
        assert_eq!(o.vertices[5].pos, [100.0, 0.0]);
        let mut o2 = OverlayCmds::new(800.0, 600.0);
        o2.bar(
            0.0,
            0.0,
            100.0,
            8.0,
            -1.0,
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        );
        assert_eq!(o2.vertices[5].pos, [0.0, 0.0]);
    }

    #[test]
    fn capacity_is_respected() {
        let mut o = OverlayCmds::new(800.0, 600.0);
        o.capacity_vertices = 8;
        for _ in 0..10 {
            o.rect(0.0, 0.0, 1.0, 1.0, [1.0, 1.0, 1.0, 1.0]);
        }
        assert_eq!(o.vertices.len(), 8);
    }

    #[test]
    fn crosshair_is_five_rects() {
        let mut o = OverlayCmds::new(800.0, 600.0);
        o.crosshair(400.0, 300.0, 10.0, 4.0, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(o.vertices.len(), 20);
    }

    #[test]
    fn text_block_aligns_lines_within_the_box() {
        use crate::asset::font;
        use crate::render::text_layout::{Align, layout};
        // Block box is as wide as "ABCD"; the short line "A" sits at the
        // box's left, centre and right under the three alignments.
        let block = layout("ABCD\nA", None, 1.0, 0.0);
        let short_w = font::text_width("A", 1.0, 0.0);
        let cases = [
            (Align::Left, 100.0),
            (Align::Center, 100.0 + (block.width - short_w) * 0.5),
            (Align::Right, 100.0 + block.width - short_w),
        ];
        for (align, want_x) in cases {
            let mut o = OverlayCmds::new(800.0, 600.0);
            let h = o.text_block(100.0, 10.0, &block, 1.0, [1.0; 4], 0.0, align);
            assert_eq!(h, 2.0 * font::CELL_H as f32, "two lines consumed");
            // First line starts at the box edge under every alignment
            // (it is the widest line); the second line's first glyph is
            // vertex 4 * 4 = 16 (4 glyphs x 4 vertices on line one).
            assert_eq!(o.vertices[0].pos[0], 100.0);
            assert_eq!(o.vertices[16].pos[0], want_x, "{align:?} short line x");
            assert_eq!(o.vertices[16].pos[1], 10.0 + font::CELL_H as f32);
        }
    }

    #[test]
    fn text_wrapped_wraps_and_returns_height() {
        use crate::asset::font;
        use crate::render::text_layout::Align;
        let mut o = OverlayCmds::new(800.0, 600.0);
        let max = font::text_width("aa bb", 1.0, 0.0);
        let h = o.text_wrapped(0.0, 0.0, max, "aa bb cc", 1.0, [1.0; 4], 0.0, Align::Left);
        assert_eq!(h, 2.0 * font::CELL_H as f32);
        // "aa bb" + "cc" = 7 glyphs, 4 vertices each.
        assert_eq!(o.vertices.len(), 28);
    }

    #[test]
    fn text_block_empty_string_draws_nothing_returns_line_height() {
        use crate::asset::font;
        use crate::render::text_layout::{Align, TextBlock, layout};
        let mut o = OverlayCmds::new(800.0, 600.0);
        let block = layout("", None, 1.0, 0.0);
        let h = o.text_block(5.0, 7.0, &block, 1.0, [1.0; 4], 0.0, Align::Left);
        assert_eq!(o.vertices.len(), 0);
        assert_eq!(h, font::CELL_H as f32);
        // A hand-built block with no lines at all consumes nothing.
        let none = TextBlock {
            lines: Vec::new(),
            width: 0.0,
            height: 0.0,
        };
        assert_eq!(
            o.text_block(0.0, 0.0, &none, 1.0, [1.0; 4], 0.0, Align::Center),
            0.0
        );
        assert_eq!(o.vertices.len(), 0);
    }

    #[test]
    fn begin_clears() {
        let mut o = OverlayCmds::new(800.0, 600.0);
        o.rect(0.0, 0.0, 1.0, 1.0, [1.0, 1.0, 1.0, 1.0]);
        assert!(!o.is_empty());
        o.begin(1024.0, 768.0);
        assert!(o.is_empty());
        assert_eq!(o.width(), 1024.0);
    }
}
