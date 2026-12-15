//! Meshes: the vertex format, a builder, and the conversion from world brushes
//! and primitive shapes to GPU buffers.

use crate::math::{Aabb, Vec3};
use crate::physics::brush::Brush;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// One vertex: position, normal, uv, tangent and vertex colour. 60 bytes.
///
/// The colour defaults to white at every construction site, so meshes built
/// without it multiply the albedo by one — the pre-attribute frames stay
/// byte-identical.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub tangent: [f32; 3],
    pub color: [f32; 4],
}

impl Vertex {
    pub fn new(pos: Vec3, normal: Vec3, uv: [f32; 2], tangent: Vec3) -> Vertex {
        Vertex {
            pos: [pos.x, pos.y, pos.z],
            normal: [normal.x, normal.y, normal.z],
            uv,
            tangent: [tangent.x, tangent.y, tangent.z],
            color: [1.0, 1.0, 1.0, 1.0],
        }
    }

    /// A vertex with an explicit colour, multiplied into the albedo by the
    /// scene shader. glTF `COLOR_0` arrives here.
    pub fn colored(
        pos: Vec3,
        normal: Vec3,
        uv: [f32; 2],
        tangent: Vec3,
        color: [f32; 4],
    ) -> Vertex {
        Vertex {
            color,
            ..Vertex::new(pos, normal, uv, tangent)
        }
    }

    /// A vertex with a zero tangent, used by the untextured passes.
    pub fn plain(pos: Vec3, normal: Vec3) -> Vertex {
        Vertex::new(pos, normal, [0.0, 0.0], Vec3::X)
    }
}

/// The GPU layout matching [`Vertex`].
pub fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 24,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 32,
                shader_location: 3,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 44,
                shader_location: 4,
                format: wgpu::VertexFormat::Float32x4,
            },
        ],
    }
}

/// Floats in one GPU skinning record (`render::anim::GpuSkin`'s rest input
/// and skinned output share this packing): four `vec4<f32>` —
/// `a = (pos.xyz, 0)`, `b = (normal.xyz, 0)`, `c = (uv.xy, tangent.xy)`,
/// `d = (tangent.z, color.rgb)`. Colour alpha is not carried; the skinned
/// vertex layout exposes colour as `Float32x3`, so the shader's `vec4`
/// colour reads alpha 1.0.
pub const SKIN_RECORD_FLOATS: usize = 16;

/// Bytes in one GPU skinning record (see [`SKIN_RECORD_FLOATS`]).
pub const SKIN_STRIDE: u64 = 64;

/// The GPU layout matching the skinning record ([`SKIN_STRIDE`] bytes):
/// the same shader locations as [`vertex_layout`], at the record's packed
/// offsets — pos `Float32x3`@0 (`a.xyz`), normal `Float32x3`@16 (`b.xyz`),
/// uv `Float32x2`@32 (`c.xy`), tangent `Float32x3`@40 (`c.zw`, `d.x`) and
/// colour `Float32x3`@52 (`d.yzw`; alpha reads 1.0, see
/// [`SKIN_RECORD_FLOATS`]). Used by the renderer's skinned pipelines, which
/// draw a [`crate::render::anim::GpuSkin`] output buffer with no CPU
/// readback.
pub fn skinned_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: SKIN_STRIDE,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 16,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 32,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 40,
                shader_location: 3,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 52,
                shader_location: 4,
                format: wgpu::VertexFormat::Float32x3,
            },
        ],
    }
}

/// World units one texture repeat covers when the caller does not choose.
///
/// It sits in the middle of the range [`TexId::world_tile`] reports, so a mesh
/// built without thinking about tiling lands at a plausible scale rather than
/// stretching one repeat over the whole surface.
pub const DEFAULT_UV_TILE: f32 = 128.0;

/// A CPU-side mesh under construction.
#[derive(Clone, Debug)]
pub struct MeshBuilder {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// World units per texture repeat, used by [`MeshBuilder::box_at`] and
    /// [`MeshBuilder::ico`] to lay UVs out in world space.
    pub uv_tile: f32,
}

impl Default for MeshBuilder {
    fn default() -> MeshBuilder {
        MeshBuilder {
            vertices: Vec::new(),
            indices: Vec::new(),
            uv_tile: DEFAULT_UV_TILE,
        }
    }
}

impl MeshBuilder {
    pub fn new() -> MeshBuilder {
        MeshBuilder::default()
    }

    /// Set the world units one texture repeat covers.
    #[must_use]
    pub fn with_uv_tile(mut self, tile: f32) -> MeshBuilder {
        self.uv_tile = if tile > 1e-4 { tile } else { DEFAULT_UV_TILE };
        self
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

    /// Add a triangle. Returns the index of its first vertex.
    pub fn triangle(&mut self, a: Vertex, b: Vertex, c: Vertex) -> u32 {
        let base = self.vertices.len() as u32;
        self.vertices.push(a);
        self.vertices.push(b);
        self.vertices.push(c);
        self.indices.push(base);
        self.indices.push(base + 1);
        self.indices.push(base + 2);
        base
    }

    /// Add a quad as two counter-clockwise triangles, given four corners in order.
    pub fn quad(&mut self, a: Vertex, b: Vertex, c: Vertex, d: Vertex) {
        let base = self.vertices.len() as u32;
        self.vertices.extend_from_slice(&[a, b, c, d]);
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Add an axis-aligned box centred on the origin with the given half extents.
    pub fn box_at(&mut self, center: Vec3, half: Vec3) {
        let (cx, cy, cz) = (center.x, center.y, center.z);
        let (hx, hy, hz) = (half.x, half.y, half.z);
        let p = |x: f32, y: f32, z: f32| Vec3::new(cx + x, cy + y, cz + z);
        // Each face is UV-mapped from world space onto the plane it lies in, so
        // a texture repeats at a constant world scale no matter how big the box
        // is. `Vertex::plain` leaves UV at the origin, which made every box
        // sample a single texel and read as a flat colour.
        let tile = self.uv_tile;
        let uv = |v: Vec3, axis: u32| match axis {
            0 => [v.y / tile, v.z / tile], // +-X
            1 => [v.x / tile, v.z / tile], // +-Y
            _ => [v.x / tile, v.y / tile], // +-Z
        };
        // The tangent is the direction U increases in, which is the same axis
        // the UV takes its first component from.
        let face = |pos: Vec3, normal: Vec3, axis: u32| {
            let tangent = if axis == 0 { Vec3::Y } else { Vec3::X };
            Vertex::new(pos, normal, uv(pos, axis), tangent)
        };
        // +Z
        self.quad(
            face(p(-hx, -hy, hz), Vec3::Z, 2),
            face(p(hx, -hy, hz), Vec3::Z, 2),
            face(p(hx, hy, hz), Vec3::Z, 2),
            face(p(-hx, hy, hz), Vec3::Z, 2),
        );
        // -Z
        self.quad(
            face(p(hx, -hy, -hz), Vec3::Z * -1.0, 2),
            face(p(-hx, -hy, -hz), Vec3::Z * -1.0, 2),
            face(p(-hx, hy, -hz), Vec3::Z * -1.0, 2),
            face(p(hx, hy, -hz), Vec3::Z * -1.0, 2),
        );
        // +X
        self.quad(
            face(p(hx, -hy, -hz), Vec3::X, 0),
            face(p(hx, hy, -hz), Vec3::X, 0),
            face(p(hx, hy, hz), Vec3::X, 0),
            face(p(hx, -hy, hz), Vec3::X, 0),
        );
        // -X
        self.quad(
            face(p(-hx, -hy, hz), Vec3::X * -1.0, 0),
            face(p(-hx, hy, hz), Vec3::X * -1.0, 0),
            face(p(-hx, hy, -hz), Vec3::X * -1.0, 0),
            face(p(-hx, -hy, -hz), Vec3::X * -1.0, 0),
        );
        // +Y
        self.quad(
            face(p(-hx, hy, -hz), Vec3::Y, 1),
            face(p(hx, hy, -hz), Vec3::Y, 1),
            face(p(hx, hy, hz), Vec3::Y, 1),
            face(p(-hx, hy, hz), Vec3::Y, 1),
        );
        // -Y
        self.quad(
            face(p(-hx, -hy, hz), Vec3::Y * -1.0, 1),
            face(p(hx, -hy, hz), Vec3::Y * -1.0, 1),
            face(p(hx, -hy, -hz), Vec3::Y * -1.0, 1),
            face(p(-hx, -hy, -hz), Vec3::Y * -1.0, 1),
        );
    }

    /// Add a unit cube spanning -0.5..0.5, scaled by `scale`.
    pub fn cube(&mut self, center: Vec3, scale: Vec3) {
        self.box_at(center, scale * 0.5);
    }

    /// Add an octahedron-ish sphere proxy used for projectiles and items.
    pub fn ico(&mut self, center: Vec3, radius: f32, subdivisions: u32) {
        let t = 0.5 + 0.5 * std::f32::consts::GOLDEN_RATIO;
        let mut verts = vec![
            Vec3::new(-1.0, t, 0.0),
            Vec3::new(1.0, t, 0.0),
            Vec3::new(-1.0, -t, 0.0),
            Vec3::new(1.0, -t, 0.0),
            Vec3::new(0.0, -1.0, t),
            Vec3::new(0.0, 1.0, t),
            Vec3::new(0.0, -1.0, -t),
            Vec3::new(0.0, 1.0, -t),
            Vec3::new(t, 0.0, -1.0),
            Vec3::new(t, 0.0, 1.0),
            Vec3::new(-t, 0.0, -1.0),
            Vec3::new(-t, 0.0, 1.0),
        ]
        .into_iter()
        .map(|v| v.normalized() * radius + center)
        .collect::<Vec<_>>();
        let mut faces = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        for _ in 0..subdivisions {
            let mut next = Vec::new();
            let mut midpoints = std::collections::HashMap::new();
            let mid =
                |a: usize,
                 b: usize,
                 verts: &mut Vec<Vec3>,
                 map: &mut std::collections::HashMap<(usize, usize), usize>| {
                    let key = if a < b { (a, b) } else { (b, a) };
                    if let Some(i) = map.get(&key) {
                        return *i;
                    }
                    let v = (verts[a] + verts[b]) * 0.5;
                    verts.push(v);
                    let i = verts.len() - 1;
                    map.insert(key, i);
                    i
                };
            for f in &faces {
                let a = mid(f[0], f[1], &mut verts, &mut midpoints);
                let b = mid(f[1], f[2], &mut verts, &mut midpoints);
                let c = mid(f[2], f[0], &mut verts, &mut midpoints);
                next.push([f[0], a, c]);
                next.push([f[1], b, a]);
                next.push([f[2], c, b]);
                next.push([a, b, c]);
            }
            faces = next;
            // Midpoint averaging pulls vertices inside the sphere; push them
            // back out along the direction from the centre — normalising the
            // world position would collapse every off-origin sphere.
            for v in verts.iter_mut() {
                let d = *v - center;
                if d.length() > 1e-6 {
                    *v = center + d.normalized() * radius;
                }
            }
        }
        for f in faces {
            let a = verts[f[0]];
            let b = verts[f[1]];
            let c = verts[f[2]];
            let n = (b - a).cross(c - a).normalized();
            // World-space tiling, so a large sphere repeats its texture instead
            // of stretching one repeat across it.
            let tile = self.uv_tile;
            let uv = |v: Vec3| [v.x / tile, v.z / tile];
            self.triangle(
                Vertex::new(a, n, uv(a), Vec3::X),
                Vertex::new(b, n, uv(b), Vec3::X),
                Vertex::new(c, n, uv(c), Vec3::X),
            );
        }
    }

    /// Add a camera-facing quad of the given size at `center`.
    pub fn billboard(&mut self, center: Vec3, right: Vec3, up: Vec3, size: Vec2ish) {
        let r = right * size.0 * 0.5;
        let u = up * size.1 * 0.5;
        let n = r.cross(u).normalized();
        let a = center - r - u;
        let b = center + r - u;
        let c = center + r + u;
        let d = center - r + u;
        self.quad(
            Vertex::new(a, n, [0.0, 1.0], right),
            Vertex::new(b, n, [1.0, 1.0], right),
            Vertex::new(c, n, [1.0, 0.0], right),
            Vertex::new(d, n, [0.0, 0.0], right),
        );
    }

    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::empty();
        for v in &self.vertices {
            b.merge_point(Vec3::new(v.pos[0], v.pos[1], v.pos[2]));
        }
        b
    }
}

/// A tiny (x, y) pair used by [`MeshBuilder::billboard`].
pub struct Vec2ish(pub f32, pub f32);

/// Turn a brush into a mesh, with world-space planar UVs scaled by the material.
pub fn brush_mesh(b: &Brush, texture_tile: f32) -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    for plane in &b.planes {
        // Collect the vertices lying on this plane.
        let mut on: Vec<Vec3> = Vec::new();
        for v in &b.verts {
            if plane.signed_distance(*v).abs() < 1e-3
                && !on.iter().any(|o| (*o - *v).length_sq() < 1e-6)
            {
                on.push(*v);
            }
        }
        if on.len() < 3 {
            continue;
        }
        // Sort the coplanar vertices around the plane normal so the fan is convex.
        let center = on.iter().fold(Vec3::ZERO, |a, v| a + *v) / on.len() as f32;
        let n = plane.normal;
        let tangent = if n.z.abs() > 0.99 {
            Vec3::X
        } else {
            n.cross(Vec3::Z).normalized()
        };
        let bitangent = n.cross(tangent).normalized();
        on.sort_by(|a, c| {
            let aa = (*a - center)
                .dot(tangent)
                .atan2((*a - center).dot(bitangent));
            let cc = (*c - center)
                .dot(tangent)
                .atan2((*c - center).dot(bitangent));
            aa.partial_cmp(&cc).unwrap_or(std::cmp::Ordering::Equal)
        });
        let uv = |v: Vec3| {
            [
                v.dot(tangent) / texture_tile,
                v.dot(bitangent) / texture_tile,
            ]
        };
        for i in 1..(on.len() - 1) {
            let a = on[0];
            let c = on[i];
            let d = on[i + 1];
            mb.triangle(
                Vertex::new(a, n, uv(a), tangent),
                Vertex::new(c, n, uv(c), tangent),
                Vertex::new(d, n, uv(d), tangent),
            );
        }
    }
    mb
}

/// A mesh ready for the GPU.
pub struct GpuMesh {
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
    pub bounds: Aabb,
    /// CPU-side mirror of the uploaded triangle geometry, for the
    /// renderer's ray-tracing path (`render::rt`) to build bottom-level
    /// acceleration structures from. The vectors track what the GPU buffers
    /// hold (the same capacity clip the uploads apply); a dynamic mesh is
    /// empty until its caller uploads. Kept because the BLAS build is
    /// CPU-side and the GPU buffers are not readable back cheaply.
    pub cpu_positions: Vec<[f32; 3]>,
    pub cpu_indices: Vec<u32>,
    /// True when `vertex_buffer` is a [`crate::render::anim::GpuSkin`]
    /// compute output (the 64-byte skin record, drawn through the renderer's
    /// skinned pipelines — see [`skinned_vertex_layout`]). Set only by
    /// `Renderer::add_skinned_mesh`; every other constructor leaves it
    /// false. A skinned mesh's CPU mirror is empty (the geometry lives on
    /// the GPU), so the ray-tracing path contributes nothing for it.
    pub skinned: bool,
}

impl GpuMesh {
    pub fn new(device: &wgpu::Device, mb: &MeshBuilder) -> GpuMesh {
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh vertices"),
            contents: bytemuck::cast_slice(&mb.vertices),
            // STORAGE rides along for the mesh-shader draw path
            // (`render::meshpass`), whose stages read the geometry from a
            // storage binding; the raster path's usage is unchanged, so its
            // pixels are unaffected by the extra flag.
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh indices"),
            contents: bytemuck::cast_slice(&mb.indices),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::STORAGE,
        });
        GpuMesh {
            vertex_buffer,
            index_buffer,
            index_count: mb.index_count(),
            bounds: mb.bounds(),
            cpu_positions: mb.vertices.iter().map(|v| v.pos).collect(),
            cpu_indices: mb.indices.clone(),
            skinned: false,
        }
    }

    /// A mesh with headroom for per-frame updates: a vertex buffer sized for
    /// `vertices` vertices and an index buffer sized for `indices` indices, both
    /// writable every frame, with `index_count` starting at zero. The caller
    /// fills the buffers with [`GpuMesh::update_vertices`] and
    /// [`GpuMesh::update_indices`] each frame and sets `index_count` to the
    /// number of indices actually drawn. This is the same dynamic pattern the
    /// overlay uses for its quad buffer.
    pub fn dynamic(device: &wgpu::Device, vertices: u64, indices: u64) -> GpuMesh {
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dynamic mesh vertices"),
            size: (vertices * std::mem::size_of::<Vertex>() as u64).max(4),
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dynamic mesh indices"),
            size: (indices * 4).max(4),
            usage: wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        GpuMesh {
            vertex_buffer,
            index_buffer,
            index_count: 0,
            bounds: Aabb::empty(),
            cpu_positions: Vec::new(),
            cpu_indices: Vec::new(),
            skinned: false,
        }
    }

    /// Rewrite the vertex buffer. Silently drops vertices that do not fit.
    pub fn update_vertices(&mut self, queue: &wgpu::Queue, vertices: &[Vertex]) {
        let stride = std::mem::size_of::<Vertex>() as u64;
        let capacity = self.vertex_buffer.size() / stride;
        let n = (vertices.len() as u64).min(capacity) as usize;
        if n == 0 {
            return;
        }
        queue.write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&vertices[..n]));
        // Keep the CPU mirror in step with what was uploaded.
        self.cpu_positions.clear();
        self.cpu_positions
            .extend(vertices[..n].iter().map(|v| v.pos));
        // Keep `bounds` in step with what was uploaded. A dynamic mesh that
        // reports an empty box is invisible to the shadow frustum fit, so its
        // geometry casts nothing and nothing says so.
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in &vertices[..n] {
            for k in 0..3 {
                lo[k] = lo[k].min(v.pos[k]);
                hi[k] = hi[k].max(v.pos[k]);
            }
        }
        self.bounds = crate::math::Aabb::new(
            crate::math::Vec3::new(lo[0], lo[1], lo[2]),
            crate::math::Vec3::new(hi[0], hi[1], hi[2]),
        );
    }

    /// Rewrite the index buffer. Silently drops indices that do not fit.
    ///
    /// Takes `&mut self` because the CPU mirror of the geometry (for the
    /// ray-tracing path's BLAS build) is rewritten with the upload.
    pub fn update_indices(&mut self, queue: &wgpu::Queue, indices: &[u32]) {
        let capacity = self.index_buffer.size() / 4;
        let n = (indices.len() as u64).min(capacity) as usize;
        if n == 0 {
            return;
        }
        queue.write_buffer(&self.index_buffer, 0, bytemuck::cast_slice(&indices[..n]));
        // Keep the CPU mirror in step with what was uploaded.
        self.cpu_indices.clear();
        self.cpu_indices.extend_from_slice(&indices[..n]);
    }

    /// Set how many indices are drawn.
    pub fn set_index_count(&mut self, count: u32) {
        self.index_count = count;
    }

    /// The vertex capacity, in vertices.
    pub fn vertex_capacity(&self) -> u64 {
        self.vertex_buffer.size() / std::mem::size_of::<Vertex>() as u64
    }

    /// The index capacity, in indices.
    pub fn index_capacity(&self) -> u64 {
        self.index_buffer.size() / 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::texture::TexId;
    use crate::physics::brush::{box_brush, wedge, yaw_box};

    #[test]
    fn vertex_layout_matches_the_struct() {
        let layout = vertex_layout();
        assert_eq!(layout.array_stride, std::mem::size_of::<Vertex>() as u64);
        assert_eq!(layout.attributes.len(), 5);
        assert_eq!(std::mem::size_of::<Vertex>(), 60);
        // The colour attribute: offset 44, location 4, Float32x4.
        let color = layout
            .attributes
            .iter()
            .find(|a| a.shader_location == 4)
            .expect("colour attribute");
        assert_eq!(color.offset, 44);
        assert_eq!(color.format, wgpu::VertexFormat::Float32x4);
    }

    /// The skinned layout matches the 64-byte skin record packing
    /// (`a` pos, `b` normal, `c` uv/tangent.xy, `d` tangent.z/colour.rgb):
    /// stride, constant and attribute offsets/formats are pinned, and the
    /// regular layout is untouched.
    #[test]
    fn skinned_vertex_layout_matches_the_skin_record() {
        assert_eq!(SKIN_RECORD_FLOATS, 16);
        assert_eq!(SKIN_STRIDE, 64);
        assert_eq!(SKIN_STRIDE, (SKIN_RECORD_FLOATS * 4) as u64);
        let layout = skinned_vertex_layout();
        assert_eq!(layout.array_stride, SKIN_STRIDE);
        assert_eq!(layout.attributes.len(), 5);
        let expected: [(u32, u64, wgpu::VertexFormat); 5] = [
            (0, 0, wgpu::VertexFormat::Float32x3),
            (1, 16, wgpu::VertexFormat::Float32x3),
            (2, 32, wgpu::VertexFormat::Float32x2),
            (3, 40, wgpu::VertexFormat::Float32x3),
            (4, 52, wgpu::VertexFormat::Float32x3),
        ];
        for attr in layout.attributes {
            let want = expected
                .iter()
                .find(|(loc, _, _)| *loc == attr.shader_location)
                .expect("known shader location");
            assert_eq!(attr.offset, want.1, "location {}", attr.shader_location);
            assert_eq!(attr.format, want.2, "location {}", attr.shader_location);
        }
        // The record's field lanes, in floats: pos 0..3 (a), normal 4..7
        // (b), uv 8..10 (c.xy), tangent 10..13 (c.z, c.w, d.x), colour
        // 13..16 (d.yzw). The attribute byte offsets above are those lanes
        // times four.
        assert_eq!(vertex_layout().array_stride, 60);
    }

    /// The colour attribute defaults to white at every construction site:
    /// `new`, `plain` and the explicit `colored`.
    #[test]
    fn vertex_colour_defaults_to_white() {
        assert_eq!(
            Vertex::new(Vec3::ZERO, Vec3::Z, [0.0, 0.0], Vec3::X).color,
            [1.0, 1.0, 1.0, 1.0]
        );
        assert_eq!(
            Vertex::plain(Vec3::ZERO, Vec3::Z).color,
            [1.0, 1.0, 1.0, 1.0]
        );
        let v = Vertex::colored(
            Vec3::ZERO,
            Vec3::Z,
            [0.0, 0.0],
            Vec3::X,
            [0.25, 0.5, 0.75, 1.0],
        );
        assert_eq!(v.color, [0.25, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn builder_counts_match() {
        let mut mb = MeshBuilder::new();
        mb.box_at(Vec3::ZERO, Vec3::ONE);
        assert_eq!(mb.vertex_count(), 24);
        assert_eq!(mb.index_count(), 36);
        let b = mb.bounds();
        assert_eq!(b.min, Vec3::new(-1.0, -1.0, -1.0));
        assert_eq!(b.max, Vec3::ONE);
    }

    #[test]
    fn quad_and_triangle_emit_correct_indices() {
        let mut mb = MeshBuilder::new();
        mb.triangle(
            Vertex::plain(Vec3::ZERO, Vec3::Z),
            Vertex::plain(Vec3::X, Vec3::Z),
            Vertex::plain(Vec3::Y, Vec3::Z),
        );
        assert_eq!(mb.indices, vec![0, 1, 2]);
        let mut mb2 = MeshBuilder::new();
        mb2.quad(
            Vertex::plain(Vec3::ZERO, Vec3::Z),
            Vertex::plain(Vec3::X, Vec3::Z),
            Vertex::plain(Vec3::ONE, Vec3::Z),
            Vertex::plain(Vec3::Y, Vec3::Z),
        );
        assert_eq!(mb2.indices, vec![0, 1, 2, 0, 2, 3]);
    }

    #[test]
    fn ico_is_a_closed_sphere_proxy() {
        let mut mb = MeshBuilder::new();
        mb.ico(Vec3::ZERO, 8.0, 1);
        assert!(mb.vertex_count() > 40);
        // Every vertex sits exactly on the sphere.
        for v in &mb.vertices {
            let p = Vec3::new(v.pos[0], v.pos[1], v.pos[2]);
            assert!((p.length() - 8.0).abs() < 0.01, "r = {}", p.length());
        }
        let b = mb.bounds();
        assert!(b.min.x < -7.0 && b.max.x > 7.0);
    }

    /// An off-origin ico with subdivisions must keep every vertex on its own
    /// sphere. The pushback step used to normalize the world position instead
    /// of the direction from the centre, collapsing any sphere away from the
    /// origin into a clump near `center.normalized() * radius + center`.
    #[test]
    fn ico_subdivided_stays_on_its_sphere() {
        let center = Vec3::new(700.0, 250.0, 120.0);
        let radius = 50.0;
        let mut mb = MeshBuilder::new();
        mb.ico(center, radius, 2);
        // subdiv 2: 20 base faces quadrupled twice = 320 triangles, each
        // emitting its own three vertices.
        assert_eq!(mb.vertex_count() as usize, 320 * 3);
        assert_eq!(mb.index_count() as usize, 320 * 3);
        assert!(!mb.is_empty());
        for v in &mb.vertices {
            let p = Vec3::new(v.pos[0], v.pos[1], v.pos[2]);
            let r = (p - center).length();
            assert!(
                (r - radius).abs() < 0.01,
                "vertex {:?} sits {} from the centre",
                p,
                r
            );
        }
        // On-sphere alone does not catch the clump: the buggy pushback still
        // lands vertices at distance `radius` from the centre, just bunched
        // into a cone around `center.normalized()`. The mesh must surround
        // the centre and span the sphere.
        let b = mb.bounds();
        for (axis, lo, hi, c) in [
            ("x", b.min.x, b.max.x, center.x),
            ("y", b.min.y, b.max.y, center.y),
            ("z", b.min.z, b.max.z, center.z),
        ] {
            assert!(
                lo < c,
                "{axis}: mesh does not reach below the centre ({lo} < {c})"
            );
            assert!(
                hi > c,
                "{axis}: mesh does not reach above the centre ({hi} > {c})"
            );
            assert!(
                hi - lo > radius,
                "{axis}: spread {} is far below the diameter, the mesh is clumped",
                hi - lo
            );
        }
        // Every index references a valid vertex.
        assert!(mb.indices.iter().all(|&i| (i as usize) < mb.vertices.len()));
    }

    /// The origin-centred path is the one existing tests exercise; it must not
    /// change. First base vertex (-1, t, 0).normalized() * radius is the first
    /// emitted vertex (face [0, 11, 5]).
    #[test]
    fn ico_origin_centered_unchanged() {
        let t = 0.5 + 0.5 * std::f32::consts::GOLDEN_RATIO;
        let radius = 8.0;
        let mut mb = MeshBuilder::new();
        mb.ico(Vec3::ZERO, radius, 1);
        assert_eq!(mb.vertex_count() as usize, 80 * 3);
        for v in &mb.vertices {
            let p = Vec3::new(v.pos[0], v.pos[1], v.pos[2]);
            assert!((p.length() - radius).abs() < 0.01, "r = {}", p.length());
        }
        let expected = Vec3::new(-1.0, t, 0.0).normalized() * radius;
        let got = Vec3::new(
            mb.vertices[0].pos[0],
            mb.vertices[0].pos[1],
            mb.vertices[0].pos[2],
        );
        assert!(
            (got - expected).length() < 1e-5,
            "first vertex {got:?} vs {expected:?}"
        );
    }

    /// The subdivisions = 0 path is untouched by subdivision: 20 faces, 60
    /// vertices, all on the sphere — off-origin or not.
    #[test]
    fn ico_subdiv0_unchanged() {
        let center = Vec3::new(700.0, 250.0, 120.0);
        let radius = 50.0;
        let mut mb = MeshBuilder::new();
        mb.ico(center, radius, 0);
        assert_eq!(mb.vertex_count() as usize, 60);
        for v in &mb.vertices {
            let p = Vec3::new(v.pos[0], v.pos[1], v.pos[2]);
            assert!(
                ((p - center).length() - radius).abs() < 0.01,
                "r = {}",
                (p - center).length()
            );
        }
    }

    #[test]
    fn brush_mesh_covers_every_face() {
        let b = box_brush(
            Vec3::ZERO,
            Vec3::new(64.0, 64.0, 64.0),
            TexId::ConcreteWall,
            0,
        );
        let mb = brush_mesh(&b, 64.0);
        // Six faces, each split into two triangles.
        assert_eq!(mb.index_count(), 12 * 3, "indices {}", mb.index_count());
        assert_eq!(mb.vertex_count(), 12 * 3);
        let bounds = mb.bounds();
        assert_eq!(bounds.min, Vec3::ZERO);
        assert_eq!(bounds.max, Vec3::new(64.0, 64.0, 64.0));
    }

    #[test]
    fn brush_mesh_uv_scales_with_the_texture_tile() {
        let b = box_brush(
            Vec3::ZERO,
            Vec3::new(128.0, 128.0, 128.0),
            TexId::ConcreteWall,
            0,
        );
        let one = brush_mesh(&b, 128.0);
        let two = brush_mesh(&b, 64.0);
        // Halving the tile doubles the uv range.
        let max_uv = |mb: &MeshBuilder| {
            mb.vertices
                .iter()
                .map(|v| v.uv[0].max(v.uv[1]))
                .fold(0.0f32, f32::max)
        };
        assert!((max_uv(&two) / max_uv(&one) - 2.0).abs() < 0.01);
    }

    #[test]
    fn brush_mesh_handles_rotated_and_sloped_brushes() {
        let y = yaw_box(
            Vec3::ZERO,
            Vec3::new(32.0, 32.0, 32.0),
            0.6,
            TexId::MetalPlate,
            1,
        );
        let my = brush_mesh(&y, 64.0);
        assert_eq!(my.index_count(), 12 * 3);

        let w = wedge(
            Vec3::ZERO,
            Vec3::new(64.0, 64.0, 32.0),
            0.0,
            Vec3::X,
            TexId::Rock,
            2,
        );
        let mw = brush_mesh(&w, 64.0);
        // The wedge has a bottom, a high side, two trapezoid sides and the ramp:
        // eight triangles. The low side degenerates to an edge and is skipped.
        assert_eq!(mw.index_count(), 8 * 3, "wedge faces {}", mw.index_count());
        let b = mw.bounds();
        assert!(b.max.z > 30.0);
        assert!(b.min.z < -30.0);
    }

    #[test]
    fn billboard_faces_the_camera() {
        let mut mb = MeshBuilder::new();
        mb.billboard(Vec3::ZERO, Vec3::X, Vec3::Y, Vec2ish(4.0, 2.0));
        assert_eq!(mb.index_count(), 6);
        let b = mb.bounds();
        assert!((b.max.x - 2.0).abs() < 1e-4, "{:?}", b);
        assert!((b.max.y - 1.0).abs() < 1e-4, "{:?}", b);
    }
}
#[cfg(test)]
mod dynamic_tests {
    use super::*;

    /// Build a test device, holding the crate's GPU lock for as long as the
    /// caller keeps it. This helper opens its own wgpu instance rather than
    /// going through `Engine::new`, so it has to take the lock itself; without
    /// it these tests ran concurrently with the engine's and segfaulted under
    /// lavapipe.
    fn device() -> (
        std::sync::MutexGuard<'static, ()>,
        wgpu::Device,
        wgpu::Queue,
    ) {
        let _gpu = crate::testsupport::gpu_lock();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("test device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .expect("device");
        // The guard is returned, not dropped here, so the caller holds the lock
        // for as long as it uses the device.
        (_gpu, device, queue)
    }

    #[test]
    fn dynamic_mesh_has_writable_buffers_and_zero_count() {
        let (_gpu, device, _queue) = device();
        let mesh = GpuMesh::dynamic(&device, 64, 192);
        assert_eq!(mesh.vertex_capacity(), 64);
        assert_eq!(mesh.index_capacity(), 192);
        assert_eq!(mesh.index_count, 0);
        assert!(mesh.bounds.is_empty());
        assert!(
            mesh.vertex_buffer
                .usage()
                .contains(wgpu::BufferUsages::COPY_DST)
        );
        assert!(
            mesh.index_buffer
                .usage()
                .contains(wgpu::BufferUsages::COPY_DST)
        );
    }

    #[test]
    fn dynamic_mesh_updates_and_clamps() {
        let (_gpu, device, queue) = device();
        let mut mesh = GpuMesh::dynamic(&device, 4, 6);
        let vertices: Vec<Vertex> = (0..10)
            .map(|i| Vertex::plain(Vec3::new(i as f32, 0.0, 0.0), Vec3::Z))
            .collect();
        // Writing more vertices than fit must not panic; it clips.
        mesh.update_vertices(&queue, &vertices);
        let indices: Vec<u32> = (0..10).collect();
        mesh.update_indices(&queue, &indices);
        mesh.set_index_count(6);
        assert_eq!(mesh.index_count, 6);
        // Empty writes are no-ops.
        mesh.update_vertices(&queue, &[]);
        mesh.update_indices(&queue, &[]);
        assert_eq!(mesh.index_count, 6);
    }

    #[test]
    fn dynamic_mesh_zero_sized_buffers_are_still_valid() {
        let (_gpu, device, _queue) = device();
        let mesh = GpuMesh::dynamic(&device, 0, 0);
        // The buffers are padded to four bytes so wgpu accepts them, which
        // reads back as one vertex and one index of headroom.
        assert!(mesh.vertex_capacity() <= 1);
        assert!(mesh.index_capacity() <= 1);
        assert_eq!(mesh.index_count, 0);
    }

    #[test]
    fn cpu_geometry_mirrors_the_uploads() {
        let (_gpu, device, queue) = device();
        // A static mesh mirrors the builder's geometry at construction.
        let mut mb = MeshBuilder::new();
        mb.box_at(Vec3::ZERO, Vec3::ONE * 2.0);
        let mesh = GpuMesh::new(&device, &mb);
        assert_eq!(mesh.cpu_positions.len(), mb.vertices.len());
        assert_eq!(mesh.cpu_indices, mb.indices);
        // A dynamic mesh starts empty and mirrors each upload, clipped to
        // what fits — the same clip the GPU write applies.
        let mut dyn_mesh = GpuMesh::dynamic(&device, 4, 6);
        assert!(dyn_mesh.cpu_positions.is_empty());
        assert!(dyn_mesh.cpu_indices.is_empty());
        let vertices: Vec<Vertex> = (0..10)
            .map(|i| Vertex::plain(Vec3::new(i as f32, 0.0, 0.0), Vec3::Z))
            .collect();
        dyn_mesh.update_vertices(&queue, &vertices);
        assert_eq!(dyn_mesh.cpu_positions.len(), 4, "clipped to capacity");
        assert_eq!(dyn_mesh.cpu_positions[3], vertices[3].pos);
        let indices: Vec<u32> = (0..10).collect();
        dyn_mesh.update_indices(&queue, &indices);
        assert_eq!(dyn_mesh.cpu_indices.len(), 6, "clipped to capacity");
        // Empty writes are no-ops and leave the mirror alone.
        dyn_mesh.update_vertices(&queue, &[]);
        dyn_mesh.update_indices(&queue, &[]);
        assert_eq!(dyn_mesh.cpu_positions.len(), 4);
        assert_eq!(dyn_mesh.cpu_indices.len(), 6);
    }
}

/// Boxes and spheres must carry real UVs, not the origin.
#[cfg(test)]
mod uv_tests {
    use super::*;

    /// A mesh whose every vertex sits at UV (0,0) samples one texel and reads
    /// as a flat colour. `Vertex::plain` used to leave UV there and `box_at`
    /// built all six faces with it, so every box in the engine was flat.
    #[test]
    fn a_box_maps_every_face_to_spread_uvs() {
        let mb = MeshBuilder::new().with_uv_tile(64.0);
        let mut b = mb.clone();
        b.box_at(Vec3::ZERO, Vec3::new(32.0, 32.0, 32.0));
        assert_eq!(b.vertices.len(), 24, "six quads");

        let u: Vec<f32> = b.vertices.iter().map(|v| v.uv[0]).collect();
        let v: Vec<f32> = b.vertices.iter().map(|v| v.uv[1]).collect();
        assert!(
            u.iter().any(|x| *x != 0.0),
            "every U is zero, so the box samples one texel"
        );
        assert!(
            v.iter().any(|x| *x != 0.0),
            "every V is zero, so the box samples one texel"
        );

        // A 64-unit box over a 64-unit tile spans exactly one repeat per face,
        // so the coordinates reach +-0.5 in world units per tile.
        let max_u = u.iter().cloned().fold(0.0f32, f32::max);
        assert!(
            max_u > 0.4 && max_u < 0.6,
            "the UV span should be about one tile, got {max_u}"
        );
    }

    /// The tile size scales the UVs: doubling it halves the repeat distance.
    #[test]
    fn the_tile_size_scales_the_uv_spacing() {
        let uv_at = |tile: f32| {
            let mut b = MeshBuilder::new().with_uv_tile(tile);
            b.box_at(Vec3::ZERO, Vec3::ONE * 64.0);
            b.vertices.iter().map(|v| v.uv[0]).fold(0.0f32, f32::max)
        };
        let fine = uv_at(64.0);
        let coarse = uv_at(128.0);
        assert!(
            (fine - coarse * 2.0).abs() < 1e-3,
            "doubling the tile should halve the UV, got {fine} vs {coarse}"
        );
    }

    /// A sphere tiles in world space rather than stretching one repeat over it.
    #[test]
    fn a_sphere_uvs_tile_in_world_space() {
        let mut b = MeshBuilder::new().with_uv_tile(32.0);
        b.ico(Vec3::ZERO, 16.0, 1);
        assert!(!b.vertices.is_empty());
        let u: Vec<f32> = b.vertices.iter().map(|v| v.uv[0]).collect();
        assert!(
            u.iter().any(|x| *x < -0.1) && u.iter().any(|x| *x > 0.1),
            "the sphere's UVs should straddle zero in world space"
        );
    }

    /// A zero or negative tile falls back rather than dividing by it.
    #[test]
    fn a_degenerate_tile_size_falls_back() {
        assert_eq!(
            MeshBuilder::new().with_uv_tile(0.0).uv_tile,
            DEFAULT_UV_TILE
        );
        assert_eq!(
            MeshBuilder::new().with_uv_tile(-5.0).uv_tile,
            DEFAULT_UV_TILE
        );
        assert_eq!(MeshBuilder::new().with_uv_tile(96.0).uv_tile, 96.0);
    }
}

/// The builder primitives and the accessors the higher-level helpers rest on.
#[cfg(test)]
mod primitive_tests {
    use super::*;

    #[test]
    fn plain_leaves_uv_at_the_origin() {
        let v = Vertex::plain(Vec3::new(1.0, 2.0, 3.0), Vec3::Z);
        assert_eq!(v.uv, [0.0, 0.0], "plain is the no-UV constructor");
        assert_eq!(v.pos, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn a_triangle_is_three_vertices_and_one_index_triple() {
        let mut mb = MeshBuilder::new();
        let base = mb.triangle(
            Vertex::plain(Vec3::ZERO, Vec3::Z),
            Vertex::plain(Vec3::X, Vec3::Z),
            Vertex::plain(Vec3::Y, Vec3::Z),
        );
        assert_eq!(base, 0);
        assert_eq!(mb.vertex_count(), 3);
        assert_eq!(mb.index_count(), 3);
        assert_eq!(mb.indices, vec![0, 1, 2]);
    }

    #[test]
    fn a_quad_is_two_triangles_sharing_the_diagonal() {
        let mut mb = MeshBuilder::new();
        mb.quad(
            Vertex::plain(Vec3::ZERO, Vec3::Z),
            Vertex::plain(Vec3::X, Vec3::Z),
            Vertex::plain(Vec3::ONE, Vec3::Z),
            Vertex::plain(Vec3::Y, Vec3::Z),
        );
        assert_eq!(mb.vertex_count(), 4);
        assert_eq!(mb.index_count(), 6, "two triangles");
        // Both triangles start at the quad's first corner.
        assert_eq!(mb.indices[0], 0);
        assert_eq!(mb.indices[3], 0);
    }

    #[test]
    fn bounds_cover_every_vertex() {
        let mut mb = MeshBuilder::new();
        assert!(mb.is_empty());
        assert!(mb.bounds().is_empty(), "an empty builder has an empty box");

        mb.box_at(Vec3::new(10.0, 20.0, 30.0), Vec3::ONE * 5.0);
        let b = mb.bounds();
        assert_eq!(b.min, Vec3::new(5.0, 15.0, 25.0));
        assert_eq!(b.max, Vec3::new(15.0, 25.0, 35.0));
        assert!(!mb.is_empty());
        assert_eq!(mb.vertex_count() as usize, mb.vertices.len());
        assert_eq!(mb.index_count() as usize, mb.indices.len());
    }

    #[test]
    fn a_billboard_is_a_quad_facing_along_right_cross_up() {
        let mut mb = MeshBuilder::new();
        mb.billboard(Vec3::ZERO, Vec3::X, Vec3::Y, Vec2ish(10.0, 20.0));
        assert_eq!(mb.vertex_count(), 4);
        // right x up is +Z, so the quad faces the camera in a Z-up world.
        let n = Vec3::new(
            mb.vertices[0].normal[0],
            mb.vertices[0].normal[1],
            mb.vertices[0].normal[2],
        );
        assert!((n - Vec3::Z).length() < 1e-4, "normal is {n:?}");
        // The corners span the requested size.
        let b = mb.bounds();
        assert!((b.max.x - b.min.x - 10.0).abs() < 1e-3);
        assert!((b.max.y - b.min.y - 20.0).abs() < 1e-3);
    }

    #[test]
    fn a_cube_is_six_times_a_box_at() {
        let mut a = MeshBuilder::new();
        a.cube(Vec3::ZERO, Vec3::ONE * 4.0);
        let mut b = MeshBuilder::new();
        b.box_at(Vec3::ZERO, Vec3::ONE * 2.0);
        assert_eq!(a.vertices.len(), b.vertices.len(), "cube halves the extent");
    }
}
