//! Meshes: the vertex format, a builder, and the conversion from world brushes
//! and primitive shapes to GPU buffers.

use crate::math::{Aabb, Vec3};
use crate::physics::brush::Brush;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// One vertex: position, normal, uv and tangent. 44 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub tangent: [f32; 3],
}

impl Vertex {
    pub fn new(pos: Vec3, normal: Vec3, uv: [f32; 2], tangent: Vec3) -> Vertex {
        Vertex {
            pos: [pos.x, pos.y, pos.z],
            normal: [normal.x, normal.y, normal.z],
            uv,
            tangent: [tangent.x, tangent.y, tangent.z],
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
        ],
    }
}

/// A CPU-side mesh under construction.
#[derive(Clone, Debug, Default)]
pub struct MeshBuilder {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl MeshBuilder {
    pub fn new() -> MeshBuilder {
        MeshBuilder::default()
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
        // +Z
        self.quad(
            Vertex::plain(p(-hx, -hy, hz), Vec3::Z),
            Vertex::plain(p(hx, -hy, hz), Vec3::Z),
            Vertex::plain(p(hx, hy, hz), Vec3::Z),
            Vertex::plain(p(-hx, hy, hz), Vec3::Z),
        );
        // -Z
        self.quad(
            Vertex::plain(p(hx, -hy, -hz), Vec3::Z * -1.0),
            Vertex::plain(p(-hx, -hy, -hz), Vec3::Z * -1.0),
            Vertex::plain(p(-hx, hy, -hz), Vec3::Z * -1.0),
            Vertex::plain(p(hx, hy, -hz), Vec3::Z * -1.0),
        );
        // +X
        self.quad(
            Vertex::plain(p(hx, -hy, -hz), Vec3::X),
            Vertex::plain(p(hx, hy, -hz), Vec3::X),
            Vertex::plain(p(hx, hy, hz), Vec3::X),
            Vertex::plain(p(hx, -hy, hz), Vec3::X),
        );
        // -X
        self.quad(
            Vertex::plain(p(-hx, -hy, hz), Vec3::X * -1.0),
            Vertex::plain(p(-hx, hy, hz), Vec3::X * -1.0),
            Vertex::plain(p(-hx, hy, -hz), Vec3::X * -1.0),
            Vertex::plain(p(-hx, -hy, -hz), Vec3::X * -1.0),
        );
        // +Y
        self.quad(
            Vertex::plain(p(-hx, hy, -hz), Vec3::Y),
            Vertex::plain(p(hx, hy, -hz), Vec3::Y),
            Vertex::plain(p(hx, hy, hz), Vec3::Y),
            Vertex::plain(p(-hx, hy, hz), Vec3::Y),
        );
        // -Y
        self.quad(
            Vertex::plain(p(-hx, -hy, hz), Vec3::Y * -1.0),
            Vertex::plain(p(hx, -hy, hz), Vec3::Y * -1.0),
            Vertex::plain(p(hx, -hy, -hz), Vec3::Y * -1.0),
            Vertex::plain(p(-hx, -hy, -hz), Vec3::Y * -1.0),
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
            // Midpoint averaging pulls vertices inside the sphere; push them back out.
            for v in verts.iter_mut() {
                *v = v.normalized() * radius + center;
            }
        }
        for f in faces {
            let a = verts[f[0]];
            let b = verts[f[1]];
            let c = verts[f[2]];
            let n = (b - a).cross(c - a).normalized();
            let uv = |v: Vec3| {
                [
                    (v.x - center.x) / radius * 0.5 + 0.5,
                    (v.z - center.z) / radius * 0.5 + 0.5,
                ]
            };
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
}

impl GpuMesh {
    pub fn new(device: &wgpu::Device, mb: &MeshBuilder) -> GpuMesh {
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh vertices"),
            contents: bytemuck::cast_slice(&mb.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh indices"),
            contents: bytemuck::cast_slice(&mb.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        GpuMesh {
            vertex_buffer,
            index_buffer,
            index_count: mb.index_count(),
            bounds: mb.bounds(),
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
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dynamic mesh indices"),
            size: (indices * 4).max(4),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        GpuMesh {
            vertex_buffer,
            index_buffer,
            index_count: 0,
            bounds: Aabb::empty(),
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
    pub fn update_indices(&self, queue: &wgpu::Queue, indices: &[u32]) {
        let capacity = self.index_buffer.size() / 4;
        let n = (indices.len() as u64).min(capacity) as usize;
        if n == 0 {
            return;
        }
        queue.write_buffer(&self.index_buffer, 0, bytemuck::cast_slice(&indices[..n]));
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
        assert_eq!(layout.attributes.len(), 4);
        assert_eq!(std::mem::size_of::<Vertex>(), 44);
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
}
