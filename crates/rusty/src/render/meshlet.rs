//! Nanite-style meshlet clustering on the CPU: a greedy surface-area-splitting
//! pass groups triangles into clusters of at most `max_triangles`, then each
//! cluster gets a bounding sphere and a viewing cone. [`cull_clusters`] is the
//! pure-CPU reference the compute shader mirrors.

use crate::math::{Mat4, Vec2, Vec3};
use crate::render::camera::Frustum;
use crate::render::mesh::{MeshBuilder, Vertex};

/// One cluster: a contiguous range of the cluster's vertices and indices, its
/// bounding sphere, and the cone that approximates its viewing direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletCluster {
    /// First vertex of the cluster in [`MeshletData::vertex_buffer`].
    pub vertex_start: u32,
    /// Number of vertices the cluster owns.
    pub vertex_count: u32,
    /// First index of the cluster in [`MeshletData::index_buffer`].
    pub index_start: u32,
    /// Number of indices the cluster owns (always a multiple of 3).
    pub index_count: u32,
    /// Bounding sphere centre.
    pub center: Vec3,
    /// Bounding sphere radius; contains every vertex of the cluster.
    pub radius: f32,
    /// Unit cone axis, pointing from the apex towards the cluster.
    pub cone_axis: Vec3,
    /// Distance from the centre back along `-cone_axis` to the cone apex.
    pub cone_apex: f32,
}

/// The clustered mesh: clusters plus the remapped vertex and index buffers
/// they index into. Every cluster owns a contiguous, non-overlapping range of
/// both buffers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshletData {
    pub clusters: Vec<MeshletCluster>,
    pub vertex_buffer: Vec<Vertex>,
    pub index_buffer: Vec<u32>,
}

/// Triangle area, from the cross product of two edges.
fn triangle_area(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    (b - a).cross(c - a).length() * 0.5
}

fn vertex_pos(v: &Vertex) -> Vec3 {
    Vec3::new(v.pos[0], v.pos[1], v.pos[2])
}

/// Cluster a mesh into meshlets of at most `max_triangles` triangles each,
/// using a greedy surface-area-splitting pass, then compute each cluster's
/// bounding sphere and viewing cone.
///
/// The pass seeds each cluster with its largest-area unassigned triangle, then
/// grows it by repeatedly taking the unassigned triangle whose centroid is
/// closest to the cluster centroid. Triangles are re-emitted into the index
/// buffer in cluster order, so every cluster owns one contiguous range.
pub fn cluster(mesh: &MeshBuilder, max_triangles: u32) -> MeshletData {
    let max_triangles = max_triangles.max(1) as usize;
    let tri_count = mesh.indices.len() / 3;

    // Per-triangle geometry: area and centroid, indexed by triangle.
    let mut areas = Vec::with_capacity(tri_count);
    let mut centroids = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let ia = mesh.indices[t * 3] as usize;
        let ib = mesh.indices[t * 3 + 1] as usize;
        let ic = mesh.indices[t * 3 + 2] as usize;
        let (a, b, c) = (
            vertex_pos(&mesh.vertices[ia]),
            vertex_pos(&mesh.vertices[ib]),
            vertex_pos(&mesh.vertices[ic]),
        );
        areas.push(triangle_area(a, b, c));
        centroids.push((a + b + c) / 3.0);
    }

    // Greedy surface-area splitting.
    let mut assigned = vec![false; tri_count];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for _ in 0..tri_count {
        // Seed with the largest-area unassigned triangle.
        let seed = (0..tri_count).filter(|t| !assigned[*t]).max_by(|a, b| {
            areas[*a]
                .partial_cmp(&areas[*b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let Some(seed) = seed else { break };
        let mut group = vec![seed];
        assigned[seed] = true;
        while group.len() < max_triangles {
            let mut centroid = Vec3::ZERO;
            for &t in &group {
                centroid += centroids[t];
            }
            centroid = centroid / group.len() as f32;
            let next = (0..tri_count).filter(|t| !assigned[*t]).min_by(|a, b| {
                centroids[*a]
                    .dist_sq(centroid)
                    .partial_cmp(&centroids[*b].dist_sq(centroid))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            match next {
                Some(t) => {
                    group.push(t);
                    assigned[t] = true;
                }
                None => break,
            }
        }
        groups.push(group);
    }

    // Emit the buffers in cluster order and build the cluster records.
    let mesh_centre = mesh.bounds().center();
    let mut data = MeshletData::default();
    for group in groups {
        let vertex_start = data.vertex_buffer.len() as u32;
        let index_start = data.index_buffer.len() as u32;

        // Bounding sphere: centre of the cluster's vertex AABB, radius to the
        // furthest vertex.
        let mut lo = Vec3::ONE * f32::INFINITY;
        let mut hi = Vec3::ONE * f32::NEG_INFINITY;
        for &t in &group {
            for k in 0..3 {
                let p = vertex_pos(&mesh.vertices[mesh.indices[t * 3 + k] as usize]);
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        let center = (lo + hi) * 0.5;
        let mut radius = 0.0f32;
        for &t in &group {
            for k in 0..3 {
                let p = vertex_pos(&mesh.vertices[mesh.indices[t * 3 + k] as usize]);
                radius = radius.max(p.dist(center));
            }
        }

        // Viewing cone: axis points away from the mesh centre, apex sits behind
        // the cluster at a 60-degree aperture.
        let cone_axis = if (center - mesh_centre).length_sq() > 1e-8 {
            (center - mesh_centre).normalized()
        } else {
            Vec3::Z
        };
        let cone_apex = radius / (30.0f32.to_radians()).tan();

        // The vertex buffer advances three vertices per triangle; the index
        // triple must advance with it. Emitting the constant cluster base
        // here made every triangle of the cluster reference its seed
        // triangle — ranges stayed self-consistent (vertex_count ==
        // index_count), so only an index-coverage assertion catches it.
        let mut tri = vertex_start;
        for &t in &group {
            for k in 0..3 {
                data.vertex_buffer
                    .push(mesh.vertices[mesh.indices[t * 3 + k] as usize]);
            }
            data.index_buffer
                .extend_from_slice(&[tri, tri + 1, tri + 2]);
            tri += 3;
        }

        data.clusters.push(MeshletCluster {
            vertex_start,
            vertex_count: (group.len() * 3) as u32,
            index_start,
            index_count: (group.len() * 3) as u32,
            center,
            radius,
            cone_axis,
            cone_apex,
        });
    }
    data
}

/// GPU-side cull reference: given a view-projection, camera position and the
/// cluster list, return the visible cluster indices. A cluster survives when
/// its bounding sphere intersects the view frustum and it covers at least half
/// a screen pixel; the compute shader mirrors this test.
pub fn cull_clusters(clusters: &[MeshletCluster], vp: Mat4, _cam: Vec3, screen: Vec2) -> Vec<u32> {
    let frustum = Frustum::from_view_proj(vp);
    let mut visible = Vec::new();
    for (i, c) in clusters.iter().enumerate() {
        if !frustum.intersects_sphere(c.center, c.radius) {
            continue;
        }
        // Sub-pixel rejection: project the sphere radius into NDC. The
        // projection row length recovers P11 even when the view is rotated.
        let clip = vp.transform_point4(c.center);
        if clip.w <= 1e-6 {
            continue;
        }
        let p11 = Vec3::new(vp.at(1, 0), vp.at(1, 1), vp.at(1, 2)).length();
        let ndc_radius = c.radius * p11 / clip.w;
        if ndc_radius * 0.5 * screen.x.min(screen.y) < 0.5 {
            continue;
        }
        visible.push(i as u32);
    }
    visible
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::backend::Camera;

    /// A grid of `nx * ny * 2` triangles spread over the XZ plane, each with
    /// its own vertices, so clustering has real surface to split.
    fn grid_mesh(nx: usize, ny: usize) -> MeshBuilder {
        let mut mb = MeshBuilder::new();
        let cell = 16.0;
        for y in 0..ny {
            for x in 0..nx {
                let (x0, z0) = (x as f32 * cell, y as f32 * cell);
                let p = |dx: f32, dz: f32| Vec3::new(x0 + dx * cell, 0.0, z0 + dz * cell);
                mb.triangle(
                    Vertex::plain(p(0.0, 0.0), Vec3::Z),
                    Vertex::plain(p(1.0, 0.0), Vec3::Z),
                    Vertex::plain(p(1.0, 1.0), Vec3::Z),
                );
                mb.triangle(
                    Vertex::plain(p(0.0, 0.0), Vec3::Z),
                    Vertex::plain(p(1.0, 1.0), Vec3::Z),
                    Vertex::plain(p(0.0, 1.0), Vec3::Z),
                );
            }
        }
        mb
    }

    #[test]
    fn clustering_partitions_the_index_buffer() {
        let mesh = grid_mesh(25, 20); // 1000 triangles
        assert_eq!(mesh.index_count(), 3000);
        let data = cluster(&mesh, 64);
        assert!(!data.clusters.is_empty());
        // Every cluster holds at most max_triangles triangles.
        for c in &data.clusters {
            assert!(c.index_count <= 64 * 3, "cluster has {}", c.index_count);
            assert_eq!(c.index_count % 3, 0);
            assert_eq!(c.vertex_count, c.index_count);
        }
        // The clusters partition the index buffer exactly: contiguous, no
        // overlap, full coverage.
        let mut cursor = 0u32;
        for c in &data.clusters {
            assert_eq!(c.index_start, cursor, "gap or overlap at cluster");
            cursor += c.index_count;
        }
        assert_eq!(cursor, mesh.index_count(), "clusters do not cover the mesh");
        // The vertex buffer is partitioned the same way.
        let mut vcursor = 0u32;
        for c in &data.clusters {
            assert_eq!(c.vertex_start, vcursor);
            vcursor += c.vertex_count;
        }
        assert_eq!(vcursor, data.vertex_buffer.len() as u32);
        // Every cluster's bounding sphere contains its own vertices.
        for c in &data.clusters {
            for i in c.index_start..(c.index_start + c.index_count) {
                let p = vertex_pos(&data.vertex_buffer[data.index_buffer[i as usize] as usize]);
                assert!(
                    p.dist(c.center) <= c.radius + 1e-4,
                    "vertex outside sphere: {} > {}",
                    p.dist(c.center),
                    c.radius
                );
            }
        }
        // Index coverage: each cluster's indices must be exactly its own
        // vertex range as consecutive triangles. A constant per-cluster base
        // (every triangle referencing the cluster's seed) keeps
        // vertex_count == index_count and passes the assertions above,
        // while drawing one triangle per cluster — this is the assertion
        // that catches it.
        for c in &data.clusters {
            let mut seen = vec![false; c.vertex_count as usize];
            let mut tri = 0usize;
            for i in c.index_start..(c.index_start + c.index_count) {
                let idx = data.index_buffer[i as usize];
                let expected = c.vertex_start + tri as u32;
                assert_eq!(
                    idx,
                    expected,
                    "cluster index {} is {idx}, expected {expected}",
                    i - c.index_start
                );
                tri += 1;
                let off = (idx - c.vertex_start) as usize;
                assert!(off < seen.len(), "index {idx} outside the cluster");
                seen[off] = true;
            }
            assert!(seen.iter().all(|&s| s), "cluster vertices uncovered");
        }
    }

    #[test]
    fn cull_clusters_keeps_front_drops_back_and_outside() {
        let cam = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
        let vp = cam.view_proj();
        let screen = Vec2::new(1920.0, 1080.0);
        let front = MeshletCluster {
            vertex_start: 0,
            vertex_count: 3,
            index_start: 0,
            index_count: 3,
            center: Vec3::new(50.0, 0.0, 0.0),
            radius: 20.0,
            cone_axis: Vec3::X,
            cone_apex: 35.0,
        };
        let behind = MeshletCluster {
            center: Vec3::new(-50.0, 0.0, 0.0),
            ..front
        };
        let outside = MeshletCluster {
            center: Vec3::new(50.0, 5_000.0, 0.0),
            ..front
        };
        let visible = cull_clusters(&[front, behind, outside], vp, Vec3::ZERO, screen);
        assert_eq!(visible, vec![0], "only the front cluster survives");
    }
}
