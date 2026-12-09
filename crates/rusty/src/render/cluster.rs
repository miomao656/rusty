//! Clustered forward lighting: the screen is split into an `xy_tiles` x
//! `xy_tiles` tile grid per depth slice, and lights are culled into the
//! clusters whose screen volumes they overlap.

use crate::math::{Aabb, Mat4, Vec3, Vec4};

/// Depth range the cluster grid spans, in view-space distance. Slices are
/// distributed logarithmically across it.
const CLUSTER_NEAR: f32 = 1.0;
const CLUSTER_FAR: f32 = 10_000.0;

/// Tunables for the cluster grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterSettings {
    /// Number of depth slices.
    pub z_slices: u32,
    /// Tiles per screen axis; the grid is `xy_tiles` squared per slice.
    pub xy_tiles: u32,
    /// Cap on the lights stored per cluster.
    pub max_lights_per_cluster: u32,
}

impl Default for ClusterSettings {
    fn default() -> ClusterSettings {
        ClusterSettings {
            z_slices: 16,
            xy_tiles: 16,
            max_lights_per_cluster: 128,
        }
    }
}

/// Map a view-space depth (positive distance in front of the camera) to a
/// slice index, logarithmically distributed between [`CLUSTER_NEAR`] and
/// [`CLUSTER_FAR`].
fn depth_to_slice(view_z: f32, z_slices: u32) -> u32 {
    let z = view_z.clamp(CLUSTER_NEAR, CLUSTER_FAR);
    let t = (z.ln() - CLUSTER_NEAR.ln()) / (CLUSTER_FAR.ln() - CLUSTER_NEAR.ln());
    (t * z_slices as f32)
        .floor()
        .clamp(0.0, z_slices as f32 - 1.0) as u32
}

/// The view-space depth range of slice `slice`, as (near, far).
fn slice_depths(slice: u32, z_slices: u32) -> (f32, f32) {
    let span = (CLUSTER_FAR.ln() - CLUSTER_NEAR.ln()) / z_slices as f32;
    let lo = CLUSTER_NEAR.ln() + span * slice as f32;
    let hi = lo + span;
    (lo.exp(), hi.exp())
}

/// The clustered-lighting grid for one screen resolution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterGrid {
    pub settings: ClusterSettings,
    pub width: u32,
    pub height: u32,
}

impl ClusterGrid {
    pub fn new(settings: ClusterSettings, width: u32, height: u32) -> ClusterGrid {
        ClusterGrid {
            settings,
            width: width.max(1),
            height: height.max(1),
        }
    }

    /// Clusters per depth slice.
    fn tiles_per_slice(&self) -> u32 {
        self.settings.xy_tiles * self.settings.xy_tiles
    }

    /// Cluster index for a screen pixel at depth `view_z` (positive distance
    /// in front of the camera).
    pub fn cluster_index(&self, x: u32, y: u32, view_z: f32) -> u32 {
        let tx = ((x as f32 * self.settings.xy_tiles as f32) / self.width as f32)
            .floor()
            .clamp(0.0, self.settings.xy_tiles as f32 - 1.0) as u32;
        let ty = ((y as f32 * self.settings.xy_tiles as f32) / self.height as f32)
            .floor()
            .clamp(0.0, self.settings.xy_tiles as f32 - 1.0) as u32;
        let slice = depth_to_slice(view_z, self.settings.z_slices);
        slice * self.tiles_per_slice() + ty * self.settings.xy_tiles + tx
    }

    /// Total clusters.
    pub fn cluster_count(&self) -> u32 {
        self.settings.z_slices * self.tiles_per_slice()
    }

    /// The world-space AABB of a cluster, for light culling: the four screen
    /// corners of the cluster's tile, unprojected at the slice's near and far
    /// depths.
    pub fn cluster_bounds(&self, index: u32, vp: Mat4, cam: Vec3) -> Aabb {
        let per_slice = self.tiles_per_slice();
        let slice = index / per_slice;
        let local = index % per_slice;
        let tx = local % self.settings.xy_tiles;
        let ty = local / self.settings.xy_tiles;
        let (z0, z1) = slice_depths(slice, self.settings.z_slices);

        // The projection's last column, which the view matrix cannot touch:
        // P22 and P23. A view-space point at depth z on the tile corner maps
        // to the clip point (ndc_x * z, ndc_y * z, -P22 * z + P23, z), which
        // the inverse view-projection unprojects to world space.
        let inv_vp = vp.inverse();
        let p22 = vp.at(2, 3);
        let p23 = vp.at(3, 3);
        let mut bounds = Aabb::empty();
        for &z in &[z0, z1] {
            for corner in [(0u32, 0u32), (1, 0), (0, 1), (1, 1)] {
                let cx = tx + corner.0;
                let cy = ty + corner.1;
                // NDC of the tile corner.
                let ndc_x = (cx as f32 * 2.0) / self.settings.xy_tiles as f32 - 1.0;
                let ndc_y = (cy as f32 * 2.0) / self.settings.xy_tiles as f32 - 1.0;
                let clip = Vec4::new(ndc_x * z, ndc_y * z, -p22 * z + p23, z);
                let world = inv_vp * clip;
                let w = if world.w.abs() > 1e-8 { world.w } else { 1.0 };
                bounds.merge_point(Vec3::new(world.x / w, world.y / w, world.z / w));
            }
        }
        let _ = cam;
        bounds
    }

    /// Cull a list of light positions/radii against the grid; returns
    /// (cluster_index, light_index) pairs. A light is marked into every
    /// cluster whose tile and slice range its sphere overlaps; lights behind
    /// the camera are dropped.
    pub fn cull_lights(
        &self,
        lights: &[(Vec3, f32)],
        vp: Mat4,
        _inv_vp: Mat4,
        _cam: Vec3,
    ) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        // The projection row lengths recover P00 and P11 even when the view is
        // rotated; the view matrix's rows are unit vectors.
        let p00 = Vec3::new(vp.at(0, 0), vp.at(0, 1), vp.at(0, 2)).length();
        let p11 = Vec3::new(vp.at(1, 0), vp.at(1, 1), vp.at(1, 2)).length();
        for (li, &(pos, radius)) in lights.iter().enumerate() {
            let clip = vp.transform_point4(pos);
            if clip.w <= 1e-6 {
                continue; // behind the camera
            }
            // For this projection the clip w is exactly the view-space depth.
            let depth = clip.w;
            if depth < CLUSTER_NEAR - radius || depth > CLUSTER_FAR + radius {
                continue; // outside the grid's depth range
            }
            // NDC extent of the light sphere.
            let ndc_x = clip.x / clip.w;
            let ndc_y = clip.y / clip.w;
            let extent_x = radius * p00 / depth;
            let extent_y = radius * p11 / depth;
            let min_x = ndc_x - extent_x;
            let max_x = ndc_x + extent_x;
            let min_y = ndc_y - extent_y;
            let max_y = ndc_y + extent_y;
            if max_x < -1.0 || min_x > 1.0 || max_y < -1.0 || min_y > 1.0 {
                continue; // entirely off screen
            }
            let slice0 = depth_to_slice((depth - radius).max(CLUSTER_NEAR), self.settings.z_slices);
            let slice1 = depth_to_slice((depth + radius).min(CLUSTER_FAR), self.settings.z_slices);
            let tx0 = (((min_x * 0.5 + 0.5) * self.settings.xy_tiles as f32)
                .floor()
                .clamp(0.0, self.settings.xy_tiles as f32 - 1.0)) as u32;
            let tx1 = (((max_x * 0.5 + 0.5) * self.settings.xy_tiles as f32)
                .ceil()
                .clamp(0.0, self.settings.xy_tiles as f32 - 1.0)) as u32;
            let ty0 = (((min_y * 0.5 + 0.5) * self.settings.xy_tiles as f32)
                .floor()
                .clamp(0.0, self.settings.xy_tiles as f32 - 1.0)) as u32;
            let ty1 = (((max_y * 0.5 + 0.5) * self.settings.xy_tiles as f32)
                .ceil()
                .clamp(0.0, self.settings.xy_tiles as f32 - 1.0)) as u32;
            for slice in slice0..=slice1 {
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        out.push((
                            slice * self.tiles_per_slice() + ty * self.settings.xy_tiles + tx,
                            li as u32,
                        ));
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::backend::Camera;

    fn grid() -> ClusterGrid {
        ClusterGrid::new(ClusterSettings::default(), 64, 64)
    }

    #[test]
    fn cluster_index_stays_in_range() {
        let g = grid();
        let depths = [
            1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0, 10_000.0,
        ];
        for &z in &depths {
            for y in 0..64 {
                for x in 0..64 {
                    let idx = g.cluster_index(x, y, z);
                    assert!(
                        idx < g.cluster_count(),
                        "index {idx} out of range at {x},{y},{z}"
                    );
                }
            }
        }
        assert_eq!(g.cluster_count(), 16 * 16 * 16);
    }

    #[test]
    fn cull_lights_marks_the_owning_cluster_only() {
        let cam = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
        let vp = cam.view_proj();
        let inv_vp = vp.inverse();
        let g = grid();
        // A light 50 units in front of the camera, dead centre.
        let light_pos = Vec3::new(50.0, 0.0, 0.0);
        let pairs = g.cull_lights(&[(light_pos, 8.0)], vp, inv_vp, Vec3::ZERO);
        assert!(!pairs.is_empty(), "the light should land in some cluster");
        // The cluster the light's own screen position maps to is present.
        let own = g.cluster_index(32, 32, 50.0);
        assert!(
            pairs.contains(&(own, 0)),
            "light cluster {own} missing from {pairs:?}"
        );
        // A cluster 10 km away is not returned.
        let far = g.cluster_index(32, 32, 10_000.0);
        assert!(
            !pairs.contains(&(far, 0)),
            "far cluster {far} should not be marked"
        );
        // A light behind the camera returns nothing.
        let behind = g.cull_lights(&[(Vec3::new(-50.0, 0.0, 0.0), 8.0)], vp, inv_vp, Vec3::ZERO);
        assert!(behind.is_empty(), "behind-camera light marked: {behind:?}");
    }

    #[test]
    fn cluster_bounds_sits_in_front_of_the_camera() {
        let cam = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
        let vp = cam.view_proj();
        let g = grid();
        // Slice 0 is the nearest slice; every cluster of it is in front of the
        // camera, which looks down +X.
        for local in 0..g.settings.xy_tiles * g.settings.xy_tiles {
            let bounds = g.cluster_bounds(local, vp, Vec3::ZERO);
            assert!(
                bounds.min.x > 0.0,
                "cluster {local} bounds {:?} not in front",
                bounds
            );
        }
    }
}
