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

        // Recover P22 and P23 from vp = P * V. The last column of vp is
        // P * (V's translation column), so vp.at(2,3) and vp.at(3,3) are NOT
        // P22/P23 — they carry the eye offset (vp.at(2,3) = P22*t_z + P23,
        // vp.at(3,3) = -t_z). Instead: row 2 of vp is P22 * (view row 2) +
        // P23 * (0,0,0,1), and view row 2 is a unit vector, so its length
        // recovers |P22| (negative for far > near); vp.at(3,3) then separates
        // P23 from the translation term in vp.at(2,3).
        //
        // With those, a view-space point at depth z on the tile corner maps to
        // the clip point (ndc_x * z, ndc_y * z, -P22 * z + P23, z), which the
        // inverse view-projection unprojects to world space.
        let inv_vp = vp.inverse();
        let p22 = -Vec3::new(vp.at(2, 0), vp.at(2, 1), vp.at(2, 2)).length();
        let p23 = vp.at(2, 3) + p22 * vp.at(3, 3);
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
            // Texture-space rows: v = 0 is the top row (the convention
            // `cluster_index` counts pixel rows in, and the scene shader's
            // `screen_uv` samples by), so the NDC y axis is flipped here —
            // the sphere's NDC y extent [min_y, max_y] maps to texture v
            // [(1 - max_y)/2, (1 - min_y)/2].
            let ty0 = (((1.0 - max_y) * 0.5 * self.settings.xy_tiles as f32)
                .floor()
                .clamp(0.0, self.settings.xy_tiles as f32 - 1.0)) as u32;
            let ty1 = (((1.0 - min_y) * 0.5 * self.settings.xy_tiles as f32)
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

    /// Regression: `cull_lights` maps the light's NDC y extent to
    /// texture-space rows (v = 0 at the top) — the convention `cluster_index`
    /// counts pixel rows in and the scene shader's `screen_uv` samples by.
    /// The pre-fix mapping ran the NDC y axis unflipped, so a light above the
    /// view axis was marked into bottom-half tiles.
    #[test]
    fn cull_lights_maps_ndc_y_to_texture_rows_top_down() {
        let cam = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
        let vp = cam.view_proj();
        let inv_vp = vp.inverse();
        let g = grid();
        // A light above the view axis: world +Z is the camera's up for a
        // yaw-0 camera looking down +X, so (50, 0, 30) sits at view y = 30,
        // depth 50 -> NDC y = 0.6 (p11 = 1 at the 90° fov), the top half of
        // the screen.
        let light_pos = Vec3::new(50.0, 0.0, 30.0);
        let pairs = g.cull_lights(&[(light_pos, 8.0)], vp, inv_vp, Vec3::ZERO);
        assert!(!pairs.is_empty(), "the light should land in some cluster");
        // The light's own tile by `cluster_index`'s convention: NDC y 0.6 ->
        // texture v 0.2 -> row 12 of 64 -> ty = 3; NDC x 0 -> tx = 8.
        let own = g.cluster_index(32, 12, 50.0);
        assert!(
            pairs.contains(&(own, 0)),
            "own tile {own} missing from {pairs:?}"
        );
        // Every marked cluster is in the top half (texture rows 0..7); the
        // unflipped mapping produced rows 11..15 instead.
        let per_slice = g.settings.xy_tiles * g.settings.xy_tiles;
        for &(idx, _) in &pairs {
            let ty = (idx % per_slice) / g.settings.xy_tiles;
            assert!(
                ty < 8,
                "light above the axis marked bottom-half tile ty={ty}"
            );
        }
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

    /// The eye-at-origin tests above cannot see a wrong P22/P23
    /// reconstruction: for vp = P * V the last column carries the view
    /// translation, so reading vp.at(2,3)/vp.at(3,3) as P22/P23 is only
    /// accidentally right when the eye is at the origin. This builds the
    /// expected corners from the view matrix directly, for a translated and
    /// rotated camera, and asserts the function's bounds contain them.
    #[test]
    fn cluster_bounds_match_an_independent_unprojection_when_the_camera_moves() {
        let cam = Camera::new(Vec3::new(300.0, 100.0, 40.0), 0.7, 0.2, 1.0);
        let vp = cam.view_proj();
        let v_inv = cam.view().inverse();
        let proj = Mat4::perspective(cam.fov_y, cam.aspect, cam.near, cam.far);
        let p00 = proj.at(0, 0);
        let p11 = proj.at(1, 1);
        let g = grid();
        let tiles = g.settings.xy_tiles;
        let per_slice = tiles * tiles;

        for &slice in &[0u32, 5, g.settings.z_slices - 1] {
            let (z0, z1) = slice_depths(slice, g.settings.z_slices);
            for &local in &[0u32, tiles - 1, per_slice / 2] {
                let tx = local % tiles;
                let ty = local / tiles;
                let bounds = g.cluster_bounds(slice * per_slice + local, vp, cam.eye);
                // Relative tolerance: the two unprojection paths (inverse
                // vp vs inverse view) accumulate differently, and at these
                // depths (10k units, coordinates in the tens of thousands)
                // float noise reaches a few tenths. The reconstruction bug
                // this test guards against is off by thousands.
                for corner in [(0u32, 0u32), (1, 0), (0, 1), (1, 1)] {
                    let nx = ((tx + corner.0) as f32 * 2.0) / tiles as f32 - 1.0;
                    let ny = ((ty + corner.1) as f32 * 2.0) / tiles as f32 - 1.0;
                    for &z in &[z0, z1] {
                        // The view-space point whose NDC is exactly this tile
                        // corner at this depth, taken to world through the view
                        // matrix only — no projection-column reconstruction.
                        let view_pt = Vec4::new(nx * z / p00, ny * z / p11, -z, 1.0);
                        let world = v_inv * view_pt;
                        let w = if world.w.abs() > 1e-8 { world.w } else { 1.0 };
                        let p = Vec3::new(world.x / w, world.y / w, world.z / w);
                        let eps = 1e-3 * p.length() + 1e-2;
                        let inside = bounds.min.x - eps <= p.x
                            && p.x <= bounds.max.x + eps
                            && bounds.min.y - eps <= p.y
                            && p.y <= bounds.max.y + eps
                            && bounds.min.z - eps <= p.z
                            && p.z <= bounds.max.z + eps;
                        assert!(
                            inside,
                            "slice {slice} tile {local}: corner {corner:?} at z={z} -> {p:?} \
                             outside {:?}",
                            bounds
                        );
                    }
                }
            }
        }
    }
}
