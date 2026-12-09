//! Camera-side culling helpers: an extraction of the six frustum planes from a
//! view-projection matrix, and the cascaded shadow split bookkeeping.
//!
//! The frustum follows the Gribb-Hartmann row extraction: each plane is a sum
//! or difference of two rows of the view-projection matrix, normalised so that
//! `signed_distance >= 0` means "inside".

use crate::math::{Aabb, Mat4, Plane, Vec3};

/// The six inward-facing planes of a view frustum: left, right, bottom, top,
/// near, far. A point is inside when every plane's signed distance is
/// non-negative.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frustum {
    pub planes: [Plane; 6],
}

impl Frustum {
    /// Extract the frustum planes from a view-projection matrix using the
    /// Gribb-Hartmann row method: each plane is row 3 plus or minus one of the
    /// other three rows.
    pub fn from_view_proj(vp: Mat4) -> Frustum {
        // Row r of the matrix as (x, y, z, w).
        let row = |r: usize| [vp.at(r, 0), vp.at(r, 1), vp.at(r, 2), vp.at(r, 3)];
        let r0 = row(0);
        let r1 = row(1);
        let r2 = row(2);
        let r3 = row(3);
        let combine = |sign: [f32; 4]| {
            let p = [0.0f32; 4];
            let mut out = p;
            for k in 0..4 {
                out[k] = sign[0] * r0[k] + sign[1] * r1[k] + sign[2] * r2[k] + sign[3] * r3[k];
            }
            let n = Vec3::new(out[0], out[1], out[2]);
            let len = n.length();
            if len > 1e-8 {
                Plane::new(n, out[3] / len)
            } else {
                Plane {
                    normal: n,
                    distance: out[3],
                }
            }
        };
        Frustum {
            planes: [
                combine([1.0, 0.0, 0.0, 1.0]),  // left
                combine([-1.0, 0.0, 0.0, 1.0]), // right
                combine([0.0, 1.0, 0.0, 1.0]),  // bottom
                combine([0.0, -1.0, 0.0, 1.0]), // top
                combine([0.0, 0.0, 1.0, 1.0]),  // near
                combine([0.0, 0.0, -1.0, 1.0]), // far
            ],
        }
    }

    /// True when the sphere intersects the frustum: rejected only when one
    /// plane has the sphere's positive extreme point strictly outside it.
    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        self.planes
            .iter()
            .all(|pl| pl.signed_distance(center) + radius >= 0.0)
    }

    /// True when `p` is inside the frustum (on every plane, including the
    /// planes themselves).
    pub fn contains_point(&self, p: Vec3) -> bool {
        self.planes.iter().all(|pl| pl.signed_distance(p) >= 0.0)
    }

    /// True when any part of `a` is inside the frustum: the box is rejected
    /// only when one of its eight corners is strictly outside a plane.
    pub fn intersects_aabb(&self, a: &Aabb) -> bool {
        self.planes.iter().all(|pl| {
            // The positive vertex is the corner furthest along the plane normal.
            let px = if pl.normal.x >= 0.0 { a.max.x } else { a.min.x };
            let py = if pl.normal.y >= 0.0 { a.max.y } else { a.min.y };
            let pz = if pl.normal.z >= 0.0 { a.max.z } else { a.min.z };
            pl.signed_distance(Vec3::new(px, py, pz)) >= 0.0
        })
    }
}

/// Cascaded shadow-map splits: per-cascade light view-projections, the depth
/// boundaries they cover, and the world point every cascade is centred on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cascades {
    /// Light view-projection per cascade.
    pub views: [Mat4; 4],
    /// Depth boundary of each cascade, in camera space, near to far.
    pub splits: [f32; 4],
    /// The world-space point the cascades are centred on.
    pub focus: Vec3,
}

impl Cascades {
    /// Build `count` (clamped to 1..=4) cascades covering `near..far` with a
    /// geometric split. `light_dir` is the direction the light *travels*
    /// (from the sun towards the scene); `radius` is the ortho half-extent of
    /// every cascade's box, and the boxes are centred on `focus` so the focus
    /// point always lands in the middle of the NDC cube.
    pub fn new(
        count: usize,
        near: f32,
        far: f32,
        light_dir: Vec3,
        focus: Vec3,
        radius: f32,
    ) -> Cascades {
        let count = count.clamp(1, 4);
        let near = near.max(1e-3);
        let far = far.max(near * 1.001);
        let light_dir = if light_dir.length_sq() > 1e-8 {
            light_dir.normalized()
        } else {
            Vec3::Z
        };
        let mut splits = [near; 4];
        for (i, slot) in splits.iter_mut().enumerate().take(count) {
            let t = (i + 1) as f32 / count as f32;
            *slot = near * (far / near).powf(t);
        }
        let mut views = [Mat4::IDENTITY; 4];
        for i in 0..count {
            // Cascade i covers [boundary, splits[i]], where the boundary is the
            // previous split or the near plane for the first cascade.
            let boundary = if i == 0 { near } else { splits[i - 1] };
            let span = (splits[i] - boundary).max(1e-3);
            views[i] = cascade_light_view_proj(focus, light_dir, radius, span);
        }
        Cascades {
            views,
            splits,
            focus,
        }
    }
}

/// Build the light view-projection for one cascade: an orthographic box of
/// half-extent `radius` and depth span `span`, centred on `focus`, looking
/// back along `-light_dir` at the focus. The light sits `span` units down
/// `light_dir` from the focus, so `light_dir` maps to -Z in the returned
/// view-projection and `focus` maps to the centre of the NDC cube.
pub(crate) fn cascade_light_view_proj(
    focus: Vec3,
    light_dir: Vec3,
    radius: f32,
    span: f32,
) -> Mat4 {
    let light_dir = if light_dir.length_sq() > 1e-8 {
        light_dir.normalized()
    } else {
        Vec3::Z
    };
    let span = span.max(1e-3);
    // The light sits `span` along +light_dir from the focus and looks back at
    // it, so the focus is at depth `span` and the ortho near/far planes
    // straddle it symmetrically.
    let eye = focus + light_dir * span;
    let up = if light_dir.z.abs() > 0.99 {
        Vec3::X
    } else {
        Vec3::Z
    };
    let view = Mat4::look_at(eye, focus, up);
    let proj = Mat4::ortho(-radius, radius, -radius, radius, span * 0.5, span * 1.5);
    proj * view
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::backend::Camera;

    fn camera_looking_x() -> Camera {
        // Yaw 0 looks down +X in this engine's frame.
        Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0)
    }

    #[test]
    fn frustum_contains_points_along_the_view_direction() {
        let vp = camera_looking_x().view_proj();
        let f = Frustum::from_view_proj(vp);
        assert!(f.contains_point(Vec3::new(10.0, 0.0, 0.0)));
        assert!(!f.contains_point(Vec3::new(-10.0, 0.0, 0.0)));
        // A point far to the side is outside the frustum.
        assert!(!f.contains_point(Vec3::new(10.0, 10_000.0, 0.0)));
    }

    #[test]
    fn frustum_aabb_agrees_with_point_containment_on_corners() {
        let vp = camera_looking_x().view_proj();
        let f = Frustum::from_view_proj(vp);
        // A box strictly inside the frustum: every corner is contained and the
        // box intersects.
        let inside = Aabb::new(Vec3::new(5.0, -2.0, -2.0), Vec3::new(20.0, 2.0, 2.0));
        assert!(f.intersects_aabb(&inside));
        for x in [inside.min.x, inside.max.x] {
            for y in [inside.min.y, inside.max.y] {
                for z in [inside.min.z, inside.max.z] {
                    assert!(f.contains_point(Vec3::new(x, y, z)), "corner {x} {y} {z}");
                }
            }
        }
        // A box entirely behind the camera: no corner is contained and the box
        // does not intersect.
        let behind = Aabb::new(Vec3::new(-20.0, -2.0, -2.0), Vec3::new(-5.0, 2.0, 2.0));
        assert!(!f.intersects_aabb(&behind));
        for x in [behind.min.x, behind.max.x] {
            for y in [behind.min.y, behind.max.y] {
                for z in [behind.min.z, behind.max.z] {
                    assert!(!f.contains_point(Vec3::new(x, y, z)), "corner {x} {y} {z}");
                }
            }
        }
    }

    #[test]
    fn cascades_split_monotonically_and_centre_on_the_focus() {
        let focus = Vec3::new(100.0, 200.0, 50.0);
        let light_dir = Vec3::new(-0.3, -0.5, -0.8).normalized();
        let c = Cascades::new(4, 0.5, 4096.0, light_dir, focus, 900.0);
        // Splits increase monotonically from near to far.
        assert!(c.splits[0] > 0.5);
        for i in 1..4 {
            assert!(c.splits[i] > c.splits[i - 1], "splits {:?}", c.splits);
        }
        assert!(c.splits[3] <= 4096.0);
        // Four distinct view-projections.
        for i in 1..4 {
            assert_ne!(
                c.views[i].m, c.views[0].m,
                "cascade {i} duplicates cascade 0"
            );
        }
        for i in 2..4 {
            assert_ne!(
                c.views[i].m, c.views[1].m,
                "cascade {i} duplicates cascade 1"
            );
        }
        // Every cascade's ortho box contains the focus: the focus maps to the
        // centre of the NDC cube.
        for (i, view) in c.views.iter().enumerate() {
            let ndc = view.transform_point(focus);
            assert!(
                ndc.x.abs() < 1e-3 && ndc.y.abs() < 1e-3 && ndc.z.abs() < 1e-3,
                "cascade {i} focus at {ndc:?}"
            );
        }
    }
}
