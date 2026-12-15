//! Camera-side culling helpers: an extraction of the six frustum planes from a
//! view-projection matrix.
//!
//! There is no cascade bookkeeping here (A6): the renderer's shadow pass
//! (`render::renderer`) casts one fitted orthographic map over the whole
//! scene — no cascade splits are computed anywhere in the engine.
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
}
