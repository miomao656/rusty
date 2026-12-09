//! Ray tracing: bottom-level and top-level acceleration structures, a CPU
//! reference trace, ray-traced shadow occlusion and the screen-space
//! reflection fallback.
//!
//! Build order: one [`BlasData`] per distinct mesh, built once with
//! [`build_blas`], then one [`TlasData`] per frame with [`build_tlas`] listing
//! `(blas_index, instance_matrix)` pairs. The instance matrices live in TLAS
//! space, not BLAS space: a ray is transformed *into* BLAS space with the
//! inverse instance matrix before it meets the triangles, and the hit normal is
//! transformed back out with the inverse transpose. The world frame is the
//! rest of the engine's: right-handed, Z up, +X forward at yaw 0.

use crate::math::{Aabb, Mat4, Vec2, Vec3};

/// Everything the ray-traced path can be tuned with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayTracingSettings {
    /// Whether the ray-traced path runs at all.
    pub enabled: bool,
    /// Bounces for a reflected ray before it is terminated.
    pub reflection_max_bounces: u32,
    /// Samples per shadow ray; one is a hard shadow, more is a soft one.
    pub shadow_samples: u32,
    /// Resolution scale of the ray-traced buffer relative to the swapchain.
    pub resolution_scale: f32,
    /// Whether the ray-traced result is denoised before it is upsampled.
    pub denoise: bool,
}

impl Default for RayTracingSettings {
    fn default() -> RayTracingSettings {
        RayTracingSettings {
            enabled: true,
            reflection_max_bounces: 2,
            shadow_samples: 4,
            resolution_scale: 0.5,
            denoise: true,
        }
    }
}

/// A summary of what is currently on the GPU, for the editor's stats panel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AccelerationStructures {
    /// How many bottom-level structures have been uploaded.
    pub blas_count: u32,
    /// How many instances the current top-level structure holds.
    pub tlas_instances: u32,
    /// False until both levels have been built at least once.
    pub built: bool,
}

/// A bottom-level structure: the raw triangles plus their bounding box.
#[derive(Clone, Debug, PartialEq)]
pub struct BlasData {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub bounds: Aabb,
}

/// Build a BLAS from raw triangle data.
///
/// `indices` is a triangle list; every three consecutive entries name one
/// triangle. The bounding box covers every vertex the indices reference, so a
/// mesh with unused vertices still gets a tight box.
pub fn build_blas(positions: &[[f32; 3]], indices: &[u32]) -> BlasData {
    let mut bounds = Aabb::empty();
    for tri in indices.chunks(3) {
        for &i in tri {
            if let Some(p) = positions.get(i as usize) {
                bounds.merge_point(Vec3::new(p[0], p[1], p[2]));
            }
        }
    }
    BlasData {
        positions: positions.to_vec(),
        indices: indices.to_vec(),
        bounds,
    }
}

/// A top-level structure: per-instance transforms referencing BLAS indices.
#[derive(Clone, Debug, PartialEq)]
pub struct TlasData {
    /// `(blas_index, instance_matrix)` pairs, in TLAS space.
    pub instances: Vec<(usize, Mat4)>,
    /// The union of every transformed instance box.
    pub bounds: Aabb,
    /// The geometry the instances point at. `build_tlas` only sees indices, so
    /// the caller attaches the BLAS list with [`TlasData::with_blas`]; until
    /// then the TLAS can be bounded but not traced.
    pub blas: Vec<BlasData>,
}

impl TlasData {
    /// Attach the bottom-level geometry the instances reference, and refresh
    /// the bounds from it.
    pub fn with_blas(mut self, blas: Vec<BlasData>) -> TlasData {
        self.blas = blas;
        self.rebuild_bounds();
        self
    }

    /// Recompute the bounding box from the attached geometry. `build_tlas` can
    /// only bound the instance frames, so this is what turns those into the
    /// real culling box once the geometry is known.
    pub fn rebuild_bounds(&mut self) {
        let mut bounds = Aabb::empty();
        for &(blas_index, ref matrix) in &self.instances {
            if let Some(blas) = self.blas.get(blas_index) {
                bounds.merge(&transformed_bounds(blas, matrix));
            }
        }
        self.bounds = bounds;
    }

    /// How many instances the structure holds.
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    /// How many bottom-level structures are attached.
    pub fn blas_count(&self) -> usize {
        self.blas.len()
    }

    /// True when there is nothing to trace against.
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty() || self.blas.is_empty()
    }
}

/// The bounding box of `blas` with `matrix` applied, by transforming all eight
/// corners of the source box.
fn transformed_bounds(blas: &BlasData, matrix: &Mat4) -> Aabb {
    let mut bounds = Aabb::empty();
    if blas.bounds.is_empty() {
        return bounds;
    }
    for corner in 0..8 {
        let p = Vec3::new(
            if corner & 1 == 0 {
                blas.bounds.min.x
            } else {
                blas.bounds.max.x
            },
            if corner & 2 == 0 {
                blas.bounds.min.y
            } else {
                blas.bounds.max.y
            },
            if corner & 4 == 0 {
                blas.bounds.min.z
            } else {
                blas.bounds.max.z
            },
        );
        bounds.merge_point(matrix.transform_point(p));
    }
    bounds
}

/// Build a TLAS from per-instance transforms referencing BLAS indices.
///
/// The bounds cover every instance box transformed by its matrix. The geometry
/// itself is attached afterwards with [`TlasData::with_blas`].
pub fn build_tlas(instances: &[(usize, Mat4)]) -> TlasData {
    let mut bounds = Aabb::empty();
    for (_, matrix) in instances {
        // Without the geometry there is no source box to transform, so the
        // instance transform alone contributes its own frame.
        bounds.merge_point(matrix.transform_point(Vec3::ZERO));
    }
    TlasData {
        instances: instances.to_vec(),
        bounds,
        blas: Vec::new(),
    }
}

/// Möller–Trumbore: intersect a ray with one triangle in BLAS space.
/// Returns the hit distance and the geometric face normal.
fn ray_triangle(origin: Vec3, dir: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<(f32, Vec3)> {
    let e1 = b - a;
    let e2 = c - a;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-8 {
        // Ray parallel to the face.
        return None;
    }
    let inv = 1.0 / det;
    let t = origin - a;
    let u = t.dot(p) * inv;
    if u < 0.0 || u > 1.0 {
        return None;
    }
    let q = t.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let distance = e2.dot(q) * inv;
    if distance < 0.0 {
        return None;
    }
    Some((distance, e1.cross(e2).normalized()))
}

/// Trace one ray against a TLAS; returns the hit distance and normal.
///
/// The nearest hit within `max_t` wins. A ray that misses, or a TLAS with no
/// attached geometry, returns `None`.
pub fn trace(tlas: &TlasData, origin: Vec3, dir: Vec3, max_t: f32) -> Option<(f32, Vec3)> {
    let dir = dir.normalized();
    if max_t <= 0.0 {
        return None;
    }
    let mut best: Option<(f32, Vec3)> = None;
    for &(blas_index, ref matrix) in &tlas.instances {
        // An instance pointing past the end of the BLAS list is skipped rather
        // than failing the whole trace.
        let Some(blas) = tlas.blas.get(blas_index) else {
            continue;
        };
        // Cull against the transformed instance box before touching triangles.
        let box_bounds = transformed_bounds(blas, matrix);
        if !box_bounds.is_empty() {
            if let Some((entry, _)) =
                box_bounds.ray_cast(&crate::math::Ray::new(origin, dir), max_t)
            {
                if entry > max_t {
                    continue;
                }
            } else {
                continue;
            }
        }
        let to_blas = matrix.inverse();
        let local_origin = to_blas.transform_point(origin);
        let local_dir = to_blas.transform_dir(dir);
        for tri in blas.indices.chunks(3) {
            if tri.len() < 3 {
                continue;
            }
            let read = |i: u32| -> Vec3 {
                match blas.positions.get(i as usize) {
                    Some(p) => Vec3::new(p[0], p[1], p[2]),
                    None => Vec3::ZERO,
                }
            };
            let Some((distance, normal)) = ray_triangle(
                local_origin,
                local_dir,
                read(tri[0]),
                read(tri[1]),
                read(tri[2]),
            ) else {
                continue;
            };
            // Measure the distance in world space. The instance matrix scales,
            // rotates and translates the geometry, so the hit distance in BLAS
            // space is not the world one.
            let hit_local = local_origin + local_dir * distance;
            let world_t = (matrix.transform_point(hit_local) - origin).length();
            if world_t > max_t {
                continue;
            }
            let world_normal = matrix.normal_matrix().transform_dir(normal).normalized();
            match best {
                Some((t, _)) if t <= world_t => {}
                _ => best = Some((world_t, world_normal)),
            }
        }
    }
    best
}

/// Trace a batch of rays, one result per ray. This is the form the compute
/// shader mirrors, so the CPU reference and the GPU path stay comparable.
pub fn trace_many(
    tlas: &TlasData,
    origins: &[[f32; 3]],
    dirs: &[[f32; 3]],
    max_t: f32,
) -> Vec<Option<(f32, Vec3)>> {
    let as_vec3 = |p: &[f32; 3]| Vec3::new(p[0], p[1], p[2]);
    origins
        .iter()
        .zip(dirs.iter())
        .map(|(o, d)| trace(tlas, as_vec3(o), as_vec3(d), max_t))
        .collect()
}

/// Occlusion test used for ray-traced shadows.
///
/// True when any geometry sits strictly between `origin` and `target`; the
/// target itself does not count as an occluder.
pub fn occluded(tlas: &TlasData, origin: Vec3, target: Vec3) -> bool {
    let to_target = target - origin;
    let length = to_target.length();
    if length < 1e-6 {
        return false;
    }
    // Stop just short of the target so a surface the ray starts on does not
    // shadow itself.
    let max_t = length - 1e-3;
    trace(tlas, origin, to_target / length, max_t).is_some()
}

/// Screen-space reflection fallback, used when ray tracing is unavailable.
///
/// `depth` is a flat row-major depth buffer of `screen.x * screen.y` entries,
/// each `[x, y, depth, w]`; a depth of zero means nothing was drawn there.
/// `uv` is in `0..1`. The surface normal is reconstructed from the depth
/// gradient in screen space (X right, Y up, Z towards the viewer), so
/// `view_dir` must be expressed in that same frame; the result is the
/// reflected direction, normalised.
pub fn screen_space_reflect(
    depth: &[[f32; 4]],
    uv: Vec2,
    view_dir: Vec3,
    screen: Vec2,
) -> Option<Vec3> {
    let width = (screen.x.max(1.0)) as usize;
    let height = (screen.y.max(1.0)) as usize;
    let px = (uv.x.clamp(0.0, 1.0) * (width as f32 - 1.0)).round() as usize;
    let py = (uv.y.clamp(0.0, 1.0) * (height as f32 - 1.0)).round() as usize;
    let px = px.min(width - 1);
    let py = py.min(height - 1);

    let hit = *depth.get(py * width + px)?;
    if hit[2] <= 0.0 {
        // Nothing was drawn here, so there is nothing to reflect off.
        return None;
    }

    let sample = |x: usize, y: usize| -> f32 {
        let x = x.min(width - 1);
        let y = y.min(height - 1);
        depth.get(y * width + x).map(|d| d[2]).unwrap_or(hit[2])
    };
    let gradient_x = sample(px + 1, py) - hit[2];
    let gradient_y = sample(px, py + 1) - hit[2];
    let normal = Vec3::new(-gradient_x * screen.x, -gradient_y * screen.y, 1.0).normalized();

    let reflected = view_dir.reflect(normal);
    if reflected.length_sq() < 1e-8 {
        return None;
    }
    Some(reflected.normalized())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec2;

    /// A single triangle in the XY plane at z = 10, facing -Z.
    fn one_triangle_tlas() -> TlasData {
        let positions = [[0.0, 0.0, 10.0], [10.0, 0.0, 10.0], [0.0, 10.0, 10.0]];
        let blas = build_blas(&positions, &[0, 1, 2]);
        build_tlas(&[(0, Mat4::IDENTITY)]).with_blas(vec![blas])
    }

    #[test]
    fn ray_tracing_settings_defaults() {
        let s = RayTracingSettings::default();
        assert!(s.enabled);
        assert!(s.reflection_max_bounces > 0);
        assert!(s.shadow_samples > 0);
        assert!(s.resolution_scale > 0.0 && s.resolution_scale <= 1.0);
        assert!(s.denoise);
    }

    #[test]
    fn build_blas_bounds_contain_every_vertex() {
        let positions = [
            [-3.0, 4.0, -5.0],
            [7.0, -2.0, 1.0],
            [0.0, 0.0, 9.0],
            [100.0, 100.0, 100.0], // referenced by no triangle
        ];
        let blas = build_blas(&positions, &[0, 1, 2, 2, 0, 1]);
        assert_eq!(blas.positions.len(), 4);
        assert_eq!(blas.indices.len(), 6);
        for i in [0usize, 1, 2] {
            let p = positions[i];
            let v = Vec3::new(p[0], p[1], p[2]);
            assert!(
                blas.bounds.contains(v),
                "vertex {v:?} outside {:?}",
                blas.bounds
            );
        }
        assert_eq!(blas.bounds.min, Vec3::new(-3.0, -2.0, -5.0));
        assert_eq!(blas.bounds.max, Vec3::new(7.0, 4.0, 9.0));
        // An empty index list gives an empty box rather than a NaN one.
        assert!(build_blas(&positions, &[]).bounds.is_empty());
    }

    #[test]
    fn build_tlas_bounds_contain_every_transformed_instance() {
        let positions = [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [-1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let indices = vec![
            0u32, 1, 2, 1, 3, 2, 4, 6, 5, 5, 6, 7, 0, 2, 4, 4, 6, 0, 1, 5, 3, 3, 7, 1,
        ];
        let blas = build_blas(&positions, &indices);
        let matrix = Mat4::translation(Vec3::new(50.0, -20.0, 5.0))
            * Mat4::rotation_z(0.6)
            * Mat4::scaling(Vec3::new(2.0, 3.0, 4.0));
        let tlas = build_tlas(&[(0, matrix)]).with_blas(vec![blas.clone()]);

        assert_eq!(tlas.instance_count(), 1);
        assert_eq!(tlas.blas_count(), 1);
        assert!(!tlas.is_empty());
        assert!(build_tlas(&[]).is_empty());

        // Every corner of the source box, transformed, lands inside the TLAS box.
        for corner in 0..8u32 {
            let p = Vec3::new(
                if corner & 1 == 0 {
                    blas.bounds.min.x
                } else {
                    blas.bounds.max.x
                },
                if corner & 2 == 0 {
                    blas.bounds.min.y
                } else {
                    blas.bounds.max.y
                },
                if corner & 4 == 0 {
                    blas.bounds.min.z
                } else {
                    blas.bounds.max.z
                },
            );
            let world = matrix.transform_point(p);
            assert!(
                tlas.bounds.contains(world),
                "corner {world:?} outside {:?}",
                tlas.bounds
            );
        }
        // The box is the real one, not the degenerate bounds-only fallback: the
        // unit cube scaled by (2, 3, 4) and moved to (50, -20, 5).
        assert!(tlas.bounds.min.x < 50.0, "{:?}", tlas.bounds);
        assert!(tlas.bounds.max.x > 50.0, "{:?}", tlas.bounds);
        assert!(tlas.bounds.max.z > 8.0, "{:?}", tlas.bounds);
        assert!(tlas.bounds.min.z < 2.0, "{:?}", tlas.bounds);
    }

    #[test]
    fn trace_hits_a_triangle_at_the_right_distance() {
        let tlas = one_triangle_tlas();
        // Straight down onto the triangle from above.
        let (t, normal) = trace(
            &tlas,
            Vec3::new(1.0, 1.0, 20.0),
            Vec3::new(0.0, 0.0, -1.0),
            100.0,
        )
        .expect("a hit");
        assert!((t - 10.0).abs() < 1e-4, "t = {t}");
        assert!(
            (normal - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-4
                || (normal - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-4,
            "normal = {normal:?}"
        );

        // Beyond max_t, and away from the triangle, both miss.
        assert!(
            trace(
                &tlas,
                Vec3::new(1.0, 1.0, 20.0),
                Vec3::new(0.0, 0.0, -1.0),
                5.0
            )
            .is_none()
        );
        assert!(trace(&tlas, Vec3::new(1.0, 1.0, 20.0), Vec3::Z, 100.0).is_none());
        // An empty TLAS never hits.
        assert!(trace(&build_tlas(&[]), Vec3::ZERO, Vec3::X, 100.0).is_none());
    }

    #[test]
    fn trace_applies_the_instance_matrix() {
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let blas = build_blas(&positions, &[0, 1, 2]);
        // Push the triangle out to z = 30 and scale it by two.
        let matrix = Mat4::translation(Vec3::new(0.0, 0.0, 30.0)) * Mat4::scaling(Vec3::ONE * 2.0);
        let tlas = build_tlas(&[(0, matrix)]).with_blas(vec![blas]);
        let (t, normal) = trace(
            &tlas,
            Vec3::new(0.1, 0.1, 40.0),
            Vec3::new(0.0, 0.0, -1.0),
            100.0,
        )
        .expect("a hit");
        assert!((t - 10.0).abs() < 1e-3, "t = {t}");
        assert!(normal.abs().z > 0.99, "normal = {normal:?}");
    }

    #[test]
    fn trace_many_matches_the_single_trace() {
        let tlas = one_triangle_tlas();
        let origins = [[1.0, 1.0, 20.0], [50.0, 50.0, 20.0], [1.0, 1.0, 20.0]];
        let dirs = [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
        let results = trace_many(&tlas, &origins, &dirs, 100.0);
        assert_eq!(results.len(), 3);
        assert!(results[0].is_some());
        assert!(results[1].is_none());
        assert!(results[2].is_none());
        let single = trace(
            &tlas,
            Vec3::new(1.0, 1.0, 20.0),
            Vec3::new(0.0, 0.0, -1.0),
            100.0,
        );
        assert_eq!(results[0], single);
    }

    #[test]
    fn occluded_sees_a_triangle_between_the_eyes_and_the_target() {
        let tlas = one_triangle_tlas();
        // The triangle at z = 10 sits between the light and the surface.
        assert!(occluded(
            &tlas,
            Vec3::new(1.0, 1.0, 20.0),
            Vec3::new(1.0, 1.0, 0.0)
        ));
        // A ray that passes well clear of the triangle finds nothing.
        assert!(!occluded(
            &tlas,
            Vec3::new(50.0, 50.0, 0.0),
            Vec3::new(50.0, 50.0, 20.0)
        ));
        // A target right on the surface is not occluded by it.
        assert!(!occluded(
            &tlas,
            Vec3::new(1.0, 1.0, 10.0),
            Vec3::new(1.0, 1.0, 10.0)
        ));
        assert!(!occluded(&build_tlas(&[]), Vec3::ZERO, Vec3::X));
    }

    #[test]
    fn screen_space_reflect_needs_a_real_depth() {
        let screen = Vec2::new(4.0, 4.0);
        let mut depth = vec![[0.0f32; 4]; 16];
        // A flat depth buffer of zeroes is "nothing drawn".
        assert!(screen_space_reflect(&depth, Vec2::new(0.5, 0.5), Vec3::X, screen).is_none());

        // A real depth in the middle of the buffer reflects.
        depth[2 * 4 + 2] = [0.25, 0.5, 0.75, 1.0];
        let reflected = screen_space_reflect(
            &depth,
            Vec2::new(0.5, 0.5),
            Vec3::new(0.0, 0.0, -1.0),
            screen,
        )
        .expect("a reflection");
        assert!((reflected.length() - 1.0).abs() < 1e-4, "{reflected:?}");
        // A flat depth region reflects straight back along the view direction.
        let flat = vec![[0.5f32; 4]; 16];
        let flat_reflect = screen_space_reflect(
            &flat,
            Vec2::new(0.5, 0.5),
            Vec3::new(0.0, 0.0, -1.0),
            screen,
        )
        .expect("a reflection");
        assert!((flat_reflect - Vec3::Z).length() < 1e-4, "{flat_reflect:?}");
        // An out-of-range UV still resolves to a real texel.
        assert!(screen_space_reflect(&flat, Vec2::new(2.0, -1.0), Vec3::X, screen).is_some());
        // A depth buffer too small for the UV has nothing to read.
        assert!(screen_space_reflect(&depth[..3], Vec2::new(0.9, 0.9), Vec3::X, screen).is_none());
    }
}
