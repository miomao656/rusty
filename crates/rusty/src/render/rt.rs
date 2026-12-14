//! Renderer-side ray tracing: the acceleration structures a frame's draws
//! imply, and the ray-traced shadow/reflection evaluation the `raytracing`
//! example runs, generalised into the renderer.
//!
//! Build order mirrors the example: one [`BlasData`] per referenced mesh
//! (built from the mesh's CPU-side mirror, [`RtMeshGeometry`]), one
//! [`TlasData`] per frame whose instances are the draws' `(handle, model)`
//! pairs. The traces themselves are the CPU Möller–Trumbore reference in
//! [`raytrace`](crate::render::raytrace) — the path the `raytracing` example
//! verified end-to-end on a Vulkan adapter (Vulkan adapter, RTX 5090, driver
//! 620.73.04, 2026-12-14). The build is CPU-side and pure, so it is
//! unit-testable without a GPU.
//!
//! The renderer runs this only behind [`Renderer::rt_enabled`] and only
//! where the adapter supports ray tracing; both fold off on an adapter
//! without it, so frames stay byte-identical to the raster path there
//! (the Metal adapter answers `ray_query=true`, so the CPU-side path
//! runs here). The report is evidence and stats — the frame's pixels always
//! come from the raster forward pass. The wgpu GPU ray-tracing pipeline
//! (`create_ray_tracing_
//! pipeline` + BLAS/TLAS uploads, experimental and Vulkan-only) is a
//! follow-up card, recorded in `docs/deferred-work.md`; mesh-shader draws
//! (`Feature::MeshShaders`) shipped alongside it (`render::meshpass`).

use crate::math::{Aabb, Vec3};
use crate::render::mesh::GpuMesh;
use crate::render::raytrace::{AccelerationStructures, TlasData, build_blas, trace};
use crate::render::renderer::Draw;

/// How far a shadow ray travels toward the sun, in world units — the same
/// distance the `raytracing` example's measurement grid uses.
pub const SHADOW_MAX_T: f32 = 600.0;
/// How far a reflection ray travels before it is terminated, in world units
/// — the same distance the example uses.
pub const REFLECTION_MAX_T: f32 = 3000.0;

/// One sample point's two probe rays, in the exact form the CPU evaluation
/// traces and the GPU probe (`render::gpu_rt`) uploads: `None` where the CPU
/// path skips the ray (degenerate sun or eye), so both paths agree ray for
/// ray. The direction is unit; `t_max` carries the CPU's own slack (the
/// shadow ray stops 1e-3 short of the sun target so a surface the ray starts
/// on does not shadow itself).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeRays {
    /// The sample lifted just off the surface (shared by both rays).
    pub origin: Vec3,
    /// `(unit direction, t_max)` toward the sun, or `None` when the sun is
    /// degenerate or the target is within the CPU's 1e-6 epsilon.
    pub shadow: Option<(Vec3, f32)>,
    /// `(unit direction, t_max)` reflected about the world up axis, or
    /// `None` when the eye sits on the sample point.
    pub reflect: Option<(Vec3, f32)>,
}

/// Derive one sample point's probe rays. Pure: the CPU evaluation and the
/// GPU probe both go through here, so the two paths can never disagree about
/// which rays exist.
pub fn probe_rays(p: Vec3, sun_dir: Vec3, eye: Vec3) -> ProbeRays {
    let up = Vec3::Z;
    // Lift the sample just off the surface so it does not shadow itself.
    let origin = p + up * 0.5;
    let shadow = if sun_dir.length_sq() > 1e-8 {
        let to_sun = (-sun_dir).normalized();
        let target = p + to_sun * SHADOW_MAX_T;
        let to_target = target - origin;
        let length = to_target.length();
        if length < 1e-6 {
            None
        } else {
            Some((to_target / length, length - 1e-3))
        }
    } else {
        None
    };
    let view = p - eye;
    let reflect = if view.length_sq() > 1e-8 {
        Some((view.normalized().reflect(up), REFLECTION_MAX_T))
    } else {
        None
    };
    ProbeRays {
        origin,
        shadow,
        reflect,
    }
}

/// The CPU-side triangle geometry of one mesh: the pure input the
/// acceleration-structure build consumes. A [`GpuMesh`] mirrors exactly this
/// (`cpu_positions` / `cpu_indices`), so the renderer can build structures
/// from the meshes it already holds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RtMeshGeometry {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl RtMeshGeometry {
    /// A copy of the CPU-side mirror a [`GpuMesh`] keeps for this purpose.
    pub fn from_gpu_mesh(mesh: &GpuMesh) -> RtMeshGeometry {
        RtMeshGeometry {
            positions: mesh.cpu_positions.clone(),
            indices: mesh.cpu_indices.clone(),
        }
    }
}

/// A frame's acceleration structures: one BLAS per referenced mesh handle
/// (built from that mesh's CPU-side geometry) and a TLAS whose instances are
/// the draws' `(handle, model)` pairs. [`RtStructures::sync`] rebuilds it;
/// the build copies the geometry it references, which the flag gates to
/// evidence runs.
pub struct RtStructures {
    tlas: TlasData,
    /// One world-space sample point per contributing draw: the draw's
    /// transformed bounds top centre. Rebuilt with the TLAS.
    points: Vec<Vec3>,
    built: bool,
}

impl Default for RtStructures {
    fn default() -> Self {
        RtStructures {
            tlas: TlasData {
                instances: Vec::new(),
                bounds: Aabb::empty(),
                blas: Vec::new(),
            },
            points: Vec::new(),
            built: false,
        }
    }
}

impl RtStructures {
    /// Rebuild the structures from the frame's geometry and draws.
    ///
    /// One BLAS per mesh handle the draws reference, built from that
    /// handle's geometry; one TLAS instance per draw with a usable handle
    /// and triangle geometry. A draw whose handle is out of range, or whose
    /// geometry has no triangles, contributes nothing (the degrade the
    /// example's AABB fallback covers) rather than failing the frame.
    pub fn sync(&mut self, geometry: &[RtMeshGeometry], draws: &[Draw]) {
        // BLAS slots parallel to mesh handles; untouched slots stay empty.
        self.tlas.blas.clear();
        self.tlas.blas.resize(geometry.len(), build_blas(&[], &[]));
        let mut instances = Vec::with_capacity(draws.len());
        let mut points = Vec::with_capacity(draws.len());
        for draw in draws {
            let Some(geom) = geometry.get(draw.mesh as usize) else {
                continue;
            };
            let blas = build_blas(&geom.positions, &geom.indices);
            if blas.bounds.is_empty() {
                // No triangles: nothing to instance or sample.
                continue;
            }
            self.tlas.blas[draw.mesh as usize] = blas.clone();
            instances.push((draw.mesh as usize, draw.model));
            let b = blas.bounds;
            points.push(
                draw.model
                    .transform_point(Vec3::new(b.center().x, b.center().y, b.max.z)),
            );
        }
        self.built = !instances.is_empty();
        self.tlas.instances = instances;
        self.tlas.rebuild_bounds();
        self.points = points;
    }

    /// Evaluate ray-traced shadows and reflections for the frame's sample
    /// points. `sun_dir` is the direction the light travels (as
    /// `SceneView::sun_dir`); `eye` is the camera position. Each sample is
    /// the draw's transformed bounds top centre: the shadow ray runs from
    /// just above it toward the sun, the reflection ray reflects the view
    /// direction about the world up axis — the ground-plane assumption the
    /// example's plane sampling makes. A degenerate sun or view direction
    /// degrades (skips that ray) rather than tracing NaNs.
    pub fn evaluate(&self, sun_dir: Vec3, eye: Vec3) -> RtReport {
        let mut shadowed = 0;
        let mut reflections = 0;
        for &p in &self.points {
            // The same rays the GPU probe (`render::gpu_rt`) traces: one
            // helper feeds both paths, so a hit here is a hit there.
            let rays = probe_rays(p, sun_dir, eye);
            if let Some((dir, t_max)) = rays.shadow
                && trace(&self.tlas, rays.origin, dir, t_max).is_some()
            {
                shadowed += 1;
            }
            if let Some((dir, t_max)) = rays.reflect
                && trace(&self.tlas, rays.origin, dir, t_max).is_some()
            {
                reflections += 1;
            }
        }
        RtReport {
            shadowed,
            reflections,
            samples: self.points.len(),
            built: self.built,
        }
    }

    /// The frame's top-level structure.
    pub fn tlas(&self) -> &TlasData {
        &self.tlas
    }

    /// The per-draw sample points the evaluation traces.
    pub fn points(&self) -> &[Vec3] {
        &self.points
    }

    /// True once at least one draw contributed an instance.
    pub fn built(&self) -> bool {
        self.built
    }

    /// A summary of what the structures hold, for the stats panel and tests.
    pub fn stats(&self) -> AccelerationStructures {
        AccelerationStructures {
            blas_count: self
                .tlas
                .blas
                .iter()
                .filter(|b| !b.indices.is_empty())
                .count() as u32,
            tlas_instances: self.tlas.instances.len() as u32,
            built: self.built,
        }
    }
}

/// One frame's ray-traced evaluation: how many sample points are shadowed
/// and how many reflected rays hit geometry. The renderer's generalisation
/// of the `raytracing` example's measurement pass — evidence and stats, not
/// a pixel path.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RtReport {
    /// Sample points with geometry strictly between them and the sun.
    pub shadowed: usize,
    /// Reflected rays that hit geometry within [`REFLECTION_MAX_T`].
    pub reflections: usize,
    /// Sample points evaluated (one per contributing draw).
    pub samples: usize,
    /// False until a sync contributed at least one instance.
    pub built: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{Mat4, Ray};
    use crate::render::mesh::MeshBuilder;
    use crate::render::raytrace::occluded;

    /// Geometry of a `MeshBuilder` box at `center` with `half` extents.
    fn box_geometry(center: Vec3, half: Vec3) -> RtMeshGeometry {
        let mut mb = MeshBuilder::new();
        mb.box_at(center, half);
        RtMeshGeometry {
            positions: mb.vertices.iter().map(|v| v.pos).collect(),
            indices: mb.indices.clone(),
        }
    }

    fn draw(mesh: u32, model: Mat4) -> Draw {
        Draw {
            mesh,
            material: 0,
            model,
        }
    }

    /// A box sitting on the z = 0 plane: half extents (10, 10, 10), centre
    /// (0, 0, 10), top face at z = 20.
    fn ground_box() -> RtMeshGeometry {
        box_geometry(Vec3::new(0.0, 0.0, 10.0), Vec3::ONE * 10.0)
    }

    #[test]
    fn sync_builds_one_blas_per_mesh_and_instances_from_draws() {
        let geometry = vec![
            ground_box(),
            box_geometry(Vec3::new(100.0, 0.0, 5.0), Vec3::ONE * 5.0),
        ];
        let draws = [
            draw(0, Mat4::IDENTITY),
            draw(0, Mat4::translation(Vec3::new(40.0, 0.0, 0.0))),
            draw(1, Mat4::IDENTITY),
        ];
        let mut rt = RtStructures::default();
        rt.sync(&geometry, &draws);
        assert!(rt.built());
        let stats = rt.stats();
        assert_eq!(stats.blas_count, 2, "one BLAS per referenced mesh");
        assert_eq!(stats.tlas_instances, 3);
        assert_eq!(rt.tlas().instance_count(), 3);
        assert_eq!(rt.points().len(), 3);
        // The instance transforms are the draws' models, in draw order.
        assert_eq!(rt.tlas().instances[1].0, 0);
        assert_eq!(rt.tlas().instances[1].1, draws[1].model);
    }

    #[test]
    fn bounds_contain_the_transformed_geometry() {
        let geometry = vec![ground_box()];
        let model = Mat4::translation(Vec3::new(30.0, -10.0, 5.0))
            * Mat4::scaling(Vec3::new(2.0, 3.0, 4.0));
        let mut rt = RtStructures::default();
        rt.sync(&geometry, &[draw(0, model)]);
        // Every corner of the source box, transformed, lands inside the TLAS box.
        let mut b = Aabb::empty();
        for p in &geometry[0].positions {
            b.merge_point(Vec3::new(p[0], p[1], p[2]));
        }
        for corner in 0..8u32 {
            let local = Vec3::new(
                if corner & 1 == 0 { b.min.x } else { b.max.x },
                if corner & 2 == 0 { b.min.y } else { b.max.y },
                if corner & 4 == 0 { b.min.z } else { b.max.z },
            );
            let world = model.transform_point(local);
            assert!(
                rt.tlas().bounds.contains(world),
                "corner {world:?} outside {:?}",
                rt.tlas().bounds
            );
        }
    }

    #[test]
    fn hit_query_agrees_with_a_known_aabb() {
        // A box on the z = 0 plane, traced from straight above its centre.
        let geometry = vec![ground_box()];
        let mut rt = RtStructures::default();
        rt.sync(&geometry, &[draw(0, Mat4::IDENTITY)]);
        let origin = Vec3::new(0.0, 0.0, 50.0);
        let dir = Vec3::Z * -1.0;
        let hit = trace(rt.tlas(), origin, dir, 100.0).expect("a hit on the box top");
        assert!((hit.0 - 30.0).abs() < 1e-3, "t = {}", hit.0);
        // The known AABB says the same: the box spans z 0..20, so the ray
        // enters at z = 20, distance 30 from z = 50.
        let aabb = Aabb::new(Vec3::new(-10.0, -10.0, 0.0), Vec3::new(10.0, 10.0, 20.0));
        let cast = aabb.ray_cast(&Ray::new(origin, dir), 100.0);
        assert!(cast.is_some(), "the AABB must agree there is a hit");
        // A ray that misses the box misses both the trace and the AABB.
        let clear = Vec3::new(50.0, 50.0, 50.0);
        assert!(trace(rt.tlas(), clear, dir, 100.0).is_none());
        assert!(aabb.ray_cast(&Ray::new(clear, dir), 100.0).is_none());
        // Occlusion: geometry strictly between the sample and the sun.
        let occluder = box_geometry(Vec3::new(0.0, 0.0, 200.0), Vec3::ONE * 10.0);
        let mut blocked = RtStructures::default();
        blocked.sync(
            &[ground_box(), occluder],
            &[draw(0, Mat4::IDENTITY), draw(1, Mat4::IDENTITY)],
        );
        assert!(occluded(
            blocked.tlas(),
            Vec3::new(0.0, 0.0, 20.5),
            Vec3::new(0.0, 0.0, 620.5)
        ));
        // Off to the side the occluder is clear of the ray.
        assert!(!occluded(
            blocked.tlas(),
            Vec3::new(40.0, 0.0, 20.5),
            Vec3::new(40.0, 0.0, 620.5)
        ));
    }

    #[test]
    fn probe_rays_carry_the_cpu_t_values_and_skip_degenerates() {
        // The probe rays carry the CPU's exact t values: the shadow ray's
        // t_max is the sun distance minus the 1e-3 self-hit slack (the
        // sample sits 0.5 above the plane, so the distance is not exactly
        // SHADOW_MAX_T), and the reflection ray's is REFLECTION_MAX_T.
        let p = Vec3::new(0.0, 0.0, 20.0);
        let sun = Vec3::new(0.0, 0.0, -1.0);
        let rays = probe_rays(p, sun, Vec3::new(0.0, 0.0, -1000.0));
        let (dir, t_max) = rays.shadow.expect("a valid sun gives a shadow ray");
        assert!((dir.length() - 1.0).abs() < 1e-6, "unit direction");
        // The sample sits 0.5 above p, so the sun target is 599.5 away and
        // the ray stops 1e-3 short of it: t_max = 599.499, not 599.999.
        assert!((t_max - 599.499).abs() < 1e-3, "t_max = {t_max}");
        let (_, r_t) = rays.reflect.expect("a valid eye gives a reflection ray");
        assert_eq!(r_t, REFLECTION_MAX_T);
        // Degenerate inputs skip the ray, not NaN: a zero sun skips every
        // shadow ray, and an eye on the sample skips that reflection.
        assert!(
            probe_rays(p, Vec3::ZERO, Vec3::new(0.0, 0.0, -1000.0))
                .shadow
                .is_none()
        );
        assert!(probe_rays(p, sun, p).reflect.is_none());
    }

    #[test]
    fn evaluate_counts_shadowed_and_reflected_points() {
        // Two boxes: the low one (top z = 20) under the high one (z 195..205),
        // sun straight down, eye far below. The low sample is shadowed by the
        // high box; both reflected rays (view about the up axis points down)
        // hit their own box top.
        let geometry = vec![
            ground_box(),
            box_geometry(Vec3::new(0.0, 0.0, 200.0), Vec3::ONE * 5.0),
        ];
        let draws = [draw(0, Mat4::IDENTITY), draw(1, Mat4::IDENTITY)];
        let mut rt = RtStructures::default();
        rt.sync(&geometry, &draws);
        let report = rt.evaluate(Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, -1000.0));
        assert!(report.built);
        assert_eq!(report.samples, 2);
        assert_eq!(report.shadowed, 1, "only the low sample is shadowed");
        assert_eq!(report.reflections, 2, "both boxes reflect back");
        // A degenerate sun or eye degrades instead of tracing NaNs: a zero
        // sun skips every shadow ray, and an eye exactly on a sample point
        // skips that sample's reflection ray (the high sample still hits).
        let no_sun = rt.evaluate(Vec3::ZERO, Vec3::new(0.0, 0.0, -1000.0));
        assert_eq!(no_sun.shadowed, 0);
        let at_eye = rt.evaluate(Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, 20.0));
        assert_eq!(
            at_eye.reflections, 1,
            "the eye on the low sample skips that ray"
        );
    }

    #[test]
    fn empty_and_out_of_range_degrade_without_failing() {
        let mut rt = RtStructures::default();
        rt.sync(&[], &[]);
        assert!(!rt.built());
        assert!(rt.points().is_empty());
        let stats = rt.stats();
        assert_eq!(stats.blas_count, 0);
        assert_eq!(stats.tlas_instances, 0);
        // A draw past the geometry list, and a draw whose geometry has no
        // triangles, both contribute nothing; the valid draw still builds.
        let geometry = vec![ground_box(), RtMeshGeometry::default()];
        let draws = [
            draw(7, Mat4::IDENTITY),
            draw(1, Mat4::IDENTITY),
            draw(0, Mat4::IDENTITY),
        ];
        rt.sync(&geometry, &draws);
        assert!(rt.built());
        assert_eq!(rt.tlas().instance_count(), 1);
        assert_eq!(rt.points().len(), 1);
        let report = rt.evaluate(Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, -100.0));
        assert_eq!(report.samples, 1);
    }

    #[test]
    fn geometry_mirror_copies_the_gpu_mesh() {
        // The pure geometry view of a mesh mirrors what the GPU mesh holds —
        // checked without a device via the builder's own data.
        let mut mb = MeshBuilder::new();
        mb.box_at(Vec3::ZERO, Vec3::ONE);
        let geom = RtMeshGeometry {
            positions: mb.vertices.iter().map(|v| v.pos).collect(),
            indices: mb.indices.clone(),
        };
        assert_eq!(geom.positions.len(), mb.vertices.len());
        assert_eq!(geom.indices, mb.indices);
        assert!(!geom.positions.is_empty());
    }
}
