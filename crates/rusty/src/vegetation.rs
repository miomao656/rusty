//! Procedural vegetation: a seeded scatter of trees, grass clumps and rocks
//! over a [`Heightfield`], honouring terrain rules (water line, slope
//! thresholds, plaza/lake exclusions), plus merged world-space meshes per
//! kind for the renderer.
//!
//! The plan is pure CPU: [`VegetationPlan::generate`] samples the heightfield
//! on a seeded rejection loop and returns instance lists; two calls with the
//! same heightfield, config and seed produce bit-equal instances, and a
//! different seed produces different ones. [`VegetationPlan::build_meshes`]
//! bakes the instances into one [`MeshBuilder`] per kind with seeded
//! variation (scale, yaw, canopy blob count, jitter) — merged meshes, not
//! instances: the renderer's GPU instancing seam exists
//! ([`Renderer::add_instance_transforms`](crate::render::renderer::Renderer::add_instance_transforms)),
//! but vegetation bakes its transforms into world-space vertices at build
//! time anyway — one draw per kind, no per-frame instance uploads, no
//! pipeline changes. The trade: no per-frame instance updates and no
//! per-instance frustum culling, in exchange for one draw per kind. (The
//! scene shader ignores `Draw::model`; the instance seam applies its matrix
//! in the vertex stage.)
//!
//! Drawing: register the three meshes with
//! [`Renderer::add_mesh`](crate::render::renderer::Renderer::add_mesh) and
//! one material per kind. Wind sway is a flag-gated hook on the material
//! ([`Material::wind`](crate::render::renderer::Material::wind) — off by
//! default, so every existing frame is byte-identical): the scene shader's
//! vertex stage offsets the vertex by
//! `amplitude · sin(time·freq + hash(world_pos))` while the flag is on, the
//! amplitude carrying the height factor (a grass material sways more than a
//! tree material). The shadow pass does not sway — vegetation shadows stay
//! put, a documented trade of keeping the change inside `scene.wgsl`.
//!
//! Conventions:
//!
//! - **Scatter rules.** Trees need `height > water_line && slope <
//!   tree_slope_max`; grass needs `height > water_line && slope <
//!   grass_slope_max` (above the water line like everything else, and the
//!   gentlest-slope bound of the three is the tree's); rocks need only
//!   `height > water_line`. Exclusions: a plaza disk (`plaza_clear`, 0 =
//!   none) and an optional lake box with a shore margin — pass the consumer's
//!   water footprint, the module does not derive one from the heightfield.
//! - **Counts** are targets: the loop stops at the target or after
//!   `40 × target` attempts, so a plan never exceeds its counts and degrades
//!   (fewer instances) instead of panicking on a hostile heightfield.
//! - **Units** are world ups, Z-up; `Instance::pos` sits on the terrain
//!   surface (the mesh builders seat trunk, clump and rock on it).

use crate::math::{Vec2, Vec3};
use crate::render::mesh::{MeshBuilder, Vertex};
use crate::rng::Rng;
use crate::terrain::Heightfield;

/// Attempts per requested instance before a kind gives up.
const MAX_ATTEMPTS_PER_TARGET: usize = 40;

/// One placed instance: base point on the terrain surface, a uniform scale
/// multiplier, a yaw in radians and a mesh-variation selector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Instance {
    /// Base point, on the terrain surface (world ups).
    pub pos: Vec3,
    /// Uniform scale multiplier applied by the mesh builders.
    pub scale: f32,
    /// Yaw around +Z, radians.
    pub rot: f32,
    /// Variation selector (canopy blob count, clump shape, rock size).
    pub variant: u32,
}

/// An optional rectangular exclusion with a margin around it (the demo's
/// lake footprint + shore band).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LakeExclusion {
    /// Box centre in world XY.
    pub center: Vec2,
    /// Box half extents in world XY.
    pub half: Vec2,
    /// Extra clearance added to every side.
    pub margin: f32,
}

/// Everything [`VegetationPlan::generate`] needs. Counts are targets (see
/// the module doc for the attempt cap); thresholds are slopes in the
/// heightfield's 0..1 convention (0 flat, 1 vertical-ish).
#[derive(Clone, Debug, PartialEq)]
pub struct VegetationConfig {
    /// Seed of the PCG32 stream the whole scatter derives from.
    pub seed: u64,
    /// Requested tree count. Default 64.
    pub trees: usize,
    /// Requested grass-clump count. Default 900.
    pub grass: usize,
    /// Requested rock count. Default 32.
    pub rocks: usize,
    /// Instances must sit above this height (the terrain's water line).
    /// Default 0.0 — every point of a `[0, amplitude]` heightfield.
    pub water_line: f32,
    /// Trees need a slope strictly below this. Default 0.35.
    pub tree_slope_max: f32,
    /// Grass needs a slope strictly below this. Default 0.55.
    pub grass_slope_max: f32,
    /// Plaza exclusion disk radius around the origin; 0 disables it.
    /// Default 0.0.
    pub plaza_clear: f32,
    /// Lake exclusion box; `None` disables it. Default `None`.
    pub lake: Option<LakeExclusion>,
    /// Scatter stays inside `[-limit, limit]²`; `<= 0` falls back to the
    /// heightfield's extent. Default 0.0.
    pub limit: f32,
}

impl Default for VegetationConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            trees: 64,
            grass: 900,
            rocks: 32,
            water_line: 0.0,
            tree_slope_max: 0.35,
            grass_slope_max: 0.55,
            plaza_clear: 0.0,
            lake: None,
            limit: 0.0,
        }
    }
}

/// A generated scatter: instance lists per kind. Pure data — the GPU side is
/// [`Self::build_meshes`].
#[derive(Clone, Debug, PartialEq)]
pub struct VegetationPlan {
    /// Tree instances (trunk + canopy meshes).
    pub trees: Vec<Instance>,
    /// Grass-clump instances (crossed double-sided quads).
    pub grass: Vec<Instance>,
    /// Rock instances (seated icosahedra).
    pub rocks: Vec<Instance>,
    /// The config seed the plan was generated from (drives mesh jitter).
    seed: u64,
}

/// The seed tags that keep the three mesh builders' jitter streams apart.
const TREE_TAG: u64 = 0x7E01;
const GRASS_TAG: u64 = 0x6A12;
const ROCK_TAG: u64 = 0x40C3;

/// True when `(x, y)` falls in a configured exclusion (plaza disk, lake box
/// with margin). The extent limit is applied by the sampler, not here.
fn excluded(cfg: &VegetationConfig, x: f32, y: f32) -> bool {
    if cfg.plaza_clear > 0.0 && (x * x + y * y).sqrt() < cfg.plaza_clear {
        return true;
    }
    if let Some(lake) = &cfg.lake {
        let m = lake.margin.max(0.0);
        if (x - lake.center.x).abs() < lake.half.x + m
            && (y - lake.center.y).abs() < lake.half.y + m
        {
            return true;
        }
    }
    false
}

/// Rejection-sample `target` instances of one kind: uniform positions in
/// `[-limit, limit]²`, exclusions and the kind's rule reject, accepted
/// points draw scale/rot/variant from the shared stream. Deterministic: the
/// stream order is fixed (trees, grass, rocks) and every accepted instance
/// consumes exactly three draws.
fn scatter(
    hf: &Heightfield,
    cfg: &VegetationConfig,
    rng: &mut Rng,
    limit: f32,
    target: usize,
    rule: impl Fn(f32, f32) -> bool,
) -> Vec<Instance> {
    let mut out = Vec::new();
    if target == 0 {
        return out;
    }
    let max_attempts = target.saturating_mul(MAX_ATTEMPTS_PER_TARGET).max(1);
    let mut attempts = 0usize;
    while out.len() < target && attempts < max_attempts {
        attempts += 1;
        let x = rng.range(-limit, limit);
        let y = rng.range(-limit, limit);
        if excluded(cfg, x, y) {
            continue;
        }
        let h = hf.height(x, y);
        let s = hf.slope(x, y);
        if !rule(h, s) {
            continue;
        }
        out.push(Instance {
            pos: Vec3::new(x, y, h),
            scale: rng.range(0.7, 1.3),
            rot: rng.range(0.0, std::f32::consts::TAU),
            variant: rng.uint(4),
        });
    }
    out
}

impl VegetationPlan {
    /// Generate the scatter from a heightfield and a config. Pure: same
    /// inputs → bit-equal instances; different seed → different scatter.
    ///
    /// The rule closures read the config's thresholds; the sampler clamps
    /// `limit` to the heightfield's extent so no sample can clamp onto the
    /// edge and stack duplicates there.
    pub fn generate(hf: &Heightfield, cfg: &VegetationConfig) -> VegetationPlan {
        let mut rng = Rng::new(cfg.seed);
        let extent = hf.config().extent;
        let limit = if cfg.limit.is_finite() && cfg.limit > 0.0 {
            cfg.limit.min(extent)
        } else {
            extent
        };
        let trees = scatter(hf, cfg, &mut rng, limit, cfg.trees, |h, s| {
            h > cfg.water_line && s < cfg.tree_slope_max
        });
        let grass = scatter(hf, cfg, &mut rng, limit, cfg.grass, |h, s| {
            h > cfg.water_line && s < cfg.grass_slope_max
        });
        let rocks = scatter(hf, cfg, &mut rng, limit, cfg.rocks, |h, _| {
            h > cfg.water_line
        });
        VegetationPlan {
            trees,
            grass,
            rocks,
            seed: cfg.seed,
        }
    }

    /// Bake the plan into one world-space [`MeshBuilder`] per kind, with
    /// seeded variation (each kind draws from its own tagged PCG32 stream,
    /// in plan order — two builds of one plan are bit-equal).
    pub fn build_meshes(&self) -> VegetationMeshes {
        let mut trees = MeshBuilder::new();
        for inst in &self.trees {
            build_tree(&mut trees, inst);
        }
        let mut grass = MeshBuilder::new();
        for inst in &self.grass {
            build_grass(&mut grass, inst);
        }
        let mut rocks = MeshBuilder::new();
        for inst in &self.rocks {
            build_rock(&mut rocks, inst);
        }
        VegetationMeshes {
            trees,
            grass,
            rocks,
        }
    }
}

/// One merged mesh per kind, ready for `GpuMesh::new` + `add_mesh`.
pub struct VegetationMeshes {
    /// Trunks and canopies, world space.
    pub trees: MeshBuilder,
    /// Crossed double-sided quads, world space.
    pub grass: MeshBuilder,
    /// Seated icosahedra, world space.
    pub rocks: MeshBuilder,
}

/// A per-instance jitter seed: mixes both position components and the
/// variant so no two instances share a stream (and the build stays a pure
/// function of the plan).
fn jitter_seed(pos: Vec3, variant: u32, tag: u64) -> u64 {
    pos.x.to_bits() as u64
        ^ (pos.y.to_bits() as u64).rotate_left(17)
        ^ (variant as u64).wrapping_mul(0x9E37_79B9)
        ^ tag
}

/// One tree: a trunk box plus one or two canopy icos (the demo's look,
/// in-engine). Subdivisions 1, safe since the ico pushback fix.
fn build_tree(mb: &mut MeshBuilder, inst: &Instance) {
    let mut rng = Rng::new(jitter_seed(inst.pos, inst.variant, TREE_TAG));
    let s = inst.scale;
    let r = 10.0 * s * rng.range(0.85, 1.15);
    let h = 110.0 * s * rng.range(0.85, 1.20);
    mb.box_at(
        Vec3::new(inst.pos.x, inst.pos.y, inst.pos.z + h / 2.0),
        Vec3::new(r, r, h / 2.0),
    );
    // One or two foliage blobs on the trunk top; the yaw rotates the second
    // blob's offset so the rotation reads on asymmetric trees.
    let blobs = 1 + (inst.variant & 1) as usize;
    let (cos, sin) = (inst.rot.cos(), inst.rot.sin());
    for i in 0..blobs {
        let scale = if i == 0 { 1.0 } else { 0.65 };
        let br = rng.range(42.0, 58.0) * s * scale;
        let (dx, dy) = if i == 0 {
            (0.0, 0.0)
        } else {
            let (ox, oy) = (rng.signed() * r, rng.signed() * r);
            (ox * cos - oy * sin, ox * sin + oy * cos)
        };
        let cz = inst.pos.z + h + br * 0.45 + i as f32 * br * 0.5;
        mb.ico(Vec3::new(inst.pos.x + dx, inst.pos.y + dy, cz), br, 1);
    }
}

/// One grass clump: two crossed vertical quads, each pushed with both
/// windings (the scene pass culls back faces; grass reads from any side).
fn build_grass(mb: &mut MeshBuilder, inst: &Instance) {
    let mut rng = Rng::new(jitter_seed(inst.pos, inst.variant, GRASS_TAG));
    let s = inst.scale;
    let gh = rng.range(7.0, 12.0) * s;
    let gw = rng.range(5.0, 8.0) * s;
    let (cos, sin) = (inst.rot.cos(), inst.rot.sin());
    for &(ax, ay) in &[(cos, sin), (-sin, cos)] {
        // Quad corners: base along the clump axis, top lifted by gh.
        let p0 = Vec3::new(
            inst.pos.x - ax * gw / 2.0,
            inst.pos.y - ay * gw / 2.0,
            inst.pos.z,
        );
        let p1 = Vec3::new(
            inst.pos.x + ax * gw / 2.0,
            inst.pos.y + ay * gw / 2.0,
            inst.pos.z,
        );
        let p2 = Vec3::new(p1.x, p1.y, p1.z + gh);
        let p3 = Vec3::new(p0.x, p0.y, p0.z + gh);
        // Face normal: the axis turned 90° in-plane, horizontal.
        let n = Vec3::new(ay, -ax, 0.0);
        let v = |p: Vec3, u: [f32; 2]| Vertex::new(p, n, u, Vec3::new(ax, ay, 0.0));
        let (a, b, c, d) = (
            v(p0, [0.0, 0.0]),
            v(p1, [1.0, 0.0]),
            v(p2, [1.0, 1.0]),
            v(p3, [0.0, 1.0]),
        );
        mb.quad(a, b, c, d);
        // Reverse winding for the back side.
        mb.quad(a, c, b, d);
    }
}

/// One rock: an icosahedron sunk a third of its radius, so it reads as
/// seated, not floating (the demo's recipe).
fn build_rock(mb: &mut MeshBuilder, inst: &Instance) {
    let mut rng = Rng::new(jitter_seed(inst.pos, inst.variant, ROCK_TAG));
    let r = rng.range(10.0, 24.0) * inst.scale;
    mb.ico(
        Vec3::new(inst.pos.x, inst.pos.y, inst.pos.z + r * 0.3),
        r,
        0,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_hf() -> Heightfield {
        Heightfield::new(crate::terrain::TerrainConfig {
            seed: 11,
            extent: 800.0,
            grid: 129,
            amplitude: 300.0,
            flatten: 1.0,
            ..Default::default()
        })
    }

    fn test_cfg() -> VegetationConfig {
        VegetationConfig {
            seed: 7,
            water_line: 45.0,
            plaza_clear: 150.0,
            lake: Some(LakeExclusion {
                center: Vec2::ZERO,
                half: Vec2::new(250.0, 250.0),
                margin: 40.0,
            }),
            limit: 750.0,
            ..Default::default()
        }
    }

    #[test]
    fn same_seed_same_plan_different_seed_different() {
        let hf = test_hf();
        let cfg = test_cfg();
        let a = VegetationPlan::generate(&hf, &cfg);
        let b = VegetationPlan::generate(&hf, &cfg);
        assert_eq!(a, b, "two generations of one seed differ");
        let mut other = cfg.clone();
        other.seed = 8;
        let c = VegetationPlan::generate(&hf, &other);
        // Compare the instance lists themselves, not the plans: the seed
        // field differs by construction, so plan-level inequality would not
        // prove the scatter moved.
        assert_ne!(
            (a.trees.as_slice(), a.grass.as_slice(), a.rocks.as_slice()),
            (c.trees.as_slice(), c.grass.as_slice(), c.rocks.as_slice()),
            "a different seed reused the scatter"
        );
    }

    #[test]
    fn scatter_respects_rules_and_counts() {
        let hf = test_hf();
        let cfg = test_cfg();
        let plan = VegetationPlan::generate(&hf, &cfg);
        assert!(!plan.trees.is_empty() && plan.trees.len() <= cfg.trees);
        assert!(!plan.grass.is_empty() && plan.grass.len() <= cfg.grass);
        assert!(!plan.rocks.is_empty() && plan.rocks.len() <= cfg.rocks);
        for inst in &plan.trees {
            let h = hf.height(inst.pos.x, inst.pos.y);
            assert!((inst.pos.z - h).abs() < 1e-4, "tree off the surface");
            assert!(h > cfg.water_line, "tree below the water line");
            assert!(hf.slope(inst.pos.x, inst.pos.y) < cfg.tree_slope_max);
            assert!(!excluded(&cfg, inst.pos.x, inst.pos.y));
        }
        for inst in &plan.grass {
            let h = hf.height(inst.pos.x, inst.pos.y);
            assert!(h > cfg.water_line, "grass below the water line");
            assert!(hf.slope(inst.pos.x, inst.pos.y) < cfg.grass_slope_max);
            assert!(!excluded(&cfg, inst.pos.x, inst.pos.y));
        }
        for inst in &plan.rocks {
            let h = hf.height(inst.pos.x, inst.pos.y);
            assert!(h > cfg.water_line, "rock below the water line");
            assert!(!excluded(&cfg, inst.pos.x, inst.pos.y));
        }
    }

    #[test]
    fn meshes_are_deterministic_and_nonempty() {
        let hf = test_hf();
        let plan = VegetationPlan::generate(&hf, &test_cfg());
        let a = plan.build_meshes();
        let b = plan.build_meshes();
        assert_eq!(a.trees.vertices, b.trees.vertices);
        assert_eq!(a.grass.vertices, b.grass.vertices);
        assert_eq!(a.rocks.vertices, b.rocks.vertices);
        assert!(!a.trees.is_empty());
        assert!(!a.grass.is_empty());
        assert!(!a.rocks.is_empty());
        // A tree is a trunk box (12 tris) + 1..2 canopy icos (20·4^sub divs):
        // subdivisions 1 → 80 tris each. Bounds: 1..2 blobs.
        let tris = a.trees.index_count() / 3;
        assert!(tris >= plan.trees.len() as u32 * 32 && tris <= plan.trees.len() as u32 * 192);
    }

    #[test]
    fn zero_targets_give_empty_kinds() {
        let hf = test_hf();
        let cfg = VegetationConfig {
            trees: 0,
            grass: 0,
            rocks: 0,
            ..Default::default()
        };
        let plan = VegetationPlan::generate(&hf, &cfg);
        assert!(plan.trees.is_empty() && plan.grass.is_empty() && plan.rocks.is_empty());
    }

    #[test]
    fn hostile_config_degrades_not_panics() {
        // Zero extent/amplitude clamps inside Heightfield; a NaN limit falls
        // back to the extent. Nothing panics, lists stay within targets.
        let hf = Heightfield::new(crate::terrain::TerrainConfig {
            seed: 0,
            extent: 0.0,
            amplitude: 0.0,
            grid: 0,
            ..Default::default()
        });
        let cfg = VegetationConfig {
            seed: 1,
            limit: f32::NAN,
            water_line: f32::NAN,
            ..Default::default()
        };
        let plan = VegetationPlan::generate(&hf, &cfg);
        assert!(plan.trees.len() <= cfg.trees);
        assert!(plan.grass.len() <= cfg.grass);
        assert!(plan.rocks.len() <= cfg.rocks);
        let meshes = plan.build_meshes();
        assert!(meshes.trees.is_empty() && meshes.grass.is_empty() && meshes.rocks.is_empty());
    }
}
