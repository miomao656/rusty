//! The generated walkthrough world.
//!
//! [`Scene::new`] builds everything the `walk` example renders around the
//! scripted path: the concrete floor, a deterministic forest — each tree a
//! tapered 2–3 segment trunk under a 3–5 blob icosahedron canopy, seeded
//! per tree, all trunks and all foliage merged into one mesh each — a
//! raised stream canal with bank
//! colliders and the animated wave grid for the water ([`water::Water`],
//! stepped every frame from the sim clock), a walk-in house with a gable
//! roof and a warm interior light, two lantern posts along the path, and a
//! ring of distant mountain peaks.
//!
//! Every scatter decision comes from [`rusty::rng::Rng`] seeded with the
//! run's seed — no wall clock, no hash-map iteration order — so the same
//! seed always produces the identical world, the identical evidence line
//! and the identical screenshot. The pure placement helpers ([`Site`],
//! [`dist_to_segment`], [`treehash`]) live here as unit-tested functions:
//! they decide where trees may stand and fingerprint the resulting forest
//! for the evidence line.
//!
//! The [`animal::Herd`] of wandering quadrupeds is built at the end of the
//! same rng stream (forest → mountains → animals), so tree and mountain
//! placement is byte-identical to a build without animals.

use crate::animal::Herd;
use crate::water::Water;
use rusty::asset::texture::TexId;
use rusty::render::mesh::{GpuMesh, MeshBuilder, Vertex};
use rusty::render::{Camera, Draw, Material, PointLightGpu, SceneView};
use rusty::rng::Rng;
use rusty::{Engine, Mat4, Vec3};

/// Half-size of the ground quad and its collider, ups.
const GROUND: f32 = 2000.0;

/// The scripted walk's two straight legs as `(ax, ay, bx, by)`: the spawn
/// east along +X, then the strafe north along +Y. The fixed offscreen
/// script ends near (622, 343); these legs model the corridor the trees
/// must keep clear so the player never walks into a trunk.
const PATH_LEGS: [(f32, f32, f32, f32); 2] = [(0.0, 0.0, 640.0, 0.0), (640.0, 0.0, 640.0, 380.0)];
/// Half-width of the tree-free corridor around the path legs, ups.
const PATH_CLEAR: f32 = 80.0;
/// Radius around the spawn kept clear of trees, ups.
const SPAWN_CLEAR: f32 = 150.0;
/// The stream corridor kept clear of trees, as `(min_y, max_y)`: the banks
/// at y∈[380,480] plus a 50 ups margin.
const STREAM_CLEAR_Y: (f32, f32) = (330.0, 530.0);
/// The house footprint plus a 20 ups margin, as `(min_x, min_y, max_x, max_y)`.
const HOUSE_CLEAR: (f32, f32, f32, f32) = (820.0, 530.0, 980.0, 670.0);
/// Trees scatter over `[-SCATTER, SCATTER]²`, inside the ground quad.
pub const SCATTER: f32 = 1900.0;
/// Mountain peaks ringing the scene at radius 1700..1900 ups.
const PEAKS: u32 = 12;
/// The two lantern posts along the path, as `(x, y)`.
const LANTERNS: [(f32, f32); 2] = [(300.0, -110.0), (720.0, 180.0)];

/// Distance from `(px, py)` to the segment `(ax, ay)—(bx, by)`, clamped to
/// the segment. A degenerate (zero-length) segment measures the distance to
/// its point, so callers never divide by zero.
pub fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let (dx, dy) = (bx - ax, by - ay);
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-9 {
        return ((px - ax).powi(2) + (py - ay).powi(2)).sqrt();
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / len_sq).clamp(0.0, 1.0);
    let cx = ax + t * dx;
    let cy = ay + t * dy;
    ((px - cx).powi(2) + (py - cy).powi(2)).sqrt()
}

/// The placement site: everything a scattered tree must stay out of. Built
/// from the fixed scene layout, it is the single source of truth for the
/// tree-free zones; [`Site::tree_ok`] is the pure test the scatter and the
/// unit tests share.
#[derive(Clone, Copy, Debug)]
pub struct Site {
    /// Radius around the spawn kept clear, ups.
    pub spawn_clear: f32,
    /// The stream corridor as `(min_y, max_y)`, ups.
    pub stream_y: (f32, f32),
    /// The house footprint plus margin as `(min_x, min_y, max_x, max_y)`, ups.
    pub house: (f32, f32, f32, f32),
    /// The scripted path legs as `(ax, ay, bx, by)`.
    pub paths: [(f32, f32, f32, f32); 2],
    /// Half-width of the tree-free corridor around the path legs, ups.
    pub path_clear: f32,
}

impl Default for Site {
    fn default() -> Site {
        Site {
            spawn_clear: SPAWN_CLEAR,
            stream_y: STREAM_CLEAR_Y,
            house: HOUSE_CLEAR,
            paths: PATH_LEGS,
            path_clear: PATH_CLEAR,
        }
    }
}

impl Site {
    /// True when `(x, y)` is clear of the spawn, the stream corridor, the
    /// house footprint and both path corridors — everywhere a trunk may
    /// stand.
    pub fn tree_ok(&self, x: f32, y: f32) -> bool {
        if (x * x + y * y).sqrt() < self.spawn_clear {
            return false;
        }
        if y >= self.stream_y.0 && y <= self.stream_y.1 {
            return false;
        }
        let (hx0, hy0, hx1, hy1) = self.house;
        if x >= hx0 && x <= hx1 && y >= hy0 && y <= hy1 {
            return false;
        }
        self.paths
            .iter()
            .all(|&(ax, ay, bx, by)| dist_to_segment(x, y, ax, ay, bx, by) >= self.path_clear)
    }
}

/// FNV-1a over the rounded tree positions: a cheap deterministic fingerprint
/// of the forest. Different seeds scatter different positions and so
/// produce different hashes — the evidence line's `treehash=`.
pub fn treehash(positions: &[(f32, f32)]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &(x, y) in positions {
        for b in (x.round() as i64)
            .to_le_bytes()
            .into_iter()
            .chain((y.round() as i64).to_le_bytes())
        {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The generated scene: every mesh, material, collider and light the walk
/// example renders, plus the counts the evidence line reports.
pub struct Scene {
    draws: Vec<Draw>,
    shadow_draws: Vec<Draw>,
    lights: Vec<PointLightGpu>,
    /// Trees placed by the scatter (≥ 30 by construction).
    pub trees: usize,
    /// Mountain peaks on the ring.
    pub mountains: usize,
    /// FNV-1a fingerprint of the tree positions.
    pub treehash: u64,
    /// Point lights in the scene (the house light and the lanterns).
    pub light_count: usize,
    /// The wandering quadrupeds, updated and drawn every frame.
    pub animals: Herd,
    /// The animated stream water: stepped every frame from the sim clock.
    pub water: Water,
    /// Foliage icosahedron blobs placed by the forest builder (3–5 per
    /// tree). With `foliage_verts`, exposes the canopy mesh size for
    /// review; the binary prints neither. The unit test
    /// `foliage_uses_subdiv_one` pins the per-ico vertex constants these
    /// counts ride on.
    #[allow(dead_code)] // exposure for review; see foliage_uses_subdiv_one
    pub foliage_icos: usize,
    /// Vertices in the merged foliage mesh — the sum over the placed
    /// blobs: 240 each at subdivisions 1 (`MeshBuilder::ico` emits 80
    /// faces × 3 vertices, non-indexed), 60 at subdivisions 0 (a quarter
    /// of the satellites drop to it). Review exposure, like `foliage_icos`.
    #[allow(dead_code)] // exposure for review; see foliage_uses_subdiv_one
    pub foliage_verts: usize,
}

impl Scene {
    /// Build the whole world for `seed`: floor, forest, stream, house,
    /// mountains and lights, with their colliders. Deterministic — the same
    /// seed always produces the same scene.
    pub fn new(engine: &mut Engine, seed: u64) -> Scene {
        let mut rng = Rng::new(seed);
        let site = Site::default();

        let (ground_mesh, ground_mat) = build_ground(engine);
        let ground = Draw {
            mesh: ground_mesh,
            material: ground_mat,
            model: Mat4::IDENTITY,
        };
        let forest = build_forest(engine, &mut rng, &site);
        let (lantern_mesh, lantern_lights) = build_lanterns(engine);
        // The animated water grid: indices and the t = 0 vertices upload at
        // build time; the example steps it every frame from the sim clock.
        let water = Water::build(engine);
        let (banks_mesh, banks_mat) = build_stream(engine);
        let (walls_mesh, walls_mat, roof_mesh, roof_mat, house_light) = build_house(engine);
        let (mountain_mesh, mountain_mat, peaks) = build_mountains(engine, &mut rng);
        // Animals last on the same rng stream: the forest and mountains are
        // byte-identical to a build without them, and the herd continues the
        // stream for its wander decisions.
        let animals = Herd::build(engine, &mut rng, &forest.positions);

        let mut draws = vec![ground];
        if let Some(trunks) = forest.trunks {
            draws.push(Draw {
                mesh: trunks,
                material: forest.trunk_mat,
                model: Mat4::IDENTITY,
            });
        }
        if let Some(foliage) = forest.foliage {
            draws.push(Draw {
                mesh: foliage,
                material: forest.foliage_mat,
                model: Mat4::IDENTITY,
            });
        }
        draws.push(Draw {
            mesh: lantern_mesh,
            material: forest.trunk_mat,
            model: Mat4::IDENTITY,
        });
        draws.push(water.draw());
        draws.push(Draw {
            mesh: banks_mesh,
            material: banks_mat,
            model: Mat4::IDENTITY,
        });
        draws.push(Draw {
            mesh: walls_mesh,
            material: walls_mat,
            model: Mat4::IDENTITY,
        });
        draws.push(Draw {
            mesh: roof_mesh,
            material: roof_mat,
            model: Mat4::IDENTITY,
        });
        if let Some(mountains) = mountain_mesh {
            draws.push(Draw {
                mesh: mountains,
                material: mountain_mat,
                model: Mat4::IDENTITY,
            });
        }

        // Shadow casters: the ground, the trunks and the house walls. The
        // fit box is ground-dominated (±2000 ups) either way; the trunks
        // (≤ ±1900, z ≤ ~160) and walls (z ≤ 60) add at most a small z
        // extent. Mountains, water, banks and foliage are excluded — they
        // are scenery or receivers, and distant peaks would stretch the
        // 2048² map for shadows nobody sees.
        let mut shadow_draws = vec![ground];
        if let Some(trunks) = forest.trunks {
            shadow_draws.push(Draw {
                mesh: trunks,
                material: forest.trunk_mat,
                model: Mat4::IDENTITY,
            });
        }
        shadow_draws.push(Draw {
            mesh: walls_mesh,
            material: walls_mat,
            model: Mat4::IDENTITY,
        });

        let mut lights = vec![house_light];
        lights.extend(lantern_lights);
        let light_count = lights.len();

        Scene {
            draws,
            shadow_draws,
            lights,
            trees: forest.positions.len(),
            mountains: peaks,
            treehash: treehash(&forest.positions),
            light_count,
            animals,
            water,
            foliage_icos: forest.icos,
            foliage_verts: forest.verts,
        }
    }

    /// The frame's scene view: the whole world under the player camera,
    /// with the cube example's sun and fog, the house light and the
    /// lanterns.
    pub fn scene_view(&self, camera: Camera, time: f32) -> SceneView {
        let mut draws = self.draws.clone();
        draws.extend(self.animals.draws().iter().copied());
        SceneView {
            camera,
            sun_dir: Vec3::new(0.5, 0.5, 0.7).normalized(),
            fog_color: [0.42, 0.46, 0.52],
            fog_density: 0.00011,
            draws,
            shadow_draws: self.shadow_draws.clone(),
            lights: self.lights.clone(),
            time,
        }
    }
}

/// The floor: one huge quad at z = 0 with tiled concrete UVs, and a static
/// box collider whose top face is the same plane, so the player capsule
/// stands on z = 0.
fn build_ground(engine: &mut Engine) -> (u32, u32) {
    let device = &engine.gpu.device;
    let uv = |x: f32, y: f32| [x / 64.0, y / 64.0];
    let mut gm = MeshBuilder::new();
    gm.quad(
        Vertex::new(
            Vec3::new(-GROUND, -GROUND, 0.0),
            Vec3::Z,
            uv(-GROUND, -GROUND),
            Vec3::X,
        ),
        Vertex::new(
            Vec3::new(GROUND, -GROUND, 0.0),
            Vec3::Z,
            uv(GROUND, -GROUND),
            Vec3::X,
        ),
        Vertex::new(
            Vec3::new(GROUND, GROUND, 0.0),
            Vec3::Z,
            uv(GROUND, GROUND),
            Vec3::X,
        ),
        Vertex::new(
            Vec3::new(-GROUND, GROUND, 0.0),
            Vec3::Z,
            uv(-GROUND, GROUND),
            Vec3::X,
        ),
    );
    let ground_mesh = engine.renderer.add_mesh(GpuMesh::new(device, &gm));
    let ground_mat = engine.renderer.add_material(
        Material::new(TexId::ConcreteFloor)
            .tinted([0.6, 0.62, 0.68, 1.0])
            .rough(0.9)
            .glow(1.1),
    );
    // The static floor collider under the drawn quad, top face at z = 0
    // (the same pattern the demo uses to settle its props).
    engine.physics.add_box(
        Vec3::new(0.0, 0.0, -50.0),
        Vec3::new(GROUND, GROUND, 50.0),
        0.0,
    );
    (ground_mesh, ground_mat)
}

/// The forest's GPU side and collider count.
struct Forest {
    /// All trunks (and nothing else) merged into one mesh; `None` only if
    /// the scatter placed no tree at all, which the placement area makes
    /// unreachable — the guard keeps an empty builder from reaching the GPU.
    trunks: Option<u32>,
    /// All foliage blobs merged into one mesh.
    foliage: Option<u32>,
    trunk_mat: u32,
    foliage_mat: u32,
    /// The placed tree positions, in scatter order.
    positions: Vec<(f32, f32)>,
    /// Foliage icosahedron blobs placed (3–5 per tree).
    icos: usize,
    /// Vertex count of the merged foliage mesh.
    verts: usize,
}

/// The per-tree shape knobs the scatter records: the collider footprint
/// `(r, h)` and the geometry counts the unit tests bound.
struct TreeShape {
    /// Trunk base half-width, ups.
    r: f32,
    /// Trunk height, ups.
    h: f32,
    /// Stacked trunk segments (2..=3).
    #[allow(dead_code)] // the budget test reads it; the mesh carries no count
    segs: usize,
    /// Canopy icosahedron blobs (3..=5).
    blobs: usize,
}

/// The forest's CPU side: the merged trunk and foliage meshes plus the
/// scatter bookkeeping — positions, per-tree collider footprints and the
/// foliage blob count — before anything reaches the GPU or rapier. Pure:
/// two calls with one seed produce bit-equal meshes (the determinism the
/// unit tests pin).
struct ForestMeshes {
    /// All trunks merged into one builder.
    trunks: MeshBuilder,
    /// All foliage blobs merged into one builder.
    foliage: MeshBuilder,
    /// The placed tree positions, in scatter order.
    positions: Vec<(f32, f32)>,
    /// Per-tree collider footprints `(x, y, r, h)`, in scatter order — one
    /// static box per tree, the single-box trunk collider kept across the
    /// geometry upgrades so physics stays byte-identical.
    colliders: Vec<(f32, f32, f32, f32)>,
    /// Foliage icosahedron blobs placed.
    icos: usize,
}

/// One tree into the merged builders: a tapered trunk of 2..=3 stacked box
/// segments narrowing upward and leaning along a seeded offset, under a
/// canopy of 3..=5 icosahedron blobs — a main blob on the leaned trunk top
/// plus satellites ringing it at seeded angles, distances, radii and
/// subdivisions. Every draw comes from `rng`, so the same seed grows the
/// same tree. Returns the shape knobs for the collider and the tests.
fn add_tree(
    rng: &mut Rng,
    trunks: &mut MeshBuilder,
    foliage: &mut MeshBuilder,
    x: f32,
    y: f32,
) -> TreeShape {
    let r = rng.range(8.0, 14.0);
    let h = rng.range(80.0, 160.0);
    // Tapered trunk: 2..=3 stacked constant-radius box segments at their
    // mid-height radii (a stepped taper — low-poly discipline), narrowing
    // to 0.5 r at the top and offset along a seeded lean (≤ ~0.07 h at the
    // top) so the trunk reads as leaning, not plumb. The canopy anchors on
    // the leaned top, so the crown follows the lean.
    let segs = 2 + rng.uint(2) as usize;
    let lean = (rng.signed() * h * 0.05, rng.signed() * h * 0.05);
    for i in 0..segs {
        let t = (i as f32 + 0.5) / segs as f32;
        let rad = r * (1.0 - 0.5 * t);
        trunks.box_at(
            Vec3::new(x + lean.0 * t, y + lean.1 * t, h * t),
            Vec3::new(rad, rad, h / (2.0 * segs as f32)),
        );
    }
    // Canopy: 3..=5 blobs. The main blob sits on the trunk top; every
    // satellite overlaps it (3D distance ≤ ~1.07 main_r < main_r + br), so
    // the cluster reads as one crown with an irregular silhouette instead
    // of one sphere. Subdivisions vary — a satellite drops to 0 a quarter
    // of the time; safe since the ico pushback fix (e31c3b7) projects
    // midpoints along the direction from the center, keeping an off-origin
    // subdivided icosahedron on its sphere.
    let blobs = 3 + rng.uint(3) as usize;
    let top = Vec3::new(x + lean.0, y + lean.1, h);
    let main_r = rng.range(34.0, 56.0);
    for i in 0..blobs {
        if i == 0 {
            foliage.ico(top + Vec3::Z * (main_r * 0.35), main_r, 1);
            continue;
        }
        let ang = rng.range(0.0, std::f32::consts::TAU);
        let dist = main_r * rng.range(0.45, 0.95);
        let br = main_r * rng.range(0.45, 0.75);
        let dz = rng.range(-0.2, 0.5) * main_r;
        let sub = if rng.uint(4) == 0 { 0 } else { 1 };
        let c = Vec3::new(
            top.x + ang.cos() * dist,
            top.y + ang.sin() * dist,
            top.z + main_r * 0.35 + dz,
        );
        foliage.ico(c, br, sub);
    }
    TreeShape { r, h, segs, blobs }
}

/// The scatter: 36..=50 trees placed by `rng` over the ground that
/// [`Site::tree_ok`] clears (spawn, stream corridor, house footprint, path
/// corridor), each grown by [`add_tree`].
fn scatter_forest(rng: &mut Rng, site: &Site) -> ForestMeshes {
    let mut trunks = MeshBuilder::new();
    let mut foliage = MeshBuilder::new();
    let mut positions = Vec::new();
    let mut colliders = Vec::new();
    let mut icos = 0usize;
    let count = 36 + rng.uint(15) as usize;
    let mut attempts = 0;
    while positions.len() < count && attempts < count * 200 {
        attempts += 1;
        let x = rng.range(-SCATTER, SCATTER);
        let y = rng.range(-SCATTER, SCATTER);
        if !site.tree_ok(x, y) {
            continue;
        }
        let shape = add_tree(rng, &mut trunks, &mut foliage, x, y);
        icos += shape.blobs;
        colliders.push((x, y, shape.r, shape.h));
        positions.push((x, y));
    }
    ForestMeshes {
        trunks,
        foliage,
        positions,
        colliders,
        icos,
    }
}

/// The forest: the scatter's merged meshes onto the GPU, one static box
/// collider per tree, and the two materials. All trunks merge into one
/// mesh and all foliage into another — two draw calls, not 50 — with the
/// per-tree variation carried by geometry (size, blob count, offsets),
/// since one merged mesh means one material per part. Trunks are solid:
/// one static box collider each.
fn build_forest(engine: &mut Engine, rng: &mut Rng, site: &Site) -> Forest {
    let device = &engine.gpu.device;
    let meshes = scatter_forest(rng, site);
    // Trunks are solid: one static box collider each, in scatter order.
    for &(x, y, r, h) in &meshes.colliders {
        engine
            .physics
            .add_box(Vec3::new(x, y, h / 2.0), Vec3::new(r, r, h / 2.0), 0.0);
    }
    let trunk_mat = engine.renderer.add_material(
        Material::new(TexId::Wood)
            .tinted([0.95, 0.90, 0.85, 1.0])
            .rough(0.9),
    );
    let foliage_mat = engine.renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.30, 0.50, 0.24, 1.0])
            .rough(0.95),
    );
    let verts = meshes.foliage.vertex_count() as usize;
    Forest {
        trunks: (!meshes.trunks.is_empty()).then(|| {
            engine
                .renderer
                .add_mesh(GpuMesh::new(device, &meshes.trunks))
        }),
        foliage: (!meshes.foliage.is_empty()).then(|| {
            engine
                .renderer
                .add_mesh(GpuMesh::new(device, &meshes.foliage))
        }),
        trunk_mat,
        foliage_mat,
        positions: meshes.positions,
        icos: meshes.icos,
        verts,
    }
}

/// The two lantern posts along the path: small wood boxes merged into one
/// mesh (drawn with the trunk material) with a warm point light each.
/// Scenery only — no colliders, like the mountains.
fn build_lanterns(engine: &mut Engine) -> (u32, Vec<PointLightGpu>) {
    let device = &engine.gpu.device;
    let mut mb = MeshBuilder::new();
    for &(x, y) in &LANTERNS {
        mb.box_at(Vec3::new(x, y, 50.0), Vec3::new(4.0, 4.0, 50.0));
    }
    let mesh = engine.renderer.add_mesh(GpuMesh::new(device, &mb));
    let lights = LANTERNS
        .iter()
        .map(|&(x, y)| PointLightGpu {
            position: Vec3::new(x, y, 108.0),
            radius: 150.0,
            color: [1.0, 0.75, 0.45],
            intensity: 2.2,
        })
        .collect();
    (mesh, lights)
}

/// The stream's banks: the two raised strips (z ∈ [0, 14]) flanking the
/// canal with box colliders, so the player cannot walk through the water.
/// The canal crosses the +Y direction around y ≈ 420, so the scripted
/// strafe's end at y ≈ 343 faces it, and it sits ON the floor — no hole in
/// the ground, no collider/visual mismatch. The water surface itself is
/// [`Water`]'s animated grid, built by [`Water::build`] and stepped every
/// frame. Returns `(banks_mesh, banks_mat)`.
fn build_stream(engine: &mut Engine) -> (u32, u32) {
    let device = &engine.gpu.device;
    let mut banks = MeshBuilder::new();
    banks.box_at(Vec3::new(0.0, 390.0, 7.0), Vec3::new(1500.0, 10.0, 7.0));
    banks.box_at(Vec3::new(0.0, 470.0, 7.0), Vec3::new(1500.0, 10.0, 7.0));
    engine.physics.add_box(
        Vec3::new(0.0, 390.0, 7.0),
        Vec3::new(1500.0, 10.0, 7.0),
        0.0,
    );
    engine.physics.add_box(
        Vec3::new(0.0, 470.0, 7.0),
        Vec3::new(1500.0, 10.0, 7.0),
        0.0,
    );
    let banks_mesh = engine.renderer.add_mesh(GpuMesh::new(device, &banks));
    let banks_mat = engine.renderer.add_material(
        Material::new(TexId::ConcreteWall)
            .tinted([0.55, 0.56, 0.58, 1.0])
            .rough(0.9),
    );
    (banks_mesh, banks_mat)
}

/// The house at (900, 600), right of the path end: wall segments around a
/// 36 ups door gap in the south wall and a 24×24 window gap in the east
/// wall (a ~120×100 footprint, 60 ups tall), a two-quad gable roof meeting
/// at a ridge 25 ups above the wall tops, a wood interior floor at z = 1,
/// a box collider per wall segment (the door gap stays open — the door is
/// wider than the 32 ups capsule so the player can walk in), and a warm
/// point light inside. Returns `(walls_mesh, walls_mat, roof_mesh,
/// roof_mat, house_light)`.
fn build_house(engine: &mut Engine) -> (u32, u32, u32, u32, PointLightGpu) {
    let device = &engine.gpu.device;
    // Wall segments as (center, half) boxes: the south wall split around
    // the door (x∈[882,918]), the east wall split around the window
    // (y∈[588,612], z∈[24,48]).
    let walls = [
        ((861.0, 550.0, 30.0), (21.0, 8.0, 30.0)), // south wall, west of the door
        ((939.0, 550.0, 30.0), (21.0, 8.0, 30.0)), // south wall, east of the door
        ((900.0, 650.0, 30.0), (60.0, 8.0, 30.0)), // north wall
        ((840.0, 600.0, 30.0), (8.0, 50.0, 30.0)), // west wall
        ((960.0, 600.0, 12.0), (8.0, 12.0, 12.0)), // east wall below the window
        ((960.0, 600.0, 54.0), (8.0, 12.0, 6.0)),  // east wall above the window
        ((960.0, 569.0, 30.0), (8.0, 19.0, 30.0)), // east wall, south of the window
        ((960.0, 631.0, 30.0), (8.0, 19.0, 30.0)), // east wall, north of the window
    ];
    let mut walls_mb = MeshBuilder::new();
    for &(c, h) in &walls {
        let center = Vec3::new(c.0, c.1, c.2);
        let half = Vec3::new(h.0, h.1, h.2);
        walls_mb.box_at(center, half);
        engine.physics.add_box(center, half, 0.0);
    }
    // Interior floor, z = +1, inside the walls.
    let uv = |x: f32, y: f32| [x / 64.0, y / 64.0];
    walls_mb.quad(
        Vertex::new(
            Vec3::new(848.0, 558.0, 1.0),
            Vec3::Z,
            uv(848.0, 558.0),
            Vec3::X,
        ),
        Vertex::new(
            Vec3::new(952.0, 558.0, 1.0),
            Vec3::Z,
            uv(952.0, 558.0),
            Vec3::X,
        ),
        Vertex::new(
            Vec3::new(952.0, 642.0, 1.0),
            Vec3::Z,
            uv(952.0, 642.0),
            Vec3::X,
        ),
        Vertex::new(
            Vec3::new(848.0, 642.0, 1.0),
            Vec3::Z,
            uv(848.0, 642.0),
            Vec3::X,
        ),
    );
    let walls_mesh = engine.renderer.add_mesh(GpuMesh::new(device, &walls_mb));
    let walls_mat = engine.renderer.add_material(
        Material::new(TexId::Wood)
            .tinted([0.88, 0.78, 0.66, 1.0])
            .rough(0.85),
    );
    // Gable roof: two sloped quads meeting at a ridge 25 ups above the wall
    // tops, with a 10 ups overhang. No colliders, no shadows.
    let mut roof_mb = MeshBuilder::new();
    sloped_quad(
        &mut roof_mb,
        Vec3::new(830.0, 540.0, 60.0),
        Vec3::new(970.0, 540.0, 60.0),
        Vec3::new(970.0, 600.0, 85.0),
        Vec3::new(830.0, 600.0, 85.0),
    );
    sloped_quad(
        &mut roof_mb,
        Vec3::new(830.0, 600.0, 85.0),
        Vec3::new(970.0, 600.0, 85.0),
        Vec3::new(970.0, 660.0, 60.0),
        Vec3::new(830.0, 660.0, 60.0),
    );
    let roof_mesh = engine.renderer.add_mesh(GpuMesh::new(device, &roof_mb));
    let roof_mat = engine.renderer.add_material(
        Material::new(TexId::Rust)
            .tinted([0.55, 0.36, 0.26, 1.0])
            .rough(0.6)
            .metal(0.4),
    );
    let light = PointLightGpu {
        position: Vec3::new(900.0, 600.0, 40.0),
        radius: 200.0,
        color: [1.0, 0.72, 0.42],
        intensity: 2.6,
    };
    (walls_mesh, walls_mat, roof_mesh, roof_mat, light)
}

/// Add a quad from four explicit corners (CCW seen from the front), the
/// normal taken from the first three, UVs from world x/y.
fn sloped_quad(mb: &mut MeshBuilder, a: Vec3, b: Vec3, c: Vec3, d: Vec3) {
    let n = (b - a).cross(c - a).normalized();
    let uv = |v: Vec3| [v.x / 64.0, v.y / 64.0];
    mb.quad(
        Vertex::new(a, n, uv(a), Vec3::X),
        Vertex::new(b, n, uv(b), Vec3::X),
        Vertex::new(c, n, uv(c), Vec3::X),
        Vertex::new(d, n, uv(d), Vec3::X),
    );
}

/// The mountains: [`PEAKS`] three-sided peaks ringing the scene at radius
/// 1700..1900 ups — on the ground quad's edge — 300..700 ups tall, Rock
/// tinted blue-grey, merged into one mesh. Scenery: no colliders, no
/// shadows. Returns `(mesh_or_none, material, peaks_emitted)`.
fn build_mountains(engine: &mut Engine, rng: &mut Rng) -> (Option<u32>, u32, usize) {
    let device = &engine.gpu.device;
    let mut mb = MeshBuilder::new();
    let mut peaks = 0usize;
    for i in 0..PEAKS {
        let angle = i as f32 * std::f32::consts::TAU / PEAKS as f32 + rng.range(-0.18, 0.18);
        let rad = rng.range(1700.0, 1900.0);
        let px = angle.cos() * rad;
        let py = angle.sin() * rad;
        let h = rng.range(300.0, 700.0);
        let base_r = rng.range(220.0, 380.0);
        // Three base corners per peak, jittered around the ring position;
        // the CCW-from-above order keeps the face winding outward.
        let mut base = [Vec3::ZERO; 3];
        for (k, slot) in base.iter_mut().enumerate() {
            let ba = angle + k as f32 * std::f32::consts::TAU / 3.0 + rng.range(-0.3, 0.3);
            let br = base_r * rng.range(0.75, 1.25);
            *slot = Vec3::new(px + ba.cos() * br, py + ba.sin() * br, 0.0);
        }
        let apex = Vec3::new(px, py, h);
        let uv = |v: Vec3| [v.x / 128.0, v.y / 128.0];
        let mut emitted = 0;
        for k in 0..3 {
            let a = base[k];
            let b = base[(k + 1) % 3];
            let raw = (b - a).cross(apex - a);
            let len = raw.length();
            if len < 1e-6 {
                // Degenerate face — skip it rather than emit a NaN normal.
                continue;
            }
            // The face centre points away from the peak axis; flip the
            // winding (and the normal) when the raw cross points inward, so
            // every face is CCW seen from outside and survives backface
            // culling.
            let outward = Vec3::new(
                (a.x + b.x + apex.x) / 3.0 - px,
                (a.y + b.y + apex.y) / 3.0 - py,
                0.0,
            );
            let (va, vb, vc) = if raw.dot(outward) >= 0.0 {
                let n = raw / len;
                (
                    Vertex::new(a, n, uv(a), Vec3::X),
                    Vertex::new(b, n, uv(b), Vec3::X),
                    Vertex::new(apex, n, uv(apex), Vec3::X),
                )
            } else {
                let n = raw / len * -1.0;
                (
                    Vertex::new(a, n, uv(a), Vec3::X),
                    Vertex::new(apex, n, uv(apex), Vec3::X),
                    Vertex::new(b, n, uv(b), Vec3::X),
                )
            };
            mb.triangle(va, vb, vc);
            emitted += 1;
        }
        if emitted > 0 {
            peaks += 1;
        }
    }
    let mat = engine.renderer.add_material(
        Material::new(TexId::Rock)
            .tinted([0.45, 0.48, 0.55, 1.0])
            .rough(0.95),
    );
    let mesh = (!mb.is_empty()).then(|| engine.renderer.add_mesh(GpuMesh::new(device, &mb)));
    (mesh, mat, peaks)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Perpendicular distance mid-segment, and clamping to the endpoints.
    #[test]
    fn dist_to_segment_is_perpendicular_and_clamped() {
        // Segment along x from (0,0) to (10,0).
        assert!((dist_to_segment(5.0, 3.0, 0.0, 0.0, 10.0, 0.0) - 3.0).abs() < 1e-4);
        // Past either end: distance to the endpoint.
        assert!((dist_to_segment(-3.0, 4.0, 0.0, 0.0, 10.0, 0.0) - 5.0).abs() < 1e-4);
        assert!((dist_to_segment(16.0, 0.0, 0.0, 0.0, 10.0, 0.0) - 6.0).abs() < 1e-4);
        // A diagonal segment: (0,1) sits 1/√2 off the line y = x.
        let d = dist_to_segment(0.0, 1.0, 0.0, 0.0, 2.0, 2.0);
        assert!((d - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
    }

    /// A zero-length segment measures to its point — no division by zero.
    #[test]
    fn dist_to_segment_handles_degenerate_segment() {
        let d = dist_to_segment(3.0, 4.0, 0.0, 0.0, 0.0, 0.0);
        assert!((d - 5.0).abs() < 1e-4);
    }

    /// Every exclusion zone rejects: spawn radius, stream corridor, house
    /// footprint, both path corridors.
    #[test]
    fn tree_ok_rejects_every_exclusion_zone() {
        let site = Site::default();
        assert!(!site.tree_ok(50.0, 0.0), "spawn radius");
        assert!(!site.tree_ok(0.0, 30.0), "spawn radius");
        assert!(!site.tree_ok(0.0, 420.0), "stream corridor");
        assert!(!site.tree_ok(-1000.0, 380.0), "stream corridor edge");
        assert!(!site.tree_ok(900.0, 600.0), "house footprint");
        assert!(!site.tree_ok(830.0, 540.0), "house margin");
        assert!(!site.tree_ok(300.0, 30.0), "path leg A corridor");
        assert!(!site.tree_ok(680.0, 200.0), "path leg B corridor");
        assert!(!site.tree_ok(640.0, -50.0), "path leg A end cap");
    }

    /// Clear ground — including just outside every margin — accepts.
    #[test]
    fn tree_ok_accepts_clear_ground() {
        let site = Site::default();
        assert!(site.tree_ok(300.0, -150.0));
        assert!(site.tree_ok(-500.0, -500.0));
        assert!(site.tree_ok(1200.0, -300.0));
        // Just outside the stream corridor on both sides.
        assert!(site.tree_ok(0.0, 329.0));
        assert!(site.tree_ok(0.0, 531.0));
        // Just outside the path corridor.
        assert!(site.tree_ok(300.0, -81.0));
        assert!(site.tree_ok(300.0, 81.0));
        // Just outside the house margin.
        assert!(site.tree_ok(819.0, 600.0));
    }

    /// The hash is stable for identical positions, sensitive to a changed
    /// position, and the empty forest hashes to the FNV offset basis.
    #[test]
    fn treehash_is_stable_and_sensitive() {
        let a = vec![(1.0, 2.0), (3.0, 4.0)];
        let b = vec![(1.0, 2.0), (3.0, 4.0)];
        let c = vec![(1.0, 2.0), (3.0, 5.0)];
        assert_eq!(treehash(&a), treehash(&b));
        assert_ne!(treehash(&a), treehash(&c));
        assert_eq!(treehash(&[]), 0xcbf2_9ce4_8422_2325);
        // Positions are rounded first: sub-unit jitter hashes the same.
        assert_eq!(treehash(&[(1.2, 2.0)]), treehash(&[(0.8, 2.0)]));
    }

    /// The foliage upgrade: a subdiv-1 icosahedron is 80 faces × 3 vertices
    /// = 240 vertices — the per-ico count behind `Scene::foliage_verts` —
    /// and the e31c3b7 pushback fix keeps an off-origin subdivided icos on
    /// its sphere, so the old subdivisions-0 workaround is obsolete.
    #[test]
    fn foliage_uses_subdiv_one() {
        let center = Vec3::new(120.0, -80.0, 90.0);
        let radius = 45.0;
        let mut one = MeshBuilder::new();
        one.ico(center, radius, 1);
        assert_eq!(
            one.vertex_count(),
            240,
            "subdiv-1 ico is not 80 faces × 3 verts"
        );
        // Off-origin: every vertex sits on the sphere of the given radius —
        // the collapse the subdiv-0 shell guarded against cannot happen.
        for v in &one.vertices {
            let d = (Vec3::new(v.pos[0], v.pos[1], v.pos[2]) - center).length();
            assert!(
                (d - radius).abs() < 1e-3,
                "vertex off the sphere: {d} vs {radius}"
            );
        }
        // Two subdiv-1 blobs stack to 480.
        let mut two = MeshBuilder::new();
        two.ico(center, radius, 1);
        two.ico(center + Vec3::X * 10.0, radius * 0.65, 1);
        assert_eq!(two.vertex_count(), 480);
    }

    /// Same seed → bit-identical forest: vertex bytes, indices, positions,
    /// collider footprints and blob counts all match across two builds.
    #[test]
    fn forest_is_deterministic_per_seed() {
        let a = scatter_forest(&mut Rng::new(42), &Site::default());
        let b = scatter_forest(&mut Rng::new(42), &Site::default());
        assert_eq!(a.trunks.vertices, b.trunks.vertices);
        assert_eq!(a.trunks.indices, b.trunks.indices);
        assert_eq!(a.foliage.vertices, b.foliage.vertices);
        assert_eq!(a.foliage.indices, b.foliage.indices);
        assert_eq!(a.positions, b.positions);
        assert_eq!(a.colliders, b.colliders);
        assert_eq!(a.icos, b.icos);
    }

    /// The vertex-count probe, red→green: the seed-0 forest's merged
    /// trunk + foliage total must exceed the pre-upgrade baseline —
    /// 16632 vertices (1032 trunk + 15600 foliage, 43 trees, 65 blobs),
    /// measured on the pre-change code. The multi-blob canopy and the
    /// tapered trunk raise it to roughly 2.5×.
    #[test]
    fn forest_vertex_total_grew_past_the_old_baseline() {
        const OLD_TOTAL: u32 = 16_632;
        let f = scatter_forest(&mut Rng::new(0), &Site::default());
        let total = f.trunks.vertex_count() + f.foliage.vertex_count();
        assert!(
            total > OLD_TOTAL,
            "forest verts {total} did not grow past the old {OLD_TOTAL}"
        );
    }

    /// The per-tree vertex budget: every tree stays within 4× the old
    /// worst case (one 24-vert box trunk + two 240-vert subdiv-1 blobs =
    /// 504), and the shape knobs stay in their documented ranges.
    #[test]
    fn per_tree_vertex_budget_within_four_times_old() {
        const OLD_WORST: u32 = 24 + 2 * 240;
        for seed in 0..64u64 {
            let mut t = MeshBuilder::new();
            let mut fo = MeshBuilder::new();
            let shape = add_tree(&mut Rng::new(seed), &mut t, &mut fo, 0.0, 0.0);
            let verts = t.vertex_count() + fo.vertex_count();
            assert!(
                verts <= OLD_WORST * 4,
                "seed {seed}: tree is {verts} verts, over the 4× budget"
            );
            assert!(
                (2..=3).contains(&shape.segs),
                "seed {seed}: segs {}",
                shape.segs
            );
            assert!(
                (3..=5).contains(&shape.blobs),
                "seed {seed}: blobs {}",
                shape.blobs
            );
        }
    }

    /// Render one tree (`Rng::new(seed)`) at a fixed camera and measure its
    /// screen footprint: the horizontal pixel span of the pixels that differ
    /// from the same empty scene (two fresh engines, so the TAA jitter phase
    /// and every post knob match — the diff is the tree alone). Returns
    /// `(width_px, changed_px)`.
    fn tree_silhouette_span(seed: u64) -> (u32, u32) {
        let frame = |with_tree: bool| -> Vec<u8> {
            let mut engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
            engine.renderer.ensure_offscreen();
            let device = &engine.gpu.device;
            let mut draws = Vec::new();
            if with_tree {
                let mut t = MeshBuilder::new();
                let mut fo = MeshBuilder::new();
                add_tree(&mut Rng::new(seed), &mut t, &mut fo, 0.0, 0.0);
                let tm = engine.renderer.add_mesh(GpuMesh::new(device, &t));
                let fm = engine.renderer.add_mesh(GpuMesh::new(device, &fo));
                let tmat = engine.renderer.add_material(
                    Material::new(TexId::Wood)
                        .tinted([0.95, 0.90, 0.85, 1.0])
                        .rough(0.9),
                );
                let fmat = engine.renderer.add_material(
                    Material::new(TexId::Rock)
                        .tinted([0.30, 0.50, 0.24, 1.0])
                        .rough(0.95),
                );
                draws.push(Draw {
                    mesh: tm,
                    material: tmat,
                    model: Mat4::IDENTITY,
                });
                draws.push(Draw {
                    mesh: fm,
                    material: fmat,
                    model: Mat4::IDENTITY,
                });
            }
            let view = SceneView {
                camera: Camera::new(
                    Vec3::new(0.0, -180.0, 80.0),
                    std::f32::consts::FRAC_PI_2,
                    0.25,
                    320.0 / 240.0,
                ),
                sun_dir: Vec3::new(0.5, 0.5, 0.7).normalized(),
                fog_color: [0.42, 0.46, 0.52],
                fog_density: 0.00011,
                draws,
                shadow_draws: vec![],
                lights: vec![],
                time: 0.0,
            };
            engine.render_view(view);
            engine.read_pixels().expect("offscreen readback")
        };
        let a = frame(true);
        let b = frame(false);
        let (mut minx, mut maxx, mut changed) = (u32::MAX, 0u32, 0u32);
        for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
            if pa.abs_diff(*pb) > 4 {
                changed += 1;
                let x = (i as u32 / 4) % 320;
                minx = minx.min(x);
                maxx = maxx.max(x);
            }
        }
        let width = if changed > 0 { maxx - minx + 1 } else { 0 };
        (width, changed)
    }

    /// The silhouette probe: the widest canopy pixel span across seeds
    /// 0..=15 at the fixed camera must grow past the pre-upgrade baseline —
    /// 75 px, measured on the pre-change code at the same camera and seeds
    /// (the mean grows there too, 61.1 → 64.4 px, so the crown widens on
    /// average as well). The multi-blob crown breaks the old single-sphere
    /// silhouette at mid distance. Per-seed spans vary both ways under the
    /// seeded variation (seed 7: 58 → 54 px): the probe pins the
    /// distribution's headline, not every draw.
    #[test]
    fn canopy_silhouette_span_grew_past_the_old_baseline() {
        const OLD_MAX_SPAN_PX: u32 = 75;
        let mut max = 0u32;
        for seed in 0..16u64 {
            let (width, changed) = tree_silhouette_span(seed);
            assert!(changed > 0, "seed {seed} rendered nothing");
            max = max.max(width);
        }
        assert!(
            max > OLD_MAX_SPAN_PX,
            "widest canopy span {max} px did not grow past the old {OLD_MAX_SPAN_PX} px"
        );
    }
}
