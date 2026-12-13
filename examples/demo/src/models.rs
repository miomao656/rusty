//! Open-source glb model placement for the landscape preset.
//!
//! The landscape preset draws its vegetation from the CC0 packs in
//! `assets/models/` (credits: `CREDITS.md` beside the packs — Kay Lousberg +
//! Kenney, kept untouched) instead of the procedural [`rusty::vegetation`]
//! meshes: the same seeded scatter (same rules — water line, slope thresholds,
//! plaza/lake exclusions), but every instance is a named node from the packs,
//! baked into one world-space mesh per (kind × node name) with the instance
//! transform applied at build time — the renderer has no instancing seam and
//! the scene shader ignores `Draw::model`, the same trade
//! [`rusty::vegetation`] documents.
//!
//! # Asset root
//!
//! The packs resolve through `CARGO_MANIFEST_DIR` (the `demo` crate's
//! manifest, `examples/demo`) at `../../assets/models/` — the repo's asset
//! root — so the binary finds them whatever the working directory is.
//!
//! # Selection and placement
//!
//! [`TREE_NAMES`], [`ROCK_NAMES`], [`GRASS_NAMES`] and [`BUSH_NAMES`] are the
//! deterministic name tables (forest pack first, then nature pack); instance
//! `i` of a kind takes `names[i % names.len()]`. Positions, scale, yaw and
//! variant come from two [`VegetationPlan::generate`] calls over the same
//! heightfield and exclusion config:
//!
//! - plan A (`seed ^ 0x1A2B_3C4D`, the preset's historical tree/rock seed):
//!   96 trees, 36 rocks — the tree and rock instances.
//! - plan B (`seed ^ 0x9E37_79B9`): 520 grass-scatter instances; the first 16
//!   are bushes, the rest (504) grass tufts.
//!
//! Both plans are pure and seeded, so two runs place bit-equal instances.
//!
//! # Materials — authored content wins where it is art
//!
//! Each pack's authored content is bound through the engine's material seams
//! instead of being approximated by a tint:
//!
//! - **forest.glb** carries one atlas image, but it is a tint/shade ramp, not
//!   picture art: bound as the forest-tree material's override albedo (as W2
//!   did) it reads as flat green/grey shards at any distance the camera can
//!   frame. The binding is **removed** — the code path is gone, not flagged
//!   off, and the image is no longer registered in the
//!   [`rusty::asset::AssetServer`] either (a registration nothing samples
//!   would be a dead binding) — and the forest tree kind falls back to its
//!   per-kind `TexId` tint like the tufts: [`TexId::Rock`] under a canopy-green
//!   foliage tint ([`FOREST_TREE_TINT`]), which reads as foliage mass at
//!   mid-distance. The mesh's own `TEXCOORD_0` atlas regions then sample the
//!   Rock texture as generic grain.
//! - **nature.glb** carries no image; its `COLOR_0` arrives per vertex. The
//!   colours ride the demo bake: [`prepare`] copies [`GltfMesh::colors`] into
//!   the [`Prepared`] record and [`bake`] writes them through
//!   [`Vertex::colored`], which the scene shader multiplies into the albedo.
//!   Colours stay in the demo bake structures rather than a `MeshData` field
//!   because the demo never goes through the asset loader's mesh path — it
//!   parses the packs and bakes world-space geometry directly.
//!
//! Where a pack authors art for a kind, the material tint goes neutral so the
//! authored colour is the colour; the W1 tint table is the fallback for the
//! kinds whose pack authors nothing usable (nature's `COLOR_0` is the only
//! authored content bound — the forest ramp is not):
//!
//! | kind  | pack   | texture                  | tint           | rough | wind    |
//! |-------|--------|--------------------------|----------------|-------|---------|
//! | tree  | forest | Rock                     | canopy green   | 0.90  | 2.5/1.1 |
//! | tree  | nature | Rock                     | neutral (COLOR_0) | 0.95  | 2.5/1.1 |
//! | rock  | both   | Rock                     | neutral        | 0.90  | —       |
//! | grass | forest | Sand                     | green tint     | 0.95  | 5.0/1.7 |
//! | grass | nature | Sand                     | neutral (COLOR_0) | 0.95  | 5.0/1.7 |
//! | bush  | forest | Sand                     | green tint     | 0.95  | 3.0/1.3 |
//! | bush  | nature | Sand                     | neutral (COLOR_0) | 0.95  | 3.0/1.3 |
//!
//! Nature rocks are untinted Rock like the forest rocks (W1's row): their
//! `COLOR_0` tints them per vertex, not through the material. Wind is the
//! flag-gated [`Material::wind`] hook, per kind as before; the rocks never
//! move.
//!
//! # Scale normalisation
//!
//! The packs author in their own units (forest.glb trees and nature.glb trees
//! differ), so each instance is scaled by `target / bbox_height`, the target
//! lerped through the scatter's `0.7..1.3` scale jitter across the kind's
//! range. The ranges are **ups**, matching the procedural baseline the
//! landscape shipped with (trunk 110 ups + canopy, rock radius 10–24, clump
//! 5–16 ups) — a 56-ups hull is ~1.75 m here, so metre-sized tree targets
//! (8–16) would be sub-metre specks in a 4000-up map:
//!
//! | kind  | target height (ups) |
//! |-------|---------------------|
//! | tree  | 90–150              |
//! | rock  | 14–40               |
//! | grass | 6–14                |
//! | bush  | 25–60               |
//!
//! UVs: the mesh's own `TEXCOORD_0` when it carries one (forest), else a
//! planar world-XY mapping at [`DEFAULT_UV_TILE`] so the engine texture keeps
//! a constant world grain (nature has no UVs). Tangents are `Vec3::X` — no
//! normal-mapped material draws these meshes.
//!
//! # Failures
//!
//! A missing or unparseable pack exits 2 (the demo's argument-error
//! convention): the preset *is* the models, so there is nothing to degrade
//! to. The node tables are asserted against both parsed packs by
//! `model_node_selection_matches_the_packs` — a name that vanishes from a
//! pack fails that test, not the frame.

use rusty::Engine;
use rusty::asset::texture::TexId;
use rusty::math::{Mat4, Vec3, Vec4, lerp};
use rusty::render::Material;
use rusty::render::mesh::{DEFAULT_UV_TILE, GpuMesh, MeshBuilder, Vertex};
use rusty::scene::gltf::{self, GltfImport, GltfMesh, GltfNode};
use rusty::terrain::Heightfield;
use rusty::vegetation::{Instance, LakeExclusion, VegetationConfig, VegetationPlan};

use crate::{
    LAND_LAKE, LAND_LAKE_HALF, LAND_PLAZA_CLEAR, LAND_SCATTER_LIMIT, LAND_SHORE_MARGIN,
    LAND_WATER_Z,
};

/// forest.glb — the packs' asset root, relative to the demo crate's manifest.
pub const FOREST_GLB: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assets/models/forest.glb"
);
/// nature.glb — the packs' asset root, relative to the demo crate's manifest.
pub const NATURE_GLB: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assets/models/nature.glb"
);

/// Seed tag of the tree/rock scatter (the preset's historical vegetation seed).
const PLAN_A_SEED_TAG: u64 = 0x1A2B_3C4D;
/// Seed tag of the bush/grass scatter (the golden-ratio constant, so the two
/// streams never share a seed derivation).
const PLAN_B_SEED_TAG: u64 = 0x9E37_79B9;

/// Tree scatter target (the evidence reports the placed count).
const TREE_TARGET: usize = 96;
/// Rock scatter target.
const ROCK_TARGET: usize = 36;
/// Grass scatter target of plan B; the first [`BUSH_TARGET`] become bushes.
const GRASS_TARGET: usize = 520;
/// Bushes taken from plan B's grass scatter.
const BUSH_TARGET: usize = 16;

/// The forest tree kind's foliage tint: a believable canopy green under the
/// Rock texture, the W1 fallback shape. forest.glb's atlas image is a
/// tint/shade ramp, not picture art (the module doc records the removal), so
/// the kind takes the tint like the tufts and reads as foliage mass at
/// mid-distance. The richness pass shifted it from the old dark green-brown
/// `[0.32, 0.42, 0.24]` — the tree masses read as foliage, not rock shards
/// (`landscape_renders_nature_colors_and_canopy_range`'s foliage probe).
const FOREST_TREE_TINT: [f32; 4] = [0.22, 0.38, 0.16, 1.0];

/// Tree node names, in placement-cycling order: forest pack first, then
/// nature's pines (both variants) and palms. 25 names.
pub const TREE_NAMES: [&str; 25] = [
    // forest.glb
    "Tree_1_A_Color1",
    "Tree_1_C_Color1",
    "Tree_3_A_Color1",
    "Tree_3_C_Color1",
    "Tree_4_A_Color1",
    "Tree_4_C_Color1",
    // nature.glb — pines
    "tree_pineDefaultA",
    "tree_pineDefaultA_snow",
    "tree_pineRoundA",
    "tree_pineRoundA_snow",
    "tree_pineRoundC",
    "tree_pineSmallA",
    "tree_pineSmallA_snow",
    "tree_pineSmallB",
    "tree_pineSmallB_snow",
    "tree_pineTallA",
    "tree_pineTallA_snow",
    "tree_pineTallB",
    "tree_pineTallB_snow",
    // nature.glb — palms
    "tree_palm",
    "tree_palmBend",
    "tree_palmDetailedShort",
    "tree_palmDetailedTall",
    "tree_palmShort",
    "tree_palmTall",
];

/// Rock node names: forest rocks, then nature's `rock_*` and `stone_*`.
/// 15 names.
pub const ROCK_NAMES: [&str; 15] = [
    // forest.glb
    "Rock_1_D_Color1",
    "Rock_1_J_Color1",
    "Rock_2_C_Color1",
    "Rock_2_G_Color1",
    "Rock_3_E_Color1",
    "Rock_3_L_Color1",
    "Rock_3_Q_Color1",
    // nature.glb — rocks
    "rock_largeA",
    "rock_smallC",
    "rock_tallA",
    "rock_tallC",
    "rock_tallF",
    // nature.glb — stones
    "stone_largeB",
    "stone_tallB",
    "stone_tallD",
];

/// Grass-tuft node names: forest's grass plus nature's flat plants. 3 names.
pub const GRASS_NAMES: [&str; 3] = ["Grass_2_D_Color1", "plant_flatShort", "plant_flatTall"];

/// Bush node names: forest bushes plus nature's bush plants. 5 names.
pub const BUSH_NAMES: [&str; 5] = [
    "Bush_1_E_Color1",
    "Bush_3_B_Color1",
    "plant_bush",
    "plant_bushDetailed",
    "plant_bushLarge",
];

/// Target world heights in ups per kind — see the module doc for the
/// normalisation trade.
const TREE_HEIGHT: (f32, f32) = (90.0, 150.0);
const ROCK_HEIGHT: (f32, f32) = (14.0, 40.0);
const GRASS_HEIGHT: (f32, f32) = (6.0, 14.0);
const BUSH_HEIGHT: (f32, f32) = (25.0, 60.0);

/// One kind's placement inputs: name table, scatter instances, the kind's
/// (forest-pack, nature-pack) material pair and its target-height range.
type KindSpec<'a> = (&'a [&'a str], &'a [Instance], (u32, u32), (f32, f32));

/// One drawn group: a merged mesh (one node name of one kind, every instance
/// baked in) and its kind's material.
pub struct Group {
    /// The merged world-space mesh.
    pub mesh: u32,
    /// The kind's material (shared by every group of that kind).
    pub mat: u32,
}

/// The placed landscape models: the draw groups plus the placed counts for
/// the evidence line.
pub struct Placement {
    /// One group per populated (kind × node name), tree → rock → grass → bush.
    pub groups: Vec<Group>,
    /// Tree instances placed (evidence).
    pub trees: usize,
    /// Rock instances placed (evidence).
    pub rocks: usize,
    /// Grass-tuft instances placed (evidence).
    pub grass: usize,
    /// Bush instances placed (evidence).
    pub bushes: usize,
}

/// A node's mesh in pack space — pre-transformed by the node's world matrix —
/// with the seating box (x/y centre, min z) and the raw height for the
/// per-kind normalisation.
struct Prepared {
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    uvs: Vec<[f32; 2]>,
    /// `COLOR_0` vertex colours; empty when the pack's mesh carries none
    /// (forest.glb), in which case the bake writes white.
    colors: Vec<[f32; 4]>,
    idx: Vec<u32>,
    /// x/y centre and min z of the pack-space bbox — the seat point.
    seat: Vec3,
    /// bbox height in pack units (the normalisation denominator).
    height: f32,
}

/// The scatter config both plans share: the preset's exclusions and rules.
fn plan_config(seed: u64, trees: usize, grass: usize, rocks: usize) -> VegetationConfig {
    VegetationConfig {
        seed,
        trees,
        grass,
        rocks,
        water_line: LAND_WATER_Z,
        plaza_clear: LAND_PLAZA_CLEAR,
        lake: Some(LakeExclusion {
            center: LAND_LAKE,
            half: LAND_LAKE_HALF,
            margin: LAND_SHORE_MARGIN,
        }),
        limit: LAND_SCATTER_LIMIT,
        ..Default::default()
    }
}

/// A quaternion (x y z w, glTF order) as a rotation matrix, matching the
/// engine's column layout.
fn quat_to_mat4(q: [f32; 4]) -> Mat4 {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    Mat4::new_cols(
        Vec4::new(
            2.0f32.mul_add(-f32::mul_add(z, z, y * y), 1.0),
            2.0 * f32::mul_add(z, w, x * y),
            2.0 * f32::mul_add(y, -w, x * z),
            0.0,
        ),
        Vec4::new(
            2.0 * f32::mul_add(z, -w, x * y),
            2.0f32.mul_add(-f32::mul_add(z, z, x * x), 1.0),
            2.0 * f32::mul_add(x, w, y * z),
            0.0,
        ),
        Vec4::new(
            2.0 * f32::mul_add(y, -w, x * z),
            2.0 * f32::mul_add(x, w, y * y),
            2.0f32.mul_add(-f32::mul_add(z, z, y * y), 1.0),
            0.0,
        ),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    )
}

/// The world matrix of `nodes[i]`: the parent chain's product times the
/// node's local T·R·S. Memoised per node — both packs are shallow trees.
fn node_world(nodes: &[GltfNode], i: usize, cache: &mut Vec<Option<Mat4>>) -> Mat4 {
    if let Some(m) = cache[i] {
        return m;
    }
    let n = &nodes[i];
    let local = Mat4::translation(Vec3::new(
        n.translation[0],
        n.translation[1],
        n.translation[2],
    ))
    .mul(quat_to_mat4(n.rotation))
    .mul(Mat4::scaling(Vec3::new(n.scale[0], n.scale[1], n.scale[2])));
    let world = match n.parent {
        Some(p) => node_world(nodes, p, cache).mul(local),
        None => local,
    };
    cache[i] = Some(world);
    world
}

/// Resolve a node name against both packs: the first pack whose nodes carry
/// it wins (the tables never list a name twice). `None` when no pack has it.
fn resolve<'a>(
    forest: &'a GltfImport,
    nature: &'a GltfImport,
    name: &str,
) -> Option<(usize, &'a GltfImport)> {
    for import in [forest, nature] {
        if let Some(i) = import.nodes.iter().position(|n| n.name == name) {
            return Some((i, import));
        }
    }
    None
}

/// Transform one node's mesh into pack space and derive the seating box.
/// Normals fall back to `Vec3::Z` when the mesh carries none (both packs
/// carry them — the unit test pins that — the fallback only degrades shading).
fn prepare(mesh: &GltfMesh, world: Mat4) -> Prepared {
    let pos: Vec<Vec3> = mesh
        .positions
        .iter()
        .map(|p| world.transform_point(Vec3::new(p[0], p[1], p[2])))
        .collect();
    let nrm: Vec<Vec3> = mesh
        .normals
        .iter()
        .map(|n| {
            let d = world
                .transform_dir(Vec3::new(n[0], n[1], n[2]))
                .normalized();
            if d.is_finite() && d.length_sq() > 1e-8 {
                d
            } else {
                Vec3::Z
            }
        })
        .collect();
    let uvs = mesh.uvs.clone();
    let colors = mesh.colors.clone();
    let idx = mesh.indices.clone();
    let mut min = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
    let mut max = Vec3::new(f32::MIN, f32::MIN, f32::MIN);
    for p in &pos {
        min = min.min(*p);
        max = max.max(*p);
    }
    Prepared {
        pos,
        nrm,
        uvs,
        colors,
        idx,
        seat: Vec3::new((min.x + max.x) * 0.5, (min.y + max.y) * 0.5, min.z),
        height: (max.z - min.z).max(1e-6),
    }
}

/// The per-kind target height for one instance: the kind's range lerped
/// through the scatter's uniform `0.7..1.3` scale.
fn target_height(range: (f32, f32), inst: &Instance) -> f32 {
    let t = ((inst.scale - 0.7) / 0.6).clamp(0.0, 1.0);
    lerp(range.0, range.1, t)
}

/// The forest tree kind's material: the W1 fallback shape — Rock under the
/// canopy-green foliage tint at roughness 0.9, no override hookup. forest.glb's
/// atlas image is a tint/shade ramp, not picture art (module doc), so the kind
/// never binds it; the unit test pins the spec.
fn forest_tree_material() -> Material {
    Material::new(TexId::Rock)
        .tinted(FOREST_TREE_TINT)
        .rough(0.9)
        .wind(2.5, 1.1)
}

/// Bake one instance of one prepared mesh into `mb`: yaw about +Z, uniform
/// scale `target / prepared.height`, seat point on `inst.pos`. The glTF
/// winding is kept as-is — CCW-outward, the engine's front-face convention.
fn bake(mb: &mut MeshBuilder, prep: &Prepared, inst: &Instance, target: f32) {
    let k = target / prep.height;
    let (cos, sin) = (inst.rot.cos(), inst.rot.sin());
    let base = Vec3::new(inst.pos.x, inst.pos.y, inst.pos.z);
    let tile = DEFAULT_UV_TILE;
    let n = prep.pos.len();
    let first = mb.vertices.len() as u32;
    mb.vertices.reserve(n);
    for i in 0..n {
        let p = prep.pos[i];
        // Seat: centre x/y on the instance, bottom on the terrain, then yaw.
        let d = (p - prep.seat) * k;
        let pos = Vec3::new(
            base.x + d.x * cos - d.y * sin,
            base.y + d.x * sin + d.y * cos,
            base.z + d.z,
        );
        let nrm = if i < prep.nrm.len() {
            prep.nrm[i]
        } else {
            Vec3::Z
        };
        let nrm = Vec3::new(nrm.x * cos - nrm.y * sin, nrm.x * sin + nrm.y * cos, nrm.z);
        let uv = if i < prep.uvs.len() {
            prep.uvs[i]
        } else {
            [pos.x / tile, pos.y / tile]
        };
        // The pack's authored colour when the mesh carries one; white
        // otherwise, which the shader multiply leaves untouched.
        let color = if i < prep.colors.len() {
            prep.colors[i]
        } else {
            [1.0, 1.0, 1.0, 1.0]
        };
        mb.vertices
            .push(Vertex::colored(pos, nrm, uv, Vec3::X, color));
    }
    mb.indices.extend(prep.idx.iter().map(|&i| first + i));
}

/// Build the landscape's model placement: parse both packs, scatter the two
/// seeded plans over the heightfield, bake every instance into its
/// (kind × node name) group and upload one mesh + its pack's material per
/// group. Exits 2 when a pack is missing, unparseable or imageless.
pub fn build(engine: &mut Engine, hf: &Heightfield, seed: u64) -> Placement {
    let forest =
        gltf::parse(FOREST_GLB).unwrap_or_else(|e| crate::fail(&format!("{FOREST_GLB}: {e}")));
    let nature =
        gltf::parse(NATURE_GLB).unwrap_or_else(|e| crate::fail(&format!("{NATURE_GLB}: {e}")));

    // ---- the two seeded scatters ----------------------------------------
    let plan_a = VegetationPlan::generate(
        hf,
        &plan_config(seed ^ PLAN_A_SEED_TAG, TREE_TARGET, 0, ROCK_TARGET),
    );
    let plan_b =
        VegetationPlan::generate(hf, &plan_config(seed ^ PLAN_B_SEED_TAG, 0, GRASS_TARGET, 0));
    let bushes = &plan_b.grass[..BUSH_TARGET.min(plan_b.grass.len())];
    let tufts = &plan_b.grass[bushes.len()..];

    // ---- materials: authored content wins where it is art (see module doc) -
    // nature.glb's COLOR_0 rides the bake's vertex colours; forest.glb's
    // image is a ramp and stays unbound, so its kinds take the tint table.
    let tree_forest_mat = engine.renderer.add_material(forest_tree_material());
    let tree_nature_mat = engine
        .renderer
        .add_material(Material::new(TexId::Rock).rough(0.95).wind(2.5, 1.1));
    let rock_mat = engine
        .renderer
        .add_material(Material::new(TexId::Rock).rough(0.9));
    let grass_forest_mat = engine.renderer.add_material(
        Material::new(TexId::Sand)
            .tinted([0.34, 0.52, 0.24, 1.0])
            .rough(0.95)
            .wind(5.0, 1.7),
    );
    let grass_nature_mat = engine
        .renderer
        .add_material(Material::new(TexId::Sand).rough(0.95).wind(5.0, 1.7));
    let bush_forest_mat = engine.renderer.add_material(
        Material::new(TexId::Sand)
            .tinted([0.26, 0.42, 0.20, 1.0])
            .rough(0.95)
            .wind(3.0, 1.3),
    );
    let bush_nature_mat = engine
        .renderer
        .add_material(Material::new(TexId::Sand).rough(0.95).wind(3.0, 1.3));

    let device = &engine.gpu.device;
    let mut groups = Vec::new();
    // Node-world caches, one per pack, sized once for the whole build.
    let mut forest_cache = vec![None; forest.nodes.len()];
    let mut nature_cache = vec![None; nature.nodes.len()];
    let kinds: [KindSpec; 4] = [
        (
            &TREE_NAMES,
            &plan_a.trees,
            (tree_forest_mat, tree_nature_mat),
            TREE_HEIGHT,
        ),
        (
            &ROCK_NAMES,
            &plan_a.rocks,
            (rock_mat, rock_mat),
            ROCK_HEIGHT,
        ),
        (
            &GRASS_NAMES,
            tufts,
            (grass_forest_mat, grass_nature_mat),
            GRASS_HEIGHT,
        ),
        (
            &BUSH_NAMES,
            bushes,
            (bush_forest_mat, bush_nature_mat),
            BUSH_HEIGHT,
        ),
    ];
    for (names, instances, mats, heights) in kinds {
        // Prepare every name of the kind once (deterministic table order);
        // each name resolves to its own pack's material of the kind.
        let mut preps: Vec<Option<(Prepared, u32)>> = Vec::with_capacity(names.len());
        for name in names {
            let prepared = resolve(&forest, &nature, name).map(|(i, import)| {
                let cache = if std::ptr::eq(import, &forest) {
                    &mut forest_cache
                } else {
                    &mut nature_cache
                };
                let world = node_world(&import.nodes, i, cache);
                let mat = if std::ptr::eq(import, &forest) {
                    mats.0
                } else {
                    mats.1
                };
                (
                    prepare(
                        &import.meshes[import.nodes[i].mesh.expect("node carries a mesh")],
                        world,
                    ),
                    mat,
                )
            });
            preps.push(prepared);
        }
        let mut builders: Vec<MeshBuilder> = names.iter().map(|_| MeshBuilder::new()).collect();
        for (i, inst) in instances.iter().enumerate() {
            let slot = i % names.len();
            if let Some((prep, _)) = &preps[slot] {
                bake(
                    &mut builders[slot],
                    prep,
                    inst,
                    target_height(heights, inst),
                );
            }
        }
        for (builder, prep) in builders.into_iter().zip(preps) {
            if let Some((_, mat)) = prep
                && !builder.is_empty()
            {
                let mesh = engine.renderer.add_mesh(GpuMesh::new(device, &builder));
                groups.push(Group { mesh, mat });
            }
        }
    }

    Placement {
        groups,
        trees: plan_a.trees.len(),
        rocks: plan_a.rocks.len(),
        grass: tufts.len(),
        bushes: bushes.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The selection tables must resolve against the real packs: every name
    /// is a node with a non-empty, normalled mesh in exactly one pack, and
    /// no name repeats across kinds.
    #[test]
    fn model_node_selection_matches_the_packs() {
        let forest = gltf::parse(FOREST_GLB).expect("forest.glb parses");
        let nature = gltf::parse(NATURE_GLB).expect("nature.glb parses");
        let mut seen: Vec<&str> = Vec::new();
        for names in [
            TREE_NAMES.as_slice(),
            ROCK_NAMES.as_slice(),
            GRASS_NAMES.as_slice(),
            BUSH_NAMES.as_slice(),
        ] {
            assert!(!names.is_empty(), "an empty selection table");
            for name in names {
                assert!(!seen.contains(name), "{name} listed twice");
                seen.push(name);
                let (i, import) = resolve(&forest, &nature, name)
                    .unwrap_or_else(|| panic!("{name} is in no pack"));
                let node = &import.nodes[i];
                let mesh = &import.meshes[node.mesh.expect("node carries a mesh")];
                assert!(!mesh.positions.is_empty(), "{name} has no positions");
                assert!(!mesh.indices.is_empty(), "{name} has no indices");
                assert!(!mesh.normals.is_empty(), "{name} has no normals");
            }
        }
    }

    /// The bake carries the packs' authored colours: a nature mesh's
    /// `COLOR_0` reaches the built vertices unchanged, and a forest mesh —
    /// which carries no `COLOR_0` — bakes white, leaving the shader multiply
    /// untouched.
    #[test]
    fn bake_carries_authored_vertex_colors() {
        let forest = gltf::parse(FOREST_GLB).expect("forest.glb parses");
        let nature = gltf::parse(NATURE_GLB).expect("nature.glb parses");
        let inst = Instance {
            pos: Vec3::ZERO,
            scale: 1.0,
            rot: 0.0,
            variant: 0,
        };

        let (i, import) = resolve(&forest, &nature, "tree_pineDefaultA").expect("pine resolves");
        let mesh = &import.meshes[import.nodes[i].mesh.expect("node carries a mesh")];
        assert!(!mesh.colors.is_empty(), "nature pine carries no COLOR_0");
        let mut mb = MeshBuilder::new();
        bake(&mut mb, &prepare(mesh, Mat4::IDENTITY), &inst, 100.0);
        assert_eq!(
            mb.vertices[0].color, mesh.colors[0],
            "the pine's first vertex lost its authored colour"
        );

        let (j, fin) = resolve(&forest, &nature, "Tree_1_A_Color1").expect("tree resolves");
        let fmesh = &fin.meshes[fin.nodes[j].mesh.expect("node carries a mesh")];
        assert!(
            fmesh.colors.is_empty(),
            "forest tree unexpectedly carries COLOR_0"
        );
        let mut mb2 = MeshBuilder::new();
        bake(&mut mb2, &prepare(fmesh, Mat4::IDENTITY), &inst, 100.0);
        assert_eq!(
            mb2.vertices[0].color,
            [1.0, 1.0, 1.0, 1.0],
            "a colourless mesh must bake white"
        );
    }

    /// The forest tree kind falls back to the per-kind tint with no override
    /// hookup: forest.glb's image is a ramp (module doc), so the kind is plain
    /// Rock under the canopy-green foliage tint at roughness 0.9 — the W2
    /// override binding is removed, not flagged off, and nothing registers the
    /// pack's image.
    #[test]
    fn forest_tree_material_has_no_override_binding() {
        let mat = forest_tree_material();
        assert_eq!(
            mat,
            Material::new(TexId::Rock)
                .tinted(FOREST_TREE_TINT)
                .rough(0.9)
                .wind(2.5, 1.1),
            "the forest tree material is not the tint fallback"
        );
        assert_eq!(
            mat.overrides, None,
            "the ramp-texture override is still bound"
        );
    }
}
