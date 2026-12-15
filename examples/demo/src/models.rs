//! Open-source glb model placement for the landscape preset.
//!
//! The landscape preset draws its vegetation from the packs in
//! `assets/models/` — the two CC0 packs (credits: `CREDITS.md` beside them,
//! Kay Lousberg + Kenney, kept untouched) plus `polytrees.glb`, five
//! higher-poly trees under CC BY 3.0 with per-file attribution appended to
//! the same `CREDITS.md` — instead of the procedural [`rusty::vegetation`]
//! meshes: the same seeded scatter (same rules — water line, slope thresholds,
//! plaza/lake exclusions), but every instance is a named node from the packs,
//! baked into one world-space mesh per (kind × node name) with the instance
//! transform applied at build time — the renderer has no instancing seam and
//! the scene shader ignores `Draw::model`, the same trade
//! [`rusty::vegetation`] documents.
//!
//! # Asset root
//!
//! The packs (and the landscape terrain textures in `main`) resolve their
//! `assets/` root at runtime through [`asset_root`], checked in order:
//! the `RUSTY_ASSET_DIR` environment variable (when set and an existing
//! directory), an `assets/` directory beside the executable, an `assets/`
//! directory in the current working directory, and finally the compile-time
//! source-tree root (`CARGO_MANIFEST_DIR/../../assets`, the repo layout).
//! A packaged binary therefore finds the `assets/` tree shipped beside it
//! in the release archive whatever the working directory is; an env var
//! pointing at a missing directory falls through, and when nothing exists
//! the resolver degrades to the compile-time path, whose missing files the
//! loaders then name in their usual exit-2 errors.
//!
//! # Selection and placement
//!
//! [`TREE_NAMES`], [`ROCK_NAMES`], [`GRASS_NAMES`] and [`BUSH_NAMES`] are the
//! deterministic name tables (forest pack first, then nature pack, then the
//! CC-BY poly pack); instance `i` of a kind takes `names[i % names.len()]`.
//! Positions, scale, yaw and variant come from two [`VegetationPlan::generate`]
//! calls over the same heightfield and exclusion config:
//!
//! - plan A (`seed ^ 0x1A2B_3C4D`, the preset's historical tree/rock seed):
//!   96 trees, 36 rocks — the tree and rock instances.
//! - plan B (`seed ^ 0x9E37_79B9`): 520 grass-scatter instances; the first 16
//!   are bushes, the rest (504) grass tufts.
//!
//! Both plans are pure and seeded, so two runs place bit-equal instances.
//!
//! # Orientation
//!
//! All three packs author Y-up (the glTF convention); the engine is Z-up.
//! [`prepare`] rotates every mesh +90° about X — pack +Y (up) lands on engine
//! +Z — so the seating box and the height normalisation below read the tree's
//! true height. Without the rotation the packs bake lying on their side; the
//! `prepare_maps_pack_y_up_onto_engine_z_up` regression pins the mapping.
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
//! - **polytrees.glb** carries one authored base-color PNG per species
//!   (picture art, unlike forest's ramp): each species binds its image through
//!   the override seam — [`Material::override_albedo`] registered with
//!   [`rusty::render::Renderer::add_material_override`] — under the species'
//!   authored `baseColorFactor` tint.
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
//! | tree  | poly   | override PNG             | baseColorFactor   | 0.95  | 2.5/1.1 |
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
//! # Vertex budget
//!
//! The poly species are 2.9k–11.7k verts each against the CC0 packs' few
//! hundred; the placed average is the evidence line's `tree_verts/` field
//! (`Placement::tree_vert_budget`).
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

use std::path::{Path, PathBuf};

/// The demo's runtime `assets/` root — see the module doc's resolution
/// order. `RUSTY_ASSET_DIR` wins when it names an existing directory, then
/// an `assets/` beside the executable (the packaged layout), then one in
/// the working directory, then the compile-time source-tree root. The
/// decision itself is `pick_asset_root`; this wrapper only gathers the
/// live inputs.
pub fn asset_root() -> PathBuf {
    let env = std::env::var_os("RUSTY_ASSET_DIR").map(PathBuf::from);
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let cwd = std::env::current_dir().ok();
    pick_asset_root(
        env.as_deref(),
        exe_dir.as_deref(),
        cwd.as_deref(),
        &compile_time_asset_root(),
    )
}

/// The compile-time fallback root: `<CARGO_MANIFEST_DIR>/../../assets`
/// (the `demo` crate at `examples/demo`, two levels below the repo root).
/// Kept un-normalised, like the old string concatenation — the `..`
/// components resolve in the OS path lookup.
fn compile_time_asset_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets")
}

/// The pure asset-root decision: the first candidate that is an existing
/// directory wins — `env` (the `RUSTY_ASSET_DIR` value verbatim), then
/// `<exe_dir>/assets`, then `<cwd>/assets`. A candidate that is unset or
/// missing falls through (never fatal); when nothing exists the result
/// degrades to `compile_time` untested, so a missing asset still fails
/// later with the loaders' clear path-naming errors.
fn pick_asset_root(
    env: Option<&Path>,
    exe_dir: Option<&Path>,
    cwd: Option<&Path>,
    compile_time: &Path,
) -> PathBuf {
    if let Some(env) = env.filter(|p| p.is_dir()) {
        return env.to_path_buf();
    }
    if let Some(exe_assets) = exe_dir.map(|d| d.join("assets")).filter(|p| p.is_dir()) {
        return exe_assets;
    }
    if let Some(cwd_assets) = cwd.map(|d| d.join("assets")).filter(|p| p.is_dir()) {
        return cwd_assets;
    }
    compile_time.to_path_buf()
}

/// `forest.glb` under the runtime asset root ([`asset_root`]).
pub fn forest_glb() -> PathBuf {
    asset_root().join("models").join("forest.glb")
}

/// `nature.glb` under the runtime asset root ([`asset_root`]).
pub fn nature_glb() -> PathBuf {
    asset_root().join("models").join("nature.glb")
}

/// `polytrees.glb` under the runtime asset root ([`asset_root`]).
pub fn poly_glb() -> PathBuf {
    asset_root().join("models").join("polytrees.glb")
}

/// Parse one pack at `path`, exiting 2 (the demo's argument-error
/// convention) naming the path when it is non-UTF-8, missing or
/// unparseable — there is nothing to degrade to: the preset *is* the
/// models.
fn parse_pack(path: &Path) -> GltfImport {
    let path_str = path
        .to_str()
        .unwrap_or_else(|| crate::fail(&format!("{}: non-UTF-8 path", path.display())));
    gltf::parse(path_str).unwrap_or_else(|e| crate::fail(&format!("{}: {e}", path.display())))
}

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
/// nature's pines (both variants) and palms, then the CC-BY poly pack's
/// species. 30 names.
pub const TREE_NAMES: [&str; 30] = [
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
    // polytrees.glb — CC BY 3.0 (see CREDITS.md)
    "tree_polyPine",
    "tree_polyBloodwood",
    "tree_polyElm",
    "tree_polyQueenPalm",
    "tree_polyBubinga",
];

/// The poly pack's species names — the tail of [`TREE_NAMES`], in pack order
/// (the selection test pins the two together).
pub const POLY_TREE_NAMES: [&str; 5] = [
    "tree_polyPine",
    "tree_polyBloodwood",
    "tree_polyElm",
    "tree_polyQueenPalm",
    "tree_polyBubinga",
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

/// One kind's placement inputs: name table, scatter instances, the per-name
/// material (parallel to the name table) and its target-height range.
type KindSpec<'a> = (&'a [&'a str], &'a [Instance], &'a [u32], (f32, f32));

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
    /// Mean baked vertices per placed tree (evidence: the vertex budget).
    pub tree_vert_budget: usize,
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

/// The packs author Y-up (the glTF convention); the engine is Z-up. +90°
/// about X maps pack +Y (up) onto engine +Z: `(x, y, z) → (x, −z, y)`.
fn y_up_to_z_up(v: Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}

/// Resolve a node name against the packs in order: the first pack whose nodes
/// carry it wins (the tables never list a name twice). Returns the pack index
/// and the node index. `None` when no pack has it.
fn resolve<'a>(packs: &[&'a GltfImport], name: &str) -> Option<(usize, usize, &'a GltfImport)> {
    for (pi, import) in packs.iter().enumerate() {
        if let Some(i) = import.nodes.iter().position(|n| n.name == name) {
            return Some((pi, i, import));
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
        .map(|p| y_up_to_z_up(world.transform_point(Vec3::new(p[0], p[1], p[2]))))
        .collect();
    let nrm: Vec<Vec3> = mesh
        .normals
        .iter()
        .map(|n| {
            let d = y_up_to_z_up(world.transform_dir(Vec3::new(n[0], n[1], n[2]))).normalized();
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

/// One poly pack tree material: the species' authored albedo through the
/// override seam (the pack's base-color PNGs are picture art, unlike forest's
/// ramp — module doc), the species' `baseColorFactor` as the tint, rough
/// canopy, wind like the other tree kinds. The unit test pins the spec.
fn poly_tree_material() -> Material {
    Material::new(TexId::Rock)
        .override_albedo()
        .rough(0.95)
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

/// Build the landscape's model placement: parse the three packs, scatter the
/// two seeded plans over the heightfield, bake every instance into its
/// (kind × node name) group and upload one mesh + its per-name material per
/// group. Exits 2 when a pack is missing or unparseable.
pub fn build(engine: &mut Engine, hf: &Heightfield, seed: u64) -> Placement {
    let forest = parse_pack(&forest_glb());
    let nature = parse_pack(&nature_glb());
    let poly = parse_pack(&poly_glb());
    // Pack order is the resolution order of every name table.
    let packs = [&forest, &nature, &poly];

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
    // One material per poly species: the authored albedo through the override
    // seam under the species' baseColorFactor (the mesh's material name picks
    // the image and the factor).
    let poly_tree_mats: Vec<(&str, u32)> = POLY_TREE_NAMES
        .iter()
        .map(|name| {
            let (_, i, import) = resolve(&[&poly], name).expect("a poly name resolves in poly");
            let mesh = &import.meshes[import.nodes[i].mesh.expect("node carries a mesh")];
            let mat_def = import
                .materials
                .iter()
                .find(|m| mesh.material.as_deref() == Some(m.name.as_str()))
                .expect("the poly mesh names a material");
            let img = import
                .images
                .iter()
                .find(|i| mat_def.texture.as_deref() == Some(i.name.as_str()))
                .expect("the poly material's texture resolves to an image");
            let mat = engine.renderer.add_material_override(
                poly_tree_material().tinted(mat_def.base_color),
                Some((&img.rgba, img.width, img.height)),
                None,
            );
            (*name, mat)
        })
        .collect();
    let tree_mats: Vec<u32> = TREE_NAMES
        .iter()
        .map(|name| {
            let (pi, _, _) = resolve(&packs, name).expect("a tree name resolves in a pack");
            match pi {
                0 => tree_forest_mat,
                1 => tree_nature_mat,
                _ => *poly_tree_mats
                    .iter()
                    .find(|(n, _)| n == name)
                    .map(|(_, m)| m)
                    .expect("a poly tree name has its override material"),
            }
        })
        .collect();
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
    let mut caches: Vec<Vec<Option<Mat4>>> =
        packs.iter().map(|p| vec![None; p.nodes.len()]).collect();
    let rock_mats = vec![rock_mat; ROCK_NAMES.len()];
    let grass_mats = vec![grass_forest_mat, grass_nature_mat, grass_nature_mat];
    let bush_mats = vec![
        bush_forest_mat,
        bush_forest_mat,
        bush_nature_mat,
        bush_nature_mat,
        bush_nature_mat,
    ];
    let mut tree_verts = 0usize;
    let kinds: [KindSpec; 4] = [
        (&TREE_NAMES, &plan_a.trees, &tree_mats, TREE_HEIGHT),
        (&ROCK_NAMES, &plan_a.rocks, &rock_mats, ROCK_HEIGHT),
        (&GRASS_NAMES, tufts, &grass_mats, GRASS_HEIGHT),
        (&BUSH_NAMES, bushes, &bush_mats, BUSH_HEIGHT),
    ];
    for (names, instances, mats, heights) in kinds {
        // Prepare every name of the kind once (deterministic table order);
        // each name takes its per-name material of the kind.
        let mut preps: Vec<Option<(Prepared, u32)>> = Vec::with_capacity(names.len());
        for (slot, name) in names.iter().enumerate() {
            let prepared = resolve(&packs, name).map(|(pi, i, import)| {
                let world = node_world(&import.nodes, i, &mut caches[pi]);
                (
                    prepare(
                        &import.meshes[import.nodes[i].mesh.expect("node carries a mesh")],
                        world,
                    ),
                    mats[slot],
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
        if std::ptr::eq(names, TREE_NAMES.as_slice()) {
            tree_verts = builders.iter().map(|b| b.vertices.len()).sum();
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
        tree_vert_budget: tree_verts / plan_a.trees.len().max(1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse the pack at a runtime-resolved asset `path` (test twin of
    /// `parse_pack`, which exits the process instead of panicking).
    fn parse_at(path: &Path) -> GltfImport {
        gltf::parse(path.to_str().expect("asset path is UTF-8")).expect("pack parses")
    }

    /// A unique temp directory for the asset-root tests, cleared of any
    /// previous run's leftovers. Callers remove it right after taking the
    /// picked path, so cleanup happens even when an assertion then fails.
    fn asset_root_temp(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rusty-a12b-{}-{label}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp asset-root fixture");
        dir
    }

    /// The selection tables must resolve against the real packs: every name
    /// is a node with a non-empty, normalled mesh in exactly one pack, and
    /// no name repeats across kinds.
    #[test]
    fn model_node_selection_matches_the_packs() {
        let forest = parse_at(&forest_glb());
        let nature = parse_at(&nature_glb());
        let poly = parse_at(&poly_glb());
        let packs = [&forest, &nature, &poly];
        assert_eq!(
            TREE_NAMES[TREE_NAMES.len() - POLY_TREE_NAMES.len()..],
            POLY_TREE_NAMES,
            "the poly names are not the tail of the tree table"
        );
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
                let (_, i, import) =
                    resolve(&packs, name).unwrap_or_else(|| panic!("{name} is in no pack"));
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
        let forest = parse_at(&forest_glb());
        let nature = parse_at(&nature_glb());
        let poly = parse_at(&poly_glb());
        let packs = [&forest, &nature, &poly];
        let inst = Instance {
            pos: Vec3::ZERO,
            scale: 1.0,
            rot: 0.0,
            variant: 0,
        };

        let (_, i, import) = resolve(&packs, "tree_pineDefaultA").expect("pine resolves");
        let mesh = &import.meshes[import.nodes[i].mesh.expect("node carries a mesh")];
        assert!(!mesh.colors.is_empty(), "nature pine carries no COLOR_0");
        let mut mb = MeshBuilder::new();
        bake(&mut mb, &prepare(mesh, Mat4::IDENTITY), &inst, 100.0);
        assert_eq!(
            mb.vertices[0].color, mesh.colors[0],
            "the pine's first vertex lost its authored colour"
        );

        let (_, j, fin) = resolve(&packs, "Tree_1_A_Color1").expect("tree resolves");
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

    /// Regression for the orientation bug the poly lane found: all three
    /// packs author Y-up and the engine is Z-up, so [`prepare`] must map pack
    /// +Y onto engine +Z. Before the rotation the seating height read the
    /// mesh's Z extent (0.39 for a nature pine) and every tree baked on its
    /// side; the prepared height must now be the Y extent (1.48).
    #[test]
    fn prepare_maps_pack_y_up_onto_engine_z_up() {
        let forest = parse_at(&forest_glb());
        let nature = parse_at(&nature_glb());
        let poly = parse_at(&poly_glb());
        let packs = [&forest, &nature, &poly];
        let (_, i, import) = resolve(&packs, "tree_pineTallA").expect("pine resolves");
        let mesh = &import.meshes[import.nodes[i].mesh.expect("node carries a mesh")];
        let z_extent = mesh.positions.iter().map(|p| p[2]).fold(f32::MIN, f32::max)
            - mesh.positions.iter().map(|p| p[2]).fold(f32::MAX, f32::min);
        let prep = prepare(mesh, Mat4::IDENTITY);
        assert!(
            prep.height > z_extent * 2.0,
            "the pine still bakes on its side: prepared height {:.2} vs raw Z extent {:.2}",
            prep.height,
            z_extent
        );
        // The seat is the trunk base: the prepared mesh's min Z is its floor.
        let min_z = prep.pos.iter().map(|p| p.z).fold(f32::MAX, f32::min);
        assert!(
            (min_z - prep.seat.z).abs() < 1e-6,
            "the seat is not the prepared mesh's floor"
        );
    }

    /// The poly kind binds the authored albedo through the override seam:
    /// the hookup is on (albedo only, no normal) with canopy wind, and every
    /// species image decodes to a full RGBA8 buffer.
    #[test]
    fn poly_tree_materials_bind_the_authored_albedo() {
        let mat = poly_tree_material();
        assert_eq!(
            mat.overrides,
            Some(rusty::render::renderer::OverrideSpec {
                albedo: true,
                normal: false,
            }),
            "the poly material is not an albedo-only override"
        );
        assert_eq!(mat.wind, [1.0, 2.5, 1.1, 0.0], "poly trees do not sway");
        let poly = parse_at(&poly_glb());
        assert_eq!(poly.images.len(), POLY_TREE_NAMES.len());
        for img in &poly.images {
            assert_eq!(
                img.rgba.len(),
                (img.width * img.height * 4) as usize,
                "{} decodes to the wrong size",
                img.name
            );
            assert!(
                img.rgba.chunks(4).any(|px| px[3] != 0),
                "{} decodes empty",
                img.name
            );
        }
    }

    /// `RUSTY_ASSET_DIR` naming an existing directory wins over every
    /// other candidate (the override is the operator's explicit answer).
    #[test]
    fn asset_root_env_dir_wins_over_all() {
        let base = asset_root_temp("env-wins");
        let env = base.join("env-assets");
        let exe_dir = base.join("exe");
        let cwd = base.join("cwd");
        std::fs::create_dir_all(&env).expect("env fixture");
        std::fs::create_dir_all(exe_dir.join("assets")).expect("exe fixture");
        std::fs::create_dir_all(cwd.join("assets")).expect("cwd fixture");
        let picked = pick_asset_root(
            Some(&env),
            Some(&exe_dir),
            Some(&cwd),
            &base.join("compile-assets"),
        );
        let _ = std::fs::remove_dir_all(&base);
        assert_eq!(picked, env, "an existing RUSTY_ASSET_DIR must win");
    }

    /// `RUSTY_ASSET_DIR` naming a missing directory is not fatal: the
    /// resolver falls through to the exe-adjacent `assets/`.
    #[test]
    fn asset_root_missing_env_falls_through_to_exe_dir() {
        let base = asset_root_temp("env-missing");
        let missing = base.join("no-such-env-dir");
        let exe_dir = base.join("exe");
        let cwd = base.join("cwd");
        std::fs::create_dir_all(exe_dir.join("assets")).expect("exe fixture");
        std::fs::create_dir_all(cwd.join("assets")).expect("cwd fixture");
        let picked = pick_asset_root(
            Some(&missing),
            Some(&exe_dir),
            Some(&cwd),
            &base.join("compile-assets"),
        );
        let _ = std::fs::remove_dir_all(&base);
        assert_eq!(
            picked,
            exe_dir.join("assets"),
            "a missing RUSTY_ASSET_DIR must fall through, not fail"
        );
    }

    /// With no env override, the exe-adjacent `assets/` (the packaged
    /// layout) wins over a working-directory `assets/`.
    #[test]
    fn asset_root_exe_assets_wins_over_cwd_assets() {
        let base = asset_root_temp("exe-wins");
        let exe_dir = base.join("exe");
        let cwd = base.join("cwd");
        std::fs::create_dir_all(exe_dir.join("assets")).expect("exe fixture");
        std::fs::create_dir_all(cwd.join("assets")).expect("cwd fixture");
        let picked = pick_asset_root(
            None,
            Some(&exe_dir),
            Some(&cwd),
            &base.join("compile-assets"),
        );
        let _ = std::fs::remove_dir_all(&base);
        assert_eq!(
            picked,
            exe_dir.join("assets"),
            "exe-adjacent assets must beat cwd assets"
        );
    }

    /// An exe directory with no `assets/` beside it defers to the
    /// working directory's `assets/`.
    #[test]
    fn asset_root_cwd_assets_when_no_exe_assets() {
        let base = asset_root_temp("cwd-assets");
        let exe_dir = base.join("exe");
        let cwd = base.join("cwd");
        std::fs::create_dir_all(&exe_dir).expect("exe fixture");
        std::fs::create_dir_all(cwd.join("assets")).expect("cwd fixture");
        let picked = pick_asset_root(
            None,
            Some(&exe_dir),
            Some(&cwd),
            &base.join("compile-assets"),
        );
        let _ = std::fs::remove_dir_all(&base);
        assert_eq!(
            picked,
            cwd.join("assets"),
            "cwd assets must win when the exe has none beside it"
        );
    }

    /// Nothing existing anywhere degrades to the compile-time source-tree
    /// root (returned untested — the loaders name the missing files).
    #[test]
    fn asset_root_falls_back_to_compile_time_when_nothing_exists() {
        let base = asset_root_temp("fallback");
        let exe_dir = base.join("exe");
        std::fs::create_dir_all(&exe_dir).expect("exe fixture");
        let compile_time = base.join("compile-assets");
        let picked = pick_asset_root(
            Some(&base.join("no-such-env-dir")),
            Some(&exe_dir),
            None,
            &compile_time,
        );
        let _ = std::fs::remove_dir_all(&base);
        assert_eq!(
            picked, compile_time,
            "with no existing candidate the compile-time root must be returned"
        );
    }

    /// The live resolver in the test environment lands on an existing
    /// `assets/` directory (cwd or the compile-time source tree).
    #[test]
    fn asset_root_resolves_to_an_existing_assets_dir() {
        let root = asset_root();
        assert!(
            root.is_dir(),
            "asset_root() = {} is not an existing directory",
            root.display()
        );
    }
}
