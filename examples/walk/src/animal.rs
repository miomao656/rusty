//! Procedural quadruped animals for the walk example.
//!
//! Four animals wander the ground near the scripted path's end, each a
//! hand-authored [`Skeleton`] of ten bones (root, spine, chest, neck, head,
//! tail and four **single-segment** legs — one bone per leg rotating at the
//! hip, no knee; simpler than two-segment legs and the gait still reads as a
//! trot) skinned to a box mesh of 216 vertices with single-bone weights.
//! Two clips play through [`Animator`]: a gentle 3 s `idle` (spine sway, head
//! bob, tail flick) and a 1 s diagonal `walk` (front-left/rear-right opposed
//! to front-right/rear-left, root bob, tail sway), cross-faded by the
//! animator's 0.25 s blend.
//!
//! Per frame the herd poses exactly like `examples/animation`: `pose` →
//! compose posed locals root-first → skin. On a compute-capable adapter
//! (`engine.caps.compute`, decided once in [`Herd::build`]) the skinning
//! runs in the [`GpuSkin`] compute pass over the bind-local rest vertices
//! and draws through `Renderer::add_skinned_mesh` with
//! `Draw.model = translation(pos) * rotation_z(yaw)` — the shader applies
//! the world transform the CPU path used to bake into the vertices. The
//! herd updates that model every frame as the animal moves. Without
//! compute the CPU [`skin`] path is unchanged: bake the world transform
//! into the skinned vertices → [`GpuMesh::update_vertices`], drawn at
//! identity. The evidence prints which path ran as `skinning=gpu|cpu`
//! (with a `caps compute=` line at startup). The registered skinned
//! bounds are the local bind AABB inflated for bone rotations; the cull
//! transforms them by `Draw.model`, and the shadow fit never sees them
//! (below).
//!
//! **RNG threading:** the herd is built at the *end* of [`crate::scene::Scene::new`]'s
//! single `Rng` stream (forest → mountains → animals), so tree and mountain
//! placement is byte-identical to a build without animals, and the herd
//! *continues* that stream (`Herd::rng`) for its per-frame wander decisions —
//! every random number in the example comes from the one seeded generator.
//!
//! **Shadow trade:** animals are *not* shadow casters (they are not in
//! `shadow_draws`) — on either skinning path. Four skinned meshes per
//! frame would stretch the 2048² shadow fit and the casters are small
//! enough that their absence is not noticeable at the walkthrough's
//! distances; scenery exclusions like the mountains and foliage already
//! set the precedent. The GPU path's registered bounds therefore feed
//! only the frustum cull (via `Draw.model`), never the shadow fit, so
//! the fitted shadow map is unchanged by the path choice.

use crate::scene::Site;
use rusty::asset::texture::TexId;
use rusty::math::Aabb;
use rusty::math::deg;
use rusty::render::anim::{AnimClip, Animator, GpuSkin, Keyframe, Skeleton, skin};
use rusty::render::mesh::{GpuMesh, MeshBuilder, Vertex};
use rusty::render::{Draw, Material};
use rusty::rng::Rng;
use rusty::{Engine, Mat4, Vec3};

/// The four homes, anchored so the scripted walk's end (near (622, 343))
/// looks across them: two within 120 ups of the path end, all within ~250,
/// all clear of the stream band and the house.
const HOMES: [(f32, f32); 4] = [
    (560.0, 250.0),
    (680.0, 260.0),
    (500.0, 180.0),
    (740.0, 300.0),
];

/// Per-animal Wood tints — earthy browns, no new `TexId`.
const TINTS: [[f32; 4]; 4] = [
    [0.45, 0.32, 0.22, 1.0],
    [0.62, 0.48, 0.34, 1.0],
    [0.38, 0.30, 0.24, 1.0],
    [0.55, 0.40, 0.28, 1.0],
];

/// Hip height, ups: the leg bones sit here and the leg boxes hang to z = 0.
const HIP_Z: f32 = 26.0;
/// Wander speed, ups/s.
const WALK_SPEED: f32 = 70.0;
/// Idle timer bounds, s.
const IDLE_MIN: f32 = 1.0;
const IDLE_MAX: f32 = 4.0;
/// A walk ends by timeout after this many seconds.
const WALK_TIMEOUT: f32 = 6.0;
/// Arrival distance: within this many ups of the target, the animal idles.
const ARRIVE: f32 = 8.0;
/// Wander target distance bounds, ups. The minimum keeps a walk at least
/// ~0.75 s long, so the walking-frame evidence stays well over its gate.
const WANDER_MIN: f32 = 60.0;
const WANDER_RADIUS: f32 = 180.0;
/// Target-pick attempts before giving up and idling for [`IDLE_RETRY`] s.
const TARGET_ATTEMPTS: u32 = 32;
/// Idle timer after a failed target pick, s.
const IDLE_RETRY: f32 = 1.0;
/// The stream band animals must stay out of, as `(min_y, max_y)`: the canal
/// footprint (banks y∈[380,480]) plus a margin — narrower than the tree
/// corridor, which exists to keep trunks out of the water's sight lines.
const ANIMAL_STREAM_Y: (f32, f32) = (370.0, 490.0);
/// Tree trunk clearance for wander targets, ups: the largest trunk radius
/// (14, from `scene.rs`) plus 20. Conservative for every actual trunk.
const TRUNK_CLEAR: f32 = 34.0;
/// Idle clip duration, s.
const IDLE_CLIP: f32 = 3.0;
/// Walk clip duration, s.
const WALK_CLIP: f32 = 1.0;

/// Bone indices in [`build_skeleton`]'s fixed add order. The
/// `quadruped_skeleton_has_the_documented_bones` unit test pins these.
const ROOT: usize = 0;
const SPINE: usize = 1;
const CHEST: usize = 2;
const NECK: usize = 3;
const HEAD: usize = 4;
const TAIL: usize = 5;
const LEG_FL: usize = 6;
const LEG_FR: usize = 7;
const LEG_RL: usize = 8;
const LEG_RR: usize = 9;

/// The animal state machine: idle on a timer, or walking toward a target.
#[derive(Clone, Copy, Debug)]
enum State {
    /// Standing on the idle clip; `timer` counts down to the next wander.
    Idle { timer: f32 },
    /// Walking toward `target`; `timer` bounds the walk at [`WALK_TIMEOUT`].
    Walk { target: (f32, f32), timer: f32 },
}

/// A rotation quaternion about Z (yaw), `[x, y, z, w]` glTF order.
fn quat_z(a: f32) -> [f32; 4] {
    [0.0, 0.0, (a * 0.5).sin(), (a * 0.5).cos()]
}

/// A rotation quaternion about Y (pitch — the leg-swing axis).
fn quat_y(a: f32) -> [f32; 4] {
    [0.0, (a * 0.5).sin(), 0.0, (a * 0.5).cos()]
}

/// The ten-bone quadruped skeleton, in the order the index constants above
/// assume: root → spine → chest → neck → head, tail off the spine, front legs
/// off the chest, rear legs off the spine. Rest pose: +X forward, feet at
/// z = 0, hips at [`HIP_Z`].
pub fn build_skeleton() -> Skeleton {
    let mut sk = Skeleton::new();
    let root = sk.add_bone("root", -1, Mat4::translation(Vec3::ZERO));
    let spine = sk.add_bone(
        "spine",
        root as i32,
        Mat4::translation(Vec3::new(0.0, 0.0, HIP_Z)),
    );
    let chest = sk.add_bone(
        "chest",
        spine as i32,
        Mat4::translation(Vec3::new(16.0, 0.0, 0.0)),
    );
    let neck = sk.add_bone(
        "neck",
        chest as i32,
        Mat4::translation(Vec3::new(14.0, 0.0, 2.0)),
    );
    sk.add_bone(
        "head",
        neck as i32,
        Mat4::translation(Vec3::new(8.0, 0.0, 4.0)),
    );
    sk.add_bone(
        "tail",
        spine as i32,
        Mat4::translation(Vec3::new(-14.0, 0.0, 2.0)),
    );
    // Legs: one bone per leg at the hip, the box hanging to the floor.
    sk.add_bone(
        "leg_fl",
        chest as i32,
        Mat4::translation(Vec3::new(-4.0, 9.0, 0.0)),
    );
    sk.add_bone(
        "leg_fr",
        chest as i32,
        Mat4::translation(Vec3::new(-4.0, -9.0, 0.0)),
    );
    sk.add_bone(
        "leg_rl",
        spine as i32,
        Mat4::translation(Vec3::new(-10.0, 9.0, 0.0)),
    );
    sk.add_bone(
        "leg_rr",
        spine as i32,
        Mat4::translation(Vec3::new(-10.0, -9.0, 0.0)),
    );
    sk
}

/// The idle clip: a gentle 3 s loop — spine sway ±4°, chest ±2°, neck
/// counter-sway ±2°, head bob ±1.2 ups with a ±3° yaw, tail flick ±16°. The
/// legs hold still. Start and end keyframes match, so the loop is seamless.
fn idle_clip() -> AnimClip {
    let mut clip = AnimClip::new("idle", IDLE_CLIP);
    // Sway helper: one track of yaw keyframes at the idle beat times.
    let sway = |clip: &mut AnimClip, bone: usize, amp: f32| {
        let beats = [0.0f32, 0.75, 1.5, 2.25, IDLE_CLIP];
        let amps = [0.0, amp, 0.0, -amp, 0.0];
        clip.add_track(
            bone,
            beats
                .into_iter()
                .zip(amps)
                .map(|(t, a)| Keyframe {
                    time: t,
                    translation: Vec3::ZERO,
                    rotation: quat_z(deg(a)),
                    scale: Vec3::ONE,
                })
                .collect(),
        );
    };
    sway(&mut clip, SPINE, 4.0);
    sway(&mut clip, CHEST, 2.0);
    sway(&mut clip, NECK, -2.0);
    sway(&mut clip, TAIL, 16.0);
    // Head: bob and a small yaw on the same beats.
    let beats = [0.0f32, 0.75, 1.5, 2.25, IDLE_CLIP];
    let bobs = [0.0f32, 1.2, 0.0, -1.2, 0.0];
    let yaws = [0.0f32, 3.0, 0.0, -3.0, 0.0];
    clip.add_track(
        HEAD,
        beats
            .into_iter()
            .zip(bobs)
            .zip(yaws)
            .map(|((t, z), y)| Keyframe {
                time: t,
                translation: Vec3::new(0.0, 0.0, z),
                rotation: quat_z(deg(y)),
                scale: Vec3::ONE,
            })
            .collect(),
    );
    clip
}

/// The walk clip: a 1 s diagonal gait sampled as a cosine — front-left and
/// rear-right lead, front-right and rear-left trail, half a cycle apart —
/// with the root bobbing twice per cycle and the tail swaying ±8°. Single
/// segment legs mean the swing is pure hip rotation; the gait reads as a
/// stylized trot.
fn walk_clip() -> AnimClip {
    let mut clip = AnimClip::new("walk", WALK_CLIP);
    let swing = deg(24.0);
    let times: [f32; 9] = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, WALK_CLIP];
    for (bone, phase) in [
        (LEG_FL, 1.0f32),
        (LEG_RR, 1.0),
        (LEG_FR, -1.0),
        (LEG_RL, -1.0),
    ] {
        clip.add_track(
            bone,
            times
                .iter()
                .map(|&t| Keyframe {
                    time: t,
                    translation: Vec3::ZERO,
                    rotation: quat_y(phase * swing * (std::f32::consts::TAU * t / WALK_CLIP).cos()),
                    scale: Vec3::ONE,
                })
                .collect(),
        );
    }
    // Root bob: one dip per diagonal step.
    clip.add_track(
        ROOT,
        vec![
            Keyframe::new(0.0, Vec3::ZERO),
            Keyframe::new(0.25, Vec3::new(0.0, 0.0, 1.0)),
            Keyframe::new(0.5, Vec3::ZERO),
            Keyframe::new(0.75, Vec3::new(0.0, 0.0, 1.0)),
            Keyframe::new(WALK_CLIP, Vec3::ZERO),
        ],
    );
    // Tail sway.
    clip.add_track(
        TAIL,
        vec![
            Keyframe {
                time: 0.0,
                translation: Vec3::ZERO,
                rotation: quat_z(0.0),
                scale: Vec3::ONE,
            },
            Keyframe {
                time: 0.5,
                translation: Vec3::ZERO,
                rotation: quat_z(deg(8.0)),
                scale: Vec3::ONE,
            },
            Keyframe {
                time: WALK_CLIP,
                translation: Vec3::ZERO,
                rotation: quat_z(0.0),
                scale: Vec3::ONE,
            },
        ],
    );
    clip
}

/// The rest-pose skinning data: one box per bone region in rest world space,
/// every vertex weighted 1.0 to its own bone (single-bone-per-vertex;
/// [`skin`] normalizes, so `[1, 0, 0, 0]` is exact). Nine boxes = 216
/// vertices, 324 indices — well under the 1–2 k budget.
#[derive(Clone)]
struct Bind {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    weights: Vec<[u32; 4]>,
    values: Vec<[f32; 4]>,
    uvs: Vec<[f32; 2]>,
    tangents: Vec<Vec3>,
    indices: Vec<u32>,
}

/// Build the bind data against the skeleton's rest world matrices. The bind
/// matrices are pure translations, so a vertex's bone-local rest position is
/// its rest world position minus the bone's offset — the animation example's
/// recipe.
fn build_bind(sk: &Skeleton) -> Bind {
    let bind = sk.world_matrices();
    let mut mb = MeshBuilder::new();
    let mut vert_bone: Vec<usize> = Vec::new();
    let add_box = |mb: &mut MeshBuilder,
                   vert_bone: &mut Vec<usize>,
                   center: Vec3,
                   half: Vec3,
                   bone: usize| {
        let before = mb.vertices.len();
        mb.box_at(center, half);
        for _ in before..mb.vertices.len() {
            vert_bone.push(bone);
        }
    };
    // Torso, neck, head, tail.
    add_box(
        &mut mb,
        &mut vert_bone,
        Vec3::new(0.0, 0.0, 27.0),
        Vec3::new(13.0, 8.0, 8.0),
        SPINE,
    );
    add_box(
        &mut mb,
        &mut vert_bone,
        Vec3::new(16.0, 0.0, 28.0),
        Vec3::new(11.0, 9.0, 9.0),
        CHEST,
    );
    add_box(
        &mut mb,
        &mut vert_bone,
        Vec3::new(30.0, 0.0, 29.0),
        Vec3::new(6.0, 5.0, 6.0),
        NECK,
    );
    add_box(
        &mut mb,
        &mut vert_bone,
        Vec3::new(40.0, 0.0, 33.0),
        Vec3::new(8.0, 6.0, 7.0),
        HEAD,
    );
    add_box(
        &mut mb,
        &mut vert_bone,
        Vec3::new(-20.0, 0.0, 29.0),
        Vec3::new(7.0, 2.5, 2.5),
        TAIL,
    );
    // Legs: boxes hanging from each hip bone down to z = 0.
    for bone in [LEG_FL, LEG_FR, LEG_RL, LEG_RR] {
        let hip = bind[bone].col(3).xyz();
        add_box(
            &mut mb,
            &mut vert_bone,
            hip + Vec3::new(0.0, 0.0, -13.0),
            Vec3::new(4.0, 3.5, 13.0),
            bone,
        );
    }
    let indices = mb.indices.clone();
    let n = mb.vertices.len();
    let mut positions = Vec::with_capacity(n);
    let mut normals = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);
    let mut uvs = Vec::with_capacity(n);
    let mut tangents = Vec::with_capacity(n);
    for (i, v) in mb.vertices.iter().enumerate() {
        let bone = vert_bone[i];
        let world = Vec3::new(v.pos[0], v.pos[1], v.pos[2]);
        let bone_offset = bind[bone].col(3).xyz();
        positions.push([
            world.x - bone_offset.x,
            world.y - bone_offset.y,
            world.z - bone_offset.z,
        ]);
        normals.push([v.normal[0], v.normal[1], v.normal[2]]);
        weights.push([bone as u32, 0, 0, 0]);
        values.push([1.0, 0.0, 0.0, 0.0]);
        uvs.push([v.uv[0], v.uv[1]]);
        tangents.push(Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]));
    }
    Bind {
        positions,
        normals,
        weights,
        values,
        uvs,
        tangents,
        indices,
    }
}

/// An animal's world transform: translation to its ground position and
/// yaw about Z. The CPU path bakes it into the skinned vertices; the GPU
/// path carries it in `Draw.model` — one definition here, so the two
/// paths cannot drift apart.
fn world_matrix(pos: (f32, f32), yaw: f32) -> Mat4 {
    Mat4::translation(Vec3::new(pos.0, pos.1, 0.0)) * Mat4::rotation_z(yaw)
}

/// The GPU path's rest pose: the bind-local `Vertex` records `GpuSkin`
/// consumes — the same positions/normals/uvs/tangents the CPU [`skin`]
/// oracle reads from [`Bind`], white colour via `Vertex::new`. The world
/// transform is NOT baked in; `Draw.model` carries [`world_matrix`].
fn rest_vertices(bind: &Bind) -> Vec<Vertex> {
    (0..bind.positions.len())
        .map(|i| {
            Vertex::new(
                Vec3::new(
                    bind.positions[i][0],
                    bind.positions[i][1],
                    bind.positions[i][2],
                ),
                Vec3::new(bind.normals[i][0], bind.normals[i][1], bind.normals[i][2]),
                bind.uvs[i],
                bind.tangents[i],
            )
        })
        .collect()
}

/// The bounds a GPU-skinned animal mesh is registered with: the local
/// bind AABB inflated on every side by 30% of that axis's extent plus
/// 10% of the longest extent plus a 4-ups pad (the demo banners' and the
/// animation example's formula — the longest-extent term covers points
/// a bone rotation swings onto an axis that is thin at rest). The bounds
/// live in local bind space; the cull transforms them by `Draw.model`
/// (`translation(pos) * rotation_z(yaw)`), and the shadow fit never sees
/// them (animals are not shadow casters). Empty input is the zero box
/// (degrade, never panic).
fn skinned_bounds(positions: &[[f32; 3]]) -> Aabb {
    if positions.is_empty() {
        return Aabb::new(Vec3::ZERO, Vec3::ZERO);
    }
    let mut min = Vec3::ONE * f32::INFINITY;
    let mut max = Vec3::ONE * f32::NEG_INFINITY;
    for p in positions {
        let v = Vec3::new(p[0], p[1], p[2]);
        min = min.min(v);
        max = max.max(v);
    }
    let rest = Aabb::new(min, max);
    let size = rest.max - rest.min;
    let longest = size.x.max(size.y).max(size.z);
    let margin = Vec3::new(
        size.x * 0.30 + longest * 0.10 + 4.0,
        size.y * 0.30 + longest * 0.10 + 4.0,
        size.z * 0.30 + longest * 0.10 + 4.0,
    );
    Aabb::new(rest.min - margin, rest.max + margin)
}

/// True when a wander target `(x, y)` is legal: within [`WANDER_RADIUS`] of
/// `home` but at least [`WANDER_MIN`] away, outside the animal stream band,
/// the house footprint, every tree trunk (conservatively [`TRUNK_CLEAR`] ups)
/// and the scene bounds. Pure — the scatter test and the unit tests share it.
pub fn wander_target_ok(
    x: f32,
    y: f32,
    home: (f32, f32),
    site: &Site,
    trees: &[(f32, f32)],
) -> bool {
    let d = ((x - home.0).powi(2) + (y - home.1).powi(2)).sqrt();
    if d > WANDER_RADIUS || d < WANDER_MIN {
        return false;
    }
    if y >= ANIMAL_STREAM_Y.0 && y <= ANIMAL_STREAM_Y.1 {
        return false;
    }
    let (hx0, hy0, hx1, hy1) = site.house;
    if x >= hx0 && x <= hx1 && y >= hy0 && y <= hy1 {
        return false;
    }
    for &(tx, ty) in trees {
        if ((x - tx).powi(2) + (y - ty).powi(2)).sqrt() < TRUNK_CLEAR {
            return false;
        }
    }
    x.abs() <= crate::scene::SCATTER && y.abs() <= crate::scene::SCATTER
}

/// Pick a wander target for `home` from the herd's rng stream: up to
/// [`TARGET_ATTEMPTS`] uniform points in the wander ring, first one that
/// [`wander_target_ok`] accepts. `None` when every attempt is rejected.
fn pick_target(
    rng: &mut Rng,
    home: (f32, f32),
    site: &Site,
    trees: &[(f32, f32)],
) -> Option<(f32, f32)> {
    for _ in 0..TARGET_ATTEMPTS {
        let angle = rng.range(0.0, std::f32::consts::TAU);
        let radius = rng.range(WANDER_MIN, WANDER_RADIUS);
        let x = home.0 + angle.cos() * radius;
        let y = home.1 + angle.sin() * radius;
        if wander_target_ok(x, y, home, site, trees) {
            return Some((x, y));
        }
    }
    None
}

/// One animal: skeleton, animator, wander state, GPU handles and the
/// bind-pose skinning data plus per-frame scratch.
struct Animal {
    sk: Skeleton,
    anim: Animator,
    idle: usize,
    walk: usize,
    home: (f32, f32),
    /// Current ground position; the animal stands at z = 0.
    pos: (f32, f32),
    /// Facing, radians; +X forward at 0, toward the travel direction.
    yaw: f32,
    state: State,
    /// Dynamic mesh the CPU fallback path uploads into (created
    /// unconditionally; only uploaded to on that path).
    mesh: u32,
    /// GPU skin pass over `bind`, present only when the device reported
    /// compute at herd build time.
    skin: Option<GpuSkin>,
    /// Mesh registered from the GPU skin output (`add_skinned_mesh`);
    /// present exactly when `skin` is. Drawn with [`world_matrix`] as its
    /// model (kept current by [`Herd::update`]); the CPU fallback draws
    /// `mesh` at identity with the world baked into its vertices.
    gpu_mesh: Option<u32>,
    bind: Bind,
    /// Per-frame scratch: posed locals, world matrices, skinned output.
    locals: Vec<Mat4>,
    posed: Vec<Mat4>,
    out_pos: Vec<[f32; 3]>,
    out_nrm: Vec<[f32; 3]>,
    verts: Vec<Vertex>,
}

impl Animal {
    /// Pose and skin one frame — the animation example's
    /// `pose_skin_upload`, with the animal's translation + yaw folded in.
    /// GPU path: `set_bones` + `skin()` only, and the herd keeps the
    /// draw's `Draw.model` at [`world_matrix(pos, yaw)`] so the shader
    /// applies the world transform. CPU fallback: [`skin`], bake
    /// [`world_matrix`] into the vertices, upload; the draw is identity.
    fn step_and_upload(&mut self, engine: &mut Engine, pos: (f32, f32), yaw: f32) {
        self.anim.pose(&mut self.locals);
        for i in 0..self.sk.bones.len() {
            let parent = self.sk.bones[i].parent;
            self.posed[i] = if parent >= 0 {
                self.posed[parent as usize] * self.locals[i]
            } else {
                self.locals[i]
            };
        }
        if let Some(skin) = &mut self.skin {
            skin.set_bones(&self.posed);
            skin.skin();
            return;
        }
        skin(
            &self.bind.positions,
            &self.bind.normals,
            &self.bind.weights,
            &self.bind.values,
            &self.posed,
            &mut self.out_pos,
            &mut self.out_nrm,
        );
        let world = world_matrix(pos, yaw);
        let normal_world = world.normal_matrix();
        self.verts.clear();
        for i in 0..self.bind.positions.len() {
            let p = Vec3::new(self.out_pos[i][0], self.out_pos[i][1], self.out_pos[i][2]);
            let n = Vec3::new(self.out_nrm[i][0], self.out_nrm[i][1], self.out_nrm[i][2]);
            self.verts.push(Vertex::new(
                world.transform_point(p),
                normal_world.transform_dir(n).normalized(),
                self.bind.uvs[i],
                normal_world
                    .transform_dir(self.bind.tangents[i])
                    .normalized(),
            ));
        }
        let mesh = &mut engine.renderer.meshes[self.mesh as usize];
        mesh.update_vertices(&engine.gpu.queue, &self.verts);
        mesh.set_index_count(self.bind.indices.len() as u32);
    }
}

/// The herd: four animals, their draws, the continued rng stream and the
/// walking-frame count the evidence line reports.
pub struct Herd {
    animals: Vec<Animal>,
    draws: Vec<Draw>,
    /// The tree positions, for wander-target rejection.
    trees: Vec<(f32, f32)>,
    /// The scene's rng stream, continued from the build.
    rng: Rng,
    /// Animals in the herd (evidence `animals=`).
    pub count: usize,
    /// Frames where at least one animal was in its walk state (evidence
    /// `walking=`).
    pub walking_frames: u32,
    /// Which skinning path the herd took, decided once in `build` from
    /// `engine.caps.compute`: `"gpu"` when every animal carries a
    /// `GpuSkin`, `"cpu"` for the dynamic-mesh fallback. Printed as
    /// `skinning=` in the evidence.
    pub skin_path: &'static str,
}

impl Herd {
    /// Build the herd at the end of the scene's rng stream: four animals at
    /// [`HOMES`], each with its own dynamic mesh, Wood-tinted material and
    /// animator playing `idle`. The rest pose is uploaded immediately so the
    /// first frame already shows the animals. One skinning decision for
    /// the whole herd, taken here from `engine.caps.compute`: every animal
    /// builds a `GpuSkin` over the local bind pose and registers a skinned
    /// mesh (drawn at [`world_matrix`]) when compute runs; otherwise the
    /// CPU bake-into-vertices path below is used unchanged. The dynamic
    /// mesh is created unconditionally either way (the GPU path simply
    /// never uploads to it).
    pub fn build(engine: &mut Engine, rng: &mut Rng, trees: &[(f32, f32)]) -> Herd {
        let sk = build_skeleton();
        let bind = build_bind(&sk);
        let n = bind.positions.len();
        let use_gpu_skin = engine.caps.compute;
        let mut animals = Vec::with_capacity(HOMES.len());
        let mut draws = Vec::with_capacity(HOMES.len());
        for (i, &home) in HOMES.iter().enumerate() {
            let mat = engine
                .renderer
                .add_material(Material::new(TexId::Wood).tinted(TINTS[i]).rough(0.9));
            let mesh = {
                let device = &engine.gpu.device;
                engine.renderer.add_mesh(GpuMesh::dynamic(
                    device,
                    n as u64,
                    bind.indices.len() as u64,
                ))
            };
            engine.renderer.meshes[mesh as usize].update_indices(&engine.gpu.queue, &bind.indices);
            let (skin, gpu_mesh) = if use_gpu_skin {
                // GPU path: rest pose is the local bind pose (world NOT
                // baked — `Draw.model` applies `world_matrix`), weights
                // upload once, and the compute output registers as a
                // skinned mesh under inflated local bounds. Identity
                // bones + an initial `skin()` keep the buffer valid
                // before the first `step_and_upload` poses it (which
                // runs just below, before the first draw).
                let mut skin = GpuSkin::new(
                    &engine.gpu.device,
                    &engine.gpu.queue,
                    &engine.caps,
                    n as u32,
                    sk.bones.len() as u32,
                );
                skin.set_rest(&rest_vertices(&bind));
                skin.set_weights(&bind.weights, &bind.values);
                skin.set_bones(&vec![Mat4::IDENTITY; sk.bones.len()]);
                let gpu_mesh = engine.renderer.add_skinned_mesh(
                    &bind.indices,
                    &skin,
                    skinned_bounds(&bind.positions),
                );
                skin.skin();
                (Some(skin), Some(gpu_mesh))
            } else {
                (None, None)
            };
            let mut anim = Animator::new();
            let idle = anim.add_clip(idle_clip());
            let walk = anim.add_clip(walk_clip());
            anim.play(idle);
            let mut animal = Animal {
                sk: sk.clone(),
                anim,
                idle,
                walk,
                home,
                pos: home,
                yaw: rng.range(-std::f32::consts::PI, std::f32::consts::PI),
                state: State::Idle {
                    timer: rng.range(IDLE_MIN, IDLE_MAX),
                },
                mesh,
                skin,
                gpu_mesh,
                bind: bind.clone(),
                locals: vec![Mat4::IDENTITY; sk.bones.len()],
                posed: vec![Mat4::IDENTITY; sk.bones.len()],
                out_pos: Vec::new(),
                out_nrm: Vec::new(),
                verts: Vec::with_capacity(n),
            };
            animal.step_and_upload(engine, home, animal.yaw);
            // GPU path draws the skinned mesh at the animal's world
            // transform; the CPU fallback draws the dynamic mesh at
            // identity (world baked into its vertices). `Herd::update`
            // keeps the GPU model current as the animal moves.
            let (draw_mesh, model) = match animal.gpu_mesh {
                Some(gpu_mesh) => (gpu_mesh, world_matrix(home, animal.yaw)),
                None => (mesh, Mat4::IDENTITY),
            };
            draws.push(Draw {
                mesh: draw_mesh,
                material: mat,
                model,
            });
            animals.push(animal);
        }
        Herd {
            animals,
            draws,
            trees: trees.to_vec(),
            rng: rng.clone(),
            count: HOMES.len(),
            walking_frames: 0,
            skin_path: if use_gpu_skin { "gpu" } else { "cpu" },
        }
    }

    /// The herd's draws, appended to the scene view each frame.
    pub fn draws(&self) -> &[Draw] {
        &self.draws
    }

    /// Advance every animal one frame: the wander state machine, the
    /// animation step, skinning and upload. A frame counts toward
    /// [`Herd::walking_frames`] when at least one animal is in its walk
    /// state.
    pub fn update(&mut self, engine: &mut Engine, dt: f32) {
        let site = Site::default();
        for (i, a) in self.animals.iter_mut().enumerate() {
            // Copy the state out so the match arms can reassign it and call
            // back into the herd's rng without borrowing conflicts.
            let state = a.state;
            let next = match state {
                State::Idle { timer } => {
                    let t = timer - dt;
                    if t > 0.0 {
                        State::Idle { timer: t }
                    } else {
                        match pick_target(&mut self.rng, a.home, &site, &self.trees) {
                            Some(target) => {
                                a.anim.play(a.walk);
                                State::Walk { target, timer: 0.0 }
                            }
                            None => State::Idle { timer: IDLE_RETRY },
                        }
                    }
                }
                State::Walk { target, timer } => {
                    let t = timer + dt;
                    let (dx, dy) = (target.0 - a.pos.0, target.1 - a.pos.1);
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist < ARRIVE || t >= WALK_TIMEOUT {
                        a.anim.play(a.idle);
                        State::Idle {
                            timer: self.rng.range(IDLE_MIN, IDLE_MAX),
                        }
                    } else {
                        // dist >= ARRIVE (8) here, so the division is safe.
                        let step = (WALK_SPEED * dt).min(dist);
                        a.pos.0 += dx / dist * step;
                        a.pos.1 += dy / dist * step;
                        a.yaw = dy.atan2(dx);
                        State::Walk { target, timer: t }
                    }
                }
            };
            a.state = next;
            a.anim.step(dt);
            a.step_and_upload(engine, a.pos, a.yaw);
            // GPU path: the draw's model carries the world transform the
            // CPU bake folds into its vertices, so keep it current with
            // the animal's new pos/yaw. CPU-path draws stay at identity.
            if a.gpu_mesh.is_some() {
                self.draws[i].model = world_matrix(a.pos, a.yaw);
            }
        }
        if self
            .animals
            .iter()
            .any(|a| matches!(a.state, State::Walk { .. }))
        {
            self.walking_frames += 1;
        }
    }

    /// FNV-1a over the seed and the animals' rounded final positions — the
    /// evidence line's `animalhash=`. The seed goes in first, so two seeds
    /// can never collide even if the wander happened to land identically;
    /// same helper style as `scene.rs`'s `treehash`.
    pub fn hash(&self, seed: u64) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in seed.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for a in &self.animals {
            for b in (a.pos.0.round() as i64)
                .to_le_bytes()
                .into_iter()
                .chain((a.pos.1.round() as i64).to_le_bytes())
            {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The skeleton carries the ten documented bones, at the indices the
    /// constants assume.
    #[test]
    fn quadruped_skeleton_has_the_documented_bones() {
        let sk = build_skeleton();
        assert_eq!(sk.bones.len(), 10);
        for (name, idx) in [
            ("root", ROOT),
            ("spine", SPINE),
            ("chest", CHEST),
            ("neck", NECK),
            ("head", HEAD),
            ("tail", TAIL),
            ("leg_fl", LEG_FL),
            ("leg_fr", LEG_FR),
            ("leg_rl", LEG_RL),
            ("leg_rr", LEG_RR),
        ] {
            assert_eq!(sk.find(name), Some(idx), "bone {name}");
        }
    }

    /// The walk clip moves the legs: at t = 0 and t = half the duration at
    /// least one leg bone's matrix differs (the diagonal pairs are opposed).
    #[test]
    fn walk_clip_moves_the_legs() {
        let clip = walk_clip();
        let mut a = vec![Mat4::IDENTITY; 10];
        let mut b = vec![Mat4::IDENTITY; 10];
        clip.sample(0.0, &mut a);
        clip.sample(clip.duration * 0.5, &mut b);
        let legs = [LEG_FL, LEG_FR, LEG_RL, LEG_RR];
        assert!(
            legs.iter().any(|&i| a[i] != b[i]),
            "no leg bone moved at half cycle"
        );
    }

    /// The idle clip is gentle: over the whole clip no bone travels more
    /// than 2 ups or rotates more than 20° from its t = 0 pose.
    #[test]
    fn idle_clip_is_gentle() {
        let clip = idle_clip();
        let mut base = vec![Mat4::IDENTITY; 10];
        clip.sample(0.0, &mut base);
        for step in 0..=24 {
            let t = clip.duration * step as f32 / 24.0;
            let mut pose = vec![Mat4::IDENTITY; 10];
            clip.sample(t, &mut pose);
            for (i, m) in pose.iter().enumerate() {
                let moved = (m.col(3).xyz() - base[i].col(3).xyz()).length();
                assert!(moved < 2.0, "bone {i} moved {moved} ups at t={t}");
                let angle = rotation_angle(&base[i], m);
                assert!(
                    angle < deg(20.0),
                    "bone {i} rotated {} at t={t}",
                    angle.to_degrees()
                );
            }
        }
    }

    /// The rotation angle between two matrices' linear parts: the trace of
    /// AᵀB on the 3×3 blocks, i.e. the sum of the column dot products.
    fn rotation_angle(a: &Mat4, b: &Mat4) -> f32 {
        let tr = a.col(0).xyz().dot(b.col(0).xyz())
            + a.col(1).xyz().dot(b.col(1).xyz())
            + a.col(2).xyz().dot(b.col(2).xyz());
        ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
    }

    /// The wander-target test rejects the stream band, tree trunks, out-of
    /// -ring points and the house footprint, and accepts clear ground.
    #[test]
    fn wander_target_ok_rejects_exclusions() {
        let site = Site::default();
        let home = (560.0, 250.0);
        let trees = [(610.0, 250.0)];
        // Stream band: inside y∈[370,490], but within the ring of `home`.
        assert!(!wander_target_ok(560.0, 400.0, home, &site, &trees));
        // Tree trunk clearance: 60 ups from home (at WANDER_MIN), 10 from
        // the trunk.
        assert!(!wander_target_ok(620.0, 252.0, home, &site, &trees));
        // Outside the ring and inside it.
        assert!(!wander_target_ok(760.0, 250.0, home, &site, &trees));
        assert!(!wander_target_ok(570.0, 250.0, home, &site, &trees));
        // A known-good point: 85 ups from home, 61 from the trunk.
        assert!(wander_target_ok(620.0, 310.0, home, &site, &trees));
        // House footprint: the real homes are > 180 ups from the house, so
        // the guard only fires for a synthetic home next to it.
        let near_house = (800.0, 500.0);
        assert!(!wander_target_ok(850.0, 560.0, near_house, &site, &trees));
        assert!(wander_target_ok(860.0, 500.0, near_house, &site, &trees));
    }

    /// Component-wise box comparison with a small epsilon (the inflation
    /// formula's 0.30/0.10 factors are not exact in binary).
    fn assert_box(b: &Aabb, min: Vec3, max: Vec3) {
        let eps = 1e-5;
        assert!(
            (b.min.x - min.x).abs() < eps,
            "min.x {} != {min:?}",
            b.min.x
        );
        assert!(
            (b.min.y - min.y).abs() < eps,
            "min.y {} != {min:?}",
            b.min.y
        );
        assert!(
            (b.min.z - min.z).abs() < eps,
            "min.z {} != {min:?}",
            b.min.z
        );
        assert!(
            (b.max.x - max.x).abs() < eps,
            "max.x {} != {max:?}",
            b.max.x
        );
        assert!(
            (b.max.y - max.y).abs() < eps,
            "max.y {} != {max:?}",
            b.max.y
        );
        assert!(
            (b.max.z - max.z).abs() < eps,
            "max.z {} != {max:?}",
            b.max.z
        );
    }

    /// `skinned_bounds` inflates the rest AABB by the demo formula (30%
    /// of each axis extent + 10% of the longest extent + 4 ups a side);
    /// empty input degrades to the zero box.
    #[test]
    fn skinned_bounds_inflate_the_rest_aabb_on_every_axis() {
        let positions = [[0.0, 0.0, 0.0], [10.0, 20.0, 30.0]];
        let b = skinned_bounds(&positions);
        // Extents (10, 20, 30), longest 30 → margins (10, 13, 16).
        assert_box(
            &b,
            Vec3::new(-10.0, -13.0, -16.0),
            Vec3::new(20.0, 33.0, 46.0),
        );
        for p in &positions {
            assert!(
                b.contains(Vec3::new(p[0], p[1], p[2])),
                "rest point outside"
            );
        }
        assert_eq!(skinned_bounds(&[]), Aabb::new(Vec3::ZERO, Vec3::ZERO));
    }

    /// The registered bounds cover the animals as posed: every bind
    /// position, and every position the CPU `skin()` oracle produces
    /// across the idle and walk clips, stays inside — so the cull (which
    /// transforms the bounds by `Draw.model`) never hides a live animal
    /// whose posed vertices are on screen.
    #[test]
    fn skinned_bounds_cover_the_posed_animals() {
        let sk = build_skeleton();
        let bind = build_bind(&sk);
        let bounds = skinned_bounds(&bind.positions);
        for p in &bind.positions {
            assert!(
                bounds.contains(Vec3::new(p[0], p[1], p[2])),
                "bind point {p:?} outside {bounds:?}"
            );
        }
        let nb = sk.bones.len();
        let mut locals = vec![Mat4::IDENTITY; nb];
        let mut posed = vec![Mat4::IDENTITY; nb];
        let mut out_pos = Vec::new();
        let mut out_nrm = Vec::new();
        for clip in [idle_clip(), walk_clip()] {
            for step in 0..=8 {
                let t = clip.duration * step as f32 / 8.0;
                // Mirror `Animator::pose`'s identity reset before sampling.
                locals.iter_mut().for_each(|m| *m = Mat4::IDENTITY);
                clip.sample(t, &mut locals);
                for i in 0..nb {
                    let parent = sk.bones[i].parent;
                    posed[i] = if parent >= 0 {
                        posed[parent as usize] * locals[i]
                    } else {
                        locals[i]
                    };
                }
                skin(
                    &bind.positions,
                    &bind.normals,
                    &bind.weights,
                    &bind.values,
                    &posed,
                    &mut out_pos,
                    &mut out_nrm,
                );
                for p in &out_pos {
                    assert!(
                        bounds.contains(Vec3::new(p[0], p[1], p[2])),
                        "posed vertex {p:?} outside {bounds:?} at t={t}"
                    );
                }
            }
        }
    }

    /// The GPU rest pose carries the bind data verbatim (pos/normal/uv/
    /// tangent per vertex, white colour) — the same records the CPU
    /// oracle consumes, so GPU≡CPU by construction (proven end-to-end in
    /// `coverage_gpu_skinning_draw`).
    #[test]
    fn rest_vertices_match_the_bind_data() {
        let bind = build_bind(&build_skeleton());
        let rest = rest_vertices(&bind);
        assert_eq!(rest.len(), bind.positions.len());
        for (i, v) in rest.iter().enumerate() {
            assert_eq!(v.pos, bind.positions[i], "pos {i}");
            assert_eq!(v.normal, bind.normals[i], "normal {i}");
            assert_eq!(v.uv, bind.uvs[i], "uv {i}");
            assert_eq!(
                v.tangent,
                [bind.tangents[i].x, bind.tangents[i].y, bind.tangents[i].z],
                "tangent {i}"
            );
            assert_eq!(v.color, [1.0, 1.0, 1.0, 1.0], "colour {i}");
        }
    }

    /// The shared world transform is exactly `translation(pos) *
    /// rotation_z(yaw)` — the CPU bake and the GPU `Draw.model` agree.
    #[test]
    fn world_matrix_is_translation_times_yaw() {
        let m = world_matrix((10.0, 20.0), std::f32::consts::FRAC_PI_2);
        let expect = Mat4::translation(Vec3::new(10.0, 20.0, 0.0))
            * Mat4::rotation_z(std::f32::consts::FRAC_PI_2);
        assert_eq!(m, expect);
        let p = m.transform_point(Vec3::new(1.0, 0.0, 0.0));
        assert!((p.x - 10.0).abs() < 1e-5, "x {} != 10", p.x);
        assert!((p.y - 21.0).abs() < 1e-5, "y {} != 21", p.y);
        assert!(p.z.abs() < 1e-5, "z {} != 0", p.z);
    }
}
