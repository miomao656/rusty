//! The demo's first-person player mode.
//!
//! The landscape preset gains a walkable body: a [`PlayerController`] capsule
//! spawned on the terrain, colliding with the heightfield through a trimesh
//! collider built from the landscape's own mesh, driven by windowed input (F
//! toggles it, the cursor grabs, ESC releases, WASD + Space move and jump) or
//! by the deterministic offscreen script (`--fps`). The orbit camera is never
//! modified, so toggling back to orbit restores exactly the view that was
//! there.
//!
//! # The collider seam
//!
//! [`RapierWorld::add_brush`] is the engine's only trimesh path: it fans each
//! [`Brush`]'s planes into triangles. A 257² heightfield is 78 642 triangles
//! over 66 049 vertices, and `brush_trimesh` scans every vertex per plane —
//! one brush would be ~5×10⁹ scans. The terrain is therefore partitioned into
//! one-row strips (256 brushes of 512 triangles over 514 vertices each,
//! ~7×10⁷ scans, a fraction of a second, once per FPS init): the same
//! triangles, the same vertices, split across colliders so the per-plane
//! vertex scan stays local. The character controller queries all of them.
//!
//! # The spawn, and a controller stall worth knowing
//!
//! [`SPAWN_XY`] sits just outside the lake's scatter exclusion on the east
//! shore, [`SPAWN_YAW`] looks west across the lake toward the tree cluster the
//! landscape preset showcases, and [`spawn_feet`] puts the capsule's feet
//! [`SPAWN_CLEAR`] ups above the interpolated terrain height there.
//!
//! The westward walk is the one measured line that stays grounded for the
//! whole script: it descends onto the plaza's flattened disk. On the *sloped*
//! shore lines the rapier character controller used to stall partway — the
//! capsule stopped dead on ground far below any slope it should struggle on;
//! the bare-collider reproduction of it (thin box colliders in a
//! [`RapierWorld`]) is fixed in `rusty`'s controller, whose climb limit now
//! covers the edge-normal band thin colliders produce (CHANGELOG, and
//! `character_keeps_climbing_a_thin_slab_staircase`). The spawn still faces the
//! flat plaza: the measured showcase line.

use rusty::Engine;
use rusty::asset::texture::TexId;
use rusty::input::{InputState, Key};
use rusty::math::{Aabb, Plane, Vec3};
use rusty::physics::Brush;
use rusty::physics::RapierWorld;
use rusty::player::{PlayerConfig, PlayerController};
use rusty::render::overlay::OverlayCmds;
use rusty::terrain::Heightfield;
use std::sync::{Arc, Mutex};

use super::{Demo, STEP};

/// The windowed camera mode: the orbit rig, or the first-person player.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// The orbit rig — the demo's default camera.
    #[default]
    Orbit,
    /// The first-person player on the landscape terrain.
    Fps,
}

/// The FPS state the windowed App holds while the mode is [`Mode::Fps`]: the
/// capsule. It survives a toggle back to orbit, so re-entering FPS resumes
/// in place; the terrain colliders it collides with stay in the physics
/// world (the handles are bookkeeping only — the world owns the colliders).
pub struct Fps {
    /// The capsule controller; its camera is the frame's eye.
    pub player: PlayerController,
}

/// The spawn point on the terrain, ups: just outside the lake's scatter
/// exclusion (the lake quad spans ±600 with a 60-up shore margin) on the east
/// shore, on natural ground (height ≈171 ups) well above the waterline. The
/// westward walk from here descends across the lake's east shore onto the
/// plaza's flattened disk — flat ground the capsule stays grounded on for the
/// whole scripted run, where the sloped shore lines stall the character
/// controller partway (a rapier quirk recorded in the module doc).
pub const SPAWN_XY: (f32, f32) = (720.0, 0.0);

/// The spawn's facing, radians: yaw 0 looks along +X, so π looks along −X —
/// west across the lake toward the tree cluster the landscape preset's own
/// camera showcases (its eye→target runs west-southwest), with the far shore's
/// scatter beyond the water.
pub const SPAWN_YAW: f32 = std::f32::consts::PI;

/// How far above the interpolated terrain height the spawn's feet sit, ups:
/// enough to clear the bilinear surface without a visible drop.
pub const SPAWN_CLEAR: f32 = 0.1;

/// The grid rows per terrain collider strip (see the module doc).
const STRIP_ROWS: usize = 1;

/// The offscreen script's idle lead-in, in frames: long enough for the capsule
/// to settle into its terrain contact before W is held.
const SCRIPT_CONTACT_FRAMES: u32 = 30;

/// The capsule's feet at the spawn: [`SPAWN_XY`] over the terrain,
/// [`SPAWN_CLEAR`] ups above the interpolated height.
pub fn spawn_feet(hf: &Heightfield) -> Vec3 {
    let (x, y) = SPAWN_XY;
    Vec3::new(x, y, hf.height(x, y) + SPAWN_CLEAR)
}

/// Build the terrain's trimesh colliders through [`RapierWorld::add_brush`],
/// one brush per grid-row strip of the landscape mesh (the module doc explains
/// the partition). Returns the handles, in strip order.
pub fn build_terrain_colliders(physics: &mut RapierWorld, hf: &Heightfield) -> Vec<usize> {
    let mb = hf.build_mesh();
    let grid = hf.config().grid;
    let verts: Vec<Vec3> = mb
        .vertices
        .iter()
        .map(|v| Vec3::new(v.pos[0], v.pos[1], v.pos[2]))
        .collect();
    let mut handles = Vec::new();
    let mut id = 0u32;
    let mut j0 = 0usize;
    while j0 < grid - 1 {
        let j1 = (j0 + STRIP_ROWS).min(grid - 1);
        let start = j0 * grid;
        let end = (j1 + 1) * grid;
        let mut planes = Vec::with_capacity((j1 - j0) * (grid - 1) * 2);
        for j in j0..j1 {
            for i in 0..grid - 1 {
                let a = j * grid + i;
                // The mesh's two triangles per cell, in the mesh's winding.
                for tri in [[a, a + 1, a + grid + 1], [a, a + grid + 1, a + grid]] {
                    // The plane is the triangle's own: `brush_trimesh` keeps
                    // only the vertices lying ON a plane (within 1e-3), and a
                    // smooth (averaged) normal would leave the triangle's own
                    // vertices off it by the local curvature — far more than
                    // the epsilon — and emit nothing. The cross product's
                    // winding matches the mesh's CCW-from-above cells.
                    let (p0, p1, p2) = (verts[tri[0]], verts[tri[1]], verts[tri[2]]);
                    let cross = (p1 - p0).cross(p2 - p0);
                    if cross.length_sq() < 1e-12 {
                        continue;
                    }
                    let n = cross.normalized();
                    let centroid = (p0 + p1 + p2) / 3.0;
                    planes.push(Plane::new(n, -n.dot(centroid)));
                }
            }
        }
        let mut aabb = Aabb::new(verts[start], verts[start]);
        for v in &verts[start..end] {
            aabb.merge_point(*v);
        }
        let brush = Brush {
            planes,
            verts: verts[start..end].to_vec(),
            aabb,
            material: TexId::Sand,
            uv_scale: 0.0,
            id,
            clip_only: false,
            no_shadow: false,
        };
        handles.push(physics.add_brush(&brush));
        id += 1;
        j0 = j1;
    }
    handles
}

/// The offscreen input script: idle for [`SCRIPT_CONTACT_FRAMES`] frames to
/// establish the terrain contact, then W held for the rest of the run.
pub fn script_input(frame: u32) -> InputState {
    if frame < SCRIPT_CONTACT_FRAMES {
        InputState::default()
    } else {
        InputState {
            down: vec![Key::W],
            ..InputState::default()
        }
    }
}

/// What one offscreen FPS run proved: the horizontal distance walked, the
/// grounding on the final frame, and the frame count.
pub struct Outcome {
    /// Total horizontal path length, ups.
    pub moved: f32,
    /// Whether the capsule was grounded on the last frame.
    pub grounded: bool,
    /// The frames the run simulated.
    pub frames: u32,
}

/// Run the scripted FPS mode offscreen: build the terrain colliders and the
/// capsule once, then simulate [`STEP`] frames of `engine.simulate` +
/// `player.update` + a rendered frame (the player camera with a crosshair),
/// and report the outcome. The caller prints the evidence line and stakes the
/// exit code on it.
pub fn run_offscreen(engine: &mut Engine, state: &Arc<Mutex<Demo>>, frames: u32) -> Outcome {
    // One-off: the terrain colliders and the spawn, both from the heightfield
    // the landscape was built from.
    let spawn = {
        let s = state.lock().unwrap();
        let land = s
            .landscape
            .as_ref()
            .expect("the fps mode runs on the landscape preset");
        // The handles are bookkeeping only — the physics world owns the
        // colliders — so the offscreen path drops them.
        // These are example-internal utilities that need concrete RapierWorld access.
        if let Some(rapier) = engine.physics_as_rapier() {
            build_terrain_colliders(rapier, &land.hf);
        }
        spawn_feet(&land.hf)
    };
    let mut player = if let Some(rapier) = engine.physics_as_rapier() {
        PlayerController::new(rapier, spawn, PlayerConfig::default())
    } else {
        panic!("FPS mode requires the built-in RapierWorld backend");
    };
    player.yaw = SPAWN_YAW;

    let aspect = engine.width as f32 / engine.height as f32;
    let mut hud = OverlayCmds::new(engine.width as f32, engine.height as f32);
    let mut moved = 0.0f32;
    let mut prev = player.position();
    let mut grounded = player.grounded;
    for frame in 0..frames {
        engine.simulate(STEP);
        let input = script_input(frame);
        // PlayerController::update needs concrete RapierWorld access.
        if let Some(rapier) = engine.physics_as_rapier() {
            player.update(&input, rapier, STEP);
        }
        let pos = player.position();
        moved += ((pos.x - prev.x).powi(2) + (pos.y - prev.y).powi(2)).sqrt();
        prev = pos;
        grounded = player.grounded;
        engine.camera = player.camera(aspect);
        let view = {
            let s = state.lock().unwrap();
            s.scene_view(engine)
        };
        let (w, h) = (engine.width as f32, engine.height as f32);
        hud.begin(w, h);
        hud.crosshair(w * 0.5, h * 0.5, 10.0, 4.0, [1.0, 1.0, 1.0, 0.85]);
        engine.render_view_with_overlay(view, &mut hud);
    }
    Outcome {
        moved,
        grounded,
        frames,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusty::terrain::TerrainConfig;

    /// The spawn helper puts the feet on the terrain at the spawn point:
    /// x/y are the documented spawn, z is the interpolated height plus the
    /// clearance — the capsule's feet rest on the heightfield the collider is
    /// built from, so the first contact frame finds ground, not air.
    #[test]
    fn fps_spawn_sits_on_terrain() {
        let hf = Heightfield::new(TerrainConfig {
            seed: 0,
            extent: 2000.0,
            grid: 257,
            amplitude: 300.0,
            octaves: 6,
            ridge_weight: 0.6,
            flatten: 1.0,
        });
        let feet = spawn_feet(&hf);
        let (x, y) = SPAWN_XY;
        assert!((feet.x - x).abs() < 1e-6, "x {}", feet.x);
        assert!((feet.y - y).abs() < 1e-6, "y {}", feet.y);
        assert!(
            (feet.z - (hf.height(x, y) + SPAWN_CLEAR)).abs() < 1e-6,
            "z {} vs terrain {}",
            feet.z,
            hf.height(x, y)
        );
    }

    /// The script idles through the contact lead-in and holds W after it —
    /// the offscreen run's whole input contract.
    #[test]
    fn fps_script_is_idle_then_w() {
        for frame in 0..SCRIPT_CONTACT_FRAMES {
            let input = script_input(frame);
            assert!(input.down.is_empty(), "frame {frame} moved");
        }
        for frame in SCRIPT_CONTACT_FRAMES..300 {
            let input = script_input(frame);
            assert!(input.is_down(Key::W), "frame {frame} did not hold W");
        }
    }
}
