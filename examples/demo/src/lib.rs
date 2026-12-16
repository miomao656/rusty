//! demo — the twilight courtyard showcase.
//!
//! One scene that exercises every modern technology the engine has, arranged so
//! a single screenshot reads as a finished image. The brief is "beautiful", not
//! "exhaustive": every technology below is visible in the frame, not merely
//! called.
//!
//! # The scene
//!
//! A 4000 x 4000 concrete courtyard at the origin, Z up, in the engine's
//! Quake-scale units. A wet patch in the middle carries the reflections, a
//! coping-rimmed pool sits at the centre, eight metal-plate columns stand in two
//! rows and cast an orthographic shadow map across the floor, braziers at the column
//! bases throw embers and warm point light, two skinned banners cross-fade
//! between an idle sway and a gust, crates and spheres settle under rapier beside
//! a kinematic platform, and ten point lights are culled through the clustered
//! forward lighting grid so the floor shows distinct pools of light.
//!
//! # The landscape preset
//!
//! `--preset landscape` swaps the courtyard for the photorealistic showcase:
//! a [`rusty::terrain::Heightfield`] (extent 2000, amplitude 300, six octaves,
//! ridge weight 0.6, a flattened spawn plaza) drawn as one splat-material mesh
//! through the renderer's `add_splat_material_layers` — the four layers sample
//! the vendored CC0 PBR set (`assets/textures/`, credits in its `CREDITS.md`:
//! leafy grass, aerial rocks, dirt and snow, an albedo plus an OpenGL normal
//! each), a static mirror-still lake at
//! 0.15·amplitude for the SSR to reflect, open-source CC0 glb models
//! (`assets/models/`, credits in the packs' own `CREDITS.md`) placed by the
//! seeded scatter of [`models`] — trees, rocks, grass tufts and bushes from
//! named nodes, kept clear of the plaza and the lake by the scatter config's
//! exclusion rules — a day sky with IBL on, and the full post chain — SSAO,
//! SSR, TAA, DoF, bloom, FXAA. The water is a static quad, not walk's
//! animated sine grid: SSR needs a stable reflector, and the showcase reads
//! as a still frame. The models merge into one draw per (kind × node name);
//! nature.glb's `COLOR_0` is bound as per-vertex colours multiplied into the
//! albedo (see [`models`]); forest.glb's atlas image is a tint/shade ramp,
//! not picture art, and stays unbound — its kinds take the engine TexId
//! tints; the tree, grass and bush materials carry the flag-gated wind sway
//! the scene shader's vertex stage reads, so the foliage drifts with the sim
//! clock while the rocks stay put.
//!
//! The vendored packs and textures resolve through [`models::asset_root`]:
//! `RUSTY_ASSET_DIR`, then an `assets/` beside the executable, then one in
//! the working directory, then the compile-time source tree — so a packaged
//! `landscape` run finds the `assets/` shipped beside the binaries (see
//! [`models`]).
//!
//! # The composition pose
//!
//! The landscape camera is a photographic pose, not a top-down ridge view: a
//! low eye (110 ups above the terrain, 2.3x the player's 48-ups eye) on the
//! south-southeast shore, looking WNW across the lake basin at the west tree
//! cluster, with the target on the view ray 1500 ups out and 500 below the
//! eye — pitch -18.4°, which puts the true horizon at row 200 of 600, the
//! upper third. `landscape_composition_pose_frames_the_world` stakes the
//! frame with four pixel probes (960×600, BGR): sky = bright blue or haze
//! (`b>=90 && b-r>=8 && r+g+b>=450`), water = the dark blue-grey mirror
//! (`b>=60 && b-r>=8 && g-r>=2 && r+g+b<480`), model = canopy green
//! (`g>=r+15 && g>=b+10`); (a) the sky-pixel row band (rows with a quarter of
//! their width sky) lies in the upper third — measured 0..214 of 600,
//! threshold 220; (b) the lower half is ground — 0.8% sky-or-model pixels,
//! threshold 10%; (c) canopies silhouette the sky band — 352 model-sky
//! 4-adjacencies, threshold 20; (d) the lake is in frame — 45 696 water
//! pixels, threshold 500. The red run on the old top-down ridge pose fails
//! (a) (sky band to row 276) and (c) (3 adjacencies); the windowed orbit rig
//! initializes from this pose, so `F` and the orbit start on the same view.
//! The landscape preset is also the demo's first-person mode: `F` in the
//! windowed app swaps the orbit rig for a [`rusty::player::PlayerController`]
//! capsule on the terrain — mouse-look, WASD, Space, a crosshair, ESC
//! releasing the cursor grab walk-style — and `--offscreen --fps` runs the
//! same path headless with a scripted input (idle, then W held) and prints a
//! `demo: fps moved=… grounded=…` evidence line. The capsule collides with
//! the heightfield through trimesh colliders built from the terrain mesh
//! (see [`fps`] for the seam and the spawn).
//!
//! # What each technology is doing here
//!
//! - [`rusty::render::meshlet`] clusters every column into meshlets of at most
//!   eight triangles and [`rusty::render::meshlet::cull_clusters`] drops the
//!   ones outside the frustum each frame, so the columns are drawn from surviving
//!   clusters rather than from whole meshes.
//! - [`rusty::render::cluster`] builds the tiled cluster grid and
//!   [`rusty::render::cluster::ClusterGrid::cull_lights`] marks every light into
//!   the clusters its sphere overlaps; the scene shader then lights the floor
//!   from those, which is what makes the light pools read as pools.
//! - [`rusty::render::sky`] is the twilight atmosphere: a low sun, a drifting
//!   cloud band. The courtyard shades without IBL — the sky feeds every
//!   material through the fog colour and the ambient tint the demo derives
//!   from [`rusty::render::sky::sample_sky`] — while the landscape preset
//!   enables the renderer's `ibl_enabled` knob, so the irradiance and
//!   prefiltered cubemaps the renderer builds from its sky settings are
//!   sampled there.
//! - [`rusty::render::particles`] runs four ember emitters and one dust field.
//!   On a compute-capable adapter the embers are the GPU-particles worked
//!   example: each column's `GpuSim` simulates on the GPU, `expand_quads`
//!   expands its slots into camera-facing quads (smooth per-particle size and
//!   colour/alpha over the life), the quad buffer is registered once with
//!   `Renderer::add_gpu_mesh` under bounds covering the plume, and the shared
//!   ember material is un-tinted so the expansion's vertex colour carries the
//!   ramp. The dust field stays on the CPU: `ParticleSim` expanded into the
//!   three age-bucket dynamic meshes (each bucket its own tinted material),
//!   sharing that path with nothing else in GPU mode — `sims` then holds only
//!   the dust sim. Without compute (e.g. a CPU-only adapter, while GPU
//!   skinning would also be off), the embers degrade to that same CPU bucket
//!   path (every ember column plus the dust in `sims`, no `GpuSim` created),
//!   so the fallback is exactly the pre-GPU demo. The emission RNG is
//!   xorshift32 (PRNG-32), so no adapter needs `SHADER_INT64` — the int64-less
//!   Android test device/Adreno runs the GPU path like any other compute device. The
//!   evidence line prints which path ran as `particles=gpu|cpu` and the
//!   caps line carries `int64=`.
//! - [`rusty::render::anim`] skins two banners: an [`Animator`] cross-fades
//!   between the idle and gust clips every frame. When the adapter reports
//!   compute (`engine.caps.compute`), the banners are the GPU-skinning worked
//!   example: each banner's rest pose, weights and per-frame posed bones go
//!   through [`rusty::render::anim::GpuSkin`], the compute output is
//!   registered with `Renderer::add_skinned_mesh` (local rest vertices, the
//!   mount transform carried by `Draw.model`), and no vertex ever reaches
//!   the CPU. Without compute the demo degrades to the CPU reference path —
//!   [`rusty::render::anim::skin`] into a dynamic mesh with the model baked
//!   into the vertices, drawn at identity — so the banner behaviour (and
//!   the walk/animation examples, which stay on the CPU skinning reference
//!   path) is unchanged wherever `GpuSkin` cannot run. The evidence line
//!   prints which path ran as `skinning=gpu|cpu`.
//! - [`rusty::physics`] settles the crates and spheres in rapier and drives the
//!   kinematic platform, so the physics boundary runs every frame.
//! - [`rusty::render::raytrace`] builds one BLAS per distinct mesh and one TLAS
//!   of instances; the pool's reflectivity is measured by reflecting the view
//!   direction off the water against that structure when
//!   [`rusty::engine::Capabilities::ray_traced`] holds, and against AABB ray
//!   casts otherwise, exactly as `examples/raytracing` does. The measured
//!   coverage drives the water's roughness, so the two paths give different water.
//! - [`rusty::render::post`] is the post stack: bright extract, separable bloom
//!   on the embers and the sun, a selectable tonemap (ACES, Reinhard or
//!   filmic), the depth-of-field gather blur and the FXAA edge-antialiasing
//!   resolve. The renderer's composite pass applies exposure, bloom, vignette
//!   and the tonemap the demo selects; the DoF and FXAA resolves run when the
//!   settings enable them (the demo focuses DoF on each preset's look-at
//!   target). SSAO, SSR and TAA ship as renderer passes behind their
//!   `PostSettings` knobs: the courtyard presets leave them off — the
//!   renderer's off-by-default knobs are their pixel baseline — and the
//!   landscape preset turns them on.
//! - [`rusty::render::overlay`] draws the diagnostic overlay: the cluster grid,
//!   the light radii and the camera frustum.
//! - [`rusty::render::profiler`] times the simulate, upload, render and overlay
//!   halves of the frame.
//!
//! # Headless evidence
//!
//! `--offscreen --frames N --screenshot PATH` renders N frames and writes the
//! BMP. `--preset wide|pool|colonnade|overlay|landscape` picks the fixed
//! camera (the overlay preset is the wide camera with the diagnostic overlay
//! drawn; landscape swaps in the terrain scene), and `--no-post` captures the
//! raw scene: unit exposure, no bloom, no vignette.
//! `--fps` runs the scripted first-person walk offscreen on the landscape
//! (240 frames by default) and prints its evidence line; it requires
//! `--offscreen` and implies the landscape preset.
//! `--quality low|medium|high|ultra` applies the renderer's quality preset
//! (scale, shadow size, bloom iterations, SSR steps, TAA/SSAO) *after* the
//! scene preset, so an explicit `--quality` wins over the preset's own post
//! knobs; the default applies nothing and frames stay on the renderer's
//! shipped defaults. The ESC menu's Quality page carries the same three
//! controls at runtime: the preset choice, the dynamic-resolution toggle and
//! the resolution-scale slider.
//! `--save-scene PATH` and `--load-scene PATH` round-trip the scene graph through
//! RON.
//! `--settings PATH` (windowed only) loads the settings from a RON file at
//! startup and saves them back after every ESC-menu change and on quit; a
//! missing or invalid file keeps the defaults with a note on stderr.
//! Offscreen runs ignore `--settings` entirely — no file I/O, evidence
//! unchanged.
//!
//! Once per simulated second, and again at the end, the demo prints the
//! capability line, the reflection and shadow paths, the particle alive counts,
//! the animated clip and blend factor, the physics body and collider counts, the
//! cluster count and how many survived culling, the single fitted shadow
//! map size, the frame count, the simulated seconds, the average and worst tick
//! milliseconds, and the profiler's average and peak per scope.
//!
//! # Android
//!
//! The same application builds as the `libmain` cdylib and enters through
//! `android_main` (winit's NativeActivity path; manifest in
//! `examples/demo/android/`): the engine's
//! `rusty::platform::run_android` builds the loop around the platform's
//! `AndroidApp` and runs the same [`App`] the desktop uses — window
//! creation, simulation and drawing unchanged, stdout to logcat. There is
//! no command line on a NativeActivity, so Android always starts with
//! [`Args::defaults`] (windowed, the default courtyard/`wide` preset):
//! that preset is the device proof for GPU skinning (the banners), GPU
//! particles (the embers) and the fitted shadow map, each reported in the
//! evidence line exactly as on desktop. Both entries are the engine's
//! (`rusty::platform::run_native` on desktop, `run_android` here); this
//! crate only exports the unmangled `android_main` symbol the manifest's
//! `lib_name` resolves to.

mod fps;
mod models;

use rusty::Engine;
use rusty::asset::texture::TexId;
use rusty::ecs::{Entity, Transform, World};
use rusty::input::{Button, InputState, Key};
use rusty::jobs::Scheduler;
use rusty::math::{Aabb, Mat4, Ray, Vec2, Vec3, Vec4};
use rusty::player::{PlayerConfig, PlayerController};
use rusty::render::anim::{AnimClip, Animator, GpuSkin, Keyframe, Skeleton, skin};
use rusty::render::cluster::{ClusterGrid, ClusterSettings};
use rusty::render::mesh::{GpuMesh, MeshBuilder, Vertex};
use rusty::render::meshlet::{self, MeshletData};
use rusty::render::overlay::{Overlay, OverlayCmds};
use rusty::render::particles::{GpuSim, ParticleSettings, ParticleSim};
use rusty::render::post::{PostSettings, Tonemap};
use rusty::render::profiler::{ProfileScope, Profiler};
use rusty::render::raytrace::{self, TlasData};
use rusty::render::renderer::{QualityPreset, Renderer, SplatLayerTextures, SplatSpec};
use rusty::render::sky::{self, SkySettings};
use rusty::render::text_layout::Align;
use rusty::render::{Camera, Draw, Material, PointLightGpu, SceneView};
use rusty::settings::{Control, SettingValue, Settings, load_settings, save_settings};
use rusty::terrain::{Heightfield, TerrainConfig};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;
use winit::window::{WindowAttributes, WindowId};

/// The fixed simulation step.
const STEP: f32 = 1.0 / 60.0;

/// The binary's name in its own log lines.
const NAME: &str = "demo";

// ---- scene layout ---------------------------------------------------------

/// Half extent of the concrete floor, so the courtyard is 4000 x 4000 ups.
const FLOOR_HALF: f32 = 2000.0;
/// Half extents of the wet patch in the middle of the courtyard.
const WET_HALF: Vec2 = Vec2::new(760.0, 560.0);
/// Half extents of the pool opening.
const POOL_HALF: Vec2 = Vec2::new(330.0, 230.0);
/// Height of the water surface above the floor.
const WATER_Z: f32 = 20.0;
/// X positions of the four columns in each colonnade row.
const COLUMN_X: [f32; 4] = [-660.0, -220.0, 220.0, 660.0];
/// Y of each colonnade row; the two rows sit at +-`COLUMN_ROW`.
const COLUMN_ROW: f32 = 430.0;
/// Triangles per meshlet cluster. Eight turns a 36-triangle column into five
/// clusters, which is enough granularity for the frustum cull to be visible.
const MESHLET_TRIANGLES: u32 = 8;
/// Height of the column capital's top, where the brazier bowl sits.
const COLUMN_TOP: f32 = 352.0;
/// Height of the ember emitters above the floor.
const EMBER_Z: f32 = 396.0;
// ---- particles ------------------------------------------------------------

/// Ring-buffer capacity of one ember emitter.
const EMBER_MAX: u32 = 320;
/// Capacity of the dust mote field.
const DUST_MAX: u32 = 600;
/// Motes released by one dust burst.
const DUST_BURST: u32 = 600;
/// Seconds between dust bursts, so the field has a dead window each cycle.
const DUST_PERIOD: f32 = 5.0;
/// Age buckets used to approximate colour-over-life on the raster path.
const PARTICLE_BUCKETS: usize = 3;

// ---- animation ------------------------------------------------------------

/// Seconds between banner clip switches; the Animator cross-fades over 0.25 s.
const CLIP_SWITCH_SECS: f32 = 2.5;
/// Bones in one banner's spine.
const BANNER_BONES: usize = 5;
/// Length of one banner bone, so the strip hangs 200 units below its mount.
const BANNER_BONE_LENGTH: f32 = 50.0;
/// Grid divisions of the banner strip across its width.
const BANNER_ACROSS: usize = 4;
/// Grid divisions of the banner strip down its length.
const BANNER_DOWN: usize = 8;

// ---- physics --------------------------------------------------------------

/// Half extent of a settling crate.
const CRATE_HALF: f32 = 26.0;
/// Radius of a settling sphere.
const SPHERE_RADIUS: f32 = 22.0;
/// Half extents of the kinematic platform.
const PLATFORM_HALF: Vec3 = Vec3::new(120.0, 120.0, 12.0);
/// Drop heights, so every prop is visibly falling when the run starts.
const CRATE_DROP: f32 = 150.0;
const SPHERE_DROP: f32 = 130.0;

// ---- landscape preset -------------------------------------------------------

/// Terrain extent: the heightfield spans `[-2000, 2000]²` ups.
const LAND_EXTENT: f32 = 2000.0;
/// Terrain amplitude: heights live in `[0, 300]` ups.
const LAND_AMPLITUDE: f32 = 300.0;
/// How far above the heightfield the windowed orbit eye stays (ups): the
/// terrain is single-sided, so an eye below it sees sky through the ground.
const EYE_CLEAR: f32 = 8.0;

/// Keep a camera eye above the terrain: `z` never drops below
/// `terrain_z + clear`; x/y pass through.
fn clamp_eye_above(eye: Vec3, terrain_z: f32, clear: f32) -> Vec3 {
    Vec3::new(eye.x, eye.y, eye.z.max(terrain_z + clear))
}

/// Clear the input edges once per windowed frame. The windowed path clones
/// `InputState` and reads `mouse_delta`/`pressed` directly, and nothing else
/// clears them (`Engine::frame`, the other caller of `end_frame`, is not on
/// this path) — without this the deltas accumulate frame over frame and the
/// camera spins on its own. Same clear walk's windowed loop performs.
fn consume_input_frame(engine: &mut Engine) {
    engine.input.state_mut().end_frame();
}
/// Splat uv scale: ~200 ups per layer tile across the 4000-up map, matching
/// the Sand layer's 192-up world tile.
const LAND_SPLAT_UV_SCALE: f32 = 20.0;
/// The vendored CC0 splat layers, in `[grass, rock, dirt, snow]` order: the
/// `assets/textures/` file stems — each contributes a `_diff_1k.jpg` albedo
/// and a `_nor_gl_1k.jpg` OpenGL normal (credits in that directory's
/// `CREDITS.md`).
const LAND_LAYER_FILES: [&str; 4] = ["leafy_grass", "aerial_rocks_01", "dirt", "snow_01"];
/// The lake's surface height: 0.15 of the amplitude, the shore band.
pub(crate) const LAND_WATER_Z: f32 = LAND_AMPLITUDE * 0.15;
/// Lake centre: the flatten basin *is* the lake — the flat plaza disk is what
/// the water fills (see `Demo::new_landscape` for why flatten is 1.0).
pub(crate) const LAND_LAKE: Vec2 = Vec2::ZERO;
/// Lake half extents: past the shoreline on every side, so the quad's edges
/// stay buried under terrain and no straight water edge shows.
pub(crate) const LAND_LAKE_HALF: Vec2 = Vec2::new(600.0, 600.0);
/// Scatter margin around the lake, so trunks never stand in the shore band.
pub(crate) const LAND_SHORE_MARGIN: f32 = 60.0;
/// Trees and rocks keep out of the plaza's flatten disk plus its fade margin.
pub(crate) const LAND_PLAZA_CLEAR: f32 = 680.0;
/// Scatter stays this far inside the terrain edge.
pub(crate) const LAND_SCATTER_LIMIT: f32 = 1900.0;

/// Command-line arguments.
#[derive(Debug, PartialEq, Eq)]
struct Args {
    offscreen: bool,
    frames: u32,
    width: u32,
    height: u32,
    screenshot: Option<String>,
    seed: u64,
    preset: Preset,
    no_post: bool,
    save_scene: Option<String>,
    load_scene: Option<String>,
    /// The quality preset to apply after the scene preset; `None` applies
    /// nothing (the renderer's shipped defaults stay).
    quality: Option<QualityPreset>,
    /// The offscreen scripted first-person run (`--fps`): the landscape
    /// preset walked by a scripted [`PlayerController`].
    fps: bool,
    /// The settings file (`--settings PATH`, windowed only): loaded at
    /// startup, saved on every menu change and on quit. Offscreen runs
    /// ignore it.
    settings: Option<String>,
    /// Whether `--frames` was given explicitly; `--fps` defaults its run to
    /// 240 frames when it was not.
    frames_given: bool,
}

/// The fixed offscreen cameras, the overlay variant of the wide one, and the
/// landscape showcase.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum Preset {
    #[default]
    Wide,
    Pool,
    Colonnade,
    Overlay,
    Landscape,
}

impl Preset {
    fn parse(name: &str) -> Self {
        match name {
            "wide" => Self::Wide,
            "pool" => Self::Pool,
            "colonnade" => Self::Colonnade,
            "overlay" => Self::Overlay,
            "landscape" => Self::Landscape,
            other => fail(&format!("unknown preset {other}")),
        }
    }

    /// The eye and the look-at target of this preset.
    const fn pose(self) -> (Vec3, Vec3) {
        match self {
            Self::Wide | Self::Overlay => (
                Vec3::new(1150.0, -1250.0, 620.0),
                Vec3::new(0.0, 60.0, 90.0),
            ),
            Self::Pool => (
                Vec3::new(60.0, -640.0, 120.0),
                Vec3::new(-40.0, 140.0, 60.0),
            ),
            Self::Colonnade => (
                Vec3::new(-760.0, -240.0, 260.0),
                Vec3::new(360.0, 140.0, 190.0),
            ),
            Self::Landscape => (
                // The photographic pose, staked by `landscape_composition_
                // pose_frames_the_world`: a low eye on the south-southeast
                // shore — 110 ups above the terrain (2.3x the player's 48-ups
                // eye) — looking WNW across the lake basin at the west tree
                // cluster. The target sits on the view ray 1500 ups out and
                // 500 below the eye (pitch -18.4°), putting the true horizon
                // at row 200 of 600 (upper third) and the DoF focus on the
                // cluster; the eye spot is the clearance scan's pick of the
                // scatter ring (nearest tree 401 ups, nearest bush 421), so
                // no instance shards the frame the way a point inside the
                // ring does.
                Vec3::new(317.0, -679.7, 291.0),
                Vec3::new(-606.0, 502.0, -209.0),
            ),
        }
    }
}

impl Args {
    /// The flagless shape: exactly what parsing no flags produces, and the
    /// Android run shape (a NativeActivity has no command line worth
    /// parsing) via `android_args`. The parser starts here, so the
    /// defaults have this one source.
    fn defaults() -> Self {
        Self {
            offscreen: false,
            frames: 200,
            width: 960,
            height: 600,
            screenshot: None,
            seed: 0,
            preset: Preset::Wide,
            no_post: false,
            save_scene: None,
            load_scene: None,
            quality: None,
            fps: false,
            settings: None,
            frames_given: false,
        }
    }

    fn parse() -> Self {
        Self::parse_from(std::env::args().skip(1))
    }

    /// Parse flag strings (program name already skipped); the pure core of
    /// [`Args::parse`], so tests can pin the flagless defaults without
    /// touching the process arguments.
    fn parse_from(mut it: impl Iterator<Item = String>) -> Self {
        let mut a = Self::defaults();
        while let Some(arg) = it.next() {
            let mut value = || {
                it.next()
                    .unwrap_or_else(|| fail(&format!("{arg} needs a value")))
            };
            match arg.as_str() {
                "--offscreen" => a.offscreen = true,
                "--frames" => {
                    a.frames = value().parse().unwrap_or_else(|_| fail("--frames N"));
                    a.frames_given = true;
                }
                "--width" => a.width = value().parse().unwrap_or_else(|_| fail("--width W")),
                "--height" => a.height = value().parse().unwrap_or_else(|_| fail("--height H")),
                "--screenshot" => a.screenshot = Some(value()),
                "--seed" => a.seed = value().parse().unwrap_or_else(|_| fail("--seed N")),
                "--preset" => a.preset = Preset::parse(&value()),
                "--no-post" => a.no_post = true,
                "--quality" => a.quality = Some(parse_quality(&value())),
                "--save-scene" => a.save_scene = Some(value()),
                "--load-scene" => a.load_scene = Some(value()),
                "--fps" => a.fps = true,
                "--settings" => a.settings = Some(value()),
                other => fail(&format!("unknown argument {other}")),
            }
        }
        if a.fps {
            // The scripted run needs the headless path, and the terrain is
            // the collider: the FPS mode is the landscape preset.
            if !a.offscreen {
                fail("--fps requires --offscreen");
            }
            if !a.frames_given {
                a.frames = 240;
            }
            a.preset = Preset::Landscape;
        }
        a
    }
}

pub(crate) fn fail(msg: &str) -> ! {
    eprintln!("{NAME}: {msg}");
    std::process::exit(2);
}

/// Parse a `--quality` value; an unknown name fails with exit 2, the same
/// convention as an unknown argument.
fn parse_quality(name: &str) -> QualityPreset {
    match name {
        "low" => QualityPreset::Low,
        "medium" => QualityPreset::Medium,
        "high" => QualityPreset::High,
        "ultra" => QualityPreset::Ultra,
        other => fail(&format!("unknown quality preset {other}")),
    }
}

fn ensure_parent(path: &str) {
    if let Some(parent) = std::path::Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
}

// ---- small math helpers ---------------------------------------------------

/// A unit quaternion for a rotation of `angle` about `axis`.
fn quat_axis(angle: f32, axis: Vec3) -> [f32; 4] {
    let half = angle * 0.5;
    let (s, c) = half.sin_cos();
    let a = axis.normalized();
    [a.x * s, a.y * s, a.z * s, c]
}

/// Hamilton product `a * b`, used to compose the banner's two-axis rotations.
fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[2].mul_add(-b[1], a[1].mul_add(b[2], a[0].mul_add(b[3], a[3] * b[0]))),
        a[2].mul_add(b[0], a[1].mul_add(b[3], a[0].mul_add(-b[2], a[3] * b[1]))),
        a[2].mul_add(b[3], a[1].mul_add(-b[0], a[0].mul_add(b[1], a[3] * b[2]))),
        a[2].mul_add(-b[2], a[1].mul_add(-b[1], a[0].mul_add(-b[0], a[3] * b[3]))),
    ]
}

/// A unit quaternion as a rotation matrix, matching the engine's column layout.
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
            2.0 * f32::mul_add(y, w, x * z),
            2.0 * f32::mul_add(x, -w, y * z),
            2.0f32.mul_add(-f32::mul_add(y, y, x * x), 1.0),
            0.0,
        ),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    )
}

/// The sun direction: the direction light *travels*, low over the courtyard so
/// the colonnade throws long shadows across the wet floor.
fn sun_direction() -> Vec3 {
    Vec3::new(0.42, 0.26, -0.87).normalized()
}

/// The twilight sky the whole scene is lit by.
fn twilight_sky() -> SkySettings {
    SkySettings {
        sun_dir: sun_direction() * -1.0,
        sun_intensity: 5.0,
        zenith: [0.03, 0.05, 0.14],
        horizon: [0.45, 0.26, 0.22],
        ground: [0.04, 0.04, 0.05],
        sun_size: 0.03,
        sun_softness: 0.45,
        cloud_coverage: 0.46,
        cloud_speed: 3.0,
        exposure: 0.9,
    }
}

/// The landscape preset's scene: everything the courtyard presets do not have.
/// `Demo` carries it as `Option`, built only for `--preset landscape`.
struct Landscape {
    /// The heightfield mesh: world-space vertices, drawn with identity model.
    terrain_mesh: u32,
    /// The splat material over the four terrain layers.
    terrain_mat: u32,
    /// The static lake quad.
    water_mesh: u32,
    water_mat: u32,
    /// The seeded open-source model placement.
    models: models::Placement,
    /// The heightfield the terrain mesh was built from, kept so the windowed
    /// orbit camera can stay above the ground (the terrain is single-sided:
    /// from below the eye sees sky through it).
    hf: Heightfield,
}

/// The landscape sun: the direction light *travels*, low from the north-east
/// so the lake is backlit and tree shadows fall toward the camera.
fn landscape_sun() -> Vec3 {
    Vec3::new(-0.52, -0.30, -0.80).normalized()
}

/// The landscape sky: a clear late-afternoon day, tuned so the IBL cubemaps
/// give the terrain and the water a bright sky to bounce.
fn landscape_sky() -> SkySettings {
    SkySettings {
        sun_dir: landscape_sun() * -1.0,
        sun_intensity: 6.5,
        zenith: [0.10, 0.24, 0.55],
        horizon: [0.60, 0.68, 0.80],
        ground: [0.15, 0.14, 0.13],
        sun_size: 0.022,
        sun_softness: 0.35,
        cloud_coverage: 0.38,
        cloud_speed: 2.0,
        exposure: 1.05,
    }
}

/// The lake: a horizontal quad at 0.15·amplitude, centred east of the spawn
/// plaza and clear of it, UVs tiled like the courtyard's water.
fn lake_builder() -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    let tile = TexId::Tile.world_tile();
    let uv = |x: f32, y: f32| [x / tile, y / tile];
    let (cx, cy) = (LAND_LAKE.x, LAND_LAKE.y);
    let (hx, hy) = (LAND_LAKE_HALF.x, LAND_LAKE_HALF.y);
    let z = LAND_WATER_Z;
    mb.quad(
        Vertex::new(
            Vec3::new(cx - hx, cy - hy, z),
            Vec3::Z,
            uv(cx - hx, cy - hy),
            Vec3::X,
        ),
        Vertex::new(
            Vec3::new(cx + hx, cy - hy, z),
            Vec3::Z,
            uv(cx + hx, cy - hy),
            Vec3::X,
        ),
        Vertex::new(
            Vec3::new(cx + hx, cy + hy, z),
            Vec3::Z,
            uv(cx + hx, cy + hy),
            Vec3::X,
        ),
        Vertex::new(
            Vec3::new(cx - hx, cy + hy, z),
            Vec3::Z,
            uv(cx - hx, cy + hy),
            Vec3::X,
        ),
    );
    mb
}

/// Load one vendored terrain texture (`assets/textures/<file>`, under the
/// runtime asset root — see [`models::asset_root`]) through the asset
/// server's file-texture seam and hand back its RGBA8 pixels for the
/// splat-layer upload. Exits 2 when the file is missing or undecodable — the
/// vendored set ships with the repo, like the model packs.
fn terrain_layer_pixels(engine: &mut Engine, file: &str) -> (Vec<u8>, u32, u32) {
    let path = models::asset_root().join("textures").join(file);
    let path_str = path
        .to_str()
        .unwrap_or_else(|| fail(&format!("{}: non-UTF-8 path", path.display())));
    let handle = engine
        .assets
        .load_file_image(path_str)
        .unwrap_or_else(|e| fail(&e));
    let data = engine
        .assets
        .texture(handle)
        .unwrap_or_else(|| fail(&format!("{} did not resolve", path.display())))
        .clone();
    (data.rgba, data.width, data.height)
}

impl Demo {
    /// Build the landscape preset's scene: the heightfield terrain with its
    /// splat material, the static lake, the seeded scatter, the day sky with
    /// IBL, and the full post chain. The courtyard fields stay empty — every
    /// consumer branches on `landscape`.
    fn new_landscape(engine: &mut Engine, args: &Args) -> Self {
        let device = engine.gpu.device.clone();
        let sky = landscape_sky();
        engine.renderer.set_sky_settings(sky);
        engine.renderer.ibl_enabled = true;

        // ---- terrain ------------------------------------------------------
        // flatten 1.0, not the 0.15 the card asked for: the engine's flatten
        // scales heights by (1 − flatten), so 0.15 flattens the plaza by 15%
        // and leaves the whole map above the water plane — no lake. 1.0 makes
        // the plaza a flat disk at sea level, which is the basin the lake
        // fills; the scatter exclusions cover the plaza and the lake alike.
        let hf = Heightfield::new(TerrainConfig {
            seed: args.seed,
            extent: LAND_EXTENT,
            grid: 257,
            amplitude: LAND_AMPLITUDE,
            octaves: 6,
            ridge_weight: 0.6,
            flatten: 1.0,
        });
        let terrain_mesh = engine
            .renderer
            .add_mesh(GpuMesh::new(&device, &hf.build_mesh()));
        // The four splat layers sample the vendored CC0 PBR set through the
        // per-layer override seam; the neutral tints let the textures' own
        // colours through (the procedural tints were colour stand-ins for
        // TexIds that have no grass or snow variant).
        let mut albedo_px: Vec<(Vec<u8>, u32, u32)> = Vec::with_capacity(4);
        let mut normal_px: Vec<(Vec<u8>, u32, u32)> = Vec::with_capacity(4);
        for slug in LAND_LAYER_FILES {
            albedo_px.push(terrain_layer_pixels(engine, &format!("{slug}_diff_1k.jpg")));
            normal_px.push(terrain_layer_pixels(
                engine,
                &format!("{slug}_nor_gl_1k.jpg"),
            ));
        }
        let layers = SplatLayerTextures {
            albedo: core::array::from_fn(|i| {
                Some((albedo_px[i].0.as_slice(), albedo_px[i].1, albedo_px[i].2))
            }),
            normal: core::array::from_fn(|i| {
                Some((normal_px[i].0.as_slice(), normal_px[i].1, normal_px[i].2))
            }),
        };
        let terrain_mat = engine.renderer.add_splat_material_layers(
            Material::new(TexId::Sand).splat(SplatSpec {
                tints: [[1.0, 1.0, 1.0, 1.0]; 4],
                ..SplatSpec::terrain(LAND_SPLAT_UV_SCALE)
            }),
            &hf.splat_rgba(),
            hf.config().grid as u32,
            layers,
        );

        // ---- water --------------------------------------------------------
        // A static mirror quad, not walk's animated sine grid: SSR needs a
        // stable reflector, and the showcase reads as a still. Dark-blue Tile
        // at rough 0.05 / metal 1.0 — the courtyard pool's recipe.
        let water_mesh = engine
            .renderer
            .add_mesh(GpuMesh::new(&device, &lake_builder()));
        let water_mat = engine.renderer.add_material(
            Material::new(TexId::Tile)
                .tinted([0.06, 0.10, 0.18, 1.0])
                .rough(0.05)
                .metal(1.0),
        );

        // ---- models -------------------------------------------------------
        // The open-source packs' named nodes on the same seeded scatter; the
        // module owns the selection tables, the materials and the bake.
        let landscape_models = models::build(engine, &hf, args.seed);
        spawn_node(engine, "terrain", Vec3::ZERO);
        spawn_node(
            engine,
            "water",
            Vec3::new(LAND_LAKE.x, LAND_LAKE.y, LAND_WATER_Z),
        );
        spawn_node(engine, "vegetation", Vec3::ZERO);

        // ---- lights and culling structures ---------------------------------
        // Sun and IBL only: no point lights, so the clustered path stays off
        // (the scene is far under MAX_LIGHTS). The grid exists so
        // the windowed overlay's diagnostics still draw.
        let lights = Vec::new();
        let grid = ClusterGrid::new(ClusterSettings::default(), engine.width, engine.height);

        // ---- post ---------------------------------------------------------
        let mut post = PostSettings {
            exposure: 1.05,
            bloom_threshold: 0.72,
            bloom_intensity: 0.45,
            bloom_iterations: 3,
            taa_enabled: true,
            taa_jitter: 1.0,
            ssao_enabled: true,
            ssao_radius: 18.0,
            ssao_intensity: 1.0,
            ssr_enabled: true,
            ssr_steps: 32,
            ssr_intensity: 1.0,
            fxaa_enabled: true,
            dof_enabled: true,
            dof_focus: 0.0,
            dof_aperture: 0.6,
            vignette: 0.35,
            desaturate: 0.0,
            tonemap: Tonemap::ACES,
        };
        if args.no_post {
            post = PostSettings {
                exposure: 1.0,
                bloom_intensity: 0.0,
                bloom_iterations: 0,
                taa_enabled: false,
                ssao_enabled: false,
                fxaa_enabled: false,
                dof_enabled: false,
                vignette: 0.0,
                ..PostSettings::default()
            };
        }
        if post.dof_enabled {
            let (eye, target) = args.preset.pose();
            post.dof_focus = eye.dist(target);
            post.dof_aperture = 0.003;
        }
        engine.renderer.exposure = post.exposure;
        engine.renderer.bloom_threshold = post.bloom_threshold;
        engine.renderer.bloom_intensity = post.bloom_intensity;
        engine.renderer.bloom_iterations = post.bloom_iterations;
        engine.renderer.tonemap_mode = post.tonemap.mode();
        engine.renderer.fxaa_enabled = post.fxaa_enabled;
        engine.renderer.dof_enabled = post.dof_enabled;
        engine.renderer.dof_focus = post.dof_focus;
        engine.renderer.dof_aperture = post.dof_aperture;
        engine.renderer.vignette = post.vignette;
        engine.renderer.desaturate = post.desaturate;
        // The landscape-only knobs. The courtyard presets never set these, so
        // their frames stay on the renderer's off-by-default baseline.
        engine.renderer.ssao_enabled = post.ssao_enabled;
        engine.renderer.ssao_radius = post.ssao_radius;
        engine.renderer.ssao_intensity = post.ssao_intensity;
        engine.renderer.ssr_enabled = post.ssr_enabled;
        engine.renderer.ssr_steps = post.ssr_steps;
        engine.renderer.ssr_intensity = post.ssr_intensity;
        engine.renderer.taa_enabled = post.taa_enabled;
        engine.renderer.taa_jitter = post.taa_jitter;

        Self {
            // The courtyard fields are unused on this path; u32::MAX marks
            // "no handle", so a stray index would panic loudly, never alias a
            // live mesh or material.
            floor_mesh: u32::MAX,
            floor_mat: u32::MAX,
            wet_mesh: u32::MAX,
            wet_mat: u32::MAX,
            pool_bed_mesh: u32::MAX,
            pool_bed_mat: u32::MAX,
            water_mesh: u32::MAX,
            water_mat: u32::MAX,
            coping_mesh: u32::MAX,
            coping_mat: u32::MAX,
            brazier_mesh: u32::MAX,
            brazier_mat: u32::MAX,
            columns: Vec::new(),
            column_mat: u32::MAX,
            banners: Vec::new(),
            banner_mat: u32::MAX,
            skin_path: "cpu",
            skeleton: Skeleton::new(),
            animator: Animator::new(),
            clip_epoch: 0.0,
            clip_name: String::new(),
            sims: Vec::new(),
            dust_index: 0,
            gpu_sims: Vec::new(),
            pending_gpu_dt: 0.0,
            ember_meshes: Vec::new(),
            ember_mat: u32::MAX,
            particle_path: "cpu",
            particle_meshes: Vec::new(),
            particle_mats: Vec::new(),
            particle_verts: Vec::new(),
            last_alive: 0,
            last_embers: 0,
            embers_epoch: 0,
            last_dust: 0,
            dust_epoch: 0,
            props: Vec::new(),
            platform: None,
            platform_phase: 0.0,
            settled: Vec::new(),
            prop_aabbs: Vec::new(),
            body_count: 0,
            collider_count: 0,
            lights,
            grid,
            light_pairs: 0,
            light_clusters: 0,
            visible_clusters: 0,
            meshlet_count: 0,
            tlas: TlasData {
                instances: Vec::new(),
                bounds: Aabb::new(Vec3::ZERO, Vec3::ZERO),
                blas: Vec::new(),
            },
            reflection_path: String::from("none"),
            reflection_hits: 0,
            reflection_samples: 0,
            sky,
            post,
            no_post: args.no_post,
            sim_time: 0.0,
            frame: 0,
            profiler: Profiler::new(),
            landscape: Some(Landscape {
                terrain_mesh,
                terrain_mat,
                water_mesh,
                water_mat,
                models: landscape_models,
                hf,
            }),
        }
    }
}

// ---- scene pieces ---------------------------------------------------------

/// One colonnade column: its clustered meshlets and the dynamic mesh the
/// surviving clusters are uploaded into each frame.
struct Column {
    /// World position on the floor.
    pos: Vec3,
    /// The clustered geometry, in world space.
    data: MeshletData,
    /// Dynamic mesh holding this frame's surviving clusters.
    mesh: u32,
    /// Scratch vertex and index buffers, reused every frame.
    scratch_verts: Vec<Vertex>,
    scratch_indices: Vec<u32>,
    /// Clusters that survived the frustum cull this frame.
    visible: usize,
}

/// One skinned banner.
struct Banner {
    /// World transform of the strip's mount point.
    model: Mat4,
    /// Local-space bind-pose vertices and skin weights. `base` is also the
    /// GPU path's rest pose (uploaded once via `GpuSkin::set_rest`); no
    /// separate rest copy is kept.
    base: Vec<Vertex>,
    weights: Vec<[u32; 4]>,
    weight_values: Vec<[f32; 4]>,
    indices: Vec<u32>,
    /// Dynamic mesh the posed strip is uploaded into (CPU fallback path;
    /// created unconditionally, only uploaded to on that path).
    mesh: u32,
    /// GPU skin pass over `base`/`weights`, present only when the device
    /// reported compute at build time.
    skin: Option<GpuSkin>,
    /// Mesh registered from the GPU skin output (`add_skinned_mesh`);
    /// present exactly when `skin` is.
    gpu_mesh: Option<u32>,
    /// Composed per-bone world matrices, in the strip's local space.
    posed: Vec<Mat4>,
    /// Skinned output.
    skinned_pos: Vec<[f32; 3]>,
    skinned_nrm: Vec<[f32; 3]>,
}

impl Banner {
    /// The `(mesh, model)` this banner draws with: the GPU path draws the
    /// registered skinned mesh at `model` over the local rest vertices; the
    /// CPU path draws the dynamic mesh at identity because its vertices
    /// already carry the baked model.
    fn draw_mesh(&self) -> (u32, Mat4) {
        match self.gpu_mesh {
            Some(mesh) => (mesh, self.model),
            None => (self.mesh, Mat4::IDENTITY),
        }
    }
}

/// The posed-geometry bounds a skinned banner mesh is registered with: the
/// local rest AABB inflated on every side by 30% of that axis's extent plus
/// 10% of the strip's longest extent (200 ups, so 20 ups) plus a 4-ups pad.
/// The longest-extent term matters because the strip is flat at rest (zero
/// Y extent) yet bends in Y as the bones rotate about X — a purely per-axis
/// percentage would leave Y essentially uncovered. The bounds are local:
/// the shadow fit and the cull scratch transform them by `Draw.model`,
/// which carries the mount transform on the GPU path. Registering real
/// bounds also admits the banners (whose CPU dynamic meshes carry empty
/// bounds) into the shadow fit, so the fitted ortho box — and with it the
/// shadow texel grid — follows the banners' mounts; that is the intended
/// fit, and the only pixel delta of the GPU path (see CHANGELOG).
fn banner_bounds(rest: &Aabb) -> Aabb {
    let size = rest.max - rest.min;
    let longest = size.x.max(size.y).max(size.z);
    let margin = Vec3::new(
        size.x * 0.30 + longest * 0.10 + 4.0,
        size.y * 0.30 + longest * 0.10 + 4.0,
        size.z * 0.30 + longest * 0.10 + 4.0,
    );
    Aabb::new(rest.min - margin, rest.max + margin)
}

/// The shape of a rapier prop.
#[derive(Clone, Copy, Debug, PartialEq)]
enum PropShape {
    Crate,
    Sphere,
    Platform,
}

/// One rapier-driven prop: a crate, a sphere or the kinematic platform.
struct Prop {
    /// The ECS entity carrying the Transform rapier writes back.
    entity: Entity,
    /// The engine physics handle.
    handle: usize,
    mesh: u32,
    material: u32,
    /// Local-space vertices and indices, re-transformed every frame.
    base: Vec<Vertex>,
    indices: Vec<u32>,
    /// True for the kinematic platform, which the demo drives by hand.
    kinematic: bool,
    /// Where the prop was dropped, used as the fallback pose and for the AABB.
    rest: Vec3,
    /// Where the kinematic platform is this frame.
    motion: Vec3,
    /// Half extents of the prop's bounding box, for the AABB reflection fallback.
    half: Vec3,
}

/// Everything the demo simulates and draws.
struct Demo {
    // Static geometry.
    floor_mesh: u32,
    floor_mat: u32,
    wet_mesh: u32,
    wet_mat: u32,
    pool_bed_mesh: u32,
    pool_bed_mat: u32,
    water_mesh: u32,
    water_mat: u32,
    coping_mesh: u32,
    coping_mat: u32,
    brazier_mesh: u32,
    brazier_mat: u32,
    // Columns and banners.
    columns: Vec<Column>,
    column_mat: u32,
    banners: Vec<Banner>,
    banner_mat: u32,
    /// Which banner skinning path this `Demo` took, decided once in
    /// `new` from `engine.caps.compute`: `"gpu"` when both banners carry a
    /// `GpuSkin`, `"cpu"` for the dynamic-mesh fallback. Printed as
    /// `skinning=` in the evidence. The landscape preset has no banners
    /// and records `"cpu"`.
    skin_path: &'static str,
    /// The rest skeleton both banners are skinned to; its parent chain is what
    /// composes the posed bone matrices.
    skeleton: Skeleton,
    animator: Animator,
    clip_epoch: f32,
    clip_name: String,
    // Particles.
    /// CPU particle sims expanded into the age-bucket meshes every frame:
    /// the dust field always, plus every ember column on the CPU fallback
    /// path. On the GPU path this holds only the dust sim (at index 0).
    sims: Vec<ParticleSim>,
    /// Index of the dust system in `sims`; every earlier entry is an ember
    /// (CPU fallback only — on the GPU path the embers are `gpu_sims` and
    /// the dust sits at index 0).
    dust_index: usize,
    /// GPU ember sims, one per column, present only when the adapter
    /// reported compute (the emission RNG is xorshift32 — PRNG-32 — so no
    /// `SHADER_INT64` is needed; empty on the CPU fallback and in the
    /// landscape preset). `simulate` accumulates `pending_gpu_dt`; the
    /// steps and quad expansions are encoded together into ONE command
    /// buffer + submit per frame in `upload_particles` (eight submits per
    /// frame was the recorded likely cause of the Android test device reading: ~37 ms/frame
    /// with GPU embers vs ~16 ms with CPU embers), drawn through
    /// `ember_meshes`.
    gpu_sims: Vec<GpuSim>,
    /// Simulated seconds accumulated in `simulate` and consumed by the next
    /// `upload_particles` for the GPU ember sims. Zero while paused (no
    /// `simulate` ran), so a redraw without a step expands without stepping.
    pending_gpu_dt: f32,
    /// Meshes registered from each GPU sim's quad buffer
    /// (`Renderer::add_gpu_mesh`); parallel to `gpu_sims`, empty exactly
    /// when `gpu_sims` is.
    ember_meshes: Vec<u32>,
    /// The shared GPU-ember material (Sand, un-tinted — the expansion's
    /// per-particle vertex colour carries the fire ramp); `u32::MAX` when
    /// there are no GPU embers to draw with it.
    ember_mat: u32,
    /// Which particle path this `Demo` took, decided once in `new` from
    /// `engine.caps.compute` via `particle_path_name`: `"gpu"` when the
    /// embers run on `GpuSim`, `"cpu"` for the all-CPU bucket path. Printed
    /// as `particles=` in the evidence. The landscape preset has no
    /// particles and records `"cpu"`.
    particle_path: &'static str,
    particle_meshes: Vec<u32>,
    particle_mats: Vec<u32>,
    particle_verts: Vec<Vec<Vertex>>,
    /// Total alive as of the last `upload_particles` (embers + dust on the
    /// CPU path; on the GPU path the dust count plus the cached ember
    /// count, since reading the GPU back every frame is the thing the
    /// cached count exists to avoid).
    last_alive: usize,
    /// GPU ember alive count as last read back — refreshed once per
    /// simulated second in `simulate` (the evidence cadence) and by
    /// `embers_alive` when evidence is printed, never per frame.
    /// Unused on the CPU path (the count is computed live there).
    last_embers: usize,
    /// Whole simulated seconds elapsed for the `last_embers` refresh.
    embers_epoch: u32,
    last_dust: usize,
    dust_epoch: u32,
    // Physics.
    props: Vec<Prop>,
    /// The kinematic platform; `None` for the landscape preset.
    platform: Option<Prop>,
    platform_phase: f32,
    settled: Vec<f32>,
    prop_aabbs: Vec<Aabb>,
    body_count: usize,
    collider_count: usize,
    // Lights and culling.
    lights: Vec<PointLightGpu>,
    grid: ClusterGrid,
    light_pairs: usize,
    light_clusters: usize,
    visible_clusters: usize,
    /// Meshlets across every column, before culling.
    meshlet_count: usize,
    // Ray tracing.
    tlas: TlasData,
    reflection_path: String,
    reflection_hits: usize,
    reflection_samples: usize,
    // Sky and post.
    sky: SkySettings,
    post: PostSettings,
    no_post: bool,
    // Timing and evidence.
    sim_time: f32,
    frame: u64,
    profiler: Profiler,
    /// The landscape preset's scene; `None` for the courtyard presets, whose
    /// fields above are the live state.
    landscape: Option<Landscape>,
}

/// Author one column at `(cx, cy)`: a plinth, a shaft and a capital.
fn column_builder(cx: f32, cy: f32) -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    let tile = TexId::MetalPlate.world_tile();
    let add = |mb: &mut MeshBuilder, center: Vec3, half: Vec3| {
        let before = mb.vertices.len();
        mb.box_at(center, half);
        for v in &mut mb.vertices[before..] {
            let p = Vec3::new(v.pos[0], v.pos[1], v.pos[2]);
            v.uv = [p.x / tile, (p.y + p.z) / tile];
        }
    };
    add(
        &mut mb,
        Vec3::new(cx, cy, 16.0),
        Vec3::new(56.0, 56.0, 16.0),
    );
    add(&mut mb, Vec3::new(cx, cy, 60.0), Vec3::new(44.0, 44.0, 8.0));
    add(
        &mut mb,
        Vec3::new(cx, cy, 180.0),
        Vec3::new(34.0, 34.0, 112.0),
    );
    add(
        &mut mb,
        Vec3::new(cx, cy, 300.0),
        Vec3::new(40.0, 40.0, 8.0),
    );
    add(
        &mut mb,
        Vec3::new(cx, cy, 340.0),
        Vec3::new(52.0, 52.0, 12.0),
    );
    mb
}

/// Author the banner strip in local space: it hangs from the origin down to
/// `-200` on Z, 130 units wide, with a front and a back face so it reads from
/// both sides under the back-face-culled scene pipeline.
fn banner_builder() -> (MeshBuilder, Vec<[u32; 4]>, Vec<[f32; 4]>) {
    let width = 130.0;
    let length = BANNER_BONE_LENGTH * (BANNER_BONES as f32 - 1.0);
    let mut mb = MeshBuilder::new();
    let mut weights = Vec::new();
    let mut weight_values = Vec::new();
    let tile = TexId::Wood.world_tile();

    for side in [1.0f32, -1.0] {
        let normal = Vec3::Y * side;
        for iy in 0..BANNER_DOWN {
            for ix in 0..BANNER_ACROSS {
                let corner = |dx: usize, dy: usize| {
                    let x = (dx as f32 / BANNER_ACROSS as f32 - 0.5) * width;
                    let z = -(dy as f32 / BANNER_DOWN as f32) * length;
                    Vec3::new(x, 0.0, z)
                };
                let (a, b, c, d) = (
                    corner(ix, iy),
                    corner(ix + 1, iy),
                    corner(ix + 1, iy + 1),
                    corner(ix, iy + 1),
                );
                let triangles = if side > 0.0 {
                    [(a, b, c), (a, c, d)]
                } else {
                    [(a, c, b), (a, d, c)]
                };
                for (p, q, r) in triangles {
                    for v in [p, q, r] {
                        // The bone weight follows the height down the strip, so
                        // the sway bends the cloth instead of shearing it.
                        let t = (-v.z / length).clamp(0.0, 1.0);
                        let scaled = t * (BANNER_BONES as f32 - 1.0);
                        let low = scaled.floor() as usize;
                        let high = (low + 1).min(BANNER_BONES - 1);
                        let blend = scaled - low as f32;
                        let mut idx = [0u32; 4];
                        let mut val = [0.0f32; 4];
                        idx[0] = low as u32;
                        val[0] = 1.0 - blend;
                        idx[1] = high as u32;
                        val[1] = blend;
                        let uv = [v.x / tile + 0.5, -v.z / tile];
                        mb.triangle(
                            Vertex::new(v, normal, uv, Vec3::X),
                            Vertex::new(v, normal, uv, Vec3::X),
                            Vertex::new(v, normal, uv, Vec3::X),
                        );
                        weights.push(idx);
                        weight_values.push(val);
                    }
                }
            }
        }
    }
    (mb, weights, weight_values)
}

/// Author the idle sway clip: a slow, phase-shifted bend down the strip.
fn idle_clip() -> AnimClip {
    let mut clip = AnimClip::new("idle", 4.0);
    for bone in 0..BANNER_BONES {
        let amplitude = (bone as f32).mul_add(2.5, 3.0).to_radians();
        let phase = bone as f32 * 0.6;
        let keyframes = (0..=4u32)
            .map(|k| {
                let t = k as f32;
                let angle = amplitude * ((t - phase) / 4.0 * std::f32::consts::TAU).sin();
                Keyframe {
                    time: t,
                    translation: Vec3::ZERO,
                    rotation: quat_axis(angle, Vec3::X),
                    scale: Vec3::ONE,
                }
            })
            .collect();
        clip.add_track(bone, keyframes);
    }
    clip
}

/// Author the gust clip: a much stronger bend with a twist, over half the
/// duration so the cross-fade reads as a change of weather.
fn gust_clip() -> AnimClip {
    let mut clip = AnimClip::new("gust", 2.0);
    for bone in 0..BANNER_BONES {
        let amplitude = (bone as f32).mul_add(6.0, 9.0).to_radians();
        let phase = bone as f32 * 0.22;
        let keyframes = (0..=4u32)
            .map(|k| {
                let t = k as f32;
                let wave = (t - phase) / 2.0 * std::f32::consts::TAU;
                let rotation = quat_mul(
                    quat_axis(amplitude * wave.sin(), Vec3::X),
                    quat_axis(amplitude * 0.4 * wave.cos(), Vec3::Z),
                );
                Keyframe {
                    time: t,
                    translation: Vec3::ZERO,
                    rotation,
                    scale: Vec3::ONE,
                }
            })
            .collect();
        clip.add_track(bone, keyframes);
    }
    clip
}

/// The banner's rest skeleton: a straight chain hanging down from the mount.
fn banner_skeleton() -> Skeleton {
    let mut sk = Skeleton::new();
    for bone in 0..BANNER_BONES {
        let parent = if bone == 0 { -1 } else { bone as i32 - 1 };
        let local = if bone == 0 {
            Mat4::IDENTITY
        } else {
            Mat4::translation(Vec3::Z * -BANNER_BONE_LENGTH)
        };
        sk.add_bone(&format!("banner_{bone}"), parent, local);
    }
    sk
}

/// Ember settings for one brazier.
fn ember_settings() -> ParticleSettings {
    ParticleSettings {
        max_particles: EMBER_MAX,
        emit_rate: 70.0,
        lifetime: 2.4,
        speed: 78.0,
        spread: 0.16,
        gravity: Vec3::Z * -18.0,
        drag: 0.55,
        size_start: 16.0,
        size_end: 1.0,
        color_start: [1.0, 0.86, 0.48, 1.0],
        color_end: [0.95, 0.24, 0.06, 0.0],
        additive: true,
    }
}

/// The evidence name for a particle-path decision taken from the
/// adapter's compute capability: `"gpu"` when compute holds (the emission
/// RNG is xorshift32 — PRNG-32 — so no shader needs `SHADER_INT64`),
/// `"cpu"` for the CPU bucket fallback otherwise.
fn particle_path_name(compute: bool) -> &'static str {
    if compute { "gpu" } else { "cpu" }
}

/// The bounds a GPU ember mesh is registered with: a cube around the
/// emitter covering every point any particle (or quad corner) can reach
/// over its life under `ember_settings`. The travel term is the
/// no-drag upper bound — `speed × lifetime` of travel at the birth
/// speed (drag only shrinks displacements, so ignoring it is
/// conservative) plus `½|gravity|·lifetime²` for the displacement the
/// downward acceleration can add — and the pad adds `size_start` so a
/// quad corner (at most `size_start/2` along each of right/up) stays
/// inside too. For the shipped settings that evaluates to
/// 78 × 2.4 + ½·18·2.4² + 16 ≈ 255 ups on every side: far beyond the
/// true max rise (≈70 ups with drag at 0.55) and lateral drift
/// (≈23 ups), so the frustum cull never hides a live plume. The
/// bounds are generous by construction and are re-derived from the
/// settings here, so a settings change moves the box with it (the
/// unit test pins the derivation).
fn ember_bounds(origin: Vec3) -> Aabb {
    let s = ember_settings();
    let travel = s.speed * s.lifetime + 0.5 * s.gravity.length() * s.lifetime * s.lifetime;
    let pad = travel + s.size_start;
    let extent = Vec3::new(pad, pad, pad);
    Aabb::new(origin - extent, origin + extent)
}

/// Dust mote settings: a slow drift through the light shafts.
fn dust_settings() -> ParticleSettings {
    ParticleSettings {
        max_particles: DUST_MAX,
        emit_rate: 0.0,
        lifetime: 2.5,
        speed: 9.0,
        spread: 0.9,
        gravity: Vec3::Z * -1.5,
        drag: 0.2,
        size_start: 4.0,
        size_end: 1.2,
        color_start: [0.85, 0.80, 0.70, 0.55],
        color_end: [0.55, 0.50, 0.45, 0.0],
        additive: true,
    }
}

impl Demo {
    /// Build the whole courtyard.
    fn new(engine: &mut Engine, args: &Args) -> Self {
        if args.preset == Preset::Landscape {
            return Self::new_landscape(engine, args);
        }
        let device = engine.gpu.device.clone();
        let sky = twilight_sky();

        // ---- static geometry -------------------------------------------
        let floor_mesh = engine
            .renderer
            .add_mesh(GpuMesh::new(&device, &floor_builder()));
        let floor_mat = engine.renderer.add_material(
            Material::new(TexId::ConcreteFloor)
                .tinted([1.15, 1.16, 1.22, 1.0])
                .rough(0.88),
        );
        let wet_mesh = engine
            .renderer
            .add_mesh(GpuMesh::new(&device, &wet_builder()));
        let wet_mat = engine.renderer.add_material(
            Material::new(TexId::ConcreteFloor)
                .tinted([0.55, 0.60, 0.78, 1.0])
                .rough(0.08)
                .metal(0.35),
        );
        let pool_bed_mesh = engine
            .renderer
            .add_mesh(GpuMesh::new(&device, &pool_bed_builder()));
        let pool_bed_mat = engine.renderer.add_material(
            Material::new(TexId::Tile)
                .tinted([0.06, 0.07, 0.10, 1.0])
                .rough(0.55),
        );
        let water_mesh = engine
            .renderer
            .add_mesh(GpuMesh::new(&device, &water_builder()));
        let water_mat = engine.renderer.add_material(
            Material::new(TexId::Tile)
                .tinted([0.10, 0.15, 0.24, 1.0])
                .rough(0.05)
                .metal(1.0),
        );
        let coping_mesh = engine
            .renderer
            .add_mesh(GpuMesh::new(&device, &coping_builder()));
        let coping_mat = engine.renderer.add_material(
            Material::new(TexId::MetalPlate)
                .tinted([0.22, 0.22, 0.26, 1.0])
                .rough(0.25)
                .metal(0.9),
        );
        let brazier_mesh = engine
            .renderer
            .add_mesh(GpuMesh::new(&device, &brazier_builder()));
        let brazier_mat = engine.renderer.add_material(
            Material::new(TexId::Rust)
                .tinted([1.10, 0.62, 0.30, 1.0])
                .rough(0.45)
                .metal(0.7)
                .glow(1.6),
        );

        // ---- columns, clustered and culled ------------------------------
        let column_mat = engine.renderer.add_material(
            Material::new(TexId::MetalPlate)
                .tinted([0.78, 0.80, 0.86, 1.0])
                .rough(0.5)
                .metal(0.0),
        );
        let mut columns = Vec::new();
        for (row, cy) in [-COLUMN_ROW, COLUMN_ROW].into_iter().enumerate() {
            for (i, &cx) in COLUMN_X.iter().enumerate() {
                let mb = column_builder(cx, cy);
                let data = meshlet::cluster(&mb, MESHLET_TRIANGLES);
                // The column is redrawn from the surviving clusters every frame,
                // so its buffers are dynamic and sized for the whole mesh.
                let mesh = engine.renderer.add_mesh(GpuMesh::dynamic(
                    &device,
                    data.vertex_buffer.len() as u64,
                    data.index_buffer.len() as u64,
                ));
                let index = row * COLUMN_X.len() + i;
                spawn_node(engine, &format!("column_{index}"), Vec3::new(cx, cy, 0.0));
                columns.push(Column {
                    pos: Vec3::new(cx, cy, 0.0),
                    data,
                    mesh,
                    scratch_verts: Vec::new(),
                    scratch_indices: Vec::new(),
                    visible: 0,
                });
            }
        }

        // ---- banners ----------------------------------------------------
        let banner_mat = engine.renderer.add_material(
            Material::new(TexId::Wood)
                .tinted([0.70, 0.30, 0.18, 1.0])
                .rough(0.70)
                .glow(0.35),
        );
        let (banner_mb, weights, weight_values) = banner_builder();
        let mut animator = Animator::new();
        let idle = animator.add_clip(idle_clip());
        animator.add_clip(gust_clip());
        animator.play(idle);
        let mounts = [
            (-220.0f32, -COLUMN_ROW - 42.0, 0.0f32),
            (220.0, COLUMN_ROW + 42.0, std::f32::consts::PI),
        ];
        // One skinning decision for the whole demo, taken here from the
        // adapter's compute capability: both banners go GPU or both stay
        // CPU. `skin_path` carries the choice into the evidence line.
        let use_gpu_skin = engine.caps.compute;
        let mut banners = Vec::new();
        for (i, &(cx, cy, yaw)) in mounts.iter().enumerate() {
            let model =
                Mat4::translation(Vec3::new(cx, cy, COLUMN_TOP - 12.0)) * Mat4::rotation_z(yaw);
            // The CPU fallback mesh is created unconditionally; on the GPU
            // path it simply never gets an upload (see `upload_banners`).
            let mesh = engine.renderer.add_mesh(GpuMesh::dynamic(
                &device,
                u64::from(banner_mb.vertex_count()),
                u64::from(banner_mb.index_count()),
            ));
            // GPU path: rest pose is the local bind pose (`base`, model NOT
            // baked — `Draw.model` applies it), weights upload once, and
            // the compute output registers as a normal skinned mesh. The
            // first `upload_banners` re-poses it before the first draw;
            // the identity bones + initial `skin()` below just keep the
            // buffer valid if a draw ever preceded an upload.
            let (skin, gpu_mesh) = if use_gpu_skin {
                let rest = banner_mb.vertices.clone();
                let mut skin = GpuSkin::new(
                    &device,
                    &engine.gpu.queue,
                    &engine.caps,
                    rest.len() as u32,
                    BANNER_BONES as u32,
                );
                skin.set_rest(&rest);
                skin.set_weights(&weights, &weight_values);
                skin.set_bones(&[Mat4::IDENTITY; BANNER_BONES]);
                let gpu_mesh = engine.renderer.add_skinned_mesh(
                    &banner_mb.indices,
                    &skin,
                    banner_bounds(&banner_mb.bounds()),
                );
                skin.skin();
                (Some(skin), Some(gpu_mesh))
            } else {
                (None, None)
            };
            spawn_node(
                engine,
                &format!("banner_{i}"),
                Vec3::new(cx, cy, COLUMN_TOP - 12.0),
            );
            banners.push(Banner {
                model,
                base: banner_mb.vertices.clone(),
                weights: weights.clone(),
                weight_values: weight_values.clone(),
                indices: banner_mb.indices.clone(),
                mesh,
                skin,
                gpu_mesh,
                posed: vec![Mat4::IDENTITY; BANNER_BONES],
                skinned_pos: Vec::new(),
                skinned_nrm: Vec::new(),
            });
        }

        // ---- particles --------------------------------------------------
        // One particle-path decision for the whole demo, taken here from
        // the adapter's compute capability: on such a device every ember
        // column runs on a `GpuSim` whose expanded quads register as a GPU
        // mesh and draw through one shared un-tinted material; the dust
        // field alone stays on the CPU bucket path. Without compute — a
        // CPU-only adapter — nothing GPU is created and the embers join the
        // dust in `sims`, exactly as before. `particle_path` carries the
        // choice into the evidence line. The emission RNG is xorshift32
        // (PRNG-32), so no `SHADER_INT64` is needed — the int64-less MI
        // 9/Adreno takes the GPU path like any other compute device.
        let use_gpu_particles = engine.caps.compute;
        let mut sims = Vec::new();
        let mut gpu_sims = Vec::new();
        let mut ember_meshes = Vec::new();
        let ember_mat = if use_gpu_particles {
            engine.renderer.add_material(
                Material::new(TexId::Sand)
                    .tinted([1.0, 1.0, 1.0, 1.0])
                    .rough(1.0)
                    .glow(2.6),
            )
        } else {
            u32::MAX
        };
        // The embers' alive count starts at the initial burst's (one
        // particle per column); the per-second refresh in `simulate`
        // owns it from here.
        let mut last_embers = 0usize;
        for &cx in &COLUMN_X {
            let origin = Vec3::new(cx, -COLUMN_ROW, EMBER_Z);
            if use_gpu_particles {
                // `caps.compute` was checked above, so the GPU path is
                // only taken where the compute shader can build (the
                // shader uses no 64-bit integers — PRNG-32).
                let mut sim =
                    GpuSim::new(&device, &engine.gpu.queue, &engine.caps, ember_settings());
                sim.emit(origin, Vec3::Z, 1);
                let indices = sim.quad_indices();
                let mesh =
                    engine
                        .renderer
                        .add_gpu_mesh(sim.quad_buffer(), &indices, ember_bounds(origin));
                // Keep the buffer valid before the first upload expands
                // it (the first `upload_particles` re-expands against
                // the live camera anyway).
                sim.expand_quads(&engine.camera);
                last_embers += 1;
                ember_meshes.push(mesh);
                gpu_sims.push(sim);
            } else {
                let mut sim = ParticleSim::new(ember_settings());
                sim.emit(origin, Vec3::Z, 1);
                sims.push(sim);
            }
        }
        let dust_index = sims.len();
        let mut dust = ParticleSim::new(dust_settings());
        dust.emit(Vec3::new(0.0, 0.0, 180.0), Vec3::Z, DUST_BURST);
        sims.push(dust);

        // The bucket meshes hold whatever the CPU sims emit: every ember
        // plus the dust on the fallback path, only the dust on the GPU
        // path (sized for the dust field alone there).
        let total_particles = if use_gpu_particles {
            DUST_MAX as usize
        } else {
            (EMBER_MAX * sims.len() as u32 - EMBER_MAX + DUST_MAX) as usize
        };
        let mut particle_meshes = Vec::new();
        let mut particle_mats = Vec::new();
        let mut particle_verts = Vec::new();
        for b in 0..PARTICLE_BUCKETS {
            let mesh = engine.renderer.add_mesh(GpuMesh::dynamic(
                &device,
                total_particles as u64 * 4,
                total_particles as u64 * 6,
            ));
            let mut idx: Vec<u32> = Vec::with_capacity(total_particles * 6);
            for q in 0..total_particles {
                let base = q as u32 * 4;
                idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
            engine.renderer.meshes[mesh as usize].update_indices(&engine.gpu.queue, &idx);
            // Colour over life: interpolate the bucket tint between the birth
            // and death colours and give it enough emissive to read as fire.
            let t = (b as f32 + 0.5) / PARTICLE_BUCKETS as f32;
            let mixc = |a: f32, b: f32| (b - a).mul_add(t, a);
            let mat = engine.renderer.add_material(
                Material::new(TexId::Sand)
                    .tinted([mixc(1.0, 0.70), mixc(0.86, 0.30), mixc(0.48, 0.10), 1.0])
                    .rough(1.0)
                    .glow(2.6),
            );
            particle_meshes.push(mesh);
            particle_mats.push(mat);
            particle_verts.push(Vec::new());
        }

        // ---- physics ----------------------------------------------------
        // A static floor collider under everything, so the props settle on the
        // courtyard instead of falling forever.
        engine.add_box(
            Vec3::new(0.0, 0.0, -60.0),
            Vec3::new(2000.0, 2000.0, 60.0),
            0.0,
        );
        spawn_node(engine, "floor", Vec3::ZERO);
        spawn_node(engine, "pool", Vec3::new(0.0, 0.0, WATER_Z));
        spawn_node(engine, "braziers", Vec3::new(0.0, -COLUMN_ROW, COLUMN_TOP));
        let mut props = Vec::new();
        let crate_spots = [
            Vec3::new(-430.0, -300.0, CRATE_DROP),
            Vec3::new(-372.0, -362.0, CRATE_DROP + 60.0),
            Vec3::new(430.0, 300.0, CRATE_DROP),
            Vec3::new(372.0, 362.0, CRATE_DROP + 60.0),
        ];
        for (i, pos) in crate_spots.iter().enumerate() {
            props.push(add_prop(
                engine,
                *pos,
                PropShape::Crate,
                false,
                &format!("crate_{i}"),
            ));
        }
        for (i, pos) in [
            Vec3::new(-470.0, 340.0, SPHERE_DROP),
            Vec3::new(470.0, -340.0, SPHERE_DROP),
        ]
        .into_iter()
        .enumerate()
        {
            props.push(add_prop(
                engine,
                pos,
                PropShape::Sphere,
                false,
                &format!("sphere_{i}"),
            ));
        }
        let platform = add_prop(
            engine,
            Vec3::new(620.0, -620.0, 44.0),
            PropShape::Platform,
            true,
            "platform",
        );
        let body_count = engine.body_count();
        let collider_count = engine.collider_count();

        // ---- lights -----------------------------------------------------
        let mut lights = Vec::new();
        for &cx in &COLUMN_X {
            // Brazier firelight.
            lights.push(PointLightGpu {
                position: Vec3::new(cx, -COLUMN_ROW, EMBER_Z + 8.0),
                radius: 640.0,
                color: [1.0, 0.54, 0.22],
                intensity: 3.4,
            });
            // Cool fill under each column.
            lights.push(PointLightGpu {
                position: Vec3::new(cx, -COLUMN_ROW, 60.0),
                radius: 320.0,
                color: [0.34, 0.48, 0.80],
                intensity: 1.0,
            });
        }
        // Pool edge lights, so the water rim reads against the wet floor.
        for sx in [-1.0f32, 1.0] {
            lights.push(PointLightGpu {
                position: Vec3::new(sx * (POOL_HALF.x + 40.0), 0.0, 46.0),
                radius: 460.0,
                color: [0.42, 0.70, 1.0],
                intensity: 1.8,
            });
        }

        // ---- culling structures -----------------------------------------
        let grid = ClusterGrid::new(ClusterSettings::default(), engine.width, engine.height);

        // ---- reflection tracing ------------------------------------------
        let tlas = build_tlas(&columns, &props, &platform);
        // Both paths trace on the CPU: one against the built TLAS structure,
        // the other with plain AABB casts. The GPU has no ray-query pipeline
        // in this engine, so neither is "ray-traced" in the hardware sense.
        let reflection_path = if engine.caps.ray_traced() {
            "cpu_tlas"
        } else {
            "cpu_aabb"
        };
        let prop_aabbs: Vec<Aabb> = props
            .iter()
            .map(|p| Aabb::from_center_extents(p.rest, p.half))
            .chain(std::iter::once(Aabb::from_center_extents(
                platform.rest,
                platform.half,
            )))
            .collect();

        // ---- post -------------------------------------------------------
        let mut post = PostSettings {
            exposure: 1.0,
            bloom_threshold: 0.62,
            bloom_intensity: 0.6,
            bloom_iterations: 3,
            taa_enabled: true,
            taa_jitter: 1.0,
            ssao_enabled: true,
            ssao_radius: 18.0,
            ssao_intensity: 1.0,
            ssr_enabled: false,
            ssr_steps: 32,
            ssr_intensity: 1.0,
            fxaa_enabled: true,
            dof_enabled: true,
            dof_focus: 1500.0,
            dof_aperture: 0.6,
            vignette: 0.55,
            desaturate: 0.0,
            tonemap: Tonemap::ACES,
        };
        if args.no_post {
            post = PostSettings {
                exposure: 1.0,
                bloom_intensity: 0.0,
                bloom_iterations: 0,
                taa_enabled: false,
                ssao_enabled: false,
                fxaa_enabled: false,
                dof_enabled: false,
                vignette: 0.0,
                ..PostSettings::default()
            };
        }
        // Focus on the preset's look-at target: this scene's scale is
        // hundreds to thousands of units, so a fixed focus would leave the
        // Pool and Colonnade presets entirely out of focus. The aperture is
        // tuned to the scale — ~400 units off focus reaches the shader's
        // 6 px maximum radius.
        if post.dof_enabled {
            let (eye, target) = args.preset.pose();
            post.dof_focus = eye.dist(target);
            post.dof_aperture = 0.003;
        }
        engine.renderer.exposure = post.exposure;
        engine.renderer.bloom_threshold = post.bloom_threshold;
        engine.renderer.bloom_intensity = post.bloom_intensity;
        engine.renderer.bloom_iterations = post.bloom_iterations;
        engine.renderer.tonemap_mode = post.tonemap.mode();
        engine.renderer.fxaa_enabled = post.fxaa_enabled;
        engine.renderer.dof_enabled = post.dof_enabled;
        engine.renderer.dof_focus = post.dof_focus;
        engine.renderer.dof_aperture = post.dof_aperture;
        engine.renderer.vignette = post.vignette;
        engine.renderer.desaturate = post.desaturate;

        let meshlet_count = columns.iter().map(|c| c.data.clusters.len()).sum();

        Self {
            floor_mesh,
            floor_mat,
            wet_mesh,
            wet_mat,
            pool_bed_mesh,
            pool_bed_mat,
            water_mesh,
            water_mat,
            coping_mesh,
            coping_mat,
            brazier_mesh,
            brazier_mat,
            columns,
            column_mat,
            banners,
            banner_mat,
            skin_path: if use_gpu_skin { "gpu" } else { "cpu" },
            skeleton: banner_skeleton(),
            animator,
            clip_epoch: 0.0,
            clip_name: String::from("idle"),
            sims,
            dust_index,
            gpu_sims,
            pending_gpu_dt: 0.0,
            ember_meshes,
            ember_mat,
            particle_path: particle_path_name(engine.caps.compute),
            particle_meshes,
            particle_mats,
            particle_verts,
            last_alive: 0,
            last_embers,
            embers_epoch: 0,
            last_dust: 0,
            dust_epoch: 0,
            props,
            platform: Some(platform),
            platform_phase: 0.0,
            settled: Vec::new(),
            prop_aabbs,
            body_count,
            collider_count,
            lights,
            grid,
            light_pairs: 0,
            light_clusters: 0,
            visible_clusters: 0,
            meshlet_count,
            tlas,
            reflection_path: reflection_path.to_string(),
            reflection_hits: 0,
            reflection_samples: 0,
            sky,
            post,
            no_post: args.no_post,
            sim_time: 0.0,
            frame: 0,
            profiler: Profiler::new(),
            landscape: None,
        }
    }

    // ---- per-frame simulation ------------------------------------------

    /// Advance the animation, the particles and the kinematic platform.
    fn simulate(&mut self, dt: f32) {
        self.sim_time += dt;
        if self.landscape.is_some() {
            // The landscape scene is static apart from the wind: the lake is
            // a still mirror, the vegetation sway reads the clock, and the
            // sky's cloud drift reads it too — so only the clock advances.
            return;
        }
        self.animator.step(dt);
        self.clip_epoch += dt;
        if self.clip_epoch >= CLIP_SWITCH_SECS {
            self.clip_epoch -= CLIP_SWITCH_SECS;
            // Alternate between the idle sway and the gust.
            let next = usize::from(self.animator.current == 0);
            self.animator.play(next);
        }
        // The GPU ember work is deferred to `upload_particles`: every
        // column's step and quad expansion is encoded into ONE command
        // buffer and submitted once per frame. Accumulating dt here keeps
        // the paused case right (`simulate` not called => dt stays zero).
        if !self.gpu_sims.is_empty() {
            self.pending_gpu_dt += dt;
        }
        for sim in &mut self.sims {
            sim.step(dt);
        }
        // The GPU embers' alive count is a readback: refreshed once per
        // simulated second in `upload_particles` after the batched submit
        // (the evidence cadence), never per frame. `embers_alive` refreshes
        // it again when evidence prints.
        // The dust field is a burst: re-arm it every DUST_PERIOD so the
        // courtyard always has motes, with a dead window in between.
        if self.sim_time >= (self.dust_epoch as f32 + 1.0) * DUST_PERIOD {
            self.dust_epoch += 1;
            let epoch = self.dust_epoch as f32;
            let origin = Vec3::new(
                (epoch * 137.0).sin() * 600.0,
                (epoch * 91.0).cos() * 480.0,
                (epoch * 53.0).sin().mul_add(90.0, 150.0),
            );
            self.sims[self.dust_index].emit(origin, Vec3::Z, DUST_BURST);
        }
        self.platform_phase = dt.mul_add(0.5, self.platform_phase);
        let x = self.platform_phase.cos().mul_add(260.0, 620.0);
        let z = self.platform_phase.sin().mul_add(26.0, 44.0);
        if let Some(platform) = &mut self.platform {
            platform.motion = Vec3::new(x, -620.0, z);
        }
    }

    /// How many ember particles are alive, excluding the dust field.
    /// This is the authoritative count the evidence lines print: on the
    /// GPU path it reads the GPU sims back (a `GpuSim::alive` readback
    /// per column) and refreshes the `last_embers` cache, so callers
    /// must be evidence-rate, never per-frame. On the CPU path it counts
    /// the CPU sims live, as always.
    fn embers_alive(&mut self) -> usize {
        if self.gpu_sims.is_empty() {
            return self.embers_alive_cached();
        }
        let alive: usize = self.gpu_sims.iter_mut().map(GpuSim::alive).sum();
        self.last_embers = alive;
        alive
    }

    /// The ember alive count without any readback: computed live on the
    /// CPU path, the cached per-second count on the GPU path. This is
    /// what the per-frame overlay prints.
    fn embers_alive_cached(&self) -> usize {
        if !self.gpu_sims.is_empty() {
            return self.last_embers;
        }
        self.sims
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != self.dust_index)
            .map(|(_, sim)| sim.alive())
            .sum()
    }

    // ---- per-frame upload ----------------------------------------------

    /// Cull the column meshlets, rebuild the surviving clusters and upload them.
    fn upload_columns(&mut self, engine: &mut Engine) {
        let vp = engine.camera.view_proj();
        let screen = Vec2::new(engine.width as f32, engine.height as f32);
        let queue = engine.gpu.queue.clone();
        let mut total_visible = 0;
        for column in &mut self.columns {
            let visible =
                meshlet::cull_clusters(&column.data.clusters, vp, engine.camera.eye, screen);
            column.visible = visible.len();
            total_visible += visible.len();
            column.scratch_verts.clear();
            column.scratch_indices.clear();
            for &index in &visible {
                let Some(cluster) = column.data.clusters.get(index as usize) else {
                    continue;
                };
                let v0 = cluster.vertex_start as usize;
                let v1 = v0 + cluster.vertex_count as usize;
                column
                    .scratch_verts
                    .extend_from_slice(&column.data.vertex_buffer[v0..v1]);
                let i0 = cluster.index_start as usize;
                let i1 = i0 + cluster.index_count as usize;
                let base = column.scratch_verts.len() as u32 - cluster.vertex_count;
                for &i in &column.data.index_buffer[i0..i1] {
                    column.scratch_indices.push(i - cluster.vertex_start + base);
                }
            }
            let mesh = &mut engine.renderer.meshes[column.mesh as usize];
            mesh.update_vertices(&queue, &column.scratch_verts);
            mesh.update_indices(&queue, &column.scratch_indices);
            mesh.set_index_count(column.scratch_indices.len() as u32);
        }
        self.visible_clusters = total_visible;
    }

    /// Pose both banners and skin them: on the GPU path that is a bone
    /// upload plus the compute pass; on the CPU fallback it is the
    /// `skin()` oracle into the dynamic mesh with `model` baked in.
    fn upload_banners(&mut self, engine: &mut Engine) {
        let queue = engine.gpu.queue.clone();
        let mut locals = vec![Mat4::IDENTITY; BANNER_BONES];
        self.animator.pose(&mut locals);
        self.clip_name = self
            .animator
            .clips
            .get(self.animator.current)
            .map_or_default(|c| c.name.clone());
        for banner in &mut self.banners {
            for (i, local) in locals.iter().enumerate() {
                let parent = self.skeleton.bones[i].parent;
                banner.posed[i] = if parent < 0 {
                    *local
                } else {
                    banner.posed[parent as usize] * *local
                };
            }
            // GPU path: the posed bones are the whole per-frame upload —
            // the compute pass rewrites the registered mesh's vertex
            // buffer in place, and `Draw.model` applies the mount
            // transform at draw time. No CPU skin, no vertex bake.
            if let Some(skin) = &mut banner.skin {
                skin.set_bones(&banner.posed);
                skin.skin();
                continue;
            }
            // CPU fallback: skin on the CPU, bake `model` into the
            // vertices, upload into the dynamic mesh (drawn at identity).
            let positions: Vec<[f32; 3]> = banner.base.iter().map(|v| v.pos).collect();
            let normals: Vec<[f32; 3]> = banner.base.iter().map(|v| v.normal).collect();
            skin(
                &positions,
                &normals,
                &banner.weights,
                &banner.weight_values,
                &banner.posed,
                &mut banner.skinned_pos,
                &mut banner.skinned_nrm,
            );
            let model = banner.model;
            let normal_matrix = model.normal_matrix();
            let mut verts = Vec::with_capacity(banner.base.len());
            for i in 0..banner.base.len() {
                let p = model.transform_point(Vec3::new(
                    banner.skinned_pos[i][0],
                    banner.skinned_pos[i][1],
                    banner.skinned_pos[i][2],
                ));
                let n = normal_matrix
                    .transform_dir(Vec3::new(
                        banner.skinned_nrm[i][0],
                        banner.skinned_nrm[i][1],
                        banner.skinned_nrm[i][2],
                    ))
                    .normalized();
                verts.push(Vertex::new(p, n, banner.base[i].uv, Vec3::X));
            }
            let mesh = &mut engine.renderer.meshes[banner.mesh as usize];
            mesh.update_vertices(&queue, &verts);
            mesh.update_indices(&queue, &banner.indices);
            mesh.set_index_count(banner.indices.len() as u32);
        }
    }

    /// Expand the GPU embers and rebuild every CPU particle age bucket
    /// from the live particles, then upload. The landscape Demo never
    /// creates particle meshes, so the call is a no-op there — the
    /// windowed frame path runs these uploads unconditionally. On the
    /// GPU path the ember expansion is the whole upload for the embers
    /// (no CPU vertices, no readback — the alive cache is refreshed in
    /// `simulate`/`embers_alive`, not here) and the buckets below carry
    /// only the dust field the CPU sims still hold.
    fn upload_particles(&mut self, engine: &mut Engine) {
        if self.particle_meshes.is_empty() {
            return;
        }
        if !self.gpu_sims.is_empty() {
            let dt = std::mem::take(&mut self.pending_gpu_dt);
            // One encoder + one queue submit for every column's step and
            // quad expansion (was one submit per sim per step and another
            // per expand).
            GpuSim::submit_batch(
                &engine.gpu.device,
                &engine.gpu.queue,
                dt,
                &engine.camera,
                &mut self.gpu_sims,
            );
            // The GPU embers' alive count is a readback: refresh the cache
            // once per simulated second (the evidence cadence), after the
            // submit so the readback sees this frame's state.
            if self.sim_time >= (self.embers_epoch as f32 + 1.0) {
                self.embers_epoch += 1;
                self.last_embers = self.gpu_sims.iter_mut().map(GpuSim::alive).sum();
            }
        }
        let right = engine.camera.right();
        let up = engine.camera.up();
        for v in &mut self.particle_verts {
            v.clear();
        }
        let mut alive = 0;
        let mut dust = 0;
        for (s, sim) in self.sims.iter().enumerate() {
            let is_dust = s == self.dust_index;
            for p in &sim.particles {
                if !p.alive() {
                    continue;
                }
                alive += 1;
                if is_dust {
                    dust += 1;
                }
                let age = 1.0 - p.life / p.max_life.max(1e-6);
                let bucket = ((age * PARTICLE_BUCKETS as f32) as usize).min(PARTICLE_BUCKETS - 1);
                let half = p.size * 0.5;
                let pos = p.pos;
                let c0 = pos - right * half - up * half;
                let c1 = pos + right * half - up * half;
                let c2 = pos + right * half + up * half;
                let c3 = pos - right * half + up * half;
                let normal = (engine.camera.eye - pos).normalized();
                let verts = &mut self.particle_verts[bucket];
                verts.push(Vertex::new(c0, normal, [0.0, 0.0], right));
                verts.push(Vertex::new(c1, normal, [1.0, 0.0], right));
                verts.push(Vertex::new(c2, normal, [1.0, 1.0], right));
                verts.push(Vertex::new(c3, normal, [0.0, 1.0], right));
            }
        }
        let queue = &engine.gpu.queue;
        for b in 0..PARTICLE_BUCKETS {
            let verts = self.particle_verts[b].clone();
            let count = verts.len() / 4;
            let mesh = &mut engine.renderer.meshes[self.particle_meshes[b] as usize];
            mesh.update_vertices(queue, &verts);
            mesh.set_index_count(count as u32 * 6);
        }
        self.last_alive = if self.gpu_sims.is_empty() {
            alive
        } else {
            // `alive` counted only the CPU sims above (the dust alone on
            // this path); the embers contribute their cached count.
            dust + self.last_embers
        };
        self.last_dust = dust;
    }

    /// Drive the kinematic platform and re-transform every prop from rapier's
    /// settled pose.
    fn upload_props(&mut self, engine: &mut Engine) {
        let queue = engine.gpu.queue.clone();
        let platform_motion = self
            .platform
            .as_ref()
            .map_or(Vec3::ZERO, |platform| platform.motion);
        let mut settled = Vec::new();
        let mut all: Vec<&Prop> = self.props.iter().collect();
        all.extend(self.platform.iter());
        for prop in all {
            let position = if prop.kinematic {
                platform_motion
            } else {
                engine
                    .world
                    .get::<Transform>(prop.entity)
                    .map(|t| t.position)
                    .or_else(|| engine.body_position(prop.handle))
                    .unwrap_or(prop.rest)
            };
            let rotation = if prop.kinematic {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                engine
                    .body_rotation(prop.handle)
                    .unwrap_or([0.0, 0.0, 0.0, 1.0])
            };
            if !prop.kinematic {
                settled.push(position.z);
            }
            let model = Mat4::translation(position) * quat_to_mat4(rotation);
            let normal = model.normal_matrix();
            let mut verts = Vec::with_capacity(prop.base.len());
            for v in &prop.base {
                let p = model.transform_point(Vec3::new(v.pos[0], v.pos[1], v.pos[2]));
                let n = normal
                    .transform_dir(Vec3::new(v.normal[0], v.normal[1], v.normal[2]))
                    .normalized();
                verts.push(Vertex::new(p, n, v.uv, Vec3::X));
            }
            let mesh = &mut engine.renderer.meshes[prop.mesh as usize];
            mesh.update_vertices(&queue, &verts);
            mesh.update_indices(&queue, &prop.indices);
            mesh.set_index_count(prop.indices.len() as u32);
        }
        self.settled = settled;
    }

    /// Cull the lights through the cluster grid and measure the pool's
    /// reflection coverage against the acceleration structure.
    fn cull_and_measure(&mut self, engine: &mut Engine) {
        let vp = engine.camera.view_proj();
        let inv_vp = vp.inverse();
        let spheres: Vec<(Vec3, f32)> =
            self.lights.iter().map(|l| (l.position, l.radius)).collect();
        let pairs = self
            .grid
            .cull_lights(&spheres, vp, inv_vp, engine.camera.eye);
        let mut clusters = std::collections::HashSet::new();
        for &(cluster, _) in &pairs {
            clusters.insert(cluster);
        }
        self.light_pairs = pairs.len();
        self.light_clusters = clusters.len();

        // Reflect the view direction off the water across a sample grid and ask
        // the acceleration structure what it sees. The TLAS path traces the
        // built structure; the fallback answers the same question with AABB ray
        // casts, exactly as `examples/raytracing` does. Both trace on the CPU.
        let ray_traced = engine.caps.ray_traced();
        let up = Vec3::Z;
        let mut hits = 0;
        let mut samples = 0;
        let mut sx = -POOL_HALF.x + 20.0;
        while sx <= POOL_HALF.x - 20.0 {
            let mut sy = -POOL_HALF.y + 20.0;
            while sy <= POOL_HALF.y - 20.0 {
                let point = Vec3::new(sx, sy, WATER_Z + 0.5);
                let view_dir = (point - engine.camera.eye).normalized();
                let reflected = view_dir.reflect(up).normalized();
                let origin = point + reflected * 1.0;
                let target = origin + reflected * 4000.0;
                samples += 1;
                let hit = if ray_traced {
                    raytrace::occluded(&self.tlas, origin, target)
                } else {
                    aabb_occluded(&self.prop_aabbs, origin, target)
                };
                if hit {
                    hits += 1;
                }
                sy += 40.0;
            }
            sx += 40.0;
        }
        self.reflection_hits = hits;
        self.reflection_samples = samples;
        // The coverage drives the water's roughness, so the two paths give the
        // pool a different look: a mirror when the colonnade fills the
        // reflection, a rougher sheen when it does not.
        let coverage = if samples > 0 {
            hits as f32 / samples as f32
        } else {
            0.0
        };
        engine.renderer.update_material(
            self.water_mat,
            Material::new(TexId::Tile)
                .tinted([0.10, 0.15, 0.24, 1.0])
                .rough(f32::mul_add(coverage, -0.09, 0.11))
                .metal(1.0),
        );
    }

    // ---- the frame's scene view ----------------------------------------

    /// Build the frame's scene view: every draw, the shadow casters, the lights
    /// and the sky-driven fog.
    fn scene_view(&self, engine: &Engine) -> SceneView {
        if let Some(land) = &self.landscape {
            return self.landscape_scene_view(engine, land);
        }
        let mut draws = Vec::with_capacity(64);
        let mut shadow_draws = Vec::with_capacity(48);
        let mut push = |mesh: u32, material: u32, model: Mat4, casts: bool| {
            let d = Draw {
                mesh,
                material,
                model,
            };
            draws.push(d);
            if casts {
                shadow_draws.push(d);
            }
        };
        // The floor and the pool never cast: they would darken the whole map.
        // Everything but the banners draws at identity: their vertices are
        // already in world space.
        push(self.floor_mesh, self.floor_mat, Mat4::IDENTITY, false);
        push(self.wet_mesh, self.wet_mat, Mat4::IDENTITY, false);
        push(self.pool_bed_mesh, self.pool_bed_mat, Mat4::IDENTITY, false);
        push(self.water_mesh, self.water_mat, Mat4::IDENTITY, false);
        push(self.coping_mesh, self.coping_mat, Mat4::IDENTITY, true);
        push(self.brazier_mesh, self.brazier_mat, Mat4::IDENTITY, true);
        for column in &self.columns {
            push(column.mesh, self.column_mat, Mat4::IDENTITY, true);
        }
        for banner in &self.banners {
            // The chosen mesh/model pair: GPU banners draw their skinned
            // mesh with `model` applied (and cast through the skinned
            // shadow pipeline); CPU banners draw the dynamic mesh whose
            // vertices already carry the baked model, at identity.
            let (mesh, model) = banner.draw_mesh();
            push(mesh, self.banner_mat, model, true);
        }
        for prop in self.props.iter().chain(self.platform.iter()) {
            push(prop.mesh, prop.material, Mat4::IDENTITY, true);
        }
        // GPU embers: one identity draw per column mesh through the
        // shared material (empty on the CPU fallback, whose buckets
        // below then carry the embers too). Never shadow casters — the
        // ember bounds stay out of the shadow fit, as the CPU bucket
        // meshes' empty bounds did.
        for &mesh in &self.ember_meshes {
            draws.push(Draw {
                mesh,
                material: self.ember_mat,
                model: Mat4::IDENTITY,
            });
        }
        for b in 0..PARTICLE_BUCKETS {
            draws.push(Draw {
                mesh: self.particle_meshes[b],
                material: self.particle_mats[b],
                model: Mat4::IDENTITY,
            });
        }

        // The sky feeds the fog: the horizon colour the atmosphere actually puts
        // behind the colonnade.
        let horizon = sky::sample_sky(
            &self.sky,
            Vec3::new(0.7, -0.7, 0.06).normalized(),
            self.sim_time,
        );
        SceneView {
            camera: engine.camera,
            sun_dir: sun_direction(),
            fog_color: [horizon[0] * 0.55, horizon[1] * 0.55, horizon[2] * 0.6],
            fog_density: 0.00005,
            draws,
            shadow_draws,
            lights: self.lights.clone(),
            time: self.sim_time,
        }
    }

    /// The landscape preset's scene view: terrain, lake and the model groups
    /// — the water the only non-caster — under the landscape sun and sky fog.
    fn landscape_scene_view(&self, engine: &Engine, land: &Landscape) -> SceneView {
        let mut draws = Vec::with_capacity(64);
        let mut shadow_draws = Vec::with_capacity(64);
        let mut push = |mesh: u32, material: u32, casts: bool| {
            let d = Draw {
                mesh,
                material,
                model: Mat4::IDENTITY,
            };
            draws.push(d);
            if casts {
                shadow_draws.push(d);
            }
        };
        push(land.terrain_mesh, land.terrain_mat, true);
        push(land.water_mesh, land.water_mat, false);
        for group in &land.models.groups {
            push(group.mesh, group.mat, true);
        }

        // The sky feeds the fog, as in the courtyard.
        let horizon = sky::sample_sky(
            &self.sky,
            Vec3::new(0.7, -0.7, 0.06).normalized(),
            self.sim_time,
        );
        SceneView {
            camera: engine.camera,
            sun_dir: landscape_sun(),
            fog_color: [horizon[0] * 0.55, horizon[1] * 0.55, horizon[2] * 0.6],
            fog_density: 0.00003,
            draws,
            shadow_draws,
            lights: self.lights.clone(),
            time: self.sim_time,
        }
    }
}

/// Spawn a scene node at `pos` under the given name, so the scene graph
/// round-trips through RON with the courtyard's layout in it.
fn spawn_node(engine: &mut Engine, name: &str, pos: Vec3) -> Entity {
    let entity = engine.spawn(name);
    engine.scene.set_position(entity, pos);
    entity
}

/// Spawn the ECS entity, the rapier body and the dynamic mesh for one prop.
fn add_prop(engine: &mut Engine, pos: Vec3, shape: PropShape, kinematic: bool, name: &str) -> Prop {
    let device = engine.gpu.device.clone();
    let entity = engine.world.spawn(name);
    engine.world.insert(entity, Transform::default());
    engine.world.insert(
        entity,
        rusty::ecs::RigidBody {
            mass: match shape {
                PropShape::Crate => 40.0,
                PropShape::Sphere => 25.0,
                PropShape::Platform => 0.0,
            },
            linear_damping: 0.4,
            angular_damping: 0.6,
            gravity_scale: 1.0,
            kinematic,
        },
    );
    let half = match shape {
        PropShape::Crate => Vec3::ONE * CRATE_HALF,
        PropShape::Sphere => Vec3::ONE * SPHERE_RADIUS,
        PropShape::Platform => PLATFORM_HALF,
    };
    let handle = match shape {
        PropShape::Crate => engine.add_body(pos, half, 40.0),
        PropShape::Sphere => engine.add_sphere(pos, SPHERE_RADIUS, 25.0),
        PropShape::Platform => engine.add_body(pos, half, 0.0),
    };
    // The entity→handle bind stays on the built-in world: it feeds
    // `RapierWorld::step`'s transform sync, a built-in-only internal. A set
    // backend never steps the built-in world, so the bind is inert there.
    engine.physics.bind(entity, handle);
    if kinematic {
        engine.set_kinematic(handle, true);
    }

    let mut mb = MeshBuilder::new();
    let tile = match shape {
        PropShape::Crate => TexId::Wood.world_tile(),
        _ => TexId::HexPanel.world_tile(),
    };
    match shape {
        PropShape::Crate => mb.box_at(Vec3::ZERO, half),
        PropShape::Sphere => mb.ico(Vec3::ZERO, SPHERE_RADIUS, 1),
        PropShape::Platform => mb.box_at(Vec3::ZERO, half),
    }
    for v in &mut mb.vertices {
        let p = Vec3::new(v.pos[0], v.pos[1], v.pos[2]);
        v.uv = [p.x / tile + 0.5, (p.y + p.z) / tile];
    }
    let material = engine.renderer.add_material(match shape {
        PropShape::Crate => Material::new(TexId::Wood)
            .tinted([0.55, 0.38, 0.22, 1.0])
            .rough(0.72),
        PropShape::Sphere => Material::new(TexId::HexPanel)
            .tinted([0.70, 0.52, 0.20, 1.0])
            .rough(0.22)
            .metal(0.9),
        PropShape::Platform => Material::new(TexId::HexPanel)
            .tinted([0.35, 0.42, 0.58, 1.0])
            .rough(0.28)
            .metal(0.9),
    });
    let mesh = engine.renderer.add_mesh(GpuMesh::dynamic(
        &device,
        u64::from(mb.vertex_count()),
        u64::from(mb.index_count()),
    ));
    Prop {
        entity,
        handle,
        mesh,
        material,
        base: mb.vertices.clone(),
        indices: mb.indices.clone(),
        kinematic,
        rest: pos,
        motion: pos,
        half,
    }
}

/// AABB fallback occlusion test, used when the adapter has no ray tracing.
fn aabb_occluded(boxes: &[Aabb], origin: Vec3, target: Vec3) -> bool {
    let to_target = target - origin;
    let length = to_target.length();
    if length < 1e-6 {
        return false;
    }
    let ray = Ray::new(origin, to_target / length);
    boxes
        .iter()
        .any(|b| b.ray_cast(&ray, length - 1e-3).is_some())
}

// ---- the static geometry builders ----------------------------------------

/// A tiled quad on the XY plane at `z`, with its UVs scaled by `tile`.
fn tiled_quad(hx: f32, hy: f32, z: f32, tile: f32) -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    let uv = |x: f32, y: f32| [x / tile, y / tile];
    mb.quad(
        Vertex::new(Vec3::new(-hx, -hy, z), Vec3::Z, uv(-hx, -hy), Vec3::X),
        Vertex::new(Vec3::new(hx, -hy, z), Vec3::Z, uv(hx, -hy), Vec3::X),
        Vertex::new(Vec3::new(hx, hy, z), Vec3::Z, uv(hx, hy), Vec3::X),
        Vertex::new(Vec3::new(-hx, hy, z), Vec3::Z, uv(-hx, hy), Vec3::X),
    );
    mb
}

/// The concrete floor.
fn floor_builder() -> MeshBuilder {
    tiled_quad(
        FLOOR_HALF,
        FLOOR_HALF,
        0.0,
        TexId::ConcreteFloor.world_tile(),
    )
}

/// The wet patch: the same concrete, but smooth enough to reflect.
fn wet_builder() -> MeshBuilder {
    tiled_quad(
        WET_HALF.x,
        WET_HALF.y,
        0.8,
        TexId::ConcreteFloor.world_tile(),
    )
}

/// The dark tile bed under the water.
fn pool_bed_builder() -> MeshBuilder {
    tiled_quad(POOL_HALF.x, POOL_HALF.y, 1.0, TexId::Tile.world_tile())
}

/// The still water surface.
fn water_builder() -> MeshBuilder {
    tiled_quad(POOL_HALF.x, POOL_HALF.y, WATER_Z, TexId::Tile.world_tile())
}

/// The metal coping ring around the pool.
fn coping_builder() -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    let tile = TexId::MetalPlate.world_tile();
    let thickness = 26.0;
    let mut add = |center: Vec3, half: Vec3| {
        let before = mb.vertices.len();
        mb.box_at(center, half);
        for v in &mut mb.vertices[before..] {
            let p = Vec3::new(v.pos[0], v.pos[1], v.pos[2]);
            v.uv = [p.x / tile, (p.y + p.z) / tile];
        }
    };
    let (hx, hy) = (POOL_HALF.x, POOL_HALF.y);
    add(
        Vec3::new(0.0, f32::mul_add(thickness, 0.5, hy), 13.0),
        Vec3::new(hx + thickness, thickness * 0.5, 13.0),
    );
    add(
        Vec3::new(0.0, f32::mul_add(thickness, -0.5, -hy), 13.0),
        Vec3::new(hx + thickness, thickness * 0.5, 13.0),
    );
    add(
        Vec3::new(f32::mul_add(thickness, 0.5, hx), 0.0, 13.0),
        Vec3::new(thickness * 0.5, hy, 13.0),
    );
    add(
        Vec3::new(f32::mul_add(thickness, -0.5, -hx), 0.0, 13.0),
        Vec3::new(thickness * 0.5, hy, 13.0),
    );
    mb
}

/// The four brazier bowls sitting on the column capitals.
fn brazier_builder() -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    let tile = TexId::Rust.world_tile();
    for &cx in &COLUMN_X {
        let before = mb.vertices.len();
        mb.ico(Vec3::new(cx, -COLUMN_ROW, COLUMN_TOP + 20.0), 34.0, 1);
        for v in &mut mb.vertices[before..] {
            let p = Vec3::new(v.pos[0], v.pos[1], v.pos[2]);
            v.uv = [p.x / tile, (p.y + p.z) / tile];
        }
    }
    mb
}

/// Build the courtyard's acceleration structure: one BLAS per distinct mesh,
/// instanced once per placement.
fn build_tlas(columns: &[Column], props: &[Prop], platform: &Prop) -> TlasData {
    // The column geometry authored at the origin, so one BLAS serves all eight.
    let origin_column = column_builder(0.0, 0.0);
    let column_blas = raytrace::build_blas(&positions(&origin_column), &origin_column.indices);
    let mut crate_mb = MeshBuilder::new();
    crate_mb.box_at(Vec3::ZERO, Vec3::ONE * CRATE_HALF);
    let crate_blas = raytrace::build_blas(&positions(&crate_mb), &crate_mb.indices);
    let mut sphere_mb = MeshBuilder::new();
    sphere_mb.ico(Vec3::ZERO, SPHERE_RADIUS, 1);
    let sphere_blas = raytrace::build_blas(&positions(&sphere_mb), &sphere_mb.indices);
    let mut platform_mb = MeshBuilder::new();
    platform_mb.box_at(Vec3::ZERO, PLATFORM_HALF);
    let platform_blas = raytrace::build_blas(&positions(&platform_mb), &platform_mb.indices);

    let mut instances: Vec<(usize, Mat4)> = Vec::new();
    for column in columns {
        instances.push((0, Mat4::translation(column.pos)));
    }
    for prop in props {
        let blas = match prop_shape_of(prop) {
            PropShape::Crate => 1,
            PropShape::Sphere => 2,
            PropShape::Platform => 3,
        };
        instances.push((blas, Mat4::translation(prop.rest)));
    }
    instances.push((3, Mat4::translation(platform.rest)));
    raytrace::build_tlas(&instances).with_blas(vec![
        column_blas,
        crate_blas,
        sphere_blas,
        platform_blas,
    ])
}

/// The shape a prop was built from, recovered from its half extents.
fn prop_shape_of(prop: &Prop) -> PropShape {
    if prop.kinematic {
        PropShape::Platform
    } else if prop.half.x >= CRATE_HALF {
        PropShape::Crate
    } else {
        PropShape::Sphere
    }
}

/// A mesh builder's vertices as the flat position array `build_blas` wants.
fn positions(mb: &MeshBuilder) -> Vec<[f32; 3]> {
    mb.vertices.iter().map(|v| v.pos).collect()
}

// ---- the diagnostic overlay ----------------------------------------------

/// A thin rectangle along a segment, stamped in steps so it works at any angle.
fn overlay_line(
    cmds: &mut OverlayCmds,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    t: f32,
    color: [f32; 4],
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len = dx.hypot(dy);
    let steps = ((len / (t * 0.5)).ceil().max(1.0)) as usize;
    for i in 0..=steps {
        let u = i as f32 / steps as f32;
        cmds.rect(
            t.mul_add(-0.5, dx.mul_add(u, x0)),
            t.mul_add(-0.5, dy.mul_add(u, y0)),
            t,
            t,
            color,
        );
    }
}

/// A circle outline, drawn as a polygon of short segments.
fn overlay_circle(cmds: &mut OverlayCmds, cx: f32, cy: f32, r: f32, t: f32, color: [f32; 4]) {
    let segments = ((r * 4.0) as usize).clamp(16, 160);
    let mut previous = (cx + r, cy);
    for i in 1..=segments {
        let a = i as f32 / segments as f32 * std::f32::consts::TAU;
        let point = (r.mul_add(a.cos(), cx), r.mul_add(a.sin(), cy));
        overlay_line(cmds, previous.0, previous.1, point.0, point.1, t, color);
        previous = point;
    }
}

/// Project a world point to overlay pixels, or `None` when it is behind the eye.
fn project(vp: Mat4, width: f32, height: f32, p: Vec3) -> Option<(f32, f32)> {
    let clip = vp.transform_point4(p);
    if clip.w <= 1e-4 {
        return None;
    }
    Some((
        (clip.x / clip.w).mul_add(0.5, 0.5) * width,
        (1.0 - (clip.y / clip.w).mul_add(0.5, 0.5)) * height,
    ))
}

/// Draw the diagnostic overlay: the cluster grid, the light
/// radii and the camera frustum, plus a text block naming every measurement.
/// Which page the ESC menu is showing.
#[derive(Clone, Debug, PartialEq)]
enum MenuPage {
    /// The top level: resume, the settings pages, preset, quit.
    Main,
    /// The engine's own control settings, which live on `Settings` rather than
    /// in a group because every game built on the engine has them.
    Controls,
    /// The renderer's scaling knobs: quality preset, dynamic resolution and
    /// resolution scale. Demo-local state on the renderer, not a registry
    /// group, so the page reads the renderer directly.
    Quality,
    /// A page from the registry, by group id.
    Group(&'static str),
}

/// One row the menu can draw. Built fresh each frame from live state, so the
/// menu never holds a stale value.
enum MenuRow {
    /// Back to the top level.
    Back,
    /// Resume play.
    Resume,
    /// Cycle the preset.
    Preset,
    /// Leave the application.
    Quit,
    /// Open a settings page.
    Open(MenuPage, &'static str),
    /// A slider or choice the player can adjust in place.
    Adjust {
        /// Key the registry or `Settings` understands.
        key: String,
        /// Label shown to the player.
        label: String,
        /// How the control is drawn.
        control: Control,
        /// Its current value.
        value: SettingValue,
    },
}

/// The menu's rows for the page currently open.
fn menu_rows(page: &MenuPage, settings: &Settings, renderer: &Renderer) -> Vec<MenuRow> {
    match page {
        MenuPage::Main => vec![
            MenuRow::Resume,
            MenuRow::Open(MenuPage::Controls, "Controls"),
            MenuRow::Open(MenuPage::Group("audio"), "Audio"),
            MenuRow::Open(MenuPage::Group("video"), "Video"),
            MenuRow::Open(MenuPage::Quality, "Quality"),
            MenuRow::Preset,
            MenuRow::Quit,
        ],
        MenuPage::Controls => vec![
            MenuRow::Back,
            MenuRow::Adjust {
                key: "mouse_sensitivity".into(),
                label: "Mouse sensitivity".into(),
                control: Control::Slider {
                    min: 0.0001,
                    max: 0.0040,
                    step: 0.0001,
                },
                value: SettingValue::Float(settings.mouse_sensitivity),
            },
            MenuRow::Adjust {
                key: "invert_y".into(),
                label: "Invert Y".into(),
                control: Control::Toggle,
                value: SettingValue::Bool(settings.invert_y),
            },
            MenuRow::Adjust {
                key: "move_speed".into(),
                label: "Move speed".into(),
                control: Control::Slider {
                    min: 100.0,
                    max: 2000.0,
                    step: 50.0,
                },
                value: SettingValue::Float(settings.move_speed),
            },
            MenuRow::Adjust {
                key: "fov".into(),
                label: "Field of view".into(),
                control: Control::Slider {
                    min: 40.0,
                    max: 110.0,
                    step: 1.0,
                },
                value: SettingValue::Float(settings.fov),
            },
        ],
        MenuPage::Quality => vec![
            MenuRow::Back,
            MenuRow::Adjust {
                key: "quality_preset".into(),
                label: "Quality preset".into(),
                control: Control::Choice {
                    options: &["Low", "Medium", "High", "Ultra"],
                },
                value: SettingValue::Choice(renderer.quality().index()),
            },
            MenuRow::Adjust {
                key: "dynamic_res".into(),
                label: "Dynamic resolution".into(),
                control: Control::Toggle,
                value: SettingValue::Bool(renderer.dynamic_resolution),
            },
            MenuRow::Adjust {
                key: "resolution_scale".into(),
                label: "Resolution scale".into(),
                control: Control::Slider {
                    min: 0.5,
                    max: 1.0,
                    step: 0.05,
                },
                value: SettingValue::Float(renderer.resolution_scale()),
            },
        ],
        MenuPage::Group(id) => {
            let mut rows = vec![MenuRow::Back];
            if let Some(group) = settings.registry.group(id) {
                for row in group.rows() {
                    rows.push(MenuRow::Adjust {
                        key: row.key.to_string(),
                        label: row.label.to_string(),
                        control: row.control,
                        value: row.value,
                    });
                }
            }
            rows
        }
    }
}

/// The page's title.
fn menu_title(page: &MenuPage) -> &'static str {
    match page {
        MenuPage::Main => "PAUSED",
        MenuPage::Controls => "CONTROLS",
        MenuPage::Quality => "QUALITY",
        MenuPage::Group("audio") => "AUDIO",
        MenuPage::Group("video") => "VIDEO",
        MenuPage::Group(_) => "SETTINGS",
    }
}

/// The row height every page lays out on.
const MENU_ROW_H: f32 = 34.0;

/// Extra panel height below the last row for the wrapped footer hint.
const MENU_FOOTER_H: f32 = 64.0;

/// The panel height for `rows` rows, footer included. `menu_panel`,
/// `menu_hit` and `draw_menu` all size from this one helper, so the drawn
/// panel, the click bounds and the footer strip can never drift apart.
fn menu_panel_height(rows: usize) -> f32 {
    MENU_ROW_H * rows as f32 + 84.0 + MENU_FOOTER_H
}

/// The footer hint drawn (wrapped) under the rows, per page.
fn menu_footer(page: &MenuPage) -> &'static str {
    match page {
        MenuPage::Main => "Click a row to change it. ESC resumes.",
        _ => "Click the left half to decrease, the right half to increase.",
    }
}

/// The menu panel's rectangle, sized to the rows it holds.
fn menu_panel(w: f32, h: f32, rows: usize) -> (f32, f32, f32, f32) {
    let pw = (w * 0.36).clamp(300.0, 560.0);
    let ph = menu_panel_height(rows).min(h - 24.0);
    ((w - pw) * 0.5, (h - ph) * 0.5, pw, ph)
}

/// The y of the first row.
fn menu_first(py: f32) -> f32 {
    py + 56.0
}

/// Where a click landed: a row index, or None outside the panel.
///
/// On a slider or choice row the x tells the caller which half was hit, so one
/// click can mean "raise" or "lower" without a drag.
fn menu_hit(pos: (f32, f32), w: f32, h: f32, rows: usize) -> Option<(usize, f32)> {
    let (px, py, pw, _ph) = menu_panel(w, h, rows);
    if pos.0 < px || pos.0 > px + pw || pos.1 < py || pos.1 > py + menu_panel_height(rows) {
        return None;
    }
    let first = menu_first(py);
    if pos.1 < first || pos.1 > first + rows as f32 * MENU_ROW_H {
        return None;
    }
    let row = ((pos.1 - first) / MENU_ROW_H) as usize;
    // Normalised position across the row: 0 at the left edge, 1 at the right.
    Some((row, (pos.0 - px) / pw))
}

/// Format a setting's value for display.
fn format_value(control: &Control, value: &SettingValue) -> String {
    match (control, value) {
        (Control::Toggle, SettingValue::Bool(b)) => {
            if *b {
                "on".into()
            } else {
                "off".into()
            }
        }
        (Control::Slider { min, max, .. }, SettingValue::Float(v)) => {
            let span = max - min;
            format!("{:.2}  ({}%)", v, ((v - min) / span * 100.0).round() as i32)
        }
        (Control::Choice { options }, SettingValue::Choice(i)) => {
            options.get(*i).copied().unwrap_or("?").to_string()
        }
        _ => "?".into(),
    }
}

/// Draw the ESC menu for the page that is open.
fn draw_menu(
    cmds: &mut OverlayCmds,
    mouse: (f32, f32),
    page: &MenuPage,
    settings: &Settings,
    preset: Preset,
    renderer: &Renderer,
) {
    let (w, h) = (cmds.width(), cmds.height());
    let rows = menu_rows(page, settings, renderer);
    let (px, py, pw, _ph) = menu_panel(w, h, rows.len());

    // Dim everything behind the panel so the menu reads as modal.
    cmds.rect(0.0, 0.0, w, h, [0.0, 0.0, 0.0, 0.55]);
    cmds.rect(
        px,
        py,
        pw,
        menu_panel_height(rows.len()),
        [0.10, 0.11, 0.14, 0.96],
    );
    cmds.rect_outline(
        px,
        py,
        pw,
        menu_panel_height(rows.len()),
        1.5,
        [0.45, 0.50, 0.60, 1.0],
    );

    let scale = 2.0f32;
    cmds.text_centered(
        px + pw * 0.5,
        py + 22.0,
        menu_title(page),
        scale,
        [0.95, 0.97, 1.0, 1.0],
        1.4,
    );

    let first = menu_first(py);
    for (i, row) in rows.iter().enumerate() {
        let y = first + i as f32 * MENU_ROW_H;
        let inside =
            mouse.0 >= px && mouse.0 <= px + pw && mouse.1 >= y && mouse.1 <= y + MENU_ROW_H;
        if inside {
            cmds.rect(px + 10.0, y, pw - 20.0, MENU_ROW_H, [0.28, 0.34, 0.46, 0.9]);
        }
        let bright = [1.0, 1.0, 1.0, 1.0];
        match row {
            MenuRow::Back => {
                cmds.text(
                    px + 22.0,
                    y + 8.0,
                    "< Back",
                    scale,
                    if inside {
                        bright
                    } else {
                        [0.70, 0.76, 0.88, 1.0]
                    },
                    1.4,
                );
            }
            MenuRow::Resume => {
                cmds.text(
                    px + 22.0,
                    y + 8.0,
                    "Resume",
                    scale,
                    if inside {
                        bright
                    } else {
                        [0.55, 0.95, 0.70, 1.0]
                    },
                    1.4,
                );
            }
            MenuRow::Preset => {
                cmds.text(
                    px + 22.0,
                    y + 8.0,
                    &format!("Preset   {}", preset_name(preset)),
                    scale,
                    if inside {
                        bright
                    } else {
                        [0.92, 0.94, 1.0, 1.0]
                    },
                    1.4,
                );
            }
            MenuRow::Quit => {
                cmds.text(
                    px + 22.0,
                    y + 8.0,
                    "Quit",
                    scale,
                    if inside {
                        bright
                    } else {
                        [1.0, 0.65, 0.60, 1.0]
                    },
                    1.4,
                );
            }
            MenuRow::Open(_, label) => {
                cmds.text(
                    px + 22.0,
                    y + 8.0,
                    &format!("{label}   >"),
                    scale,
                    if inside {
                        bright
                    } else {
                        [0.92, 0.94, 1.0, 1.0]
                    },
                    1.4,
                );
            }
            MenuRow::Adjust {
                label,
                control,
                value,
                ..
            } => {
                cmds.text(
                    px + 22.0,
                    y + 8.0,
                    label,
                    scale,
                    if inside {
                        bright
                    } else {
                        [0.92, 0.94, 1.0, 1.0]
                    },
                    1.4,
                );
                let shown = format_value(control, value);
                cmds.text_right(
                    px + pw - 22.0,
                    y + 8.0,
                    &shown,
                    scale,
                    [0.70, 0.86, 1.0, 1.0],
                    1.2,
                );
                if inside {
                    // Hint that the row is adjustable by clicking its halves.
                    cmds.text(
                        px + pw * 0.5 - 30.0,
                        y + 8.0,
                        "<",
                        scale,
                        [0.55, 0.62, 0.75, 1.0],
                        1.4,
                    );
                    cmds.text(
                        px + pw * 0.5 + 22.0,
                        y + 8.0,
                        ">",
                        scale,
                        [0.55, 0.62, 0.75, 1.0],
                        1.4,
                    );
                }
            }
        }
    }

    // Wrapped footer hint under the rows, inside the panel's footer strip
    // (`menu_panel_height` reserves MENU_FOOTER_H for it; clicks there hit
    // no row — `menu_hit` still bounds rows to the strip above it).
    let footer_y = first + rows.len() as f32 * MENU_ROW_H + 10.0;
    cmds.text_wrapped(
        px + 16.0,
        footer_y,
        pw - 32.0,
        menu_footer(page),
        1.3,
        [0.62, 0.68, 0.80, 1.0],
        1.0,
        Align::Center,
    );
}

/// The engine's name for a preset, for the menu label.
fn preset_name(p: Preset) -> &'static str {
    match p {
        Preset::Wide => "wide",
        Preset::Pool => "pool",
        Preset::Colonnade => "colonnade",
        Preset::Overlay => "overlay",
        Preset::Landscape => "landscape",
    }
}

fn draw_overlay_commands(cmds: &mut OverlayCmds, engine: &Engine, demo: &Demo) {
    let width = cmds.width();
    let height = cmds.height();
    let vp = engine.camera.view_proj();
    let grid_color = [0.20, 0.85, 0.95, 0.30];
    let light_color = [1.0, 0.55, 0.20, 0.85];
    let frustum_color = [0.95, 0.30, 0.85, 0.80];
    let text_color = [0.95, 0.97, 1.0, 0.95];

    // The cluster grid: one line per tile, across the whole screen.
    let tiles = demo.grid.settings.xy_tiles as f32;
    for i in 0..=tiles as u32 {
        let x = width * i as f32 / tiles;
        let y = height * i as f32 / tiles;
        overlay_line(cmds, x, 0.0, x, height, 1.0, grid_color);
        overlay_line(cmds, 0.0, y, width, y, 1.0, grid_color);
    }

    // The light radii, projected into screen space.
    let p11 = Vec3::new(vp.at(1, 0), vp.at(1, 1), vp.at(1, 2)).length();
    for light in &demo.lights {
        let clip = vp.transform_point4(light.position);
        if clip.w <= 1e-4 {
            continue;
        }
        let Some((cx, cy)) = project(vp, width, height, light.position) else {
            continue;
        };
        let radius = light.radius * p11 / clip.w * 0.5 * height;
        if radius > 2.0 {
            overlay_circle(cmds, cx, cy, radius, 1.5, light_color);
        }
    }

    // The camera frustum: the near and far rectangles and the four edges between
    // them, drawn from the camera's own basis.
    let tan = (engine.camera.fov_y * 0.5).tan();
    let dir = engine.camera.dir();
    let right = engine.camera.right();
    let up = engine.camera.up();
    let corner = |d: f32, sx: f32, sy: f32| {
        engine.camera.eye
            + dir * d
            + right * (sx * d * tan * engine.camera.aspect)
            + up * (sy * d * tan)
    };
    let near = [
        corner(engine.camera.near, -1.0, -1.0),
        corner(engine.camera.near, 1.0, -1.0),
        corner(engine.camera.near, 1.0, 1.0),
        corner(engine.camera.near, -1.0, 1.0),
    ];
    let far = [
        corner(engine.camera.far, -1.0, -1.0),
        corner(engine.camera.far, 1.0, -1.0),
        corner(engine.camera.far, 1.0, 1.0),
        corner(engine.camera.far, -1.0, 1.0),
    ];
    for ring in [near, far] {
        for i in 0..4 {
            let a = ring[i];
            let b = ring[(i + 1) % 4];
            if let (Some(p), Some(q)) =
                (project(vp, width, height, a), project(vp, width, height, b))
            {
                overlay_line(cmds, p.0, p.1, q.0, q.1, 1.5, frustum_color);
            }
        }
    }
    for i in 0..4 {
        if let (Some(p), Some(q)) = (
            project(vp, width, height, near[i]),
            project(vp, width, height, far[i]),
        ) {
            overlay_line(cmds, p.0, p.1, q.0, q.1, 1.5, frustum_color);
        }
    }

    // The text block: every measurement the evidence line reports.
    let c = &engine.caps;
    let mut y = height - 12.0;
    let line = |cmds: &mut OverlayCmds, y: f32, s: &str| {
        cmds.text_shadowed(12.0, y, s, 1.0, text_color, 0.0);
        y - 12.0
    };
    y = line(
        cmds,
        y,
        &format!(
            "caps ray_tracing={} ray_query={} mesh_shaders={} adapter={}",
            c.ray_tracing_pipelines, c.ray_query, c.mesh_shaders, c.adapter_name
        ),
    );
    y = line(
        cmds,
        y,
        &format!(
            "reflections={} shadows=ortho {}x{} {} single_map (overlay diag)",
            demo.reflection_path,
            engine.renderer.shadow_size(),
            engine.renderer.shadow_size(),
            if engine.renderer.shadows_enabled {
                "on"
            } else {
                "off"
            },
        ),
    );
    y = line(
        cmds,
        y,
        &format!(
            "meshlets={} meshlets_visible={} light_grid={} light_marked={} light_pairs={}",
            demo.meshlet_count,
            demo.visible_clusters,
            demo.grid.cluster_count(),
            demo.light_clusters,
            demo.light_pairs
        ),
    );
    y = line(
        cmds,
        y,
        &format!(
            "particles embers={} dust={} anim={} blend={:.2}",
            demo.embers_alive_cached(),
            demo.last_dust,
            demo.clip_name,
            demo.animator.blend
        ),
    );
    let _ = line(
        cmds,
        y,
        &format!(
            "physics bodies={} colliders={}",
            demo.body_count, demo.collider_count
        ),
    );
}

// ---- evidence printing ---------------------------------------------------

fn print_capabilities(engine: &Engine) {
    let c = &engine.caps;
    println!(
        "demo: caps ray_tracing={} ray_query={} mesh_shaders={} compute={} int64={} adapter={} device={} backend={}",
        c.ray_tracing_pipelines,
        c.ray_query,
        c.mesh_shaders,
        c.compute,
        c.shader_int64,
        c.adapter_name,
        c.device_type,
        c.backend
    );
}

/// `shadow_size` is the renderer's live shadow map edge — a quality preset
/// can shrink it, so the evidence names the map the shadows actually come
/// from, not a constant. `shadows_on` is the renderer's live toggle
/// (`video.shadows`): with it off the map exists but no frame samples it.
fn print_paths(demo: &Demo, shadow_size: u32, shadows_on: bool) {
    println!(
        "demo: reflections={} shadows=ortho({}x{},{})",
        demo.reflection_path,
        shadow_size,
        shadow_size,
        if shadows_on { "on" } else { "off" },
    );
}

fn print_scene_nodes(engine: &Engine, args: &Args) {
    if args.save_scene.is_none() && args.load_scene.is_none() {
        return;
    }
    let mut nodes = engine.scene.nodes();
    nodes.sort_by_key(|a| engine.scene.name(*a));
    for node in nodes {
        let p = engine.scene.position(node);
        println!(
            "demo: scene_node name={} pos={:.3},{:.3},{:.3}",
            engine.scene.name(node),
            p.x,
            p.y,
            p.z
        );
    }
}

/// The landscape evidence's post chain, in the order the passes run. It reads
/// the renderer's live knobs, not the demo's `PostSettings`: a `--quality`
/// preset applied after the scene preset can switch ssao/ssr/taa off, and the
/// evidence must name the chain the frame actually runs.
fn landscape_post_chain(renderer: &Renderer) -> String {
    let mut parts: Vec<&'static str> = Vec::new();
    if renderer.ssao_enabled {
        parts.push("ssao");
    }
    if renderer.ssr_enabled {
        parts.push("ssr");
    }
    if renderer.taa_enabled {
        parts.push("taa");
    }
    if renderer.dof_enabled {
        parts.push("dof");
    }
    if renderer.bloom_iterations > 0 {
        parts.push("bloom");
    }
    if renderer.fxaa_enabled {
        parts.push("fxaa");
    }
    if parts.is_empty() {
        String::from("off")
    } else {
        parts.join("+")
    }
}

/// The per-second and final evidence line.
fn print_evidence(
    demo: &mut Demo,
    renderer: &Renderer,
    frames: u32,
    sim_time: f32,
    avg_ms: f64,
    worst_ms: f32,
    tag: &str,
) {
    let shadow_size = renderer.shadow_size();
    if let Some(land) = &demo.landscape {
        println!(
            "demo: {tag}=landscape models=trees/{} rocks/{} grass/{} bushes/{} tree_verts/{} water=on mountains=no post={} lights={} frames={} sim={:.2}s avg={avg_ms:.3}ms worst={worst_ms:.3}ms",
            land.models.trees,
            land.models.rocks,
            land.models.grass,
            land.models.bushes,
            land.models.tree_vert_budget,
            landscape_post_chain(renderer),
            demo.lights.len(),
            frames,
            sim_time,
        );
        return;
    }
    // The authoritative ember count first: on the GPU path this is the
    // once-per-evidence-line readback (and it refreshes the cache the
    // overlay reads).
    let embers = demo.embers_alive();
    println!(
        "demo: {tag}={}s reflections={} shadows=ortho({}x{},{}) particles={} embers={} dust={} anim=banner {} skinning={} blend={:.3} physics bodies={} colliders={} meshlets={} meshlets_visible={} light_grid={} light_marked={} light_pairs={} frames={} sim={:.2}s avg={avg_ms:.3}ms worst={worst_ms:.3}ms post={}",
        sim_time,
        demo.reflection_path,
        shadow_size,
        shadow_size,
        if renderer.shadows_enabled {
            "on"
        } else {
            "off"
        },
        demo.particle_path,
        embers,
        demo.last_dust,
        demo.clip_name,
        demo.skin_path,
        demo.animator.blend,
        demo.body_count,
        demo.collider_count,
        demo.meshlet_count,
        demo.visible_clusters,
        demo.grid.cluster_count(),
        demo.light_clusters,
        demo.light_pairs,
        frames,
        sim_time,
        if demo.no_post {
            "off"
        } else if demo.post.dof_enabled && demo.post.fxaa_enabled {
            "dof+bright+blur+composite+fxaa"
        } else if demo.post.dof_enabled {
            "dof+bright+blur+composite"
        } else if demo.post.fxaa_enabled {
            "bright+blur+composite+fxaa"
        } else {
            "bright+blur+composite"
        },
    );
}

fn print_profiler(profiler: &Profiler) {
    let mut names: Vec<&'static str> = profiler.samples().iter().map(|s| s.name).collect();
    names.sort_unstable();
    names.dedup();
    let parts: Vec<String> = names
        .iter()
        .map(|n| {
            let peak = profiler
                .samples()
                .iter()
                .filter(|s| s.name == *n)
                .map(|s| s.ms)
                .fold(0.0f32, f32::max);
            format!("{n} avg={:.3}ms peak={peak:.3}ms", profiler.average(n))
        })
        .collect();
    println!("demo: profiler {}", parts.join(" | "));
}

fn print_final(demo: &Demo) {
    if let Some(land) = &demo.landscape {
        println!(
            "demo: final landscape models=trees/{} rocks/{} grass/{} bushes/{} tree_verts/{} water=on peak_scope={:.3}ms",
            land.models.trees,
            land.models.rocks,
            land.models.grass,
            land.models.bushes,
            land.models.tree_vert_budget,
            demo.profiler.peak(),
        );
        return;
    }
    let settled: Vec<String> = demo.settled.iter().map(|z| format!("{z:.1}")).collect();
    let tonemap = match demo.post.tonemap {
        Tonemap::Reinhard => "reinhard",
        Tonemap::ACES => "aces",
        Tonemap::Filmic => "filmic",
    };
    println!(
        "demo: final settled=[{}] reflection_hits={}/{} tonemap={} exposure={:.2} bloom={:.2} vignette={:.2} peak_scope={:.3}ms",
        settled.join(","),
        demo.reflection_hits,
        demo.reflection_samples,
        tonemap,
        demo.post.exposure,
        demo.post.bloom_intensity,
        demo.post.vignette,
        demo.profiler.peak(),
    );
}

// ---- the frame loop ------------------------------------------------------

fn demo_system(state: Arc<Mutex<Demo>>) -> impl Fn(&mut World, f32, &mut Scheduler) + Send + Sync {
    move |_world: &mut World, dt: f32, _sched: &mut Scheduler| {
        state.lock().unwrap().simulate(dt);
    }
}

/// Point the camera at one of the fixed presets.
fn apply_preset(engine: &mut Engine, preset: Preset) {
    let (eye, target) = preset.pose();
    let dir = (target - eye).normalized();
    let (yaw, pitch) = dir.to_angles();
    engine.camera = Camera::new(eye, yaw, pitch, engine.width as f32 / engine.height as f32);
}

/// Run one frame's simulation, upload and draw, timing each half.
fn run_frame(
    engine: &mut Engine,
    state: &Arc<Mutex<Demo>>,
    overlay: Option<&mut Overlay>,
    with_overlay: bool,
) {
    let mut s = state.lock().unwrap();
    let mut profiler = std::mem::replace(&mut s.profiler, Profiler::new());
    profiler.begin(s.frame);
    {
        let _upload = ProfileScope::new(&mut profiler, "upload");
        if s.landscape.is_none() {
            s.upload_columns(engine);
            s.upload_banners(engine);
            s.upload_particles(engine);
            s.upload_props(engine);
            s.cull_and_measure(engine);
        }
    }
    let view = s.scene_view(engine);
    let render_ms = {
        let _render = ProfileScope::new(&mut profiler, "render");
        let t = Instant::now();
        engine.render_view(view);
        t.elapsed().as_secs_f32() * 1000.0
    };
    profiler.scope("render", render_ms);
    if with_overlay && let Some(overlay) = overlay {
        let _o = ProfileScope::new(&mut profiler, "overlay");
        overlay.begin(engine.width as f32, engine.height as f32);
        draw_overlay_commands(overlay, engine, &s);
        let target = engine.renderer.offscreen_view();
        overlay.draw(&mut engine.renderer, &target);
    }
    profiler.end();
    s.frame += 1;
    s.profiler = profiler;
}

/// Run N frames offscreen, write the screenshot and print the evidence.
fn run_offscreen(args: &Args) {
    let mut engine = Engine::new(None, None, args.width, args.height, STEP, 2);
    engine.renderer.ensure_offscreen();
    let demo = Demo::new(&mut engine, args);
    apply_preset(&mut engine, args.preset);
    // The quality preset goes last: an explicit `--quality` wins over the
    // scene preset's own post knobs.
    if let Some(q) = args.quality {
        engine.renderer.set_quality(q);
    }
    if let Some(path) = &args.load_scene {
        match engine.load_scene(path) {
            Ok(()) => println!(
                "demo: scene_loaded nodes={} path={path}",
                engine.scene.nodes().len()
            ),
            Err(e) => fail(&format!("load-scene: {e}")),
        }
    }
    if let Some(path) = &args.save_scene {
        match engine.save_scene(path) {
            Ok(()) => println!(
                "demo: scene_saved nodes={} path={path}",
                engine.scene.nodes().len()
            ),
            Err(e) => fail(&format!("save-scene: {e}")),
        }
    }
    print_scene_nodes(&engine, args);
    print_capabilities(&engine);
    print_paths(
        &demo,
        engine.renderer.shadow_size(),
        engine.renderer.shadows_enabled,
    );

    let state = Arc::new(Mutex::new(demo));
    engine
        .world
        .schedule_system("demo", vec![], demo_system(Arc::clone(&state)));
    if args.fps {
        // The scripted first-person run: the terrain colliders and the
        // capsule are built inside, and the evidence line is the proof —
        // the exit code is staked on it, walk's contract.
        let outcome = fps::run_offscreen(&mut engine, &state, args.frames);
        if let Some(path) = &args.screenshot {
            ensure_parent(path);
            engine
                .write_screenshot(path)
                .unwrap_or_else(|e| fail(&format!("screenshot: {e}")));
        }
        let ok = outcome.moved > 200.0 && outcome.grounded;
        println!(
            "demo: fps moved={:.1} ups grounded={} frames={} evidence={}",
            outcome.moved,
            outcome.grounded,
            outcome.frames,
            if ok { "ok" } else { "insufficient" }
        );
        if !ok {
            std::process::exit(1);
        }
        return;
    }
    let mut overlay = (args.preset == Preset::Overlay).then(|| Overlay::new(&engine.renderer));

    let mut sim_time = 0.0f32;
    let mut next_evidence = 1.0f32;
    let mut total_ms = 0.0f64;
    let mut worst_ms = 0.0f32;
    let mut done = 0u32;
    let frames = args.frames;
    for _ in 0..frames {
        let t0 = Instant::now();
        engine.simulate(STEP);
        sim_time += STEP;
        run_frame(
            &mut engine,
            &state,
            overlay.as_mut(),
            args.preset == Preset::Overlay,
        );
        done += 1;
        {
            let mut s = state.lock().unwrap();
            if sim_time >= next_evidence {
                print_evidence(
                    &mut s,
                    &engine.renderer,
                    done,
                    sim_time,
                    total_ms / f64::from(done),
                    worst_ms,
                    "t",
                );
                next_evidence += 1.0;
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_ms += ms;
        worst_ms = worst_ms.max(ms as f32);
    }

    if let Some(path) = &args.screenshot {
        ensure_parent(path);
        engine
            .write_screenshot(path)
            .unwrap_or_else(|e| fail(&format!("screenshot: {e}")));
    }
    let mut s = state.lock().unwrap();
    print_evidence(
        &mut s,
        &engine.renderer,
        frames,
        sim_time,
        total_ms / f64::from(frames),
        worst_ms,
        "final",
    );
    print_profiler(&s.profiler);
    print_final(&s);
}

// ---- the windowed application --------------------------------------------

struct App {
    engine: Option<Engine>,
    state: Option<Arc<Mutex<Demo>>>,
    overlay: Option<Overlay>,
    args: Args,
    sim_time: f32,
    next_evidence: f32,
    /// Frames drawn, and the average and worst tick in milliseconds.
    frames: u32,
    total_ms: f64,
    worst_ms: f32,
    paused: bool,
    grid_on: bool,
    overlay_on: bool,
    preset: Preset,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_dist: f32,
    orbit_target: Vec3,
    /// Where the orbit state is heading. Input writes these and the live values
    /// ease toward them each frame, so the camera glides instead of snapping
    /// one-to-one with the mouse.
    want_yaw: f32,
    want_pitch: f32,
    want_dist: f32,
    want_target: Vec3,
    /// True while the cursor is captured for mouse-look. ESC releases it.
    captured: bool,
    /// True while the ESC menu is open. While it is open the mouse is free and
    /// the movement keys do nothing.
    menu_open: bool,
    /// Set by the menu's Quit row. Only the event loop can leave the loop, so
    /// the row raises this and `about_to_wait` acts on it.
    quit: bool,
    /// The engine's settings. The demo owns the instance; the engine defines
    /// what is in it and what the ranges are.
    settings: rusty::settings::Settings,
    /// Whether a settings-save failure has already been reported on stderr;
    /// [`App::persist_settings`] reports only the first one per run.
    settings_error_reported: bool,
    /// Which page the ESC menu is showing.
    menu_page: MenuPage,
    /// The camera mode: the orbit rig, or the first-person player (F on the
    /// landscape preset).
    mode: fps::Mode,
    /// The FPS state while [`fps::Mode::Fps`]: the capsule on the terrain.
    /// Survives a toggle back to orbit, so re-entering resumes in place; the
    /// terrain colliders stay in the physics world.
    fps_state: Option<fps::Fps>,
}

/// Apply the registry's `audio.volume` (master volume) to the engine's
/// audio backend. This is the one audio row the built-in mixer
/// understands: `audio.sfx`, `audio.music` and `audio.output` (and
/// `audio.muted`) stay registry-only — the mixer has a single master
/// volume and no per-bus or output-device routing.
fn apply_audio_volume(settings: &Settings, engine: &mut Engine) {
    if let Some(SettingValue::Float(volume)) = settings.registry.get("audio.volume") {
        engine.audio.set_volume(volume);
    }
}

/// The MSAA sample count the windowed engine is created with: the
/// `video.msaa` row from the loaded settings (4 when the registry has no
/// video page). MSAA is fixed at engine creation
/// ([`Engine::new_with_msaa`]) — the engine validates the count (1/2/4,
/// anything else falls back to 4), so a menu change to `video.msaa`
/// persists to the settings file and takes effect on the next launch,
/// never mid-run.
fn engine_msaa(settings: &Settings) -> u32 {
    settings.video().map_or(4, |v| v.msaa)
}

/// The windowed app's starting settings: the `--settings` file when one was
/// given and loads cleanly, the defaults otherwise. A missing or invalid
/// file degrades to the defaults with a note on stderr — a bad settings
/// file must not stop the app from opening.
fn initial_settings(path: Option<&str>) -> Settings {
    let Some(path) = path else {
        return Settings::default();
    };
    match load_settings(path) {
        Ok(settings) => settings,
        Err(e) => {
            eprintln!("{NAME}: {e}; keeping default settings");
            Settings::default()
        }
    }
}

/// Save settings to `path` best-effort: a write failure is reported on
/// stderr once per run (`error_reported` latches), never panics — quitting
/// or tweaking a menu row must not crash because a disk is full or a
/// directory went away.
fn save_settings_best_effort(settings: &Settings, path: &str, error_reported: &mut bool) {
    if let Err(e) = save_settings(path, settings)
        && !*error_reported
    {
        eprintln!("{NAME}: {e}");
        *error_reported = true;
    }
}

impl App {
    /// Act on the menu row a click landed on.
    fn menu_click(&mut self, pos: (f32, f32)) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let (w, h) = (engine.width as f32, engine.height as f32);
        let rows = menu_rows(&self.menu_page, &self.settings, &engine.renderer);
        let Some((row, fx)) = menu_hit(pos, w, h, rows.len()) else {
            // A click outside the panel resumes.
            self.capture_cursor();
            return;
        };
        // Left of the row's middle lowers a value, right of it raises one.
        let dir = if fx < 0.5 { -1.0 } else { 1.0 };

        match &rows[row] {
            MenuRow::Back => self.menu_page = MenuPage::Main,
            MenuRow::Resume => self.capture_cursor(),
            MenuRow::Quit => self.quit = true,
            MenuRow::Preset => {
                let next = match self.preset {
                    Preset::Wide => Preset::Pool,
                    Preset::Pool => Preset::Colonnade,
                    Preset::Colonnade => Preset::Wide,
                    Preset::Overlay => Preset::Wide,
                    // The menu cycles cameras; the landscape scene is a
                    // CLI-startup choice, like the overlay preset.
                    Preset::Landscape => Preset::Wide,
                };
                self.preset = next;
                apply_preset(engine, next);
                let (eye, target) = next.pose();
                self.orbit_target = target;
                self.want_target = target;
                self.orbit_dist = (eye - target).length();
                self.want_dist = self.orbit_dist;
                let (yaw, pitch) = (target - eye).normalized().to_angles();
                self.orbit_yaw = yaw;
                self.want_yaw = yaw;
                self.orbit_pitch = pitch;
                self.want_pitch = pitch;
            }
            MenuRow::Open(page, _) => self.menu_page = page.clone(),
            MenuRow::Adjust { key, control, .. } => {
                self.adjust_setting(key, control, dir);
            }
        }
    }

    /// Apply one click to one setting.
    ///
    /// A toggle flips, a choice cycles, and a slider moves by its step in the
    /// direction the click landed. Keys the engine does not know are ignored
    /// rather than panicking, so a group can add rows the demo has no binding
    /// for and the menu still draws them.
    fn adjust_setting(&mut self, key: &str, control: &Control, dir: f32) {
        match key {
            // The Quality page's three keys live on the renderer, not the
            // registry: the preset cycles, the toggle flips, the slider moves
            // by the menu's step. Each write goes through the renderer's
            // setter, so a scale move recreates the internal targets.
            "quality_preset" => {
                if let Some(engine) = self.engine.as_mut() {
                    let n = QualityPreset::ALL.len() as i64;
                    let cur = engine.renderer.quality().index() as i64;
                    let next = (cur + dir as i64).rem_euclid(n) as usize;
                    engine.renderer.set_quality(QualityPreset::from_index(next));
                }
            }
            "dynamic_res" => {
                if let Some(engine) = self.engine.as_mut() {
                    engine.renderer.dynamic_resolution = !engine.renderer.dynamic_resolution;
                }
            }
            "resolution_scale" => {
                if let Some(engine) = self.engine.as_mut() {
                    let s = engine.renderer.resolution_scale() + dir * 0.05;
                    engine.renderer.set_resolution_scale(s);
                }
            }
            "mouse_sensitivity" => {
                let step = dir * 0.0001;
                self.settings.mouse_sensitivity =
                    (self.settings.mouse_sensitivity + step).clamp(0.0001, 0.0040);
            }
            "invert_y" => self.settings.invert_y = !self.settings.invert_y,
            "move_speed" => {
                self.settings.move_speed =
                    (self.settings.move_speed + dir * 50.0).clamp(100.0, 2000.0);
            }
            "fov" => {
                self.settings.fov = (self.settings.fov + dir * 1.0).clamp(40.0, 110.0);
            }
            _ => {
                // Anything the registry knows about goes through its own setter,
                // which refuses a value it does not understand.
                let value = match control {
                    Control::Toggle => match self.settings.registry.get(key) {
                        Some(SettingValue::Bool(b)) => SettingValue::Bool(!b),
                        _ => return,
                    },
                    Control::Slider { min, max, step } => {
                        let current = match self.settings.registry.get(key) {
                            Some(SettingValue::Float(v)) => v,
                            _ => return,
                        };
                        let s = if *step > 0.0 {
                            *step
                        } else {
                            (max - min) / 20.0
                        };
                        SettingValue::Float((current + dir * s).clamp(*min, *max))
                    }
                    Control::Choice { options } => {
                        let n = options.len();
                        if n == 0 {
                            return;
                        }
                        let current = match self.settings.registry.get(key) {
                            Some(SettingValue::Choice(i)) => i,
                            _ => 0,
                        };
                        let next = (current as i64 + dir as i64).rem_euclid(n as i64) as usize;
                        SettingValue::Choice(next)
                    }
                };
                self.settings.registry.set(key, value);
                // `audio.volume` reaches the mixer; the other audio rows
                // stay registry-only (see `apply_audio_volume`).
                if key == "audio.volume"
                    && let Some(engine) = self.engine.as_mut()
                {
                    apply_audio_volume(&self.settings, engine);
                }
                // `video.vsync`/`video.fullscreen` reach the engine's window
                // policy and `video.shadows` the renderer's shadow toggle,
                // windowed only: an offscreen adjust must not change
                // engine state (or the evidence), only the registry value.
                // `video.msaa` is not here on purpose: the sample count is
                // fixed at engine creation, so the row change persists and
                // takes effect on the next launch.
                if matches!(key, "video.vsync" | "video.fullscreen" | "video.shadows") {
                    let windowed = self
                        .engine
                        .as_ref()
                        .is_some_and(|engine| engine.window.is_some());
                    if windowed && let Some(engine) = self.engine.as_mut() {
                        engine.apply_video_settings(&self.settings);
                    }
                }
            }
        }
        self.persist_settings();
    }

    /// Save the settings to the `--settings` path, windowed only.
    ///
    /// `adjust_setting` is shared with the offscreen tests, whose engine has
    /// no window; the `window.is_some()` guard keeps the offscreen path
    /// byte-identical (no file I/O). A write error is reported on stderr
    /// once (see [`save_settings_best_effort`]).
    fn persist_settings(&mut self) {
        if !self.engine.as_ref().is_some_and(|e| e.window.is_some()) {
            return;
        }
        if let Some(path) = self.args.settings.clone() {
            save_settings_best_effort(&self.settings, &path, &mut self.settings_error_reported);
        }
    }

    /// Capture the cursor for mouse-look.
    fn capture_cursor(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        // The grab + visibility are the engine's window policy
        // (`Locked`, not `Confined` — unimplemented on macOS).
        engine.set_cursor_captured(true);
        self.captured = true;
        self.menu_open = false;
    }

    /// Release the cursor and open the menu.
    fn release_cursor(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        engine.set_cursor_captured(false);
        self.captured = false;
        self.menu_open = true;
    }

    /// Orbit, pan, zoom, fly and the toggles, read from one frame of input.
    fn frame_input(&mut self) {
        // The input snapshot first: an immutable borrow that ends before the
        // `&mut self` toggle helpers below run, so F can act on the app.
        let input = match self.engine.as_ref() {
            Some(engine) => engine.input_state().clone(),
            None => return,
        };

        // F toggles the first-person player on the landscape preset (the
        // terrain is the collider); the menu owns the keys while it is open.
        if input.was_pressed(Key::F) && !self.menu_open && self.landscape_present() {
            self.toggle_fps();
            return;
        }

        let Some(engine) = self.engine.as_mut() else {
            return;
        };

        // ESC toggles between mouse-look and the menu. It is handled before
        // anything else so the menu can always be reached.
        // ESC always pauses. Toggling instead meant that pressing ESC before
        // the first click *captured* the cursor — hiding it and showing no menu,
        // which reads as the menu being broken. Pausing is the one action a
        // player reaches for, so it must work from any state; resuming is what
        // a click is for.
        if input.was_pressed(Key::Escape) {
            if self.mode == fps::Mode::Fps {
                // walk's semantics: ESC releases the grab and stays in the
                // player mode — no menu — until F returns to orbit.
                self.release_cursor();
                self.menu_open = false;
            } else {
                self.release_cursor();
            }
            return;
        }

        if self.mode == fps::Mode::Fps {
            // The player reads the input in `about_to_wait`; here a click
            // only recaptures the cursor, walk-style.
            if !self.captured && input.buttons_pressed.contains(&Button::Left) {
                self.capture_cursor();
            }
            return;
        }

        if self.menu_open {
            // The menu owns the mouse while it is open: no look, no movement.
            if input.buttons_pressed.contains(&Button::Left) {
                self.menu_click(input.mouse_position);
            }
            return;
        }

        if !self.captured {
            // A click recaptures the cursor and resumes mouse-look.
            if input.buttons_pressed.contains(&Button::Left) {
                self.capture_cursor();
            }
            return;
        }

        // Captured: the mouse points the camera. Movement is relative, so the
        // cursor itself is hidden and never moves.
        {
            let (dx, dy) = input.mouse_delta;
            let (dyaw, dpitch) = self.settings.look_delta(dx, dy);
            self.want_yaw += dyaw;
            self.want_pitch = (self.want_pitch + dpitch).clamp(-1.45, 1.45);
        }
        if input.scroll != 0.0 {
            self.want_dist =
                (self.want_dist * f32::mul_add(input.scroll, -0.1, 1.0)).clamp(120.0, 6000.0);
        }
        if input.was_pressed(Key::G) {
            self.grid_on = !self.grid_on;
            self.settings.grid = self.grid_on;
        }
        if input.was_pressed(Key::O) {
            self.overlay_on = !self.overlay_on;
            self.settings.overlay = self.overlay_on;
        }
        if input.was_pressed(Key::P) {
            self.paused = !self.paused;
        }
        for (key, preset) in [
            (Key::Num1, Preset::Wide),
            (Key::Num2, Preset::Pool),
            (Key::Num3, Preset::Colonnade),
        ] {
            if input.was_pressed(key) {
                self.preset = preset;
                apply_preset(engine, preset);
                let (eye, target) = preset.pose();
                self.orbit_target = target;
                self.orbit_dist = (eye - target).length();
                let (yaw, pitch) = (target - eye).normalized().to_angles();
                self.orbit_yaw = yaw;
                self.orbit_pitch = pitch;
                // A preset switch is a cut, not a move: snap both states so the
                // ease does not fly the camera across the scene.
                self.want_target = target;
                self.want_dist = self.orbit_dist;
                self.want_yaw = yaw;
                self.want_pitch = pitch;
            }
        }
        // Fly with WASD. It moves the orbit target rather than the eye directly:
        // writing the eye and then reconstructing the target from it
        // round-tripped through the same numbers and left the fly direction a
        // frame stale.
        if input.focused && self.captured {
            // FPS movement, not flight: forward and strafe live in the
            // horizontal plane, so looking at the sky and pressing W walks
            // rather than climbing. The forward vector is the look direction
            // with its pitch dropped, and right is the same vector rotated a
            // quarter turn in yaw.
            let forward = Vec3::from_angles(self.want_yaw, 0.0);
            let right = Vec3::from_angles(self.want_yaw + std::f32::consts::FRAC_PI_2, 0.0);
            let mut move_vec = Vec3::ZERO;
            if input.is_down(Key::W) {
                move_vec += forward;
            }
            if input.is_down(Key::S) {
                move_vec = move_vec - forward;
            }
            if input.is_down(Key::A) {
                move_vec = move_vec - right;
            }
            if input.is_down(Key::D) {
                move_vec += right;
            }
            // Vertical is a free-fly convenience rather than a jump: this demo
            // has no ground collision for the camera to stand on.
            if input.is_down(Key::Space) {
                move_vec += Vec3::Z;
            }
            if input.is_down(Key::LControl) {
                move_vec = move_vec - Vec3::Z;
            }
            if move_vec.length_sq() > 0.0 {
                let sprint = if input.is_down(Key::LShift) {
                    self.settings.sprint_multiplier
                } else {
                    1.0
                };
                self.want_target +=
                    move_vec.normalized() * self.settings.move_speed * sprint * STEP;
            }
        }

        // Ease the live state toward where the input wants it. The factor is
        // framerate-independent: at 60 fps it closes about a fifth of the
        // remaining distance per frame, and it closes the same fraction at any
        // other rate.
        let k = 1.0 - (-12.0 * STEP).exp();
        self.orbit_yaw += (self.want_yaw - self.orbit_yaw) * k;
        self.orbit_pitch += (self.want_pitch - self.orbit_pitch) * k;
        self.orbit_dist += (self.want_dist - self.orbit_dist) * k;
        self.orbit_target += (self.want_target - self.orbit_target) * k;

        let dir = Vec3::from_angles(self.orbit_yaw, self.orbit_pitch);
        let mut eye = self.orbit_target - dir * self.orbit_dist;
        // The terrain is single-sided: an eye below it sees sky through the
        // ground and the scatter reads as floating shards. Keep the orbit eye
        // above the heightfield by a margin.
        let terrain_z = self.state.as_ref().and_then(|s| {
            let guard = s.lock().unwrap();
            guard.landscape.as_ref().map(|l| l.hf.height(eye.x, eye.y))
        });
        if let Some(tz) = terrain_z {
            eye = clamp_eye_above(eye, tz, EYE_CLEAR);
        }
        engine.camera.eye = eye;
        engine.camera.yaw = self.orbit_yaw;
        engine.camera.pitch = self.orbit_pitch;
    }

    /// `.` steps exactly one frame while paused.
    fn step_one_frame(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let Some(state) = self.state.as_ref() else {
            return;
        };
        engine.simulate(STEP);
        self.sim_time += STEP;
        run_frame(engine, state, None, false);
    }

    /// True when the current scene carries the landscape heightfield — the
    /// FPS mode's collider source.
    fn landscape_present(&self) -> bool {
        self.state
            .as_ref()
            .is_some_and(|s| s.lock().unwrap().landscape.is_some())
    }

    /// Enter or leave the first-person player. Entering builds the terrain
    /// trimesh colliders once through the [`fps::build_terrain_colliders`]
    /// seam and spawns the capsule at the documented lake-edge point; leaving
    /// releases the cursor and restores the orbit camera — the orbit state
    /// was never touched, so it is exactly where it was. The capsule and the
    /// colliders survive the toggle, so re-entering resumes in place without
    /// rebuilding.
    fn toggle_fps(&mut self) {
        if self.mode == fps::Mode::Fps {
            self.release_cursor();
            self.menu_open = false;
            self.mode = fps::Mode::Orbit;
            return;
        }
        if self.fps_state.is_none() {
            let Some(state) = self.state.clone() else {
                return;
            };
            let Some(engine) = self.engine.as_mut() else {
                return;
            };
            let s = state.lock().unwrap();
            let Some(land) = s.landscape.as_ref() else {
                return;
            };
            let spawn = fps::spawn_feet(&land.hf);
            // The handles are bookkeeping only — the physics world owns the
            // colliders — so they are dropped here.
            // These are example-internal utilities that need concrete RapierWorld access.
            if let Some(rapier) = engine.physics_as_rapier() {
                fps::build_terrain_colliders(rapier, &land.hf);
                let mut player = PlayerController::new(rapier, spawn, PlayerConfig::default());
                player.yaw = fps::SPAWN_YAW;
                self.fps_state = Some(fps::Fps { player });
            }
        }
        self.mode = fps::Mode::Fps;
        self.capture_cursor();
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.engine.is_some() {
            return;
        }
        let window = el
            .create_window(WindowAttributes::default().with_title(NAME))
            .unwrap_or_else(|e| fail(&format!("window: {e}")));
        let display = el.owned_display_handle();
        // MSAA is a startup choice: the loaded settings' `video.msaa`
        // row picks the sample count this engine is created with.
        let mut engine = Engine::new_with_msaa(
            Some(window),
            Some(display),
            self.args.width,
            self.args.height,
            STEP,
            2,
            engine_msaa(&self.settings),
        );
        let size = engine.window.as_ref().map_or(
            winit::dpi::PhysicalSize::new(self.args.width, self.args.height),
            winit::window::Window::inner_size,
        );
        engine.resize(size.width.max(1), size.height.max(1));
        // The menu's master-volume row applies from the first frame.
        apply_audio_volume(&self.settings, &mut engine);
        // The menu's vsync/fullscreen/shadows rows apply from the first
        // frame too (shadows off means the first frame already skips the
        // shadow pass).
        engine.apply_video_settings(&self.settings);
        let demo = Demo::new(&mut engine, &self.args);
        apply_preset(&mut engine, self.preset);
        if let Some(q) = self.args.quality {
            engine.renderer.set_quality(q);
        }
        let (eye, target) = self.preset.pose();
        self.orbit_target = target;
        self.orbit_dist = (eye - target).length();
        let (yaw, pitch) = (target - eye).normalized().to_angles();
        self.orbit_yaw = yaw;
        self.orbit_pitch = pitch;
        let overlay = Overlay::new(&engine.renderer);
        let state = Arc::new(Mutex::new(demo));
        engine
            .world
            .schedule_system("demo", vec![], demo_system(Arc::clone(&state)));
        print_capabilities(&engine);
        print_paths(
            &state.lock().unwrap(),
            engine.renderer.shadow_size(),
            engine.renderer.shadows_enabled,
        );
        self.engine = Some(engine);
        self.state = Some(state);
        self.overlay = Some(overlay);
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        // The period key is the engine's "step one frame", and the engine's key
        // mapper folds it into `Key::Unknown`, so it is caught here first.
        if let WindowEvent::KeyboardInput { event, .. } = &event
            && let winit::keyboard::Key::Character(c) = &event.logical_key
            && c == "."
            && event.state == winit::event::ElementState::Pressed
        {
            self.step_one_frame();
            return;
        }
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => el.exit(),
            // Draw in response to the redraw the loop asked for, not in
            // `about_to_wait`.
            WindowEvent::RedrawRequested => self.draw(),
            WindowEvent::Resized(size) => {
                engine.resize(size.width.max(1), size.height.max(1));
                self.draw();
            }
            other => engine.handle_event(&other),
        }
    }

    /// Simulate, upload and schedule the next frame. Drawing happens in
    /// `RedrawRequested`, not here.
    ///
    /// winit's application handler treats `AboutToWait` as "all events are
    /// processed and the loop is about to block": the place to advance state and
    /// ask for a redraw. Drawing from it presented a frame the window server
    /// never composited, which showed as a black window on macOS even though the
    /// swapchain reported `Success` and no validation error was raised.
    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        // The menu's Quit row can only raise the flag; leaving the loop is the
        // event loop's job.
        if self.quit {
            self.persist_settings();
            el.exit();
            return;
        }
        let tick_start = Instant::now();
        self.frame_input();
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let Some(state) = self.state.as_ref() else {
            return;
        };
        if !self.paused {
            engine.simulate(STEP);
            self.sim_time += STEP;
            if self.mode == fps::Mode::Fps
                && let Some(fps) = self.fps_state.as_mut()
            {
                // walk's steer pattern: the controller steps with the live
                // input only while the cursor is grabbed, so keys typed
                // outside mouse-look cannot walk the player around.
                let steer = if self.captured {
                    engine.input_state().clone()
                } else {
                    InputState::default()
                };
                // PlayerController::update needs concrete RapierWorld access.
                if let Some(rapier) = engine.physics_as_rapier() {
                    fps.player.update(&steer, rapier, STEP);
                }
            }
        }
        {
            let mut s = state.lock().unwrap();
            let mut profiler = std::mem::replace(&mut s.profiler, Profiler::new());
            profiler.begin(s.frame);
            {
                let _upload = ProfileScope::new(&mut profiler, "upload");
                s.upload_columns(engine);
                s.upload_banners(engine);
                s.upload_particles(engine);
                s.upload_props(engine);
                s.cull_and_measure(engine);
            }
            if self.sim_time >= self.next_evidence {
                let avg = if self.frames > 0 {
                    self.total_ms / f64::from(self.frames)
                } else {
                    0.0
                };
                print_evidence(
                    &mut s,
                    &engine.renderer,
                    self.frames,
                    self.sim_time,
                    avg,
                    self.worst_ms,
                    "t",
                );
                self.next_evidence += 1.0;
            }
            profiler.end();
            s.frame += 1;
            s.profiler = profiler;
        }
        consume_input_frame(engine);
        if let Some(window) = engine.window.as_ref() {
            window.request_redraw();
        }
        let ms = tick_start.elapsed().as_secs_f64() * 1000.0;
        self.total_ms += ms;
        self.worst_ms = self.worst_ms.max(ms as f32);
        self.frames += 1;
    }
}

impl App {
    /// Draw one frame into the window's swapchain.
    fn draw(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let Some(state) = self.state.as_ref() else {
            return;
        };
        let Some(overlay) = self.overlay.as_mut() else {
            return;
        };
        let mut s = state.lock().unwrap();
        let mut profiler = std::mem::replace(&mut s.profiler, Profiler::new());
        profiler.begin(s.frame);
        if self.mode == fps::Mode::Fps
            && let Some(fps) = self.fps_state.as_ref()
        {
            // The player camera is the eye — no orbit clamp, no double
            // offset — and the crosshair marks the centre, as in walk.
            let aspect = engine.width as f32 / engine.height as f32;
            engine.camera = fps.player.camera(aspect);
        }
        let view = s.scene_view(engine);
        let render_t = Instant::now();
        // The overlay has to go through the same target as the composite.
        // Drawing it into the offscreen texture after `render_view` had already
        // presented put the whole HUD on a texture nobody looked at, so the
        // window showed the scene with no readout and no menu.
        if self.mode == fps::Mode::Fps {
            let (w, h) = (engine.width as f32, engine.height as f32);
            overlay.begin(w, h);
            overlay.crosshair(w * 0.5, h * 0.5, 10.0, 4.0, [1.0, 1.0, 1.0, 0.85]);
            engine.render_view_with_overlay(view, overlay);
        } else if self.menu_open {
            let mouse = engine.input_state().mouse_position;
            overlay.begin(engine.width as f32, engine.height as f32);
            // The menu is drawn from the settings themselves, so a page the
            // registry gained shows up without the demo knowing about it.
            let page = self.menu_page.clone();
            draw_menu(
                overlay,
                mouse,
                &page,
                &self.settings,
                self.preset,
                &engine.renderer,
            );
            engine.render_view_with_overlay(view, overlay);
        } else if self.overlay_on || self.grid_on {
            overlay.begin(engine.width as f32, engine.height as f32);
            draw_overlay_commands(overlay, engine, &s);
            engine.render_view_with_overlay(view, overlay);
        } else {
            engine.render_view(view);
        }
        profiler.scope("render", render_t.elapsed().as_secs_f32() * 1000.0);
        profiler.end();
        s.profiler = profiler;
    }
}

impl App {
    /// The windowed application for one run's args. The settings file is
    /// loaded here, inside the platform factory (after the event loop is
    /// built — the timing the hand-rolled entry had).
    fn new(args: &Args) -> Self {
        Self {
            engine: None,
            state: None,
            overlay: None,
            args: Args {
                offscreen: args.offscreen,
                frames: args.frames,
                width: args.width,
                height: args.height,
                screenshot: args.screenshot.clone(),
                seed: args.seed,
                preset: args.preset,
                no_post: args.no_post,
                save_scene: args.save_scene.clone(),
                load_scene: args.load_scene.clone(),
                quality: args.quality,
                fps: args.fps,
                settings: args.settings.clone(),
                frames_given: args.frames_given,
            },
            sim_time: 0.0,
            next_evidence: 1.0,
            frames: 0,
            total_ms: 0.0,
            worst_ms: 0.0,
            paused: false,
            grid_on: false,
            overlay_on: true,
            preset: args.preset,
            orbit_yaw: 0.0,
            orbit_pitch: 0.0,
            orbit_dist: 2000.0,
            orbit_target: Vec3::ZERO,
            want_yaw: 0.0,
            want_pitch: 0.0,
            want_dist: 2000.0,
            want_target: Vec3::ZERO,
            captured: false,
            menu_open: false,
            quit: false,
            settings: initial_settings(args.settings.as_deref()),
            settings_error_reported: false,
            menu_page: MenuPage::Main,
            mode: fps::Mode::default(),
            fps_state: None,
        }
    }
}

/// Run the windowed application through the engine's desktop entry
/// ([`rusty::platform::run_native`]); Android's entry is `android_main`,
/// which runs the same [`App`] through `rusty::platform::run_android` —
/// this path is never taken there.
fn run_windowed(args: &Args) {
    #[cfg(not(target_os = "android"))]
    {
        // The engine's desktop entry builds the loop, then constructs the
        // app (the factory — `initial_settings` included — runs after the
        // loop, as it did when the loop was built here first).
        rusty::platform::run_native(|| App::new(args)).unwrap_or_else(|e| fail(&e));
    }
    // Android: `run` is not the entry point — `android_main` is, and it
    // owns the event loop. Degrade to a no-op rather than panic if the
    // (non-app) Android binary is ever run directly (walk's shape).
    #[cfg(target_os = "android")]
    let _ = args;
}

/// Parse the arguments, then run offscreen or windowed. The desktop
/// executable's entry; Android enters through `android_main`.
pub fn run() {
    let args = Args::parse();
    if args.offscreen {
        run_offscreen(&args);
    } else {
        run_windowed(&args);
    }
}

/// The Android entry point (winit's NativeActivity path): the engine's
/// `run_android` builds the event loop around the `AndroidApp` and runs
/// the same [`App`] the desktop uses — window creation, simulation and
/// drawing are unchanged, and stdout goes to logcat. android-activity
/// resolves this by the unmangled `android_main` symbol in the `libmain`
/// cdylib, hence `no_mangle` here (the symbol must live in the app crate,
/// not in `rusty`). A NativeActivity has no command line worth parsing,
/// so the run shape is [`Args::defaults`] (windowed, the default
/// courtyard preset — the device proof for GPU skinning, GPU particles
/// and shadows); an event-loop failure is reported through the same
/// `fail` helper the desktop entry uses.
#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
pub fn android_main(app: rusty::platform::AndroidApp) {
    rusty::platform::run_android(app, || App::new(&android_args())).unwrap_or_else(|e| fail(&e));
}

/// The Android run shape: the windowed defaults (see [`Args::defaults`]).
/// Compiled on every target under `cfg(test)` so the
/// defaults-equivalence test pins it on desktop too; on Android it is
/// `android_main`'s args.
#[cfg(any(target_os = "android", test))]
fn android_args() -> Args {
    Args::defaults()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression: the windowed frame path ran the courtyard-only uploads
    /// (particles included) on a landscape Demo, whose particle buckets are
    /// empty — `upload_particles` indexed an empty Vec and panicked on the
    /// first windowed frame. `run_frame` guards these uploads with
    /// `landscape.is_none()`; the windowed path must guard identically.
    #[test]
    fn landscape_demo_survives_the_courtyard_uploads() {
        let mut engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
        let args = Args {
            offscreen: true,
            frames: 1,
            width: 320,
            height: 240,
            screenshot: None,
            seed: 0,
            preset: Preset::Landscape,
            no_post: false,
            save_scene: None,
            load_scene: None,
            quality: None,
            fps: false,
            settings: None,
            frames_given: false,
        };
        let mut demo = Demo::new(&mut engine, &args);
        demo.upload_particles(&mut engine);
        demo.upload_columns(&mut engine);
        demo.upload_banners(&mut engine);
        demo.upload_props(&mut engine);
        demo.cull_and_measure(&mut engine);
    }

    /// The registered skinned bounds cover the rest strip and inflate it
    /// on every axis — Y included, although the rest strip is flat in Y —
    /// by 30% of the axis extent plus 10% of the longest extent (200 ups)
    /// plus a 4-ups pad, so the bending pose stays inside at build time.
    #[test]
    fn banner_bounds_inflate_the_rest_strip_on_every_axis() {
        let rest = banner_builder().0.bounds();
        let bounds = banner_bounds(&rest);
        for corner in [
            rest.min,
            rest.max,
            Vec3::new(rest.min.x, rest.max.y, rest.min.z),
            Vec3::new(rest.max.x, rest.min.y, rest.max.z),
        ] {
            assert!(bounds.contains(corner), "bounds {bounds:?} miss {corner:?}");
        }
        // Rest strip: x ±65, y 0, z -200..0 (size 130 x 0 x 200).
        assert!(
            (bounds.min.x + 128.0).abs() < 1e-4,
            "min.x {}",
            bounds.min.x
        );
        assert!(
            (bounds.max.x - 128.0).abs() < 1e-4,
            "max.x {}",
            bounds.max.x
        );
        assert!((bounds.min.y + 24.0).abs() < 1e-4, "min.y {}", bounds.min.y);
        assert!((bounds.max.y - 24.0).abs() < 1e-4, "max.y {}", bounds.max.y);
        assert!(
            (bounds.min.z + 284.0).abs() < 1e-4,
            "min.z {}",
            bounds.min.z
        );
        assert!((bounds.max.z - 84.0).abs() < 1e-4, "max.z {}", bounds.max.z);
    }

    /// The draw selection follows the path that was built: no GPU mesh ⇒
    /// the dynamic CPU mesh at identity (model baked into its vertices);
    /// a registered GPU mesh ⇒ that mesh at the banner's model.
    #[test]
    fn banner_draw_mesh_follows_the_built_path() {
        let model = Mat4::translation(Vec3::new(10.0, 20.0, 30.0));
        let mut banner = Banner {
            model,
            base: Vec::new(),
            weights: Vec::new(),
            weight_values: Vec::new(),
            indices: Vec::new(),
            mesh: 7,
            skin: None,
            gpu_mesh: None,
            posed: Vec::new(),
            skinned_pos: Vec::new(),
            skinned_nrm: Vec::new(),
        };
        assert_eq!(banner.draw_mesh(), (7, Mat4::IDENTITY));
        banner.gpu_mesh = Some(9);
        assert_eq!(banner.draw_mesh(), (9, model));
    }

    /// The registered ember bounds cover the emitter and every point a
    /// particle can reach under `ember_settings`: the no-drag travel
    /// bound (`speed × lifetime` plus the gravity displacement term)
    /// along every axis, quad corners included. The box is exactly the
    /// derived pad, so a settings change moves it — and this test's
    /// recomputation — together.
    #[test]
    fn ember_bounds_cover_the_emitter_and_the_max_reach() {
        let s = ember_settings();
        let travel = s.speed * s.lifetime + 0.5 * s.gravity.length() * s.lifetime * s.lifetime;
        for &cx in &COLUMN_X {
            let origin = Vec3::new(cx, -COLUMN_ROW, EMBER_Z);
            let bounds = ember_bounds(origin);
            assert!(bounds.contains(origin), "bounds miss the emitter");
            for corner in [
                origin + Vec3::Z * travel,
                origin - Vec3::Z * travel,
                origin + Vec3::X * travel,
                origin - Vec3::Y * travel,
                origin + Vec3::new(travel, travel, travel),
                origin - Vec3::new(travel, travel, travel),
                // A max-size quad corner at the farthest rise point.
                origin + Vec3::new(0.0, 0.0, travel + s.size_start * 0.5),
            ] {
                assert!(
                    bounds.contains(corner),
                    "bounds {bounds:?} miss reachable {corner:?}"
                );
            }
            let pad = travel + s.size_start;
            assert!(
                (bounds.max.z - origin.z - pad).abs() < 1e-3,
                "pad {} vs derived {pad}",
                bounds.max.z - origin.z
            );
            assert!(
                (origin.z - bounds.min.z - pad).abs() < 1e-3,
                "lower pad {} vs derived {pad}",
                origin.z - bounds.min.z
            );
        }
    }

    /// The evidence name follows the one compute decision exactly (PRNG-32:
    /// the emission RNG is xorshift32, so `SHADER_INT64` no longer gates the
    /// GPU path — compute alone decides).
    #[test]
    fn particle_path_name_follows_the_compute_decision() {
        assert_eq!(particle_path_name(true), "gpu");
        assert_eq!(particle_path_name(false), "cpu");
    }

    /// The courtyard builds the particle path the adapter supports:
    /// GPU embers (one `GpuSim` + registered mesh per column, dust alone
    /// on the CPU) where compute holds, the all-CPU bucket layout where it
    /// does not — and either way the sims step, upload and draw, with the
    /// ember meshes never among the shadow casters.
    #[test]
    fn courtyard_demo_builds_the_particle_path_the_adapter_supports() {
        let mut engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
        let args = Args {
            offscreen: true,
            frames: 1,
            width: 320,
            height: 240,
            screenshot: None,
            seed: 0,
            preset: Preset::Wide,
            no_post: false,
            save_scene: None,
            load_scene: None,
            quality: None,
            fps: false,
            settings: None,
            frames_given: false,
        };
        let mut demo = Demo::new(&mut engine, &args);
        if engine.caps.compute {
            assert_eq!(demo.particle_path, "gpu");
            assert_eq!(demo.gpu_sims.len(), COLUMN_X.len());
            assert_eq!(demo.ember_meshes.len(), COLUMN_X.len());
            assert_ne!(demo.ember_mat, u32::MAX);
            assert_eq!(demo.sims.len(), 1, "only the dust sim stays on CPU");
            assert_eq!(demo.dust_index, 0);
            assert!(demo.last_embers > 0, "the initial burst is alive");
        } else {
            assert_eq!(demo.particle_path, "cpu");
            assert!(demo.gpu_sims.is_empty() && demo.ember_meshes.is_empty());
            assert_eq!(demo.ember_mat, u32::MAX);
            assert_eq!(demo.sims.len(), COLUMN_X.len() + 1);
            assert_eq!(demo.dust_index, COLUMN_X.len());
        }
        for _ in 0..30 {
            demo.simulate(STEP);
        }
        demo.upload_particles(&mut engine);
        assert!(demo.last_dust > 0, "dust died in half a second");
        let alive = demo.embers_alive();
        assert!(alive > 0, "embers died in half a second");
        assert_eq!(demo.embers_alive_cached(), alive);
        let view = demo.scene_view(&engine);
        for &mesh in &demo.ember_meshes {
            assert!(
                view.draws.iter().any(|d| d.mesh == mesh),
                "ember mesh {mesh} not drawn"
            );
            assert!(
                view.shadow_draws.iter().all(|d| d.mesh != mesh),
                "ember mesh {mesh} casts shadows"
            );
        }
    }

    /// The orbit-eye clamp lifts a below-terrain eye to the clearance height
    /// and leaves an above-terrain eye untouched (the windowed camera used to
    /// orbit under the single-sided terrain, showing sky through the ground).
    #[test]
    fn clamp_eye_above_lifts_below_and_leaves_above() {
        let below = clamp_eye_above(Vec3::new(10.0, 20.0, -50.0), 12.0, 8.0);
        assert!((below.z - 20.0).abs() < 1e-6, "lifted to {}", below.z);
        assert!((below.x - 10.0).abs() < 1e-6 && (below.y - 20.0).abs() < 1e-6);
        let above = clamp_eye_above(Vec3::new(10.0, 20.0, 90.0), 12.0, 8.0);
        assert!((above.z - 90.0).abs() < 1e-6, "untouched {}", above.z);
    }

    /// The windowed frame clears the input edges: without it the cloned
    /// `InputState`'s mouse deltas accumulate frame over frame and the camera
    /// spins on its own (the bug this seam replaces).
    #[test]
    fn consume_input_frame_clears_deltas_and_edges() {
        let mut engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
        {
            let input = engine.input.state_mut();
            input.mouse_delta = (12.0, -7.0);
            input.pressed.push(Key::W);
        }
        consume_input_frame(&mut engine);
        let state = engine.input.state();
        assert_eq!(state.mouse_delta, (0.0, 0.0), "delta survived the clear");
        assert!(state.pressed.is_empty(), "pressed edge survived the clear");
    }

    /// The ESC menu's master-volume row reaches the audio backend (here the
    /// offscreen `NullAudio`), while the effects row stays registry-only:
    /// the mixer has one master volume and no per-bus gains. The same clicks
    /// must not write a settings file: this engine has no window, so
    /// `persist_settings` stays out of the offscreen path even with
    /// `--settings` set (the offscreen guard).
    #[test]
    fn audio_volume_menu_row_reaches_the_mixer() {
        let settings_path = std::env::temp_dir().join(format!(
            "demo_settings_offscreen_guard_{}.ron",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&settings_path);
        let engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
        let mut app = App {
            engine: Some(engine),
            state: None,
            overlay: None,
            args: Args {
                offscreen: true,
                frames: 1,
                width: 320,
                height: 240,
                screenshot: None,
                seed: 0,
                preset: Preset::Wide,
                no_post: false,
                save_scene: None,
                load_scene: None,
                quality: None,
                fps: false,
                settings: Some(settings_path.to_str().expect("utf8 temp path").to_string()),
                frames_given: false,
            },
            sim_time: 0.0,
            next_evidence: 1.0,
            frames: 0,
            total_ms: 0.0,
            worst_ms: 0.0,
            paused: false,
            grid_on: false,
            overlay_on: true,
            preset: Preset::Wide,
            orbit_yaw: 0.0,
            orbit_pitch: 0.0,
            orbit_dist: 2000.0,
            orbit_target: Vec3::ZERO,
            want_yaw: 0.0,
            want_pitch: 0.0,
            want_dist: 2000.0,
            want_target: Vec3::ZERO,
            captured: false,
            menu_open: false,
            quit: false,
            settings: Settings::default(),
            settings_error_reported: false,
            menu_page: MenuPage::Main,
            mode: fps::Mode::default(),
            fps_state: None,
        };
        let slider = Control::Slider {
            min: 0.0,
            max: 1.0,
            step: 0.05,
        };
        // Default master volume is 1.0; one click down applies 0.95 to both
        // the registry and the backend.
        app.adjust_setting("audio.volume", &slider, -1.0);
        assert_eq!(
            app.settings.registry.get("audio.volume"),
            Some(SettingValue::Float(0.95))
        );
        let engine = app.engine.as_ref().expect("engine present");
        assert!(
            (engine.audio.volume() - 0.95).abs() < 1e-6,
            "mixer volume {} did not follow the menu row",
            engine.audio.volume()
        );
        // The effects row edits the registry only: two clicks down put it at
        // 0.90 while the mixer stays at the master 0.95.
        app.adjust_setting("audio.sfx", &slider, -1.0);
        app.adjust_setting("audio.sfx", &slider, -1.0);
        assert_eq!(
            app.settings.registry.get("audio.sfx"),
            Some(SettingValue::Float(0.9))
        );
        let engine = app.engine.as_ref().expect("engine present");
        assert!(
            (engine.audio.volume() - 0.95).abs() < 1e-6,
            "the effects row reached the mixer: {}",
            engine.audio.volume()
        );
        assert!(
            !settings_path.exists(),
            "an offscreen adjust_setting wrote {}",
            settings_path.display()
        );
    }

    /// The ESC menu's vsync/fullscreen rows are window-policy rows: an
    /// offscreen `adjust_setting` flips the registry values only (engine
    /// state untouched, evidence fixed), while `apply_video_settings` — the
    /// call the windowed path makes at startup and on menu changes — stores
    /// the present mode and tracks fullscreen even on a headless engine.
    #[test]
    fn video_rows_apply_windowed_only_and_track_headless() {
        let engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
        let default_mode = engine.gpu.present_mode;
        let mut app = App {
            engine: Some(engine),
            state: None,
            overlay: None,
            args: Args {
                offscreen: true,
                frames: 1,
                width: 320,
                height: 240,
                screenshot: None,
                seed: 0,
                preset: Preset::Wide,
                no_post: false,
                save_scene: None,
                load_scene: None,
                quality: None,
                fps: false,
                settings: None,
                frames_given: false,
            },
            sim_time: 0.0,
            next_evidence: 1.0,
            frames: 0,
            total_ms: 0.0,
            worst_ms: 0.0,
            paused: false,
            grid_on: false,
            overlay_on: true,
            preset: Preset::Wide,
            orbit_yaw: 0.0,
            orbit_pitch: 0.0,
            orbit_dist: 2000.0,
            orbit_target: Vec3::ZERO,
            want_yaw: 0.0,
            want_pitch: 0.0,
            want_dist: 2000.0,
            want_target: Vec3::ZERO,
            captured: false,
            menu_open: false,
            quit: false,
            settings: Settings::default(),
            settings_error_reported: false,
            menu_page: MenuPage::Main,
            mode: fps::Mode::default(),
            fps_state: None,
        };
        // Defaults: vsync on, fullscreen off. One click each flips the
        // registry, but offscreen the engine policy must not move.
        app.adjust_setting("video.vsync", &Control::Toggle, 1.0);
        app.adjust_setting("video.fullscreen", &Control::Toggle, 1.0);
        assert_eq!(
            app.settings.registry.get("video.vsync"),
            Some(SettingValue::Bool(false))
        );
        assert_eq!(
            app.settings.registry.get("video.fullscreen"),
            Some(SettingValue::Bool(true))
        );
        let engine = app.engine.as_ref().expect("engine present");
        assert_eq!(
            engine.gpu.present_mode, default_mode,
            "an offscreen adjust changed the present mode"
        );
        assert!(
            !engine.fullscreen,
            "an offscreen adjust changed the fullscreen state"
        );
        // The windowed wiring itself: applying stores/tracks headless.
        app.engine
            .as_mut()
            .expect("engine present")
            .apply_video_settings(&app.settings);
        let engine = app.engine.as_ref().expect("engine present");
        assert_ne!(
            engine.gpu.present_mode, default_mode,
            "apply_video_settings did not store the vsync-off mode"
        );
        assert_eq!(
            engine.gpu.present_mode, engine.renderer.gpu.present_mode,
            "the gpu mirror and the renderer's gpu disagree on the mode"
        );
        assert!(engine.fullscreen, "fullscreen state was not tracked");
    }

    /// The shadows row is live and the msaa row is startup-only:
    /// `adjust_setting` + `apply_video_settings` (the windowed wiring)
    /// lands `video.shadows=false` on `renderer.shadows_enabled`, while
    /// a `video.msaa` change is only read by `engine_msaa` at engine
    /// creation — applying settings never moves the running engine's
    /// sample count.
    #[test]
    fn video_shadows_row_reaches_renderer_and_msaa_stays_startup_only() {
        let engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
        let mut app = App {
            engine: Some(engine),
            state: None,
            overlay: None,
            args: Args {
                offscreen: true,
                frames: 1,
                width: 320,
                height: 240,
                screenshot: None,
                seed: 0,
                preset: Preset::Wide,
                no_post: false,
                save_scene: None,
                load_scene: None,
                quality: None,
                fps: false,
                settings: None,
                frames_given: false,
            },
            sim_time: 0.0,
            next_evidence: 1.0,
            frames: 0,
            total_ms: 0.0,
            worst_ms: 0.0,
            paused: false,
            grid_on: false,
            overlay_on: true,
            preset: Preset::Wide,
            orbit_yaw: 0.0,
            orbit_pitch: 0.0,
            orbit_dist: 2000.0,
            orbit_target: Vec3::ZERO,
            want_yaw: 0.0,
            want_pitch: 0.0,
            want_dist: 2000.0,
            want_target: Vec3::ZERO,
            captured: false,
            menu_open: false,
            quit: false,
            settings: Settings::default(),
            settings_error_reported: false,
            menu_page: MenuPage::Main,
            mode: fps::Mode::default(),
            fps_state: None,
        };
        // `engine_msaa` reads the row the windowed constructor will use:
        // the default (4x), then 8 after one Choice step up from 4x.
        assert_eq!(engine_msaa(&app.settings), 4);
        app.adjust_setting(
            "video.msaa",
            &Control::Choice {
                options: &["off", "2x", "4x", "8x"],
            },
            1.0,
        );
        assert_eq!(engine_msaa(&app.settings), 8);
        // The running engine does not follow: startup-only, by design.
        let engine = app.engine.as_ref().expect("engine present");
        assert_eq!(
            (engine.gpu.msaa_samples, engine.renderer.gpu.msaa_samples),
            (4, 4),
            "a video.msaa menu change moved the running engine"
        );
        // Shadows: the offscreen adjust flips the registry only (the
        // windowed guard, same as vsync/fullscreen)...
        app.adjust_setting("video.shadows", &Control::Toggle, 1.0);
        assert_eq!(
            app.settings.registry.get("video.shadows"),
            Some(SettingValue::Bool(false))
        );
        assert!(
            app.engine
                .as_ref()
                .expect("engine present")
                .renderer
                .shadows_enabled,
            "an offscreen adjust reached the renderer"
        );
        // ...and the windowed wiring lands it on the renderer.
        app.engine
            .as_mut()
            .expect("engine present")
            .apply_video_settings(&app.settings);
        assert!(
            !app.engine
                .as_ref()
                .expect("engine present")
                .renderer
                .shadows_enabled,
            "apply_video_settings did not land video.shadows=false"
        );
        // No video page at all: the startup mapping still defaults to 4.
        let bare = Settings {
            registry: rusty::settings::SettingsRegistry::new(),
            ..Settings::default()
        };
        assert_eq!(engine_msaa(&bare), 4);
    }

    /// `initial_settings` is the windowed startup seam: no path and a
    /// missing file both degrade to the defaults, and a saved file loads
    /// its values into the app's settings.
    #[test]
    fn initial_settings_defaults_and_loads() {
        let default = Settings::default();
        for got in [
            initial_settings(None),
            initial_settings(Some(
                std::env::temp_dir()
                    .join(format!("demo_settings_missing_{}.ron", std::process::id()))
                    .to_str()
                    .expect("utf8 temp path"),
            )),
        ] {
            assert_eq!(got.fov, default.fov);
            assert_eq!(
                got.registry.get("audio.volume"),
                default.registry.get("audio.volume")
            );
        }

        let path =
            std::env::temp_dir().join(format!("demo_settings_initial_{}.ron", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut saved = Settings {
            fov: 88.0,
            ..Settings::default()
        };
        saved.registry.set("audio.volume", SettingValue::Float(0.3));
        save_settings(path.to_str().expect("utf8 temp path"), &saved)
            .expect("the settings file writes");
        let loaded = initial_settings(Some(path.to_str().expect("utf8 temp path")));
        assert_eq!(loaded.fov, 88.0, "the saved scalar reached the app");
        assert_eq!(
            loaded.registry.get("audio.volume"),
            Some(SettingValue::Float(0.3)),
            "the saved registry value reached the app"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// `save_settings_best_effort` writes on the happy path and latches its
    /// reported flag on the first failure instead of panicking or spamming.
    #[test]
    fn save_settings_best_effort_writes_and_reports_once() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let path = dir.join(format!("demo_settings_save_{pid}.ron"));
        let _ = std::fs::remove_file(&path);
        let mut reported = false;
        let settings = Settings {
            fov: 77.0,
            ..Settings::default()
        };
        save_settings_best_effort(
            &settings,
            path.to_str().expect("utf8 temp path"),
            &mut reported,
        );
        assert!(!reported, "a successful save reports nothing");
        let loaded = load_settings(path.to_str().expect("utf8 temp path"))
            .expect("the saved file reads back");
        assert_eq!(loaded.fov, 77.0);
        let _ = std::fs::remove_file(&path);

        // A regular file where a directory is needed makes the write fail;
        // the flag latches so later saves stay silent.
        let blocker = dir.join(format!("demo_settings_blocker_{pid}"));
        std::fs::write(&blocker, b"not a directory").expect("the blocker writes");
        let bad = blocker.join("settings.ron");
        let bad_str = bad.to_str().expect("utf8 temp path");
        save_settings_best_effort(&settings, bad_str, &mut reported);
        assert!(reported, "the first failure is reported (flag latched)");
        save_settings_best_effort(&settings, bad_str, &mut reported);
        assert!(reported, "the flag stays latched");
        let _ = std::fs::remove_file(&blocker);
    }

    /// The panel height accounts for the wrapped footer strip, and a click
    /// in that strip (inside the panel, below every row) hits no row.
    #[test]
    fn menu_panel_height_accounts_for_footer() {
        let rows = 7;
        assert_eq!(
            menu_panel_height(rows),
            MENU_ROW_H * rows as f32 + 84.0 + MENU_FOOTER_H
        );
        let (px, py, pw, ph) = menu_panel(1600.0, 900.0, rows);
        assert_eq!(ph, menu_panel_height(rows));
        // Footer strip top: below the last row, inside the panel height.
        let footer_top = menu_first(py) + rows as f32 * MENU_ROW_H + 10.0;
        assert!(footer_top > py && footer_top < py + ph);
        assert_eq!(
            menu_hit((px + pw * 0.5, footer_top + 4.0), 1600.0, 900.0, rows),
            None,
            "footer clicks must not activate a row"
        );
        // Row geometry is unchanged: the first row still hit-tests.
        assert_eq!(
            menu_hit((px + 30.0, menu_first(py) + 4.0), 1600.0, 900.0, rows).map(|(r, _)| r),
            Some(0)
        );
        assert_eq!(
            menu_footer(&MenuPage::Main),
            "Click a row to change it. ESC resumes."
        );
        assert!(!menu_footer(&MenuPage::Controls).is_empty());
        assert!(!menu_footer(&MenuPage::Group("audio")).is_empty());
    }

    /// The flagless desktop parse and the Android entry share one defaults
    /// source: parsing no flags (the pure core `Args::parse` wraps) yields
    /// exactly the shape `android_main` boots with — windowed, the wide
    /// (courtyard) preset, desktop size, seed 0, nothing optional set.
    #[test]
    fn default_args_match_the_flagless_desktop_parse() {
        let parsed = Args::parse_from(std::iter::empty());
        let defaults = Args::defaults();
        assert_eq!(parsed, defaults);
        assert_eq!(android_args(), defaults);
        // The pinned field values, so a defaults change fails here first.
        assert!(!defaults.offscreen);
        assert_eq!(defaults.frames, 200);
        assert_eq!((defaults.width, defaults.height), (960, 600));
        assert_eq!(defaults.seed, 0);
        assert_eq!(defaults.preset, Preset::Wide);
        assert!(defaults.screenshot.is_none());
        assert!(defaults.save_scene.is_none());
        assert!(defaults.load_scene.is_none());
        assert!(defaults.settings.is_none());
        assert!(defaults.quality.is_none());
        assert!(!defaults.no_post);
        assert!(!defaults.fps);
        assert!(!defaults.frames_given);
    }
}
