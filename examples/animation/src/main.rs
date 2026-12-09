//! animation — a skeletal animation demonstration on the CPU reference path.
//!
//! A skeleton is built in code: a spine of five bones plus two arms. Two clips
//! are authored (idle and wave) and cross-faded every two seconds. A simple
//! box mesh is skinned to the bones: every vertex is weighted to one bone, and
//! each frame the animator's blended pose is composed into world matrices and
//! [`rusty::render::anim::skin`] transforms the vertices.
//!
//! The clip name and the cross-fade blend factor are printed each simulated
//! second.

use rusty::asset::texture::TexId;
use rusty::ecs::World;
use rusty::jobs::Scheduler;
use rusty::render::anim::{AnimClip, Animator, Keyframe, Skeleton, skin};
use rusty::render::mesh::{GpuMesh, Vertex};
use rusty::render::{Camera, Draw, Material, SceneView};
use rusty::{Engine, Mat4, Vec3};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{WindowAttributes, WindowId};

const STEP: f32 = 1.0 / 60.0;
const NAME: &str = "animation";
/// Seconds between clip switches; the Animator cross-fades over 0.25 s.
const SWITCH_EVERY: f32 = 2.0;
/// Bone spacing along the spine, in world units.
const SPINE_STEP: f32 = 32.0;

struct Args {
    offscreen: bool,
    frames: u32,
    width: u32,
    height: u32,
    screenshot: Option<String>,
    seed: u64,
}

impl Args {
    fn parse() -> Self {
        let mut a = Self {
            offscreen: false,
            frames: 200,
            width: 960,
            height: 600,
            screenshot: None,
            seed: 0,
        };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            let mut value = || {
                it.next()
                    .unwrap_or_else(|| fail(&format!("{arg} needs a value")))
            };
            match arg.as_str() {
                "--offscreen" => a.offscreen = true,
                "--frames" => a.frames = value().parse().unwrap_or_else(|_| fail("--frames N")),
                "--width" => a.width = value().parse().unwrap_or_else(|_| fail("--width W")),
                "--height" => a.height = value().parse().unwrap_or_else(|_| fail("--height H")),
                "--screenshot" => a.screenshot = Some(value()),
                "--seed" => a.seed = value().parse().unwrap_or_else(|_| fail("--seed N")),
                other => fail(&format!("unknown argument {other}")),
            }
        }
        a
    }
}

fn fail(msg: &str) -> ! {
    eprintln!("{NAME}: {msg}");
    std::process::exit(2);
}

fn deg(d: f32) -> f32 {
    rusty::math::deg(d)
}

/// A rotation quaternion about X by `a` radians.
fn quat_x(a: f32) -> [f32; 4] {
    [(a * 0.5).sin(), 0.0, 0.0, (a * 0.5).cos()]
}
/// A rotation quaternion about Y by `a` radians.
fn quat_y(a: f32) -> [f32; 4] {
    [0.0, (a * 0.5).sin(), 0.0, (a * 0.5).cos()]
}
/// A rotation quaternion about Z by `a` radians.
fn quat_z(a: f32) -> [f32; 4] {
    [0.0, 0.0, (a * 0.5).sin(), (a * 0.5).cos()]
}
/// Hamilton product `a * b`, used to compose rotations.
fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[2].mul_add(-b[1], a[1].mul_add(b[2], a[0].mul_add(b[3], a[3] * b[0]))),
        a[2].mul_add(b[0], a[1].mul_add(b[3], a[0].mul_add(-b[2], a[3] * b[1]))),
        a[2].mul_add(b[3], a[1].mul_add(-b[0], a[0].mul_add(b[1], a[3] * b[2]))),
        a[2].mul_add(-b[2], a[1].mul_add(-b[1], a[0].mul_add(-b[0], a[3] * b[3]))),
    ]
}

/// Build the seven-bone skeleton: a five-bone spine plus two arms off `spine_3`.
fn build_skeleton() -> Skeleton {
    let mut sk = Skeleton::new();
    let s0 = sk.add_bone("spine_0", -1, Mat4::translation(Vec3::ZERO));
    let s1 = sk.add_bone(
        "spine_1",
        s0 as i32,
        Mat4::translation(Vec3::new(0.0, 0.0, SPINE_STEP)),
    );
    let s2 = sk.add_bone(
        "spine_2",
        s1 as i32,
        Mat4::translation(Vec3::new(0.0, 0.0, SPINE_STEP)),
    );
    let s3 = sk.add_bone(
        "spine_3",
        s2 as i32,
        Mat4::translation(Vec3::new(0.0, 0.0, SPINE_STEP)),
    );
    sk.add_bone(
        "spine_4",
        s3 as i32,
        Mat4::translation(Vec3::new(0.0, 0.0, SPINE_STEP)),
    );
    sk.add_bone(
        "arm_l",
        s3 as i32,
        Mat4::translation(Vec3::new(0.0, 20.0, 0.0)),
    );
    sk.add_bone(
        "arm_r",
        s3 as i32,
        Mat4::translation(Vec3::new(0.0, -20.0, 0.0)),
    );
    sk
}

/// Author the idle clip: a slow side-to-side spine sway and arm hang.
fn idle_clip() -> AnimClip {
    let mut clip = AnimClip::new("idle", 4.0);
    // Each spine bone sways around Y with a little less amplitude up the spine.
    for bone in 0..5 {
        let amp = deg(5.0) * (bone as f32).mul_add(-0.15, 1.0);
        clip.add_track(
            bone,
            vec![
                Keyframe {
                    time: 0.0,
                    translation: Vec3::ZERO,
                    rotation: quat_y(0.0),
                    scale: Vec3::ONE,
                },
                Keyframe {
                    time: 1.0,
                    translation: Vec3::ZERO,
                    rotation: quat_y(amp),
                    scale: Vec3::ONE,
                },
                Keyframe {
                    time: 2.0,
                    translation: Vec3::ZERO,
                    rotation: quat_y(0.0),
                    scale: Vec3::ONE,
                },
                Keyframe {
                    time: 3.0,
                    translation: Vec3::ZERO,
                    rotation: quat_y(-amp),
                    scale: Vec3::ONE,
                },
                Keyframe {
                    time: 4.0,
                    translation: Vec3::ZERO,
                    rotation: quat_y(0.0),
                    scale: Vec3::ONE,
                },
            ],
        );
    }
    // The arms hang and sway slightly forward and back.
    clip.add_track(
        5,
        vec![
            Keyframe {
                time: 0.0,
                translation: Vec3::ZERO,
                rotation: quat_x(0.0),
                scale: Vec3::ONE,
            },
            Keyframe {
                time: 2.0,
                translation: Vec3::ZERO,
                rotation: quat_x(deg(4.0)),
                scale: Vec3::ONE,
            },
            Keyframe {
                time: 4.0,
                translation: Vec3::ZERO,
                rotation: quat_x(0.0),
                scale: Vec3::ONE,
            },
        ],
    );
    clip.add_track(
        6,
        vec![
            Keyframe {
                time: 0.0,
                translation: Vec3::ZERO,
                rotation: quat_x(0.0),
                scale: Vec3::ONE,
            },
            Keyframe {
                time: 2.0,
                translation: Vec3::ZERO,
                rotation: quat_x(deg(-4.0)),
                scale: Vec3::ONE,
            },
            Keyframe {
                time: 4.0,
                translation: Vec3::ZERO,
                rotation: quat_x(0.0),
                scale: Vec3::ONE,
            },
        ],
    );
    clip
}

/// Author the wave clip: the right arm raises and waves, the top spine twists.
fn wave_clip() -> AnimClip {
    let mut clip = AnimClip::new("wave", 2.0);
    let up = quat_x(deg(-90.0));
    clip.add_track(
        6,
        vec![
            Keyframe {
                time: 0.0,
                translation: Vec3::ZERO,
                rotation: quat_x(0.0),
                scale: Vec3::ONE,
            },
            Keyframe {
                time: 0.4,
                translation: Vec3::ZERO,
                rotation: up,
                scale: Vec3::ONE,
            },
            Keyframe {
                time: 0.8,
                translation: Vec3::ZERO,
                rotation: quat_mul(up, quat_z(deg(28.0))),
                scale: Vec3::ONE,
            },
            Keyframe {
                time: 1.2,
                translation: Vec3::ZERO,
                rotation: quat_mul(up, quat_z(deg(-28.0))),
                scale: Vec3::ONE,
            },
            Keyframe {
                time: 1.6,
                translation: Vec3::ZERO,
                rotation: quat_mul(up, quat_z(deg(28.0))),
                scale: Vec3::ONE,
            },
            Keyframe {
                time: 2.0,
                translation: Vec3::ZERO,
                rotation: up,
                scale: Vec3::ONE,
            },
        ],
    );
    // The top spine twists a little while the arm waves.
    clip.add_track(
        4,
        vec![
            Keyframe {
                time: 0.0,
                translation: Vec3::ZERO,
                rotation: quat_z(0.0),
                scale: Vec3::ONE,
            },
            Keyframe {
                time: 1.0,
                translation: Vec3::ZERO,
                rotation: quat_z(deg(6.0)),
                scale: Vec3::ONE,
            },
            Keyframe {
                time: 2.0,
                translation: Vec3::ZERO,
                rotation: quat_z(0.0),
                scale: Vec3::ONE,
            },
        ],
    );
    clip
}

struct State {
    sk: Skeleton,
    anim: Animator,
    idle: usize,
    wave: usize,
    sim_time: f32,
    next_switch: f32,
    mesh: u32,
    mat: u32,
    /// Bind-pose data for skinning: per-vertex local position, normal, weights.
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    weights: Vec<[u32; 4]>,
    values: Vec<[f32; 4]>,
    uvs: Vec<[f32; 2]>,
    tangents: Vec<Vec3>,
    indices: Vec<u32>,
    /// Per-frame scratch.
    locals: Vec<Mat4>,
    posed: Vec<Mat4>,
    out_pos: Vec<[f32; 3]>,
    out_nrm: Vec<[f32; 3]>,
    verts: Vec<Vertex>,
    last_clip: String,
    last_blend: f32,
}

impl State {
    fn new(engine: &mut Engine) -> Self {
        let sk = build_skeleton();
        let bind = sk.world_matrices();
        let device = &engine.gpu.device;

        // Build the box mesh in rest world space, one box per bone region.
        let mut mb = rusty::render::mesh::MeshBuilder::new();
        let mut vert_bone: Vec<usize> = Vec::new();
        let add_box = |mb: &mut rusty::render::mesh::MeshBuilder,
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
        // Torso: one box per spine bone, plus a head above the top bone.
        for i in 0..5 {
            let z = i as f32 * SPINE_STEP;
            add_box(
                &mut mb,
                &mut vert_bone,
                Vec3::new(0.0, 0.0, z),
                Vec3::new(14.0, 14.0, 18.0),
                i,
            );
        }
        add_box(
            &mut mb,
            &mut vert_bone,
            Vec3::new(0.0, 0.0, 4.0f32.mul_add(SPINE_STEP, 22.0)),
            Vec3::new(15.0, 15.0, 15.0),
            4,
        );
        // Arms: one box per arm, extending sideways from the shoulder.
        add_box(
            &mut mb,
            &mut vert_bone,
            Vec3::new(0.0, 44.0, 3.0 * SPINE_STEP),
            Vec3::new(9.0, 9.0, 26.0),
            5,
        );
        add_box(
            &mut mb,
            &mut vert_bone,
            Vec3::new(0.0, -44.0, 3.0 * SPINE_STEP),
            Vec3::new(9.0, 9.0, 26.0),
            6,
        );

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
            // The bind matrices are pure translations, so the bind-local
            // position is just the world position minus the bone's rest offset.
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

        let mesh =
            engine
                .renderer
                .add_mesh(GpuMesh::dynamic(device, n as u64, indices.len() as u64));
        engine.renderer.meshes[mesh as usize].update_indices(&engine.gpu.queue, &indices);
        let mat = engine.renderer.add_material(
            Material::new(TexId::MetalPlate)
                .tinted([1.4, 1.5, 1.7, 1.0])
                .rough(0.4)
                .metal(0.7),
        );

        let mut anim = Animator::new();
        let idle = anim.add_clip(idle_clip());
        let wave = anim.add_clip(wave_clip());
        anim.play(idle);

        let nbones = sk.bones.len();
        Self {
            sk,
            anim,
            idle,
            wave,
            sim_time: 0.0,
            next_switch: SWITCH_EVERY,
            mesh,
            mat,
            positions,
            normals,
            weights,
            values,
            uvs,
            tangents,
            indices,
            locals: vec![Mat4::IDENTITY; nbones],
            posed: vec![Mat4::IDENTITY; nbones],
            out_pos: Vec::new(),
            out_nrm: Vec::new(),
            verts: Vec::with_capacity(n),
            last_clip: String::from("idle"),
            last_blend: 1.0,
        }
    }

    fn scene_view(&self, engine: &Engine) -> SceneView {
        SceneView {
            camera: engine.camera,
            sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
            fog_color: [0.10, 0.11, 0.14],
            fog_density: 0.00006,
            draws: vec![Draw {
                mesh: self.mesh,
                material: self.mat,
                model: Mat4::IDENTITY,
            }],
            shadow_draws: vec![Draw {
                mesh: self.mesh,
                material: self.mat,
                model: Mat4::IDENTITY,
            }],
            lights: vec![],
            time: self.sim_time,
        }
    }
}

/// Compose the blended pose, skin the mesh and upload it. Takes a direct
/// `&mut State` so the per-field borrows inside are disjoint-field borrows
/// rather than repeated derefs of a mutex guard.
fn pose_skin_upload(s: &mut State, engine: &mut Engine) {
    s.anim.pose(&mut s.locals);
    for i in 0..s.sk.bones.len() {
        let parent = s.sk.bones[i].parent;
        s.posed[i] = if parent >= 0 {
            s.posed[parent as usize] * s.locals[i]
        } else {
            s.locals[i]
        };
    }
    skin(
        &s.positions,
        &s.normals,
        &s.weights,
        &s.values,
        &s.posed,
        &mut s.out_pos,
        &mut s.out_nrm,
    );
    s.verts.clear();
    for i in 0..s.positions.len() {
        let p = s.out_pos[i];
        let nrm = s.out_nrm[i];
        s.verts.push(Vertex::new(
            Vec3::new(p[0], p[1], p[2]),
            Vec3::new(nrm[0], nrm[1], nrm[2]),
            s.uvs[i],
            s.tangents[i],
        ));
    }
    let mesh = &mut engine.renderer.meshes[s.mesh as usize];
    mesh.update_vertices(&engine.gpu.queue, &s.verts);
    mesh.set_index_count(s.indices.len() as u32);
    s.last_clip = s.anim.clips[s.anim.current].name.clone();
    s.last_blend = s.anim.blend;
}

fn anim_system(state: Arc<Mutex<State>>) -> impl Fn(&mut World, f32, &mut Scheduler) + Send + Sync {
    move |_world: &mut World, dt: f32, _sched: &mut Scheduler| {
        // The pose and upload need the engine, so the system only advances the
        // clock; the loop calls step_and_upload with the engine in hand.
        let mut s = state.lock().unwrap();
        s.anim.step(dt);
        s.sim_time += dt;
        if s.sim_time >= s.next_switch {
            let next = if s.anim.current == s.idle {
                s.wave
            } else {
                s.idle
            };
            s.anim.play(next);
            s.next_switch += SWITCH_EVERY;
        }
    }
}

fn print_anim(state: &State, second: f32) {
    println!(
        "animation: t={second:.0}s clip={} blend={:.3}",
        state.last_clip, state.last_blend
    );
}

fn camera_for(engine: &mut Engine) {
    let eye = Vec3::new(300.0, -300.0, 170.0);
    let dir = (Vec3::new(0.0, 0.0, 80.0) - eye).normalized();
    let (yaw, pitch) = dir.to_angles();
    engine.camera = Camera::new(eye, yaw, pitch, engine.width as f32 / engine.height as f32);
}

fn run_offscreen(args: &Args) {
    let mut engine = Engine::new(None, None, args.width, args.height, STEP, 2);
    engine.renderer.ensure_offscreen();
    let state = Arc::new(Mutex::new(State::new(&mut engine)));
    engine
        .world
        .schedule_system("animation", vec![], anim_system(Arc::clone(&state)));
    camera_for(&mut engine);

    let mut total_ms = 0.0f64;
    let mut worst_ms = 0.0f32;
    let mut next_evidence = 1.0f32;
    let frames = args.frames;
    for _ in 0..frames {
        let t0 = Instant::now();
        engine.simulate(STEP);
        {
            let mut s = state.lock().unwrap();
            pose_skin_upload(&mut s, &mut engine);
            let sim_time = s.sim_time;
            if sim_time >= next_evidence {
                print_anim(&s, sim_time);
                next_evidence += 1.0;
            }
        }
        let view = state.lock().unwrap().scene_view(&engine);
        engine.render_view(view);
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
    let s = state.lock().unwrap();
    println!(
        "{NAME}: frames={frames} simulated={:.2}s avg_tick={:.3}ms worst_tick={worst_ms:.3}ms clip={} blend={:.3}",
        s.sim_time,
        total_ms / f64::from(frames),
        s.last_clip,
        s.last_blend
    );
}

fn ensure_parent(path: &str) {
    if let Some(parent) = std::path::Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
}

struct App {
    engine: Option<Engine>,
    state: Option<Arc<Mutex<State>>>,
    args: Args,
    next_evidence: f32,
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
        let mut engine = Engine::new(
            Some(window),
            Some(display),
            self.args.width,
            self.args.height,
            STEP,
            2,
        );
        let size = engine.window.as_ref().map_or(
            winit::dpi::PhysicalSize::new(self.args.width, self.args.height),
            winit::window::Window::inner_size,
        );
        engine.resize(size.width.max(1), size.height.max(1));
        let state = Arc::new(Mutex::new(State::new(&mut engine)));
        engine
            .world
            .schedule_system("animation", vec![], anim_system(Arc::clone(&state)));
        camera_for(&mut engine);
        self.engine = Some(engine);
        self.state = Some(state);
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => engine.resize(size.width.max(1), size.height.max(1)),
            other => engine.handle_event(&other),
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let state = self.state.as_ref().unwrap();
        engine.simulate(STEP);
        {
            let mut s = state.lock().unwrap();
            pose_skin_upload(&mut s, engine);
            if s.sim_time >= self.next_evidence {
                print_anim(&s, s.sim_time);
                self.next_evidence += 1.0;
            }
        }
        let view = state.lock().unwrap().scene_view(engine);
        engine.render_view(view);
        if let Some(window) = engine.window.as_ref() {
            window.request_redraw();
        }
    }
}

fn copy_args(args: &Args) -> Args {
    Args {
        offscreen: args.offscreen,
        frames: args.frames,
        width: args.width,
        height: args.height,
        screenshot: args.screenshot.clone(),
        seed: args.seed,
    }
}

fn run_windowed(args: &Args) {
    let event_loop = EventLoop::new().unwrap_or_else(|e| fail(&format!("event loop: {e}")));
    let mut app = App {
        engine: None,
        state: None,
        args: copy_args(args),
        next_evidence: 1.0,
    };
    event_loop
        .run_app(&mut app)
        .unwrap_or_else(|e| fail(&format!("run: {e}")));
}

fn main() {
    let args = Args::parse();
    if args.offscreen {
        run_offscreen(&args);
    } else {
        run_windowed(&args);
    }
}
