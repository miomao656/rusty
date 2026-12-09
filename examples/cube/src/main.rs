//! cube — the lit-scene smoke test.
//!
//! A single PBR cube at the origin, slowly rotating, under a directional sun
//! with cascaded shadow maps, on a ground plane, with the procedural sky and
//! the full post stack. Orbit the camera with the mouse when windowed; in
//! offscreen mode a fixed camera frames the cube. The cube's world matrix is
//! printed each simulated second so the rotation is visible in the log.
//!
//! The scene shader bakes transforms into vertices (there is no per-draw model
//! uniform), so the cube's 24 vertices are re-transformed by its world matrix
//! every frame and written into a dynamic vertex buffer.

use rusty::asset::texture::TexId;
use rusty::ecs::World;
use rusty::jobs::Scheduler;
use rusty::render::mesh::{GpuMesh, MeshBuilder, Vertex};
use rusty::render::{Camera, Draw, Material, SceneView};
use rusty::rng::Rng;
use rusty::{Engine, Mat4, Vec3};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{WindowAttributes, WindowId};

const STEP: f32 = 1.0 / 60.0;
const NAME: &str = "cube";
/// The cube is a 64-unit box resting on the ground plane at z = 0, sized for
/// the engine's Quake-scale world so its shadow is resolvable in the shadow map.
const CUBE_CENTER: Vec3 = Vec3::new(0.0, 0.0, 32.0);
const CUBE_SCALE: Vec3 = Vec3::new(64.0, 64.0, 64.0);
/// Half-size of the ground quad.
const GROUND: f32 = 2000.0;

/// Command-line arguments shared by every example.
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

/// Everything the cube example simulates and draws.
struct State {
    /// Rotation angle around Z, in radians, advanced every step.
    angle: f32,
    /// A fixed tilt around X so the top and side faces both catch the sun.
    tilt: Mat4,
    sim_time: f32,
    /// Mesh and material indices into the renderer.
    cube_mesh: u32,
    ground_mesh: u32,
    cube_mat: u32,
    ground_mat: u32,
    /// The cube's base vertices and indices, in model space.
    base: Vec<Vertex>,
    indices: Vec<u32>,
    /// Orbit camera state, used when windowed.
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_dist: f32,
    /// Last printed world matrix, for the per-second evidence line.
    last_matrix: Mat4,
}

impl State {
    fn new(engine: &mut Engine, seed: u64) -> Self {
        let device = &engine.gpu.device;
        // The cube: a 2x2x2 box in model space, re-transformed every frame.
        let mut mb = MeshBuilder::new();
        mb.cube(Vec3::ZERO, CUBE_SCALE);
        // MeshBuilder::cube leaves every uv at [0,0], so the whole cube would
        // sample one texel; spread the uvs across the texture instead.
        for v in &mut mb.vertices {
            v.uv = [
                f32::mul_add(v.pos[0], 0.05, 0.5),
                f32::mul_add(v.pos[1], 0.05, 0.5),
            ];
        }
        let base = mb.vertices.clone();
        let indices = mb.indices.clone();
        let cube_mesh = engine.renderer.add_mesh(GpuMesh::dynamic(device, 24, 36));
        // The ground: one big quad at z = 0, normal up, tiled UVs.
        let mut gm = MeshBuilder::new();
        let uv = |x: f32, y: f32| [x / 64.0, y / 64.0];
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
        let cube_mat = engine.renderer.add_material(
            Material::new(TexId::Rust)
                .tinted([2.6, 2.1, 1.7, 1.0])
                .rough(0.35)
                .metal(0.85)
                .glow(0.35),
        );
        let ground_mat = engine.renderer.add_material(
            Material::new(TexId::ConcreteFloor)
                .tinted([0.6, 0.62, 0.68, 1.0])
                .rough(0.9)
                .glow(1.1),
        );

        let mut rng = Rng::new(seed);
        Self {
            angle: rng.range(0.0, std::f32::consts::TAU),
            tilt: Mat4::rotation_x(rusty::math::deg(20.0)),
            sim_time: 0.0,
            cube_mesh,
            ground_mesh,
            cube_mat,
            ground_mat,
            base,
            indices,
            orbit_yaw: std::f32::consts::FRAC_PI_4,
            orbit_pitch: -0.15,
            orbit_dist: 174.0,
            last_matrix: Mat4::IDENTITY,
        }
    }

    /// The cube's world matrix for the current angle: translate, spin, tilt.
    fn world_matrix(&self) -> Mat4 {
        Mat4::translation(CUBE_CENTER) * Mat4::rotation_z(self.angle) * self.tilt
    }

    /// Re-transform the cube's vertices by its world matrix and upload them.
    fn upload_cube(&mut self, engine: &mut Engine) {
        let model = self.world_matrix();
        let normal = model.normal_matrix();
        let mut verts = Vec::with_capacity(self.base.len());
        for v in &self.base {
            let pos = model.transform_point(Vec3::new(v.pos[0], v.pos[1], v.pos[2]));
            let nrm = normal
                .transform_dir(Vec3::new(v.normal[0], v.normal[1], v.normal[2]))
                .normalized();
            let tan = normal
                .transform_dir(Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]))
                .normalized();
            verts.push(Vertex::new(pos, nrm, v.uv, tan));
        }
        let mesh = &mut engine.renderer.meshes[self.cube_mesh as usize];
        mesh.update_vertices(&engine.gpu.queue, &verts);
        mesh.update_indices(&engine.gpu.queue, &self.indices);
        mesh.set_index_count(self.indices.len() as u32);
    }

    /// Build the frame's scene view: the cube, the ground, the sun and sky.
    fn scene_view(&self, engine: &Engine) -> SceneView {
        let model = self.world_matrix();
        SceneView {
            camera: engine.camera,
            // The sun travels along this direction; the shader lights from -sun_dir.
            sun_dir: Vec3::new(0.5, 0.5, 0.7).normalized(),
            fog_color: [0.42, 0.46, 0.52],
            fog_density: 0.00011,
            draws: vec![
                Draw {
                    mesh: self.cube_mesh,
                    material: self.cube_mat,
                    model,
                },
                Draw {
                    mesh: self.ground_mesh,
                    material: self.ground_mat,
                    model: Mat4::IDENTITY,
                },
            ],
            shadow_draws: vec![
                Draw {
                    mesh: self.cube_mesh,
                    material: self.cube_mat,
                    model,
                },
                Draw {
                    mesh: self.ground_mesh,
                    material: self.ground_mat,
                    model: Mat4::IDENTITY,
                },
            ],
            lights: vec![],
            time: self.sim_time,
        }
    }
}

/// The simulation system: advance the cube's rotation.
fn cube_system(state: Arc<Mutex<State>>) -> impl Fn(&mut World, f32, &mut Scheduler) + Send + Sync {
    move |_world: &mut World, dt: f32, _sched: &mut Scheduler| {
        let mut s = state.lock().unwrap();
        s.angle = dt.mul_add(0.7, s.angle);
        s.sim_time += dt;
    }
}

/// Print the cube's world matrix once per simulated second.
fn print_matrix(state: &State, second: f32) {
    let m = state.last_matrix;
    println!(
        "cube: t={second:.0}s world_matrix=[{:.3} {:.3} {:.3} {:.3} | {:.3} {:.3} {:.3} {:.3} | {:.3} {:.3} {:.3} {:.3} | {:.3} {:.3} {:.3} {:.3}]",
        m.at(0, 0),
        m.at(0, 1),
        m.at(0, 2),
        m.at(0, 3),
        m.at(1, 0),
        m.at(1, 1),
        m.at(1, 2),
        m.at(1, 3),
        m.at(2, 0),
        m.at(2, 1),
        m.at(2, 2),
        m.at(2, 3),
        m.at(3, 0),
        m.at(3, 1),
        m.at(3, 2),
        m.at(3, 3),
    );
}

fn run_offscreen(args: &Args) {
    let mut engine = Engine::new(None, None, args.width, args.height, STEP, 2);
    engine.renderer.ensure_offscreen();
    let state = Arc::new(Mutex::new(State::new(&mut engine, args.seed)));
    engine
        .world
        .schedule_system("cube", vec![], cube_system(Arc::clone(&state)));

    // Fixed camera framing the cube from the -X/-Y side, near horizontal so the
    // sunlit sides face the camera and the cube's ground shadow falls toward it.
    let eye = Vec3::new(-210.0, -210.0, 70.0);
    let dir = (Vec3::new(0.0, 0.0, 36.0) - eye).normalized();
    let (yaw, pitch) = dir.to_angles();
    engine.camera = Camera::new(eye, yaw, pitch, args.width as f32 / args.height as f32);

    let mut sim_time = 0.0f32;
    let mut next_evidence = 1.0f32;
    let mut total_ms = 0.0f64;
    let mut worst_ms = 0.0f32;
    let frames = args.frames;
    for _ in 0..frames {
        let t0 = Instant::now();
        engine.simulate(STEP);
        sim_time += STEP;
        {
            let mut s = state.lock().unwrap();
            s.last_matrix = s.world_matrix();
            s.upload_cube(&mut engine);
            if sim_time >= next_evidence {
                print_matrix(&s, sim_time);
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
        "{NAME}: frames={frames} simulated={sim_time:.2}s avg_tick={:.3}ms worst_tick={worst_ms:.3}ms rotation={:.1}deg",
        total_ms / f64::from(frames),
        s.angle.to_degrees() % 360.0
    );
}

fn ensure_parent(path: &str) {
    if let Some(parent) = std::path::Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
}

/// The windowed application: orbit with the mouse, render every frame.
///
/// The window and engine are built in [`ApplicationHandler::resumed`], which
/// is the first place a non-deprecated `ActiveEventLoop` is available to
/// create the window with.
struct App {
    engine: Option<Engine>,
    state: Option<Arc<Mutex<State>>>,
    args: Args,
    sim_time: f32,
    next_evidence: f32,
}

impl App {
    fn frame_input(engine: &mut Engine, state: &Arc<Mutex<State>>) {
        let input = engine.input_state();
        if input.button_down(rusty::input::Button::Left) {
            let (dx, dy) = input.mouse_delta;
            let mut s = state.lock().unwrap();
            s.orbit_yaw = f32::mul_add(dx, -0.005, s.orbit_yaw);
            s.orbit_pitch = f32::mul_add(dy, -0.005, s.orbit_pitch).clamp(-1.4, 1.4);
            let target = Vec3::new(0.0, 0.0, 32.0);
            let dir = Vec3::from_angles(s.orbit_yaw, s.orbit_pitch);
            engine.camera.eye = target - dir * s.orbit_dist;
            engine.camera.yaw = s.orbit_yaw;
            engine.camera.pitch = s.orbit_pitch;
        }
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
        let state = Arc::new(Mutex::new(State::new(&mut engine, self.args.seed)));
        engine
            .world
            .schedule_system("cube", vec![], cube_system(Arc::clone(&state)));
        // Frame the cube from the orbit pose.
        {
            let s = state.lock().unwrap();
            let target = Vec3::new(0.0, 0.0, 32.0);
            let dir = Vec3::from_angles(s.orbit_yaw, s.orbit_pitch);
            engine.camera.eye = target - dir * s.orbit_dist;
            engine.camera.yaw = s.orbit_yaw;
            engine.camera.pitch = s.orbit_pitch;
        }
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
        Self::frame_input(engine, state);
        engine.simulate(STEP);
        self.sim_time += STEP;
        {
            let mut s = state.lock().unwrap();
            s.last_matrix = s.world_matrix();
            s.upload_cube(engine);
            if self.sim_time >= self.next_evidence {
                print_matrix(&s, self.sim_time);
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

fn run_windowed(args: &Args) {
    let event_loop = EventLoop::new().unwrap_or_else(|e| fail(&format!("event loop: {e}")));
    let mut app = App {
        engine: None,
        state: None,
        args: copy_args(args),
        sim_time: 0.0,
        next_evidence: 1.0,
    };
    event_loop
        .run_app(&mut app)
        .unwrap_or_else(|e| fail(&format!("run: {e}")));
}

/// Copy the arguments so the App owns them (the CLI slice is borrowed).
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

fn main() {
    let args = Args::parse();
    if args.offscreen {
        run_offscreen(&args);
    } else {
        run_windowed(&args);
    }
}
