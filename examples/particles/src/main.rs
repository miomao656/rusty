//! particles — a GPU-style particle demonstration on the CPU reference sim.
//!
//! An emitter at the origin fires upward with gravity, drag, colour-over-life
//! and size-over-life, plus a burst on space. 200 particles per second with a
//! 2.5 s lifetime keeps roughly 500 alive. The alive count is printed each
//! simulated second.
//!
//! The engine's scene pass draws meshes, not point sprites, so each particle is
//! rendered as a camera-facing billboard. Colour-over-life is expressed by
//! sorting live particles into four age buckets, each drawn with its own
//! material tinted between the birth and death colours; size-over-life is the
//! billboard half-size ramp the sim already computes.

use rusty::asset::texture::TexId;
use rusty::ecs::World;
use rusty::input::Key;
use rusty::jobs::Scheduler;
use rusty::render::mesh::{GpuMesh, Vertex};
use rusty::render::particles::{ParticleSettings, ParticleSim};
use rusty::render::{Camera, Draw, Material, SceneView};
use rusty::{Engine, Mat4, Vec3};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{WindowAttributes, WindowId};

const STEP: f32 = 1.0 / 60.0;
const NAME: &str = "particles";
/// Ring-buffer capacity; emission past this recycles the oldest slot.
const MAX_PARTICLES: u32 = 2048;
/// Number of age buckets used to approximate colour-over-life on the raster path.
const BUCKETS: usize = 4;
/// Emitter origin and the upward firing direction (the world is Z-up).
const ORIGIN: Vec3 = Vec3::ZERO;
const DIRECTION: Vec3 = Vec3::Z;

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

const fn settings() -> ParticleSettings {
    ParticleSettings {
        max_particles: MAX_PARTICLES,
        emit_rate: 200.0,
        lifetime: 2.5,
        speed: 140.0,
        spread: 0.12,
        gravity: Vec3::new(0.0, 0.0, -70.0),
        drag: 0.35,
        size_start: 24.0,
        size_end: 4.0,
        color_start: [1.0, 0.92, 0.55, 1.0],
        color_end: [0.95, 0.22, 0.05, 0.0],
        additive: true,
    }
}

struct State {
    sim: ParticleSim,
    sim_time: f32,
    /// One dynamic mesh and one material per age bucket.
    bucket_meshes: Vec<u32>,
    bucket_mats: Vec<u32>,
    /// Scratch vertex/index buffers reused every frame.
    scratch_verts: Vec<Vec<Vertex>>,
    last_alive: usize,
}

impl State {
    fn new(engine: &mut Engine) -> Self {
        let device = &engine.gpu.device;
        let mut bucket_meshes = Vec::with_capacity(BUCKETS);
        let mut bucket_mats = Vec::with_capacity(BUCKETS);
        let mut scratch_verts = Vec::with_capacity(BUCKETS);
        let settings = settings();
        for b in 0..BUCKETS {
            // Each bucket holds up to MAX_PARTICLES quads: 4 vertices and 6
            // indices per quad.
            let mesh = engine.renderer.add_mesh(GpuMesh::dynamic(
                device,
                u64::from(MAX_PARTICLES) * 4,
                u64::from(MAX_PARTICLES) * 6,
            ));
            // Static quad indices, filled once.
            let mut idx = Vec::with_capacity(MAX_PARTICLES as usize * 6);
            for q in 0..MAX_PARTICLES {
                let base = q * 4;
                idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
            engine.renderer.meshes[mesh as usize].update_indices(&engine.gpu.queue, &idx);
            // Colour-over-life: interpolate the bucket tint between the birth
            // and death colours, and give it enough emissive to read as fire.
            let t = (b as f32 + 0.5) / BUCKETS as f32;
            let lerp = |a: f32, b: f32| (b - a).mul_add(t, a);
            let tint = [
                lerp(settings.color_start[0], settings.color_end[0]),
                lerp(settings.color_start[1], settings.color_end[1]),
                lerp(settings.color_start[2], settings.color_end[2]),
                1.0,
            ];
            let mat = engine.renderer.add_material(
                Material::new(TexId::Sand)
                    .tinted(tint)
                    .rough(1.0)
                    .metal(0.0)
                    .glow(2.5),
            );
            bucket_meshes.push(mesh);
            bucket_mats.push(mat);
            scratch_verts.push(Vec::new());
        }
        let mut sim = ParticleSim::new(settings);
        // Arm the continuous emitter with one particle from the origin.
        sim.emit(ORIGIN, DIRECTION, 1);
        Self {
            sim,
            sim_time: 0.0,
            bucket_meshes,
            bucket_mats,
            scratch_verts,
            last_alive: 0,
        }
    }

    /// Rebuild every bucket's billboards from the live particles and upload them.
    fn upload(&mut self, engine: &mut Engine, camera: &Camera) {
        let right = camera.right();
        let up = camera.up();
        for v in &mut self.scratch_verts {
            v.clear();
        }
        for p in &self.sim.particles {
            if !p.alive() {
                continue;
            }
            let age = 1.0 - p.life / p.max_life.max(1e-6);
            let bucket = ((age * BUCKETS as f32) as usize).min(BUCKETS - 1);
            let half = p.size * 0.5;
            let pos = p.pos;
            let c0 = pos - right * half - up * half;
            let c1 = pos + right * half - up * half;
            let c2 = pos + right * half + up * half;
            let c3 = pos - right * half + up * half;
            let normal = (camera.eye - pos).normalized();
            let verts = &mut self.scratch_verts[bucket];
            verts.push(Vertex::new(c0, normal, [0.0, 0.0], right));
            verts.push(Vertex::new(c1, normal, [1.0, 0.0], right));
            verts.push(Vertex::new(c2, normal, [1.0, 1.0], right));
            verts.push(Vertex::new(c3, normal, [0.0, 1.0], right));
        }
        let queue = &engine.gpu.queue;
        for b in 0..BUCKETS {
            let verts = self.scratch_verts[b].clone();
            let count = verts.len() / 4;
            let mesh = &mut engine.renderer.meshes[self.bucket_meshes[b] as usize];
            mesh.update_vertices(queue, &verts);
            mesh.set_index_count(count as u32 * 6);
        }
        self.last_alive = self.sim.alive();
    }

    fn scene_view(&self, engine: &Engine) -> SceneView {
        let mut draws = Vec::with_capacity(BUCKETS);
        for b in 0..BUCKETS {
            draws.push(Draw {
                mesh: self.bucket_meshes[b],
                material: self.bucket_mats[b],
                model: Mat4::IDENTITY,
            });
        }
        SceneView {
            camera: engine.camera,
            sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
            fog_color: [0.05, 0.06, 0.09],
            fog_density: 0.00004,
            draws,
            shadow_draws: Vec::new(),
            lights: vec![],
            time: self.sim_time,
        }
    }
}

fn particle_system(
    state: Arc<Mutex<State>>,
) -> impl Fn(&mut World, f32, &mut Scheduler) + Send + Sync {
    move |_world: &mut World, dt: f32, _sched: &mut Scheduler| {
        let mut s = state.lock().unwrap();
        s.sim.step(dt);
        s.sim_time += dt;
    }
}

fn print_alive(state: &State, second: f32) {
    println!("particles: t={second:.0}s alive={}", state.last_alive);
}

fn run_offscreen(args: &Args) {
    let mut engine = Engine::new(None, None, args.width, args.height, STEP, 2);
    engine.renderer.ensure_offscreen();
    let state = Arc::new(Mutex::new(State::new(&mut engine)));
    engine
        .world
        .schedule_system("particles", vec![], particle_system(Arc::clone(&state)));

    // Frame the plume: it rises to roughly 140 units above the origin.
    let eye = Vec3::new(260.0, -260.0, 150.0);
    let dir = (Vec3::new(0.0, 0.0, 70.0) - eye).normalized();
    let (yaw, pitch) = dir.to_angles();
    engine.camera = Camera::new(eye, yaw, pitch, args.width as f32 / args.height as f32);

    let mut sim_time = 0.0f32;
    let mut next_evidence = 1.0f32;
    let mut total_ms = 0.0f64;
    let mut worst_ms = 0.0f32;
    let mut peak_alive = 0usize;
    let frames = args.frames;
    for _ in 0..frames {
        let t0 = Instant::now();
        engine.simulate(STEP);
        sim_time += STEP;
        {
            let mut s = state.lock().unwrap();
            let cam = engine.camera;
            s.upload(&mut engine, &cam);
            peak_alive = peak_alive.max(s.last_alive);
            if sim_time >= next_evidence {
                print_alive(&s, sim_time);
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
    println!(
        "{NAME}: frames={frames} simulated={sim_time:.2}s avg_tick={:.3}ms worst_tick={worst_ms:.3}ms alive={peak_alive}",
        total_ms / f64::from(frames)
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
    sim_time: f32,
    next_evidence: f32,
}

impl App {
    fn frame_input(engine: &mut Engine, state: &Arc<Mutex<State>>) {
        let input = engine.input_state();
        if input.was_pressed(Key::Space) {
            let mut s = state.lock().unwrap();
            // A burst of 150 particles on top of the continuous emission.
            s.sim.emit(ORIGIN, DIRECTION, 150);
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
        let state = Arc::new(Mutex::new(State::new(&mut engine)));
        engine
            .world
            .schedule_system("particles", vec![], particle_system(Arc::clone(&state)));
        let eye = Vec3::new(260.0, -260.0, 150.0);
        let dir = (Vec3::new(0.0, 0.0, 70.0) - eye).normalized();
        let (yaw, pitch) = dir.to_angles();
        engine.camera = Camera::new(eye, yaw, pitch, engine.width as f32 / engine.height as f32);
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
            let cam = engine.camera;
            s.upload(engine, &cam);
            if self.sim_time >= self.next_evidence {
                print_alive(&s, self.sim_time);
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
        sim_time: 0.0,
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
