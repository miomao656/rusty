//! plugin_demo — the plugin seam, end to end.
//!
//! One plugin ([`TintPlugin`]) registers a render pass, a `.txt` asset loader,
//! a counting system and a custom shader material through the
//! [`App`](rusty::plugin::App) surface, and the evidence line prints all
//! four every simulated second — the log is the proof that the seam carried
//! the registrations into the engine. The cube draws through the plugin's
//! custom shader (world-space stripes over its tint); if registration ever
//! failed, it would fall back to the plain lit material.
//!
//! The frame path runs registered render passes at their declared stage
//! boundaries (documented in `docs/architecture.md`), so the demo's pass runs
//! once per frame through `Engine::render_view` with no driver of its own; the
//! `pass=tint_overlay runs=` evidence counts those real executions.
//!
//! Usage: `plugin_demo --offscreen --frames 60 --screenshot /tmp/pd.bmp` —
//! the same flags as every other example; unknown argument → exit 2.

use plugin_demo::{
    CUSTOM_SHADER_NAME, LOADER_EXT, PASS_NAME, PLUGIN_NAME, PLUGIN_VERSION, TintCounters,
    TintPlugin, version_string,
};
use rusty::asset::texture::TexId;
use rusty::math::Vec3;
use rusty::render::mesh::{GpuMesh, MeshBuilder, Vertex};
use rusty::render::{Camera, Draw, Material, SceneView};
use rusty::{Engine, Mat4};
use std::sync::atomic::Ordering;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{WindowAttributes, WindowId};

const STEP: f32 = 1.0 / 60.0;
const NAME: &str = "plugin_demo";
/// The cube is a 64-unit box resting on the ground plane at z = 0, sized for
/// the engine's Quake-scale world so its shadow is resolvable in the shadow
/// map (same framing as the `cube` example).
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

/// A static lit scene: one cube on one ground quad. Nothing moves — the only
/// moving parts in this demo are the plugin's counters.
struct Scene {
    cube_mesh: u32,
    ground_mesh: u32,
    cube_mat: u32,
    ground_mat: u32,
}

impl Scene {
    fn new(engine: &mut Engine) -> Self {
        let device = &engine.gpu.device;
        // The cube: a 2x2x2 box in model space, baked at its world position.
        let mut mb = MeshBuilder::new();
        mb.cube(CUBE_CENTER, CUBE_SCALE);
        // MeshBuilder::cube leaves every uv at [0,0], so the whole cube would
        // sample one texel; spread the uvs across the texture instead.
        for v in &mut mb.vertices {
            v.uv = [
                f32::mul_add(v.pos[0], 0.05, 0.5),
                f32::mul_add(v.pos[1], 0.05, 0.5),
            ];
        }
        let cube_mesh = engine.renderer.add_mesh(GpuMesh::new(device, &mb));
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
        // The cube draws through the plugin's custom shader when the
        // registration landed (the normal path — `build_plugins` ran
        // before `Scene::new`); otherwise it degrades to the plain lit
        // material below, so a failed shader registration never breaks
        // the demo.
        let cube_mat =
            engine
                .renderer
                .add_material(match engine.custom_shader_handle(CUSTOM_SHADER_NAME) {
                    Some(handle) => Material::new(TexId::Flat)
                        .tinted([1.9, 0.55, 0.18, 1.0])
                        .custom_shader(handle),
                    None => Material::new(TexId::Rust)
                        .tinted([2.6, 2.1, 1.7, 1.0])
                        .rough(0.35)
                        .metal(0.85)
                        .glow(0.35),
                });
        let ground_mat = engine.renderer.add_material(
            Material::new(TexId::ConcreteFloor)
                .tinted([0.6, 0.62, 0.68, 1.0])
                .rough(0.9)
                .glow(1.1),
        );
        Self {
            cube_mesh,
            ground_mesh,
            cube_mat,
            ground_mat,
        }
    }

    /// The frame's scene view: the cube, the ground, the sun and sky.
    fn view(&self, engine: &Engine, time: f32) -> SceneView {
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
                    model: Mat4::IDENTITY,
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
                    model: Mat4::IDENTITY,
                },
                Draw {
                    mesh: self.ground_mesh,
                    material: self.ground_mat,
                    model: Mat4::IDENTITY,
                },
            ],
            lights: vec![],
            time,
        }
    }
}

/// Print the plugin evidence once per simulated second. The threshold is the
/// frame count (60 steps of 1/60 s), not the accumulated f32 time, so the
/// line is deterministic even at exactly 60 frames.
fn print_evidence(engine: &Engine, counters: &TintCounters, second: u64) {
    // Read live from the registry, not from a constant: `shader=none`
    // would mean the plugin's registration failed and the cube fell
    // back to the forward material.
    let shader = engine
        .custom_shader_handle(CUSTOM_SHADER_NAME)
        .map_or("none", |_| CUSTOM_SHADER_NAME);
    println!(
        "{NAME}: t={second}s plugin={PLUGIN_NAME} v{} pass={PASS_NAME} runs={} loader={LOADER_EXT} ticks={} shader={shader}",
        version_string(PLUGIN_VERSION),
        counters.pass_runs.load(Ordering::SeqCst),
        counters.ticks.load(Ordering::SeqCst),
    );
}

fn run_offscreen(args: &Args) {
    let mut engine = Engine::new(None, None, args.width, args.height, STEP, 2);
    engine.renderer.ensure_offscreen();

    // The plugin registers through the registry; build_plugins runs it once.
    let plugin = TintPlugin::new();
    let counters = plugin.counters.clone();
    engine.plugins.add(plugin);
    engine.build_plugins(true);

    let scene = Scene::new(&mut engine);
    // Fixed camera framing the cube from the -X/-Y side, as in the cube example.
    let eye = Vec3::new(-210.0, -210.0, 70.0);
    let dir = (Vec3::new(0.0, 0.0, 36.0) - eye).normalized();
    let (yaw, pitch) = dir.to_angles();
    engine.camera = Camera::new(eye, yaw, pitch, args.width as f32 / args.height as f32);

    let mut sim_time = 0.0f32;
    let mut total_ms = 0.0f64;
    let mut worst_ms = 0.0f32;
    let frames = args.frames;
    for frame in 1..=u64::from(frames) {
        let t0 = Instant::now();
        engine.simulate(STEP);
        sim_time += STEP;
        // The frame path runs the registered pass at its stage boundary.
        engine.render_view(scene.view(&engine, sim_time));
        if frame.is_multiple_of(60) {
            print_evidence(&engine, &counters, frame / 60);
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
    let shader = engine
        .custom_shader_handle(CUSTOM_SHADER_NAME)
        .map_or("none", |_| CUSTOM_SHADER_NAME);
    println!(
        "{NAME}: frames={frames} simulated={sim_time:.2}s avg_tick={:.3}ms worst_tick={worst_ms:.3}ms pass_runs={} ticks={} shader={shader}",
        total_ms / f64::from(frames),
        counters.pass_runs.load(Ordering::SeqCst),
        counters.ticks.load(Ordering::SeqCst),
    );
}

fn ensure_parent(path: &str) {
    if let Some(parent) = std::path::Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
}

/// The windowed application: a fixed camera, one rendered frame per redraw.
struct App {
    engine: Option<Engine>,
    scene: Option<Scene>,
    counters: Option<TintCounters>,
    args: Args,
    sim_time: f32,
    frame: u64,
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

        let plugin = TintPlugin::new();
        let counters = plugin.counters.clone();
        engine.plugins.add(plugin);
        engine.build_plugins(false);

        let scene = Scene::new(&mut engine);
        let eye = Vec3::new(-210.0, -210.0, 70.0);
        let dir = (Vec3::new(0.0, 0.0, 36.0) - eye).normalized();
        let (yaw, pitch) = dir.to_angles();
        engine.camera = Camera::new(eye, yaw, pitch, engine.width as f32 / engine.height as f32);

        self.engine = Some(engine);
        self.scene = Some(scene);
        self.counters = Some(counters);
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
        let scene = self.scene.as_ref().unwrap();
        let counters = self.counters.as_ref().unwrap().clone();
        engine.simulate(STEP);
        self.sim_time += STEP;
        self.frame += 1;
        // The frame path runs the registered pass at its stage boundary.
        engine.render_view(scene.view(engine, self.sim_time));
        if self.frame.is_multiple_of(60) {
            print_evidence(engine, &counters, self.frame / 60);
        }
        if let Some(window) = engine.window.as_ref() {
            window.request_redraw();
        }
    }
}

fn run_windowed(args: &Args) {
    let event_loop = EventLoop::new().unwrap_or_else(|e| fail(&format!("event loop: {e}")));
    let mut app = App {
        engine: None,
        scene: None,
        counters: None,
        args: Args {
            offscreen: args.offscreen,
            frames: args.frames,
            width: args.width,
            height: args.height,
            screenshot: args.screenshot.clone(),
            seed: args.seed,
        },
        sim_time: 0.0,
        frame: 0,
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
