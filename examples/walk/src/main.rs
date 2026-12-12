//! walk — the first-person walkthrough example.
//!
//! A flat concrete floor under the procedural sky, crossed by the engine's
//! [`PlayerController`]: a capsule body driven by [`InputState`] through look,
//! move, jump and view bob, with collision through the rapier character
//! controller.
//!
//! Windowed, the example is a mouse-look FPS: a click grabs the cursor
//! (pointer lock), the mouse points the camera, WASD walks, Space jumps and
//! ESC releases the cursor. A crosshair marks the centre of the screen.
//!
//! Offscreen, the example runs a deterministic script — idle, hold W, hold D,
//! a jump, idle — and prints its evidence: per simulated second the position
//! and grounding, and a final line with the total horizontal distance moved,
//! the jump count and the grounded-frame fraction. The binary exits non-zero
//! when the script did not produce a convincing walk (`moved > 400` ups,
//! `jumps >= 1`, grounded fraction `> 0.5`), so the evidence line is the
//! proof, not a log.
//!
//! The windowed path drives `Engine`'s pieces directly (events through
//! [`Engine::handle_event`], one frame per `about_to_wait`), so it clears the
//! input edges itself each frame — `Engine::frame`, the only caller of
//! `InputState::end_frame`, is not on this path.

use rusty::asset::texture::TexId;
use rusty::input::{Button, InputState, Key};
use rusty::player::{PlayerConfig, PlayerController};
use rusty::render::mesh::{GpuMesh, MeshBuilder, Vertex};
use rusty::render::overlay::OverlayCmds;
use rusty::render::{Camera, Draw, Material, SceneView};
use rusty::{Engine, Mat4, Vec3};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{WindowAttributes, WindowId};

const STEP: f32 = 1.0 / 60.0;
const NAME: &str = "walk";
/// Half-size of the ground quad and its collider, ups.
const GROUND: f32 = 2000.0;

/// Command-line arguments, in the examples' shared shape.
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
            frames: 300,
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

/// The generated scene: one flat floor, drawn and collided with.
struct Scene {
    ground_mesh: u32,
    ground_mat: u32,
}

impl Scene {
    /// Build the floor: one huge quad at z = 0 with tiled concrete UVs, and a
    /// static box collider whose top face is the same plane, so the player
    /// capsule stands on z = 0.
    fn new(engine: &mut Engine) -> Self {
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
        Self {
            ground_mesh,
            ground_mat,
        }
    }

    /// The frame's scene view: the floor under the player camera, with the
    /// cube example's sun and fog.
    fn scene_view(&self, camera: Camera, time: f32) -> SceneView {
        SceneView {
            camera,
            sun_dir: Vec3::new(0.5, 0.5, 0.7).normalized(),
            fog_color: [0.42, 0.46, 0.52],
            fog_density: 0.00011,
            draws: vec![Draw {
                mesh: self.ground_mesh,
                material: self.ground_mat,
                model: Mat4::IDENTITY,
            }],
            shadow_draws: vec![Draw {
                mesh: self.ground_mesh,
                material: self.ground_mat,
                model: Mat4::IDENTITY,
            }],
            lights: vec![],
            time,
        }
    }
}

/// The deterministic offscreen input script, in frames:
/// 0–59 idle (establish contact), 60–179 hold W, 180–239 hold D (strafe),
/// 240 the jump edge, 241 onward idle again. Frame counts past the script are
/// idle, so a longer run keeps walking evidence honest without moving.
fn script_input(frame: u32) -> InputState {
    match frame {
        60..=179 => InputState {
            down: vec![Key::W],
            ..InputState::default()
        },
        180..=239 => InputState {
            down: vec![Key::D],
            ..InputState::default()
        },
        240 => InputState {
            pressed: vec![Key::Space],
            ..InputState::default()
        },
        _ => InputState::default(),
    }
}

fn run_offscreen(args: &Args) {
    let mut engine = Engine::new(None, None, args.width, args.height, STEP, 2);
    engine.renderer.ensure_offscreen();
    let scene = Scene::new(&mut engine);
    let mut player =
        PlayerController::new(&mut engine.physics, Vec3::ZERO, PlayerConfig::default());

    let mut sim_time = 0.0f32;
    let mut next_evidence = 1.0f32;
    // Total horizontal path length, ups: the sum of per-frame position
    // deltas with the vertical component dropped.
    let mut moved = 0.0f32;
    let mut jumps = 0u32;
    let mut grounded_frames = 0u32;
    let mut prev = player.position();
    let aspect = args.width as f32 / args.height as f32;
    let frames = args.frames;
    for frame in 0..frames {
        let input = script_input(frame);
        // Count the jump on the frame the script fires it while grounded —
        // the same condition the controller itself uses to launch.
        if input.was_pressed(Key::Space) && player.grounded {
            jumps += 1;
        }
        engine.simulate(STEP);
        player.update(&input, &mut engine.physics, STEP);
        sim_time += STEP;
        let pos = player.position();
        moved += ((pos.x - prev.x).powi(2) + (pos.y - prev.y).powi(2)).sqrt();
        prev = pos;
        if player.grounded {
            grounded_frames += 1;
        }
        if sim_time >= next_evidence {
            println!(
                "{NAME}: t={:.0}s pos=({:.1},{:.1},{:.1}) grounded={}",
                next_evidence, pos.x, pos.y, pos.z, player.grounded
            );
            next_evidence += 1.0;
        }
        engine.camera = player.camera(aspect);
        let view = scene.scene_view(engine.camera, sim_time);
        engine.render_view(view);
    }

    if let Some(path) = &args.screenshot {
        ensure_parent(path);
        if let Err(e) = engine.write_screenshot(path) {
            eprintln!("{NAME}: screenshot: {e}");
            std::process::exit(1);
        }
    }

    // The evidence gate: the binary fails loudly when the run did not
    // produce a convincing walkthrough, so the evidence line is a claim the
    // process staked its exit code on.
    let fraction = if frames > 0 {
        grounded_frames as f32 / frames as f32
    } else {
        0.0
    };
    let ok = moved > 400.0 && jumps >= 1 && fraction > 0.5;
    println!(
        "{NAME}: moved={moved:.1} ups jumps={jumps} grounded={grounded_frames}/{frames} seed={} evidence={}",
        args.seed,
        if ok { "ok" } else { "insufficient" }
    );
    if !ok {
        std::process::exit(1);
    }
}

fn ensure_parent(path: &str) {
    if let Some(parent) = std::path::Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
}

/// The windowed application: mouse-look, WASD and jump through the
/// [`PlayerController`], with a click grabbing the cursor and ESC releasing
/// it.
///
/// The window and engine are built in [`ApplicationHandler::resumed`], the
/// first place a non-deprecated `ActiveEventLoop` is available. Simulation
/// advances in `about_to_wait`; drawing happens in `RedrawRequested`, never
/// from `about_to_wait` (drawing from it presented a frame the window server
/// never composited — a black window on macOS, demo main.rs).
struct App {
    engine: Option<Engine>,
    scene: Option<Scene>,
    player: Option<PlayerController>,
    hud: OverlayCmds,
    args: Args,
    sim_time: f32,
    next_evidence: f32,
    /// True while the cursor is captured for mouse-look. ESC releases it.
    captured: bool,
}

impl App {
    /// Capture the cursor for mouse-look. `Confined` is not implemented on
    /// macOS, so `Locked` — the pointer-lock mode the FPS convention uses —
    /// is the only grab that works everywhere the engine runs.
    fn capture_cursor(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let Some(window) = engine.window.as_ref() else {
            return;
        };
        let _ = window.set_cursor_grab(winit::window::CursorGrabMode::Locked);
        window.set_cursor_visible(false);
        self.captured = true;
    }

    /// Release the cursor.
    fn release_cursor(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let Some(window) = engine.window.as_ref() else {
            return;
        };
        let _ = window.set_cursor_grab(winit::window::CursorGrabMode::None);
        window.set_cursor_visible(true);
        self.captured = false;
    }

    /// Cursor-grab handling: ESC always releases the cursor; a click
    /// recaptures it. Kept as its own `&mut self` method so the engine
    /// borrow ends before the player step reborrows it.
    fn frame_grab(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let input = engine.input_state().clone();
        if input.was_pressed(Key::Escape) {
            self.release_cursor();
            return;
        }
        if !self.captured && input.buttons_pressed.contains(&Button::Left) {
            self.capture_cursor();
        }
    }

    /// Draw one frame into the window's swapchain, crosshair over the scene.
    fn draw(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let Some(scene) = self.scene.as_ref() else {
            return;
        };
        let Some(player) = self.player.as_ref() else {
            return;
        };
        let aspect = engine.width as f32 / engine.height as f32;
        engine.camera = player.camera(aspect);
        let view = scene.scene_view(engine.camera, self.sim_time);
        let (w, h) = (engine.width as f32, engine.height as f32);
        self.hud.begin(w, h);
        self.hud
            .crosshair(w * 0.5, h * 0.5, 10.0, 4.0, [1.0, 1.0, 1.0, 0.85]);
        engine.render_view_with_overlay(view, &mut self.hud);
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
        // The overlay's GPU side is built once; per-frame commands are pushed
        // through `render_view_with_overlay`.
        engine.build_overlay();
        let scene = Scene::new(&mut engine);
        let player =
            PlayerController::new(&mut engine.physics, Vec3::ZERO, PlayerConfig::default());
        self.hud = OverlayCmds::new(engine.width as f32, engine.height as f32);
        self.engine = Some(engine);
        self.scene = Some(scene);
        self.player = Some(player);
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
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

    /// Advance one frame: cursor-grab handling, the player step, the evidence
    /// line, then ask for a redraw. Drawing happens in `RedrawRequested`.
    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        self.frame_grab();
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let Some(player) = self.player.as_mut() else {
            return;
        };
        // While the cursor is free the controller still steps — gravity keeps
        // the capsule on the floor — but with no movement intent, so keys
        // typed outside mouse-look cannot walk the player around.
        let steer = if self.captured {
            engine.input_state().clone()
        } else {
            InputState::default()
        };
        engine.simulate(STEP);
        player.update(&steer, &mut engine.physics, STEP);
        self.sim_time += STEP;
        if self.sim_time >= self.next_evidence {
            let pos = player.position();
            println!(
                "{NAME}: t={:.0}s pos=({:.1},{:.1},{:.1}) grounded={}",
                self.next_evidence, pos.x, pos.y, pos.z, player.grounded
            );
            self.next_evidence += 1.0;
        }
        // The windowed path never goes through `Engine::frame`, the only
        // caller of `InputState::end_frame` — without this clear the pressed
        // edges and the accumulated mouse delta would carry across frames.
        engine.input.state_mut().end_frame();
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
        player: None,
        hud: OverlayCmds::new(args.width as f32, args.height as f32),
        args: Args {
            offscreen: args.offscreen,
            frames: args.frames,
            width: args.width,
            height: args.height,
            screenshot: args.screenshot.clone(),
            seed: args.seed,
        },
        sim_time: 0.0,
        next_evidence: 1.0,
        captured: false,
    };
    event_loop
        .run_app(&mut app)
        .unwrap_or_else(|e| fail(&format!("run: {e}")));
}

/// Parse the arguments, then run offscreen or windowed.
fn main() {
    let args = Args::parse();
    if args.offscreen {
        run_offscreen(&args);
    } else {
        run_windowed(&args);
    }
}
