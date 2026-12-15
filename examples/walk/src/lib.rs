//! walk — the first-person walkthrough example.
//!
//! A generated world under the procedural sky — concrete floor, a
//! deterministic forest, a raised stream canal with animated wave water, a
//! walk-in house with a gable roof and a ring of distant mountains — crossed
//! by the engine's
//! [`PlayerController`]: a capsule body driven by [`InputState`] through look,
//! move, jump and view bob, with collision through the rapier character
//! controller. The world is built by [`scene::Scene`], entirely from the
//! run's seed: the same seed always produces the same forest, the same
//! evidence and the same screenshot.
//!
//! Windowed, the example is a mouse-look FPS: a click grabs the cursor
//! (pointer lock), the mouse points the camera, WASD walks, Space jumps and
//! ESC releases the cursor. A crosshair marks the centre of the screen.
//! Jumps and landings play the synthesised `Sfx::Jump`/`Sfx::Land` through
//! the engine's audio seam (silent on the offscreen `NullAudio` backend).
//!
//! Offscreen, the example runs a deterministic script — idle, hold W, hold D,
//! a jump, idle — and prints its evidence: per simulated second the position
//! and grounding, and a final line with the total horizontal distance moved,
//! the jump count, the grounded-frame fraction and the scene's contents
//! (tree count, stream, house, mountain count, a forest fingerprint and the
//! light count, the animal count, the frames any animal walked, an animal
//! fingerprint and the stream's final wave phase). Four procedural
//! quadrupeds wander the ground near the path's end on a seeded state
//! machine ([`animal`]), skinned and animated every frame — through
//! `GpuSkin` + `Renderer::add_skinned_mesh` where the adapter reports
//! compute, the CPU `skin()` bake otherwise (`skinning=gpu|cpu` in the
//! evidence, with a `caps compute=` line at startup; see the `animal`
//! module). The binary exits non-zero when the run did not produce a convincing
//! walk (`moved > 400` ups, `jumps >= 1`, grounded fraction `> 0.5`) or a
//! convincing world (`trees >= 30`, `mountains >= 8`, `animals >= 3`), so the
//! evidence line is the proof, not a log.
//!
//! The windowed path drives `Engine`'s pieces directly (events through
//! [`Engine::handle_event`], one frame per `about_to_wait`), so it clears the
//! input edges itself each frame — `Engine::frame`, the only caller of
//! `InputState::end_frame`, is not on this path.
//!
//! Android: the same application builds as the `libmain` cdylib and enters
//! through [`android_main`] (winit's NativeActivity path); the [`App`], the
//! windowed loop and the evidence are unchanged — stdout goes to logcat.
//! Both entries are the engine's (`rusty::platform::run_native` on desktop,
//! `rusty::platform::run_android` here): this crate only exports the
//! unmangled `android_main` symbol the manifest's `lib_name` resolves to.
//! Touch replaces mouse and keyboard through [`rusty::input::touch`]
//! (re-exported here as [`touch`]), a pure state machine: left-half
//! virtual stick to walk, right-half drag to look, right-half tap to
//! jump.

use rusty::audio::Sfx;
use rusty::input::{Button, InputState, Key};
use rusty::player::{PlayerConfig, PlayerController};
use rusty::render::overlay::OverlayCmds;
use rusty::{Engine, Vec3};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;
use winit::window::{WindowAttributes, WindowId};

#[cfg(target_os = "android")]
use rusty::platform::AndroidApp;
#[cfg(target_os = "android")]
use std::time::Instant;
#[cfg(target_os = "android")]
use winit::event::TouchPhase;

mod animal;
mod scene;
pub use rusty::input::touch;
mod water;

#[cfg(target_os = "android")]
use rusty::input::touch::TouchState;
use scene::Scene;

const STEP: f32 = 1.0 / 60.0;
const NAME: &str = "walk";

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
    let mut scene = Scene::new(&mut engine, args.seed);
    println!("{NAME}: caps compute={}", engine.caps.compute);
    // PlayerController needs concrete RapierWorld access.
    let mut player = if let Some(rapier) = engine.physics_as_rapier() {
        PlayerController::new(rapier, Vec3::ZERO, PlayerConfig::default())
    } else {
        panic!("Walk example requires the built-in RapierWorld backend");
    };

    let mut sim_time = 0.0f32;
    let mut next_evidence = 1.0f32;
    // Landing-sound edge state: starts grounded so the spawn settle (the
    // controller's first grounded report) does not play a land thump.
    let mut was_grounded = true;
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
            engine.play_sfx(Sfx::Jump, player.feet(), 0.8, 1.0);
        }
        engine.simulate(STEP);
        // PlayerController::update needs concrete RapierWorld access.
        if let Some(rapier) = engine.physics_as_rapier() {
            player.update(&input, rapier, STEP);
        }
        // Landing after being airborne plays the land thump. Offscreen the
        // backend is silent `NullAudio`, so this has no device side effects.
        if !was_grounded && player.grounded {
            engine.play_sfx(Sfx::Land, player.feet(), 0.8, 1.0);
        }
        was_grounded = player.grounded;
        // The herd wanders, animates, skins and uploads itself.
        scene.animals.update(&mut engine, STEP);
        sim_time += STEP;
        // The stream's waves are pure functions of sim_time — the same clock
        // the evidence line reports — so the water is deterministic and the
        // final drawn frame matches the reported `waterphase=`.
        scene.water.step(&mut engine, sim_time);
        let pos = player.position();
        moved += ((pos.x - prev.x).powi(2) + (pos.y - prev.y).powi(2)).sqrt();
        prev = pos;
        if player.grounded {
            grounded_frames += 1;
        }
        if sim_time >= next_evidence {
            println!(
                "{NAME}: t={:.0}s pos=({:.1},{:.1},{:.1}) grounded={} skinning={}",
                next_evidence, pos.x, pos.y, pos.z, player.grounded, scene.animals.skin_path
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
    // produce a convincing walkthrough or a convincing world, so the
    // evidence line is a claim the process staked its exit code on. The
    // stream and the house are part of the scene by construction
    // (scene.rs builds them unconditionally), so the line reports them as
    // on.
    let fraction = if frames > 0 {
        grounded_frames as f32 / frames as f32
    } else {
        0.0
    };
    let ok = moved > 400.0
        && jumps >= 1
        && fraction > 0.5
        && scene.trees >= 30
        && scene.mountains >= 8
        && scene.animals.count >= 3;
    println!(
        "{NAME}: moved={moved:.1} ups jumps={jumps} grounded={grounded_frames}/{frames} trees={} stream=on house=on mountains={} treehash={} lights={} animals={} walking={} animalhash={} waterphase={:.2} skinning={} seed={} evidence={}",
        scene.trees,
        scene.mountains,
        scene.treehash,
        scene.light_count,
        scene.animals.count,
        scene.animals.walking_frames,
        scene.animals.hash(args.seed),
        water::water_phase(sim_time),
        scene.animals.skin_path,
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
/// it. On Android the same struct runs with touch input through
/// [`rusty::input::touch`].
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
    /// Grounding on the previous windowed frame, for the landing-sound
    /// edge. Starts grounded so the spawn settle plays no land thump.
    prev_grounded: bool,
    /// Android only: the touch state machine, and the clock its tap
    /// durations are measured against.
    #[cfg(target_os = "android")]
    touch: TouchState,
    #[cfg(target_os = "android")]
    touch_start: Instant,
}

impl App {
    /// The windowed application for one run's args.
    fn new(args: &Args) -> Self {
        Self {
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
            prev_grounded: true,
            #[cfg(target_os = "android")]
            touch: TouchState::new(args.width as f32, args.height as f32),
            #[cfg(target_os = "android")]
            touch_start: Instant::now(),
        }
    }

    /// Capture the cursor for mouse-look. `Confined` is not implemented on
    /// macOS, so `Locked` — the pointer-lock mode the FPS convention uses —
    /// is the only grab that works everywhere the engine runs.
    fn capture_cursor(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        // Grab + visibility are the engine's window policy.
        engine.set_cursor_captured(true);
        self.captured = true;
    }

    /// Release the cursor.
    fn release_cursor(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        engine.set_cursor_captured(false);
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

    /// Feed one winit touch event through the [`rusty::input::touch`]
    /// state machine and fold the outputs into the engine's input
    /// state via `InputState::apply_touch` — the same `InputState`
    /// the player reads, so the controller needs no Android-specific
    /// path. The halves follow the live window size, so a rotation
    /// re-splits the screen from the next event.
    #[cfg(target_os = "android")]
    fn touch_step(&mut self, t: &winit::event::Touch) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        self.touch
            .set_size(engine.width as f32, engine.height as f32);
        let (x, y) = (t.location.x as f32, t.location.y as f32);
        let now = self.touch_start.elapsed().as_secs_f64();
        let event = match t.phase {
            TouchPhase::Started => self.touch.down(x, y, t.id, now),
            TouchPhase::Moved => self.touch.move_(x, y, t.id, now),
            TouchPhase::Ended => self.touch.up(x, y, t.id, now),
            TouchPhase::Cancelled => self.touch.cancel(x, y, t.id, now),
        };
        engine.input.state_mut().apply_touch(&event);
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
        let scene = Scene::new(&mut engine, self.args.seed);
        println!("{NAME}: caps compute={}", engine.caps.compute);
        // PlayerController needs concrete RapierWorld access.
        let player = if let Some(rapier) = engine.physics_as_rapier() {
            PlayerController::new(rapier, Vec3::ZERO, PlayerConfig::default())
        } else {
            panic!("Walk example requires the built-in RapierWorld backend");
        };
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
            // Android touch arrives only here — never as cursor or button
            // events — and maps onto the same input state the player reads.
            #[cfg(target_os = "android")]
            WindowEvent::Touch(t) => self.touch_step(&t),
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
        // typed outside mouse-look cannot walk the player around. Android has
        // no cursor to grab: touch *is* the capture, so the state always
        // steers there.
        let steer = if self.captured || cfg!(target_os = "android") {
            engine.input_state().clone()
        } else {
            InputState::default()
        };
        // The jump edge and the pre-step grounding are read before the
        // controller steps, so the sounds below fire on the same frame.
        let was_grounded = self.prev_grounded;
        let jumping = steer.was_pressed(Key::Space) && player.grounded;
        engine.simulate(STEP);
        // PlayerController::update needs concrete RapierWorld access.
        if let Some(rapier) = engine.physics_as_rapier() {
            player.update(&steer, rapier, STEP);
        }
        if jumping {
            engine.play_sfx(Sfx::Jump, player.feet(), 0.8, 1.0);
        } else if !was_grounded && player.grounded {
            engine.play_sfx(Sfx::Land, player.feet(), 0.8, 1.0);
        }
        self.prev_grounded = player.grounded;
        // The herd steps with the simulation; `RedrawRequested` only draws.
        if let Some(scene) = self.scene.as_mut() {
            scene.animals.update(engine, STEP);
        }
        self.sim_time += STEP;
        // The stream's waves follow the same sim_time clock as the offscreen
        // path, so the windowed water animates identically.
        if let Some(scene) = self.scene.as_mut() {
            scene.water.step(engine, self.sim_time);
        }
        if self.sim_time >= self.next_evidence {
            let pos = player.position();
            let skin_path = self
                .scene
                .as_ref()
                .map_or("cpu", |scene| scene.animals.skin_path);
            println!(
                "{NAME}: t={:.0}s pos=({:.1},{:.1},{:.1}) grounded={} skinning={}",
                self.next_evidence, pos.x, pos.y, pos.z, player.grounded, skin_path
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

/// Run the windowed application through the engine's desktop entry
/// ([`rusty::platform::run_native`]); Android's entry is [`android_main`],
/// which runs the same [`App`] through `rusty::platform::run_android` —
/// this path is never taken there.
fn run_windowed(args: &Args) {
    #[cfg(not(target_os = "android"))]
    {
        rusty::platform::run_native(|| App::new(args)).unwrap_or_else(|e| fail(&e));
    }
    // Android: `main`/`run` is not the entry point — `android_main` is, and
    // it owns the event loop. Degrade to a no-op rather than panic if the
    // (non-app) Android binary is ever run directly.
    #[cfg(target_os = "android")]
    let _ = args;
}

/// Parse the arguments, then run offscreen or windowed. The desktop
/// executable's entry; Android enters through [`android_main`].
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
/// drawing are unchanged; touch replaces mouse and keyboard through
/// [`rusty::input::touch`]. android-activity resolves this by the
/// unmangled `android_main` symbol in the `libmain` cdylib, hence
/// `no_mangle` here (the symbol must live in the app crate, not in
/// `rusty`).
#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
pub fn android_main(app: AndroidApp) {
    rusty::platform::run_android(app, || App::new(&android_args())).unwrap_or_else(|e| fail(&e));
}

/// The Android run shape: a NativeActivity has no command line worth
/// parsing, so the default world and the windowed path are the only ones.
#[cfg(target_os = "android")]
fn android_args() -> Args {
    Args {
        offscreen: false,
        frames: 300,
        width: 960,
        height: 600,
        screenshot: None,
        seed: 0,
    }
}
