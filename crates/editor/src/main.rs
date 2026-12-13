#![allow(dead_code)]
// The editor is a binary crate; several panel and model
// helpers exist for the test suite and the module APIs rather than the binary's
// hot path, so dead-code lint is silenced crate-wide.

//! The editor's entry point: argument parsing and the windowed winit loop.
//!
//! Both loops drive the same [`EditorApp`]: advance the clock, render the
//! engine's 3D scene on its wgpu 31 device and read it back, build the egui UI
//! on a wgpu 30 device, then paint the egui frame into the window's wgpu 30
//! surface or the offscreen wgpu 30 screenshot target. The headless
//! `--offscreen --frames N --screenshot PATH` loop lives in
//! [`editor::app::run_offscreen`] so the integration tests can drive it; it
//! runs on a fixed virtual clock so two processes reproduce byte-identical
//! screenshots.
//!
//! The argument parser, the winit→egui event conversion, the resize hook and
//! the per-frame windowed/offscreen render live in [`app`] so the integration
//! tests in `tests/` can drive them through the library surface; this file keeps
//! the windowed loop driver and `main`.

// The binary re-exports the library's modules so the crate root — and the unit
// tests in `tests.rs` — reach the same code the integration tests drive through
// `editor::app::…`.
pub use editor::app;
pub use editor::app::Args;
pub use editor::app::run_offscreen;
pub use editor::app::tab;
pub use editor::app::tab::Tab;
pub use editor::app::ui;
pub use editor::console;
pub use editor::content;
pub use editor::gizmo;
pub use editor::hierarchy;
pub use editor::inspector;
pub use editor::profiler_model;
pub use editor::scene_ops;
pub use editor::screenshot;
pub use editor::undo;
pub use editor::viewport;

#[cfg(test)]
mod tests;

use app::EditorApp;
use egui_dock::DockState;
use rusty::Engine;
// The frame drivers live in the library so the integration tests can reach them.
use editor::app::{run_windowed_frame, seed_demo_scene};

fn main() {
    let args = Args::parse();
    if args.offscreen {
        run_offscreen(&args);
    } else {
        run_windowed(&args);
    }
}

/// Build and run the windowed winit loop.
#[allow(deprecated)] // winit 0.30 deprecates `EventLoop::create_window`/`run` in favour of the ApplicationHandler API.
fn run_windowed(args: &Args) {
    use winit::event_loop::{ControlFlow, EventLoop};

    let event_loop = EventLoop::new().expect("no event loop");
    let window = event_loop
        .create_window(winit::window::WindowAttributes::default().with_title("pi editor"))
        .expect("no window");

    // The engine renders offscreen on its wgpu 31 device; the egui wgpu 30
    // surface is created on the window inside `EditorApp::new`.
    let engine = Engine::new(None, None, args.width, args.height, 1.0 / 60.0, 4);
    let mut app = EditorApp::new(engine, (args.width, args.height), false, Some(&window));
    let mut dock: DockState<Tab> = tab::build_dock_state();
    if let Some(scene) = &args.scene
        && let Err(e) = app.open_scene(scene)
    {
        app.engine
            .log
            .error(format!("could not load scene: {e}"), 0.0);
    }
    seed_demo_scene(&mut app);
    let _ = app.watcher.watch(".");

    let mut events: Vec<winit::event::Event<()>> = Vec::new();
    event_loop
        .run(move |event, target| {
            target.set_control_flow(ControlFlow::Wait);
            match event {
                winit::event::Event::WindowEvent { event, window_id }
                    if window_id == window.id() =>
                {
                    if app::windowed_event(&mut app, window_id, event, &mut events) {
                        target.exit();
                    }
                }
                winit::event::Event::AboutToWait => {
                    let size = window.inner_size();
                    run_windowed_frame(
                        &mut app,
                        &mut dock,
                        window.scale_factor() as f32,
                        &mut events,
                        size.width,
                        size.height,
                    );
                    events.clear();
                    // The Quit menu button sets the flag; the UI has no other
                    // handle on the event loop.
                    if app.should_quit {
                        target.exit();
                        return;
                    }
                    window.request_redraw();
                }
                _ => {}
            }
        })
        .expect("event loop failed");
}
