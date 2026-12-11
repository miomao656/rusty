#![allow(dead_code)]
// The editor is a binary crate; several panel and model
// helpers exist for the test suite and the module APIs rather than the binary's
// hot path, so dead-code lint is silenced crate-wide.

//! The editor's entry point: argument parsing, the windowed winit loop and the
//! headless offscreen loop that writes the screenshot evidence.
//!
//! Both loops drive the same [`EditorApp`]: advance the clock, render the
//! engine's 3D scene on its wgpu 31 device and read it back, build the egui UI
//! on a wgpu 30 device, then paint the egui frame into the window's wgpu 30
//! surface or the offscreen wgpu 30 screenshot target.
//! `--offscreen --frames N --screenshot PATH` runs the headless loop with no
//! window; `--scene PATH` loads a scene on start.
//!
//! The argument parser, the winit→egui event conversion, the resize hook and
//! the per-frame windowed/offscreen render live in [`app`] so the integration
//! tests in `tests/` can drive them through the library surface; this file keeps
//! the two loop drivers, the screenshot capture and the demo scene.

use egui_dock::DockState;
use rusty::Engine;

// The binary re-exports the library's modules so the crate root — and the unit
// tests in `tests.rs` — reach the same code the integration tests drive through
// `editor::app::…`.
pub use editor::app;
pub use editor::app::Args;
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
// The frame drivers live in the library so the integration tests can reach them.
use editor::app::{render_egui, run_windowed_frame};

/// A short alias for the wgpu 30 crate egui-wgpu renders through.
use egui_wgpu::wgpu as wgpu30;

fn main() {
    let args = Args::parse();
    if args.offscreen {
        run_offscreen(&args);
    } else {
        run_windowed(&args);
    }
}

/// Build an engine and app for the offscreen evidence path, run `frames`
/// frames, and write the screenshot when asked.
pub fn run_offscreen(args: &Args) {
    let engine = Engine::new(None, None, args.width, args.height, 1.0 / 60.0, 4);
    let mut app = EditorApp::new(engine, (args.width, args.height), true, None);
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

    for frame in 0..args.frames {
        app.tick();
        // Debounced: one save can emit a burst of events; react once, after
        // the file system has been quiet for a moment.
        if app.watcher.poll_settled(0.4) {
            app.engine
                .log
                .info("content changed", app.engine.clock.time.elapsed);
        }
        app.render_scene();
        app.upload_viewport();

        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(args.width as f32, args.height as f32),
            )),
            predicted_dt: 1.0 / 60.0,
            ..egui::RawInput::default()
        };
        app.ctx.begin_pass(raw);
        ui::run_ui(&mut app, &mut dock);
        let output = app.ctx.end_pass();
        let pixels_per_point = output.pixels_per_point;

        if let Some(view) = app.screen_view.clone() {
            render_egui(
                &mut app,
                output,
                &view,
                (args.width, args.height),
                pixels_per_point,
                [0.1, 0.11, 0.12, 1.0],
            );
        }
        app.record_profiler_frame();

        if frame + 1 >= args.frames
            && let Some(path) = &args.screenshot
            && let Err(e) = capture_screenshot(&mut app, path, args.width, args.height)
        {
            eprintln!("editor: screenshot failed: {e}");
            std::process::exit(1);
        }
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

/// Read the offscreen wgpu 30 screenshot target back and write it as a BMP.
fn capture_screenshot(
    app: &mut EditorApp,
    path: &str,
    width: u32,
    height: u32,
) -> Result<(), String> {
    let Some(screen) = app.screen_texture.as_ref() else {
        return Err("no offscreen target to capture".to_string());
    };
    let device = app.ui_device.clone();
    let queue = app.ui_queue.clone();
    // Same 256-byte row alignment wgpu enforces on bytes_per_row as the
    // engine's readback; arbitrary capture widths are not multiples of 64.
    let row_bytes = (width * 4) as usize;
    let bytes_per_row = row_bytes.div_ceil(256) * 256;
    let buffer = device.create_buffer(&wgpu30::BufferDescriptor {
        label: Some("screenshot"),
        size: bytes_per_row as u64 * u64::from(height),
        usage: wgpu30::BufferUsages::COPY_DST | wgpu30::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu30::CommandEncoderDescriptor {
        label: Some("screenshot encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu30::TexelCopyTextureInfo {
            texture: screen,
            mip_level: 0,
            origin: wgpu30::Origin3d::ZERO,
            aspect: wgpu30::TextureAspect::All,
        },
        wgpu30::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu30::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row as u32),
                rows_per_image: Some(height),
            },
        },
        wgpu30::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let (tx, rx) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu30::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
    let _ = device.poll(wgpu30::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| format!("screenshot map failed: {e}"))?
        .map_err(|e| format!("screenshot map failed: {e:?}"))?;
    let mapped = buffer
        .slice(..)
        .get_mapped_range()
        .expect("screenshot mapped");
    // Strip the row padding.
    let mut rgba = vec![0u8; row_bytes * height as usize];
    for row in 0..height {
        let src = row as usize * bytes_per_row;
        let dst = row as usize * row_bytes;
        rgba[dst..dst + row_bytes].copy_from_slice(&mapped[src..src + row_bytes]);
    }
    drop(mapped);
    buffer.unmap();
    screenshot::write_bmp(path, width, height, &rgba)
}

/// Spawn a small demo scene so the offscreen screenshot shows a populated
/// editor: a few nodes, a light and a selected node with a transform.
pub fn seed_demo_scene(app: &mut EditorApp) {
    if !app.engine.scene.nodes().is_empty() {
        return;
    }
    let root = scene_ops::add_node(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        "Root",
        None,
    );
    let cube = scene_ops::add_node(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        "Cube",
        Some(root),
    );
    scene_ops::set_position(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        cube,
        rusty::math::Vec3::new(0.0, 0.5, 0.0),
    );
    scene_ops::add_component(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        &app.engine.registry,
        cube,
        "MeshHandle",
    );
    let light = scene_ops::add_node(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        "Light",
        Some(root),
    );
    scene_ops::set_position(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        light,
        rusty::math::Vec3::new(3.0, 4.0, 3.0),
    );
    scene_ops::add_component(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        &app.engine.registry,
        light,
        "Light",
    );
    app.select(Some(cube));
    app.undo.clear();
    app.dirty = false;
}
