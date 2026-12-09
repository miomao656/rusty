#![allow(dead_code)] // The editor is a binary crate; several panel and model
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

use engine::Engine;
use egui_dock::DockState;

mod app;
mod console;
mod content;
mod gltf_export;
mod gizmo;
mod hierarchy;
mod inspector;
mod profiler_model;
mod screenshot;
mod scene_ops;
mod tab;
mod ui;
mod undo;
mod viewport;
mod watcher;

#[cfg(test)]
mod tests;

use app::EditorApp;
use tab::Tab;

/// The default window size when none is given.
const DEFAULT_WIDTH: u32 = 1600;
/// The default window height when none is given.
const DEFAULT_HEIGHT: u32 = 900;

/// The parsed command line.
struct Args {
    offscreen: bool,
    frames: u32,
    screenshot: Option<String>,
    scene: Option<String>,
    width: u32,
    height: u32,
}

impl Args {
    /// Parse the command line, falling back to defaults for anything absent.
    fn parse() -> Args {
        let mut args = Args {
            offscreen: false,
            frames: 1,
            screenshot: None,
            scene: None,
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
        };
        let mut iter = std::env::args().skip(1);
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--offscreen" => args.offscreen = true,
                "--frames" => {
                    if let Some(v) = iter.next() {
                        args.frames = v.parse().unwrap_or(1);
                    }
                }
                "--screenshot" => {
                    if let Some(v) = iter.next() {
                        args.screenshot = Some(v);
                    }
                }
                "--scene" => {
                    if let Some(v) = iter.next() {
                        args.scene = Some(v);
                    }
                }
                "--width" => {
                    if let Some(v) = iter.next() {
                        args.width = v.parse().unwrap_or(DEFAULT_WIDTH);
                    }
                }
                "--height" => {
                    if let Some(v) = iter.next() {
                        args.height = v.parse().unwrap_or(DEFAULT_HEIGHT);
                    }
                }
                _ => {}
            }
        }
        args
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

/// Build an engine and app for the offscreen evidence path, run `frames`
/// frames, and write the screenshot when asked.
fn run_offscreen(args: &Args) {
    let engine = Engine::new(None, None, args.width, args.height, 1.0 / 60.0, 4);
    let mut app = EditorApp::new(engine, (args.width, args.height), true, None);
    let mut dock: DockState<Tab> = tab::build_dock_state();
    if let Some(scene) = &args.scene {
        if let Err(e) = app.open_scene(scene) {
            app.engine.log.error(format!("could not load scene: {e}"), 0.0);
        }
    }
    seed_demo_scene(&mut app);
    let _ = app.watcher.watch(".");

    for frame in 0..args.frames {
        app.tick();
        if app.watcher.poll() {
            app.engine.log.info("content changed", app.engine.clock.time.elapsed);
        }
        app.render_scene();
        app.upload_viewport();

        let mut raw = egui::RawInput::default();
        raw.screen_rect = Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(args.width as f32, args.height as f32),
        ));
        raw.predicted_dt = 1.0 / 60.0;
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

        if frame + 1 >= args.frames {
            if let Some(path) = &args.screenshot {
                if let Err(e) = capture_screenshot(&mut app, path, args.width, args.height) {
                    eprintln!("editor: screenshot failed: {e}");
                    std::process::exit(1);
                }
            }
        }
    }
}

/// Build and run the windowed winit loop.
#[allow(deprecated)] // winit 0.30 deprecates `EventLoop::create_window`/`run` in favour of the ApplicationHandler API.
fn run_windowed(args: &Args) {
    use winit::event::WindowEvent;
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
    if let Some(scene) = &args.scene {
        if let Err(e) = app.open_scene(scene) {
            app.engine.log.error(format!("could not load scene: {e}"), 0.0);
        }
    }
    seed_demo_scene(&mut app);
    let _ = app.watcher.watch(".");

    let mut events: Vec<winit::event::Event<()>> = Vec::new();
    event_loop
        .run(move |event, target| {
            target.set_control_flow(ControlFlow::Wait);
            match event {
                winit::event::Event::WindowEvent { event, window_id } if window_id == window.id() => {
                    match &event {
                        WindowEvent::CloseRequested => target.exit(),
                        WindowEvent::Resized(size) => {
                            app.engine.resize(size.width.max(1), size.height.max(1));
                            app.viewport_size = (size.width.max(1), size.height.max(1));
                            resize_ui(&mut app, size.width.max(1), size.height.max(1));
                        }
                        other => app.engine.handle_event(other),
                    }
                    events.push(winit::event::Event::WindowEvent { event, window_id });
                }
                winit::event::Event::AboutToWait => {
                    let size = window.inner_size();
                    run_windowed_frame(
                        &mut app,
                        &mut dock,
                        &window,
                        &mut events,
                        size.width,
                        size.height,
                    );
                    events.clear();
                    window.request_redraw();
                }
                _ => {}
            }
        })
        .expect("event loop failed");
}

/// Reconfigure the engine's wgpu 31 scene texture after a window resize. The
/// wgpu 30 UI surface is reconfigured by egui-wgpu on the next present.
fn resize_ui(app: &mut EditorApp, width: u32, height: u32) {
    let (w, h) = (width.max(1), height.max(1));
    let format = app.engine.gpu.surface_format;
    app.scene_texture = app.engine.gpu.color_texture(w, h, format, 1);
    app.scene_view = app.scene_texture.create_view(&wgpu::TextureViewDescriptor::default());
    app.viewport_size = (w, h);
}

/// Run one windowed frame: convert the collected winit events into egui input,
/// drive the app, and present the egui frame into the wgpu 30 swapchain.
fn run_windowed_frame(
    app: &mut EditorApp,
    dock: &mut DockState<Tab>,
    window: &winit::window::Window,
    events: &mut Vec<winit::event::Event<()>>,
    width: u32,
    height: u32,
) {
    if width == 0 || height == 0 {
        return;
    }
    let scale = window.scale_factor() as f32;
    let mut raw = egui::RawInput::default();
    raw.screen_rect = Some(egui::Rect::from_min_size(
        egui::pos2(0.0, 0.0),
        egui::vec2(width as f32 / scale, height as f32 / scale),
    ));
    for event in events.iter() {
        if let winit::event::Event::WindowEvent { event, .. } = event {
            if let Some(egui_event) = winit_to_egui(event, scale) {
                raw.events.push(egui_event);
            }
        }
    }

    app.tick();
    if app.watcher.poll() {
        app.engine.log.info("content changed", app.engine.clock.time.elapsed);
    }
    app.render_scene();
    app.upload_viewport();

    app.ctx.begin_pass(raw);
    ui::run_ui(app, dock);
    let output = app.ctx.end_pass();
    let pixels_per_point = output.pixels_per_point * scale;

    // Render the egui frame into the wgpu 30 swapchain and present it.
    let Some(surface) = app.ui_surface.as_ref() else {
        return;
    };
    let frame = match surface.get_current_texture() {
        wgpu30::CurrentSurfaceTexture::Success(f) | wgpu30::CurrentSurfaceTexture::Suboptimal(f) => f,
        _ => return,
    };
    let view = frame
        .texture
        .create_view(&wgpu30::TextureViewDescriptor::default());
    render_egui(app, output, &view, (width, height), pixels_per_point, [0.1, 0.11, 0.12, 1.0]);
    app.ui_queue.present(frame);
    app.record_profiler_frame();
}

/// A short alias for the wgpu 30 crate egui-wgpu renders through.
use egui_wgpu::wgpu as wgpu30;

/// Render the current egui frame into `target`, applying the texture deltas and
/// shapes the frame's [`egui::FullOutput`] carries. The render runs on the wgpu
/// 30 device egui-wgpu owns.
fn render_egui(
    app: &mut EditorApp,
    mut output: egui::FullOutput,
    target: &wgpu30::TextureView,
    size: (u32, u32),
    pixels_per_point: f32,
    clear: [f32; 4],
) {
    let device = app.ui_device.clone();
    let queue = app.ui_queue.clone();

    // Apply the texture deltas egui emitted this frame.
    for (id, deltas) in output.textures_delta.set.drain() {
        for delta in deltas {
            app.egui_renderer.update_texture(&device, &queue, id, &delta);
        }
    }
    for id in output.textures_delta.free.drain() {
        app.egui_renderer.free_texture(&id);
    }

    let paint_jobs = app.ctx.tessellate(output.shapes, pixels_per_point);
    let screen_descriptor = wgpu30_screen_descriptor(size, pixels_per_point);

    let mut encoder = device.create_command_encoder(&wgpu30::CommandEncoderDescriptor {
        label: Some("egui encoder"),
    });
    let user_cmd_bufs = app
        .egui_renderer
        .update_buffers(&device, &queue, &mut encoder, &paint_jobs, &screen_descriptor);
    {
        let pass = encoder.begin_render_pass(&wgpu30::RenderPassDescriptor {
            label: Some("egui pass"),
            color_attachments: &[Some(wgpu30::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu30::Operations {
                    load: wgpu30::LoadOp::Clear(wgpu30::Color {
                        r: clear[0] as f64,
                        g: clear[1] as f64,
                        b: clear[2] as f64,
                        a: clear[3] as f64,
                    }),
                    store: wgpu30::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        app.egui_renderer
            .render(&mut pass.forget_lifetime(), &paint_jobs, &screen_descriptor);
    }
    let mut commands: Vec<wgpu30::CommandBuffer> = user_cmd_bufs.into_iter().collect();
    commands.push(encoder.finish());
    queue.submit(commands);
}

/// Build the egui-wgpu screen descriptor for a given pixel size and scale.
fn wgpu30_screen_descriptor(size: (u32, u32), pixels_per_point: f32) -> egui_wgpu::ScreenDescriptor {
    egui_wgpu::ScreenDescriptor {
        size_in_pixels: [size.0, size.1],
        pixels_per_point,
    }
}

/// Read the offscreen wgpu 30 screenshot target back and write it as a BMP.
fn capture_screenshot(app: &mut EditorApp, path: &str, width: u32, height: u32) -> Result<(), String> {
    let Some(screen) = app.screen_texture.as_ref() else {
        return Err("no offscreen target to capture".to_string());
    };
    let device = app.ui_device.clone();
    let queue = app.ui_queue.clone();
    let buffer = device.create_buffer(&wgpu30::BufferDescriptor {
        label: Some("screenshot"),
        size: (width * height * 4) as u64,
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
                bytes_per_row: Some(width * 4),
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
    buffer.slice(..).map_async(wgpu30::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu30::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| format!("screenshot map failed: {e}"))?
        .map_err(|e| format!("screenshot map failed: {e:?}"))?;
    let mapped = buffer.slice(..).get_mapped_range().expect("screenshot mapped");
    let mut rgba = vec![0u8; mapped.len()];
    rgba.copy_from_slice(&mapped);
    drop(mapped);
    buffer.unmap();
    screenshot::write_bmp(path, width, height, &rgba)
}

/// Convert one winit window event into an egui event, scaling positions by
/// `scale`.
fn winit_to_egui(event: &winit::event::WindowEvent, scale: f32) -> Option<egui::Event> {
    use winit::event::{ElementState, MouseScrollDelta};

    match event {
        winit::event::WindowEvent::CursorMoved { position, .. } => Some(egui::Event::PointerMoved(
            egui::pos2(position.x as f32 / scale, position.y as f32 / scale),
        )),
        winit::event::WindowEvent::MouseWheel { delta, .. } => {
            let y = match delta {
                MouseScrollDelta::LineDelta(_, y) => *y,
                MouseScrollDelta::PixelDelta(p) => p.y as f32 / scale,
            };
            Some(egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, y),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: egui::Modifiers::default(),
            })
        }
        winit::event::WindowEvent::MouseInput { state, button, .. } => Some(egui::Event::PointerButton {
            pos: egui::pos2(0.0, 0.0),
            button: match button {
                winit::event::MouseButton::Left => egui::PointerButton::Primary,
                winit::event::MouseButton::Right => egui::PointerButton::Secondary,
                winit::event::MouseButton::Middle => egui::PointerButton::Middle,
                _ => egui::PointerButton::Extra1,
            },
            pressed: *state == ElementState::Pressed,
            modifiers: egui::Modifiers::default(),
        }),
        winit::event::WindowEvent::KeyboardInput { event, .. } => {
            let pressed = event.state == ElementState::Pressed;
            if let Some(text) = &event.text {
                return Some(egui::Event::Text(text.to_string()));
            }
            if let Some(key) = egui_key(&event.logical_key) {
                return Some(egui::Event::Key {
                    key,
                    physical_key: Some(key),
                    pressed,
                    repeat: false,
                    modifiers: egui::Modifiers::default(),
                });
            }
            None
        }
        winit::event::WindowEvent::Focused(focused) => Some(egui::Event::WindowFocused(*focused)),
        _ => None,
    }
}

/// Map a winit logical key to an egui key.
fn egui_key(key: &winit::keyboard::Key) -> Option<egui::Key> {
    use egui::Key;
    use winit::keyboard::{Key as WinitKey, NamedKey};
    match key {
        WinitKey::Named(NamedKey::Space) => Some(Key::Space),
        WinitKey::Named(NamedKey::Enter) => Some(Key::Enter),
        WinitKey::Named(NamedKey::Tab) => Some(Key::Tab),
        WinitKey::Named(NamedKey::Escape) => Some(Key::Escape),
        WinitKey::Named(NamedKey::Backspace) => Some(Key::Backspace),
        WinitKey::Named(NamedKey::ArrowUp) => Some(Key::ArrowUp),
        WinitKey::Named(NamedKey::ArrowDown) => Some(Key::ArrowDown),
        WinitKey::Named(NamedKey::ArrowLeft) => Some(Key::ArrowLeft),
        WinitKey::Named(NamedKey::ArrowRight) => Some(Key::ArrowRight),
        WinitKey::Named(NamedKey::Shift) => Some(Key::ShiftLeft),
        WinitKey::Named(NamedKey::Control) => Some(Key::ControlLeft),
        WinitKey::Named(NamedKey::Alt) => Some(Key::AltLeft),
        WinitKey::Character(c) => {
            let s = c.to_ascii_uppercase();
            match s.as_str() {
                "A" => Some(Key::A),
                "B" => Some(Key::B),
                "C" => Some(Key::C),
                "D" => Some(Key::D),
                "E" => Some(Key::E),
                "F" => Some(Key::F),
                "G" => Some(Key::G),
                "H" => Some(Key::H),
                "I" => Some(Key::I),
                "J" => Some(Key::J),
                "K" => Some(Key::K),
                "L" => Some(Key::L),
                "M" => Some(Key::M),
                "N" => Some(Key::N),
                "O" => Some(Key::O),
                "P" => Some(Key::P),
                "Q" => Some(Key::Q),
                "R" => Some(Key::R),
                "S" => Some(Key::S),
                "T" => Some(Key::T),
                "U" => Some(Key::U),
                "V" => Some(Key::V),
                "W" => Some(Key::W),
                "X" => Some(Key::X),
                "Y" => Some(Key::Y),
                "Z" => Some(Key::Z),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Spawn a small demo scene so the offscreen screenshot shows a populated
/// editor: a few nodes, a light and a selected node with a transform.
fn seed_demo_scene(app: &mut EditorApp) {
    if !app.engine.scene.nodes().is_empty() {
        return;
    }
    let root = scene_ops::add_node(&mut app.engine.scene, &mut app.engine.world, &mut app.undo, "Root", None);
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
        engine::math::Vec3::new(0.0, 0.5, 0.0),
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
        engine::math::Vec3::new(3.0, 4.0, 3.0),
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