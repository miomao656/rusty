//! The editor application: owns the engine, the egui context, the two GPU
//! devices and every panel's state, and drives one frame of the editor.
//!
//! The engine renders on a wgpu 31 device; egui-wgpu 0.38 renders on a wgpu 30
//! device. The two are bridged through the CPU: the engine renders the 3D scene
//! into an offscreen wgpu 31 texture, the editor reads it back, and uploads it
//! to egui as a texture that the viewport panel paints. A frame is then: advance
//! the clock and simulate, render the engine's scene and read it back, build the
//! egui UI, then paint the egui frame into the window's wgpu 30 surface or the
//! offscreen wgpu 30 screenshot target. The docking state lives in the caller so
//! the app and the dock borrow disjointly while the UI is built.

use egui_dock::DockState;
use rusty::Engine;
use rusty::ecs::Entity;
use rusty::jobs::LogLevel;
use rusty::math::Vec3;

/// A short alias for the wgpu 30 crate egui-wgpu renders through.
use egui_wgpu::wgpu as wgpu30;

use crate::profiler_model::ProfilerHistory;
use crate::undo::CommandStack;
use crate::viewport::Viewport;
use crate::watcher::ContentWatcher;

// The dock tab model, the immediate-mode UI and the binary's entry point are
// re-exported into the library surface here, so the integration tests in
// `tests/` can drive them through `editor::app::…`. The binary declares the
// same code at its crate root via re-exports in `main.rs`, so each file is
// compiled once per target without a module cycle.

/// The dock tabs and the docking-area layout (`src/tab.rs`).
#[path = "tab.rs"]
pub mod tab;
/// The menu bar, the docking area and the seven panels (`src/ui.rs`).
#[path = "ui.rs"]
pub mod ui;

/// A property drag in progress: which inspector row, and the node snapshot
/// captured before the drag's first silent write. The release records one
/// coalesced undo entry from this snapshot to the node's state then.
pub struct PropDrag {
    /// (entity, component name, row index) of the dragged row.
    pub key: (Entity, String, usize),
    /// The node as it was before the drag started.
    pub before: crate::undo::NodeSnapshot,
}

/// The editor application.
pub struct EditorApp {
    /// The engine the editor drives, on its wgpu 31 device.
    pub engine: Engine,
    /// The egui context.
    pub ctx: egui::Context,
    /// The wgpu 30 device egui renders through.
    pub ui_device: egui_wgpu::wgpu::Device,
    /// The wgpu 30 queue egui renders through.
    pub ui_queue: egui_wgpu::wgpu::Queue,
    /// The wgpu 30 surface, in windowed mode.
    pub ui_surface: Option<egui_wgpu::wgpu::Surface<'static>>,
    /// The egui-wgpu renderer, built against the wgpu 30 device.
    pub egui_renderer: egui_wgpu::Renderer,
    /// The wgpu 31 texture the engine renders the 3D scene into.
    pub scene_texture: wgpu::Texture,
    /// A view of the scene texture.
    pub scene_view: wgpu::TextureView,
    /// The width and height the engine renders at.
    pub viewport_size: (u32, u32),
    /// The egui texture fed from the engine's readback, painted into the
    /// viewport panel.
    pub viewport_tex: Option<egui::TextureHandle>,
    /// The offscreen wgpu 30 target the egui frame is rendered into, for
    /// screenshots. `None` in windowed mode.
    pub screen_texture: Option<egui_wgpu::wgpu::Texture>,
    /// A view of the screen texture.
    pub screen_view: Option<egui_wgpu::wgpu::TextureView>,
    /// The currently selected node, shared by the hierarchy, inspector and
    /// viewport.
    pub selected: Option<Entity>,
    /// The undo/redo stack.
    pub undo: CommandStack,
    /// True when the scene has changes that have not been saved.
    pub dirty: bool,
    /// The path the scene was loaded from or last saved to.
    pub scene_path: Option<String>,
    /// The viewport's camera, gizmo and playback state.
    pub viewport: Viewport,
    /// The hierarchy search box.
    pub hierarchy_search: String,
    /// The node whose row is being dragged to reparent, if any.
    pub drag_source: Option<Entity>,
    /// The row currently under the cursor during a reparent drag.
    pub drag_hover: Option<Entity>,
    /// The node whose right-click context menu is open, if any.
    pub hierarchy_menu: Option<Entity>,
    /// The node being renamed, if any.
    pub renaming: Option<Entity>,
    /// The rename text buffer.
    pub rename_buf: String,
    /// The console's minimum level filter.
    pub console_min_level: Option<LogLevel>,
    /// The console search box.
    pub console_search: String,
    /// True when the console autoscrolls.
    pub console_autoscroll: bool,
    /// The profiler timeline.
    pub profiler: ProfilerHistory,
    /// The content browser search box.
    pub content_search: String,
    /// The path the content browser's import buttons read from.
    pub import_path: String,
    /// The path the File menu's Open / Save-as buttons read from and write to.
    pub scene_io_path: String,
    /// Set by the Quit menu button; the frame driver exits the event loop on it.
    pub should_quit: bool,
    /// The property drag in progress, so a whole inspector drag is one undo
    /// entry instead of one per frame.
    pub prop_drag: Option<PropDrag>,
    /// The texture shown in the preview window, if any.
    pub preview_texture: Option<rusty::asset::server::TextureHandle>,
    /// True when the preview window is open.
    pub preview_open: bool,
    /// The content directory watcher.
    pub watcher: ContentWatcher,
    /// The number of frames rendered so far.
    pub frame_count: u64,
    /// The milliseconds the last frame took.
    pub last_frame_ms: f32,
    /// The most recent cursor position, in egui points. winit's `MouseInput`
    /// events carry no position, and egui uses the `pos` of a `PointerButton`
    /// verbatim for `latest_pos`, `interact_pos` and `press_origin` — so the
    /// last `CursorMoved` position is what a click must be reported at.
    pub last_pointer_pos: egui::Pos2,
}

impl EditorApp {
    /// Build an editor app for a window (or offscreen when `window` is `None`).
    ///
    /// `screen_size` is the width and height in pixels of the window, or of the
    /// offscreen screenshot target. The engine renders offscreen on its wgpu 31
    /// device; egui renders on a fresh wgpu 30 device, optionally surfaced on
    /// `window`.
    pub fn new(
        engine: Engine,
        screen_size: (u32, u32),
        offscreen: bool,
        window: Option<&winit::window::Window>,
    ) -> Self {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);

        // The wgpu 30 device egui renders through, independent of the engine's
        // wgpu 31 device.
        let ui_instance = egui_wgpu::wgpu::Instance::new(
            egui_wgpu::wgpu::InstanceDescriptor::new_without_display_handle(),
        );
        let adapter = pollster::block_on(
            ui_instance.request_adapter(&egui_wgpu::wgpu::RequestAdapterOptions::default()),
        )
        .expect("no wgpu 30 adapter for the editor UI");
        let (ui_device, ui_queue) = pollster::block_on(
            adapter.request_device(&egui_wgpu::wgpu::DeviceDescriptor::default()),
        )
        .expect("no wgpu 30 device for the editor UI");

        // The wgpu 30 surface, in windowed mode.
        let ui_surface = window.and_then(|w| {
            let target = unsafe { egui_wgpu::wgpu::SurfaceTargetUnsafe::from_window(w) }
                .expect("no window handle for the UI surface");
            unsafe { ui_instance.create_surface_unsafe(target) }.ok()
        });
        let ui_format = ui_surface
            .as_ref()
            .map_or(egui_wgpu::wgpu::TextureFormat::Bgra8UnormSrgb, |s| {
                s.get_capabilities(&adapter).formats[0]
            });
        if let Some(surface) = ui_surface.as_ref() {
            let caps = surface.get_capabilities(&adapter);
            surface.configure(
                &ui_device,
                &egui_wgpu::wgpu::SurfaceConfiguration {
                    usage: egui_wgpu::wgpu::TextureUsages::RENDER_ATTACHMENT,
                    format: ui_format,
                    color_space: egui_wgpu::wgpu::SurfaceColorSpace::Auto,
                    width: screen_size.0.max(1),
                    height: screen_size.1.max(1),
                    present_mode: egui_wgpu::wgpu::PresentMode::Fifo,
                    alpha_mode: caps.alpha_modes[0],
                    view_formats: vec![],
                    desired_maximum_frame_latency: 2,
                },
            );
        }

        let egui_renderer =
            egui_wgpu::Renderer::new(&ui_device, ui_format, egui_wgpu::RendererOptions::default());

        // The wgpu 31 texture the engine renders the 3D scene into.
        let (vw, vh) = screen_size;
        let format = engine.gpu.surface_format;
        let scene_texture = engine.gpu.color_texture(vw, vh, format, 1);
        let scene_view = scene_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // The offscreen wgpu 30 screenshot target, only in headless mode.
        let (screen_texture, screen_view) = if offscreen {
            let tex = ui_device.create_texture(&egui_wgpu::wgpu::TextureDescriptor {
                label: Some("editor screen"),
                size: egui_wgpu::wgpu::Extent3d {
                    width: vw.max(1),
                    height: vh.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: egui_wgpu::wgpu::TextureDimension::D2,
                format: ui_format,
                usage: egui_wgpu::wgpu::TextureUsages::RENDER_ATTACHMENT
                    | egui_wgpu::wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&egui_wgpu::wgpu::TextureViewDescriptor::default());
            (Some(tex), Some(view))
        } else {
            (None, None)
        };

        let app = Self {
            engine,
            ctx,
            ui_device,
            ui_queue,
            ui_surface,
            egui_renderer,
            scene_texture,
            scene_view,
            viewport_size: (vw, vh),
            viewport_tex: None,
            screen_texture,
            screen_view,
            selected: None,
            undo: CommandStack::new(),
            dirty: false,
            scene_path: None,
            viewport: Viewport::default(),
            hierarchy_search: String::new(),
            drag_source: None,
            drag_hover: None,
            hierarchy_menu: None,
            renaming: None,
            rename_buf: String::new(),
            console_min_level: None,
            console_search: String::new(),
            console_autoscroll: true,
            profiler: ProfilerHistory::new(240),
            content_search: String::new(),
            import_path: String::new(),
            scene_io_path: String::from("scene.ron"),
            should_quit: false,
            prop_drag: None,
            preview_texture: None,
            preview_open: false,
            watcher: ContentWatcher::new(),
            frame_count: 0,
            last_frame_ms: 0.0,
            last_pointer_pos: egui::pos2(0.0, 0.0),
        };
        app.engine.log.info("editor starting", 0.0);
        app
    }

    /// Select a node everywhere: the inspector shows it, the viewport highlights
    /// it.
    pub const fn select(&mut self, entity: Option<Entity>) {
        self.selected = entity;
    }

    /// The inspector's selection, which is the app's selection.
    pub const fn inspector_selection(&self) -> Option<Entity> {
        self.selected
    }

    /// Advance the clock and run the fixed simulation steps, honouring the
    /// viewport's play/pause and time scale.
    pub fn tick(&mut self) {
        self.engine.clock.time.time_scale = if self.viewport.playing {
            self.viewport.time_scale
        } else {
            0.0
        };
        self.engine.tick();
    }

    /// Advance the clock by a fixed virtual delta, for the offscreen evidence
    /// loop ([`run_offscreen`]).
    ///
    /// The windowed loop advances the wall clock; that is right for an
    /// interactive editor but wrong for a screenshot that must reproduce: the
    /// wall clock feeds `time.elapsed` (the sky's cloud animation and the
    /// renderer's per-draw velocity delta, via `SceneView::time`) and
    /// `frame_ms` (the profiler panel's timeline), so two processes running
    /// the same binary and the same frame sequence wrote different BMPs.
    /// A fixed [`OFFSCREEN_DT`] delta makes every offscreen frame a pure
    /// function of the frame index. The simulation never steps in the editor
    /// loop either way (`Engine::tick` only consumes the accumulator), so
    /// pausing changes nothing here.
    pub fn tick_offscreen(&mut self) {
        self.engine.clock.time.time_scale = if self.viewport.playing {
            self.viewport.time_scale
        } else {
            0.0
        };
        self.engine
            .clock
            .time
            .advance(OFFSCREEN_DT, OFFSCREEN_DT * 1000.0);
        self.engine.clock.time.consume_steps();
    }

    /// Render the engine's 3D scene into the wgpu 31 scene texture.
    pub fn render_scene(&mut self) {
        let mut view = self
            .viewport
            .build_scene_view(&mut self.engine, self.selected);
        view.time = self.engine.clock.time.elapsed;
        self.engine.renderer.render(&view, Some(&self.scene_view));
    }

    /// Read the engine's wgpu 31 scene texture back to the CPU as RGBA8.
    pub fn readback_scene(&self) -> Vec<u8> {
        let (w, h) = self.viewport_size;
        let device = self.engine.gpu.device.clone();
        let queue = self.engine.gpu.queue.clone();
        // wgpu requires bytes_per_row to be a multiple of 256 unless
        // UNRESTRICTED_BYTES_PER_ROW is enabled, which the engine does not
        // request — and the windowed path feeds it arbitrary window widths.
        let row_bytes = (w * 4) as usize;
        let bytes_per_row = row_bytes.div_ceil(256) * 256;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene readback"),
            size: bytes_per_row as u64 * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scene readback encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.scene_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row as u32),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let _ = rx.recv();
        let mapped = buffer
            .slice(..)
            .get_mapped_range()
            .expect("scene readback mapped");
        // Strip the 256-byte row padding, then normalise the channel order:
        // the scene target is the surface format, Bgra8UnormSrgb on the
        // platforms this runs on, and egui wants RGBA.
        let mut rgba = vec![0u8; row_bytes * h as usize];
        for row in 0..h {
            let src = row as usize * bytes_per_row;
            let dst = row as usize * row_bytes;
            rgba[dst..dst + row_bytes].copy_from_slice(&mapped[src..src + row_bytes]);
        }
        if self.engine.gpu.surface_format == wgpu::TextureFormat::Bgra8UnormSrgb {
            for px in rgba.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
        }
        drop(mapped);
        buffer.unmap();
        rgba
    }

    /// Upload the engine's readback to egui as the viewport texture.
    pub fn upload_viewport(&mut self) {
        let rgba = self.readback_scene();
        let (w, h) = self.viewport_size;
        let image = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
        self.viewport_tex = Some(self.ctx.load_texture(
            "viewport",
            image,
            egui::TextureOptions::LINEAR,
        ));
    }

    /// Record this frame's timing into the profiler history.
    pub fn record_profiler_frame(&mut self) {
        let frame_ms = self.engine.clock.time.frame_ms;
        self.last_frame_ms = frame_ms;
        let mut record = crate::profiler_model::FrameRecord::new(self.frame_count, frame_ms);
        record.cpu.push(crate::profiler_model::Scope {
            name: "frame".to_string(),
            ms: frame_ms,
            gpu: false,
        });
        self.profiler.push(record);
        self.frame_count += 1;
    }

    /// Undo the last command.
    pub fn undo(&mut self) {
        self.undo
            .undo(&mut self.engine.scene, &mut self.engine.world);
        self.dirty = true;
        self.validate_selection();
    }

    /// Redo the last undone command.
    pub fn redo(&mut self) {
        self.undo
            .redo(&mut self.engine.scene, &mut self.engine.world);
        self.dirty = true;
        self.validate_selection();
    }

    /// Clear the selection when it points at a node that no longer exists, so a
    /// rebuild-style undo or redo never leaves a stale selection.
    pub fn validate_selection(&mut self) {
        if let Some(e) = self.selected
            && !self.engine.scene.contains(e)
        {
            self.selected = None;
        }
    }

    /// New: clear the scene and the undo history.
    pub fn new_scene(&mut self) {
        let nodes = self.engine.scene.nodes();
        for node in nodes {
            if let Some(we) = self.engine.scene.world_entity(node) {
                self.engine.world.despawn(we);
            }
            self.engine.scene.despawn(node);
        }
        self.undo.clear();
        self.selected = None;
        self.scene_path = None;
        self.dirty = false;
        self.engine
            .log
            .info("new scene", self.engine.clock.time.elapsed);
    }

    /// Open the scene at `path`.
    pub fn open_scene(&mut self, path: &str) -> Result<(), String> {
        self.engine.load_scene(path)?;
        self.undo.clear();
        self.selected = None;
        self.scene_path = Some(path.to_string());
        self.dirty = false;
        self.engine.log.info(
            format!("opened scene {path}"),
            self.engine.clock.time.elapsed,
        );
        Ok(())
    }

    /// Save the scene to its current path, or to `path` when given.
    pub fn save_scene(&mut self, path: Option<&str>) -> Result<(), String> {
        let target = path
            .map(std::string::ToString::to_string)
            .or(self.scene_path.clone());
        let Some(target) = target else {
            return Err("no scene path; use Save scene as".to_string());
        };
        self.engine.save_scene(&target)?;
        self.scene_path = Some(target.clone());
        self.dirty = false;
        self.engine.log.info(
            format!("saved scene {target}"),
            self.engine.clock.time.elapsed,
        );
        Ok(())
    }

    /// The world-space centre of the selected node, or the origin.
    pub fn selected_center(&self) -> Vec3 {
        self.selected
            .and_then(|e| {
                self.engine
                    .scene
                    .contains(e)
                    .then(|| crate::scene_ops::world_center(&self.engine.scene, e))
            })
            .unwrap_or(Vec3::ZERO)
    }
}

// ---------------------------------------------------------------------------
// The binary's frame drivers and argument parser.
//
// These live in the library so the integration tests in `tests/` can drive them
// through `editor::app::…`; `main.rs` calls them from its two loop drivers.
// ---------------------------------------------------------------------------

/// The default window size when none is given.
pub const DEFAULT_WIDTH: u32 = 1600;
/// The default window height when none is given.
pub const DEFAULT_HEIGHT: u32 = 900;
/// The fixed virtual clock delta of the offscreen evidence loop, seconds.
/// Matches the `1.0 / 60.0` the loop passes to egui as `predicted_dt`.
pub const OFFSCREEN_DT: f32 = 1.0 / 60.0;

/// The parsed command line.
pub struct Args {
    /// Run the headless offscreen loop instead of opening a window.
    pub offscreen: bool,
    /// How many frames the offscreen loop runs.
    pub frames: u32,
    /// Where the offscreen loop writes its BMP screenshot.
    pub screenshot: Option<String>,
    /// A scene to load on start.
    pub scene: Option<String>,
    /// The window / offscreen target width.
    pub width: u32,
    /// The window / offscreen target height.
    pub height: u32,
}

impl Args {
    /// Parse the command line, falling back to defaults for anything absent.
    #[must_use]
    pub fn parse() -> Self {
        Self::parse_from(std::env::args().skip(1))
    }

    /// Parse `iter` — the arguments after the program name — falling back to
    /// defaults for anything absent or malformed. Unknown flags are ignored.
    pub fn parse_from<I: Iterator<Item = String>>(mut iter: I) -> Self {
        let mut args = Self {
            offscreen: false,
            frames: 1,
            screenshot: None,
            scene: None,
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
        };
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
                        // A zero or negative size would produce a zero-sized
                        // render target, so clamp it to one pixel.
                        args.width = v.parse().unwrap_or(DEFAULT_WIDTH).max(1);
                    }
                }
                "--height" => {
                    if let Some(v) = iter.next() {
                        args.height = v.parse().unwrap_or(DEFAULT_HEIGHT).max(1);
                    }
                }
                _ => {}
            }
        }
        args
    }
}

/// Reconfigure the engine's wgpu 31 scene texture after a window resize. The
/// wgpu 30 UI surface is reconfigured by egui-wgpu on the next present.
pub fn resize_ui(app: &mut EditorApp, width: u32, height: u32) {
    let (w, h) = (width.max(1), height.max(1));
    let format = app.engine.gpu.surface_format;
    app.scene_texture = app.engine.gpu.color_texture(w, h, format, 1);
    app.scene_view = app
        .scene_texture
        .create_view(&wgpu::TextureViewDescriptor::default());
    app.viewport_size = (w, h);
}

/// Run one windowed frame: convert the collected winit events into egui input,
/// drive the app, and present the egui frame into the wgpu 30 swapchain.
/// `scale_factor` is the window's scale factor, passed in so the frame can be
/// driven without a live window.
pub fn run_windowed_frame(
    app: &mut EditorApp,
    dock: &mut DockState<tab::Tab>,
    scale_factor: f32,
    events: &mut [winit::event::Event<()>],
    width: u32,
    height: u32,
) {
    if width == 0 || height == 0 {
        return;
    }
    let scale = scale_factor;
    let mut raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(width as f32 / scale, height as f32 / scale),
        )),
        ..egui::RawInput::default()
    };
    for event in events.iter() {
        if let winit::event::Event::WindowEvent { event, .. } = event
            && let Some(egui_event) = winit_to_egui(event, scale, &mut app.last_pointer_pos)
        {
            raw.events.push(egui_event);
        }
    }

    app.tick();
    // Debounced: one save can emit a burst of events; react once, after the
    // file system has been quiet for a moment.
    if app.watcher.poll_settled(0.4) {
        app.engine
            .log
            .info("content changed", app.engine.clock.time.elapsed);
    }
    app.render_scene();
    app.upload_viewport();

    app.ctx.begin_pass(raw);
    ui::run_ui(app, dock);
    let output = app.ctx.end_pass();
    let pixels_per_point = output.pixels_per_point * scale;

    // Render the egui frame into the wgpu 30 swapchain and present it.
    let Some(surface) = app.ui_surface.as_ref() else {
        // Offscreen: there is no swapchain to present into, so the frame's
        // texture deltas must be released here or egui panics on the drop.
        let mut output = output;
        output.textures_delta.clear();
        return;
    };
    let frame = match surface.get_current_texture() {
        wgpu30::CurrentSurfaceTexture::Success(f)
        | wgpu30::CurrentSurfaceTexture::Suboptimal(f) => f,
        _ => return,
    };
    let view = frame
        .texture
        .create_view(&wgpu30::TextureViewDescriptor::default());
    render_egui(
        app,
        output,
        &view,
        (width, height),
        pixels_per_point,
        [0.1, 0.11, 0.12, 1.0],
    );
    app.ui_queue.present(frame);
    app.record_profiler_frame();
}

/// Render the current egui frame into `target`, applying the texture deltas and
/// shapes the frame's [`egui::FullOutput`] carries. The render runs on the wgpu
/// 30 device egui-wgpu owns.
pub fn render_egui(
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
            app.egui_renderer
                .update_texture(&device, &queue, id, &delta);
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
    let user_cmd_bufs = app.egui_renderer.update_buffers(
        &device,
        &queue,
        &mut encoder,
        &paint_jobs,
        &screen_descriptor,
    );
    {
        let pass = encoder.begin_render_pass(&wgpu30::RenderPassDescriptor {
            label: Some("egui pass"),
            color_attachments: &[Some(wgpu30::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu30::Operations {
                    load: wgpu30::LoadOp::Clear(wgpu30::Color {
                        r: f64::from(clear[0]),
                        g: f64::from(clear[1]),
                        b: f64::from(clear[2]),
                        a: f64::from(clear[3]),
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
#[must_use]
pub const fn wgpu30_screen_descriptor(
    size: (u32, u32),
    pixels_per_point: f32,
) -> egui_wgpu::ScreenDescriptor {
    egui_wgpu::ScreenDescriptor {
        size_in_pixels: [size.0, size.1],
        pixels_per_point,
    }
}

/// Convert one winit window event into an egui event, scaling positions by
/// `scale`. `last_pos` tracks the most recent cursor position: winit's
/// `MouseInput` carries none, and egui uses a `PointerButton`'s `pos` verbatim
/// for hit-testing, so a click reported at a stale (0,0) lands every press at
/// the top-left corner.
pub fn winit_to_egui(
    event: &winit::event::WindowEvent,
    scale: f32,
    last_pos: &mut egui::Pos2,
) -> Option<egui::Event> {
    use winit::event::{ElementState, MouseScrollDelta};

    match event {
        winit::event::WindowEvent::CursorMoved { position, .. } => {
            *last_pos = egui::pos2(position.x as f32 / scale, position.y as f32 / scale);
            Some(egui::Event::PointerMoved(*last_pos))
        }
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
        winit::event::WindowEvent::MouseInput { state, button, .. } => {
            Some(egui::Event::PointerButton {
                pos: *last_pos,
                button: match button {
                    winit::event::MouseButton::Left => egui::PointerButton::Primary,
                    winit::event::MouseButton::Right => egui::PointerButton::Secondary,
                    winit::event::MouseButton::Middle => egui::PointerButton::Middle,
                    _ => egui::PointerButton::Extra1,
                },
                pressed: *state == ElementState::Pressed,
                modifiers: egui::Modifiers::default(),
            })
        }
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
#[must_use]
pub fn egui_key(key: &winit::keyboard::Key) -> Option<egui::Key> {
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

/// Handle one winit window event on the editor's behalf: close, resize and
/// every other window event the engine cares about. The event is pushed onto
/// `events` so the frame that follows sees it as egui input. Returns true when
/// the event loop should exit.
///
/// The window id is passed in rather than the window itself so the whole
/// handler can be driven from a test with a dummy id; `main.rs` passes the
/// live window's id.
pub fn windowed_event(
    app: &mut EditorApp,
    window_id: winit::window::WindowId,
    event: winit::event::WindowEvent,
    events: &mut Vec<winit::event::Event<()>>,
) -> bool {
    let exit = match &event {
        winit::event::WindowEvent::CloseRequested => true,
        winit::event::WindowEvent::Resized(size) => {
            // The swapchain only needs reconfiguring when the physical size
            // changes. A ScaleFactorChanged without a resize (moving between
            // monitors) changes no pixels, and the frame driver re-reads
            // `window.scale_factor()` and `inner_size()` every frame, so DPI
            // changes heal on the next frame without an arm here.
            let (w, h) = (size.width.max(1), size.height.max(1));
            app.engine.resize(w, h);
            app.viewport_size = (w, h);
            resize_ui(app, w, h);
            false
        }
        other => {
            app.engine.handle_event(other);
            false
        }
    };
    events.push(winit::event::Event::WindowEvent { event, window_id });
    exit
}

/// Build an engine and app for the offscreen evidence path, run `frames`
/// frames on the fixed [`OFFSCREEN_DT`] virtual clock, and write the
/// screenshot when asked.
///
/// Lives here rather than in the binary so the integration tests can run the
/// whole evidence path twice and compare the screenshots byte for byte
/// (`tests/offscreen_determinism.rs`); the wall-clock loop would make that
/// comparison meaningless and, more importantly, is what made two processes
/// disagree.
pub fn run_offscreen(args: &Args) {
    let engine = Engine::new(None, None, args.width, args.height, OFFSCREEN_DT, 4);
    let mut app = EditorApp::new(engine, (args.width, args.height), true, None);
    let mut dock: DockState<tab::Tab> = tab::build_dock_state();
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
        app.tick_offscreen();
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
            predicted_dt: OFFSCREEN_DT,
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
    crate::screenshot::write_bmp(path, width, height, &rgba)
}

/// Spawn a small demo scene so the offscreen screenshot shows a populated
/// editor: a few nodes, a light and a selected node with a transform.
pub fn seed_demo_scene(app: &mut EditorApp) {
    if !app.engine.scene.nodes().is_empty() {
        return;
    }
    let root = crate::scene_ops::add_node(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        "Root",
        None,
    );
    let cube = crate::scene_ops::add_node(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        "Cube",
        Some(root),
    );
    crate::scene_ops::set_position(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        cube,
        Vec3::new(0.0, 0.5, 0.0),
    );
    crate::scene_ops::add_component(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        &app.engine.registry,
        cube,
        "MeshHandle",
    );
    let light = crate::scene_ops::add_node(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        "Light",
        Some(root),
    );
    crate::scene_ops::set_position(
        &mut app.engine.scene,
        &mut app.engine.world,
        &mut app.undo,
        light,
        Vec3::new(3.0, 4.0, 3.0),
    );
    crate::scene_ops::add_component(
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
