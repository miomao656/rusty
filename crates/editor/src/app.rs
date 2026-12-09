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

use engine::ecs::Entity;
use engine::jobs::LogLevel;
use engine::math::Vec3;
use engine::Engine;

use crate::profiler_model::ProfilerHistory;
use crate::undo::CommandStack;
use crate::viewport::Viewport;
use crate::watcher::ContentWatcher;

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
    /// The texture shown in the preview window, if any.
    pub preview_texture: Option<engine::asset::server::TextureHandle>,
    /// True when the preview window is open.
    pub preview_open: bool,
    /// The content directory watcher.
    pub watcher: ContentWatcher,
    /// The number of frames rendered so far.
    pub frame_count: u64,
    /// The milliseconds the last frame took.
    pub last_frame_ms: f32,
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
    ) -> EditorApp {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);

        // The wgpu 30 device egui renders through, independent of the engine's
        // wgpu 31 device.
        let ui_instance = egui_wgpu::wgpu::Instance::new(egui_wgpu::wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(ui_instance.request_adapter(&egui_wgpu::wgpu::RequestAdapterOptions::default()))
            .expect("no wgpu 30 adapter for the editor UI");
        let (ui_device, ui_queue) = pollster::block_on(adapter.request_device(&egui_wgpu::wgpu::DeviceDescriptor::default()))
            .expect("no wgpu 30 device for the editor UI");

        // The wgpu 30 surface, in windowed mode.
        let ui_surface = window.and_then(|w| {
            let target = unsafe { egui_wgpu::wgpu::SurfaceTargetUnsafe::from_window(w) }
                .expect("no window handle for the UI surface");
            unsafe { ui_instance.create_surface_unsafe(target) }.ok()
        });
        let ui_format = ui_surface
            .as_ref()
            .map(|s| s.get_capabilities(&adapter).formats[0])
            .unwrap_or(egui_wgpu::wgpu::TextureFormat::Bgra8UnormSrgb);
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

        let egui_renderer = egui_wgpu::Renderer::new(&ui_device, ui_format, egui_wgpu::RendererOptions::default());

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
                usage: egui_wgpu::wgpu::TextureUsages::RENDER_ATTACHMENT | egui_wgpu::wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&egui_wgpu::wgpu::TextureViewDescriptor::default());
            (Some(tex), Some(view))
        } else {
            (None, None)
        };

        let app = EditorApp {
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
            preview_texture: None,
            preview_open: false,
            watcher: ContentWatcher::new(),
            frame_count: 0,
            last_frame_ms: 0.0,
        };
        app.engine.log.info("editor starting", 0.0);
        app
    }

    /// Select a node everywhere: the inspector shows it, the viewport highlights
    /// it.
    pub fn select(&mut self, entity: Option<Entity>) {
        self.selected = entity;
    }

    /// The inspector's selection, which is the app's selection.
    pub fn inspector_selection(&self) -> Option<Entity> {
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

    /// Render the engine's 3D scene into the wgpu 31 scene texture.
    pub fn render_scene(&mut self) {
        let mut view = self.viewport.build_scene_view(&mut self.engine, self.selected);
        view.time = self.engine.clock.time.elapsed;
        self.engine.renderer.render(&view, Some(&self.scene_view));
    }

    /// Read the engine's wgpu 31 scene texture back to the CPU as RGBA8.
    pub fn readback_scene(&self) -> Vec<u8> {
        let (w, h) = self.viewport_size;
        let device = self.engine.gpu.device.clone();
        let queue = self.engine.gpu.queue.clone();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene readback"),
            size: (w * h * 4) as u64,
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
                    bytes_per_row: Some(w * 4),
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
        let mapped = buffer.slice(..).get_mapped_range().expect("scene readback mapped");
        let mut rgba = vec![0u8; mapped.len()];
        rgba.copy_from_slice(&mapped);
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
        self.undo.undo(&mut self.engine.scene, &mut self.engine.world);
        self.dirty = true;
        self.validate_selection();
    }

    /// Redo the last undone command.
    pub fn redo(&mut self) {
        self.undo.redo(&mut self.engine.scene, &mut self.engine.world);
        self.dirty = true;
        self.validate_selection();
    }

    /// Clear the selection when it points at a node that no longer exists, so a
    /// rebuild-style undo or redo never leaves a stale selection.
    pub fn validate_selection(&mut self) {
        if let Some(e) = self.selected {
            if !self.engine.scene.contains(e) {
                self.selected = None;
            }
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
        self.engine.log.info("new scene", self.engine.clock.time.elapsed);
    }

    /// Open the scene at `path`.
    pub fn open_scene(&mut self, path: &str) -> Result<(), String> {
        self.engine.load_scene(path)?;
        self.undo.clear();
        self.selected = None;
        self.scene_path = Some(path.to_string());
        self.dirty = false;
        self.engine
            .log
            .info(format!("opened scene {path}"), self.engine.clock.time.elapsed);
        Ok(())
    }

    /// Save the scene to its current path, or to `path` when given.
    pub fn save_scene(&mut self, path: Option<&str>) -> Result<(), String> {
        let target = path.map(|s| s.to_string()).or(self.scene_path.clone());
        let Some(target) = target else {
            return Err("no scene path; use Save scene as".to_string());
        };
        self.engine.save_scene(&target)?;
        self.scene_path = Some(target.clone());
        self.dirty = false;
        self.engine
            .log
            .info(format!("saved scene {target}"), self.engine.clock.time.elapsed);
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