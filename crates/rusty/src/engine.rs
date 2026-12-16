//! The engine: owns the GPU, the world, the scene, the assets and the frame
//! loop, and hands each subsystem the slice of state it needs.
//!
//! An application does three things: build an [`Engine`], push systems into
//! its schedule, and call [`Engine::run`] (or drive [`Engine::frame`] itself
//! from a window loop).

use crate::asset::AssetServer;
use crate::audio::Mixer;
use crate::ecs;
use crate::input::{InputMapper, InputState};
use crate::jobs::{Log, Scheduler};
use crate::math::Vec3;
use crate::physics;
use crate::reflect::Registry;
use crate::render::{Camera, Gpu, Renderer, SceneView};
use crate::scene::SceneGraph;
use crate::time::Clock;

/// What the GPU can actually do, queried once at startup. Every renderer path
/// checks one of these before choosing rasterisation over ray tracing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Capabilities {
    pub ray_tracing_pipelines: bool,
    pub ray_query: bool,
    pub mesh_shaders: bool,
    /// True when the adapter is a software (CPU) rasterizer — lavapipe (wgpu
    /// reports it under its llvmpipe driver name) or swiftshader — detected
    /// from the adapter name by `render::backend::software_rasterizer`.
    /// Experimental GPU codegen on such drivers has crashed the process
    /// (lavapipe's LLVM aborted building the mesh-shader pipeline, CI run
    /// 49291790666), so [`Capabilities::mesh_shaded`] folds this in and the
    /// mesh path never engages there.
    pub software_rasterizer: bool,
    pub compute: bool,
    /// True when the **adapter** advertises `wgpu::Features::SHADER_INT64`
    /// — an informational platform fact (the demo caps evidence prints it;
    /// Adreno Vulkan lacks it). No shader in the engine uses 64-bit integer
    /// types (PRNG-32), so no feature depends on it; `GpuParticles` needs
    /// only compute.
    pub shader_int64: bool,
    pub texture_compression_bc: bool,
    pub texture_compression_astc: bool,
    pub max_texture_dimension_2d: u32,
    pub max_compute_workgroup_size: Vec3,
    pub adapter_name: String,
    pub device_type: String,
    pub backend: String,
}

impl Capabilities {
    /// True when the ray-traced path can be used at all.
    pub fn ray_traced(&self) -> bool {
        self.ray_tracing_pipelines || self.ray_query
    }
    /// True when mesh/task shader draws can be used: the adapter answers the
    /// feature AND it is not a software rasterizer (whose experimental
    /// codegen has crashed the process — see the `software_rasterizer`
    /// field).
    pub fn mesh_shaded(&self) -> bool {
        self.mesh_shaders && !self.software_rasterizer
    }
}

/// Everything the engine owns for one application.
pub struct Engine {
    /// The winit window, kept alive for the engine's lifetime so the surface
    /// stays valid. `None` in offscreen mode. `winit::window::Window` is not
    /// `Clone` and its `Drop` closes the window, so the engine must own it.
    pub window: Option<winit::window::Window>,
    /// Negotiated feature set: what the hardware allows and what is enabled.
    pub features: crate::render::features::FeatureGate,
    /// Plugins built into this engine.
    pub plugins: crate::plugin::PluginRegistry,
    /// True once a backend physics query has degraded and been logged — the
    /// log-once rule: the warning appears a single time per engine.
    physics_degrade_logged: std::cell::Cell<bool>,
    /// The HUD overlay, drawn into the same presented target as the scene so a
    /// windowed app gets gizmos and debug drawing on screen without naming any
    /// wgpu type.
    pub overlay: Option<crate::render::overlay::Overlay>,
    pub gpu: Gpu,
    pub renderer: Renderer,
    pub world: ecs::World,
    pub scene: SceneGraph,
    pub assets: AssetServer,
    /// The physics world. Defaults to RapierWorld; `set_physics_backend` replaces it.
    pub physics: Box<dyn crate::physics::backend::PhysicsBackend>,
    pub brush_world: physics::World,
    /// The audio mixer. Defaults to the built-in cpal mixer (when windowed) or
    /// a null backend (offscreen); `set_audio_backend` replaces it.
    pub audio: Box<dyn crate::audio::backend::AudioBackend>,
    pub input: InputMapper,
    pub jobs: Scheduler,
    pub clock: Clock,
    pub log: Log,
    pub registry: Registry,
    pub caps: Capabilities,
    /// Fixed simulation step in seconds.
    pub step: f32,
    /// Render width and height.
    pub width: u32,
    pub height: u32,
    /// The camera the viewport renders through.
    pub camera: Camera,
    /// True once the first frame has been rendered.
    pub started: bool,
    /// The engine-level CPU profiler. `frame()` clears it each frame and
    /// records `frame`, `simulate` and `render` scopes; standalone
    /// `simulate`/`render_view` calls append until the next `frame()` or
    /// `clear()`. This is the engine default — the demo and the editor keep
    /// their own richer profilers beside it.
    pub profiler: crate::render::profiler::Profiler,
    /// Borderless-fullscreen state, requested through `set_fullscreen`.
    /// Tracked headless too (no window to drive), so the state always reads
    /// back what was asked for.
    pub fullscreen: bool,
    /// Cursor-capture state, requested through `set_cursor_captured`.
    /// Tracked headless too, like `fullscreen`.
    pub cursor_captured: bool,
}

impl Engine {
    /// Build an engine for a window (or offscreen when `window` is `None`).
    pub fn new(
        window: Option<winit::window::Window>,
        display: Option<winit::event_loop::OwnedDisplayHandle>,
        width: u32,
        height: u32,
        step: f32,
        threads: usize,
    ) -> Engine {
        Self::with_pipeline_cache(window, display, width, height, step, threads, None)
    }

    /// Build an engine with an explicit MSAA sample count.
    ///
    /// Supported counts are 1, 2 and 4; any other value (including 8)
    /// falls back to 4 and is logged — 8x is not attempted, because not
    /// every targeted backend/format advertises it as a renderable
    /// multisampled attachment (see
    /// [`crate::render::backend::supported_msaa_samples`]). The count is
    /// fixed for the engine's lifetime: the renderer builds its pipelines
    /// and targets from it at construction, so the `video.msaa` settings
    /// row applies here, at startup, and a menu change takes effect on
    /// the next launch — there is deliberately no runtime MSAA switch.
    /// At 1 sample the scene pass renders directly into the
    /// single-sample targets (no resolve); at 2 and 4 it resolves exactly
    /// as [`Engine::new`] does. `Engine::new` is this constructor at 4.
    pub fn new_with_msaa(
        window: Option<winit::window::Window>,
        display: Option<winit::event_loop::OwnedDisplayHandle>,
        width: u32,
        height: u32,
        step: f32,
        threads: usize,
        msaa_samples: u32,
    ) -> Engine {
        let supported = crate::render::backend::supported_msaa_samples(msaa_samples);
        let engine = Self::build(
            window, display, width, height, step, threads, None, supported,
        );
        if supported != msaa_samples {
            engine.log.warn(
                format!(
                    "msaa samples {msaa_samples} unsupported (supported: 1, 2, 4); \
                     falling back to {supported}x"
                ),
                0.0,
            );
        }
        engine
    }

    /// Build an engine seeded with a serialized pipeline cache.
    ///
    /// `cache_data` must come from a previous [`Engine::pipeline_cache_data`]
    /// on a comparable driver; see [`Renderer::with_pipeline_cache`].
    /// Persist the extracted blob between runs to skip driver-side
    /// compilation at startup. The MSAA sample count is the default 4;
    /// use [`Engine::new_with_msaa`] to choose another (the two cannot be
    /// combined — a restored cache is a startup optimization, not a
    /// render-target-shape input).
    pub fn with_pipeline_cache(
        window: Option<winit::window::Window>,
        display: Option<winit::event_loop::OwnedDisplayHandle>,
        width: u32,
        height: u32,
        step: f32,
        threads: usize,
        cache_data: Option<&[u8]>,
    ) -> Engine {
        Self::build(window, display, width, height, step, threads, cache_data, 4)
    }

    /// The one construction path behind `new` / `new_with_msaa` /
    /// `with_pipeline_cache`: builds the GPU at `msaa_samples` (already
    /// validated by the caller-facing constructors) and everything else.
    // The eight parameters are the public constructors' own (plus the
    // sample count); bundling them into a struct for one private fn
    // would only obscure the mirror.
    #[allow(clippy::too_many_arguments)]
    fn build(
        window: Option<winit::window::Window>,
        display: Option<winit::event_loop::OwnedDisplayHandle>,
        width: u32,
        height: u32,
        step: f32,
        threads: usize,
        cache_data: Option<&[u8]>,
        msaa_samples: u32,
    ) -> Engine {
        let gpu = Gpu::new_with_msaa(window.as_ref(), display, width, height, msaa_samples);
        let caps = Capabilities::from_gpu(&gpu);
        let caps_for_gate = caps.clone();
        let renderer = Renderer::with_pipeline_cache(gpu, 256, cache_data);
        let world = ecs::World::new();
        let scene = SceneGraph::new();
        let assets = AssetServer::new();
        let physics_world: Box<dyn crate::physics::backend::PhysicsBackend> =
            Box::new(physics::RapierWorld::new());
        let brush_world = physics::World::new(Vec::new());
        // The cpal mixer opens and starts a real output stream, so an
        // offscreen/headless engine (tests, verify's headless binaries) must
        // not build one — it would make the machine speak during every run.
        // Windowed engines keep the audible mixer; `set_audio_backend` can
        // still replace or mute either way.
        let audio: Box<dyn crate::audio::backend::AudioBackend> = if window.is_some() {
            Mixer::new()
                .map(|m| Box::new(m) as Box<dyn crate::audio::backend::AudioBackend>)
                .unwrap_or_else(|| Box::new(crate::audio::backend::NullAudio::new()))
        } else {
            Box::new(crate::audio::backend::NullAudio::new())
        };
        let mut input = InputMapper::new();
        input.state_mut().focused = true;

        let mut engine = Engine {
            window,
            features: crate::render::features::FeatureGate::new(caps_for_gate),
            plugins: crate::plugin::PluginRegistry::new(),
            physics_degrade_logged: std::cell::Cell::new(false),
            overlay: None,
            gpu: renderer.gpu_clone(),
            renderer,
            world,
            scene,
            assets,
            physics: physics_world,
            brush_world,
            audio,
            input,
            jobs: Scheduler::new(threads),
            clock: Clock::new(step),
            log: Log::new(2048),
            registry: Registry::new(),
            caps,
            step,
            width,
            height,
            camera: Camera::new(
                Vec3::new(0.0, 0.0, 4.0),
                0.0,
                0.0,
                width as f32 / height as f32,
            ),
            started: false,
            profiler: crate::render::profiler::Profiler::new(),
            fullscreen: false,
            cursor_captured: false,
        };
        engine.register_components();
        engine.log.info(
            format!(
                "engine starting: {} / {} / ray tracing {} / mesh shaders {}",
                engine.caps.adapter_name,
                engine.caps.backend,
                if engine.caps.ray_traced() {
                    "yes"
                } else {
                    "no"
                },
                if engine.caps.mesh_shaded() {
                    "yes"
                } else {
                    "no"
                },
            ),
            0.0,
        );
        engine
    }

    /// Register the built-in component types so the inspector can see them.
    fn register_components(&mut self) {
        ecs::register_builtins(&mut self.registry, &mut self.world);
    }

    /// Query the adapter for what it supports.
    pub fn capabilities(gpu: &Gpu) -> Capabilities {
        Capabilities::from_gpu(gpu)
    }

    /// Resize every render target.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        self.camera.aspect = self.width as f32 / self.height as f32;
        self.renderer.resize(self.width, self.height);
    }

    /// The engine-level profiler (see the `profiler` field).
    pub fn profiler(&self) -> &crate::render::profiler::Profiler {
        &self.profiler
    }

    /// Mutable profiler access. Manual `scope`/`gpu_scope` records
    /// accumulate until the next `frame()` clears them or `clear()` runs.
    pub fn profiler_mut(&mut self) -> &mut crate::render::profiler::Profiler {
        &mut self.profiler
    }

    /// Set the swapchain present mode from the vsync toggle: on is `Fifo`
    /// (frames cap at the display refresh), off is `AutoNoVsync` (wgpu
    /// resolves it Immediate → Mailbox → Fifo for the surface). The change
    /// lands on the renderer's GPU — the copy holding the surface — and is
    /// mirrored into `self.gpu`, the surface-less clone `gpu_clone` made of
    /// it, so both read the same policy. Returns false only when the surface
    /// rejects the mode; `Fifo` and `AutoNoVsync` are accepted everywhere,
    /// so this is true in practice, headless included (the mode is stored).
    pub fn set_vsync(&mut self, on: bool) -> bool {
        let mode = if on {
            wgpu::PresentMode::Fifo
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        if !self.renderer.gpu.set_present_mode(mode) {
            return false;
        }
        self.gpu.set_present_mode(mode);
        true
    }

    /// Request borderless fullscreen (`on`) or windowed (`off`). The state
    /// is always tracked in `fullscreen`; with a window this also drives it.
    /// Returns true when a window was updated, false headless.
    pub fn set_fullscreen(&mut self, on: bool) -> bool {
        self.fullscreen = on;
        match &self.window {
            Some(window) => {
                window.set_fullscreen(if on {
                    Some(winit::window::Fullscreen::Borderless(None))
                } else {
                    None
                });
                true
            }
            None => false,
        }
    }

    /// Capture or release the cursor for mouse-look: while captured the
    /// cursor is `Locked`-grabbed (the pointer-lock mode that works on every
    /// platform here — `Confined` is unimplemented on macOS) and hidden;
    /// releasing restores the free, visible cursor. The grab result is
    /// ignored, as the examples always have: some platforms report an error
    /// the app cannot usefully act on. State is always tracked in
    /// `cursor_captured`; returns true when a window was updated, false
    /// headless.
    pub fn set_cursor_captured(&mut self, captured: bool) -> bool {
        self.cursor_captured = captured;
        match &self.window {
            Some(window) => {
                let _ = window.set_cursor_grab(if captured {
                    winit::window::CursorGrabMode::Locked
                } else {
                    winit::window::CursorGrabMode::None
                });
                window.set_cursor_visible(!captured);
                true
            }
            None => false,
        }
    }

    /// Apply the registry's video rows that have a live engine binding:
    /// `video.vsync` (the present mode, via `set_vsync`),
    /// `video.fullscreen` (via `set_fullscreen`) and `video.shadows`
    /// (the renderer's runtime shadow toggle,
    /// [`Renderer::shadows_enabled`]; custom `shade_lit` shaders inherit
    /// it through the same camera-block flag). `video.msaa` is
    /// deliberately NOT applied here: the sample count is fixed at engine
    /// creation ([`Engine::new_with_msaa`]), so the menu row is a
    /// startup preference that takes effect on the next launch. The
    /// post chain (reflections, SSAO, FXAA, depth of field, bloom,
    /// exposure, vignette) is not driven by settings rows at all: an
    /// application drives it through the renderer's public post fields
    /// and `set_quality` presets (the demo tunes it per scene and
    /// overrides with `--quality`). Missing or
    /// wrong-shaped rows are ignored, never a panic. Headless, vsync
    /// still stores its present mode, fullscreen still tracks state and
    /// the shadow toggle still flips; only the window call is skipped.
    pub fn apply_video_settings(&mut self, settings: &crate::settings::Settings) {
        if let Some(crate::settings::SettingValue::Bool(on)) = settings.registry.get("video.vsync")
        {
            self.set_vsync(on);
        }
        if let Some(crate::settings::SettingValue::Bool(on)) =
            settings.registry.get("video.fullscreen")
        {
            self.set_fullscreen(on);
        }
        if let Some(crate::settings::SettingValue::Bool(on)) =
            settings.registry.get("video.shadows")
        {
            self.renderer.shadows_enabled = on;
        }
    }

    /// Advance the clock and run the fixed simulation steps.
    pub fn tick(&mut self) -> u32 {
        // Clock::tick is the single place `time` advances. Advancing again here
        // with the same delta doubled every reading: elapsed ran at 2x wall
        // clock and anything driven from it (the editor's scene view) ran at
        // double speed.
        self.clock.tick();
        self.clock.time.consume_steps()
    }

    /// Run one rendered frame: simulate, then draw.
    ///
    /// Profiler: the sample list is cleared and re-begun at the clock's frame
    /// number (`Profiler::begin` alone does not clear — the clear here is
    /// what makes the samples per-frame), each fixed step records a
    /// `simulate` scope, the draw records `render`, and one `frame` scope —
    /// timed from the top of this function, clock tick included — closes the
    /// set. The scope is written by hand rather than held as a `ProfileScope`
    /// because the RAII borrow would span the `&mut self` calls below.
    pub fn frame(&mut self) {
        let frame_start = std::time::Instant::now();
        let steps = {
            self.clock.tick();
            self.clock.time.consume_steps()
        };
        self.profiler.clear();
        self.profiler.begin(self.clock.time.frame);
        for _ in 0..steps {
            self.simulate(self.step);
        }
        // Dynamic resolution: feed the frame's wall time to the controller
        // before the draw; when the scale moved it already recreated the
        // internal targets, so the frame draws at the new size.
        if self.renderer.dynamic_resolution {
            self.renderer.update_dynamic_res(self.clock.time.frame_ms);
        }
        // Plugin hooks run once per frame, after the simulation and before
        // the draw — the architecture's step 3.
        self.update_plugins(self.window.is_none(), self.clock.time.delta);
        self.render();
        self.input.end_frame();
        self.started = true;
        let frame_ms = frame_start.elapsed().as_secs_f32() * 1000.0;
        self.profiler.scope("frame", frame_ms);
    }

    /// One fixed simulation step. Records a `simulate` profiler scope; no
    /// `begin` happens here, so standalone calls accumulate into the current
    /// sample set until the next `frame()` (which clears) or `clear()`.
    pub fn simulate(&mut self, dt: f32) {
        let _scope = crate::render::profiler::ProfileScope::new(&mut self.profiler, "simulate");
        // Physics first so systems see settled transforms. The physics field is
        // a trait object, so this is a plain dyn call.
        self.physics.step(dt, &mut self.world);
        // Then the scheduled systems.
        self.world.run_scheduled(dt, &mut self.jobs);
    }

    /// Draw one frame into the swapchain or the offscreen target.
    pub fn render(&mut self) {
        let view = self.build_scene_view();
        self.render_view(view);
    }

    /// Render a caller-built scene view into the swapchain, or into the
    /// offscreen target when there is no surface, presenting when windowed.
    /// This is the single path every frame goes through, so an example or the
    /// editor can inject its own draws without naming any wgpu type.
    /// Records a `render` profiler scope (written by hand, not RAII — the
    /// scope would hold `&mut profiler` across `acquire_target`'s
    /// `&mut self`); no `begin`, so standalone calls accumulate until the
    /// next `frame()` or `clear()`.
    pub fn render_view(&mut self, view: SceneView) {
        let start = std::time::Instant::now();
        self.renderer.ensure_offscreen();
        let (target, acquired) = self.acquire_target();
        self.renderer.render(&view, Some(&target));
        if let Some(tex) = acquired {
            self.renderer.present(tex);
        }
        let ms = start.elapsed().as_secs_f32() * 1000.0;
        self.profiler.scope("render", ms);
    }

    /// Read the last rendered frame back as BGRA8 bytes, top row first.
    pub fn read_pixels(&mut self) -> Option<Vec<u8>> {
        self.renderer.readback_offscreen()
    }

    /// Write the last rendered frame to a 24-bit BMP.
    pub fn write_screenshot(&mut self, path: &str) -> std::io::Result<()> {
        let pixels = self
            .read_pixels()
            .ok_or_else(|| std::io::Error::other("no offscreen target"))?;
        write_bmp(path, self.width, self.height, &pixels)
    }

    /// Render the current scene offscreen at the engine's current size and
    /// write it to `path` as a PNG.
    ///
    /// The public capture seam: it goes through [`Renderer::render_offscreen`],
    /// so it works with or without a window — a windowed engine renders into
    /// the offscreen target and leaves the swapchain untouched — and encodes
    /// with the `image` crate's `png` feature via [`write_png`]. The scene
    /// reaches the frame through the same [`Self::build_scene_view`] path an
    /// ordinary frame uses. Single-threaded with the engine, like every
    /// render entry.
    pub fn capture_offscreen(&mut self, path: &str) -> std::io::Result<()> {
        let view = self.build_scene_view();
        let rgba = self
            .renderer
            .render_offscreen(&view, (self.width, self.height));
        write_png(path, self.width, self.height, &rgba)
    }

    /// Assemble the renderer's per-frame input from the world and scene.
    pub fn build_scene_view(&mut self) -> SceneView {
        self.renderer
            .scene_view(&mut self.world, &self.scene, &self.camera)
    }

    /// Acquire the swapchain texture, or the offscreen target.
    fn acquire_target(&mut self) -> (wgpu::TextureView, Option<wgpu::SurfaceTexture>) {
        if let Some(surface) = self.renderer.gpu.surface.as_ref() {
            match surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(t)
                | wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                    let view = t
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    (view, Some(t))
                }
                _ => {
                    let view = self.renderer.offscreen_view();
                    (view, None)
                }
            }
        } else {
            let view = self.renderer.offscreen_view();
            (view, None)
        }
    }

    /// Feed one winit event into the input mapper.
    pub fn handle_event(&mut self, event: &winit::event::WindowEvent) {
        self.input.handle(event);
    }

    /// Current input state.
    pub fn input_state(&self) -> &InputState {
        self.input.state()
    }

    /// Spawn an entity with the given components.
    pub fn spawn(&mut self, name: &str) -> ecs::Entity {
        self.scene.spawn(name)
    }

    /// Save the scene to RON at `path`.
    pub fn save_scene(&mut self, path: &str) -> Result<(), String> {
        self.scene.save(path)
    }

    /// Load the scene from RON at `path`.
    pub fn load_scene(&mut self, path: &str) -> Result<(), String> {
        self.scene.load(path, &mut self.world, &mut self.assets)
    }

    /// Import a glTF file as a scene node.
    pub fn import_gltf(&mut self, path: &str) -> Result<ecs::Entity, String> {
        self.scene
            .import_gltf(path, &mut self.world, &mut self.assets)
    }
}

impl Capabilities {
    pub(crate) fn from_gpu(gpu: &Gpu) -> Capabilities {
        let features = gpu.adapter.features();
        let limits = gpu.adapter.limits();
        Capabilities {
            ray_tracing_pipelines: features
                .contains(wgpu::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES),
            ray_query: features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
            mesh_shaders: features.contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER),
            software_rasterizer: crate::render::backend::software_rasterizer(
                &gpu.adapter.get_info().name,
            ),
            compute: true,
            // The adapter's fact, reported as-is (informational — no shader
            // needs int64 since PRNG-32; the demo caps evidence prints it).
            shader_int64: features.contains(wgpu::Features::SHADER_INT64),
            texture_compression_bc: features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
            texture_compression_astc: features.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC),
            max_texture_dimension_2d: limits.max_texture_dimension_2d,
            max_compute_workgroup_size: Vec3::new(
                limits.max_compute_workgroup_size_x as f32,
                limits.max_compute_workgroup_size_y as f32,
                limits.max_compute_workgroup_size_z as f32,
            ),
            adapter_name: gpu.adapter.get_info().name,
            device_type: format!("{:?}", gpu.adapter.get_info().device_type),
            backend: format!("{:?}", gpu.adapter.get_info().backend),
        }
    }
}

/// A system: one fixed step of simulation.
pub type System = Box<dyn Fn(&mut ecs::World, f32, &mut Scheduler) + Send + Sync>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capabilities_classify() {
        let mut c = Capabilities::default();
        assert!(!c.ray_traced());
        assert!(!c.mesh_shaded());
        c.ray_query = true;
        assert!(c.ray_traced());
        c.mesh_shaders = true;
        assert!(c.mesh_shaded());
        // The software guard folds in: the same adapter advertising the
        // feature claims nothing while it is a software rasterizer.
        c.software_rasterizer = true;
        assert!(!c.mesh_shaded());
    }

    #[test]
    fn engine_builds_offscreen() {
        let _gpu = crate::testsupport::gpu_lock();
        let engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 2);
        assert_eq!(engine.width, 320);
        assert_eq!(engine.height, 240);
        assert!(!engine.started);
        assert!(
            !engine.registry.is_empty(),
            "built-in components registered"
        );
        assert!(!engine.log.is_empty(), "startup line logged");
    }

    #[test]
    fn resize_updates_the_camera_aspect() {
        let _gpu = crate::testsupport::gpu_lock();
        let mut engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
        engine.resize(640, 480);
        assert_eq!(engine.width, 640);
        assert!((engine.camera.aspect - 640.0 / 480.0).abs() < 1e-4);
    }

    /// An offscreen engine opens no cpal stream: tests and the headless
    /// verify binaries must stay silent on machines that have an audio
    /// device (the user heard the test runs speak before this gate).
    #[test]
    fn offscreen_engine_opens_no_audio_stream() {
        let _gpu = crate::testsupport::gpu_lock();
        let engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
        // Offscreen engines get a NullAudio backend instead of a real mixer.
        assert_eq!(
            engine.audio.name(),
            "null",
            "offscreen engine should use NullAudio, not a mixer"
        );
    }

    #[test]
    fn simulate_runs_systems() {
        let _gpu = crate::testsupport::gpu_lock();
        let mut engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = ran.clone();
        engine.world.schedule_system(
            "counter",
            vec![],
            move |_w: &mut crate::ecs::World, _dt: f32, _s: &mut crate::jobs::Scheduler| {
                counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            },
        );
        engine.simulate(1.0 / 60.0);
        assert_eq!(ran.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn spawn_creates_a_node() {
        let _gpu = crate::testsupport::gpu_lock();
        let mut engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
        let e = engine.spawn("cube");
        assert!(engine.scene.contains(e));
        assert_eq!(engine.scene.name(e), "cube");
    }

    #[test]
    fn scene_round_trips_through_ron() {
        let _gpu = crate::testsupport::gpu_lock();
        let mut engine = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
        let e = engine.spawn("cube");
        engine.scene.set_position(e, Vec3::new(1.0, 2.0, 3.0));
        let path = std::env::temp_dir().join("engine_test_scene.ron");
        engine.save_scene(path.to_str().unwrap()).unwrap();
        let mut engine2 = Engine::new(None, None, 320, 240, 1.0 / 60.0, 1);
        engine2.load_scene(path.to_str().unwrap()).unwrap();
        let nodes = engine2.scene.nodes();
        assert_eq!(nodes.len(), 1);
        assert_eq!(engine2.scene.name(nodes[0]), "cube");
        assert!((engine2.scene.position(nodes[0]) - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-4);
        let _ = std::fs::remove_file(&path);
    }
}
/// Write BGRA8 pixels to an uncompressed 24-bit BMP, bottom-up as the format
/// requires. Shared by the engine, the editor and every example.
pub fn write_bmp(path: &str, width: u32, height: u32, bgra: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let row_bytes = width * 3;
    let padding = (4 - (row_bytes % 4)) % 4;
    let data_size = (row_bytes + padding) * height;
    let file_size = 54 + data_size;

    let mut f = std::fs::File::create(path)?;
    let mut head = Vec::with_capacity(54);
    head.extend_from_slice(b"BM");
    head.extend_from_slice(&file_size.to_le_bytes());
    head.extend_from_slice(&0u16.to_le_bytes());
    head.extend_from_slice(&0u16.to_le_bytes());
    head.extend_from_slice(&54u32.to_le_bytes());
    head.extend_from_slice(&40u32.to_le_bytes());
    head.extend_from_slice(&width.to_le_bytes());
    head.extend_from_slice(&height.to_le_bytes());
    head.extend_from_slice(&1u16.to_le_bytes());
    head.extend_from_slice(&24u16.to_le_bytes());
    head.extend_from_slice(&0u32.to_le_bytes());
    head.extend_from_slice(&data_size.to_le_bytes());
    head.extend_from_slice(&0i32.to_le_bytes());
    head.extend_from_slice(&0i32.to_le_bytes());
    head.extend_from_slice(&0u32.to_le_bytes());
    head.extend_from_slice(&0u32.to_le_bytes());
    f.write_all(&head)?;

    let mut row = vec![0u8; row_bytes as usize + padding as usize];
    for y in (0..height).rev() {
        for x in 0..width {
            let src = ((y * width + x) * 4) as usize;
            let dst = (x * 3) as usize;
            // BGRA in, BGR out: the bytes copy straight across.
            row[dst] = bgra[src];
            row[dst + 1] = bgra[src + 1];
            row[dst + 2] = bgra[src + 2];
        }
        f.write_all(&row)?;
    }
    Ok(())
}

/// Write RGBA8 pixels (top row first, row-major) to a PNG, encoded by the
/// `image` crate's `png` feature. The RGBA sibling of [`write_bmp`], used by
/// the offscreen capture API.
pub fn write_png(path: &str, width: u32, height: u32, rgba: &[u8]) -> std::io::Result<()> {
    let image = image::RgbaImage::from_raw(width, height, rgba.to_vec())
        .ok_or_else(|| std::io::Error::other("rgba buffer does not match width * height * 4"))?;
    image
        .save_with_format(path, image::ImageFormat::Png)
        .map_err(|e| std::io::Error::other(e.to_string()))
}

#[cfg(test)]
mod offscreen_tests {
    use super::*;

    #[test]
    fn offscreen_render_writes_a_nonempty_bmp() {
        let _gpu = crate::testsupport::gpu_lock();
        let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
        engine.renderer.ensure_offscreen();
        engine.render();
        let pixels = engine.read_pixels().expect("offscreen readback");
        assert_eq!(pixels.len(), 64 * 48 * 4, "pixel buffer {}", pixels.len());
        let path = std::env::temp_dir().join("engine_offscreen.bmp");
        engine.write_screenshot(path.to_str().unwrap()).unwrap();
        let data = std::fs::read(&path).unwrap();
        assert!(data.len() > 54, "bmp is {} bytes", data.len());
        assert_eq!(&data[0..2], b"BM");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn write_bmp_produces_a_valid_header() {
        let pixels = vec![0u8; 4 * 4 * 4];
        let path = std::env::temp_dir().join("engine_bmp_header.bmp");
        write_bmp(path.to_str().unwrap(), 4, 4, &pixels).unwrap();
        let data = std::fs::read(&path).unwrap();
        assert_eq!(&data[0..2], b"BM");
        let size = u32::from_le_bytes([data[2], data[3], data[4], data[5]]);
        assert_eq!(
            size as usize,
            data.len(),
            "header size {} vs file {}",
            size,
            data.len()
        );
        let width = u32::from_le_bytes([data[18], data[19], data[20], data[21]]);
        let height = u32::from_le_bytes([data[22], data[23], data[24], data[25]]);
        assert_eq!((width, height), (4, 4));
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(test)]
mod window_tests {
    use super::*;

    #[test]
    fn engine_owns_the_window_so_the_surface_stays_valid() {
        let _gpu = crate::testsupport::gpu_lock();
        // Offscreen mode keeps no window.
        let engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
        assert!(engine.window.is_none());
        assert!(engine.renderer.gpu.surface.is_none());
    }

    #[test]
    fn resize_is_a_noop_at_zero_and_clamps_up() {
        let _gpu = crate::testsupport::gpu_lock();
        let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
        engine.resize(0, 0);
        assert_eq!(engine.width, 1);
        assert_eq!(engine.height, 1);
        engine.resize(320, 240);
        assert_eq!((engine.width, engine.height), (320, 240));
        assert!((engine.camera.aspect - 320.0 / 240.0).abs() < 1e-4);
    }
}

impl Engine {
    /// Replace the physics backend. The field is replaced directly.
    pub fn set_physics_backend(
        &mut self,
        backend: Option<Box<dyn crate::physics::backend::PhysicsBackend>>,
    ) {
        if let Some(b) = backend {
            self.physics = b;
        }
    }

    // ---- Physics dispatching accessors -------------------------------------
    //
    // The seam's query side: every physics read/write an application makes
    // goes through these, so a backend set with `set_physics_backend` sees
    // the queries, not just the simulation steps. The field is a trait object,
    // so these are plain dyn calls. Degrade rule: a backend that cannot answer
    // a query (`position`/`rotation` answering `None`) hands the degrade value
    // back and the miss is logged once per engine — never a panic.

    /// Number of live physics bodies.
    pub fn body_count(&self) -> usize {
        self.physics.body_count()
    }

    /// Number of live colliders.
    pub fn collider_count(&self) -> usize {
        self.physics.collider_count()
    }

    /// A body's position through the seam. A backend that cannot answer degrades
    /// to `None` and logs once.
    pub fn body_position(&self, handle: usize) -> Option<Vec3> {
        let pos = self
            .physics
            .position(crate::physics::backend::BodyHandle(handle as u32));
        if pos.is_none() {
            self.log_physics_degrade("body_position", handle);
        }
        pos
    }

    /// A body's rotation (w-first) through the seam, with the same degrade
    /// rule as [`Engine::body_position`].
    pub fn body_rotation(&self, handle: usize) -> Option<[f32; 4]> {
        let rot = self
            .physics
            .rotation(crate::physics::backend::BodyHandle(handle as u32));
        if rot.is_none() {
            self.log_physics_degrade("body_rotation", handle);
        }
        rot
    }

    /// A static box collider through the seam: the backend receives a
    /// [`Shape::Box`] with `yaw` baked into the rotation. The returned handle
    /// feeds the query accessors.
    pub fn add_box(&mut self, center: Vec3, half: Vec3, yaw: f32) -> usize {
        let h = yaw * 0.5;
        self.physics
            .add_static(
                crate::physics::backend::Shape::Box { half },
                center,
                [h.cos(), 0.0, 0.0, h.sin()],
            )
            .0 as usize
    }

    /// A dynamic box body through the seam (the backend gets a
    /// [`Shape::Box`] with [`BodyKind::Dynamic`]).
    pub fn add_body(&mut self, center: Vec3, half: Vec3, mass: f32) -> usize {
        self.physics
            .add_body(
                crate::physics::backend::Shape::Box { half },
                center,
                mass,
                crate::physics::backend::BodyKind::Dynamic,
            )
            .0 as usize
    }

    /// A dynamic sphere body through the seam.
    pub fn add_sphere(&mut self, center: Vec3, radius: f32, mass: f32) -> usize {
        self.physics
            .add_body(
                crate::physics::backend::Shape::Sphere { radius },
                center,
                mass,
                crate::physics::backend::BodyKind::Dynamic,
            )
            .0 as usize
    }

    /// A sensor box through the seam: the backend receives a
    /// [`Shape::Box`] sensor with `yaw` baked into the rotation. Bodies pass
    /// through it and report collision events (see
    /// [`Engine::drain_collision_events`]); backends without sensors degrade
    /// to a solid static collider.
    pub fn add_sensor(&mut self, center: Vec3, half: Vec3, yaw: f32) -> usize {
        let h = yaw * 0.5;
        self.physics
            .add_sensor(
                crate::physics::backend::Shape::Box { half },
                center,
                [h.cos(), 0.0, 0.0, h.sin()],
            )
            .0 as usize
    }

    /// A static trimesh collider through the seam: the backend receives a
    /// [`Shape::Trimesh`] with the vertices as given (engine Z-up world
    /// positions — e.g. a [`crate::terrain::Heightfield`] strip from
    /// `collider_strips`) at a zero centre and identity rotation. The
    /// returned handle feeds the query accessors; a backend whose trimesh
    /// build rejects the mesh degrades to a valid non-blocking handle
    /// (the built-in backend's empty-ball fallback), never a panic.
    pub fn add_trimesh(&mut self, vertices: &[[f32; 3]], indices: &[u32]) -> usize {
        self.physics
            .add_static(
                crate::physics::backend::Shape::Trimesh {
                    vertices: vertices.to_vec(),
                    indices: indices.to_vec(),
                },
                Vec3::ZERO,
                [1.0, 0.0, 0.0, 0.0],
            )
            .0 as usize
    }

    /// Register one [`MaterialDef`](crate::render::material::MaterialDef)
    /// with the renderer: the def maps to a runtime material and its
    /// `texture`/`normal_texture` names resolve against [`Engine::assets`]
    /// (see `Renderer::add_material_def`). Returns the renderer material
    /// index; a missing texture is an `Err` naming the def and the texture.
    pub fn add_material_def(
        &mut self,
        def: &crate::render::material::MaterialDef,
    ) -> Result<u32, String> {
        self.renderer.add_material_def(def, &mut self.assets)
    }

    /// Register every def of a
    /// [`MaterialLibrary`](crate::render::material::MaterialLibrary) in
    /// library order, returning the renderer material indices in the same
    /// order. On error the `Err` names the failing def; defs registered
    /// before it stay registered.
    pub fn add_material_library(
        &mut self,
        lib: &crate::render::material::MaterialLibrary,
    ) -> Result<Vec<u32>, String> {
        let mut indices = Vec::with_capacity(lib.all().len());
        for def in lib.all() {
            indices.push(self.add_material_def(def)?);
        }
        Ok(indices)
    }

    /// Register a custom shader (plan §A2) with the renderer: `wgsl` is
    /// the full source — conventionally the
    /// [`crate::render::custom_shader::PRELUDE`] plus the caller's
    /// `vs_main`/`fs_main` entry points — and `name` is the registry key a
    /// material later selects through
    /// [`Material::custom_shader`](crate::render::Material::custom_shader).
    /// Returns the registration handle; re-registering a name replaces its
    /// pipeline in place and returns the same handle. Invalid WGSL (or a
    /// missing entry point) is an `Err` naming the shader, registers
    /// nothing, and leaves the renderer usable — plugins reach this as
    /// `app.engine.register_custom_shader(..)`.
    pub fn register_custom_shader(&mut self, name: &str, wgsl: &str) -> Result<u32, String> {
        self.renderer.register_custom_shader(name, wgsl)
    }

    /// The custom-shader handle registered under `name`, if any — the
    /// value [`Material::custom_shader`](crate::render::Material::custom_shader)
    /// expects.
    #[must_use]
    pub fn custom_shader_handle(&self, name: &str) -> Option<u32> {
        self.renderer.custom_shader_handle(name)
    }

    /// Take the collision events from the most recent simulation step through
    /// the seam (the backend's pending list; see
    /// `PhysicsBackend::drain_collision_events`). No degrade logging: an
    /// empty vec is a valid answer (no contact this step, or a backend with
    /// no event reporting).
    pub fn drain_collision_events(&mut self) -> Vec<crate::physics::backend::CollisionEvent> {
        self.physics.drain_collision_events()
    }

    /// Make a body kinematic (or back to dynamic) through the seam.
    pub fn set_kinematic(&mut self, handle: usize, kinematic: bool) {
        let kind = if kinematic {
            crate::physics::backend::BodyKind::Kinematic
        } else {
            crate::physics::backend::BodyKind::Dynamic
        };
        self.physics
            .set_kind(crate::physics::backend::BodyHandle(handle as u32), kind);
    }

    /// The log-once degrade warning: the first backend query that could not
    /// be answered logs, every later one stays silent.
    fn log_physics_degrade(&self, query: &str, handle: usize) {
        if self.physics_degrade_logged.replace(true) {
            return;
        }
        self.log.warn(
            format!("physics backend cannot answer {query}({handle}); degrading"),
            self.clock.time.elapsed,
        );
    }

    /// Replace the audio backend. The field is replaced directly.
    pub fn set_audio_backend(
        &mut self,
        backend: Option<Box<dyn crate::audio::backend::AudioBackend>>,
    ) {
        if let Some(b) = backend {
            self.audio = b;
        }
    }

    /// Queue a one-shot sound effect — the audio seam's play path. The field is
    /// a trait object, so this is a plain dyn call.
    pub fn play_sfx(&mut self, id: crate::audio::synth::Sfx, pos: Vec3, gain: f32, rate: f32) {
        self.audio.play(crate::audio::backend::PlayRequest {
            id,
            position: pos,
            gain,
            rate,
        });
    }

    /// Play a registered clip (see [`AssetServer::load_file_sound`] and
    /// [`AssetServer::add_clip`]) at a world position through the audio
    /// seam. Returns `true` when the handle resolved and was handed to the
    /// backend; an unknown handle returns `false` and plays nothing —
    /// degrade, never panic.
    pub fn play_sound(
        &mut self,
        handle: crate::asset::server::SoundHandle,
        pos: Vec3,
        gain: f32,
        rate: f32,
    ) -> bool {
        let Some(clip) = self.assets.clip(handle) else {
            return false;
        };
        let clip = clip.clone();
        self.audio.play_clip(clip, pos, gain, rate);
        true
    }

    /// Stop every voice — the audio seam's mute path.
    pub fn mute(&mut self) {
        self.audio.stop_all();
    }

    /// Downcast the physics backend to the built-in RapierWorld, if it is one.
    /// Example-internal utilities (terrain collider builders, player controllers)
    /// need concrete RapierWorld access for methods like `add_brush` and
    /// `add_capsule` that are not part of the `PhysicsBackend` trait. Returns
    /// `None` when a custom backend is set.
    pub fn physics_as_rapier(&mut self) -> Option<&mut physics::RapierWorld> {
        // Cast the trait object to dyn Any, then downcast.
        let any: &mut dyn std::any::Any = &mut *self.physics;
        any.downcast_mut::<physics::RapierWorld>()
    }

    /// The serialized pipeline cache, for persisting between runs; hand it
    /// back through [`Engine::with_pipeline_cache`] to skip driver-side
    /// compilation at startup. `None` when the backend exposes no blob.
    #[must_use]
    pub fn pipeline_cache_data(&self) -> Option<Vec<u8>> {
        self.renderer.pipeline_cache_data()
    }

    /// Turn one negotiated feature on or off.
    pub fn set_feature(&mut self, feature: crate::render::features::Feature, on: bool) {
        self.features.set(feature, on);
    }

    /// True when a feature runs: supported by the hardware, implemented by
    /// the renderer, and enabled by the user.
    pub fn feature_active(&self, feature: crate::render::features::Feature) -> bool {
        self.features.active(feature)
    }

    /// Build every registered plugin.
    pub fn build_plugins(&mut self, headless: bool) {
        let step = self.step;
        let mut registry = std::mem::take(&mut self.plugins);
        registry.build_all(self, step, headless);
        self.plugins = registry;
    }

    /// Run every plugin's per-frame hook.
    pub fn update_plugins(&mut self, headless: bool, dt: f32) {
        let step = self.step;
        let mut registry = std::mem::take(&mut self.plugins);
        registry.update_all(self, step, headless, dt);
        self.plugins = registry;
    }

    /// Tear every plugin down, in reverse build order.
    pub fn shutdown_plugins(&mut self, headless: bool) {
        let step = self.step;
        let mut registry = std::mem::take(&mut self.plugins);
        registry.shutdown_all(self, step, headless);
        self.plugins = registry;
    }
}

impl Engine {
    /// Build the HUD overlay from the renderer's font atlas. Call once after
    /// construction; the engine does it for you in `new` when a renderer exists.
    pub fn build_overlay(&mut self) {
        if self.overlay.is_none() {
            self.overlay = Some(crate::render::overlay::Overlay::new(&self.renderer));
        }
    }

    /// The overlay's command list, for pushing rectangles and text.
    pub fn overlay_commands(&mut self) -> &mut crate::render::overlay::OverlayCmds {
        self.build_overlay();
        &mut self.overlay.as_mut().unwrap().cmds
    }

    /// Render a scene view and then draw the HUD overlay into the same presented
    /// target, so a windowed app gets the overlay on screen without naming any
    /// wgpu type. In offscreen mode the overlay is drawn into the offscreen
    /// target, which is what the headless screenshot path reads back.
    /// Records a `render` profiler scope covering the scene draw, the
    /// overlay draw and the present; like `render_view`, no `begin` — the
    /// sample accumulates until the next `frame()` or `clear()`. The body
    /// deliberately stays separate from `render_view`'s (the overlay draw
    /// sits between the scene render and the present); only the timing is
    /// shared.
    pub fn render_view_with_overlay(
        &mut self,
        view: SceneView,
        overlay: &mut crate::render::overlay::OverlayCmds,
    ) {
        let start = std::time::Instant::now();
        self.renderer.ensure_offscreen();
        let (target, acquired) = self.acquire_target();
        {
            self.renderer.render(&view, Some(&target));
        }
        if let Some(o) = self.overlay.as_mut() {
            o.begin(overlay.width(), overlay.height());
            // Copy the caller's commands into the GPU-backed overlay.
            o.cmds.vertices.clear();
            o.cmds.indices.clear();
            o.cmds.vertices.extend_from_slice(&overlay.vertices);
            o.cmds.indices.extend_from_slice(&overlay.indices);
            o.cmds.width = overlay.width();
            o.cmds.height = overlay.height();
            o.draw(&mut self.renderer, &target);
        }
        if let Some(tex) = acquired {
            self.renderer.present(tex);
        }
        let ms = start.elapsed().as_secs_f32() * 1000.0;
        self.profiler.scope("render", ms);
    }
}
