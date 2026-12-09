//! quake3rs — a Quake III Arena-style first person shooter.
//!
//! Run it for a window:
//! ```text
//! cargo run --release
//! ```
//! Run it headless for evidence:
//! ```text
//! cargo run --release -- --offscreen --frames 600 --screenshot art/shot.bmp
//! ```
//!
//! The loop is a fixed-timestep server at [`SERVER_FPS`] Hz with the renderer
//! running as fast as the swapchain allows. Input is sampled once per rendered
//! frame and handed to the server as one command; the server owns all state.

use std::time::Instant;

use quake3rs::game::hud::{FpsGraph, HudContext};
use quake3rs::game::match_loop::{LocalInput, Server};
use quake3rs::game::tuning;
use quake3rs::gfx::backend::{Camera, Gpu};
use quake3rs::gfx::mesh::{MeshBuilder, GpuMesh, brush_mesh};
use quake3rs::gfx::overlay::Overlay;
use quake3rs::gfx::renderer::{Draw, Material, PointLightGpu, Renderer, SceneView};
use quake3rs::math::{Mat4, Vec3};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

/// The keys the input layer tracks, mapped from winit's logical keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Key2 {
    Forward,
    Back,
    Left,
    Right,
    Jump,
    Crouch,
    Slot1,
    Slot2,
    Slot3,
    Slot4,
    Slot5,
    Tab,
    Help,
    Audio,
    Restart,
    Escape,
}

/// Command line, parsed once.
struct Args {
    offscreen: bool,
    frames: u64,
    width: u32,
    height: u32,
    seed: u64,
    audio: bool,
    post: bool,
    screenshot: Option<String>,
    help: bool,
}

impl Args {
    fn parse() -> Args {
        let mut args = Args {
            offscreen: false,
            frames: 0,
            width: 1280,
            height: 720,
            seed: 0x5eed,
            audio: true,
            post: true,
            screenshot: None,
            help: false,
        };
        let mut it = std::env::args().skip(1);
        while let Some(a) = it.next() {
            match a.as_str() {
                "--offscreen" | "--headless" => args.offscreen = true,
                "--frames" => args.frames = it.next().and_then(|v| v.parse().ok()).unwrap_or(600),
                "--width" => args.width = it.next().and_then(|v| v.parse().ok()).unwrap_or(1280),
                "--height" => args.height = it.next().and_then(|v| v.parse().ok()).unwrap_or(720),
                "--seed" => args.seed = it.next().and_then(|v| v.parse().ok()).unwrap_or(0x5eed),
                "--no-audio" => args.audio = false,
                "--no-post" => args.post = false,
                "--screenshot" => args.screenshot = it.next(),
                "--help" | "-h" => args.help = true,
                other => {
                    eprintln!("unknown argument: {other}");
                    args.help = true;
                }
            }
        }
        args
    }
}

fn usage() {
    eprintln!(
        "quake3rs — a Quake III Arena-style FPS\n\
         \n\
         options:\n\
         \x20 --offscreen            run without a window (bench mode)\n\
         \x20 --frames N             stop after N simulated frames (default 600)\n\
         \x20 --width W --height H   render size (default 1280x720)\n\
         \x20 --seed N               match seed (default 24301)\n\
         \x20 --no-audio             skip the audio device\n\
         \x20 --no-post              skip bloom and tonemapping\n\
         \x20 --screenshot PATH      write a BMP of the last frame\n\
         \x20 --help                 this text\n\
         \n\
         keys: WASD move, space jump, ctrl crouch, mouse look, LMB fire,\n\
         \x20     1-5 weapons, wheel cycle, TAB scoreboard, F1 help, F2 audio,\n\
         \x20     R restart, ESC release the mouse."
    );
}

/// The whole application: window, GPU, server, renderer and HUD.
struct App {
    args: Args,
    #[allow(dead_code)]
    gpu: Option<Gpu>,
    renderer: Option<Renderer>,
    overlay: Option<Overlay>,
    window: Option<std::rc::Rc<Window>>,
    server: Server,
    /// Static geometry, one mesh per material.
    static_meshes: Vec<(u32, u32)>,
    /// Static geometry that casts shadows.
    static_shadow_meshes: Vec<(u32, u32)>,
    /// Dynamic geometry rebuilt every frame.
    #[allow(dead_code)]
    dynamic_mesh: Option<GpuMesh>,
    #[allow(dead_code)]
    dynamic_material: Option<u32>,
    accumulator: f32,
    last_frame: Instant,
    fps_graph: FpsGraph,
    fps: f32,
    frame: u64,
    show_scoreboard: bool,
    show_help: bool,
    mouse_captured: bool,
    mouse_dx: f32,
    mouse_dy: f32,
    keys: std::collections::HashSet<Key2>,
    attack_held: bool,
    audio: Option<quake3rs::game::audio::Mixer>,
    audio_on: bool,
    pending_sounds: Vec<(quake3rs::game::sfx::Sfx, Vec3, f32)>,
    #[allow(dead_code)]
    last_kill_count: usize,
    #[allow(dead_code)]
    last_health: i32,
    screenshot_written: bool,
    offscreen_target: Option<wgpu::Texture>,
    offscreen_view: Option<wgpu::TextureView>,
    bench_done: bool,
    wheel_next: bool,
    wheel_prev: bool,
    last_cursor: winit::dpi::PhysicalPosition<f64>,
}

impl App {
    fn new(args: Args) -> App {
        let map = quake3rs::game::map::arena();
        let world = quake3rs::game::map::arena_world();
        let names = ["YOU", "SARGE", "ORBB", "FUZZKILL", "RANGER"];
        let mut server = Server::new(world, &map, &names, args.seed);
        server.state.frag_limit = tuning::FRAG_LIMIT;
        server.state.time_limit = 600.0;

        let audio_on = args.audio;
        let audio = if audio_on {
            quake3rs::game::audio::Mixer::new()
        } else {
            None
        };

        App {
            args,
            gpu: None,
            renderer: None,
            overlay: None,
            window: None,
            server,
            static_meshes: Vec::new(),
            static_shadow_meshes: Vec::new(),
            dynamic_mesh: None,
            dynamic_material: None,
            accumulator: 0.0,
            last_frame: Instant::now(),
            fps_graph: FpsGraph::new(120),
            fps: 0.0,
            frame: 0,
            show_scoreboard: false,
            show_help: true,
            mouse_captured: false,
            mouse_dx: 0.0,
            mouse_dy: 0.0,
            keys: std::collections::HashSet::new(),
            attack_held: false,
            audio,
            audio_on,
            pending_sounds: Vec::new(),
            last_kill_count: 0,
            last_health: tuning::START_HEALTH,
            screenshot_written: false,
            offscreen_target: None,
            offscreen_view: None,
            bench_done: false,
            wheel_next: false,
            wheel_prev: false,
            last_cursor: winit::dpi::PhysicalPosition::new(0.0, 0.0),
        }
    }

    /// Build the GPU, the renderer and the static geometry.
    fn init_gpu(&mut self, window: Option<&Window>, display: Option<winit::event_loop::OwnedDisplayHandle>) {
        let gpu = Gpu::new(window, display, self.args.width, self.args.height);
        let mut renderer = Renderer::new(gpu, 256);
        renderer.exposure = if self.args.post { 1.1 } else { 1.0 };
        renderer.bloom_intensity = if self.args.post { 0.35 } else { 0.0 };

        // Static world geometry, grouped by material so each draw binds one.
        // Two lists: everything, and the shadow casters (the ceiling is excluded).
        let map = quake3rs::game::map::arena();
        let mut by_material: std::collections::HashMap<quake3rs::gfx::texture::TexId, MeshBuilder> =
            std::collections::HashMap::new();
        let mut shadow_by_material: std::collections::HashMap<quake3rs::gfx::texture::TexId, MeshBuilder> =
            std::collections::HashMap::new();
        for brush in &map.brushes {
            let tile = brush.uv_scale.max(brush.material.world_tile());
            let mb = brush_mesh(brush, tile);
            by_material.entry(brush.material).or_default();
            let entry = by_material.get_mut(&brush.material).unwrap();
            let base = entry.vertices.len();
            entry.vertices.extend_from_slice(&mb.vertices);
            for i in &mb.indices {
                entry.indices.push(i + base as u32);
            }
            if !brush.no_shadow {
                shadow_by_material.entry(brush.material).or_default();
                let entry = shadow_by_material.get_mut(&brush.material).unwrap();
                let base = entry.vertices.len();
                entry.vertices.extend_from_slice(&mb.vertices);
                for i in &mb.indices {
                    entry.indices.push(i + base as u32);
                }
            }
        }
        let mut static_meshes = Vec::new();
        for (material, mb) in by_material {
            let mesh = renderer.add_mesh(GpuMesh::new(&renderer.gpu.device, &mb));
            let mat = renderer.add_material(Material::new(material).rough(0.9));
            static_meshes.push((mesh, mat));
        }
        let mut shadow_meshes = Vec::new();
        for (material, mb) in shadow_by_material {
            let mesh = renderer.add_mesh(GpuMesh::new(&renderer.gpu.device, &mb));
            let mat = renderer.add_material(Material::new(material).rough(0.9));
            shadow_meshes.push((mesh, mat));
        }
        self.static_meshes = static_meshes;
        self.static_shadow_meshes = shadow_meshes;

        if self.args.offscreen {
            let target = renderer
                .gpu
                .color_texture(self.args.width, self.args.height, renderer.gpu.surface_format, 1);
            let view = target.create_view(&wgpu::TextureViewDescriptor::default());
            self.offscreen_target = Some(target);
            self.offscreen_view = Some(view);
        }

        self.overlay = Some(Overlay::new(&renderer));
        self.renderer = Some(renderer);
    }

    /// Input for this frame, from the keyboard and mouse state.
    fn local_input(&mut self) -> LocalInput {
        let mut forward = 0.0;
        let mut right = 0.0;
        if self.keys.contains(&Key2::Forward) {
            forward += 1.0;
        }
        if self.keys.contains(&Key2::Back) {
            forward -= 1.0;
        }
        if self.keys.contains(&Key2::Left) {
            right -= 1.0;
        }
        if self.keys.contains(&Key2::Right) {
            right += 1.0;
        }
        let jump = self.keys.contains(&Key2::Jump);
        let crouch = self.keys.contains(&Key2::Crouch);

        let mut weapon = 0;
        for (i, key) in [
            Key2::Slot1,
            Key2::Slot2,
            Key2::Slot3,
            Key2::Slot4,
            Key2::Slot5,
        ]
        .iter()
        .enumerate()
        {
            if self.keys.contains(key) {
                weapon = i as u32 + 1;
            }
        }

        let input = LocalInput {
            forward,
            right,
            jump,
            attack: self.attack_held,
            alternate: false,
            crouch,
            yaw_delta: self.mouse_dx,
            pitch_delta: self.mouse_dy,
            weapon,
            next_weapon: self.wheel_next,
            prev_weapon: self.wheel_prev,
        };
        self.wheel_next = false;
        self.wheel_prev = false;
        self.mouse_dx = 0.0;
        self.mouse_dy = 0.0;
        input
    }

    /// Advance the simulation by one fixed step and collect the sounds it made.
    fn step(&mut self) {
        let before_kills = self.server.state.kills.len();
        let before_projectiles = self.server.state.projectiles.len();
        let before_lights = self.server.state.lights.len();
        let health_before = self.server.state.local_actor().health;

        let input = self.local_input();
        self.server.set_local_input(input);
        self.server.tick(1.0 / tuning::SERVER_FPS as f32);

        // Sounds from new explosions and shots.
        let state = &self.server.state;
        for l in state.lights.iter().skip(before_lights) {
            if l.max_time > 0.2 {
                self.pending_sounds
                    .push((quake3rs::game::sfx::Sfx::RocketExplosion, l.pos, 1.0));
            }
        }
        for a in state.actors.iter() {
            if a.muzzle > 0.0 && a.fire_cooldown > a.weapon.fire_rate() * 0.5 {
                self.pending_sounds
                    .push((a.weapon.fire_sound(), a.eye(), a.id as f32 / 10.0));
            }
        }
        if state.kills.len() > before_kills {
            self.pending_sounds
                .push((quake3rs::game::sfx::Sfx::Death, state.actors[0].pos, 0.8));
        }
        let _ = before_projectiles;
        if self.server.state.local_actor().health < health_before {
            self.pending_sounds
                .push((quake3rs::game::sfx::Sfx::Pain, self.server.state.local_actor().pos, 0.6));
        }

        // Footsteps.
        let local = self.server.state.local_actor();
        if local.grounded {
            let interval = quake3rs::game::player::step_interval(local.crouching);
            if local.step_distance > interval {
                self.pending_sounds
                    .push((quake3rs::game::sfx::Sfx::Footstep, local.pos, 0.35));
                if let Some(a) = self.server.state.actor_mut(local.id) {
                    a.step_distance = 0.0;
                }
            }
        }
    }

    /// Build the per-frame draw list.
    fn build_scene(&mut self) -> Vec<Draw> {
        let mut draws: Vec<Draw> = Vec::new();
        let cam = self.camera();
        let right = cam.right();
        let up = cam.up();
        let renderer = self.renderer.as_mut().unwrap();

        // Static world.
        for (mesh, material) in self.static_meshes.clone() {
            draws.push(Draw {
                mesh,
                material,
                model: Mat4::IDENTITY,
            });
        }

        // Actors: a hull box plus a head box, tinted by state. The local actor
        // is skipped — its own hull would sit inside the camera and block view.
        let mut mb = MeshBuilder::new();
        let state = &self.server.state;
        for a in &state.actors {
            if !a.alive || a.id == state.local {
                continue;
            }
            let h = quake3rs::game::player::hull_height(a.crouch_blend);
            let body_h = h * 0.7;
            mb.box_at(
                Vec3::new(a.pos.x, a.pos.y, a.pos.z + body_h * 0.5),
                Vec3::new(tuning::HULL_HALF_XY, tuning::HULL_HALF_XY, body_h * 0.5),
            );
            mb.box_at(
                Vec3::new(a.pos.x, a.pos.y, a.pos.z + h - 6.0),
                Vec3::new(9.0, 9.0, 6.0),
            );
        }
        // Projectiles.
        for p in &state.projectiles {
            let r = match p.kind {
                quake3rs::game::weapons::ProjectileKind::Rocket => 6.0,
                quake3rs::game::weapons::ProjectileKind::Grenade => 4.0,
            };
            mb.ico(p.pos, r, 1);
        }
        // Items.
        for item in &state.items {
            if !item.active {
                continue;
            }
            let bob = (item.phase * 2.0).sin() * 4.0;
            mb.ico(
                Vec3::new(item.pos.x, item.pos.y, item.pos.z + bob),
                10.0,
                1,
            );
        }
        // Particles as camera-facing quads.
        for p in &state.particles {
            let t = (p.life / p.max_life).clamp(0.0, 1.0);
            let size = p.size * (0.4 + t * 0.6);
            mb.billboard(p.pos, right, up, quake3rs::gfx::mesh::Vec2ish(size, size));
        }
        // Decals as quads hugging the surface.
        for d in &state.decals {
            let tangent = if d.normal.z.abs() > 0.99 {
                Vec3::X
            } else {
                d.normal.cross(Vec3::Z).normalized()
            };
            let bitangent = d.normal.cross(tangent).normalized();
            let s = d.size;
            let c = d.pos + d.normal * 0.4;
            let a = c - tangent * s - bitangent * s;
            let b = c + tangent * s - bitangent * s;
            let cc = c + tangent * s + bitangent * s;
            let dd = c - tangent * s + bitangent * s;
            mb.quad(
                quake3rs::gfx::mesh::Vertex::new(a, d.normal, [0.0, 0.0], tangent),
                quake3rs::gfx::mesh::Vertex::new(b, d.normal, [1.0, 0.0], tangent),
                quake3rs::gfx::mesh::Vertex::new(cc, d.normal, [1.0, 1.0], tangent),
                quake3rs::gfx::mesh::Vertex::new(dd, d.normal, [0.0, 1.0], tangent),
            );
        }

        if !mb.is_empty() {
            let mesh = GpuMesh::new(&renderer.gpu.device, &mb);
            let index = renderer.add_mesh(mesh);
            let material = renderer.add_material(
                Material::new(quake3rs::gfx::texture::TexId::MetalPlate)
                    .tinted([1.0, 0.35, 0.3, 1.0])
                    .rough(0.5)
                    .metal(0.2),
            );
            draws.push(Draw {
                mesh: index,
                material,
                model: Mat4::IDENTITY,
            });
        }

        draws
    }

    fn camera(&self) -> Camera {
        let a = self.server.state.local_actor();
        let mut cam = Camera::new(a.eye(), a.yaw, a.pitch, self.args.width as f32 / self.args.height as f32);
        // View bob while running.
        let speed = Vec3::new(a.vel.x, a.vel.y, 0.0).length();
        if a.grounded && speed > 40.0 {
            let t = a.bob * tuning::BOB_FREQUENCY;
            cam.bob = cam.right() * (t.sin() * tuning::BOB_AMOUNT)
                + Vec3::Z * (t.cos() * 2.0 * tuning::BOB_AMOUNT);
        }
        cam
    }

    fn lights(&self) -> Vec<PointLightGpu> {
        let mut out = Vec::new();
        for l in self.server.state.lights.iter() {
            let fade = (l.time / l.max_time).clamp(0.0, 1.0);
            out.push(PointLightGpu {
                position: l.pos,
                radius: l.radius,
                color: l.color,
                intensity: fade * 2.0,
            });
        }
        // Quad damage glows around its carrier.
        for a in self.server.state.actors.iter() {
            if a.alive && a.quad > 0.0 {
                out.push(PointLightGpu {
                    position: a.hull_center(),
                    radius: 220.0,
                    color: [1.0, 0.85, 0.2],
                    intensity: 1.2,
                });
            }
        }
        out.truncate(16);
        out
    }

    fn render_frame(&mut self) {
        let map = quake3rs::game::map::arena();
        let draws = self.build_scene();
        let shadow_draws: Vec<Draw> = self
            .static_shadow_meshes
            .iter()
            .map(|(mesh, material)| Draw {
                mesh: *mesh,
                material: *material,
                model: Mat4::IDENTITY,
            })
            .collect();
        let lights = self.lights();
        let cam = self.camera();

        let view = SceneView {
            camera: cam,
            sun_dir: map.sun_dir,
            fog_color: map.fog_color,
            fog_density: map.fog_density,
            draws: &draws,
            shadow_draws: &shadow_draws,
            lights: &lights,
            time: self.server.state.time,
        };

        // Acquire the swapchain texture once and keep it: presenting a second
        // acquisition would destroy the one that was just rendered into.
        let acquired = if self.offscreen_view.is_some() {
            None
        } else {
            match self.renderer.as_ref().unwrap().gpu.current_frame() {
                wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => Some(t),
                _ => None,
            }
        };
        if acquired.is_none() && self.offscreen_view.is_none() {
            return;
        }
        let target = match &acquired {
            Some(t) => t.texture.create_view(&wgpu::TextureViewDescriptor::default()),
            None => self.offscreen_view.clone().expect("offscreen view"),
        };

        self.renderer.as_mut().unwrap().render(&view, Some(&target));

        if std::env::var("Q3RS_DEBUG").is_ok() {
            eprintln!(
                "debug: draws={} lights={} particles={} camera=({:.1},{:.1},{:.1}) yaw={:.2}",
                draws.len(),
                lights.len(),
                self.server.state.particles.len(),
                cam.eye.x,
                cam.eye.y,
                cam.eye.z,
                cam.yaw
            );
        }

        // HUD.
        if let Some(overlay) = self.overlay.as_mut() {
            overlay.begin(self.args.width as f32, self.args.height as f32);
            let ctx = HudContext {
                state: &self.server.state,
                stats: &self.server.stats,
                fps: self.fps,
                fps_graph: &self.fps_graph,
                show_scoreboard: self.show_scoreboard,
                show_help: self.show_help,
                audio_enabled: self.audio_on,
                ping_ms: 0.0,
            };
            quake3rs::game::hud::draw(overlay, &ctx);
            if std::env::var("Q3RS_DEBUG_HUD").is_ok() {
                // Pure colour probes: red, green, blue, white, in that order.
                overlay.rect(20.0, 20.0, 40.0, 40.0, [1.0, 0.0, 0.0, 1.0]);
                overlay.rect(70.0, 20.0, 40.0, 40.0, [0.0, 1.0, 0.0, 1.0]);
                overlay.rect(120.0, 20.0, 40.0, 40.0, [0.0, 0.0, 1.0, 1.0]);
                overlay.rect(170.0, 20.0, 40.0, 40.0, [1.0, 1.0, 1.0, 1.0]);
            }
            overlay.draw(self.renderer.as_mut().unwrap(), &target);
        }

        if let Some(t) = acquired {
            if let Some(gpu) = self.renderer.as_ref().map(|r| &r.gpu) {
                gpu.queue.present(t);
            }
        }
    }

    fn pump_audio(&mut self) {
        let Some(mixer) = self.audio.as_mut() else {
            return;
        };
        let a = self.server.state.local_actor();
        mixer.set_listener(a.eye(), a.right_dir(), a.view_dir());
        for (sfx, pos, gain) in self.pending_sounds.drain(..) {
            mixer.play(sfx, pos, gain, 1.0);
        }
        mixer.reap();
    }

    fn write_screenshot(&mut self, path: &str) {
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        let w = self.args.width;
        let h = self.args.height;
        let source = match std::env::var("Q3RS_DUMP").as_deref() {
            Ok("scene") => renderer.scene_texture.clone(),
            Ok("msaa") => renderer.msaa_texture.clone(),
            _ => self.offscreen_target.clone().expect("offscreen target"),
        };
        // The scene target is half float; the staging buffer must match its format.
        let hdr = matches!(std::env::var("Q3RS_DUMP").as_deref(), Ok("scene") | Ok("msaa"));
        let bytes_per_pixel = if hdr { 8 } else { 4 };
        let buffer = renderer.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (w * h * bytes_per_pixel as u32) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = renderer
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * bytes_per_pixel),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        renderer.gpu.queue.submit([encoder.finish()]);

        let slice = buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let _ = renderer.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = receiver.recv();
        let raw: Vec<u8> = slice.get_mapped_range().expect("mapped buffer").to_vec();
        buffer.unmap();
        let _ = &raw;

        // Half float to byte conversion for the HDR dumps.
        let rgba: Vec<u8> = if hdr {
            raw.chunks(8)
                .map(|p| {
                    let mut out = [0u8; 4];
                    for c in 0..4 {
                        let bits = u16::from_le_bytes([p[c * 2], p[c * 2 + 1]]);
                        out[c] = f16_to_u8(bits);
                    }
                    out
                })
                .flatten()
                .collect()
        } else {
            raw
        };

        match write_bmp(path, w, h, &rgba) {
            Ok(()) => eprintln!("wrote {} ({}x{})", path, w, h),
            Err(e) => eprintln!("screenshot failed: {e}"),
        }
    }
}

/// Decode an IEEE 754 half float to a byte in 0..255.
fn f16_to_u8(bits: u16) -> u8 {
    let sign = (bits >> 15) & 1;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as i32;
    let value = if exp == 0 {
        if frac == 0 {
            0.0
        } else {
            (frac as f32) / 1024.0 * (2.0f32).powi(-14)
        }
    } else if exp == 31 {
        if frac == 0 {
            if sign == 1 {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            }
        } else {
            f32::NAN
        }
    } else {
        (1.0 + (frac as f32) / 1024.0) * (2.0f32).powi(exp - 15)
    };
    if !value.is_finite() {
        return if value.is_nan() { 128 } else if sign == 1 { 0 } else { 255 };
    }
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Write an uncompressed 24-bit BMP.
fn write_bmp(path: &str, width: u32, height: u32, rgba: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let row_bytes = width * 3;
    let padding = (4 - (row_bytes % 4)) % 4;
    let data_size = (row_bytes + padding) as u32 * height;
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
            // The source is BGRA (the swapchain format), and a BMP row is BGR,
            // so the bytes copy straight across.
            row[dst] = rgba[src];
            row[dst + 1] = rgba[src + 1];
            row[dst + 2] = rgba[src + 2];
        }
        f.write_all(&row)?;
    }
    Ok(())
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.renderer.is_some() {
            return;
        }
        let window = event_loop
            .create_window(
                Window::default_attributes()
                    .with_title("quake3rs")
                    .with_inner_size(winit::dpi::PhysicalSize::new(
                        self.args.width,
                        self.args.height,
                    )),
            )
            .expect("window");
        let window = std::rc::Rc::new(window);
        self.init_gpu(Some(&window), Some(event_loop.owned_display_handle()));
        self.window = Some(window);
        event_loop.set_control_flow(ControlFlow::Poll);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    self.args.width = size.width;
                    self.args.height = size.height;
                    if let Some(r) = self.renderer.as_mut() {
                        r.resize(size.width, size.height);
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let Some(key) = map_key(&event.logical_key) {
                    match event.state {
                        ElementState::Pressed => {
                            self.keys.insert(key);
                            match key {
                                Key2::Tab => self.show_scoreboard = true,
                                Key2::Help => self.show_help = !self.show_help,
                                Key2::Audio => {
                                    self.audio_on = !self.audio_on;
                                    if let Some(m) = self.audio.as_mut() {
                                        m.set_volume(if self.audio_on { 0.8 } else { 0.0 });
                                    }
                                }
                                Key2::Restart => {
                                    let map = quake3rs::game::map::arena();
                                    let names = ["YOU", "SARGE", "ORBB", "FUZZKILL", "RANGER"];
                                    self.server = Server::new(
                                        quake3rs::game::map::arena_world(),
                                        &map,
                                        &names,
                                        self.args.seed ^ (self.frame as u64),
                                    );
                                }
                                Key2::Escape => {
                                    if let Some(w) = &self.window {
                                        let _ = w.set_cursor_grab(winit::window::CursorGrabMode::None);
                                        w.set_cursor_visible(true);
                                    }
                                    self.mouse_captured = false;
                                }
                                _ => {}
                            }
                        }
                        ElementState::Released => {
                            self.keys.remove(&key);
                            if key == Key2::Tab {
                                self.show_scoreboard = false;
                            }
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Left {
                    self.attack_held = state == ElementState::Pressed;
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let amount = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                if amount > 0.0 {
                    self.wheel_prev = true;
                } else if amount < 0.0 {
                    self.wheel_next = true;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.mouse_captured {
                    // winit reports absolute positions; track the delta ourselves.
                    let last = self.last_cursor;
                    self.mouse_dx += (position.x - last.x) as f32;
                    self.mouse_dy += (position.y - last.y) as f32;
                    self.last_cursor = position;
                } else {
                    self.last_cursor = position;
                }
            }
            WindowEvent::Focused(focused) => {
                self.mouse_captured = focused;
                if let Some(w) = &self.window {
                    let _ = w.set_cursor_grab(if focused {
                        winit::window::CursorGrabMode::Locked
                    } else {
                        winit::window::CursorGrabMode::None
                    });
                    w.set_cursor_visible(!focused);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        let fps = if dt > 0.0 { 1.0 / dt } else { 0.0 };
        self.fps = self.fps * 0.9 + fps * 0.1;
        self.fps_graph.push(fps);

        // Fixed timestep simulation.
        self.accumulator += dt.min(0.25);
        let step = 1.0 / tuning::SERVER_FPS as f32;
        let mut steps = 0;
        while self.accumulator >= step && steps < 8 {
            self.step();
            self.accumulator -= step;
            steps += 1;
            self.frame += 1;
        }

        self.pump_audio();
        self.render_frame();

        if self.args.offscreen {
            if self.frame >= self.args.frames {
                if !self.screenshot_written {
                    let path = self.args.screenshot.clone();
                    if let Some(path) = path {
                        self.write_screenshot(&path);
                    }
                    self.screenshot_written = true;
                }
                if !self.bench_done {
                    self.bench_done = true;
                    self.report_bench();
                    event_loop.exit();
                }
            }
        }
    }
}

impl App {
    fn report_bench(&self) {
        let s = &self.server.stats;
        eprintln!(
            "bench: {} frames, {:.2}s simulated, avg tick {:.3} ms, worst {:.3} ms, {} shots",
            s.ticks, s.sim_seconds, s.avg_tick_ms, s.worst_tick_ms, s.shots_fired
        );
        let state = &self.server.state;
        eprintln!(
            "match: {} actors, {} alive, {} kills, {} projectiles, {} particles, {} lights",
            state.actors.len(),
            state.alive().len(),
            state.kills.len(),
            state.projectiles.len(),
            state.particles.len(),
            state.lights.len()
        );
        for a in &state.actors {
            eprintln!(
                "  {:>8}  hp {:>3}  armor {:>3}  frags {:>2}  deaths {:>2}  pos ({:>7.1},{:>7.1},{:>7.1})",
                a.name_str(),
                a.health,
                a.armor,
                a.frags,
                a.deaths,
                a.pos.x,
                a.pos.y,
                a.pos.z
            );
        }
    }
}

/// Map a winit logical key to the engine's key set.
fn map_key(key: &Key) -> Option<Key2> {
    match key {
        Key::Named(NamedKey::Space) => Some(Key2::Jump),
        Key::Named(NamedKey::Tab) => Some(Key2::Tab),
        Key::Named(NamedKey::Escape) => Some(Key2::Escape),
        Key::Named(NamedKey::F1) => Some(Key2::Help),
        Key::Named(NamedKey::F2) => Some(Key2::Audio),
        Key::Named(NamedKey::ArrowUp) => Some(Key2::Forward),
        Key::Named(NamedKey::ArrowDown) => Some(Key2::Back),
        Key::Named(NamedKey::ArrowLeft) => Some(Key2::Left),
        Key::Named(NamedKey::ArrowRight) => Some(Key2::Right),
        Key::Named(NamedKey::Control) | Key::Named(NamedKey::Shift) => Some(Key2::Crouch),
        Key::Character(c) => match c.to_ascii_uppercase().as_str() {
            "W" => Some(Key2::Forward),
            "S" => Some(Key2::Back),
            "A" => Some(Key2::Left),
            "D" => Some(Key2::Right),
            "1" => Some(Key2::Slot1),
            "2" => Some(Key2::Slot2),
            "3" => Some(Key2::Slot3),
            "4" => Some(Key2::Slot4),
            "5" => Some(Key2::Slot5),
            "R" => Some(Key2::Restart),
            _ => None,
        },
        _ => None,
    }
}

fn main() {
    let args = Args::parse();
    if args.help {
        usage();
        return;
    }

    let mut app = App::new(args);

    if app.args.offscreen {
        // No window: build the GPU and run the loop by hand.
        app.init_gpu(None, None);
        let mut frames = 0;
        while frames < app.args.frames {
            let now = Instant::now();
            let dt = now.duration_since(app.last_frame).as_secs_f32();
            app.last_frame = now;
            app.fps = if dt > 0.0 { 1.0 / dt } else { 0.0 };
            app.fps_graph.push(app.fps);
            app.accumulator += dt.min(0.25);
            let step = 1.0 / tuning::SERVER_FPS as f32;
            let mut steps = 0;
            while app.accumulator >= step && steps < 8 {
                app.step();
                app.accumulator -= step;
                steps += 1;
                frames += 1;
            }
            app.pump_audio();
            app.render_frame();
        }
        let path = app.args.screenshot.clone();
        if let Some(path) = path {
            app.write_screenshot(&path);
        }
        app.report_bench();
        return;
    }

    let event_loop = EventLoop::new().expect("event loop");
    event_loop.run_app(&mut app).expect("run app");
}