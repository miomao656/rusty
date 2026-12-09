//! raytracing — the ray-tracing demonstration.
//!
//! A row of spheres and boxes stands over a reflective plane. At startup the
//! example prints what the adapter supports (ray-tracing pipelines, ray query,
//! mesh shaders) from [`Engine::caps`], then prints which path the renderer
//! took: the ray-traced path builds a bottom-level structure per mesh and a
//! top-level structure of instances, and evaluates ray-traced shadows and
//! reflections against it; without adapter support it falls back to the
//! rasterisation path and answers the same questions with AABB ray casts.
//!
//! The raster scene always renders through the engine's shadow-mapped forward
//! pass, so the screenshot shows the objects with contact shadows and a
//! reflective plane either way.

use rusty::asset::texture::TexId;
use rusty::ecs::World;
use rusty::jobs::Scheduler;
use rusty::render::mesh::{GpuMesh, MeshBuilder, Vertex};
use rusty::render::raytrace::{TlasData, build_blas, build_tlas, occluded, trace};
use rusty::render::{Camera, Draw, Material, SceneView};
use rusty::rng::Rng;
use rusty::{Engine, Mat4, Vec3};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{WindowAttributes, WindowId};

const STEP: f32 = 1.0 / 60.0;
const NAME: &str = "raytracing";
/// Sphere radius and box half-extents, in world units.
const SPHERE_R: f32 = 26.0;
const BOX_HALF: Vec3 = Vec3::new(22.0, 22.0, 26.0);
/// Half-length of the reflective plane.
const PLANE: f32 = 1200.0;
/// X positions of the five objects, left to right: box, sphere, sphere, sphere, box.
const OBJECT_X: [f32; 5] = [-160.0, -80.0, 0.0, 80.0, 160.0];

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

/// The five objects: three spheres and two boxes, each with a rest position.
struct Object {
    /// Index into the renderer's mesh list.
    mesh: u32,
    material: u32,
    /// Rest position on the plane.
    pos: Vec3,
    /// True for the two boxes, which turn slowly about Z.
    is_box: bool,
    /// Current spin angle for the boxes.
    angle: f32,
}

struct State {
    objects: Vec<Object>,
    plane_mesh: u32,
    plane_mat: u32,
    sim_time: f32,
    /// The top-level structure used by the ray-traced path.
    tlas: TlasData,
    /// Whether the ray-traced path is available.
    ray_traced: bool,
    /// Bounding boxes of the five objects, for the AABB fallback.
    aabbs: [rusty::math::Aabb; 5],
    /// Plane sample points used to measure shadows and reflections.
    samples: Vec<Vec3>,
    shadowed: usize,
    sample_count: usize,
    reflections: usize,
    last_matrix: Mat4,
}

impl State {
    fn new(engine: &mut Engine, seed: u64) -> Self {
        let device = &engine.gpu.device;
        let mut rng = Rng::new(seed);

        // Shared bottom-level geometry: one sphere, one box, one plane.
        let mut sphere_mb = MeshBuilder::new();
        sphere_mb.ico(Vec3::ZERO, SPHERE_R, 2);
        let mut box_mb = MeshBuilder::new();
        box_mb.box_at(Vec3::ZERO, BOX_HALF);
        let mut plane_mb = MeshBuilder::new();
        let uv = |x: f32, y: f32| [x / 96.0, y / 96.0];
        plane_mb.quad(
            Vertex::new(
                Vec3::new(-PLANE, -PLANE, 0.0),
                Vec3::Z,
                uv(-PLANE, -PLANE),
                Vec3::X,
            ),
            Vertex::new(
                Vec3::new(PLANE, -PLANE, 0.0),
                Vec3::Z,
                uv(PLANE, -PLANE),
                Vec3::X,
            ),
            Vertex::new(
                Vec3::new(PLANE, PLANE, 0.0),
                Vec3::Z,
                uv(PLANE, PLANE),
                Vec3::X,
            ),
            Vertex::new(
                Vec3::new(-PLANE, PLANE, 0.0),
                Vec3::Z,
                uv(-PLANE, PLANE),
                Vec3::X,
            ),
        );

        let sphere_blas = build_blas(&positions(&sphere_mb), &sphere_mb.indices);
        let box_blas = build_blas(&positions(&box_mb), &box_mb.indices);
        let plane_blas = build_blas(&positions(&plane_mb), &plane_mb.indices);

        // Materials: polished metal spheres, painted boxes, a mirror plane.
        let sphere_mat = engine.renderer.add_material(
            Material::new(TexId::MetalPlate)
                .tinted([1.6, 1.6, 1.7, 1.0])
                .rough(0.15)
                .metal(1.0),
        );
        let box_mat = engine.renderer.add_material(
            Material::new(TexId::HexPanel)
                .tinted([1.4, 0.9, 0.4, 1.0])
                .rough(0.4)
                .metal(0.6),
        );
        let plane_mat = engine.renderer.add_material(
            Material::new(TexId::Tile)
                .tinted([0.7, 0.75, 0.85, 1.0])
                .rough(0.1)
                .metal(1.0),
        );

        // One mesh per object so each can carry its own transform; the scene
        // shader bakes transforms into vertices, so boxes are dynamic.
        let mut objects = Vec::new();
        let mut aabbs = [rusty::math::Aabb::empty(); 5];
        for (i, &x) in OBJECT_X.iter().enumerate() {
            let is_box = i == 0 || i == 4;
            let pos = Vec3::new(x, 0.0, if is_box { BOX_HALF.z } else { SPHERE_R });
            let mesh = if is_box {
                let m = engine.renderer.add_mesh(GpuMesh::dynamic(device, 24, 36));
                engine.renderer.meshes[m as usize]
                    .update_indices(&engine.gpu.queue, &box_mb.indices);
                m
            } else {
                let mut mb = MeshBuilder::new();
                mb.ico(Vec3::ZERO, SPHERE_R, 2);
                engine.renderer.add_mesh(GpuMesh::new(device, &mb))
            };
            let mat = if is_box { box_mat } else { sphere_mat };
            objects.push(Object {
                mesh,
                material: mat,
                pos,
                is_box,
                angle: rng.range(0.0, 1.0),
            });
            let half = if is_box {
                BOX_HALF
            } else {
                Vec3::ONE * SPHERE_R
            };
            aabbs[i] = rusty::math::Aabb::from_center_extents(pos, half);
        }
        let plane_mesh = engine.renderer.add_mesh(GpuMesh::new(device, &plane_mb));

        // Top-level structure: one instance per object plus the plane.
        let mut instances: Vec<(usize, Mat4)> = Vec::new();
        for (i, obj) in objects.iter().enumerate() {
            let blas_index = usize::from(obj.is_box);
            let matrix = Mat4::translation(obj.pos) * Mat4::rotation_z(obj.angle);
            instances.push((blas_index, matrix));
            let _ = i;
        }
        instances.push((2, Mat4::IDENTITY));
        let tlas = build_tlas(&instances).with_blas(vec![sphere_blas, box_blas, plane_blas]);

        // Plane sample grid for the shadow and reflection measurement.
        let mut samples = Vec::new();
        let mut sx = -200.0f32;
        while sx <= 200.0 {
            let mut sy = -80.0f32;
            while sy <= 80.0 {
                samples.push(Vec3::new(sx, sy, 0.0));
                sy += 20.0;
            }
            sx += 20.0;
        }

        Self {
            objects,
            plane_mesh,
            plane_mat,
            sim_time: 0.0,
            tlas,
            ray_traced: false,
            aabbs,
            samples,
            shadowed: 0,
            sample_count: 0,
            reflections: 0,
            last_matrix: Mat4::IDENTITY,
        }
    }

    /// Mark which path the renderer took and measure shadows and reflections.
    fn evaluate(&mut self, engine: &Engine, sun_dir: Vec3) {
        self.ray_traced = engine.caps.ray_traced();
        let sun_to_sun = (-sun_dir).normalized();
        let up = Vec3::Z;
        let mut shadowed = 0;
        let mut reflections = 0;
        for &p in &self.samples {
            let origin = p + up * 0.5;
            let target = p + sun_to_sun * 600.0;
            let hit = if self.ray_traced {
                occluded(&self.tlas, origin, target)
            } else {
                self.aabb_occluded(origin, target)
            };
            if hit {
                shadowed += 1;
            }
            // Reflect the view direction about the plane normal and count hits.
            let view_dir = (p - engine.camera.eye).normalized();
            let reflected = view_dir.reflect(up);
            let rhit = if self.ray_traced {
                trace(&self.tlas, origin, reflected, 3000.0).is_some()
            } else {
                self.aabb_trace(origin, reflected, 3000.0)
            };
            if rhit {
                reflections += 1;
            }
        }
        self.shadowed = shadowed;
        self.sample_count = self.samples.len();
        self.reflections = reflections;
    }

    /// AABB fallback occlusion test for the shadow ray.
    fn aabb_occluded(&self, origin: Vec3, target: Vec3) -> bool {
        let to_target = target - origin;
        let length = to_target.length();
        if length < 1e-6 {
            return false;
        }
        let dir = to_target / length;
        let ray = rusty::math::Ray::new(origin, dir);
        self.aabbs
            .iter()
            .any(|b| b.ray_cast(&ray, length - 1e-3).is_some())
    }

    /// AABB fallback trace for the reflection ray.
    fn aabb_trace(&self, origin: Vec3, dir: Vec3, max_t: f32) -> bool {
        let ray = rusty::math::Ray::new(origin, dir);
        self.aabbs.iter().any(|b| b.ray_cast(&ray, max_t).is_some())
    }

    /// Re-bake the rotating boxes' vertices and refresh the TLAS instance matrices.
    fn update(&mut self, engine: &mut Engine) {
        for obj in &mut self.objects {
            if !obj.is_box {
                continue;
            }
            obj.angle = STEP.mul_add(0.6, obj.angle);
            let model = Mat4::translation(obj.pos) * Mat4::rotation_z(obj.angle);
            let normal = model.normal_matrix();
            let mut mb = MeshBuilder::new();
            mb.box_at(Vec3::ZERO, BOX_HALF);
            let mut verts = Vec::with_capacity(mb.vertices.len());
            for v in &mb.vertices {
                let pos = model.transform_point(Vec3::new(v.pos[0], v.pos[1], v.pos[2]));
                let nrm = normal
                    .transform_dir(Vec3::new(v.normal[0], v.normal[1], v.normal[2]))
                    .normalized();
                let tan = normal
                    .transform_dir(Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]))
                    .normalized();
                verts.push(Vertex::new(pos, nrm, v.uv, tan));
            }
            let mesh = &mut engine.renderer.meshes[obj.mesh as usize];
            mesh.update_vertices(&engine.gpu.queue, &verts);
            mesh.set_index_count(36);
            self.last_matrix = model;
        }
        // Refresh the two box instances in the TLAS so the ray-traced path sees
        // the same rotation as the raster path.
        for (idx, obj) in self.objects.iter().enumerate() {
            if obj.is_box {
                self.tlas.instances[idx].1 =
                    Mat4::translation(obj.pos) * Mat4::rotation_z(obj.angle);
            }
        }
        self.tlas.rebuild_bounds();
    }

    fn scene_view(&self, engine: &Engine) -> SceneView {
        let mut draws = Vec::new();
        let mut shadow_draws = Vec::new();
        for obj in &self.objects {
            let model = if obj.is_box {
                Mat4::translation(obj.pos) * Mat4::rotation_z(obj.angle)
            } else {
                Mat4::translation(obj.pos)
            };
            let d = Draw {
                mesh: obj.mesh,
                material: obj.material,
                model,
            };
            draws.push(d);
            shadow_draws.push(d);
        }
        let plane = Draw {
            mesh: self.plane_mesh,
            material: self.plane_mat,
            model: Mat4::IDENTITY,
        };
        draws.push(plane);
        shadow_draws.push(plane);
        SceneView {
            camera: engine.camera,
            sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
            fog_color: [0.10, 0.12, 0.16],
            fog_density: 0.00005,
            draws,
            shadow_draws,
            lights: vec![],
            time: self.sim_time,
        }
    }
}

fn positions(mb: &MeshBuilder) -> Vec<[f32; 3]> {
    mb.vertices
        .iter()
        .map(|v| [v.pos[0], v.pos[1], v.pos[2]])
        .collect()
}

fn rt_system(state: Arc<Mutex<State>>) -> impl Fn(&mut World, f32, &mut Scheduler) + Send + Sync {
    move |_world: &mut World, dt: f32, _sched: &mut Scheduler| {
        let mut s = state.lock().unwrap();
        s.sim_time += dt;
    }
}

fn camera_for(engine: &mut Engine) {
    let eye = Vec3::new(0.0, -420.0, 220.0);
    let dir = (Vec3::new(0.0, 0.0, 30.0) - eye).normalized();
    let (yaw, pitch) = dir.to_angles();
    engine.camera = Camera::new(eye, yaw, pitch, engine.width as f32 / engine.height as f32);
}

fn print_capabilities(engine: &Engine) {
    let c = &engine.caps;
    println!(
        "raytracing: ray_tracing_pipelines={} ray_query={} mesh_shaders={} compute={} adapter={} device={} backend={}",
        c.ray_tracing_pipelines,
        c.ray_query,
        c.mesh_shaders,
        c.compute,
        c.adapter_name,
        c.device_type,
        c.backend
    );
}

fn print_path(state: &State) {
    let path = if state.ray_traced {
        "ray-traced"
    } else {
        "raster-fallback"
    };
    println!(
        "raytracing: path={path} instances={} shadow_samples={} shadowed={} reflections={}",
        state.tlas.instance_count(),
        state.sample_count,
        state.shadowed,
        state.reflections
    );
}

fn run_offscreen(args: &Args) {
    let mut engine = Engine::new(None, None, args.width, args.height, STEP, 2);
    engine.renderer.ensure_offscreen();
    let mut state = State::new(&mut engine, args.seed);
    camera_for(&mut engine);
    let sun_dir = Vec3::new(-0.5, -0.4, -0.75).normalized();
    state.evaluate(&engine, sun_dir);
    print_capabilities(&engine);
    print_path(&state);

    let state = Arc::new(Mutex::new(state));
    engine
        .world
        .schedule_system("raytracing", vec![], rt_system(Arc::clone(&state)));

    let mut total_ms = 0.0f64;
    let mut worst_ms = 0.0f32;
    let frames = args.frames;
    for _ in 0..frames {
        let t0 = Instant::now();
        engine.simulate(STEP);
        {
            let mut s = state.lock().unwrap();
            s.update(&mut engine);
        }
        let view = state.lock().unwrap().scene_view(&engine);
        engine.render_view(view);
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
    let s = state.lock().unwrap();
    println!(
        "{NAME}: frames={frames} simulated={:.2}s avg_tick={:.3}ms worst_tick={worst_ms:.3}ms path={} shadowed={}/{} reflections={}",
        s.sim_time,
        total_ms / f64::from(frames),
        if s.ray_traced {
            "ray-traced"
        } else {
            "raster-fallback"
        },
        s.shadowed,
        s.sample_count,
        s.reflections
    );
}

fn ensure_parent(path: &str) {
    if let Some(parent) = std::path::Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
}

struct App {
    engine: Option<Engine>,
    state: Option<Arc<Mutex<State>>>,
    args: Args,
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
        let mut state = State::new(&mut engine, self.args.seed);
        camera_for(&mut engine);
        let sun_dir = Vec3::new(-0.5, -0.4, -0.75).normalized();
        state.evaluate(&engine, sun_dir);
        print_capabilities(&engine);
        print_path(&state);
        let state = Arc::new(Mutex::new(state));
        engine
            .world
            .schedule_system("raytracing", vec![], rt_system(Arc::clone(&state)));
        self.engine = Some(engine);
        self.state = Some(state);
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
        let state = self.state.as_ref().unwrap();
        engine.simulate(STEP);
        {
            let mut s = state.lock().unwrap();
            s.update(engine);
        }
        let view = state.lock().unwrap().scene_view(engine);
        engine.render_view(view);
        if let Some(window) = engine.window.as_ref() {
            window.request_redraw();
        }
    }
}

fn copy_args(args: &Args) -> Args {
    Args {
        offscreen: args.offscreen,
        frames: args.frames,
        width: args.width,
        height: args.height,
        screenshot: args.screenshot.clone(),
        seed: args.seed,
    }
}

fn run_windowed(args: &Args) {
    let event_loop = EventLoop::new().unwrap_or_else(|e| fail(&format!("event loop: {e}")));
    let mut app = App {
        engine: None,
        state: None,
        args: copy_args(args),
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
