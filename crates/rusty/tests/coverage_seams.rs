//! Integration coverage for the three wired seams: `RenderPass` (the frame
//! path runs registered passes at their declared stage boundaries),
//! `PhysicsBackend` (a set backend dispatches the simulation step and the
//! accessor queries — the SR2 seam accessors) and `AudioBackend` (a set
//! backend takes play/mute). Every control side — no pass registered, no
//! backend set — pins the built-in path unchanged.
//!
//! The GPU-backed tests build a real device through `Engine::new`, serialised
//! by the same local lock the other coverage files keep (the crate's own lock
//! is `#[cfg(test)]` and an integration test cannot reach it).

use rusty::audio::backend::{AudioBackend, NullAudio, PlayRequest};
use rusty::audio::{Mixer, Sfx};
use rusty::engine::Engine;
use rusty::math::Vec3;
use rusty::physics::backend::{
    BodyHandle, BodyKind, CollisionEvent, NullPhysics, PhysicsBackend, RayHit, Shape, ShapeHit,
};
use rusty::render::passes::{PassContext, PassStage, RenderPass};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Serialise GPU device creation across this test binary (lavapipe faults on
/// concurrent device creation; see `coverage_render.rs`).
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

// ---- RenderPass ------------------------------------------------------------

/// A fullscreen solid-colour triangle: the pass draws through
/// [`PassContext::render`], proving the frame path hands a pass the device,
/// encoder and target it needs to draw.
struct TintPass {
    runs: Arc<AtomicUsize>,
    pipeline: Option<wgpu::RenderPipeline>,
}

const TINT_SRC: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4f {
    let pos = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0))[idx];
    return vec4f(pos, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4f {
    return vec4f(0.8, 0.1, 0.2, 1.0);
}
"#;

/// The linear colour the fragment writes; the target is sRGB-encoded, so the
/// readback bytes follow [`srgb`].
const TINT: (f32, f32, f32) = (0.8, 0.1, 0.2);

impl RenderPass for TintPass {
    fn name(&self) -> &'static str {
        "tint"
    }
    fn stage(&self) -> PassStage {
        PassStage::Overlay
    }
    fn inputs(&self) -> &[String] {
        &[]
    }
    fn outputs(&self) -> &[String] {
        &[]
    }
    fn execute(&mut self, ctx: &mut PassContext) {
        self.runs.fetch_add(1, Ordering::SeqCst);
        let Some(render) = ctx.render.as_mut() else {
            return;
        };
        let pipeline = self.pipeline.get_or_insert_with(|| {
            let module = render
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("tint"),
                    source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(TINT_SRC)),
                });
            render
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("tint"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: render.target_format,
                            blend: Some(wgpu::BlendState::REPLACE),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                })
        });
        let mut pass = render
            .encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tint"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: render.target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        pass.set_pipeline(pipeline);
        pass.draw(0..3, 0..1);
    }
}

/// A pass that records its name and draws nothing: the "needs nothing" case
/// that ignores `ctx.render`.
struct OrderPass {
    name: &'static str,
    stage: PassStage,
    log: Arc<Mutex<Vec<&'static str>>>,
}

impl RenderPass for OrderPass {
    fn name(&self) -> &'static str {
        self.name
    }
    fn stage(&self) -> PassStage {
        self.stage
    }
    fn inputs(&self) -> &[String] {
        &[]
    }
    fn outputs(&self) -> &[String] {
        &[]
    }
    fn execute(&mut self, _ctx: &mut PassContext) {
        self.log.lock().unwrap().push(self.name);
    }
}

/// A disabled pass: it must never run.
struct DisabledPass {
    log: Arc<Mutex<Vec<&'static str>>>,
}

impl RenderPass for DisabledPass {
    fn name(&self) -> &'static str {
        "disabled"
    }
    fn stage(&self) -> PassStage {
        PassStage::Screen
    }
    fn inputs(&self) -> &[String] {
        &[]
    }
    fn outputs(&self) -> &[String] {
        &[]
    }
    fn execute(&mut self, _ctx: &mut PassContext) {
        self.log.lock().unwrap().push("disabled");
        panic!("a disabled pass must not run");
    }
    fn enabled(&self) -> bool {
        false
    }
}

/// The sRGB encode the target format applies to the fragment's linear output.
fn srgb(v: f32) -> u8 {
    let e = if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (e * 255.0).round() as u8
}

/// The registered pass runs inside the frame: the frame differs from the
/// no-pass control frame and the tint region matches the expected sRGB bytes.
#[test]
fn registered_pass_runs_in_frame_at_its_stage() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    engine.renderer.ensure_offscreen();

    // Control frame: no pass registered.
    engine.render();
    let before = engine.read_pixels().expect("offscreen readback");

    let runs = Arc::new(AtomicUsize::new(0));
    engine.renderer.add_pass(Box::new(TintPass {
        runs: Arc::clone(&runs),
        pipeline: None,
    }));
    engine.render();
    let after = engine.read_pixels().expect("offscreen readback");

    assert_eq!(
        runs.load(Ordering::SeqCst),
        1,
        "the registered pass did not run in-frame"
    );
    assert_ne!(
        before, after,
        "the tinted frame is identical to the no-pass control frame"
    );
    // The tint covers the whole frame (fullscreen triangle): centre and corner.
    let (r, g, b) = TINT;
    let expect = [srgb(b), srgb(g), srgb(r)]; // BGRA readback order.
    for (x, y) in [(32, 24), (0, 0), (63, 47)] {
        let off = (y * 64 + x) * 4;
        for ch in 0..3 {
            assert!(
                (after[off + ch] as i32 - expect[ch] as i32).abs() <= 2,
                "pixel ({x},{y}) channel {ch}: {} vs expected {}",
                after[off + ch],
                expect[ch]
            );
        }
    }
}

/// Stage ordering is respected: passes run stage-rank first, registration
/// order within a stage, and a disabled pass never runs — whatever the
/// registration order was.
#[test]
fn pass_stage_order_is_respected() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    engine.renderer.ensure_offscreen();

    let log = Arc::new(Mutex::new(Vec::new()));
    let mk = |name: &'static str, stage: PassStage| OrderPass {
        name,
        stage,
        log: Arc::clone(&log),
    };
    // Registered out of stage order; the two Sky passes are registered
    // s2-first, so registration order must put s2 before s1 within the stage.
    engine
        .renderer
        .add_pass(Box::new(mk("c_overlay", PassStage::Overlay)));
    engine
        .renderer
        .add_pass(Box::new(mk("a_scene", PassStage::Scene)));
    engine
        .renderer
        .add_pass(Box::new(mk("s2_sky", PassStage::Sky)));
    engine
        .renderer
        .add_pass(Box::new(mk("s1_sky", PassStage::Sky)));
    engine
        .renderer
        .add_pass(Box::new(mk("b_present", PassStage::Present)));
    engine.renderer.add_pass(Box::new(DisabledPass {
        log: Arc::clone(&log),
    }));

    engine.render();

    let log = log.lock().unwrap();
    assert_eq!(
        *log,
        vec!["s2_sky", "s1_sky", "a_scene", "b_present", "c_overlay"],
        "stage order, then registration order, disabled skipped"
    );
}

// ---- PhysicsBackend --------------------------------------------------------

/// A backend that delegates to [`NullPhysics`], records every `step` and
/// every query the engine routes through the seam (the SR2 accessors).
struct RecordingPhysics {
    inner: NullPhysics,
    steps: Arc<Mutex<Vec<f32>>>,
    calls: Arc<Mutex<Vec<&'static str>>>,
    /// Every shape handed to `add_static`, so a dispatch is observable by
    /// shape (e.g. `Engine::add_trimesh` must arrive as `Shape::Trimesh`).
    static_shapes: Arc<Mutex<Vec<Shape>>>,
    /// When true the backend answers nothing: position/rotation miss (the
    /// degrade-rule probe).
    blind: bool,
}

impl PhysicsBackend for RecordingPhysics {
    fn name(&self) -> &'static str {
        "recording"
    }
    fn gravity(&self) -> Vec3 {
        self.inner.gravity()
    }
    fn set_gravity(&mut self, gravity: Vec3) {
        self.inner.set_gravity(gravity)
    }
    fn add_static(&mut self, shape: Shape, center: Vec3, rotation: [f32; 4]) -> BodyHandle {
        self.calls.lock().unwrap().push("add_static");
        self.static_shapes.lock().unwrap().push(shape.clone());
        self.inner.add_static(shape, center, rotation)
    }
    fn add_body(&mut self, shape: Shape, center: Vec3, mass: f32, kind: BodyKind) -> BodyHandle {
        self.calls.lock().unwrap().push("add_body");
        self.inner.add_body(shape, center, mass, kind)
    }
    fn add_sensor(&mut self, shape: Shape, center: Vec3, rotation: [f32; 4]) -> BodyHandle {
        self.calls.lock().unwrap().push("add_sensor");
        self.inner.add_sensor(shape, center, rotation)
    }
    fn drain_collision_events(&mut self) -> Vec<CollisionEvent> {
        self.calls.lock().unwrap().push("drain_collision_events");
        self.inner.drain_collision_events()
    }
    fn remove(&mut self, handle: BodyHandle) {
        self.inner.remove(handle)
    }
    fn contains(&self, handle: BodyHandle) -> bool {
        self.inner.contains(handle)
    }
    fn position(&self, handle: BodyHandle) -> Option<Vec3> {
        self.calls.lock().unwrap().push("position");
        if self.blind {
            return None;
        }
        self.inner.position(handle)
    }
    fn velocity(&self, handle: BodyHandle) -> Option<Vec3> {
        self.inner.velocity(handle)
    }
    fn rotation(&self, handle: BodyHandle) -> Option<[f32; 4]> {
        self.calls.lock().unwrap().push("rotation");
        if self.blind {
            return None;
        }
        self.inner.rotation(handle)
    }
    fn set_transform(&mut self, handle: BodyHandle, position: Vec3, rotation: [f32; 4]) {
        self.inner.set_transform(handle, position, rotation)
    }
    fn set_kind(&mut self, handle: BodyHandle, kind: BodyKind) {
        self.calls.lock().unwrap().push("set_kind");
        self.inner.set_kind(handle, kind)
    }
    fn apply_impulse(&mut self, handle: BodyHandle, impulse: Vec3) {
        self.inner.apply_impulse(handle, impulse)
    }
    fn apply_force(&mut self, handle: BodyHandle, force: Vec3, at: Vec3) {
        self.inner.apply_force(handle, force, at)
    }
    fn step(&mut self, dt: f32, world: &mut rusty::ecs::World) {
        self.steps.lock().unwrap().push(dt);
        self.inner.step(dt, world)
    }
    fn ray_cast(&self, origin: Vec3, dir: Vec3, max_t: f32) -> Option<RayHit> {
        self.inner.ray_cast(origin, dir, max_t)
    }
    fn shape_cast(&self, shape: &Shape, origin: Vec3, delta: Vec3, max_t: f32) -> Option<ShapeHit> {
        self.inner.shape_cast(shape, origin, delta, max_t)
    }
    fn move_character(
        &mut self,
        handle: BodyHandle,
        velocity: Vec3,
        dt: f32,
        step_size: f32,
        slide: bool,
    ) -> Vec3 {
        self.inner
            .move_character(handle, velocity, dt, step_size, slide)
    }
    fn grounded(&self, handle: BodyHandle) -> bool {
        self.inner.grounded(handle)
    }
    fn body_count(&self) -> usize {
        self.calls.lock().unwrap().push("body_count");
        self.inner.body_count()
    }
    fn collider_count(&self) -> usize {
        self.calls.lock().unwrap().push("collider_count");
        self.inner.collider_count()
    }
}

/// With a backend set, `Engine::simulate` steps it — and the built-in rapier
/// world is bypassed (a body added there does not fall).
#[test]
fn physics_backend_dispatches_when_set() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    let steps = Arc::new(Mutex::new(Vec::new()));
    engine.set_physics_backend(Some(Box::new(RecordingPhysics {
        inner: NullPhysics::new(),
        steps: Arc::clone(&steps),
        calls: Arc::new(Mutex::new(Vec::new())),
        static_shapes: Arc::new(Mutex::new(Vec::new())),
        blind: false,
    })));

    engine.simulate(1.0 / 60.0);
    engine.simulate(1.0 / 30.0);
    assert_eq!(
        *steps.lock().unwrap(),
        vec![1.0 / 60.0, 1.0 / 30.0],
        "the backend did not receive the simulation steps"
    );

    // The built-in world is bypassed: its body keeps its height.
    let h = engine.add_body(Vec3::new(0.0, 0.0, 100.0), Vec3::ONE, 1.0);
    let p0 = engine.body_position(h).expect("body position");
    engine.simulate(1.0 / 60.0);
    let p1 = engine.body_position(h).expect("body position");
    assert!(
        (p1.z - p0.z).abs() < 1e-3,
        "the built-in world stepped under a set backend: z {} -> {}",
        p0.z,
        p1.z
    );
}

/// No backend set ⇒ the built-in rapier path: the body falls under gravity.
#[test]
fn physics_unset_is_unchanged() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    // Default backend is RapierWorld.
    assert_eq!(engine.physics.name(), "rapier");
    let h = engine.add_body(Vec3::new(0.0, 0.0, 100.0), Vec3::ONE, 1.0);
    let p0 = engine.body_position(h).expect("body position");
    engine.simulate(1.0 / 60.0);
    let p1 = engine.body_position(h).expect("body position");
    // Gravity is -981 ups/s²: one 1/60 s step drops ≈0.27 ups.
    assert!(
        p1.z < p0.z - 0.1,
        "the built-in rapier world did not step the body: {} -> {}",
        p0.z,
        p1.z
    );
}

// ---- PhysicsBackend accessors (SR2) -----------------------------------------

/// The query side of the seam (SR2): with a backend set, the dispatching
/// accessors route to it — the backend sees the adds, the kinematic flip,
/// the position/rotation reads and both counts, and the built-in world
/// stays empty. Red before SR2: the accessors did not exist and the demo's
/// direct `engine.physics` uses never reached a set backend.
#[test]
fn physics_accessors_dispatch_when_set() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    let steps = Arc::new(Mutex::new(Vec::new()));
    let calls = Arc::new(Mutex::new(Vec::new()));
    engine.set_physics_backend(Some(Box::new(RecordingPhysics {
        inner: NullPhysics::new(),
        steps: Arc::clone(&steps),
        calls: Arc::clone(&calls),
        static_shapes: Arc::new(Mutex::new(Vec::new())),
        blind: false,
    })));

    let floor = engine.add_box(
        Vec3::new(0.0, 0.0, -60.0),
        Vec3::new(2000.0, 2000.0, 60.0),
        0.0,
    );
    let crate_body = engine.add_body(Vec3::ZERO, Vec3::ONE, 40.0);
    let ball = engine.add_sphere(Vec3::X * 10.0, 5.0, 25.0);
    engine.set_kinematic(crate_body, true);
    let ball_pos = engine.body_position(ball);
    let crate_rot = engine.body_rotation(crate_body);
    let bodies = engine.body_count();
    let colliders = engine.collider_count();

    let calls = calls.lock().unwrap();
    for expected in [
        "add_static",
        "add_body",
        "set_kind",
        "position",
        "rotation",
        "body_count",
        "collider_count",
    ] {
        assert!(
            calls.contains(&expected),
            "the backend never saw {expected} through the seam"
        );
    }
    assert_eq!(
        calls.iter().filter(|c| **c == "add_body").count(),
        2,
        "the two dynamic adds did not both reach the backend"
    );
    drop(calls);

    // The values round-trip through the backend: NullPhysics stores the add
    // position and answers the identity rotation.
    assert_eq!(ball_pos, Some(Vec3::X * 10.0));
    assert_eq!(crate_rot, Some([0.0, 0.0, 0.0, 1.0]));
    assert_eq!(bodies, 3);
    assert_eq!(colliders, 3);
    assert_ne!(floor, crate_body, "handles must stay distinct");
    // With the trait-object refactor, engine.physics IS the backend, so there's
    // no separate "built-in world" to check. The backend received all calls above.
}

/// The degrade rule: a backend that cannot answer a query hands the degrade
/// value back and logs once — later misses stay silent, nothing panics.
#[test]
fn physics_query_degrade_logs_once() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    engine.set_physics_backend(Some(Box::new(RecordingPhysics {
        inner: NullPhysics::new(),
        steps: Arc::new(Mutex::new(Vec::new())),
        calls: Arc::new(Mutex::new(Vec::new())),
        static_shapes: Arc::new(Mutex::new(Vec::new())),
        blind: true,
    })));

    let degrade_lines = |engine: &Engine| {
        engine
            .log
            .snapshot()
            .iter()
            .filter(|e| e.message.contains("cannot answer"))
            .count()
    };

    // The blind backend answers nothing: every position/rotation query
    // misses and degrades.
    assert_eq!(engine.body_position(999), None);
    assert_eq!(engine.body_rotation(999), None);
    assert_eq!(
        degrade_lines(&engine),
        1,
        "the degrade warning must log once"
    );

    // Later misses degrade silently.
    assert_eq!(engine.body_position(998), None);
    assert_eq!(engine.body_rotation(998), None);
    assert_eq!(
        degrade_lines(&engine),
        1,
        "the degrade warning logged more than once"
    );
}

/// The B3 accessors dispatch through the seam: `Engine::add_sensor` reaches
/// the backend's `add_sensor` and `Engine::drain_collision_events` reaches
/// its `drain_collision_events`. The inner `NullPhysics` degrades the sensor
/// to a solid static collider and reports no events — empty is a valid
/// answer, with no degrade log and no panic.
#[test]
fn engine_accessor_dispatches_to_backend() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    let steps = Arc::new(Mutex::new(Vec::new()));
    let calls = Arc::new(Mutex::new(Vec::new()));
    engine.set_physics_backend(Some(Box::new(RecordingPhysics {
        inner: NullPhysics::new(),
        steps: Arc::clone(&steps),
        calls: Arc::clone(&calls),
        static_shapes: Arc::new(Mutex::new(Vec::new())),
        blind: false,
    })));

    let sensor = engine.add_sensor(Vec3::new(0.0, 0.0, 50.0), Vec3::ONE, 0.25);
    let events = engine.drain_collision_events();
    engine.simulate(1.0 / 60.0);
    let after_step = engine.drain_collision_events();

    let calls = calls.lock().unwrap();
    assert!(
        calls.contains(&"add_sensor"),
        "the backend never saw add_sensor through the seam: {calls:?}"
    );
    assert!(
        calls.contains(&"drain_collision_events"),
        "the backend never saw drain_collision_events through the seam: {calls:?}"
    );
    drop(calls);

    // The NullPhysics inner degrades the sensor to a static collider (one
    // live body) and reports no events.
    assert_eq!(engine.body_count(), 1);
    assert_ne!(sensor, 999);
    assert!(events.is_empty(), "NullPhysics reported events: {events:?}");
    assert!(
        after_step.is_empty(),
        "NullPhysics reported events after a step: {after_step:?}"
    );
}

/// `Engine::add_trimesh` dispatches a [`Shape::Trimesh`] through
/// `add_static`: with a backend set, the recording backend sees the exact
/// vertices/indices the caller handed in, and the inner `NullPhysics`
/// degrades the add into a recorded static body.
#[test]
fn engine_add_trimesh_dispatches_to_backend() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    let calls = Arc::new(Mutex::new(Vec::new()));
    let static_shapes = Arc::new(Mutex::new(Vec::new()));
    engine.set_physics_backend(Some(Box::new(RecordingPhysics {
        inner: NullPhysics::new(),
        steps: Arc::new(Mutex::new(Vec::new())),
        calls: Arc::clone(&calls),
        static_shapes: Arc::clone(&static_shapes),
        blind: false,
    })));

    let vertices = vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]];
    let indices = vec![0, 1, 2];
    let handle = engine.add_trimesh(&vertices, &indices);

    assert!(
        calls.lock().unwrap().contains(&"add_static"),
        "the backend never saw add_static through the seam"
    );
    assert_eq!(
        *static_shapes.lock().unwrap(),
        vec![Shape::Trimesh {
            vertices: vertices.clone(),
            indices: indices.clone(),
        }],
        "the backend did not receive the caller's exact Trimesh shape"
    );
    assert_eq!(engine.body_count(), 1);
    assert_ne!(handle, 999);
}

/// No backend set ⇒ the accessors are the built-in rapier path: the adds
/// land in `Engine::physics` with the built-in counts (the box is a
/// collider-only entry), the position query reads it back and the body
/// falls under gravity — byte-identical to the pre-SR2 direct uses, and no
/// degrade log appears.
#[test]
fn physics_accessors_unset_use_builtin() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    // Default backend is RapierWorld.
    assert_eq!(engine.physics.name(), "rapier");

    engine.add_box(
        Vec3::new(0.0, 0.0, -60.0),
        Vec3::new(2000.0, 2000.0, 60.0),
        0.0,
    );
    let body = engine.add_body(Vec3::new(0.0, 0.0, 100.0), Vec3::ONE, 1.0);
    let ball = engine.add_sphere(Vec3::ZERO, 5.0, 25.0);
    engine.set_kinematic(body, true);

    // add_box is collider-only in the built-in world; the two bodies count.
    assert_eq!(engine.body_count(), 2);
    assert_eq!(engine.collider_count(), 3);
    assert_eq!(engine.body_count(), engine.physics.body_count());
    assert_eq!(engine.collider_count(), engine.physics.collider_count());

    let p0 = engine.body_position(ball).expect("builtin position");
    engine.simulate(1.0 / 60.0);
    let p1 = engine.body_position(ball).expect("builtin position");
    // Gravity is -981 ups/s²: one 1/60 s step drops ≈0.27 ups.
    assert!(
        p1.z < p0.z - 0.1,
        "the built-in path did not step the body: {} -> {}",
        p0.z,
        p1.z
    );
    assert!(
        engine
            .log
            .snapshot()
            .iter()
            .all(|e| !e.message.contains("cannot answer")),
        "the built-in path logged a degrade warning"
    );
}

// ---- AudioBackend ----------------------------------------------------------

/// A backend that delegates to [`NullAudio`] and records play/stop_all.
struct RecordingAudio {
    inner: NullAudio,
    played: Arc<Mutex<Vec<PlayRequest>>>,
    stopped: Arc<AtomicUsize>,
}

impl AudioBackend for RecordingAudio {
    fn name(&self) -> &'static str {
        "recording"
    }
    fn enabled(&self) -> bool {
        self.inner.enabled()
    }
    fn volume(&self) -> f32 {
        self.inner.volume()
    }
    fn set_volume(&mut self, volume: f32) {
        self.inner.set_volume(volume)
    }
    fn set_listener(&mut self, position: Vec3, right: Vec3, forward: Vec3) {
        self.inner.set_listener(position, right, forward)
    }
    fn play(&mut self, request: PlayRequest) {
        self.played.lock().unwrap().push(request);
        self.inner.play(request)
    }
    fn set_loop(&mut self, id: Sfx, on: bool, gain: f32) {
        self.inner.set_loop(id, on, gain)
    }
    fn reap(&mut self) {
        self.inner.reap()
    }
    fn stop_all(&mut self) {
        self.stopped.fetch_add(1, Ordering::SeqCst);
        self.inner.stop_all()
    }
    fn render_block(&mut self, out: &mut [f32]) {
        self.inner.render_block(out)
    }
    fn samples_played(&self) -> u64 {
        self.inner.samples_played()
    }
    fn voice_count(&self) -> usize {
        self.inner.voice_count()
    }
}

/// With a backend set, `play_sfx`/`mute` route to it.
#[test]
fn audio_backend_dispatches_when_set() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    let played = Arc::new(Mutex::new(Vec::new()));
    let stopped = Arc::new(AtomicUsize::new(0));
    engine.set_audio_backend(Some(Box::new(RecordingAudio {
        inner: NullAudio::new(),
        played: Arc::clone(&played),
        stopped: Arc::clone(&stopped),
    })));

    engine.play_sfx(Sfx::Blaster, Vec3::new(1.0, 2.0, 3.0), 0.9, 1.1);
    engine.mute();

    assert_eq!(
        *played.lock().unwrap(),
        vec![PlayRequest {
            id: Sfx::Blaster,
            position: Vec3::new(1.0, 2.0, 3.0),
            gain: 0.9,
            rate: 1.1,
        }],
        "the backend did not receive the play request"
    );
    assert_eq!(
        stopped.load(Ordering::SeqCst),
        1,
        "mute did not reach the backend"
    );
}

/// No backend set ⇒ the built-in path unchanged: an offscreen engine opens no
/// mixer (AU1) and play/mute are silent no-ops; a windowed engine's mixer
/// (modelled here by the device-free `Mixer::offline`) takes the calls.
#[test]
fn audio_unset_unchanged_and_silent_offscreen() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    // Offscreen engines get NullAudio.
    assert_eq!(
        engine.audio.name(),
        "null",
        "offscreen engine opened a mixer"
    );
    engine.play_sfx(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
    engine.mute();
    assert_eq!(engine.audio.name(), "null", "play/mute created a mixer");

    // The built-in mixer arm: an offline mixer (no device) receives the calls.
    let mut windowed_like = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    windowed_like.audio = Box::new(Mixer::offline(Vec::new(), 48_000));
    windowed_like.play_sfx(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
    assert_eq!(
        windowed_like.audio.voice_count(),
        1,
        "the built-in mixer did not take the play call"
    );
    windowed_like.mute();
    assert_eq!(
        windowed_like.audio.voice_count(),
        0,
        "the built-in mixer did not take the mute call"
    );
}
