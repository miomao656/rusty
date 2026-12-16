//! GPU compute particles, with a CPU mirror of the same simulation.
//!
//! [`ParticleSim`] is the reference implementation and [`GpuSim`] runs the
//! same scheme on the GPU: gravity, then drag, then position, over a ring
//! buffer of `max_particles` slots, with emission and kill in-shader and the
//! xorshift32 stream, the ring cursor and the emission accumulator owned by
//! the shader. A GPU run and a CPU run from the same seed agree slot for
//! slot — the equivalence tests in `tests/coverage_compute.rs` hold the two
//! paths to 1e-3 per component — so the CPU reference stays the oracle the
//! GPU path is measured against.
//!
//! `GpuSim` also owns the draw path: [`GpuSim::expand_quads`] runs
//! `shaders/particles_draw.wgsl`, expanding every slot into a
//! camera-facing `Vertex` quad in a buffer the renderer draws as an
//! ordinary mesh ([`crate::render::renderer::Renderer::add_gpu_mesh`]) —
//! one quad per slot in fixed slot order, dead slots degenerate
//! (zero-area, no pixels), size and colour (rgb + alpha) ramped over
//! the life exactly like the CPU reference. The quads are world-space,
//! so the app draws them with an identity model and a material of its
//! choice (blending comes from the material — there is no additive
//! pipeline here; [`ParticleSettings::additive`] is recorded settings
//! the CPU demo path reads, not a draw switch). The smooth
//! per-particle colour over life replaces the demo's three age
//! buckets; under an opaque material the alpha ramp only cuts out
//! near alpha 0 (`scene.wgsl`), under a blended material it fades.
//! The readback seam
//! ([`GpuSim::positions`] / [`GpuSim::velocities`] / [`GpuSim::alive`])
//! is unchanged: expansion never modifies particle state, and may be
//! called any number of times between steps.

use crate::engine::Capabilities;
use crate::math::{Vec3, lerp};
use crate::render::backend::Camera;
use crate::render::compute;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Every knob the particle system exposes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleSettings {
    /// Size of the ring buffer; emission past this recycles the oldest slot.
    pub max_particles: u32,
    /// Particles emitted per second once an emitter is armed.
    pub emit_rate: f32,
    /// Seconds a particle lives.
    pub lifetime: f32,
    /// Speed along the emission direction, in world units per second.
    pub speed: f32,
    /// Cone half-angle spread, as a fraction of the emission direction.
    pub spread: f32,
    /// Acceleration applied every step, in world units per second squared.
    pub gravity: Vec3,
    /// Velocity damping per second; 0 is a vacuum.
    pub drag: f32,
    /// Point size at birth.
    pub size_start: f32,
    /// Point size at death.
    pub size_end: f32,
    /// Colour at birth, RGBA.
    pub color_start: [f32; 4],
    /// Colour at death, RGBA.
    pub color_end: [f32; 4],
    /// Additive blending instead of alpha blending.
    pub additive: bool,
}

impl Default for ParticleSettings {
    fn default() -> ParticleSettings {
        ParticleSettings {
            max_particles: 4096,
            emit_rate: 60.0,
            lifetime: 2.0,
            speed: 200.0,
            spread: 0.25,
            gravity: Vec3::new(0.0, 0.0, -800.0),
            drag: 0.5,
            size_start: 8.0,
            size_end: 0.0,
            color_start: [1.0, 1.0, 1.0, 1.0],
            color_end: [1.0, 0.4, 0.1, 0.0],
            additive: true,
        }
    }
}

/// One simulated particle, the CPU mirror of the compute shader.
/// A particle is dead when `life` reaches zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuParticle {
    pub pos: Vec3,
    pub vel: Vec3,
    pub life: f32,
    pub max_life: f32,
    pub size: f32,
}

impl CpuParticle {
    /// A recycled slot: dead, and therefore invisible.
    fn dead() -> CpuParticle {
        CpuParticle {
            pos: Vec3::ZERO,
            vel: Vec3::ZERO,
            life: 0.0,
            max_life: 0.0,
            size: 0.0,
        }
    }

    /// True while the particle is still alive.
    pub fn alive(&self) -> bool {
        self.life > 0.0
    }
}

/// A particle system: a ring buffer of slots plus the emission state.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleSim {
    pub particles: Vec<CpuParticle>,
    /// Next ring-buffer slot to write.
    pub cursor: usize,
    pub settings: ParticleSettings,
    /// Fractional particles owed by the emission rate.
    pub emit_accum: f32,
    /// The pose of the last [`ParticleSim::emit`] call, which is what the
    /// continuous emission reuses.
    emitter_origin: Vec3,
    emitter_direction: Vec3,
    /// Emission only starts once the game has emitted at least once, so a
    /// system that is never used stays empty.
    armed: bool,
    /// Xorshift state, so a run is reproducible.
    rng: u32,
}

impl ParticleSim {
    pub fn new(settings: ParticleSettings) -> ParticleSim {
        let max = settings.max_particles.max(1) as usize;
        ParticleSim {
            particles: vec![CpuParticle::dead(); max],
            cursor: 0,
            settings,
            emit_accum: 0.0,
            emitter_origin: Vec3::ZERO,
            emitter_direction: Vec3::X,
            armed: false,
            rng: GPU_PARTICLE_RNG_SEED,
        }
    }

    /// Emit `count` particles from `origin` with `direction`.
    ///
    /// This also arms the continuous emission used by [`ParticleSim::step`]:
    /// afterwards the system keeps emitting `settings.emit_rate` particles per
    /// second from this pose.
    pub fn emit(&mut self, origin: Vec3, direction: Vec3, count: u32) {
        self.emitter_origin = origin;
        self.emitter_direction = direction;
        self.armed = true;
        for _ in 0..count {
            self.spawn_one();
        }
    }

    /// Put one particle into the next ring-buffer slot.
    fn spawn_one(&mut self) {
        let settings = self.settings;
        let slot = self.cursor % self.particles.len();
        let dir = if self.emitter_direction.length_sq() > 1e-8 {
            self.emitter_direction.normalized()
        } else {
            Vec3::X
        };
        // A random point in the unit cube, scaled by the spread, gives a cone
        // around the emission direction without a trigonometric basis.
        let jitter = Vec3::new(
            self.next_random() - 0.5,
            self.next_random() - 0.5,
            self.next_random() - 0.5,
        ) * 2.0
            * settings.spread;
        let velocity = (dir + jitter).normalized() * settings.speed;
        let lifetime = if settings.lifetime > 0.0 {
            settings.lifetime
        } else {
            0.0
        };
        self.particles[slot] = CpuParticle {
            pos: self.emitter_origin,
            vel: velocity,
            life: lifetime,
            max_life: lifetime,
            size: settings.size_start,
        };
        self.cursor = (slot + 1) % self.particles.len();
    }

    /// xorshift32, mapped into `0..1`.
    fn next_random(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Advance the simulation by `dt`.
    ///
    /// Every live particle integrates gravity, then drag, then position, and
    /// ramps its size from `size_start` to `size_end` over its lifetime. Once
    /// an emitter has been armed, `emit_rate * dt` more particles are spawned
    /// from the last emission pose.
    pub fn step(&mut self, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let settings = self.settings;
        // Drag is exponential so a large dt cannot flip the sign of the velocity.
        let damping = if settings.drag > 0.0 {
            (-settings.drag * dt).exp()
        } else {
            1.0
        };

        for particle in self.particles.iter_mut() {
            if !particle.alive() {
                continue;
            }
            particle.life -= dt;
            if particle.life <= 0.0 {
                *particle = CpuParticle::dead();
                continue;
            }
            particle.vel = (particle.vel + settings.gravity * dt) * damping;
            particle.pos += particle.vel * dt;
            let age = 1.0 - particle.life / particle.max_life.max(1e-6);
            particle.size = lerp(settings.size_start, settings.size_end, age.clamp(0.0, 1.0));
        }

        if self.armed && settings.emit_rate > 0.0 {
            self.emit_accum += settings.emit_rate * dt;
            while self.emit_accum >= 1.0 {
                self.emit_accum -= 1.0;
                self.spawn_one();
            }
        }
    }

    /// How many particles are still alive.
    pub fn alive(&self) -> usize {
        self.particles.iter().filter(|p| p.alive()).count()
    }

    /// True when nothing is alive.
    pub fn is_empty(&self) -> bool {
        self.alive() == 0
    }
}

/// The xorshift32 seed the GPU sim starts from — the CPU reference's seed,
/// so both paths draw the same random sequence. Asserted against
/// [`ParticleSim`] by the unit tests below. This is the low 32 bits of the
/// engine's original xorshift64 seed (`0x2545_F491_4F6C_DD1D`): PRNG-32
/// narrowed the emission state to 32 bits so `shaders/particles.wgsl` needs
/// no `SHADER_INT64` (Adreno Vulkan lacks it), keeping the seed's provenance
/// visible in its value.
const GPU_PARTICLE_RNG_SEED: u32 = 0x2545_F491;

/// The per-step parameter block, mirrored by `ParticleUniform` in
/// `shaders/particles.wgsl`: six `vec4`s, 96 bytes, no implicit padding
/// (asserted by `uniform_layouts_match_the_wgsl_blocks`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParticleUniform {
    emitter_origin: [f32; 4],
    emitter_direction: [f32; 4],
    /// xyz gravity, w drag.
    gravity: [f32; 4],
    /// dt, emit rate, lifetime, spread.
    timing: [f32; 4],
    /// speed, size start, size end, pad.
    motion: [f32; 4],
    /// max particles, armed, burst, pad.
    counts: [u32; 4],
}

/// The emission bookkeeping the shader owns: the ring cursor, the fractional
/// emission debt and the xorshift32 stream state. Mirrored by
/// `EmissionState` in the shader (16 bytes, `rng` at offset 8, the trailing
/// `pad` keeping the size 16 like the Rust mirror).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmissionState {
    cursor: u32,
    emit_accum: f32,
    rng: u32,
    pad: u32,
}

/// The per-expansion parameter block, mirrored by `DrawParams` in
/// `shaders/particles_draw.wgsl`: six `vec4`s, 96 bytes, no implicit
/// padding (asserted by `particle_draw_uniform_is_six_vec4s`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParticleDrawUniform {
    eye: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    color_start: [f32; 4],
    color_end: [f32; 4],
    /// size start, size end, max particles (as f32), pad.
    sizes: [f32; 4],
}

/// The GPU particle simulation: [`ParticleSim`]'s scheme executed by
/// `shaders/particles.wgsl` over one storage buffer.
///
/// Layout: two `vec4`s per slot — `pos_life` (xyz position, w remaining
/// life) and `vel_max_life` (xyz velocity, w max life). A slot with life
/// `<= 0` is dead and reads back as all zeros, exactly like
/// [`CpuParticle::dead`]; the size ramp is derived from life/max life at
/// draw time by the expansion pass (`shaders/particles_draw.wgsl`), so
/// no size field is stored. Emission and kill happen in-shader; the CPU
/// never compacts. The draw side is one `Vertex` quad per slot in the
/// `quads` buffer (60 B × 4 × `max_particles`, fixed slot order):
/// register it once with
/// [`crate::render::renderer::Renderer::add_gpu_mesh`] and rewrite it
/// per frame with [`GpuSim::expand_quads`] — the buffer handle never
/// changes, so no re-registration is needed.
///
/// One step runs two compute passes in the CPU's order — `integrate` (one
/// invocation per slot) then `emit` (the burst or the armed continuous
/// emission) — so the two paths agree slot for slot. Construct via
/// [`GpuSim::new`]; the shader uses no 64-bit integers, so every
/// compute-capable device can run it.
pub struct GpuSim {
    device: wgpu::Device,
    queue: wgpu::Queue,
    max_particles: u32,
    workgroup: u32,
    /// The settings the sim was built with; the draw uniforms source
    /// their size/colour ramps from here.
    settings: ParticleSettings,
    particles: wgpu::Buffer,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    integrate: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
    /// Expanded billboard quads in `Vertex` layout (60 B × 4 per slot).
    quads: wgpu::Buffer,
    draw_uniform: wgpu::Buffer,
    expand_bind_group: wgpu::BindGroup,
    expand: wgpu::ComputePipeline,
    /// The parameter block staged for the next `queue.write_buffer`.
    params: ParticleUniform,
    /// Last readback snapshot; `None` once the sim has advanced.
    cache: Option<Vec<u8>>,
}

impl GpuSim {
    /// Build the simulation: buffers, bind group and the two pipelines.
    /// `caps` supplies the adapter workgroup maximum that
    /// [`compute::compute_workgroup_size`] clamps the shader's
    /// `@workgroup_size` with.
    ///
    /// The shader uses no 64-bit integers (PRNG-32 narrowed the emission
    /// RNG to xorshift32), so every compute-capable device can build the
    /// pipelines; callers that want a CPU fallback gate on
    /// `Feature::GpuParticles` / `Capabilities::compute` (the demo does).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        caps: &Capabilities,
        settings: ParticleSettings,
    ) -> GpuSim {
        let max_particles = settings.max_particles.max(1);
        let workgroup = compute::compute_workgroup_size(caps.max_compute_workgroup_size);
        let particles =
            compute::storage_buffer(device, u64::from(max_particles) * 32, "particle state");
        let state = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("emission state"),
            contents: bytemuck::bytes_of(&EmissionState {
                cursor: 0,
                emit_accum: 0.0,
                rng: GPU_PARTICLE_RNG_SEED,
                pad: 0,
            }),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let uniform = compute::uniform_buffer(device, 96, "particle params");
        let mut params = ParticleUniform::zeroed();
        params.counts[0] = max_particles;
        // Static settings from the config; dt and burst are written per call.
        params.gravity = [
            settings.gravity.x,
            settings.gravity.y,
            settings.gravity.z,
            settings.drag,
        ];
        params.timing = [0.0, settings.emit_rate, settings.lifetime, settings.spread];
        params.motion = [settings.speed, settings.size_start, settings.size_end, 0.0];
        queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));

        let storage_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1),
                storage_entry(2),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particle pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: state.as_entire_binding(),
                },
            ],
        });
        // The workgroup edge is baked into the source: `@workgroup_size` is
        // fixed at compile time and the adapter may cap it below 64.
        let source = include_str!("shaders/particles.wgsl")
            .replace("@WORKGROUP_SIZE@", &workgroup.to_string());
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particle compute"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(source)),
        });
        let pipeline = |label: &'static str, entry: &'static str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let integrate = pipeline("particle integrate", "integrate");
        let emit = pipeline("particle emit", "emit");
        // The draw-expansion pass (`shaders/particles_draw.wgsl`): one
        // invocation per slot writes the slot's camera-facing quad into
        // `quads` in `Vertex` layout (60 B × 4 per slot). The buffer is
        // `VERTEX | STORAGE | COPY_SRC`: the renderer binds it as a
        // vertex buffer, the pass writes it as storage, tests read it
        // back. The size never changes, so `quad_buffer()`'s handle is
        // stable for the sim's lifetime.
        let quads = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particle quads"),
            size: u64::from(max_particles) * 4 * 60,
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let draw_uniform = compute::uniform_buffer(device, 96, "particle draw params");
        // Written once here (camera lanes zeroed; `expand_quads` rewrites
        // the block per call) so the buffer never holds indeterminate
        // bytes before its first dispatch.
        let mut draw_params = ParticleDrawUniform::zeroed();
        draw_params.color_start = settings.color_start;
        draw_params.color_end = settings.color_end;
        draw_params.sizes = [
            settings.size_start,
            settings.size_end,
            max_particles as f32,
            0.0,
        ];
        queue.write_buffer(&draw_uniform, 0, bytemuck::bytes_of(&draw_params));
        let draw_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle draw layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                draw_entry(1, true),
                draw_entry(2, false),
            ],
        });
        let draw_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particle draw pipeline layout"),
            bind_group_layouts: &[Some(&draw_layout)],
            immediate_size: 0,
        });
        let expand_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle draw bind group"),
            layout: &draw_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: draw_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: quads.as_entire_binding(),
                },
            ],
        });
        let draw_source = include_str!("shaders/particles_draw.wgsl")
            .replace("@WORKGROUP_SIZE@", &workgroup.to_string());
        let draw_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particle quad expansion"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(draw_source)),
        });
        let expand = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("particle quad expansion"),
            layout: Some(&draw_pipeline_layout),
            module: &draw_module,
            entry_point: Some("expand"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        GpuSim {
            device: device.clone(),
            queue: queue.clone(),
            max_particles,
            workgroup,
            settings,
            particles,
            uniform,
            bind_group,
            integrate,
            emit,
            quads,
            draw_uniform,
            expand_bind_group,
            expand,
            params,
            cache: None,
        }
    }

    /// Emit `count` particles from `origin` along `direction`, arming the
    /// continuous emission the way [`ParticleSim::emit`] arms it. The spawn
    /// runs on the GPU (burst mode), so the RNG stream and the ring cursor
    /// stay shader-owned. A zero count arms without spawning, like the CPU.
    pub fn emit(&mut self, origin: Vec3, direction: Vec3, count: u32) {
        self.params.emitter_origin = [origin.x, origin.y, origin.z, 0.0];
        self.params.emitter_direction = [direction.x, direction.y, direction.z, 0.0];
        self.params.counts[1] = 1;
        self.params.counts[2] = count;
        if count > 0 {
            self.write_params();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("particles emit"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("emit burst"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.emit);
                pass.set_bind_group(0, &self.bind_group, &[]);
                compute::dispatch_workgroups(&mut pass, 1, 1);
            }
            self.queue.submit([encoder.finish()]);
        }
        self.cache = None;
    }

    /// Encode one simulation step into `encoder` — integrate every slot,
    /// then emit, the CPU reference's order — without creating an encoder
    /// or submitting. `dt <= 0` encodes nothing, mirroring
    /// [`ParticleSim::step`]. A caller driving several sims per frame can
    /// encode each one's step (and [`GpuSim::encode_expand_quads`]) into one
    /// command buffer and submit once, instead of one submit per call.
    pub fn encode_step(&mut self, encoder: &mut wgpu::CommandEncoder, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        self.params.timing[0] = dt;
        self.params.counts[2] = 0;
        self.write_params();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("integrate"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.integrate);
            pass.set_bind_group(0, &self.bind_group, &[]);
            compute::dispatch_workgroups(&mut pass, self.max_particles, self.workgroup);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("emit"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.emit);
            pass.set_bind_group(0, &self.bind_group, &[]);
            compute::dispatch_workgroups(&mut pass, 1, 1);
        }
        self.cache = None;
    }

    /// Advance one step: integrate every slot, then emit — the CPU
    /// reference's order. `dt <= 0` is a no-op, mirroring
    /// [`ParticleSim::step`]. One submit through this convenience wrapper;
    /// use [`GpuSim::encode_step`] to batch several sims into one encoder.
    pub fn step(&mut self, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("particles step"),
            });
        self.encode_step(&mut encoder, dt);
        self.queue.submit([encoder.finish()]);
    }

    /// Encode every sim's step (when `dt > 0`) and quad expansion into ONE
    /// command buffer and submit it once — the per-frame batch for a caller
    /// with several GPU particle systems (the demo's ember columns), so the
    /// frame costs one submit instead of one per sim per step/expand. Each
    /// sim's work is the same as `encode_step` + `encode_expand_quads`; the
    /// submit order keeps every sim's step ahead of its own expansion. An
    /// empty slice is a no-op.
    pub fn submit_batch(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt: f32,
        camera: &Camera,
        sims: &mut [GpuSim],
    ) {
        if sims.is_empty() {
            return;
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu particle batch"),
        });
        for sim in sims.iter_mut() {
            if dt > 0.0 {
                sim.encode_step(&mut encoder, dt);
            }
            sim.encode_expand_quads(&mut encoder, camera);
        }
        queue.submit([encoder.finish()]);
    }

    /// Positions of every slot, dead slots included (they read back zero).
    pub fn positions(&mut self) -> Vec<Vec3> {
        let floats = self.slot_floats();
        (0..self.max_particles as usize)
            .map(|i| Vec3::new(floats[i * 8], floats[i * 8 + 1], floats[i * 8 + 2]))
            .collect()
    }

    /// Velocities of every slot, dead slots included (they read back zero).
    pub fn velocities(&mut self) -> Vec<Vec3> {
        let floats = self.slot_floats();
        (0..self.max_particles as usize)
            .map(|i| Vec3::new(floats[i * 8 + 4], floats[i * 8 + 5], floats[i * 8 + 6]))
            .collect()
    }

    /// How many slots are alive — the GPU readback's answer to
    /// [`ParticleSim::alive`].
    pub fn alive(&mut self) -> usize {
        let floats = self.slot_floats();
        (0..self.max_particles as usize)
            .filter(|i| floats[i * 8 + 3] > 0.0)
            .count()
    }

    /// Expand the current particle state into camera-facing quads:
    /// rewrites the draw uniforms (the camera's eye/right/up plus this
    /// sim's size/colour ramps from [`ParticleSettings`]) and runs the
    /// expansion compute pass (`shaders/particles_draw.wgsl`) in its own
    /// encoder/submit, like `GpuSkin::skin`. One invocation per slot:
    /// a live slot becomes a billboard quad in `Vertex` order (the
    /// demo's corner/uv order, normal toward the eye, tangent = right,
    /// colour mixed over the life incl. alpha); a dead slot becomes
    /// four degenerate vertices at its stored position — finite,
    /// zero-area, no pixels, never stale data.
    ///
    /// Expansion never modifies particle state (the readback cache
    /// stays valid), so it may be called any number of times between
    /// steps — e.g. twice with two cameras. It must be called after
    /// emitting/stepping and before drawing for the frame to show the
    /// current state. Register [`GpuSim::quad_buffer`] once with
    /// `Renderer::add_gpu_mesh` (+ [`GpuSim::quad_indices`]); later
    /// expansions are picked up by the next frame with no renderer
    /// call. The quad buffer carries `COPY_SRC`, so a test (or a
    /// diagnostic) can also read the expanded vertices back with
    /// `compute::readback` and compare them against a CPU expansion —
    /// `tests/coverage_gpu_particles_draw.rs` does exactly that.
    pub fn encode_expand_quads(&mut self, encoder: &mut wgpu::CommandEncoder, camera: &Camera) {
        let right = camera.right();
        let up = camera.up();
        let draw = ParticleDrawUniform {
            eye: [camera.eye.x, camera.eye.y, camera.eye.z, 0.0],
            right: [right.x, right.y, right.z, 0.0],
            up: [up.x, up.y, up.z, 0.0],
            color_start: self.settings.color_start,
            color_end: self.settings.color_end,
            sizes: [
                self.settings.size_start,
                self.settings.size_end,
                self.max_particles as f32,
                0.0,
            ],
        };
        self.queue
            .write_buffer(&self.draw_uniform, 0, bytemuck::bytes_of(&draw));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("expand quads"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.expand);
            pass.set_bind_group(0, &self.expand_bind_group, &[]);
            compute::dispatch_workgroups(&mut pass, self.max_particles, self.workgroup);
        }
    }

    /// Expand the current particle state into camera-facing quads — the
    /// one-shot wrapper around [`GpuSim::encode_expand_quads`] with its own
    /// encoder and submit. A caller with several sims can encode all of
    /// them into one command buffer and submit once.
    pub fn expand_quads(&mut self, camera: &Camera) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("particles expand"),
            });
        self.encode_expand_quads(&mut encoder, camera);
        self.queue.submit([encoder.finish()]);
    }

    /// The expanded-quad vertex buffer, ready to draw: `Vertex`-layout
    /// billboards (60 B × 4 per slot, fixed slot order) with
    /// `VERTEX | STORAGE | COPY_SRC` usage. Run
    /// [`GpuSim::expand_quads`] first so the buffer holds the current
    /// state; `Renderer::add_gpu_mesh` clones this handle into a mesh.
    pub fn quad_buffer(&self) -> &wgpu::Buffer {
        &self.quads
    }

    /// The slot count the sim (and its quad buffer) was built for: one
    /// quad per slot, so `quad_indices()` has `6 × max_particles()`
    /// entries and the quad buffer is `240 × max_particles()` bytes.
    pub fn max_particles(&self) -> u32 {
        self.max_particles
    }

    /// The static index list for the quad buffer: per slot `base =
    /// slot * 4`, the two triangles `[base, base+1, base+2, base,
    /// base+2, base+3]` over the expansion's corners c0..c3. Dead
    /// slots' degenerate quads are indexed too — zero-area triangles
    /// rasterize to nothing, so the list never changes as particles
    /// live and die.
    pub fn quad_indices(&self) -> Vec<u32> {
        let mut indices = Vec::with_capacity(self.max_particles as usize * 6);
        for slot in 0..self.max_particles {
            let base = slot * 4;
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        indices
    }

    fn write_params(&self) {
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.params));
    }

    /// The particle buffer as `f32`s, read back on demand and cached until
    /// the sim advances: eight floats per slot (`pos_life`, `vel_max_life`).
    fn slot_floats(&mut self) -> Vec<f32> {
        if self.cache.is_none() {
            self.cache = Some(compute::readback(
                &self.device,
                &self.queue,
                &self.particles,
                u64::from(self.max_particles) * 32,
            ));
        }
        let cache = self.cache.as_ref().expect("readback cache");
        bytemuck::cast_slice::<u8, f32>(cache).to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particle_settings_defaults_are_sane() {
        let s = ParticleSettings::default();
        assert!(s.max_particles > 0);
        assert!(s.emit_rate > 0.0);
        assert!(s.lifetime > 0.0);
        assert!(s.speed > 0.0);
        assert!(s.gravity.z < 0.0, "gravity pulls down in a Z-up world");
        assert!(s.size_start > s.size_end);
        assert!(s.additive);
    }

    #[test]
    fn emitting_fills_the_ring_buffer() {
        let mut sim = ParticleSim::new(ParticleSettings {
            max_particles: 8,
            emit_rate: 0.0,
            ..ParticleSettings::default()
        });
        assert!(sim.is_empty());
        sim.emit(Vec3::ZERO, Vec3::X, 5);
        assert_eq!(sim.alive(), 5);
        assert!(!sim.is_empty());
        // The cursor wraps instead of growing the buffer.
        sim.emit(Vec3::ZERO, Vec3::X, 6);
        assert_eq!(sim.particles.len(), 8);
        assert_eq!(sim.alive(), 8);
        assert_eq!(sim.cursor, 3);
        // A fresh particle starts at the emitter with the start size.
        let p = sim.particles[2];
        assert_eq!(p.pos, Vec3::ZERO);
        assert_eq!(p.size, ParticleSettings::default().size_start);
    }

    #[test]
    fn particles_die_after_their_lifetime() {
        let mut sim = ParticleSim::new(ParticleSettings {
            max_particles: 128,
            emit_rate: 0.0,
            lifetime: 0.5,
            drag: 0.0,
            ..ParticleSettings::default()
        });
        sim.emit(Vec3::ZERO, Vec3::X, 100);
        assert_eq!(sim.alive(), 100);
        // 60 steps of 1/60 s is one second, well past the 0.5 s lifetime.
        for _ in 0..60 {
            sim.step(1.0 / 60.0);
        }
        assert_eq!(sim.alive(), 0, "every particle expired");
        assert!(sim.is_empty());
        // A step before the lifetime is up keeps them alive.
        let mut sim = ParticleSim::new(ParticleSettings {
            lifetime: 2.0,
            emit_rate: 0.0,
            ..ParticleSettings::default()
        });
        sim.emit(Vec3::ZERO, Vec3::X, 10);
        for _ in 0..60 {
            sim.step(1.0 / 60.0);
        }
        assert_eq!(sim.alive(), 10);
    }

    #[test]
    fn gravity_pulls_the_velocity_down() {
        let settings = ParticleSettings {
            emit_rate: 0.0,
            drag: 0.0,
            spread: 0.0,
            gravity: Vec3::new(0.0, 0.0, -800.0),
            speed: 100.0,
            ..ParticleSettings::default()
        };
        let mut sim = ParticleSim::new(settings);
        sim.emit(Vec3::ZERO, Vec3::X, 1);
        let start = sim.particles[0].vel.z;
        assert!(
            start.abs() < 1e-4,
            "a horizontal emission starts flat: {start}"
        );
        for _ in 0..10 {
            sim.step(1.0 / 60.0);
        }
        let end = sim.particles[0].vel.z;
        assert!(end < start, "gravity pulled z down: {start} -> {end}");
        assert!((end - (-800.0 * 10.0 / 60.0)).abs() < 1e-2, "z = {end}");
        // The particle also fell.
        assert!(sim.particles[0].pos.z < 0.0);
    }

    #[test]
    fn drag_reduces_the_speed() {
        let mut without = ParticleSim::new(ParticleSettings {
            emit_rate: 0.0,
            drag: 0.0,
            gravity: Vec3::ZERO,
            speed: 100.0,
            ..ParticleSettings::default()
        });
        let mut with = ParticleSim::new(ParticleSettings {
            emit_rate: 0.0,
            drag: 2.0,
            gravity: Vec3::ZERO,
            speed: 100.0,
            ..ParticleSettings::default()
        });
        without.emit(Vec3::ZERO, Vec3::X, 1);
        with.emit(Vec3::ZERO, Vec3::X, 1);
        for _ in 0..30 {
            without.step(1.0 / 60.0);
            with.step(1.0 / 60.0);
        }
        let free = without.particles[0].vel.length();
        let dragged = with.particles[0].vel.length();
        assert!(dragged < free, "drag {dragged} vs free {free}");
        assert!(
            (free - 100.0).abs() < 1e-2,
            "no gravity or drag keeps the speed: {free}"
        );
        // Drag never reverses or explodes the velocity.
        assert!(dragged.is_finite() && dragged >= 0.0);
    }

    #[test]
    fn size_interpolates_over_the_lifetime() {
        let settings = ParticleSettings {
            emit_rate: 0.0,
            drag: 0.0,
            gravity: Vec3::ZERO,
            lifetime: 1.0,
            size_start: 10.0,
            size_end: 2.0,
            ..ParticleSettings::default()
        };
        let mut sim = ParticleSim::new(settings);
        sim.emit(Vec3::ZERO, Vec3::X, 1);
        assert_eq!(sim.particles[0].size, 10.0);
        // Halfway through the life the size is halfway between.
        for _ in 0..30 {
            sim.step(1.0 / 60.0);
        }
        let mid = sim.particles[0].size;
        assert!((mid - 6.0).abs() < 0.2, "mid size {mid}");
        // Just before death it is at the end size.
        for _ in 0..29 {
            sim.step(1.0 / 60.0);
        }
        let end = sim.particles[0].size;
        assert!((end - 2.0).abs() < 0.2, "end size {end}");
        // And then it is gone. The lifetime is reached a frame or two later
        // because 1/60 does not divide 1.0 exactly.
        for _ in 0..3 {
            sim.step(1.0 / 60.0);
        }
        assert_eq!(sim.alive(), 0);
    }

    #[test]
    fn the_emitter_keeps_emitting_after_being_armed() {
        let mut sim = ParticleSim::new(ParticleSettings {
            max_particles: 64,
            emit_rate: 60.0,
            lifetime: 10.0,
            drag: 0.0,
            ..ParticleSettings::default()
        });
        // Nothing is emitted before the game has emitted once.
        for _ in 0..60 {
            sim.step(1.0 / 60.0);
        }
        assert_eq!(sim.alive(), 0, "an unarmed system stays empty");

        sim.emit(Vec3::new(1.0, 2.0, 3.0), Vec3::X, 1);
        // Every particle starts at the armed pose.
        assert!(
            sim.particles
                .iter()
                .all(|p| !p.alive() || p.pos == Vec3::new(1.0, 2.0, 3.0))
        );
        for _ in 0..60 {
            sim.step(1.0 / 60.0);
        }
        // 60 steps at 60 per second adds 60 particles on top of the first.
        assert!(sim.alive() > 50, "alive {}", sim.alive());
        assert!(sim.emit_accum < 1.0);
        // The continuous emission reuses the armed pose, so the newest slot is
        // still emitted from it even though gravity has since moved the rest.
        let newest = (sim.cursor + sim.particles.len() - 1) % sim.particles.len();
        assert_eq!(sim.particles[newest].pos, Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn a_zero_step_changes_nothing() {
        let mut sim = ParticleSim::new(ParticleSettings {
            emit_rate: 0.0,
            ..ParticleSettings::default()
        });
        sim.emit(Vec3::ZERO, Vec3::X, 4);
        let before = sim.particles.clone();
        sim.step(0.0);
        assert_eq!(sim.particles, before);
    }

    #[test]
    fn uniform_layouts_match_the_wgsl_blocks() {
        // The WGSL mirrors are six vec4s (96 B) and cursor + emit_accum +
        // rng + pad (16 B, rng at offset 8; the pad keeps the size 16 now
        // that rng is a u32). A silent padding change would fail at draw
        // time, so the sizes are asserted here — the same discipline as the
        // renderer's uniform-size tests.
        assert_eq!(std::mem::size_of::<ParticleUniform>(), 96);
        assert_eq!(std::mem::size_of::<EmissionState>(), 16);
        assert_eq!(std::mem::offset_of!(EmissionState, rng), 8);
        assert_eq!(std::mem::offset_of!(EmissionState, pad), 12);
    }

    #[test]
    fn particle_draw_uniform_is_six_vec4s() {
        // The WGSL mirror is six vec4s (96 B: eye, right, up,
        // color_start, color_end, sizes) with no implicit padding —
        // the same discipline as `ParticleUniform` above.
        assert_eq!(std::mem::size_of::<ParticleDrawUniform>(), 96);
    }

    #[test]
    fn the_gpu_sim_seeds_the_cpu_reference_rng() {
        // Both paths must draw the same xorshift32 sequence; a refactor that
        // moves the CPU seed must move the GPU one with it.
        let cpu = ParticleSim::new(ParticleSettings::default());
        assert_eq!(GPU_PARTICLE_RNG_SEED, cpu.rng);
    }

    /// xorshift32's golden values, pinned against the algorithm the shader
    /// mirrors (`x ^= x << 13; x ^= x >> 17; x ^= x << 5`, output
    /// `(x >> 8) / 2^24`): a step change — wrong shifts, wrong output shift
    /// or a swapped seed — fails here before any GPU run. The seed is the
    /// low 32 bits of the engine's original xorshift64 seed, kept so the
    /// provenance stays visible in the value.
    #[test]
    fn the_xorshift32_stream_matches_its_golden_values() {
        let mut sim = ParticleSim::new(ParticleSettings::default());
        assert_eq!(sim.rng, 0x2545_F491);
        // Step 1: seed 0x2545_F491 → 0xE124_B63A (computed by hand from the
        // three xor-shift steps).
        let first = sim.next_random();
        assert_eq!(sim.rng, 0xE124_B63A);
        assert_eq!(first, (0xE124_B63Au32 >> 8) as f32 / (1u32 << 24) as f32);
        // The mapping stays a 24-bit fraction in [0, 1).
        assert!((0.0..1.0).contains(&first));
        // Step 2: 0xE124_B63A → 0x8B9A_74AB.
        let second = sim.next_random();
        assert_eq!(sim.rng, 0x8B9A_74AB);
        assert_eq!(second, (0x8B9A_74ABu32 >> 8) as f32 / (1u32 << 24) as f32);
        // Step 3: 0x8B9A_74AB → 0x64E1_B3AC.
        let third = sim.next_random();
        assert_eq!(sim.rng, 0x64E1_B3AC);
        assert_eq!(third, (0x64E1_B3ACu32 >> 8) as f32 / (1u32 << 24) as f32);
        // Every draw stays in range over a long run (the state never hits 0:
        // xorshift on a nonzero u32 is a bijection, so 0 is unreachable).
        for _ in 0..1000 {
            let v = sim.next_random();
            assert!((0.0..1.0).contains(&v), "draw {v} out of range");
        }
    }

    /// The shader sources carry no 64-bit integer types (PRNG-32): the
    /// particle compute shader's emission RNG is xorshift32 now, so the
    /// whole shader set compiles on adapters without `SHADER_INT64` (e.g.
    /// Adreno Vulkan). A `u64`/`i64` creeping back in would re-introduce
    /// the Android test device validation panic at shader-module build time.
    #[test]
    fn no_shader_source_uses_64_bit_integer_types() {
        const SHADERS: &[&str] = &[
            include_str!("shaders/scene.wgsl"),
            include_str!("shaders/scene_wind.wgsl"),
            include_str!("shaders/shadow.wgsl"),
            include_str!("shaders/sky.wgsl"),
            include_str!("shaders/post.wgsl"),
            include_str!("shaders/dof.wgsl"),
            include_str!("shaders/overlay.wgsl"),
            include_str!("shaders/ssao.wgsl"),
            include_str!("shaders/ssr.wgsl"),
            include_str!("shaders/taa.wgsl"),
            include_str!("shaders/particles.wgsl"),
            include_str!("shaders/particles_draw.wgsl"),
            include_str!("shaders/skin.wgsl"),
            include_str!("shaders/cull.wgsl"),
            include_str!("shaders/lightgrid.wgsl"),
            include_str!("shaders/mesh.wgsl"),
            include_str!("shaders/rt.wgsl"),
            include_str!("shaders/scene_lighting.wgsl"),
        ];
        for src in SHADERS {
            for token in ["u64", "i64"] {
                assert!(
                    !src.contains(token),
                    "a shader source still contains `{token}` — the engine \
                     must stay runnable on adapters without SHADER_INT64"
                );
            }
        }
    }

    /// The WGSL xorshift32 step mirrors the CPU's `next_random` exactly:
    /// same shifts (13 left, 17 right, 5 left), same output mapping
    /// (`(x >> 8) / 2^24`), same 16-byte `EmissionState` layout with `rng`
    /// at offset 8. Pinned textually so a shader edit that diverges from
    /// the CPU reference fails here, not in a parity test's drift.
    #[test]
    fn the_wgsl_xorshift32_mirrors_the_cpu_next_random() {
        let src = include_str!("shaders/particles.wgsl");
        assert!(src.contains("x = x ^ (x << 13u);"));
        assert!(src.contains("x = x ^ (x >> 17u);"));
        assert!(src.contains("x = x ^ (x << 5u);"));
        assert!(src.contains("return f32(x >> 8u) / 16777216.0;"));
        // The state struct keeps the 16-byte layout with the pad.
        assert!(src.contains("rng: u32,"));
        assert!(src.contains("pad: u32,"));
        // And the old xorshift64 form is gone.
        assert!(!src.contains(">> 40u"));
        assert!(!src.contains(">> 7u"));
    }
}
