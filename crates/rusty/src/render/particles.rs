//! GPU compute particles, with a CPU mirror of the same simulation.
//!
//! [`ParticleSim`] is the reference implementation: the compute shader runs the
//! same integration (gravity, then drag, then position, then a size ramp over
//! the lifetime) over a ring buffer of `max_particles` slots, so a CPU-side
//! emitter and the GPU path agree on where a particle ends up.

use crate::math::{Vec3, lerp};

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
    rng: u64,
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
            rng: 0x2545_F491_4F6C_DD1D,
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

    /// xorshift64, mapped into `0..1`.
    fn next_random(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        (x >> 40) as f32 / (1u32 << 24) as f32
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
}
