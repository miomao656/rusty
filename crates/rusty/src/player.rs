//! First-person player controller: input → look/move/jump/view-bob → Camera,
//! with collision through the rapier capsule character controller. CPU-only:
//! no GPU, no wgpu, no window. Everything degrades: missing floor = fall,
//! zero input = stand still.

use crate::input::{InputState, Key};
use crate::math::Vec3;
use crate::physics::rapier::RapierWorld;
use crate::render::Camera;
use std::f32::consts::{FRAC_PI_2, TAU};

/// Tuning constants for a [`PlayerController`], in engine units (Quake ups).
#[derive(Clone)]
pub struct PlayerConfig {
    /// Horizontal run speed in units per second (320 ups/s, Quake run).
    pub move_speed: f32,
    /// Exponential approach rate toward the wish velocity while grounded.
    pub ground_accel: f32,
    /// Same approach rate while airborne — reduced control.
    pub air_accel: f32,
    /// Vertical impulse of a jump, ups/s.
    pub jump_speed: f32,
    /// Eye height above the capsule CENTER, ups (feet to center is the hull
    /// half height plus the radius).
    pub eye_height: f32,
    /// Pitch clamp, stored in radians (89 degrees by default).
    pub pitch_limit: f32,
    /// Mouse sensitivity in radians per pixel.
    pub mouse_sensitivity: f32,
    /// View-bob amplitude, ups.
    pub bob_amplitude: f32,
    /// View-bob frequency in hertz at full speed.
    pub bob_frequency: f32,
    /// Capsule cylinder half height, ups (full hull height is
    /// `2 * (hull_half_height + hull_radius)` = 56 ups, the AGENTS.md hull).
    pub hull_half_height: f32,
    /// Capsule radius, ups.
    pub hull_radius: f32,
    /// Autostep height handed to [`RapierWorld::move_character`], ups.
    pub step_size: f32,
}

impl Default for PlayerConfig {
    fn default() -> Self {
        Self {
            move_speed: 320.0,
            ground_accel: 10.0,
            air_accel: 3.0,
            jump_speed: 270.0,
            eye_height: 20.0,
            pitch_limit: 89.0f32.to_radians(),
            mouse_sensitivity: 0.0022,
            bob_amplitude: 1.5,
            bob_frequency: 7.0,
            hull_half_height: 12.0,
            hull_radius: 16.0,
            step_size: 18.0,
        }
    }
}

/// A CPU-only first-person player: a capsule body in the physics world,
/// driven by [`InputState`] through look, move, jump and view bob into a
/// [`Camera`]. Gravity lives inside [`RapierWorld::move_character`], never
/// here, and every state degrades instead of panicking.
pub struct PlayerController {
    /// View position: capsule center plus [`PlayerConfig::eye_height`],
    /// refreshed by every [`PlayerController::update`].
    pub eye: Vec3,
    /// Yaw in radians; yaw 0 looks along +X (the [`Vec3::from_angles`]
    /// convention).
    pub yaw: f32,
    /// Pitch in radians, clamped to ±[`PlayerConfig::pitch_limit`]; + is up.
    pub pitch: f32,
    /// Achieved velocity from the last move — displacement over `dt`, so the
    /// velocity a wall ate shows up as a smaller vector. Gravity is included
    /// inside [`RapierWorld::move_character`].
    pub velocity: Vec3,
    /// True when the capsule was grounded on the last move.
    pub grounded: bool,
    /// Engine handle of the capsule body.
    hull: usize,
    /// Last known capsule center, cached so [`PlayerController::position`]
    /// answers without a world borrow.
    center: Vec3,
    /// Clean horizontal movement intent: an exponential approach toward the
    /// wish velocity. Rapier's character controller stalls when the desired
    /// motion carries its own achieved-velocity noise (contact nudges and
    /// lateral drift re-injected frame after frame), so the blend integrates
    /// this intent instead; the achieved velocity is still published in
    /// [`PlayerController::velocity`].
    move_intent: Vec3,
    /// View-bob offset applied to the camera eye.
    bob: Vec3,
    bob_phase: f32,
    cfg: PlayerConfig,
}

impl PlayerController {
    /// Spawn a controller with its FEET at `spawn`. The capsule center ends
    /// up `hull_half_height + hull_radius` above the feet and the eye above
    /// that. The body is made kinematic: the controller drives it through
    /// [`RapierWorld::move_character`], so a world step must not integrate
    /// gravity into it a second time.
    pub fn new(physics: &mut RapierWorld, spawn: Vec3, cfg: PlayerConfig) -> Self {
        let center = spawn + Vec3::Z * (cfg.hull_half_height + cfg.hull_radius);
        let hull = physics.add_capsule(center, cfg.hull_half_height, cfg.hull_radius, 1.0);
        physics.set_kinematic(hull, true);
        Self {
            eye: center + Vec3::Z * cfg.eye_height,
            yaw: 0.0,
            pitch: 0.0,
            velocity: Vec3::ZERO,
            grounded: false,
            hull,
            center,
            move_intent: Vec3::ZERO,
            bob: Vec3::ZERO,
            bob_phase: 0.0,
            cfg,
        }
    }

    /// One fixed step. `input` supplies the move axis, the accumulated mouse
    /// delta and the Space edge; `dt` is the fixed timestep in seconds.
    ///
    /// Order: look → wish direction → velocity blend → jump → move → grounded
    /// → eye/bob. Gravity is applied inside [`RapierWorld::move_character`],
    /// never here. A non-positive `dt` is a no-op.
    pub fn update(&mut self, input: &InputState, physics: &mut RapierWorld, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        // Look from this frame's mouse delta.
        let (dx, dy) = input.mouse_delta;
        self.set_look(dx, dy);

        // Wish direction on the horizontal plane: forward at the current yaw
        // plus its 90-degree rotation about +Z for the right vector (the same
        // convention as `Camera::right`).
        let forward = Vec3::from_angles(self.yaw, 0.0);
        let right = forward.rotated_around_z(FRAC_PI_2);
        let (mx, my) = input.move_axis();
        let mut wish = right * mx + forward * my;
        wish.z = 0.0;
        let len = wish.length();
        if len > 1.0 {
            wish = wish / len;
        }
        let wish = wish * self.cfg.move_speed;

        // Approach the wish velocity horizontally at the ground or air rate.
        let accel = if self.grounded {
            self.cfg.ground_accel
        } else {
            self.cfg.air_accel
        };
        let blend = (accel * dt).min(1.0);
        self.move_intent.x += (wish.x - self.move_intent.x) * blend;
        self.move_intent.y += (wish.y - self.move_intent.y) * blend;

        // Jump on the Space edge while grounded.
        let jumping = input.was_pressed(Key::Space) && self.grounded;
        let vertical = if jumping {
            self.cfg.jump_speed
        } else {
            self.velocity.z
        };
        // The desired vertical motion: the jump impulse, or achieved upward
        // momentum while it lasts, or the achieved velocity while airborne.
        // On the floor with no upward momentum it is zero — gravity inside
        // move_character presses the capsule down, and feeding the achieved
        // z (a tiny contact nudge, here below the same 1 ups/s "moving"
        // threshold the view bob uses) back into the cast keeps the controller
        // stuck in the floor's contact shell. The controller can still report
        // grounded on the frame after a launch, hence the momentum test.
        let desired_z = if jumping || !self.grounded || vertical > 1.0 {
            vertical
        } else {
            0.0
        };

        let achieved = physics.move_character(
            self.hull,
            Vec3::new(self.move_intent.x, self.move_intent.y, desired_z),
            dt,
            self.cfg.step_size,
            true,
        );
        self.grounded = physics.grounded(self.hull);
        self.velocity = achieved;

        // Eye and bob follow the body.
        // A capsule at rest on the floor would otherwise sink: rapier's cast
        // lets a purely gravity-driven capsule (no horizontal intent, no
        // jump, no upward momentum) press through the floor it stands on,
        // and feeding the achieved z back to hold it up stalls the
        // controller instead. Hold the pre-move height while at rest; a
        // moving player descending a slope is the controller's business and
        // is not clamped.
        let mut center = physics.position(self.hull).unwrap_or(self.center);
        let at_rest =
            self.grounded && !jumping && vertical <= 1.0 && self.move_intent.length() <= 1.0;
        if at_rest && center.z < self.center.z - 1e-4 {
            let held = Vec3::new(center.x, center.y, self.center.z);
            // Identity quaternion, w-first: the capsule never rotates.
            physics.set_transform(self.hull, held, [1.0, 0.0, 0.0, 0.0]);
            center = held;
        }
        self.center = center;
        self.eye = self.center + Vec3::Z * self.cfg.eye_height;
        self.update_bob(dt);
    }

    /// Direct-look seam: feed raw mouse movement in pixels. Yaw and pitch in
    /// radians, pitch clamped to ±[`PlayerConfig::pitch_limit`].
    pub fn set_look(&mut self, dx_pixels: f32, dy_pixels: f32) {
        self.yaw -= dx_pixels * self.cfg.mouse_sensitivity;
        self.pitch = (self.pitch - dy_pixels * self.cfg.mouse_sensitivity)
            .clamp(-self.cfg.pitch_limit, self.cfg.pitch_limit);
    }

    /// The first-person camera for this frame: eye plus view bob, yaw and
    /// pitch, and the given aspect ratio.
    pub fn camera(&self, aspect: f32) -> Camera {
        let mut camera = Camera::new(self.eye, self.yaw, self.pitch, aspect);
        camera.bob = self.bob;
        camera
    }

    /// The capsule center from the last update (the spawn center before the
    /// first one).
    pub fn position(&self) -> Vec3 {
        self.center
    }

    /// The feet: capsule center minus the hull's half height plus radius.
    pub fn feet(&self) -> Vec3 {
        self.center - Vec3::Z * (self.cfg.hull_half_height + self.cfg.hull_radius)
    }

    /// View bob: a lateral sway plus a forward pitch oscillation while grounded
    /// and moving, scaled by the fraction of run speed; it settles back to
    /// zero when idle or airborne.
    fn update_bob(&mut self, dt: f32) {
        let speed = Vec3::new(self.velocity.x, self.velocity.y, 0.0).length();
        if self.grounded && speed > 1.0 && self.cfg.move_speed > 0.0 {
            let scale = (speed / self.cfg.move_speed).min(1.0);
            self.bob_phase += dt * self.cfg.bob_frequency * TAU * scale;
            let forward = Vec3::from_angles(self.yaw, 0.0);
            let right = forward.rotated_around_z(FRAC_PI_2);
            self.bob = (right * (self.cfg.bob_amplitude * 0.5 * self.bob_phase.sin())
                + forward * (self.cfg.bob_amplitude * 0.3 * (2.0 * self.bob_phase).sin()))
                * scale;
        } else {
            self.bob = self.bob.lerp(Vec3::ZERO, (12.0 * dt).min(1.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    /// A world with a floor whose top face is at z = 0, spanning ±2000.
    fn floor_world() -> RapierWorld {
        let mut world = RapierWorld::new();
        world.add_box(
            Vec3::new(0.0, 0.0, -50.0),
            Vec3::new(2000.0, 2000.0, 50.0),
            0.0,
        );
        world
    }

    /// A controller with its feet at `spawn` in a fresh floor world.
    fn spawn(world: &mut RapierWorld, feet: Vec3) -> PlayerController {
        PlayerController::new(world, feet, PlayerConfig::default())
    }

    /// An input state holding `keys` down.
    fn holding(keys: &[Key]) -> InputState {
        InputState {
            down: keys.to_vec(),
            ..InputState::default()
        }
    }

    #[test]
    fn pitch_clamps_at_the_limit() {
        let limit = PlayerConfig::default().pitch_limit;
        let mut world = floor_world();
        let mut player = spawn(&mut world, Vec3::ZERO);
        player.set_look(0.0, 1e6);
        assert!(
            (player.pitch + limit).abs() < 1e-6,
            "pitch {} did not clamp down",
            player.pitch
        );
        player.set_look(0.0, -2e6);
        assert!(
            (player.pitch - limit).abs() < 1e-6,
            "pitch {} did not clamp up",
            player.pitch
        );
        // The same clamp through the update path's mouse delta.
        let mut world = floor_world();
        let mut player = spawn(&mut world, Vec3::ZERO);
        let look = InputState {
            mouse_delta: (0.0, 1e6),
            ..InputState::default()
        };
        player.update(&look, &mut world, DT);
        assert!(player.pitch < 0.0 && player.pitch.abs() <= limit + 1e-6);
    }

    #[test]
    fn wasd_walks_across_a_floor() {
        let mut world = floor_world();
        let mut player = spawn(&mut world, Vec3::ZERO);
        let walk = holding(&[Key::W]);
        let start = player.position();
        let eye_z0 = player.eye.z;
        let mut grounded_throughout = true;
        for _ in 0..120 {
            player.update(&walk, &mut world, DT);
            grounded_throughout &= player.grounded;
        }
        assert!(grounded_throughout, "lost contact with the floor");
        let moved = (player.position() - start).length();
        // 320 ups/s for 2 s is 640 ups; allow the acceleration ramp and slack.
        assert!(
            moved > 320.0 * 2.0 * 0.75 && moved < 320.0 * 2.0 * 1.25,
            "moved {moved} ups, expected 640 ±25%"
        );
        assert!(
            (player.eye.z - eye_z0).abs() < 2.0,
            "eye height drifted to {}",
            player.eye.z
        );
    }

    #[test]
    fn jump_rises_and_lands() {
        let mut world = floor_world();
        let mut player = spawn(&mut world, Vec3::ZERO);
        let eye_z0 = player.eye.z;
        let idle = InputState::default();
        // One frame establishes the grounded contact the jump needs; the
        // spawn pose reads airborne until the first move.
        player.update(&idle, &mut world, DT);
        assert!(player.grounded, "did not make contact on the first step");
        let jump = InputState {
            pressed: vec![Key::Space],
            ..InputState::default()
        };
        let mut highest = player.eye.z;
        let mut airborne = false;
        let mut landed_again = false;
        for step in 0..180 {
            let input = if step == 0 { &jump } else { &idle };
            player.update(input, &mut world, DT);
            highest = highest.max(player.eye.z);
            if !player.grounded {
                airborne = true;
            }
            // Landing is the first grounded frame after a real flight; the
            // controller's grounded prediction can stay on through the first
            // frames of the rise, so the break waits for airborne.
            if airborne && player.grounded {
                landed_again = true;
                break;
            }
        }
        assert!(
            highest > eye_z0 + 20.0,
            "rose only {} ups",
            highest - eye_z0
        );
        assert!(landed_again, "never landed again within 3 s");
    }

    #[test]
    fn wall_blocks_and_slides() {
        let mut world = floor_world();
        // Wall face at x = 190, 200 ups tall: too tall to step or tunnel.
        world.add_box(
            Vec3::new(200.0, 0.0, 100.0),
            Vec3::new(10.0, 500.0, 100.0),
            0.0,
        );
        let mut player = spawn(&mut world, Vec3::ZERO);
        player.yaw = std::f32::consts::FRAC_PI_4;
        let walk = holding(&[Key::W]);
        let start = player.position();
        for _ in 0..120 {
            player.update(&walk, &mut world, DT);
        }
        let pos = player.position();
        assert!(pos.x < 190.0, "tunneled through the wall: {pos:?}");
        assert!(pos.y - start.y > 50.0, "no slide along the wall: {pos:?}");
    }

    #[test]
    fn falling_lands_on_the_floor() {
        let mut world = floor_world();
        let mut player = spawn(&mut world, Vec3::new(0.0, 0.0, 500.0));
        let idle = InputState::default();
        let mut landed = false;
        for _ in 0..300 {
            player.update(&idle, &mut world, DT);
            if player.grounded {
                landed = true;
                break;
            }
        }
        assert!(landed, "never landed within 5 s");
        assert!(
            player.feet().z.abs() < 5.0,
            "feet rest at {:?}, expected near the floor top",
            player.feet()
        );
    }

    #[test]
    fn bob_only_when_moving_and_grounded() {
        // Idle on the floor: the camera never bobs.
        let mut world = floor_world();
        let mut idle_player = spawn(&mut world, Vec3::ZERO);
        let idle = InputState::default();
        for _ in 0..60 {
            idle_player.update(&idle, &mut world, DT);
            assert!(
                idle_player.camera(1.0).bob.length() < 1e-3,
                "bobbed while idle: {:?}",
                idle_player.camera(1.0).bob
            );
        }
        // Walking: the bob grows, stays bounded, and decays after stopping.
        let cfg = PlayerConfig::default();
        let mut walk_world = floor_world();
        let mut walker = spawn(&mut walk_world, Vec3::ZERO);
        let walk = holding(&[Key::W]);
        let mut max_bob = 0.0f32;
        for _ in 0..120 {
            walker.update(&walk, &mut walk_world, DT);
            let bob = walker.camera(1.0).bob;
            assert!(
                bob.length() <= cfg.bob_amplitude + 1e-4,
                "bob escaped its amplitude: {bob:?}"
            );
            max_bob = max_bob.max(bob.length());
        }
        assert!(max_bob > 0.05, "never bobbed while walking: {max_bob}");
        for _ in 0..60 {
            walker.update(&idle, &mut walk_world, DT);
        }
        let settled = walker.camera(1.0).bob;
        assert!(settled.length() < 1e-3, "bob did not decay: {settled:?}");
    }

    #[test]
    fn deterministic_repeat() {
        fn run(world: &mut RapierWorld) -> (Vec3, Vec3) {
            let mut player = spawn(world, Vec3::new(10.0, -20.0, 0.0));
            let walk = holding(&[Key::W, Key::D]);
            let jump = InputState {
                pressed: vec![Key::Space],
                ..InputState::default()
            };
            let look = InputState {
                mouse_delta: (3.0, -1.0),
                ..InputState::default()
            };
            for step in 0..120 {
                let input = match step {
                    0..=59 => &walk,
                    60 => &jump,
                    _ => &look,
                };
                player.update(input, world, DT);
            }
            (player.eye, player.velocity)
        }
        let mut first = floor_world();
        let mut second = floor_world();
        let (eye_a, vel_a) = run(&mut first);
        let (eye_b, vel_b) = run(&mut second);
        assert!(
            (eye_a - eye_b).length() < 1e-6,
            "eyes diverged: {eye_a:?} vs {eye_b:?}"
        );
        assert!(
            (vel_a - vel_b).length() < 1e-6,
            "velocities diverged: {vel_a:?} vs {vel_b:?}"
        );
    }

    #[test]
    fn feet_and_position_agree_with_capsule_height() {
        let mut world = floor_world();
        let cfg = PlayerConfig::default();
        let span = cfg.hull_half_height + cfg.hull_radius;
        let mut player = PlayerController::new(&mut world, Vec3::new(5.0, 5.0, 0.0), cfg.clone());
        assert!(
            (player.position().z - player.feet().z - span).abs() < 1e-6,
            "spawn feet/center disagree"
        );
        assert!(
            (player.eye - (player.position() + Vec3::Z * cfg.eye_height)).length() < 1e-6,
            "spawn eye is not center + eye_height"
        );
        let walk = holding(&[Key::W]);
        for _ in 0..30 {
            player.update(&walk, &mut world, DT);
        }
        assert!(
            (player.position().z - player.feet().z - span).abs() < 1e-6,
            "feet/center disagree after moving"
        );
        assert!(
            (player.eye - (player.position() + Vec3::Z * cfg.eye_height)).length() < 1e-6,
            "eye is not center + eye_height after moving"
        );
        assert!(
            (player.camera(16.0 / 9.0).eye - player.eye).length() < 1e-6,
            "camera eye drifted from the controller eye"
        );
    }

    #[test]
    fn non_positive_dt_is_a_no_op() {
        let mut world = floor_world();
        let mut player = spawn(&mut world, Vec3::ZERO);
        let before = (player.eye, player.velocity, player.yaw, player.pitch);
        player.update(&holding(&[Key::W]), &mut world, 0.0);
        assert_eq!(
            (player.eye, player.velocity, player.yaw, player.pitch),
            before,
            "dt = 0 moved the player"
        );
        let look = InputState {
            mouse_delta: (10.0, 10.0),
            ..InputState::default()
        };
        player.update(&look, &mut world, -1.0);
        assert_eq!(
            (player.eye, player.velocity, player.yaw, player.pitch),
            before,
            "negative dt moved the player"
        );
    }

    #[test]
    fn idle_player_does_not_sink() {
        let mut world = floor_world();
        let mut player = spawn(&mut world, Vec3::ZERO);
        let idle = InputState::default();
        // First frame makes the grounded contact; from there a standing
        // player must stay at one height — rapier's cast lets a purely
        // gravity-driven capsule sink through its own floor, and the
        // at-rest clamp is what holds it up.
        player.update(&idle, &mut world, DT);
        let eye_z0 = player.eye.z;
        for _ in 0..120 {
            player.update(&idle, &mut world, DT);
            assert!(player.grounded, "idle player lost the floor");
        }
        assert!(
            (player.eye.z - eye_z0).abs() < 1.0,
            "idle player drifted to eye.z {} from {}",
            player.eye.z,
            eye_z0
        );
    }
}
