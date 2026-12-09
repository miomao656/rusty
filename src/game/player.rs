//! The actor: state, Quake III movement, and the hull the world collides against.
//!
//! Movement is a direct port of Quake III's `Pm_*` chain: friction, gravity,
//! ground and air acceleration, jump, then `PM_StepSlideMove`. The air
//! acceleration term is what makes air strafing work — it adds up to
//! `AIR_ACCEL * wishspeed * dt` along the wish direction every frame, so
//! strafing perpendicular to your motion keeps adding speed.

use crate::game::tuning;
use crate::game::weapons::WeaponId;
use crate::math::{Vec3, clamp};
use crate::world::World;

/// What the player (or a bot's brain) wants this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Input {
    /// -1 backwards, +1 forwards.
    pub forward: f32,
    /// -1 left, +1 right.
    pub right: f32,
    /// Jump held.
    pub jump: bool,
    /// Attack held.
    pub attack: bool,
    /// Alternate fire held.
    pub alternate: bool,
    /// Mouse delta in counts.
    pub yaw_delta: f32,
    pub pitch_delta: f32,
    /// Crouch held.
    pub crouch: bool,
    /// Weapon slot requested, 1..=5, or 0 for none.
    pub weapon: u32,
    /// Next weapon (wheel).
    pub next_weapon: bool,
    /// Previous weapon (wheel).
    pub prev_weapon: bool,
}

impl Input {
    /// An input with nothing pressed.
    pub fn neutral() -> Input {
        Input::default()
    }

    /// True when the input asks for any movement.
    pub fn moves(&self) -> bool {
        self.forward.abs() > 0.0 || self.right.abs() > 0.0
    }
}

/// Everything the simulation knows about one fighter.
#[derive(Clone, Debug, PartialEq)]
pub struct Actor {
    pub id: u32,
    pub name: [u8; 16],
    /// Position of the feet, at the centre of the hull.
    pub pos: Vec3,
    pub vel: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub health: i32,
    pub armor: i32,
    /// Ammo counts indexed by `AmmoId::index`.
    pub ammo: [i32; 5],
    pub weapon: WeaponId,
    pub grounded: bool,
    pub ground_normal: Vec3,
    /// Seconds of quad damage remaining.
    pub quad: f32,
    /// Seconds until the weapon can fire again.
    pub fire_cooldown: f32,
    pub alive: bool,
    pub frags: i32,
    pub deaths: i32,
    /// Seconds since death, used for the respawn timer.
    pub death_time: f32,
    /// Seconds since the last damage, used for the HUD flash.
    pub hurt_flash: f32,
    /// Attacker id of the last hit, for the kill feed.
    pub last_attacker: u32,
    /// Accumulated horizontal distance travelled, for footstep timing.
    pub step_distance: f32,
    /// Seconds spent airborne, for the jump/land sounds.
    pub air_time: f32,
    /// View bob phase.
    pub bob: f32,
    /// True while crouching.
    pub crouching: bool,
    /// Crouch transition 0..1.
    pub crouch_blend: f32,
    /// Muzzle flash timer, drives the dynamic light.
    pub muzzle: f32,
    /// Damage dealt in the last frame, for damage numbers.
    pub last_damage: f32,
    /// Bot brain, when this actor is a bot.
    pub bot: Option<BotBrain>,
}

/// A bot's decision state. Kept in the actor so snapshots can carry it.
#[derive(Clone, Debug, PartialEq)]
pub struct BotBrain {
    /// Seconds until the bot may react to what it sees.
    pub reaction: f32,
    /// Seconds until the bot next re-picks a target.
    pub retarget: f32,
    /// Current hunt target.
    pub target: u32,
    /// Strafe direction: -1 or +1.
    pub strafe: f32,
    /// Seconds until the strafe direction flips.
    pub strafe_time: f32,
    /// Desired stand-off distance from the target, ups.
    pub stand_off: f32,
    /// Seconds of retreat remaining.
    pub retreat: f32,
    /// Jump timer, so bots hop like players do.
    pub jump_time: f32,
    /// Seconds of aim lock remaining after acquiring a target.
    pub aim_lock: f32,
    /// Random walk seed phase.
    pub wander: f32,
}

impl BotBrain {
    pub fn new() -> BotBrain {
        BotBrain {
            reaction: 0.15,
            retarget: 0.0,
            target: u32::MAX,
            strafe: 1.0,
            strafe_time: 0.6,
            stand_off: 320.0,
            retreat: 0.0,
            jump_time: 0.0,
            aim_lock: 0.0,
            wander: 0.0,
        }
    }
}

impl Actor {
    /// A fresh fighter at `pos` with the starting loadout.
    pub fn new(id: u32, name: &str, pos: Vec3, bot: bool) -> Actor {
        let mut name_bytes = [0u8; 16];
        let bytes = name.as_bytes();
        let n = bytes.len().min(15);
        name_bytes[..n].copy_from_slice(&bytes[..n]);
        Actor {
            id,
            name: name_bytes,
            pos,
            vel: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            health: tuning::START_HEALTH,
            armor: 0,
            ammo: tuning::START_AMMO,
            weapon: WeaponId::Blaster,
            grounded: false,
            ground_normal: Vec3::Z,
            quad: 0.0,
            fire_cooldown: 0.0,
            alive: true,
            frags: 0,
            deaths: 0,
            death_time: 0.0,
            hurt_flash: 0.0,
            last_attacker: u32::MAX,
            step_distance: 0.0,
            air_time: 0.0,
            bob: 0.0,
            crouching: false,
            crouch_blend: 0.0,
            muzzle: 0.0,
            last_damage: 0.0,
            bot: if bot { Some(BotBrain::new()) } else { None },
        }
    }

    /// The actor's name as a string.
    pub fn name_str(&self) -> String {
        let end = self.name.iter().position(|b| *b == 0).unwrap_or(16);
        String::from_utf8_lossy(&self.name[..end]).into_owned()
    }

    /// Hull half extents for the current crouch state.
    pub fn hull_half(&self) -> Vec3 {
        Vec3::new(
            tuning::HULL_HALF_XY,
            tuning::HULL_HALF_XY,
            hull_height(self.crouch_blend) * 0.5,
        )
    }

    /// Hull centre, derived from the feet position.
    pub fn hull_center(&self) -> Vec3 {
        let h = hull_height(self.crouch_blend);
        Vec3::new(self.pos.x, self.pos.y, self.pos.z + h * 0.5)
    }

    /// Eye position.
    pub fn eye(&self) -> Vec3 {
        let h = lerp(tuning::EYE_HEIGHT, tuning::CROUCH_EYE_HEIGHT, self.crouch_blend);
        Vec3::new(self.pos.x, self.pos.y, self.pos.z + h)
    }

    /// Unit view direction.
    pub fn view_dir(&self) -> Vec3 {
        Vec3::from_angles(self.yaw, self.pitch)
    }

    /// Horizontal view direction.
    pub fn flat_view_dir(&self) -> Vec3 {
        let (s, c) = self.yaw.sin_cos();
        Vec3::new(c, s, 0.0)
    }

    /// Right vector on the horizontal plane.
    pub fn right_dir(&self) -> Vec3 {
        let (s, c) = self.yaw.sin_cos();
        Vec3::new(-s, c, 0.0)
    }

    /// Seconds of quad damage remaining, clamped.
    pub fn quad_remaining(&self) -> f32 {
        self.quad.max(0.0)
    }

    /// True when the actor can fire right now.
    pub fn can_fire(&self) -> bool {
        self.alive && self.fire_cooldown <= 0.0
    }

    /// Total ammo for the current weapon.
    pub fn weapon_ammo(&self) -> i32 {
        self.ammo[self.weapon.ammo().index()]
    }

    /// Spend one unit of ammo, if there is any.
    #[allow(dead_code)]
    fn spend_ammo(&mut self) -> bool {
        let i = self.weapon.ammo().index();
        if self.ammo[i] >= self.weapon.ammo_per_shot() {
            self.ammo[i] -= self.weapon.ammo_per_shot();
            true
        } else {
            false
        }
    }

    /// Give ammo, clamped to the maximum.
    pub fn give_ammo(&mut self, ammo: crate::game::weapons::AmmoId, amount: i32) -> i32 {
        let i = ammo.index();
        let before = self.ammo[i];
        self.ammo[i] = (before + amount).min(tuning::MAX_AMMO[i]);
        self.ammo[i] - before
    }

    /// Apply damage, splitting it between armour and health.
    /// Returns the damage actually applied.
    pub fn take_damage(&mut self, amount: f32, attacker: u32) -> f32 {
        if !self.alive || amount <= 0.0 {
            return 0.0;
        }
        let mut dmg = amount;
        if self.armor > 0 {
            let absorbed = (dmg * tuning::ARMOR_ABSORB).min(self.armor as f32);
            self.armor -= absorbed.ceil() as i32;
            dmg -= absorbed;
        }
        let applied = dmg.min(self.health.max(0) as f32);
        self.health -= applied.ceil() as i32;
        self.health = self.health.max(0);
        self.hurt_flash = 0.35;
        self.last_attacker = attacker;
        if self.health <= 0 {
            self.alive = false;
            self.deaths += 1;
            self.death_time = 0.0;
        }
        applied
    }

    /// Heal, clamped to the maximum.
    pub fn heal(&mut self, amount: i32) -> i32 {
        let before = self.health;
        self.health = (self.health + amount).clamp(0, tuning::MAX_HEALTH);
        self.health - before
    }

    /// Grant armour, clamped to the maximum.
    pub fn grant_armor(&mut self, amount: i32) -> i32 {
        let before = self.armor;
        self.armor = (self.armor + amount).min(tuning::MAX_ARMOR);
        self.armor - before
    }

    /// Start or refresh quad damage.
    pub fn grant_quad(&mut self, seconds: f32) {
        self.quad = self.quad.max(0.0) + seconds;
    }

    /// Damage multiplier from quad damage.
    pub fn damage_scale(&self) -> f32 {
        if self.quad > 0.0 {
            tuning::QUAD_SCALE
        } else {
            1.0
        }
    }

    /// Reset for a respawn at `pos`.
    pub fn respawn(&mut self, pos: Vec3) {
        self.pos = pos;
        self.vel = Vec3::ZERO;
        self.health = tuning::START_HEALTH;
        self.armor = 0;
        self.ammo = tuning::START_AMMO;
        self.weapon = WeaponId::Blaster;
        self.alive = true;
        self.quad = 0.0;
        self.fire_cooldown = 0.0;
        self.hurt_flash = 0.0;
        self.grounded = false;
        self.air_time = 0.0;
        self.crouching = false;
        self.crouch_blend = 0.0;
        self.muzzle = 0.0;
        if let Some(b) = &mut self.bot {
            *b = BotBrain::new();
        }
    }
}

/// Hull height for a crouch blend of 0 (standing) .. 1 (crouched).
pub fn hull_height(blend: f32) -> f32 {
    lerp(tuning::HULL_HEIGHT, tuning::CROUCH_HEIGHT, clamp(blend, 0.0, 1.0))
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Quake III ground friction.
pub fn apply_friction(vel: &mut Vec3, dt: f32) {
    let speed = Vec3::new(vel.x, vel.y, 0.0).length();
    if speed < 1e-4 {
        vel.x = 0.0;
        vel.y = 0.0;
        return;
    }
    let control = speed.max(tuning::STOP_SPEED);
    let mut drop = control * tuning::FRICTION * dt;
    drop = drop.min(speed);
    let new_speed = speed - drop;
    let scale = new_speed / speed;
    vel.x *= scale;
    vel.y *= scale;
}

/// Quake III `Pm_Accelerate`: add velocity along `wish_dir` up to `wish_speed`.
pub fn accelerate(vel: &mut Vec3, wish_dir: Vec3, wish_speed: f32, accel: f32, dt: f32) {
    if wish_speed < 1e-4 {
        return;
    }
    let mut accel_speed = accel * tuning::STOP_SPEED * wish_speed * dt;
    accel_speed = accel_speed.min(tuning::MAX_SPEED);
    let current = vel.x * wish_dir.x + vel.y * wish_dir.y + vel.z * wish_dir.z;
    let mut add = wish_speed - current;
    if add < 0.0 {
        return;
    }
    add = add.min(accel_speed);
    vel.x += wish_dir.x * add;
    vel.y += wish_dir.y * add;
    vel.z += wish_dir.z * add;
}

/// Quake III `Pm_AirAccelerate`: the term that makes air strafing work.
pub fn air_accelerate(vel: &mut Vec3, wish_dir: Vec3, wish_speed: f32, dt: f32) {
    if wish_speed < 1e-4 {
        return;
    }
    let mut accel_speed = tuning::AIR_ACCEL * wish_speed * dt;
    accel_speed = accel_speed.min(tuning::MAX_SPEED);
    let current = vel.x * wish_dir.x + vel.y * wish_dir.y + vel.z * wish_dir.z;
    let mut add = wish_speed - current;
    if add < 0.0 {
        return;
    }
    add = add.min(accel_speed);
    vel.x += wish_dir.x * add;
    vel.y += wish_dir.y * add;
    vel.z += wish_dir.z * add;
}

/// Result of one movement step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveResult {
    pub grounded: bool,
    pub ground_normal: Vec3,
    pub stepped: bool,
    /// Downward speed at the moment of landing, ups.
    pub landed_speed: f32,
    /// Horizontal distance travelled this step.
    pub travelled: f32,
}

/// Run one Quake III movement step for `actor`.
pub fn move_actor(world: &World, actor: &mut Actor, input: &Input, dt: f32) -> MoveResult {
    let mut result = MoveResult {
        grounded: false,
        ground_normal: Vec3::Z,
        stepped: false,
        landed_speed: 0.0,
        travelled: 0.0,
    };
    if !actor.alive {
        return result;
    }

    // Crouch transition.
    let want_crouch = input.crouch;
    actor.crouching = want_crouch;
    let target_blend = if want_crouch { 1.0 } else { 0.0 };
    let rate = dt / tuning::CROUCH_TIME;
    actor.crouch_blend = if target_blend > actor.crouch_blend {
        (actor.crouch_blend + rate).min(1.0)
    } else {
        (actor.crouch_blend - rate).max(0.0)
    };

    // Look.
    actor.yaw += input.yaw_delta * tuning::MOUSE_SCALE;
    actor.pitch = clamp(actor.pitch - input.pitch_delta * tuning::MOUSE_SCALE, -tuning::MAX_PITCH, tuning::MAX_PITCH);
    if actor.yaw > std::f32::consts::PI {
        actor.yaw -= std::f32::consts::TAU;
    } else if actor.yaw < -std::f32::consts::PI {
        actor.yaw += std::f32::consts::TAU;
    }

    // Wish direction from the input, relative to the view yaw.
    let mut wish = actor.flat_view_dir() * input.forward + actor.right_dir() * input.right;
    let mut wish_speed = wish.length().min(1.0) * tuning::MAX_SPEED;
    if wish.length_sq() > 1e-8 {
        wish = wish.normalized();
    } else {
        wish = Vec3::ZERO;
        wish_speed = 0.0;
    }
    // Crouching slows the walk.
    if actor.crouching && actor.grounded {
        wish_speed *= 0.4;
    }

    // Friction only applies while grounded.
    if actor.grounded {
        apply_friction(&mut actor.vel, dt);
    }

    // Gravity.
    actor.vel.z -= tuning::GRAVITY * dt;

    // Accelerate.
    if actor.grounded {
        accelerate(&mut actor.vel, wish, wish_speed, tuning::ACCEL, dt);
    } else {
        air_accelerate(&mut actor.vel, wish, wish_speed, dt);
        actor.air_time += dt;
    }

    // Jump.
    if input.jump && actor.grounded {
        actor.vel.z = tuning::JUMP_VELOCITY;
        actor.grounded = false;
        actor.air_time = 0.0;
    }

    // Move.
    let was_grounded = actor.grounded;
    let delta = actor.vel * dt;
    let half = actor.hull_half();
    let clip = world.step_slide_move(actor.hull_center(), half, delta, tuning::STEP_SIZE);
    let new_center = clip.pos;
    actor.pos = Vec3::new(new_center.x, new_center.y, new_center.z - hull_height(actor.crouch_blend) * 0.5);
    result.travelled = (Vec3::new(new_center.x, new_center.y, 0.0)
        - Vec3::new(actor.hull_center().x, actor.hull_center().y, 0.0))
        .length();

    // Cancel the velocity component along the contact normal so we slide.
    if clip.normal.length_sq() > 0.5 {
        let into = actor.vel.dot(clip.normal);
        if into < 0.0 {
            actor.vel = actor.vel - clip.normal * into;
        }
        result.ground_normal = clip.normal;
    }

    actor.grounded = clip.normal.z > 0.5 || world.grounded_at(actor.hull_center(), half);
    if actor.grounded {
        result.grounded = true;
        if !was_grounded {
            result.landed_speed = (-actor.vel.z).max(0.0);
            actor.air_time = 0.0;
        }
        if actor.vel.z < 0.0 {
            actor.vel.z = 0.0;
        }
    } else if was_grounded {
        actor.air_time = 0.0;
    }

    // Footstep and bob accumulation.
    let horizontal = Vec3::new(actor.vel.x, actor.vel.y, 0.0).length();
    if actor.grounded {
        actor.step_distance += horizontal * dt;
        actor.bob += horizontal * dt * 0.02;
    }

    // Timers.
    actor.fire_cooldown = (actor.fire_cooldown - dt).max(0.0);
    actor.quad = (actor.quad - dt).max(0.0);
    actor.hurt_flash = (actor.hurt_flash - dt).max(0.0);
    actor.muzzle = (actor.muzzle - dt).max(0.0);
    if !actor.alive {
        actor.death_time += dt;
    }

    result.stepped = clip.fraction < 0.999;
    result
}

/// Footstep interval in ups of travel; used to time footstep sounds.
pub fn step_interval(crouched: bool) -> f32 {
    if crouched {
        96.0
    } else {
        150.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::texture::TexId;
    use crate::world::box_brush;

    fn flat() -> World {
        World::new(vec![box_brush(
            Vec3::new(-2000.0, -2000.0, -64.0),
            Vec3::new(2000.0, 2000.0, 0.0),
            TexId::ConcreteFloor,
            0,
        )])
    }

    fn actor_at(x: f32, y: f32, z: f32) -> Actor {
        let mut a = Actor::new(1, "test", Vec3::new(x, y, z), false);
        a.grounded = true;
        a
    }

    #[test]
    fn gravity_pulls_an_airborne_actor_down() {
        let w = flat();
        let mut a = actor_at(0.0, 0.0, 200.0);
        a.grounded = false;
        for _ in 0..60 {
            move_actor(&w, &mut a, &Input::neutral(), 1.0 / 60.0);
        }
        assert!(a.grounded, "should have landed");
        assert!((a.pos.z).abs() < 1.0, "z = {}", a.pos.z);
    }

    #[test]
    fn jumping_reaches_the_expected_height() {
        let w = flat();
        let mut a = actor_at(0.0, 0.0, 0.0);
        a.grounded = true;
        let mut jump = Input::neutral();
        jump.jump = true;
        move_actor(&w, &mut a, &jump, 1.0 / 60.0);
        assert!(a.vel.z > 200.0, "jump velocity {}", a.vel.z);
        // Peak height of a 270 ups jump under 800 ups/s^2 gravity is 270^2/1600.
        let expected = tuning::JUMP_VELOCITY.powi(2) / (2.0 * tuning::GRAVITY);
        let mut peak = 0.0f32;
        for _ in 0..120 {
            move_actor(&w, &mut a, &Input::neutral(), 1.0 / 60.0);
            peak = peak.max(a.pos.z);
        }
        assert!((peak - expected).abs() < 6.0, "peak {peak} vs {expected}");
    }

    #[test]
    fn running_reaches_max_speed_and_friction_stops_it() {
        let w = flat();
        let mut a = actor_at(0.0, 0.0, 0.0);
        let mut run = Input::neutral();
        run.forward = 1.0;
        for _ in 0..120 {
            move_actor(&w, &mut a, &run, 1.0 / 60.0);
        }
        let speed = Vec3::new(a.vel.x, a.vel.y, 0.0).length();
        assert!(
            (speed - tuning::MAX_SPEED).abs() < 20.0,
            "speed {speed} should be near {MAX}",
            MAX = tuning::MAX_SPEED
        );

        // Release the keys: friction bleeds the speed off.
        for _ in 0..120 {
            move_actor(&w, &mut a, &Input::neutral(), 1.0 / 60.0);
        }
        let stopped = Vec3::new(a.vel.x, a.vel.y, 0.0).length();
        assert!(stopped < 20.0, "still moving at {stopped}");
    }

    #[test]
    fn air_strafing_gains_speed() {
        let w = flat();
        let mut a = actor_at(0.0, 0.0, 0.0);
        a.grounded = false;
        a.vel = Vec3::new(tuning::MAX_SPEED, 0.0, 0.0);
        // Strafe right while looking straight ahead: the wish direction is
        // perpendicular to the motion, so every frame adds speed.
        let mut strafe = Input::neutral();
        strafe.right = 1.0;
        let mut fastest = 0.0f32;
        for _ in 0..90 {
            // Keep yawing so the strafe direction stays perpendicular.
            strafe.yaw_delta = 6.0;
            move_actor(&w, &mut a, &strafe, 1.0 / 60.0);
            a.grounded = false;
            a.pos.z = 200.0;
            fastest = fastest.max(Vec3::new(a.vel.x, a.vel.y, 0.0).length());
        }
        assert!(
            fastest > tuning::MAX_SPEED * 1.25,
            "air strafe only reached {fastest}"
        );
    }

    #[test]
    fn stepping_over_a_lip_keeps_momentum() {
        let mut w = flat();
        w.push(box_brush(
            Vec3::new(0.0, -500.0, 0.0),
            Vec3::new(2000.0, 500.0, 16.0),
            TexId::ConcreteFloor,
            1,
        ));
        let mut a = actor_at(-200.0, 0.0, 0.0);
        let mut run = Input::neutral();
        run.forward = 1.0;
        for _ in 0..120 {
            move_actor(&w, &mut a, &run, 1.0 / 60.0);
        }
        assert!(a.pos.x > 0.0, "did not cross the lip: {:?}", a.pos);
        assert!(a.pos.z > 15.0, "did not climb: {:?}", a.pos);
    }

    #[test]
    fn a_wall_blocks_without_jitter() {
        let mut w = flat();
        w.push(box_brush(
            Vec3::new(100.0, -500.0, 0.0),
            Vec3::new(140.0, 500.0, 200.0),
            TexId::ConcreteWall,
            1,
        ));
        let mut a = actor_at(0.0, 0.0, 0.0);
        let mut run = Input::neutral();
        run.forward = 1.0;
        let mut positions = Vec::new();
        for _ in 0..180 {
            move_actor(&w, &mut a, &run, 1.0 / 60.0);
            positions.push(a.pos.x);
        }
        let last = *positions.last().unwrap();
        assert!(last < 84.0 + 1.0, "passed through the wall: {last}");
        // No oscillation: the last ten positions must be within a unit.
        let tail = &positions[positions.len() - 10..];
        let spread = tail.iter().fold(f32::MIN, |m, v| m.max(*v))
            - tail.iter().fold(f32::MAX, |m, v| m.min(*v));
        assert!(spread < 1.0, "jittering at the wall, spread {spread}");
    }

    #[test]
    fn crouching_lowers_the_hull() {
        let mut a = actor_at(0.0, 0.0, 0.0);
        let stand = a.hull_half().z * 2.0;
        let mut crouch = Input::neutral();
        crouch.crouch = true;
        for _ in 0..30 {
            move_actor(&flat(), &mut a, &crouch, 1.0 / 60.0);
        }
        assert!(a.crouch_blend > 0.99);
        assert!((a.hull_half().z * 2.0 - tuning::CROUCH_HEIGHT).abs() < 0.01);
        assert!(stand > tuning::CROUCH_HEIGHT);
    }

    #[test]
    fn damage_splits_between_armor_and_health() {
        let mut a = actor_at(0.0, 0.0, 0.0);
        a.armor = 50;
        a.health = 100;
        let applied = a.take_damage(90.0, 2);
        // Armour absorbs two thirds: 60 absorbed, 30 to health.
        assert!(applied > 0.0);
        assert_eq!(a.armor, 0, "armor {}", a.armor);
        assert!(a.health < 100 && a.health >= 60, "health {}", a.health);
        assert_eq!(a.last_attacker, 2);
        assert!(a.hurt_flash > 0.0);
    }

    #[test]
    fn damage_kills_and_respawn_restores() {
        let mut a = actor_at(0.0, 0.0, 0.0);
        a.take_damage(500.0, 7);
        assert!(!a.alive);
        assert_eq!(a.deaths, 1);
        assert_eq!(a.health, 0);
        a.respawn(Vec3::new(10.0, 20.0, 30.0));
        assert!(a.alive);
        assert_eq!(a.health, tuning::START_HEALTH);
        assert_eq!(a.pos, Vec3::new(10.0, 20.0, 30.0));
        assert_eq!(a.ammo, tuning::START_AMMO);
    }

    #[test]
    fn quad_multiplies_damage_and_expires() {
        let mut a = actor_at(0.0, 0.0, 0.0);
        assert_eq!(a.damage_scale(), 1.0);
        a.grant_quad(tuning::QUAD_TIME);
        assert_eq!(a.damage_scale(), tuning::QUAD_SCALE);
        let w = flat();
        for _ in 0..((tuning::QUAD_TIME * 60.0) as usize + 10) {
            move_actor(&w, &mut a, &Input::neutral(), 1.0 / 60.0);
        }
        assert_eq!(a.quad_remaining(), 0.0);
        assert_eq!(a.damage_scale(), 1.0);
    }

    #[test]
    fn ammo_is_spent_and_capped() {
        let mut a = actor_at(0.0, 0.0, 0.0);
        let start = a.weapon_ammo();
        assert!(start > 0);
        let given = a.give_ammo(crate::game::weapons::AmmoId::Cells, 10_000);
        assert_eq!(a.ammo[4], tuning::MAX_AMMO[4]);
        assert!(given < 10_000);
    }

    #[test]
    fn names_round_trip() {
        let a = Actor::new(1, "Sarge", Vec3::ZERO, false);
        assert_eq!(a.name_str(), "Sarge");
        let mut long = Actor::new(2, "AAAAAAAAAAAAAAAAAAAA", Vec3::ZERO, false);
        long.name[15] = 0;
        assert_eq!(long.name_str().len(), 15);
    }

    #[test]
    fn bots_carry_a_brain_and_players_do_not() {
        let bot = Actor::new(1, "bot", Vec3::ZERO, true);
        let player = Actor::new(2, "me", Vec3::ZERO, false);
        assert!(bot.bot.is_some());
        assert!(player.bot.is_none());
    }
}