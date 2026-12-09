//! Bot combat AI: perception, targeting, movement, aiming and weapon choice.
//!
//! A bot is an ordinary [`Actor`] carrying a [`crate::game::player::BotBrain`].
//! It moves with the same [`crate::game::player::move_actor`] the player uses,
//! so it air-strafes, steps up lips, rocket-jumps and falls exactly like a
//! player would. Everything it knows comes from ray traces and distances — it
//! never reads another actor's health — and every random draw comes from a
//! generator seeded out of `state.rng`, so a seeded match replays identically.
//!
//! The per-tick contract is: [`tick_brain`] updates the brain's timers and
//! target, [`think`] turns the brain plus the world into an [`Input`], and the
//! caller feeds that input to `move_actor` and the weapon system.

use crate::game::entities::{GameState, ItemKind};
use crate::game::player::{Actor, Input};
use crate::game::tuning;
use crate::game::weapons::WeaponId;
use crate::math::{Ray, Vec3, clamp, wrap_angle};
use crate::rng::Rng;
use crate::world::World;

/// What the bot decided this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BotIntent {
    /// Move towards the target, keeping the stand-off distance.
    Advance,
    /// Back away from the target.
    Retreat,
    /// Hold position and strafe.
    Strafe,
    /// Chase an item.
    SeekItem,
    /// Nothing to do; wander.
    Idle,
}

/// The bot's view of the world, rebuilt every tick.
#[derive(Clone, Debug)]
pub struct BotPerception {
    /// The actor being fought, or `u32::MAX` when there is none.
    pub target: u32,
    /// The target's feet position.
    pub target_pos: Vec3,
    /// The target's eye position, what the bot aims at.
    pub target_eye: Vec3,
    /// True when the trace from the bot's eye to the target's eye is clear.
    pub visible: bool,
    /// Eye-to-eye distance to the target, ups.
    pub distance: f32,
    /// Seconds since the target was last seen.
    pub last_seen: f32,
    /// The item the bot is heading for: its index in `state.items` and its
    /// position, or `None` when the bot wants nothing.
    pub item: Option<(u32, Vec3)>,
    /// True when the bot is hurt enough to want a health item.
    pub health_low: bool,
    /// True when the equipped weapon is down to its last few shots.
    pub ammo_low: bool,
}

/// Retarget interval range, seconds.
const RETARGET_MIN: f32 = 0.4;
const RETARGET_MAX: f32 = 0.9;
/// Strafe flip interval range, seconds.
const STRAFE_MIN: f32 = 0.4;
const STRAFE_MAX: f32 = 1.0;
/// Hop interval range while moving, seconds.
const JUMP_MIN: f32 = 0.8;
const JUMP_MAX: f32 = 2.0;
/// Width of the "jump now" window at the end of a hop interval, seconds. The
/// timer runs slightly negative so `think` sees the due frame for a few ticks
/// even at a low frame rate.
const JUMP_WINDOW: f32 = 0.05;
/// Retreat duration range, seconds.
const RETREAT_MIN: f32 = 0.6;
const RETREAT_MAX: f32 = 1.2;
/// Seconds of precise aim granted when a target is acquired.
const AIM_LOCK: f32 = 0.6;
/// Fraction of the aim error left while the lock is fresh.
const AIM_LOCKED_SCALE: f32 = 0.1;
/// Health below which the bot looks for a health item.
const HEALTH_SEEK: i32 = 40;
/// Health below which the bot backs away from a close target.
const HEALTH_RETREAT: i32 = 35;
/// Range within which a low-health bot retreats, ups.
const RETREAT_RANGE: f32 = 250.0;
/// Range within which a low-health bot seeks a health item, ups.
const SEEK_RANGE: f32 = 900.0;
/// Height the target has to be above the bot to trigger a rocket jump, ups.
const ROCKET_JUMP_RISE: f32 = 600.0;
/// Depth of the ground probe used for the rocket jump, ups.
const ROCKET_JUMP_PROBE: f32 = 512.0;
/// Ammo count at or below which the bot reports low ammo.
const AMMO_LOW: i32 = 5;
/// Radians per second the idle bot sweeps its view at.
const WANDER_TURN: f32 = 0.6;
/// Each axis of the aim error takes this fraction of the total budget, so the
/// combined angular error stays inside the tuning bound.
const ERROR_AXIS: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Rebuild the perception for a bot.
///
/// The bot keeps whichever target its brain already holds while that actor is
/// alive, and otherwise falls back to the nearest living actor it can see.
/// `last_seen` is zero while the target is in view; a pure perception has no
/// memory of its own, so once the target is out of sight it reports the age of
/// the newest confirmed contact between the two — the last damage event they
/// exchanged — or the whole match time when they have never exchanged fire.
pub fn perceive(world: &World, state: &GameState, bot: &Actor) -> BotPerception {
    let eye = bot.eye();

    // Targeting: the brain's target wins while it is alive, even out of sight;
    // otherwise take the nearest living actor with line of sight.
    let mut target = u32::MAX;
    let mut visible = false;
    if let Some(a) = bot
        .bot
        .as_ref()
        .and_then(|b| state.actor(b.target))
        .filter(|a| a.alive && a.id != bot.id)
    {
        target = a.id;
        visible = world.line_of_sight(eye, a.eye());
    }
    if target == u32::MAX {
        target = nearest_visible(world, state, bot);
        visible = target != u32::MAX;
    }

    let (target_pos, target_eye, distance) = match state.actor(target) {
        Some(a) => (a.pos, a.eye(), a.eye().dist(eye)),
        None => (Vec3::ZERO, Vec3::ZERO, 0.0),
    };

    // Item seeking: a hurt bot heads for the nearest health it can see.
    let mut item = None;
    if bot.health < HEALTH_SEEK {
        let mut best = f32::MAX;
        for (i, spawn) in state.items.iter().enumerate() {
            if !spawn.active || spawn.kind != ItemKind::Health {
                continue;
            }
            let d = spawn.pos.dist(bot.pos);
            if d > SEEK_RANGE || d >= best {
                continue;
            }
            if !world.line_of_sight(eye, spawn.pos) {
                continue;
            }
            best = d;
            item = Some((i as u32, spawn.pos));
        }
    }

    BotPerception {
        target,
        target_pos,
        target_eye,
        visible,
        distance,
        last_seen: if visible {
            0.0
        } else {
            seconds_since_contact(state, bot.id, target)
        },
        item,
        health_low: bot.health < HEALTH_SEEK,
        ammo_low: bot.weapon_ammo() <= AMMO_LOW,
    }
}

/// Update the bot's brain timers (reaction, retarget, strafe flip, jump).
/// Call once per tick before `think`.
///
/// Every random draw here comes from a generator seeded out of `state.rng` and
/// the bot's own wander phase, so the whole brain is a deterministic function
/// of the match seed.
pub fn tick_brain(bot: &mut Actor, state: &GameState, world: &World, dt: f32) {
    // Read the brain as it stands, then write the new one in a single pass at
    // the end so the whole tick is decided against one consistent snapshot.
    let snapshot = {
        let Some(brain) = bot.bot.as_ref() else {
            return;
        };
        if !bot.alive {
            return;
        }
        BotBrainSnapshot {
            reaction: brain.reaction,
            retarget: brain.retarget,
            target: brain.target,
            strafe: brain.strafe,
            strafe_time: brain.strafe_time,
            stand_off: brain.stand_off,
            retreat: brain.retreat,
            jump_time: brain.jump_time,
            aim_lock: brain.aim_lock,
        }
    };

    let mut rng = bot_rng(bot, state);
    let perception = perceive(world, state, bot);

    // Timers, counted down from the snapshot.
    let mut next = BotBrainSnapshot {
        reaction: (snapshot.reaction - dt).max(0.0),
        retarget: snapshot.retarget - dt,
        target: snapshot.target,
        strafe: snapshot.strafe,
        strafe_time: snapshot.strafe_time - dt,
        stand_off: snapshot.stand_off,
        retreat: (snapshot.retreat - dt).max(0.0),
        jump_time: snapshot.jump_time - dt,
        aim_lock: (snapshot.aim_lock - dt).max(0.0),
    };

    // Targeting: re-evaluate every `retarget` seconds.
    if next.retarget <= 0.0 {
        next.retarget = rng.range(RETARGET_MIN, RETARGET_MAX);
        let found = pick_target(world, state, bot);
        if found != next.target {
            next.target = found;
            // Reaction: hold fire for a moment after acquiring a target.
            next.reaction = rng.range(tuning::BOT_REACTION_MIN, tuning::BOT_REACTION_MAX);
            // A fresh lock is precise; the aim error grows back as it expires.
            next.aim_lock = AIM_LOCK;
            next.strafe = if rng.chance(0.5) { 1.0 } else { -1.0 };
            next.strafe_time = rng.range(STRAFE_MIN, STRAFE_MAX);
        }
    }

    // Strafe flip: turn the circling direction every `strafe_time` seconds.
    if next.strafe_time <= 0.0 {
        next.strafe = -next.strafe;
        next.strafe_time = rng.range(STRAFE_MIN, STRAFE_MAX);
    }

    // Jump timer: re-arm once the "jump now" window has gone by.
    if next.jump_time <= -JUMP_WINDOW {
        next.jump_time = rng.range(JUMP_MIN, JUMP_MAX);
    }

    // The stand-off distance follows the weapon the bot would use here.
    if perception.target != u32::MAX {
        let weapon = choose_weapon(bot, perception.distance, perception.visible);
        next.stand_off = stand_off_for(weapon);
    }

    // Retreat: hurt and the target is in the bot's face, so back away for a
    // while while still shooting.
    if bot.health < HEALTH_RETREAT
        && perception.target != u32::MAX
        && perception.distance < RETREAT_RANGE
        && next.retreat <= 0.0
    {
        next.retreat = rng.range(RETREAT_MIN, RETREAT_MAX);
    }

    if let Some(brain) = bot.bot.as_mut() {
        brain.reaction = next.reaction;
        brain.retarget = next.retarget;
        brain.target = next.target;
        brain.strafe = next.strafe;
        brain.strafe_time = next.strafe_time;
        brain.stand_off = next.stand_off;
        brain.retreat = next.retreat;
        brain.jump_time = next.jump_time;
        brain.aim_lock = next.aim_lock;
        // The wander phase doubles as this tick's random seed, so it always
        // moves; it is what keeps the draw stream uncorrelated between ticks.
        brain.wander += dt;
    }
}

/// The brain fields `tick_brain` decides, copied out so the tick can be worked
/// out against one snapshot and written back in one pass.
#[derive(Clone, Copy)]
struct BotBrainSnapshot {
    reaction: f32,
    retarget: f32,
    target: u32,
    strafe: f32,
    strafe_time: f32,
    stand_off: f32,
    retreat: f32,
    jump_time: f32,
    aim_lock: f32,
}

/// Decide one bot's input for this frame. Pure: it reads the world and the
/// state, and returns an `Input` plus the intent it chose.
///
/// The returned input drives the same `move_actor` the player uses, so the
/// bot air-strafes, steps up lips and rocket-jumps. It allocates nothing.
pub fn think(world: &World, state: &GameState, bot: &Actor, dt: f32) -> (Input, BotIntent) {
    let Some(brain) = bot.bot.as_ref() else {
        return (Input::neutral(), BotIntent::Idle);
    };
    if !bot.alive {
        return (Input::neutral(), BotIntent::Idle);
    }

    let mut input = Input::neutral();
    let perception = perceive(world, state, bot);

    // Nothing to fight: wander, sweeping the view to look for one.
    let Some(target) = state.actor(perception.target) else {
        input.yaw_delta = brain.wander.sin() * WANDER_TURN / tuning::MOUSE_SCALE;
        return (input, BotIntent::Idle);
    };

    let distance = perception.distance;
    let visible = perception.visible;

    // Weapon: the best one for this range. While retreating the bot sticks to
    // the close-in guns.
    let weapon = if brain.retreat > 0.0 {
        retreat_weapon(bot)
    } else {
        choose_weapon(bot, distance, visible)
    };
    input.weapon = weapon.index() as u32 + 1;

    // Aim at the target, leading it when the weapon fires a projectile. Out of
    // sight the bot tracks the last known position without the aim error.
    let aim = if visible {
        aim_at(bot, perception.target_eye, target.vel, dt)
    } else {
        (perception.target_eye - bot.eye()).normalized()
    };

    // Rocket jump: the target is high above and the bot carries a rocket, so
    // fire at the floor under its own feet and jump on the frame the rocket
    // would land.
    let mut rocket_jump = false;
    let above = perception.target_eye.z - bot.eye().z;
    if above > ROCKET_JUMP_RISE && bot.grounded && bot.ammo[WeaponId::Rocket.ammo().index()] > 0
    {
        if let Some((drop, _, _)) = world.ground_below(bot.hull_center(), bot.hull_half(), ROCKET_JUMP_PROBE)
        {
            let floor = Vec3::new(bot.pos.x, bot.pos.y, bot.pos.z - drop);
            let (yaw, pitch) = (floor - bot.eye()).normalized().to_angles();
            input.yaw_delta = wrap_angle(yaw - bot.yaw) / tuning::MOUSE_SCALE;
            input.pitch_delta = -(pitch - bot.pitch) / tuning::MOUSE_SCALE;
            rocket_jump = true;
            // The weapon system sets `fire_cooldown` when it fires, so a
            // running cooldown means a rocket is already in the air; jump once
            // the flight time to the floor has elapsed.
            let flight = drop / tuning::ROCKET_SPEED;
            if bot.fire_cooldown > 0.0
                && bot.fire_cooldown < WeaponId::Rocket.fire_rate() - flight
            {
                input.jump = true;
            }
        }
    }

    // Look. On the ground the view goes where the aim says; in the air the yaw
    // instead keeps the strafe direction perpendicular to the motion, which is
    // what makes a bot air-strafe, blended by its strafe skill.
    if !rocket_jump {
        let (want_yaw, want_pitch) = aim.to_angles();
        let vel_flat = Vec3::new(bot.vel.x, bot.vel.y, 0.0);
        if !bot.grounded && vel_flat.length() > 1.0 {
            let side = Vec3::new(-vel_flat.y, vel_flat.x, 0.0).normalized() * brain.strafe;
            let strafe_yaw = side.y.atan2(side.x);
            input.yaw_delta =
                wrap_angle(strafe_yaw - bot.yaw) * tuning::BOT_STRAFE_SKILL / tuning::MOUSE_SCALE;
        } else {
            input.yaw_delta = wrap_angle(want_yaw - bot.yaw) / tuning::MOUSE_SCALE;
        }
        input.pitch_delta = -(want_pitch - bot.pitch) / tuning::MOUSE_SCALE;
    }

    // Movement intent.
    let stand_off = brain.stand_off;
    let hurt_and_close = bot.health < HEALTH_RETREAT && distance < RETREAT_RANGE;
    let seeking = perception.item.is_some() && bot.health < HEALTH_SEEK;
    let intent = if hurt_and_close {
        BotIntent::Retreat
    } else if seeking {
        BotIntent::SeekItem
    } else if distance < stand_off * 0.6 {
        // Too close: back off.
        BotIntent::Retreat
    } else if distance > stand_off * 1.25 && weapon.projectile().is_none() {
        // Too far and the weapon is a hitscan: close in.
        BotIntent::Advance
    } else {
        BotIntent::Strafe
    };

    match intent {
        BotIntent::Advance => {
            input.forward = 1.0;
            input.right = brain.strafe;
        }
        BotIntent::Retreat => {
            input.forward = -1.0;
            input.right = brain.strafe;
        }
        // Hold the stand-off and circle; the view already faces the target, so
        // `right` is perpendicular to it.
        BotIntent::Strafe => {
            input.right = brain.strafe;
        }
        BotIntent::SeekItem => {
            if let Some((_, item_pos)) = perception.item {
                let dir = item_pos - bot.pos;
                let yaw = dir.y.atan2(dir.x);
                input.yaw_delta = wrap_angle(yaw - bot.yaw) / tuning::MOUSE_SCALE;
                input.forward = 1.0;
            }
        }
        BotIntent::Idle => {}
    }

    // Hop while moving, and jump when a lip blocks the path to the target.
    if bot.grounded
        && input.moves()
        && (brain.jump_time <= 0.0 || path_blocked_by_lip(world, bot, perception.target_eye))
    {
        input.jump = true;
    }

    // Trigger.
    input.attack = wants_to_fire(bot, &perception) || rocket_jump;

    (input, intent)
}

/// Pick the best weapon for a target at `distance` with the ammo the bot has.
///
/// Under 200 ups and in view the shotgun owns the room; behind cover a rocket
/// goes round the corner; 200..700 ups is rocket country, falling back to
/// grenade then blaster; over 700 ups and in view the railgun, falling back to
/// blaster. A weapon with no ammo for it is never chosen — when every weapon is
/// dry the blaster comes back as the last resort, and `wants_to_fire` then
/// keeps the trigger off.
pub fn choose_weapon(bot: &Actor, distance: f32, visible: bool) -> WeaponId {
    let loaded = |w: WeaponId| bot.ammo[w.ammo().index()] >= w.ammo_per_shot();

    // Close and in view: the shotgun.
    if distance < 200.0 && visible && loaded(WeaponId::Shotgun) {
        return WeaponId::Shotgun;
    }
    // Behind cover: a rocket goes round the corner.
    if !visible && loaded(WeaponId::Rocket) {
        return WeaponId::Rocket;
    }
    // Mid range: the rocket launcher, then the grenade launcher.
    if distance < 700.0 {
        if loaded(WeaponId::Rocket) {
            return WeaponId::Rocket;
        }
        if loaded(WeaponId::Grenade) {
            return WeaponId::Grenade;
        }
        return WeaponId::Blaster;
    }
    // Long and in view: the railgun.
    if visible && loaded(WeaponId::Rail) {
        return WeaponId::Rail;
    }
    WeaponId::Blaster
}

/// Build the aim direction at the target's eye, with skill-based error and
/// lead for moving targets.
///
/// Projectiles are led by `distance / projectile_speed`. The error is a
/// Gaussian spread scaled by `tuning::BOT_AIM_ERROR` at rest or
/// `tuning::BOT_AIM_ERROR_MOVING` on the move, and shrunk to a tenth of that
/// while the bot's aim lock is fresh. Each axis takes half the budget so the
/// total angular error never exceeds the tuned bound, and the result is
/// clamped to the target's visible direction by renormalising it.
pub fn aim_at(bot: &Actor, target_eye: Vec3, target_vel: Vec3, dt: f32) -> Vec3 {
    let eye = bot.eye();
    let to = target_eye - eye;
    let distance = to.length();
    if distance < 1e-3 {
        return bot.view_dir();
    }

    // Lead: a projectile takes time to arrive, so aim where the target will be.
    let mut point = target_eye;
    if let Some(kind) = bot.weapon.projectile() {
        point = point + target_vel * (distance / kind.speed());
    }
    let dir = (point - eye).normalized();

    // Skill error.
    let moving = Vec3::new(bot.vel.x, bot.vel.y, 0.0).length() > 1.0;
    let base = if moving {
        tuning::BOT_AIM_ERROR_MOVING
    } else {
        tuning::BOT_AIM_ERROR
    };
    let lock = bot
        .bot
        .as_ref()
        .map(|b| clamp(b.aim_lock / AIM_LOCK, 0.0, 1.0))
        .unwrap_or(0.0);
    let scale = base * (1.0 - (1.0 - AIM_LOCKED_SCALE) * lock);

    let mut rng = Rng::new(error_seed(bot, dt));
    let ex = gaussian(&mut rng).clamp(-1.0, 1.0) * scale * ERROR_AXIS;
    let ey = gaussian(&mut rng).clamp(-1.0, 1.0) * scale * ERROR_AXIS;

    // Rotate the aim direction by the error in the plane around it.
    let side = dir.cross(Vec3::Z);
    let side = if side.length_sq() < 1e-8 {
        bot.right_dir()
    } else {
        side.normalized()
    };
    let up = side.cross(dir).normalized();
    (dir + side * ex + up * ey).normalized()
}

/// True when the bot should fire this frame.
///
/// The bot needs a living target in view, its reaction to acquiring that
/// target spent, the weapon off cooldown and a round in the chamber.
pub fn wants_to_fire(bot: &Actor, perception: &BotPerception) -> bool {
    if !bot.alive || !bot.can_fire() {
        return false;
    }
    if !perception.visible || perception.target == u32::MAX {
        return false;
    }
    if bot.weapon_ammo() <= 0 {
        return false;
    }
    match bot.bot.as_ref() {
        // Reaction: hold fire until the bot has reacted to the target.
        Some(brain) => brain.reaction <= 0.0,
        None => true,
    }
}

/// The nearest living actor the bot can see.
fn nearest_visible(world: &World, state: &GameState, bot: &Actor) -> u32 {
    let eye = bot.eye();
    let mut best = u32::MAX;
    let mut best_dist = f32::MAX;
    for a in &state.actors {
        if a.id == bot.id || !a.alive {
            continue;
        }
        let d = a.eye().dist(eye);
        if d >= best_dist {
            continue;
        }
        if !world.line_of_sight(eye, a.eye()) {
            continue;
        }
        best_dist = d;
        best = a.id;
    }
    best
}

/// Pick a target: the nearest actor with line of sight, preferring the one that
/// has recently shot, or been shot by, this bot.
fn pick_target(world: &World, state: &GameState, bot: &Actor) -> u32 {
    let eye = bot.eye();
    let mut best = u32::MAX;
    let mut best_score = f32::MAX;
    for a in &state.actors {
        if a.id == bot.id || !a.alive {
            continue;
        }
        let d = a.eye().dist(eye);
        if !world.line_of_sight(eye, a.eye()) {
            continue;
        }
        // A bot that has just exchanged fire with us is the more interesting
        // fight, so it counts as half as far away.
        let score = if engaged_recently(state, bot.id, a.id) {
            d * 0.5
        } else {
            d
        };
        if score < best_score {
            best_score = score;
            best = a.id;
        }
    }
    best
}

/// True when the two actors have exchanged fire in the last moment.
fn engaged_recently(state: &GameState, a: u32, b: u32) -> bool {
    state
        .damage_events
        .iter()
        .any(|d| (d.victim == a && d.attacker == b) || (d.victim == b && d.attacker == a))
}

/// Seconds since the two actors last exchanged fire, or the whole match time
/// when they never have.
fn seconds_since_contact(state: &GameState, a: u32, b: u32) -> f32 {
    let mut newest = f32::NEG_INFINITY;
    for d in &state.damage_events {
        if (d.victim == a && d.attacker == b) || (d.victim == b && d.attacker == a) {
            newest = newest.max(d.time);
        }
    }
    if newest == f32::NEG_INFINITY {
        state.time
    } else {
        (state.time - newest).max(0.0)
    }
}

/// True when a low upward-facing lip blocks the shot at the target.
fn path_blocked_by_lip(world: &World, bot: &Actor, target_eye: Vec3) -> bool {
    let eye = bot.eye();
    let to = target_eye - eye;
    let len = to.length();
    if len < 1.0 {
        return false;
    }
    match world.trace_ray(&Ray::new(eye, to / len), len) {
        Some(hit) => {
            let rise = hit.pos.z - bot.pos.z;
            hit.normal.z > 0.3 && rise >= 0.0 && rise <= tuning::STEP_SIZE
        }
        None => false,
    }
}

/// The gun a retreating bot fights with: the shotgun, else the blaster.
fn retreat_weapon(bot: &Actor) -> WeaponId {
    if bot.ammo[WeaponId::Shotgun.ammo().index()] >= WeaponId::Shotgun.ammo_per_shot() {
        WeaponId::Shotgun
    } else {
        WeaponId::Blaster
    }
}

/// The stand-off distance a weapon wants, ups.
fn stand_off_for(weapon: WeaponId) -> f32 {
    match weapon {
        WeaponId::Shotgun => 140.0,
        WeaponId::Blaster => 260.0,
        WeaponId::Grenade => 320.0,
        WeaponId::Rocket => 380.0,
        WeaponId::Rail => 420.0,
    }
}

/// The random source for one bot's brain this tick.
///
/// `state.rng` is the match's entropy, but the brain only holds a shared
/// reference to it, so the generator is re-seeded from it every tick and mixed
/// with the bot's id, its wander phase and the match clock. The result is a
/// fresh, uncorrelated stream that still replays identically for a seed.
fn bot_rng(bot: &Actor, state: &GameState) -> Rng {
    let mut base = state.rng.clone();
    let entropy = base.next_u64();
    let phase = bot
        .bot
        .as_ref()
        .map(|b| b.wander.to_bits() as u64)
        .unwrap_or(0);
    Rng::new(mix(bot.id as u64, entropy ^ phase ^ (state.time.to_bits() as u64)))
}

/// The seed for one bot's aim error, so a fixed bot and a fixed clock give a
/// fixed error.
fn error_seed(bot: &Actor, dt: f32) -> u64 {
    let phase = bot
        .bot
        .as_ref()
        .map(|b| b.wander.to_bits() as u64)
        .unwrap_or(0);
    mix(bot.id as u64, phase ^ (dt.to_bits() as u64))
}

/// Split a 64-bit seed into two independent halves.
fn mix(id: u64, phase: u64) -> u64 {
    id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(phase.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        ^ 0xD6E8_FEB8_6659_FD93
}

/// One standard normal sample, by Box-Muller.
fn gaussian(rng: &mut Rng) -> f32 {
    let u1 = rng.f32().max(1e-6);
    let u2 = rng.f32();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::player::{BotBrain, move_actor};
    use crate::gfx::texture::TexId;
    use crate::world::box_brush;

    const DT: f32 = 1.0 / 60.0;

    /// A 2000x2000 floor at z = 0 with four walls around it.
    fn flat_world() -> World {
        World::new(vec![
            box_brush(
                Vec3::new(-1000.0, -1000.0, -64.0),
                Vec3::new(1000.0, 1000.0, 0.0),
                TexId::ConcreteFloor,
                0,
            ),
            box_brush(
                Vec3::new(-1064.0, -1064.0, 0.0),
                Vec3::new(1064.0, -1000.0, 256.0),
                TexId::ConcreteWall,
                1,
            ),
            box_brush(
                Vec3::new(-1064.0, 1000.0, 0.0),
                Vec3::new(1064.0, 1064.0, 256.0),
                TexId::ConcreteWall,
                2,
            ),
            box_brush(
                Vec3::new(-1064.0, -1000.0, 0.0),
                Vec3::new(-1000.0, 1000.0, 256.0),
                TexId::ConcreteWall,
                3,
            ),
            box_brush(
                Vec3::new(1000.0, -1000.0, 0.0),
                Vec3::new(1064.0, 1000.0, 256.0),
                TexId::ConcreteWall,
                4,
            ),
        ])
    }

    /// Two bots facing each other across the middle of the arena.
    fn two_bots() -> GameState {
        let mut state = GameState::new(&["alpha", "beta"], Vec::new(), 30, 600.0);
        state.actors[0].bot = Some(BotBrain::new());
        state.actors[0].pos = Vec3::new(-300.0, 0.0, 0.0);
        state.actors[0].grounded = true;
        state.actors[1].pos = Vec3::new(300.0, 0.0, 0.0);
        state.actors[1].grounded = true;
        state
    }

    /// One tick of the whole loop for one actor: brain, decision, movement and
    /// the weapon switch the decision asked for.
    fn drive(state: &mut GameState, world: &World, id: usize, dt: f32) -> Input {
        state.time += dt;
        // `tick_brain` wants the whole state and the bot at once, so the bot is
        // cloned out, ticked and written back.
        let mut bot = state.actors[id].clone();
        tick_brain(&mut bot, state, world, dt);
        state.actors[id] = bot;

        let snapshot = state.actors[id].clone();
        let (input, _intent) = think(world, state, &snapshot, dt);
        if input.weapon >= 1 && (input.weapon as usize) <= WeaponId::COUNT {
            state.actors[id].weapon = WeaponId::ALL[(input.weapon - 1) as usize];
        }
        move_actor(world, &mut state.actors[id], &input, dt);
        input
    }

    /// Angle between two directions, radians.
    fn angle_between(a: Vec3, b: Vec3) -> f32 {
        a.dot(b).clamp(-1.0, 1.0).acos()
    }

    /// The brain of an actor the test made into a bot.
    fn brain_of(bot: &Actor) -> &BotBrain {
        bot.bot.as_ref().expect("the actor is a bot")
    }

    /// The same, mutably.
    fn brain_mut(bot: &mut Actor) -> &mut BotBrain {
        bot.bot.as_mut().expect("the actor is a bot")
    }

    #[test]
    fn perceive_sees_a_target_in_the_open_and_loses_it_behind_a_wall() {
        let world = flat_world();
        let mut state = two_bots();
        // Let the brain acquire the target first, so the second half of the
        // test exercises the remembered target rather than the fallback.
        let mut bot = state.actors[0].clone();
        tick_brain(&mut bot, &state, &world, DT);

        let seen = perceive(&world, &state, &bot);
        assert_eq!(seen.target, 1);
        assert!(seen.visible, "the target should be in the open");
        assert!((seen.distance - 600.0).abs() < 1.0, "distance {}", seen.distance);
        assert_eq!(seen.last_seen, 0.0);
        assert_eq!(seen.target_eye, state.actors[1].eye());

        // A wall between the two eyes hides the target, but the bot still
        // remembers where it was.
        let mut walled = flat_world();
        walled.push(box_brush(
            Vec3::new(-32.0, -1000.0, 0.0),
            Vec3::new(32.0, 1000.0, 256.0),
            TexId::ConcreteWall,
            9,
        ));
        state.time = 2.5;
        let hidden = perceive(&walled, &state, &bot);
        assert_eq!(hidden.target, 1, "the brain keeps its target");
        assert!(!hidden.visible, "the wall should hide the target");
        assert_eq!(hidden.target_pos, state.actors[1].pos);
        // No fire has been exchanged, so the last sighting falls back to the
        // match clock.
        assert!((hidden.last_seen - 2.5).abs() < 1e-3, "last_seen {}", hidden.last_seen);
    }

    #[test]
    fn choose_weapon_matches_the_range_and_never_picks_dry_ammo() {
        let bot = Actor::new(1, "bot", Vec3::ZERO, true);
        assert_eq!(choose_weapon(&bot, 150.0, true), WeaponId::Shotgun);
        assert_eq!(choose_weapon(&bot, 400.0, true), WeaponId::Rocket);
        assert_eq!(choose_weapon(&bot, 900.0, true), WeaponId::Rail);
        // Behind cover the rocket goes round the corner.
        assert_eq!(choose_weapon(&bot, 150.0, false), WeaponId::Rocket);

        let mut no_shells = bot.clone();
        no_shells.ammo[WeaponId::Shotgun.ammo().index()] = 0;
        assert_eq!(choose_weapon(&no_shells, 150.0, true), WeaponId::Rocket);

        let mut no_rockets = bot.clone();
        no_rockets.ammo[WeaponId::Rocket.ammo().index()] = 0;
        assert_eq!(choose_weapon(&no_rockets, 400.0, true), WeaponId::Grenade);

        let mut no_slugs = bot.clone();
        no_slugs.ammo[WeaponId::Rail.ammo().index()] = 0;
        assert_eq!(choose_weapon(&no_slugs, 900.0, true), WeaponId::Blaster);

        // Every weapon dry: the blaster is the last resort.
        let mut dry = bot.clone();
        dry.ammo = [0; 5];
        assert_eq!(choose_weapon(&dry, 400.0, true), WeaponId::Blaster);
        assert_eq!(choose_weapon(&dry, 150.0, true), WeaponId::Blaster);
    }

    #[test]
    fn aim_at_stays_inside_the_aim_error_and_tightens_under_lock() {
        let mut bot = Actor::new(1, "bot", Vec3::ZERO, true);
        bot.grounded = true;
        let target_eye = Vec3::new(500.0, 120.0, 60.0);
        let true_dir = (target_eye - bot.eye()).normalized();

        brain_mut(&mut bot).aim_lock = 0.0;
        let loose = aim_at(&bot, target_eye, Vec3::ZERO, DT);
        let loose_err = angle_between(loose, true_dir);
        assert!(
            loose_err <= tuning::BOT_AIM_ERROR + 1e-4,
            "error {loose_err} over {:.4}",
            tuning::BOT_AIM_ERROR
        );

        brain_mut(&mut bot).aim_lock = AIM_LOCK;
        let locked = aim_at(&bot, target_eye, Vec3::ZERO, DT);
        let locked_err = angle_between(locked, true_dir);
        assert!(
            locked_err <= tuning::BOT_AIM_ERROR * AIM_LOCKED_SCALE + 1e-4,
            "locked error {locked_err}"
        );

        // The error is real, not a no-op: sweeping the seed phase moves the aim.
        let mut moved = false;
        for phase in 0..8 {
            let mut b = bot.clone();
            brain_mut(&mut b).aim_lock = 0.0;
            brain_mut(&mut b).wander = phase as f32 * 0.37;
            let aim = aim_at(&b, target_eye, Vec3::ZERO, DT);
            if angle_between(aim, true_dir) > 1e-4 {
                moved = true;
            }
        }
        assert!(moved, "aim_at never applied any error");
    }

    #[test]
    fn aim_at_leads_a_moving_target() {
        let mut bot = Actor::new(1, "bot", Vec3::ZERO, true);
        bot.grounded = true;
        bot.weapon = WeaponId::Rocket;
        let target_eye = Vec3::new(500.0, 0.0, 48.0);
        let target_vel = Vec3::new(0.0, 320.0, 0.0);

        let straight = (target_eye - bot.eye()).normalized();
        let aim = aim_at(&bot, target_eye, target_vel, DT);
        // Five hundred ups at a thousand ups per second is half a second of
        // lead, which slides the aim about a third of a radian ahead.
        let lead = 500.0 / tuning::ROCKET_SPEED;
        let expected = (320.0 * lead / 500.0).atan();
        let angled = angle_between(aim, straight);
        assert!(
            angled > expected * 0.5,
            "lead {angled} rad is short of {expected} rad"
        );
        assert!(aim.y > straight.y, "led the wrong way: {aim:?}");

        // A hitscan does not lead.
        let mut hitscan = bot.clone();
        hitscan.weapon = WeaponId::Rail;
        let flat = aim_at(&hitscan, target_eye, target_vel, DT);
        assert!(
            angle_between(flat, straight) < tuning::BOT_AIM_ERROR + 1e-4,
            "hitscan led by {}",
            angle_between(flat, straight)
        );
    }

    #[test]
    fn think_advances_when_far_and_retreats_when_hurt_and_close() {
        let world = flat_world();
        let mut state = two_bots();

        // Far apart with a hitscan in hand: close in.
        state.actors[0].pos = Vec3::new(-900.0, 0.0, 0.0);
        state.actors[1].pos = Vec3::new(900.0, 0.0, 0.0);
        let mut bot = state.actors[0].clone();
        tick_brain(&mut bot, &state, &world, DT);
        state.actors[0] = bot;
        let (_, intent) = think(&world, &state, &state.actors[0], DT);
        assert_eq!(intent, BotIntent::Advance, "far target should be closed on");

        // Close and hurt: back away.
        state.actors[0].pos = Vec3::new(-100.0, 0.0, 0.0);
        state.actors[1].pos = Vec3::new(100.0, 0.0, 0.0);
        state.actors[0].health = 20;
        let mut bot = state.actors[0].clone();
        tick_brain(&mut bot, &state, &world, DT);
        state.actors[0] = bot;
        let (_, intent) = think(&world, &state, &state.actors[0], DT);
        assert_eq!(intent, BotIntent::Retreat, "hurt and close should retreat");
    }

    #[test]
    fn think_drives_the_move_keys_for_every_intent_but_idle() {
        let world = flat_world();
        let mut state = two_bots();
        // Far, mid, hurt-and-close, and point blank.
        for (health, gap) in [(100, 1800.0), (100, 600.0), (20, 200.0), (100, 60.0)] {
            state.actors[0].health = health;
            state.actors[0].pos = Vec3::new(-gap * 0.5, 0.0, 0.0);
            state.actors[1].pos = Vec3::new(gap * 0.5, 0.0, 0.0);
            let mut bot = state.actors[0].clone();
            tick_brain(&mut bot, &state, &world, DT);
            state.actors[0] = bot;
            let (input, intent) = think(&world, &state, &state.actors[0], DT);
            assert_ne!(intent, BotIntent::Idle, "gap {gap} should be a fight");
            assert!(
                input.forward.abs() > 0.0 || input.right.abs() > 0.0,
                "{intent:?} at gap {gap} gave no movement"
            );
        }
    }

    #[test]
    fn a_driven_bot_stays_inside_the_walls_and_out_of_the_brushes() {
        let world = flat_world();
        let mut state = two_bots();
        let mut grounded = 0u32;
        let ticks = 600;
        for _ in 0..ticks {
            drive(&mut state, &world, 0, DT);
            let bot = &state.actors[0];
            grounded += u32::from(bot.grounded);
            assert!(
                !world.solid_at(bot.hull_center()),
                "inside a brush at {:?}",
                bot.pos
            );
            assert!(
                bot.pos.x.abs() < 985.0 && bot.pos.y.abs() < 985.0,
                "left the arena at {:?}",
                bot.pos
            );
            assert!(bot.pos.z.abs() < 64.0, "fell through the floor at {:?}", bot.pos);
        }
        let fraction = grounded as f32 / ticks as f32;
        assert!(
            fraction > 0.4,
            "airborne most of the time: {grounded}/{ticks}"
        );
    }

    #[test]
    fn two_bots_fight_and_the_target_loses_health() {
        let world = flat_world();
        let mut state = two_bots();
        state.actors[0].pos = Vec3::new(-400.0, 0.0, 0.0);
        state.actors[1].pos = Vec3::new(400.0, 0.0, 0.0);
        // Toughen both fighters so the duel runs the whole 1200 ticks instead
        // of ending on the first rocket and leaving the rest of the run idle.
        state.actors[0].health = 4000;
        state.actors[1].health = 4000;
        let start = state.actors[1].health;

        let mut shots = 0u32;
        let mut on_target = 0u32;
        for _ in 0..1200 {
            let shooter = drive(&mut state, &world, 0, DT);
            drive(&mut state, &world, 1, DT);

            // `combat.rs` is still a stub, so the weapon system is resolved
            // here: a shot that is on target and in range lands for the
            // weapon's damage, and the cooldown the real combat would set is
            // applied so the rate of fire is respected.
            if !shooter.attack {
                continue;
            }
            shots += 1;
            let mut gun = state.actors[0].clone();
            if !gun.can_fire() || gun.weapon_ammo() <= 0 {
                continue;
            }
            let to = state.actors[1].eye() - gun.eye();
            let range = to.length();
            let aimed = gun.view_dir().dot(to.normalized()) > 0.9;
            if aimed && range < 2000.0 && world.line_of_sight(gun.eye(), state.actors[1].eye()) {
                on_target += 1;
                state.actors[1].take_damage(
                    gun.weapon.damage() * gun.weapon.pellets() as f32,
                    gun.id,
                );
            }
            gun.ammo[gun.weapon.ammo().index()] -= gun.weapon.ammo_per_shot();
            gun.fire_cooldown = gun.weapon.fire_rate();
            state.actors[0] = gun;
        }

        assert!(shots > 5, "the bot barely fired: {shots} shots");
        assert!(on_target > 0, "no shot was ever on target");
        assert!(
            state.actors[1].health < start,
            "target health never dropped: {start} -> {}",
            state.actors[1].health
        );
        assert!(
            state.actors[0].alive && state.actors[1].alive,
            "the duel should still be running at tick 1200"
        );
    }

    #[test]
    fn tick_brain_flips_the_strafe_and_reacts_to_a_new_target() {
        let world = flat_world();
        let state = two_bots();
        let mut bot = state.actors[0].clone();

        tick_brain(&mut bot, &state, &world, DT);
        let brain = brain_of(&bot);
        assert_eq!(brain.target, 1, "should have acquired the other bot");
        assert!(
            brain.reaction > 0.0,
            "acquiring a target should cost reaction time"
        );
        let first_strafe = brain.strafe;
        let interval = brain.strafe_time;
        assert!(interval >= STRAFE_MIN && interval <= STRAFE_MAX, "interval {interval}");

        // Run the strafe timer out: the direction must flip inside it.
        let mut elapsed = 0.0;
        let mut flipped = false;
        for _ in 0..240 {
            tick_brain(&mut bot, &state, &world, DT);
            elapsed += DT;
            if brain_of(&bot).strafe != first_strafe {
                flipped = true;
                break;
            }
        }
        assert!(flipped, "the strafe direction never flipped");
        assert!(
            elapsed <= interval + 2.0 * DT,
            "flip took {elapsed}s against an interval of {interval}s"
        );

        // A new target resets the reaction timer.
        {
            let brain = brain_mut(&mut bot);
            brain.reaction = 0.0;
            brain.target = u32::MAX;
            brain.retarget = 0.0;
        }
        tick_brain(&mut bot, &state, &world, DT);
        assert_eq!(brain_of(&bot).target, 1);
        assert!(
            brain_of(&bot).reaction > 0.0,
            "a new target should reset the reaction"
        );
    }

    #[test]
    fn the_simulation_is_deterministic_for_a_seed() {
        fn run() -> [(Vec3, Vec3, f32); 2] {
            let world = flat_world();
            let mut state = two_bots();
            for _ in 0..600 {
                drive(&mut state, &world, 0, DT);
                drive(&mut state, &world, 1, DT);
            }
            [
                (state.actors[0].pos, state.actors[0].vel, state.actors[0].yaw),
                (state.actors[1].pos, state.actors[1].vel, state.actors[1].yaw),
            ]
        }
        let first = run();
        let second = run();
        assert_eq!(first, second, "the same seed diverged:\n{first:?}\n{second:?}");
    }

}
