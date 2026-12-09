//! Combat: hitscan traces, projectiles, explosions and the damage model.
//!
//! Every shot goes through [`try_fire`], which spends ammo, spawns either a
//! trace or a projectile, adds the muzzle light and queues the sound. Every
//! hit lands through [`apply_damage`], which applies the quad multiplier,
//! splits damage between armour and health, records the HUD events and handles
//! the kill.

use crate::game::entities::{GameState, ItemKind};
use crate::game::player::{Actor, move_actor};
use crate::game::sfx::Sfx;
use crate::game::tuning;
use crate::game::weapons::{WeaponId, ProjectileKind};
use crate::math::{Aabb, Ray, Vec3, clamp};
use crate::world::World;

/// What a shot hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HitReport {
    /// Actor id, or `u32::MAX` when only the world was hit.
    pub actor: u32,
    /// Distance along the ray.
    pub distance: f32,
    pub pos: Vec3,
    pub normal: Vec3,
    /// True when a solid surface was hit.
    pub world: bool,
}

impl HitReport {
    fn miss() -> HitReport {
        HitReport {
            actor: u32::MAX,
            distance: f32::INFINITY,
            pos: Vec3::ZERO,
            normal: Vec3::ZERO,
            world: false,
        }
    }
}

/// The axis-aligned hull of an actor, for ray tests.
pub fn actor_aabb(a: &Actor) -> Aabb {
    let h = a.pos.z + crate::game::player::hull_height(a.crouch_blend);
    Aabb::new(
        Vec3::new(a.pos.x - tuning::HULL_HALF_XY, a.pos.y - tuning::HULL_HALF_XY, a.pos.z),
        Vec3::new(a.pos.x + tuning::HULL_HALF_XY, a.pos.y + tuning::HULL_HALF_XY, h),
    )
}

/// Trace a ray against actors and the world, nearest first.
pub fn trace(world: &World, state: &GameState, ray: &Ray, max_t: f32, ignore: u32) -> HitReport {
    let mut best = HitReport::miss();

    if let Some(hit) = world.trace_ray(ray, max_t) {
        best = HitReport {
            actor: u32::MAX,
            distance: hit.fraction * max_t,
            pos: hit.pos,
            normal: hit.normal,
            world: true,
        };
    }

    for a in &state.actors {
        if a.id == ignore || !a.alive {
            continue;
        }
        let aabb = actor_aabb(a);
        if let Some((t, normal)) = aabb.ray_cast(ray, best.distance) {
            if t < best.distance {
                best = HitReport {
                    actor: a.id,
                    distance: t,
                    pos: ray.point_at(t),
                    normal,
                    world: false,
                };
            }
        }
    }

    best
}

/// Spread a direction by a cone half angle, deterministically from `rng_state`.
pub fn spread_dir(dir: Vec3, spread: f32, rng: &mut crate::rng::Rng) -> Vec3 {
    if spread <= 0.0 {
        return dir;
    }
    // Build an orthonormal basis around `dir`.
    let up = if dir.z.abs() > 0.99 { Vec3::X } else { Vec3::Z };
    let right = dir.cross(up).normalized();
    let up2 = right.cross(dir).normalized();
    let a = rng.range(0.0, std::f32::consts::PI * 2.0);
    let r = spread * rng.f32().sqrt();
    (dir + right * a.cos() * r + up2 * a.sin() * r).normalized()
}

/// Fire one weapon for one actor. Returns true when a shot went out.
pub fn try_fire(world: &World, state: &mut GameState, id: u32) -> bool {
    let Some(actor) = state.actor_mut(id) else {
        return false;
    };
    if !actor.can_fire() {
        return false;
    }
    let ammo_index = actor.weapon.ammo().index();
    if actor.ammo[ammo_index] < actor.weapon.ammo_per_shot() {
        // Out of ammo: fall back to the blaster if it has any.
        let fallback = WeaponId::Blaster;
        if actor.weapon != fallback && actor.ammo[fallback.ammo().index()] > 0 {
            actor.weapon = fallback;
        } else {
            return false;
        }
    }

    let weapon = actor.weapon;
    actor.ammo[ammo_index] -= weapon.ammo_per_shot();
    actor.fire_cooldown = weapon.fire_rate();
    actor.muzzle = tuning::MUZZLE_LIGHT_TIME;

    let eye = actor.eye();
    let base_dir = actor.view_dir();
    let muzzle_pos = eye + base_dir * 20.0 - Vec3::Z * 4.0;

    state.add_light(
        muzzle_pos,
        [1.0, 0.85, 0.5],
        180.0,
        tuning::MUZZLE_LIGHT_TIME,
    );

    match weapon.projectile() {
        Some(kind) => {
            let dir = spread_dir(base_dir, weapon.spread(), &mut state.rng);
            state.spawn_projectile(
                kind,
                muzzle_pos,
                dir * kind.speed(),
                id,
                weapon.damage(),
            );
        }
        None => {
            for _ in 0..weapon.pellets() {
                let dir = spread_dir(base_dir, weapon.spread(), &mut state.rng);
                hitscan(world, state, id, weapon, eye, dir);
            }
        }
    }

    true
}

/// One hitscan shot: trace, damage, sparks, decal and sound.
pub fn hitscan(world: &World, state: &mut GameState, shooter: u32, weapon: WeaponId, eye: Vec3, dir: Vec3) {
    let max_t = 4096.0;
    let hit = trace(world, state, &Ray::new(eye, dir), max_t, shooter);

    if hit.actor != u32::MAX {
        apply_damage(state, hit.actor, weapon.damage(), shooter, weapon, dir, hit.pos);
        state.add_burst(hit.pos, hit.normal, 6, [1.0, 0.8, 0.4], 180.0, 0.25, 1.6);
    } else if hit.world {
        state.add_burst(hit.pos, hit.normal, 5, [0.8, 0.8, 0.75], 140.0, 0.3, 1.2);
        state.add_decal(hit.pos + hit.normal * 0.5, hit.normal, 6.0, 20.0);
    }

    if weapon.beam() {
        // The railgun leaves a bright line through whatever it hit.
        let end = if hit.distance.is_finite() {
            hit.pos
        } else {
            eye + dir * max_t
        };
        for t in (0..12).map(|i| i as f32 / 12.0) {
            let p = eye.lerp(end, t);
            state.add_particle(p, Vec3::ZERO, [0.6, 0.9, 1.0], 0.25, 2.2, 0.0);
        }
    }
}

/// Apply damage to an actor, with the quad multiplier and armour split.
pub fn apply_damage(
    state: &mut GameState,
    victim: u32,
    amount: f32,
    attacker: u32,
    weapon: WeaponId,
    _dir: Vec3,
    pos: Vec3,
) {
    if amount <= 0.0 {
        return;
    }
    let Some(v) = state.actor(victim) else { return };
    if !v.alive {
        return;
    }
    let quad = state.actor(attacker).map_or(false, |a| a.quad > 0.0);
    let scaled = amount * if quad { tuning::QUAD_SCALE } else { 1.0 };
    let victim_pos = v.pos;

    let applied = {
        let v = state.actor_mut(victim).unwrap();
        let a = v.take_damage(scaled, attacker);
        v.last_damage = a;
        a
    };

    state.record_damage(victim, attacker, applied, (pos - victim_pos).normalized(), pos, quad);

    let killed = state.actor(victim).map_or(false, |a| !a.alive);
    if killed {
        if attacker != victim {
            if let Some(a) = state.actor_mut(attacker) {
                a.frags += 1;
            }
        }
        state.record_kill(attacker, victim, weapon, quad);
        let burst_pos = victim_pos + Vec3::Z * 24.0;
        state.add_burst(burst_pos, Vec3::Z, 24, [0.8, 0.15, 0.1], 260.0, 0.7, 2.4);
        state.add_light(burst_pos, [1.0, 0.3, 0.2], 260.0, 0.25);
    }
}

/// Splash damage and impulse from an explosion.
pub fn explode(
    world: &World,
    state: &mut GameState,
    pos: Vec3,
    radius: f32,
    damage: f32,
    impulse: f32,
    owner: u32,
    weapon: WeaponId,
) {
    state.add_light(pos, [1.0, 0.7, 0.35], radius * 2.2, tuning::EXPLOSION_LIGHT_TIME);
    state.add_burst(pos, Vec3::Z, 26, [1.0, 0.6, 0.25], 420.0, 0.5, 3.0);
    state.add_burst(pos, Vec3::Z, 14, [0.25, 0.25, 0.25], 160.0, 1.1, 5.0);
    state.add_decal(pos, Vec3::Z, radius * 0.35, 25.0);

    // Snapshot the candidate targets so the damage pass can mutate freely.
    let targets: Vec<(u32, Vec3)> = state
        .actors
        .iter()
        .filter(|a| a.alive)
        .map(|a| (a.id, a.hull_center()))
        .collect();

    for (id, center) in targets {
        let d = (center - pos).length();
        if d > radius + tuning::HULL_HALF_XY {
            continue;
        }
        let dir = (center - pos).normalized();
        let blocked = world.trace_ray(&Ray::new(pos, dir), d).is_some();
        if blocked {
            continue;
        }
        let falloff = clamp(1.0 - d / (radius + tuning::HULL_HALF_XY), 0.0, 1.0);
        let mut dmg = damage * falloff;
        if id == owner {
            dmg *= tuning::SELF_DAMAGE_SCALE;
        }
        if dmg > 0.0 {
            apply_damage(state, id, dmg, owner, weapon, dir, pos);
        }
        // Impulse: push the actor away, with an upward bias so rocket jumps work.
        if impulse > 0.0 {
            if let Some(actor) = state.actor_mut(id) {
                actor.vel = actor.vel + dir * impulse * falloff + Vec3::Z * impulse * falloff * 0.55;
                actor.grounded = false;
            }
        }
    }
}

/// Tick every projectile: move, collide, bounce or explode.
pub fn tick_projectiles(world: &World, state: &mut GameState, dt: f32) {
    let mut exploded: Vec<(Vec3, f32, f32, u32, WeaponId)> = Vec::new();
    let mut i = 0usize;

    while i < state.projectiles.len() {
        // Copy the projectile out so the loop can mutate the vector by index.
        let p = state.projectiles[i];
        let mut vel = p.vel;
        vel.z -= p.kind.gravity() * dt;

        let step = vel * dt;
        let step_len = step.length();
        if step_len < 1e-6 {
            i += 1;
            continue;
        }
        let dir = step / step_len;
        let ray = Ray::new(p.pos, dir);

        // Actors first: a direct hit stops the projectile.
        let mut hit_actor = u32::MAX;
        let mut hit_t = step_len;
        let mut hit_pos = p.pos + step;
        for a in &state.actors {
            if !a.alive || a.id == p.owner {
                continue;
            }
            let aabb = actor_aabb(a);
            if let Some((t, _)) = aabb.ray_cast(&ray, step_len) {
                if t < hit_t {
                    hit_t = t;
                    hit_actor = a.id;
                    hit_pos = ray.point_at(t);
                }
            }
        }

        let world_hit = world.trace_ray(&ray, step_len);
        let mut detonate = false;
        let mut detonate_pos = hit_pos;

        if hit_actor != u32::MAX {
            detonate = true;
        } else if let Some(wh) = world_hit {
            let t = wh.fraction * step_len;
            if t < hit_t {
                detonate_pos = wh.pos;
                if p.kind.bounces() > p.bounces {
                    // Bounce: reflect and keep going.
                    let reflected = dir.reflect(wh.normal) * tuning::GRENADE_BOUNCE;
                    state.projectiles[i].pos = wh.pos + wh.normal * (p.kind.radius() + 0.5);
                    state.projectiles[i].vel = reflected;
                    state.projectiles[i].bounces += 1;
                    state.projectiles[i].trail = 0.0;
                    state.add_burst(wh.pos, wh.normal, 3, [0.9, 0.8, 0.6], 90.0, 0.2, 1.0);
                    i += 1;
                    continue;
                }
                detonate = true;
            }
        }

        if !detonate {
            state.projectiles[i].pos = p.pos + step;
            state.projectiles[i].vel = vel;
            state.projectiles[i].life -= dt;
            state.projectiles[i].trail += dt;
            if state.projectiles[i].trail > 0.02 {
                state.projectiles[i].trail = 0.0;
                let color = match p.kind {
                    ProjectileKind::Rocket => [0.9, 0.7, 0.4],
                    ProjectileKind::Grenade => [0.5, 0.5, 0.45],
                };
                let pos = state.projectiles[i].pos;
                state.add_particle(pos, Vec3::ZERO, color, 0.18, 2.0, 0.0);
            }
            i += 1;
            continue;
        }

        let weapon = match p.kind {
            ProjectileKind::Rocket => WeaponId::Rocket,
            ProjectileKind::Grenade => WeaponId::Grenade,
        };
        exploded.push((detonate_pos, p.kind.radius(), p.damage, p.owner, weapon));
        state.projectiles.remove(i);
    }

    for (pos, radius, damage, owner, weapon) in exploded {
        let (splash, splash_radius) = weapon
            .splash()
            .unwrap_or((damage, tuning::EXPLOSION_RADIUS));
        explode(
            world,
            state,
            pos,
            splash_radius.max(radius),
            splash,
            weapon.impulse(),
            owner,
            weapon,
        );
    }

    state.projectiles.retain(|p| p.life > 0.0);
}

/// Fall damage for an actor that just landed at `speed` ups.
pub fn fall_damage(state: &mut GameState, id: u32, speed: f32) -> f32 {
    if speed <= tuning::FALL_DAMAGE_MIN_SPEED {
        return 0.0;
    }
    let damage = (speed - tuning::FALL_DAMAGE_MIN_SPEED) * tuning::FALL_DAMAGE_SCALE;
    if damage <= 0.0 {
        return 0.0;
    }
    apply_damage(state, id, damage, id, WeaponId::Blaster, Vec3::Z, state.actor(id).map_or(Vec3::ZERO, |a| a.pos));
    damage
}

/// Pick up every item the actor is touching. Returns the labels taken, for the HUD.
pub fn pick_up_items(_world: &World, state: &mut GameState, id: u32) -> Vec<&'static str> {
    let mut taken = Vec::new();
    let Some(actor) = state.actor(id) else {
        return taken;
    };
    if !actor.alive {
        return taken;
    }
    let center = actor.hull_center();

    for i in 0..state.items.len() {
        let (kind, pos, active) = {
            let s = &state.items[i];
            (s.kind, s.pos, s.active)
        };
        if !active {
            continue;
        }
        if pos.dist_sq(center) > tuning::PICKUP_RADIUS.powi(2) {
            continue;
        }

        let mut got = false;
        match kind {
            ItemKind::Health => {
                if let Some(a) = state.actor_mut(id) {
                    if a.health < tuning::MAX_HEALTH {
                        a.heal(25);
                        got = true;
                    }
                }
            }
            ItemKind::ArmorShard | ItemKind::ArmorMega => {
                let amount = if matches!(kind, ItemKind::ArmorMega) { 100 } else { 25 };
                if let Some(a) = state.actor_mut(id) {
                    if a.armor < tuning::MAX_ARMOR {
                        a.grant_armor(amount);
                        got = true;
                    }
                }
            }
            ItemKind::Ammo(ammo) => {
                let idx = ammo.index();
                if let Some(a) = state.actor_mut(id) {
                    if a.ammo[idx] < tuning::MAX_AMMO[idx] {
                        a.give_ammo(ammo, tuning::AMMO_PICKUP[idx]);
                        got = true;
                    }
                }
            }
            ItemKind::Quad => {
                if let Some(a) = state.actor_mut(id) {
                    a.grant_quad(tuning::QUAD_TIME);
                    got = true;
                }
            }
        }

        if got {
            state.items[i].take();
            taken.push(kind.label());
            state.add_light(pos, kind.color(), 140.0, 0.2);
        }
    }

    taken
}

/// Move every actor one tick: bots think, everyone moves, effects tick.
pub fn tick_actors(world: &World, state: &mut GameState, dt: f32, inputs: &[(u32, crate::game::player::Input)]) {
    for (id, input) in inputs {
        let (landed, speed) = {
            let Some(actor) = state.actor_mut(*id) else {
                continue;
            };
            if !actor.alive {
                continue;
            }
            let was_grounded = actor.grounded;
            let before_z = actor.vel.z;
            move_actor(world, actor, input, dt);
            (!was_grounded && actor.grounded, (-before_z).max(0.0))
        };
        if landed {
            fall_damage(state, *id, speed);
            if speed > 200.0 {
                if let Some(a) = state.actor(*id) {
                    let pos = a.pos;
                    state.add_burst(pos, Vec3::Z, 4, [0.6, 0.6, 0.55], 60.0, 0.3, 1.4);
                }
            }
        }
    }
}

/// Sound events the frame produced, drained by the audio layer.
#[derive(Clone, Debug, Default)]
pub struct SoundQueue {
    pub events: Vec<(Sfx, Vec3, f32)>,
}

impl SoundQueue {
    pub fn push(&mut self, sfx: Sfx, pos: Vec3, gain: f32) {
        self.events.push((sfx, pos, gain));
    }
    pub fn drain(&mut self) -> Vec<(Sfx, Vec3, f32)> {
        std::mem::take(&mut self.events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::player::Actor;
    use crate::gfx::texture::TexId;
    use crate::world::box_brush;

    fn arena() -> World {
        World::new(vec![box_brush(
            Vec3::new(-2000.0, -2000.0, -64.0),
            Vec3::new(2000.0, 2000.0, 0.0),
            TexId::ConcreteFloor,
            0,
        )])
    }

    fn state() -> GameState {
        let mut s = GameState::new(&["me", "foe"], vec![], 30, 600.0);
        s.actors[0].pos = Vec3::new(0.0, 0.0, 0.0);
        s.actors[1].pos = Vec3::new(300.0, 0.0, 0.0);
        s.actors[0].grounded = true;
        s.actors[1].grounded = true;
        s
    }

    #[test]
    fn actor_hull_is_a_box_at_the_feet() {
        let mut a = Actor::new(1, "x", Vec3::new(10.0, 20.0, 100.0), false);
        let b = actor_aabb(&a);
        assert_eq!(b.min, Vec3::new(-6.0, 4.0, 100.0));
        assert_eq!(b.max, Vec3::new(26.0, 36.0, 156.0));
        a.crouch_blend = 1.0;
        let c = actor_aabb(&a);
        assert!((c.max.z - 132.0).abs() < 0.01);
    }

    #[test]
    fn trace_hits_an_actor_before_the_world() {
        let w = arena();
        let mut s = state();
        let ray = Ray::new(Vec3::new(0.0, 0.0, 30.0), Vec3::X);
        let hit = trace(&w, &s, &ray, 1000.0, 0);
        assert_eq!(hit.actor, 1);
        assert!((hit.distance - 284.0).abs() < 1.0, "d = {}", hit.distance);
        assert!(!hit.world);
    }

    #[test]
    fn trace_hits_the_floor_and_ignores_the_shooter() {
        let w = arena();
        let s = state();
        let down = Ray::new(Vec3::new(0.0, 0.0, 100.0), Vec3::Z * -1.0);
        let hit = trace(&w, &s, &down, 500.0, 0);
        assert!(hit.world);
        assert_eq!(hit.actor, u32::MAX);
        assert!((hit.pos.z).abs() < 0.01);

        // Ignoring actor 1 means a ray through both reports actor 0.
        let through = Ray::new(Vec3::new(-100.0, 0.0, 30.0), Vec3::X);
        let hit2 = trace(&w, &s, &through, 1000.0, 0);
        assert_eq!(hit2.actor, 1);
        let hit3 = trace(&w, &s, &through, 1000.0, 1);
        assert_eq!(hit3.actor, 0);
    }

    #[test]
    fn try_fire_spends_ammo_and_sets_a_cooldown() {
        let w = arena();
        let mut s = state();
        let before = s.actors[0].ammo[4];
        assert!(try_fire(&w, &mut s, 0));
        assert_eq!(s.actors[0].ammo[4], before - 1);
        assert!(s.actors[0].fire_cooldown > 0.0);
        assert!(s.actors[0].muzzle > 0.0);
        assert!(!s.lights.is_empty());
        // The cooldown blocks the next shot.
        assert!(!try_fire(&w, &mut s, 0));
    }

    #[test]
    fn try_fire_with_no_ammo_falls_back_or_fails() {
        let w = arena();
        let mut s = state();
        s.actors[0].weapon = WeaponId::Rail;
        s.actors[0].ammo[0] = 0;
        s.actors[0].ammo[4] = 5;
        assert!(try_fire(&w, &mut s, 0));
        assert_eq!(s.actors[0].weapon, WeaponId::Blaster);

        let mut s2 = state();
        s2.actors[0].weapon = WeaponId::Rail;
        s2.actors[0].ammo[0] = 0;
        s2.actors[0].ammo[4] = 0;
        assert!(!try_fire(&w, &mut s2, 0));
    }

    #[test]
    fn shotgun_fires_many_pellets() {
        let w = arena();
        let mut s = state();
        s.actors[0].weapon = WeaponId::Shotgun;
        s.actors[0].pos = Vec3::ZERO;
        s.actors[1].pos = Vec3::new(60.0, 0.0, 0.0);
        s.actors[1].health = 500;
        s.actors[1].armor = 0;
        assert!(try_fire(&w, &mut s, 0));
        // Some pellets hit the close target.
        assert!(!s.damage_events.is_empty());
        let total: f32 = s.damage_events.iter().map(|d| d.amount).sum();
        assert!(total > 20.0, "shotgun only did {total}");
    }

    #[test]
    fn rocket_travels_and_explodes() {
        let w = arena();
        let mut s = state();
        s.actors[0].weapon = WeaponId::Rocket;
        s.actors[0].pos = Vec3::ZERO;
        s.actors[0].yaw = 0.0;
        s.actors[0].pitch = 0.0;
        s.actors[1].pos = Vec3::new(400.0, 0.0, 0.0);
        assert!(try_fire(&w, &mut s, 0));
        assert_eq!(s.projectiles.len(), 1);
        let id = s.projectiles[0].id;
        // Fly for half a second: 1000 ups/s covers 500 ups.
        for _ in 0..30 {
            tick_projectiles(&w, &mut s, 1.0 / 60.0);
        }
        assert!(s.projectiles.is_empty(), "rocket still alive");
        assert!(!s.lights.is_empty(), "no explosion light");
        let _ = id;
    }

    #[test]
    fn explosion_does_splash_damage_with_falloff() {
        let w = arena();
        let mut s = state();
        s.actors[0].pos = Vec3::ZERO;
        s.actors[1].pos = Vec3::new(80.0, 0.0, 0.0);
        s.actors[1].health = 200;
        s.actors[1].armor = 0;
        explode(&w, &mut s, Vec3::ZERO, tuning::EXPLOSION_RADIUS, 100.0, 0.0, 0, WeaponId::Rocket);
        let d = s.damage_events.iter().find(|e| e.victim == 1).unwrap();
        assert!(d.amount > 30.0 && d.amount < 100.0, "falloff damage {}", d.amount);
    }

    #[test]
    fn explosion_pushes_and_can_rocket_jump() {
        let w = arena();
        let mut s = state();
        s.actors[0].pos = Vec3::ZERO;
        s.actors[0].grounded = true;
        explode(
            &w,
            &mut s,
            Vec3::new(0.0, 0.0, 2.0),
            tuning::EXPLOSION_RADIUS,
            0.0,
            tuning::EXPLOSION_IMPULSE,
            0,
            WeaponId::Rocket,
        );
        let a = &s.actors[0];
        assert!(a.vel.z > 100.0, "no upward impulse: {}", a.vel.z);
        assert!(!a.grounded, "should be airborne");
    }

    #[test]
    fn explosion_is_blocked_by_a_wall() {
        let mut w = arena();
        w.push(box_brush(
            Vec3::new(40.0, -200.0, 0.0),
            Vec3::new(60.0, 200.0, 200.0),
            TexId::ConcreteWall,
            1,
        ));
        let mut s = state();
        s.actors[0].pos = Vec3::ZERO;
        s.actors[1].pos = Vec3::new(120.0, 0.0, 0.0);
        s.actors[1].health = 200;
        explode(&w, &mut s, Vec3::ZERO, tuning::EXPLOSION_RADIUS, 100.0, 0.0, 0, WeaponId::Rocket);
        assert!(
            s.damage_events.iter().all(|e| e.victim != 1),
            "splash went through the wall"
        );
    }

    #[test]
    fn quad_damage_triples_outgoing_damage() {
        let w = arena();
        let mut s = state();
        s.actors[0].pos = Vec3::ZERO;
        s.actors[0].yaw = 0.0;
        s.actors[1].pos = Vec3::new(200.0, 0.0, 0.0);
        s.actors[1].health = 500;
        s.actors[1].armor = 0;

        s.actors[0].weapon = WeaponId::Rail;
        s.actors[0].ammo[0] = 10;
        try_fire(&w, &mut s, 0);
        let plain: f32 = s.damage_events.iter().map(|d| d.amount).sum();

        let mut s2 = state();
        s2.actors[0].pos = Vec3::ZERO;
        s2.actors[0].yaw = 0.0;
        s2.actors[0].grant_quad(30.0);
        s2.actors[1].pos = Vec3::new(200.0, 0.0, 0.0);
        s2.actors[1].health = 500;
        s2.actors[1].armor = 0;
        s2.actors[0].weapon = WeaponId::Rail;
        s2.actors[0].ammo[0] = 10;
        try_fire(&w, &mut s2, 0);
        let quad: f32 = s2.damage_events.iter().map(|d| d.amount).sum();

        assert!(plain > 0.0);
        assert!(
            (quad / plain - tuning::QUAD_SCALE).abs() < 0.2,
            "quad ratio {} vs {}",
            quad / plain,
            tuning::QUAD_SCALE
        );
    }

    #[test]
    fn kills_credit_the_attacker_and_record_the_feed() {
        let w = arena();
        let mut s = state();
        s.actors[0].pos = Vec3::ZERO;
        s.actors[0].yaw = 0.0;
        s.actors[1].pos = Vec3::new(200.0, 0.0, 0.0);
        s.actors[1].health = 10;
        s.actors[1].armor = 0;
        s.actors[0].weapon = WeaponId::Rail;
        s.actors[0].ammo[0] = 10;
        try_fire(&w, &mut s, 0);
        assert!(!s.actors[1].alive);
        assert_eq!(s.actors[0].frags, 1);
        assert_eq!(s.actors[1].deaths, 1);
        assert_eq!(s.kills.len(), 1);
        assert_eq!(s.kills[0].attacker, 0);
        assert_eq!(s.kills[0].victim, 1);
    }

    #[test]
    fn self_kill_does_not_credit_a_frag() {
        let w = arena();
        let mut s = state();
        s.actors[0].pos = Vec3::ZERO;
        s.actors[1].pos = Vec3::new(900.0, 0.0, 0.0);
        explode(&w, &mut s, Vec3::ZERO, 200.0, 500.0, 0.0, 0, WeaponId::Rocket);
        assert!(!s.actors[0].alive);
        assert_eq!(s.actors[0].frags, 0);
        assert_eq!(s.kills.len(), 1);
        assert!(s.kills[0].self_kill);
    }

    #[test]
    fn grenades_bounce_then_explode() {
        let w = arena();
        let mut s = state();
        s.actors[0].weapon = WeaponId::Grenade;
        s.actors[0].pos = Vec3::ZERO;
        s.actors[0].yaw = 0.0;
        s.actors[0].pitch = 0.4;
        s.actors[1].pos = Vec3::new(1500.0, 0.0, 0.0);
        assert!(try_fire(&w, &mut s, 0));
        let mut bounced = false;
        for _ in 0..200 {
            tick_projectiles(&w, &mut s, 1.0 / 60.0);
            if let Some(p) = s.projectiles.first() {
                if p.bounces > 0 {
                    bounced = true;
                }
            }
            if s.projectiles.is_empty() {
                break;
            }
        }
        assert!(bounced, "grenade never bounced");
        assert!(s.projectiles.is_empty(), "grenade never exploded");
    }

    #[test]
    fn fall_damage_starts_above_the_threshold() {
        let mut s = state();
        s.actors[0].health = 200;
        let none = fall_damage(&mut s, 0, tuning::FALL_DAMAGE_MIN_SPEED - 10.0);
        assert_eq!(none, 0.0);
        assert_eq!(s.actors[0].health, 200);
        let some = fall_damage(&mut s, 0, 1200.0);
        assert!(some > 0.0);
        assert!(s.actors[0].health < 200);
    }

    #[test]
    fn items_are_taken_on_touch_and_go_on_cooldown() {
        let w = arena();
        let mut s = GameState::new(
            &["me"],
            vec![
                crate::game::entities::ItemSpawn::new(ItemKind::Health, Vec3::new(0.0, 0.0, 24.0)),
                crate::game::entities::ItemSpawn::new(ItemKind::Quad, Vec3::new(0.0, 20.0, 24.0)),
            ],
            30,
            600.0,
        );
        s.actors[0].pos = Vec3::ZERO;
        s.actors[0].health = 50;
        let taken = pick_up_items(&w, &mut s, 0);
        assert!(taken.contains(&"HEALTH"));
        assert!(taken.contains(&"QUAD DAMAGE"));
        assert_eq!(s.actors[0].health, 75);
        assert!(s.actors[0].quad > 0.0);
        assert!(!s.items[0].active);
        assert!(!s.items[1].active);
        // Taking again does nothing while they are dark.
        assert!(pick_up_items(&w, &mut s, 0).is_empty());
    }

    #[test]
    fn spread_is_bounded_by_the_cone() {
        let mut rng = crate::rng::Rng::new(1);
        let dir = Vec3::X;
        for _ in 0..500 {
            let d = spread_dir(dir, 0.1, &mut rng);
            assert!((d.length() - 1.0).abs() < 1e-3);
            let angle = d.dot(dir).acos();
            assert!(angle < 0.13, "angle {angle} outside the cone");
        }
        // Zero spread is exact.
        let d = spread_dir(dir, 0.0, &mut rng);
        assert_eq!(d, dir);
    }

    #[test]
    fn tick_actors_moves_and_lands() {
        let w = arena();
        let mut s = state();
        s.actors[0].pos = Vec3::new(0.0, 0.0, 300.0);
        s.actors[0].grounded = false;
        let input = crate::game::player::Input::neutral();
        for _ in 0..120 {
            tick_actors(&w, &mut s, 1.0 / 60.0, &[(0, input)]);
        }
        assert!(s.actors[0].grounded);
        assert!((s.actors[0].pos.z).abs() < 1.0);
    }

    #[test]
    fn sound_queue_drains() {
        let mut q = SoundQueue::default();
        q.push(Sfx::Blaster, Vec3::ZERO, 1.0);
        q.push(Sfx::Hit, Vec3::X, 0.5);
        assert_eq!(q.events.len(), 2);
        let drained = q.drain();
        assert_eq!(drained.len(), 2);
        assert!(q.events.is_empty());
    }
}