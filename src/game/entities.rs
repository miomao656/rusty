//! Shared simulation state: actors, projectiles, item spawns, lights, particles,
//! decals and the event queues the HUD and the kill feed read from.

use crate::game::player::Actor;
use crate::game::tuning;
use crate::game::weapons::{AmmoId, ProjectileKind, WeaponId};
use crate::math::{Vec3, clamp};
use crate::rng::Rng;

/// What an item spawn grants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ItemKind {
    /// +25 health.
    Health,
    /// +25 armour.
    ArmorShard,
    /// +100 armour.
    ArmorMega,
    /// Ammo of a type.
    Ammo(AmmoId),
    /// Quad damage.
    Quad,
}

impl ItemKind {
    /// Respawn delay for this kind.
    pub fn respawn_time(self) -> f32 {
        match self {
            ItemKind::Health => tuning::HEALTH_RESPAWN,
            ItemKind::ArmorShard | ItemKind::ArmorMega => tuning::ARMOR_RESPAWN,
            ItemKind::Ammo(_) => tuning::AMMO_RESPAWN,
            ItemKind::Quad => tuning::QUAD_RESPAWN,
        }
    }

    /// Short label for the HUD pickup message.
    pub fn label(self) -> &'static str {
        match self {
            ItemKind::Health => "HEALTH",
            ItemKind::ArmorShard => "ARMOR",
            ItemKind::ArmorMega => "MEGA ARMOR",
            ItemKind::Ammo(a) => a.name(),
            ItemKind::Quad => "QUAD DAMAGE",
        }
    }

    /// Colour used for the pickup flash and the 3D item model.
    pub fn color(self) -> [f32; 3] {
        match self {
            ItemKind::Health => [0.9, 0.2, 0.2],
            ItemKind::ArmorShard => [0.2, 0.5, 0.95],
            ItemKind::ArmorMega => [0.3, 0.35, 1.0],
            ItemKind::Ammo(AmmoId::Slugs) => [0.8, 0.8, 0.3],
            ItemKind::Ammo(AmmoId::Shells) => [0.9, 0.5, 0.2],
            ItemKind::Ammo(AmmoId::Grenades) => [0.4, 0.8, 0.3],
            ItemKind::Ammo(AmmoId::Rockets) => [0.9, 0.3, 0.3],
            ItemKind::Ammo(AmmoId::Cells) => [0.3, 0.9, 0.9],
            ItemKind::Quad => [0.9, 0.85, 0.2],
        }
    }

    /// True when the item is an armour pickup.
    pub fn is_armor(self) -> bool {
        matches!(self, ItemKind::ArmorShard | ItemKind::ArmorMega)
    }
}

/// A placed item spawn point.
#[derive(Clone, Debug, PartialEq)]
pub struct ItemSpawn {
    pub kind: ItemKind,
    pub pos: Vec3,
    /// Seconds until this spawn is available again.
    pub timer: f32,
    /// True while the item is present in the world.
    pub active: bool,
    /// Bob phase so items spin and hover.
    pub phase: f32,
}

impl ItemSpawn {
    pub fn new(kind: ItemKind, pos: Vec3) -> ItemSpawn {
        ItemSpawn {
            kind,
            pos,
            timer: 0.0,
            active: true,
            phase: 0.0,
        }
    }

    /// Take the item; it goes dark for its respawn time.
    pub fn take(&mut self) {
        self.active = false;
        self.timer = self.kind.respawn_time();
    }

    /// Tick the respawn timer.
    pub fn tick(&mut self, dt: f32) {
        self.phase += dt;
        if !self.active {
            self.timer -= dt;
            if self.timer <= 0.0 {
                self.active = true;
                self.timer = 0.0;
            }
        }
    }
}

/// A travelling rocket or grenade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projectile {
    pub id: u32,
    pub kind: ProjectileKind,
    pub pos: Vec3,
    pub vel: Vec3,
    pub owner: u32,
    pub life: f32,
    pub damage: f32,
    pub bounces: u32,
    pub trail: f32,
}

/// A dynamic light: muzzle flash, explosion, item glow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    pub pos: Vec3,
    pub color: [f32; 3],
    pub radius: f32,
    /// Seconds remaining.
    pub time: f32,
    /// Seconds it started with, for the fade curve.
    pub max_time: f32,
}

/// A short-lived spark, smoke puff or debris chunk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    pub pos: Vec3,
    pub vel: Vec3,
    pub color: [f32; 3],
    pub life: f32,
    pub max_life: f32,
    pub size: f32,
    pub gravity: f32,
}

/// A scorch or bullet mark on a surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decal {
    pub pos: Vec3,
    pub normal: Vec3,
    pub size: f32,
    pub life: f32,
    pub max_life: f32,
}

/// One entry of the kill feed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KillEvent {
    pub attacker: u32,
    pub victim: u32,
    pub weapon: WeaponId,
    pub time: f32,
    pub quad: bool,
    pub self_kill: bool,
}

/// One entry of the damage indicator and damage numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DamageEvent {
    pub victim: u32,
    pub attacker: u32,
    pub amount: f32,
    /// Direction from the victim to the attacker, for the on-screen arrow.
    pub dir: Vec3,
    pub pos: Vec3,
    pub time: f32,
    pub quad: bool,
}

/// A centre-screen message with a lifetime.
#[derive(Clone, Debug, PartialEq)]
pub struct CenterMessage {
    pub text: String,
    pub time: f32,
    pub max_time: f32,
    pub color: [f32; 3],
}

/// Everything the simulation owns for one match.
pub struct GameState {
    pub actors: Vec<Actor>,
    pub projectiles: Vec<Projectile>,
    pub items: Vec<ItemSpawn>,
    pub lights: Vec<Light>,
    pub particles: Vec<Particle>,
    pub decals: Vec<Decal>,
    pub kills: Vec<KillEvent>,
    pub damage_events: Vec<DamageEvent>,
    pub messages: Vec<CenterMessage>,
    pub next_id: u32,
    /// Simulation time in seconds.
    pub time: f32,
    pub rng: Rng,
    /// Frag limit; the match ends when someone reaches it.
    pub frag_limit: i32,
    /// Seconds of match time remaining, counting down from the limit.
    pub time_limit: f32,
    /// True once the match has ended.
    pub finished: bool,
    /// Winner id, set when the match ends.
    pub winner: u32,
    /// Index of the actor the local client controls.
    pub local: u32,
}

impl GameState {
    /// A new match state with `bot_count` bots and the given item spawns.
    pub fn new(names: &[&str], items: Vec<ItemSpawn>, frag_limit: i32, time_limit: f32) -> GameState {
        let mut actors = Vec::with_capacity(names.len());
        for (i, name) in names.iter().enumerate() {
            actors.push(Actor::new(i as u32, name, Vec3::ZERO, i > 0));
        }
        GameState {
            actors,
            projectiles: Vec::new(),
            items,
            lights: Vec::new(),
            particles: Vec::new(),
            decals: Vec::new(),
            kills: Vec::new(),
            damage_events: Vec::new(),
            messages: Vec::new(),
            next_id: 1000,
            time: 0.0,
            rng: Rng::new(0x5eed_c0de),
            frag_limit,
            time_limit,
            finished: false,
            winner: u32::MAX,
            local: 0,
        }
    }

    pub fn actor(&self, id: u32) -> Option<&Actor> {
        self.actors.iter().find(|a| a.id == id)
    }

    pub fn actor_mut(&mut self, id: u32) -> Option<&mut Actor> {
        self.actors.iter_mut().find(|a| a.id == id)
    }

    pub fn local_actor(&self) -> &Actor {
        self.actors.iter().find(|a| a.id == self.local).unwrap_or(&self.actors[0])
    }

    pub fn local_actor_mut(&mut self) -> &mut Actor {
        let id = self.local;
        self.actors.iter_mut().find(|a| a.id == id).unwrap()
    }

    /// Living actors, in id order.
    pub fn alive(&self) -> Vec<&Actor> {
        self.actors.iter().filter(|a| a.alive).collect()
    }

    /// Spawn a projectile and return its id.
    pub fn spawn_projectile(&mut self, kind: ProjectileKind, pos: Vec3, vel: Vec3, owner: u32, damage: f32) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        self.projectiles.push(Projectile {
            id,
            kind,
            pos,
            vel,
            owner,
            life: tuning::PROJECTILE_LIFE,
            damage,
            bounces: 0,
            trail: 0.0,
        });
        id
    }

    /// Add a dynamic light.
    pub fn add_light(&mut self, pos: Vec3, color: [f32; 3], radius: f32, time: f32) {
        self.lights.push(Light {
            pos,
            color,
            radius,
            time,
            max_time: time,
        });
    }

    /// Add a particle.
    pub fn add_particle(&mut self, pos: Vec3, vel: Vec3, color: [f32; 3], life: f32, size: f32, gravity: f32) {
        self.particles.push(Particle {
            pos,
            vel,
            color,
            life,
            max_life: life,
            size,
            gravity,
        });
    }

    /// Add a burst of particles in a hemisphere around `normal`.
    pub fn add_burst(&mut self, pos: Vec3, normal: Vec3, count: usize, color: [f32; 3], speed: f32, life: f32, size: f32) {
        for _ in 0..count {
            let mut dir = self.rng.sphere_dir();
            if dir.dot(normal) < 0.0 {
                dir = dir - normal * 2.0 * dir.dot(normal);
            }
            let s = speed * self.rng.range(0.4, 1.0);
            let life_jitter = life * self.rng.range(0.6, 1.2);
            self.add_particle(pos, dir * s, color, life_jitter, size, 400.0);
        }
    }

    /// Add a decal.
    pub fn add_decal(&mut self, pos: Vec3, normal: Vec3, size: f32, life: f32) {
        self.decals.push(Decal {
            pos,
            normal,
            size,
            life,
            max_life: life,
        });
    }

    /// Push a centre-screen message.
    pub fn say(&mut self, text: &str, time: f32, color: [f32; 3]) {
        self.messages.push(CenterMessage {
            text: text.to_string(),
            time,
            max_time: time,
            color,
        });
    }

    /// Record a frag.
    pub fn record_kill(&mut self, attacker: u32, victim: u32, weapon: WeaponId, quad: bool) {
        let self_kill = attacker == victim;
        self.kills.push(KillEvent {
            attacker,
            victim,
            weapon,
            time: self.time,
            quad,
            self_kill,
        });
    }

    /// Record a damage event for the HUD.
    pub fn record_damage(&mut self, victim: u32, attacker: u32, amount: f32, dir: Vec3, pos: Vec3, quad: bool) {
        self.damage_events.push(DamageEvent {
            victim,
            attacker,
            amount,
            dir,
            pos,
            time: self.time,
            quad,
        });
    }

    /// Tick every timer-driven list and drop the expired entries.
    pub fn tick_effects(&mut self, dt: f32) {
        self.time += dt;

        for l in &mut self.lights {
            l.time -= dt;
        }
        self.lights.retain(|l| l.time > 0.0);

        for p in &mut self.particles {
            p.life -= dt;
            p.vel.z -= p.gravity * dt;
            p.pos = p.pos + p.vel * dt;
        }
        self.particles.retain(|p| p.life > 0.0);
        // Cap the particle count so a long match cannot grow without bound.
        if self.particles.len() > 2048 {
            let excess = self.particles.len() - 2048;
            self.particles.drain(0..excess);
        }

        for d in &mut self.decals {
            d.life -= dt;
        }
        self.decals.retain(|d| d.life > 0.0);
        if self.decals.len() > 256 {
            let excess = self.decals.len() - 256;
            self.decals.drain(0..excess);
        }

        for i in &mut self.items {
            i.tick(dt);
        }

        for m in &mut self.messages {
            m.time -= dt;
        }
        self.messages.retain(|m| m.time > 0.0);

        self.kills.retain(|k| self.time - k.time < 6.0);
        self.damage_events.retain(|d| self.time - d.time < 1.2);
    }

    /// Remove a projectile by id.
    pub fn remove_projectile(&mut self, id: u32) {
        self.projectiles.retain(|p| p.id != id);
    }

    /// Scoreboard rows, best first.
    pub fn scoreboard(&self) -> Vec<(u32, String, i32, i32, bool)> {
        let mut rows: Vec<(u32, String, i32, i32, bool)> = self
            .actors
            .iter()
            .map(|a| (a.id, a.name_str(), a.frags, a.deaths, a.id == self.local))
            .collect();
        rows.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.3.cmp(&b.3)));
        rows
    }

    /// Clamped fade for a light or particle, 0..1.
    pub fn fade(time: f32, max_time: f32) -> f32 {
        if max_time <= 0.0 {
            0.0
        } else {
            clamp(time / max_time, 0.0, 1.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::weapons::AmmoId;

    fn state() -> GameState {
        GameState::new(
            &["me", "bot1", "bot2"],
            vec![ItemSpawn::new(ItemKind::Health, Vec3::ZERO)],
            30,
            600.0,
        )
    }

    #[test]
    fn new_match_has_actors_and_a_local_player() {
        let s = state();
        assert_eq!(s.actors.len(), 3);
        assert_eq!(s.local, 0);
        assert!(s.actors[0].bot.is_none());
        assert!(s.actors[1].bot.is_some());
        assert_eq!(s.frag_limit, 30);
        assert!(!s.finished);
    }

    #[test]
    fn lookup_by_id_works() {
        let mut s = state();
        assert_eq!(s.actor(1).unwrap().name_str(), "bot1");
        assert!(s.actor(99).is_none());
        s.actor_mut(2).unwrap().health = 42;
        assert_eq!(s.actor(2).unwrap().health, 42);
        assert_eq!(s.local_actor().id, 0);
    }

    #[test]
    fn projectiles_get_unique_ids() {
        let mut s = state();
        let a = s.spawn_projectile(ProjectileKind::Rocket, Vec3::ZERO, Vec3::X, 0, 100.0);
        let b = s.spawn_projectile(ProjectileKind::Grenade, Vec3::ZERO, Vec3::X, 0, 100.0);
        assert_ne!(a, b);
        assert_eq!(s.projectiles.len(), 2);
        s.remove_projectile(a);
        assert_eq!(s.projectiles.len(), 1);
        assert_eq!(s.projectiles[0].id, b);
    }

    #[test]
    fn lights_particles_and_decals_expire() {
        let mut s = state();
        s.add_light(Vec3::ZERO, [1.0, 1.0, 1.0], 100.0, 0.1);
        s.add_particle(Vec3::ZERO, Vec3::Z, [1.0, 1.0, 1.0], 0.1, 2.0, 0.0);
        s.add_decal(Vec3::ZERO, Vec3::Z, 8.0, 0.1);
        assert_eq!(s.lights.len(), 1);
        for _ in 0..12 {
            s.tick_effects(0.02);
        }
        assert!(s.lights.is_empty());
        assert!(s.particles.is_empty());
        assert!(s.decals.is_empty());
    }

    #[test]
    fn particles_are_capped() {
        let mut s = state();
        for i in 0..3000 {
            s.add_particle(Vec3::new(i as f32, 0.0, 0.0), Vec3::ZERO, [1.0, 1.0, 1.0], 99.0, 1.0, 0.0);
        }
        s.tick_effects(0.001);
        assert!(s.particles.len() <= 2048, "{}", s.particles.len());
    }

    #[test]
    fn items_respawn_after_their_timer() {
        let mut s = state();
        s.items[0].take();
        assert!(!s.items[0].active);
        let t = ItemKind::Health.respawn_time();
        for _ in 0..((t * 60.0) as usize + 30) {
            s.tick_effects(1.0 / 60.0);
        }
        assert!(s.items[0].active, "item did not respawn after {t}s");
    }

    #[test]
    fn item_kinds_have_labels_and_colours() {
        for kind in [
            ItemKind::Health,
            ItemKind::ArmorShard,
            ItemKind::ArmorMega,
            ItemKind::Ammo(AmmoId::Slugs),
            ItemKind::Quad,
        ] {
            assert!(!kind.label().is_empty());
            assert!(kind.respawn_time() > 0.0);
            let c = kind.color();
            assert!(c.iter().all(|v| (0.0..=1.0).contains(v)));
        }
        assert!(ItemKind::ArmorMega.is_armor());
        assert!(!ItemKind::Health.is_armor());
    }

    #[test]
    fn kill_and_damage_events_are_recorded_and_expire() {
        let mut s = state();
        s.record_kill(0, 1, WeaponId::Rocket, true);
        s.record_damage(1, 0, 55.0, Vec3::X, Vec3::ZERO, true);
        assert_eq!(s.kills.len(), 1);
        assert!(s.kills[0].quad);
        assert_eq!(s.damage_events.len(), 1);
        for _ in 0..400 {
            s.tick_effects(0.02);
        }
        assert!(s.kills.is_empty());
        assert!(s.damage_events.is_empty());
    }

    #[test]
    fn scoreboard_sorts_by_frags() {
        let mut s = state();
        s.actors[2].frags = 10;
        s.actors[1].frags = 5;
        s.actors[0].frags = 7;
        let rows = s.scoreboard();
        assert_eq!(rows[0].0, 2);
        assert_eq!(rows[1].0, 0);
        assert_eq!(rows[2].0, 1);
        let local_row = rows.iter().find(|r| r.0 == 0).unwrap();
        assert!(local_row.4, "the local player is flagged");
        assert!(!rows[0].4, "a bot is not flagged as local");
    }

    #[test]
    fn messages_expire() {
        let mut s = state();
        s.say("QUAD DAMAGE!", 2.0, [1.0, 1.0, 0.0]);
        assert_eq!(s.messages.len(), 1);
        for _ in 0..130 {
            s.tick_effects(0.02);
        }
        assert!(s.messages.is_empty());
    }

    #[test]
    fn fade_is_clamped() {
        assert_eq!(GameState::fade(0.5, 1.0), 0.5);
        assert_eq!(GameState::fade(2.0, 1.0), 1.0);
        assert_eq!(GameState::fade(-1.0, 1.0), 0.0);
        assert_eq!(GameState::fade(1.0, 0.0), 0.0);
    }
}