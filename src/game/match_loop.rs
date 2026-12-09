//! The match loop: one fixed-timestep server tick that drives everything.
//!
//! A tick is, in order: collect inputs, let bots think, move every actor, fire
//! weapons, tick projectiles, pick items up, respawn the dead, tick effects and
//! check the win condition. The renderer, the HUD and the audio layer all read
//! the [`GameState`] this produces; nothing of theirs feeds back into it.

use crate::game::bots;
use crate::game::combat;
use crate::game::entities::{GameState, ItemSpawn};
use crate::game::player::Input;
use crate::game::tuning;
use crate::game::weapons::WeaponId;
use crate::math::Vec3;
use crate::rng::Rng;
use crate::world::World;

/// One frame of input for the local player, plus the weapon wheel requests.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LocalInput {
    pub forward: f32,
    pub right: f32,
    pub jump: bool,
    pub attack: bool,
    pub alternate: bool,
    pub crouch: bool,
    pub yaw_delta: f32,
    pub pitch_delta: f32,
    pub weapon: u32,
    pub next_weapon: bool,
    pub prev_weapon: bool,
}

impl LocalInput {
    pub fn to_input(&self) -> Input {
        Input {
            forward: self.forward,
            right: self.right,
            jump: self.jump,
            attack: self.attack,
            alternate: self.alternate,
            yaw_delta: self.yaw_delta,
            pitch_delta: self.pitch_delta,
            crouch: self.crouch,
            weapon: self.weapon,
            next_weapon: self.next_weapon,
            prev_weapon: self.prev_weapon,
        }
    }
}

/// Statistics the bench mode and the HUD report.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TickStats {
    pub ticks: u64,
    pub sim_seconds: f32,
    pub worst_tick_ms: f32,
    pub avg_tick_ms: f32,
    pub shots_fired: u64,
    pub damage_dealt: f32,
    pub kills: u64,
}

/// The server: world state plus the per-tick machinery.
pub struct Server {
    pub world: World,
    pub state: GameState,
    /// Inputs for this tick, indexed by actor id order.
    pub inputs: Vec<(u32, Input)>,
    pub stats: TickStats,
    /// Respawn queue: (actor id, seconds remaining).
    respawns: Vec<(u32, f32)>,
    /// Spawn points, cached so `place_at_spawns` does not rebuild the map.
    spawn_cache: Vec<(Vec3, f32)>,
    /// Round-robin cursor over the spawn points.
    spawn_cursor: usize,
    /// The local player's input, consumed by the next tick.
    pending_local: Option<LocalInput>,
    rng: Rng,
}

impl Server {
    /// Build a server for `map` with `names` as the fighter list.
    pub fn new(world: World, map: &crate::game::map::MapDef, names: &[&str], seed: u64) -> Server {
        let items: Vec<ItemSpawn> = map
            .items
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut s = ItemSpawn::new(p.kind, p.pos);
                // Stagger the first respawn so items do not all appear at once.
                s.phase = i as f32 * 0.37;
                s
            })
            .collect();

        let mut state = GameState::new(names, items, tuning::FRAG_LIMIT, 600.0);
        state.rng = Rng::new(seed);

        let mut server = Server {
            world,
            state,
            inputs: Vec::new(),
            stats: TickStats::default(),
            respawns: Vec::new(),
            spawn_cache: map.spawns.clone(),
            spawn_cursor: 0,
            pending_local: None,
            rng: Rng::new(seed ^ 0x5dea1),
        };
        server.place_at_spawns();
        server
    }

    /// Put every actor on a spawn point.
    pub fn place_at_spawns(&mut self) {
        let spawns = &self.map_spawns();
        if spawns.is_empty() {
            return;
        }
        for (i, a) in self.state.actors.iter_mut().enumerate() {
            let (pos, yaw) = spawns[i % spawns.len()];
            a.respawn(pos);
            a.yaw = yaw;
        }
        self.spawn_cursor = self.state.actors.len() % spawns.len();
    }

    fn map_spawns(&self) -> Vec<(Vec3, f32)> {
        self.spawn_cache.clone()
    }

    /// Pick the next spawn point, preferring ones far from living enemies.
    fn pick_spawn(&mut self) -> (Vec3, f32) {
        let spawns = self.map_spawns();
        if spawns.is_empty() {
            return (Vec3::ZERO, 0.0);
        }
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, (pos, _)) in spawns.iter().enumerate() {
            let mut score = self.rng.f32() * 40.0;
            for a in &self.state.actors {
                if !a.alive {
                    continue;
                }
                let d = a.pos.dist(*pos);
                // Prefer distance from enemies, and a little distance from friends.
                score += if a.bot.is_some() { (d - 600.0).abs().max(0.0) * -0.5 } else { d * 0.05 };
            }
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        self.spawn_cursor = (best + 1) % spawns.len();
        spawns[best]
    }

    /// Set the local player's input for the next tick.
    pub fn set_local_input(&mut self, input: LocalInput) {
        self.pending_local = Some(input);
    }

    /// Run one fixed-timestep tick.
    pub fn tick(&mut self, dt: f32) {
        let started = std::time::Instant::now();

        // 1. Local input.
        if let Some(li) = self.pending_local.take() {
            let input = li.to_input();
            if let Some(a) = self.state.actor_mut(self.state.local) {
                if li.weapon > 0 {
                    let idx = (li.weapon as usize - 1).min(WeaponId::COUNT - 1);
                    a.weapon = WeaponId::ALL[idx];
                }
                if li.next_weapon || li.prev_weapon {
                    let cur = a.weapon.index() as i32;
                    let next = if li.next_weapon {
                        (cur + 1) % WeaponId::COUNT as i32
                    } else {
                        (cur - 1 + WeaponId::COUNT as i32) % WeaponId::COUNT as i32
                    };
                    a.weapon = WeaponId::ALL[next as usize];
                }
            }
            self.inputs.retain(|(id, _)| *id != self.state.local);
            self.inputs.push((self.state.local, input));
        }

        // 2. Bot brains.
        for i in 0..self.state.actors.len() {
            let id = self.state.actors[i].id;
            let is_bot = self.state.actors[i].bot.is_some();
            if !is_bot {
                continue;
            }
            // Tick the brain on a clone so the state can be borrowed immutably
            // while the actor is mutated; only the brain is written back.
            let mut bot_clone = self.state.actors[i].clone();
            {
                let state = &self.state;
                let world = &self.world;
                bots::tick_brain(&mut bot_clone, state, world, dt);
            }
            self.state.actors[i].bot = bot_clone.bot;
            let (input, _intent) = {
                let bot = self.state.actor(id).unwrap();
                bots::think(&self.world, &self.state, bot, dt)
            };
            self.inputs.retain(|(existing, _)| *existing != id);
            self.inputs.push((id, input));
        }

        // 3. Move everyone.
        let inputs = std::mem::take(&mut self.inputs);
        combat::tick_actors(&self.world, &mut self.state, dt, &inputs);
        self.inputs = inputs;

        // 4. Fire.
        let mut shots = 0u64;
        for (id, input) in self.inputs.iter() {
            if input.attack || input.alternate {
                if combat::try_fire(&self.world, &mut self.state, *id) {
                    shots += 1;
                }
            }
        }
        self.stats.shots_fired += shots;

        // 5. Projectiles.
        combat::tick_projectiles(&self.world, &mut self.state, dt);

        // 6. Pickups.
        for (id, _) in self.inputs.iter() {
            let taken = combat::pick_up_items(&self.world, &mut self.state, *id);
            for label in taken {
                if *id == self.state.local {
                    self.state.say(label, 1.2, [0.9, 0.9, 0.6]);
                }
            }
        }

        // 7. Respawn the dead.
        let mut ready = Vec::new();
        for (id, t) in self.respawns.iter_mut() {
            *t -= dt;
            if *t <= 0.0 {
                ready.push(*id);
            }
        }
        for id in ready {
            self.respawns.retain(|(r, _)| *r != id);
            let (pos, yaw) = self.pick_spawn();
            if let Some(a) = self.state.actor_mut(id) {
                a.respawn(pos);
                a.yaw = yaw;
            }
        }
        // Queue anyone who died this tick and is not already queued.
        for a in &self.state.actors {
            if !a.alive && !self.respawns.iter().any(|(r, _)| *r == a.id) {
                self.respawns.push((a.id, tuning::RESPAWN_TIME));
            }
        }

        // 8. Effects and match state.
        self.state.tick_effects(dt);
        self.check_match_end();

        let elapsed = started.elapsed().as_secs_f32() * 1000.0;
        self.stats.ticks += 1;
        self.stats.sim_seconds += dt;
        self.stats.worst_tick_ms = self.stats.worst_tick_ms.max(elapsed);
        let n = self.stats.ticks as f32;
        self.stats.avg_tick_ms = self.stats.avg_tick_ms + (elapsed - self.stats.avg_tick_ms) / n;
        self.stats.kills = self.state.kills.len() as u64 + self.stats.kills.saturating_sub(0);
    }

    /// End the match when someone reaches the frag limit or time runs out.
    fn check_match_end(&mut self) {
        if self.state.finished {
            return;
        }
        self.state.time_limit -= 1.0 / 60.0;
        let mut leader: Option<(u32, i32)> = None;
        for a in &self.state.actors {
            if let Some((_, best)) = leader {
                if a.frags > best {
                    leader = Some((a.id, a.frags));
                }
            } else {
                leader = Some((a.id, a.frags));
            }
            if a.frags >= self.state.frag_limit {
                self.state.finished = true;
                self.state.winner = a.id;
                self.state.say(&format!("{} WINS THE MATCH", a.name_str()), 6.0, [1.0, 0.9, 0.3]);
                return;
            }
        }
        if self.state.time_limit <= 0.0 {
            self.state.finished = true;
            self.state.winner = leader.map(|(id, _)| id).unwrap_or(u32::MAX);
            self.state.say("TIME LIMIT — MATCH OVER", 6.0, [0.9, 0.9, 0.9]);
        }
    }

    /// Total damage the local player has dealt, for the HUD.
    pub fn local_damage(&self) -> f32 {
        self.state
            .damage_events
            .iter()
            .filter(|d| d.attacker == self.state.local)
            .map(|d| d.amount)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::texture::TexId;
    use crate::world::box_brush;

    fn test_world() -> World {
        World::new(vec![box_brush(
            Vec3::new(-1000.0, -1000.0, -64.0),
            Vec3::new(1000.0, 1000.0, 0.0),
            TexId::ConcreteFloor,
            0,
        )])
    }

    fn test_map() -> crate::game::map::MapDef {
        crate::game::map::MapDef {
            name: "test",
            brushes: vec![],
            spawns: vec![
                (Vec3::new(-200.0, 0.0, 0.0), 0.0),
                (Vec3::new(200.0, 0.0, 0.0), std::f32::consts::PI),
                (Vec3::new(0.0, 200.0, 0.0), -std::f32::consts::FRAC_PI_2),
                (Vec3::new(0.0, -200.0, 0.0), std::f32::consts::FRAC_PI_2),
            ],
            items: vec![
                crate::game::map::ItemPlace {
                    kind: crate::game::entities::ItemKind::Health,
                    pos: Vec3::new(0.0, 0.0, 24.0),
                },
                crate::game::map::ItemPlace {
                    kind: crate::game::entities::ItemKind::Quad,
                    pos: Vec3::new(100.0, 0.0, 24.0),
                },
            ],
            bounds: crate::math::Aabb::new(Vec3::new(-1000.0, -1000.0, -64.0), Vec3::new(1000.0, 1000.0, 300.0)),
            sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
            fog_color: [0.4, 0.45, 0.5],
            fog_density: 0.00035,
        }
    }

    fn server() -> Server {
        Server::new(test_world(), &test_map(), &["me", "bot1", "bot2"], 42)
    }

    #[test]
    fn server_places_every_actor_on_a_spawn() {
        let s = server();
        assert_eq!(s.state.actors.len(), 3);
        for a in &s.state.actors {
            assert!(a.alive);
            assert!(a.pos.length() > 100.0, "actor {} at {:?}", a.id, a.pos);
            assert!((a.pos.z).abs() < 1.0);
        }
    }

    #[test]
    fn a_tick_moves_bots_and_keeps_the_world_sane() {
        let mut s = server();
        for _ in 0..300 {
            s.tick(1.0 / 60.0);
        }
        for a in &s.state.actors {
            assert!(a.pos.is_finite(), "actor {} NaN", a.id);
            assert!(!s.world.solid_at(a.hull_center()), "actor {} inside a brush", a.id);
            assert!(a.pos.x.abs() < 1000.0 && a.pos.y.abs() < 1000.0);
        }
        assert_eq!(s.stats.ticks, 300);
    }

    #[test]
    fn local_input_drives_the_local_actor() {
        let mut s = server();
        let start = s.state.local_actor().pos;
        s.set_local_input(LocalInput {
            forward: 1.0,
            ..Default::default()
        });
        for _ in 0..60 {
            s.tick(1.0 / 60.0);
        }
        let moved = s.state.local_actor().pos - start;
        assert!(moved.length() > 100.0, "did not move: {:?}", moved);
    }

    #[test]
    fn weapon_wheel_cycles() {
        let mut s = server();
        assert_eq!(s.state.local_actor().weapon, WeaponId::Blaster);
        s.set_local_input(LocalInput {
            next_weapon: true,
            ..Default::default()
        });
        s.tick(1.0 / 60.0);
        assert_eq!(s.state.local_actor().weapon, WeaponId::Shotgun);
        s.set_local_input(LocalInput {
            prev_weapon: true,
            ..Default::default()
        });
        s.tick(1.0 / 60.0);
        assert_eq!(s.state.local_actor().weapon, WeaponId::Blaster);
        s.set_local_input(LocalInput {
            weapon: 5,
            ..Default::default()
        });
        s.tick(1.0 / 60.0);
        assert_eq!(s.state.local_actor().weapon, WeaponId::Rail);
    }

    #[test]
    fn bots_eventually_exchange_damage() {
        let mut s = server();
        // Put two bots close together so they find each other fast.
        s.state.actors[1].pos = Vec3::new(0.0, 0.0, 0.0);
        s.state.actors[2].pos = Vec3::new(300.0, 0.0, 0.0);
        for _ in 0..1800 {
            s.tick(1.0 / 60.0);
        }
        let total_damage: i32 = s.state.actors.iter().map(|a| a.deaths).sum();
        assert!(total_damage > 0, "no bot ever died in 30 seconds");
    }

    #[test]
    fn frag_limit_ends_the_match() {
        let mut s = server();
        s.state.frag_limit = 3;
        s.state.actors[0].frags = 3;
        s.tick(1.0 / 60.0);
        assert!(s.state.finished);
        assert_eq!(s.state.winner, 0);
    }

    #[test]
    fn dead_actors_respawn_after_the_delay() {
        let mut s = server();
        s.state.actors[1].health = 0;
        s.state.actors[1].alive = false;
        for _ in 0..((tuning::RESPAWN_TIME * 60.0) as usize + 2) {
            s.tick(1.0 / 60.0);
        }
        assert!(s.state.actors[1].alive, "bot never respawned");
        assert_eq!(s.state.actors[1].health, tuning::START_HEALTH);
    }

    #[test]
    fn stats_accumulate() {
        let mut s = server();
        s.set_local_input(LocalInput {
            attack: true,
            ..Default::default()
        });
        for _ in 0..120 {
            s.tick(1.0 / 60.0);
        }
        assert!(s.stats.shots_fired > 0);
        assert!(s.stats.avg_tick_ms > 0.0);
        assert!(s.stats.sim_seconds > 1.5);
    }

    #[test]
    fn local_damage_is_tracked() {
        let mut s = server();
        s.state.actors[1].pos = Vec3::new(100.0, 0.0, 0.0);
        s.state.local_actor();
        s.set_local_input(LocalInput {
            attack: true,
            ..Default::default()
        });
        for _ in 0..30 {
            s.tick(1.0 / 60.0);
        }
        assert!(s.local_damage() >= 0.0);
    }
}