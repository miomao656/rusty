//! The HUD: crosshair, health, armour, ammo, weapon bar, kill feed, scoreboard,
//! damage direction, centre messages and the frame graph.
//!
//! Everything is drawn through [`crate::gfx::overlay::Overlay`] in pixel space.

use crate::game::entities::GameState;
use crate::game::match_loop::TickStats;
use crate::game::player::Actor;
use crate::game::weapons::WeaponId;
use crate::gfx::overlay::OverlayCmds;

/// Colours used across the HUD.
pub mod color {
    pub const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
    pub const DIM: [f32; 4] = [1.0, 1.0, 1.0, 0.45];
    pub const HEALTH: [f32; 4] = [0.95, 0.25, 0.2, 1.0];
    pub const ARMOR: [f32; 4] = [0.3, 0.55, 1.0, 1.0];
    pub const AMMO: [f32; 4] = [0.95, 0.85, 0.3, 1.0];
    pub const QUAD: [f32; 4] = [1.0, 0.85, 0.15, 1.0];
    pub const PANEL: [f32; 4] = [0.0, 0.0, 0.0, 0.45];
    pub const PANEL_EDGE: [f32; 4] = [1.0, 1.0, 1.0, 0.12];
    pub const HURT: [f32; 4] = [1.0, 0.15, 0.1, 0.35];
    pub const GREEN: [f32; 4] = [0.4, 0.95, 0.4, 1.0];
}

/// Frame-rate history for the graph, newest last.
pub struct FpsGraph {
    pub samples: Vec<f32>,
    pub capacity: usize,
}

impl FpsGraph {
    pub fn new(capacity: usize) -> FpsGraph {
        FpsGraph {
            samples: Vec::with_capacity(capacity),
            capacity,
        }
    }

    pub fn push(&mut self, fps: f32) {
        if self.samples.len() == self.capacity {
            self.samples.remove(0);
        }
        self.samples.push(fps);
    }

    pub fn average(&self) -> f32 {
        if self.samples.is_empty() {
            0.0
        } else {
            self.samples.iter().sum::<f32>() / self.samples.len() as f32
        }
    }
}

/// Everything the HUD needs that is not in [`GameState`].
pub struct HudContext<'a> {
    pub state: &'a GameState,
    pub stats: &'a TickStats,
    pub fps: f32,
    pub fps_graph: &'a FpsGraph,
    pub show_scoreboard: bool,
    pub show_help: bool,
    pub audio_enabled: bool,
    pub ping_ms: f32,
}

/// Draw the whole HUD.
pub fn draw(o: &mut OverlayCmds, ctx: &HudContext) {
    let w = o.width();
    let h = o.height();
    let local = ctx.state.local_actor();

    draw_hurt_flash(o, w, h, local);
    draw_crosshair(o, w, h, local);
    draw_health_armor(o, w, h, local);
    draw_ammo(o, w, h, local);
    draw_weapon_bar(o, w, h, local);
    draw_quad_timer(o, w, h, local);
    draw_kill_feed(o, w, h, ctx);
    draw_center_messages(o, w, h, ctx);
    draw_damage_directions(o, w, h, ctx);
    draw_match_header(o, w, h, ctx);
    draw_frame_graph(o, w, h, ctx);
    if ctx.show_scoreboard {
        draw_scoreboard(o, w, h, ctx);
    }
    if ctx.show_help {
        draw_help(o, w, h);
    }
    if !ctx.state.finished {
        draw_respawn(o, w, h, ctx);
    } else {
        draw_match_over(o, w, h, ctx);
    }
}

fn draw_hurt_flash(o: &mut OverlayCmds, w: f32, h: f32, local: &Actor) {
    if local.hurt_flash <= 0.0 {
        return;
    }
    let a = (local.hurt_flash / 0.35).min(1.0) * 0.35;
    let band = 90.0;
    o.rect(0.0, 0.0, w, band, [color::HURT[0], color::HURT[1], color::HURT[2], a]);
    o.rect(0.0, h - band, w, band, [color::HURT[0], color::HURT[1], color::HURT[2], a]);
    o.rect(0.0, 0.0, band, h, [color::HURT[0], color::HURT[1], color::HURT[2], a]);
    o.rect(w - band, 0.0, band, h, [color::HURT[0], color::HURT[1], color::HURT[2], a]);
}

fn draw_crosshair(o: &mut OverlayCmds, w: f32, h: f32, local: &Actor) {
    let cx = w * 0.5;
    let cy = h * 0.5;
    let quad = local.quad > 0.0;
    let c = if quad { color::QUAD } else { color::WHITE };
    o.crosshair(cx, cy, 10.0, 4.0, c);
}

fn draw_health_armor(o: &mut OverlayCmds, _w: f32, h: f32, local: &Actor) {
    let x = 24.0;
    let y = h - 96.0;
    o.rect(x - 8.0, y - 10.0, 250.0, 82.0, color::PANEL);
    o.rect_outline(x - 8.0, y - 10.0, 250.0, 82.0, 1.0, color::PANEL_EDGE);

    o.text_shadowed(x, y, &format!("{}", local.health), 3.0, color::HEALTH, 0.0);
    o.text(x + 74.0, y + 6.0, "HP", 1.5, color::DIM, 0.0);

    o.bar(x, y + 34.0, 220.0, 8.0, (local.health as f32 / 250.0).min(1.0), color::HEALTH, [0.0, 0.0, 0.0, 0.5]);

    let ax = x + 130.0;
    o.text_shadowed(ax, y, &format!("{}", local.armor), 3.0, color::ARMOR, 0.0);
    o.text(ax + 62.0, y + 6.0, "AR", 1.5, color::DIM, 0.0);
    o.bar(ax, y + 34.0, 90.0, 8.0, (local.armor as f32 / 200.0).min(1.0), color::ARMOR, [0.0, 0.0, 0.0, 0.5]);
}

fn draw_ammo(o: &mut OverlayCmds, w: f32, h: f32, local: &Actor) {
    let ammo = local.weapon_ammo();
    let max = crate::game::tuning::MAX_AMMO[local.weapon.ammo().index()];
    let x = w - 24.0;
    let y = h - 96.0;
    o.rect(x - 242.0, y - 10.0, 250.0, 82.0, color::PANEL);
    o.rect_outline(x - 242.0, y - 10.0, 250.0, 82.0, 1.0, color::PANEL_EDGE);

    let low = ammo * 4 < max;
    let c = if low { color::HEALTH } else { color::AMMO };
    o.text_right_shadowed(x, y, &format!("{}", ammo), 3.0, c, 0.0);
    o.text_right(x, y + 30.0, local.weapon.ammo().name(), 1.5, color::DIM, 0.0);
    o.bar(x - 220.0, y + 34.0, 220.0, 8.0, (ammo as f32 / max as f32).min(1.0), c, [0.0, 0.0, 0.0, 0.5]);
}

fn draw_weapon_bar(o: &mut OverlayCmds, w: f32, h: f32, local: &Actor) {
    let slot = 46.0;
    let total = slot * WeaponId::COUNT as f32;
    let x0 = w * 0.5 - total * 0.5;
    let y = h - 40.0;
    for (i, weapon) in WeaponId::ALL.iter().enumerate() {
        let x = x0 + i as f32 * slot;
        let selected = *weapon == local.weapon;
        let ammo = local.ammo[weapon.ammo().index()];
        let has = ammo > 0;
        let bg = if selected { [1.0, 1.0, 1.0, 0.18] } else { color::PANEL };
        o.rect(x, y, slot - 4.0, 30.0, bg);
        o.rect_outline(x, y, slot - 4.0, 30.0, 1.0, if selected { color::WHITE } else { color::PANEL_EDGE });
        let c = if has {
            if selected {
                color::WHITE
            } else {
                color::DIM
            }
        } else {
            [1.0, 1.0, 1.0, 0.2]
        };
        o.text_centered(x + (slot - 4.0) * 0.5, y + 4.0, weapon.short_name(), 1.4, c, 0.0);
        o.text_centered(x + (slot - 4.0) * 0.5, y + 18.0, &format!("{}", i + 1), 1.0, color::DIM, 0.0);
    }
}

fn draw_quad_timer(o: &mut OverlayCmds, w: f32, _h: f32, local: &Actor) {
    if local.quad <= 0.0 {
        return;
    }
    let text = format!("QUAD  {:.1}", local.quad);
    o.text_centered(w * 0.5, 64.0, &text, 2.0, color::QUAD, 0.0);
    o.bar(w * 0.5 - 80.0, 88.0, 160.0, 4.0, local.quad / 30.0, color::QUAD, [0.0, 0.0, 0.0, 0.4]);
}

fn draw_kill_feed(o: &mut OverlayCmds, w: f32, _h: f32, ctx: &HudContext) {
    let mut y = 24.0;
    for k in ctx.state.kills.iter().rev().take(5) {
        let attacker = ctx.state.actor(k.attacker).map(|a| a.name_str()).unwrap_or_else(|| "?".into());
        let victim = ctx.state.actor(k.victim).map(|a| a.name_str()).unwrap_or_else(|| "?".into());
        let line = format!("{} [{}] {}", attacker, k.weapon.short_name(), victim);
        let width = crate::gfx::font::text_width(&line, 1.4, 0.0);
        let x = w - width - 24.0;
        let age = ctx.state.time - k.time;
        let alpha = (1.0 - age / 6.0).clamp(0.0, 1.0);
        let c = [1.0, 1.0, 1.0, alpha];
        o.rect(x - 6.0, y - 3.0, width + 12.0, 20.0, [0.0, 0.0, 0.0, alpha * 0.4]);
        o.text(x, y, &line, 1.4, if k.quad { color::QUAD } else { c }, 0.0);
        y += 24.0;
    }
}

fn draw_center_messages(o: &mut OverlayCmds, w: f32, h: f32, ctx: &HudContext) {
    let mut y = h * 0.32;
    for m in ctx.state.messages.iter() {
        let alpha = (m.time / m.max_time).clamp(0.0, 1.0);
        let c = [m.color[0], m.color[1], m.color[2], alpha];
        o.text_centered_shadowed(w * 0.5, y, &m.text, 2.2, c, 0.0);
        y += 30.0;
    }
}

fn draw_damage_directions(o: &mut OverlayCmds, w: f32, h: f32, ctx: &HudContext) {
    let local_id = ctx.state.local;
    let cx = w * 0.5;
    let cy = h * 0.5;
    let radius = 120.0;
    for d in ctx.state.damage_events.iter() {
        if d.victim != local_id {
            continue;
        }
        let age = ctx.state.time - d.time;
        if age > 1.2 {
            continue;
        }
        let alpha = (1.0 - age / 1.2).clamp(0.0, 1.0);
        // Project the attacker direction onto the screen plane.
        let angle = d.dir.y.atan2(d.dir.x) - ctx.state.local_actor().yaw;
        let x = cx + angle.cos() * radius;
        let y = cy + angle.sin() * radius;
        let size = 14.0;
        let c = [1.0, 0.2, 0.15, alpha * 0.85];
        o.rect(x - size, y - 2.0, size * 2.0, 4.0, c);
        o.rect(x - 2.0, y - size, 4.0, size * 2.0, c);
    }
}

fn draw_match_header(o: &mut OverlayCmds, w: f32, _h: f32, ctx: &HudContext) {
    let minutes = (ctx.state.time_limit.max(0.0) / 60.0).floor() as i32;
    let seconds = (ctx.state.time_limit.max(0.0) % 60.0) as i32;
    let line = format!("FRAG LIMIT {}   {}:{:02}", ctx.state.frag_limit, minutes, seconds);
    o.text_centered_shadowed(w * 0.5, 16.0, &line, 1.4, color::DIM, 0.0);
}

fn draw_frame_graph(o: &mut OverlayCmds, w: f32, h: f32, ctx: &HudContext) {
    let x = w - 130.0;
    let y = h - 150.0;
    let graph_w = 110.0;
    let graph_h = 40.0;
    o.rect(x - 4.0, y - 16.0, graph_w + 8.0, graph_h + 20.0, color::PANEL);
    o.text(x, y - 14.0, &format!("{:.0} FPS", ctx.fps), 1.2, color::GREEN, 0.0);
    o.text(x + 56.0, y - 14.0, &format!("{:.1}ms", ctx.stats.avg_tick_ms), 1.2, color::DIM, 0.0);

    let n = ctx.fps_graph.samples.len();
    if n > 1 {
        let step = graph_w / (ctx.fps_graph.capacity - 1) as f32;
        for (i, s) in ctx.fps_graph.samples.iter().enumerate() {
            let norm = (s / 120.0).clamp(0.0, 1.0);
            let bh = norm * graph_h;
            let c = if *s < 30.0 { color::HEALTH } else { color::GREEN };
            o.rect(x + i as f32 * step, y + graph_h - bh, step.max(1.0), bh, [c[0], c[1], c[2], 0.8]);
        }
    }
    o.text(x, y + graph_h + 2.0, &format!("SHOTS {}", ctx.stats.shots_fired), 1.0, color::DIM, 0.0);
}

fn draw_scoreboard(o: &mut OverlayCmds, w: f32, h: f32, ctx: &HudContext) {
    let panel_w = 460.0;
    let row_h = 24.0;
    let rows = ctx.state.scoreboard();
    let panel_h = 60.0 + rows.len() as f32 * row_h;
    let x = w * 0.5 - panel_w * 0.5;
    let y = h * 0.5 - panel_h * 0.5;
    o.rect(x, y, panel_w, panel_h, [0.0, 0.0, 0.0, 0.72]);
    o.rect_outline(x, y, panel_w, panel_h, 1.0, color::PANEL_EDGE);
    o.text_centered(w * 0.5, y + 12.0, "SCOREBOARD", 2.0, color::WHITE, 0.0);
    o.text(x + 16.0, y + 40.0, "NAME", 1.4, color::DIM, 0.0);
    o.text(x + panel_w - 150.0, y + 40.0, "FRAGS", 1.4, color::DIM, 0.0);
    o.text(x + panel_w - 80.0, y + 40.0, "DEATHS", 1.4, color::DIM, 0.0);
    for (i, (id, name, frags, deaths, local)) in rows.iter().enumerate() {
        let ry = y + 62.0 + i as f32 * row_h;
        if *local {
            o.rect(x + 4.0, ry - 3.0, panel_w - 8.0, row_h, [1.0, 1.0, 1.0, 0.08]);
        }
        let c = if *local { color::WHITE } else { [1.0, 1.0, 1.0, 0.8] };
        o.text(x + 16.0, ry, name, 1.4, c, 0.0);
        o.text_right(x + panel_w - 90.0, ry, &format!("{}", frags), 1.4, c, 0.0);
        o.text_right(x + panel_w - 20.0, ry, &format!("{}", deaths), 1.4, c, 0.0);
        let _ = id;
    }
}

fn draw_help(o: &mut OverlayCmds, w: f32, h: f32) {
    let lines = [
        "WASD MOVE   SPACE JUMP   CTRL CROUCH",
        "MOUSE LOOK   LMB FIRE   1-5 WEAPONS   WHEEL CYCLE",
        "TAB SCOREBOARD   F1 HELP   F2 AUDIO   ESC RELEASE MOUSE",
    ];
    let mut y = h - 190.0;
    for l in lines {
        o.text_centered_shadowed(w * 0.5, y, l, 1.3, color::DIM, 0.0);
        y += 20.0;
    }
}

fn draw_respawn(o: &mut OverlayCmds, w: f32, h: f32, ctx: &HudContext) {
    let local = ctx.state.local_actor();
    if local.alive {
        return;
    }
    o.rect(0.0, 0.0, w, h, [0.25, 0.0, 0.0, 0.35]);
    o.text_centered_shadowed(w * 0.5, h * 0.42, "YOU ARE DEAD", 3.0, color::HEALTH, 0.0);
    o.text_centered(w * 0.5, h * 0.42 + 44.0, "RESPAWNING...", 1.6, color::DIM, 0.0);
}

fn draw_match_over(o: &mut OverlayCmds, w: f32, h: f32, ctx: &HudContext) {
    o.rect(0.0, 0.0, w, h, [0.0, 0.0, 0.0, 0.55]);
    let winner = ctx
        .state
        .actor(ctx.state.winner)
        .map(|a| a.name_str())
        .unwrap_or_else(|| "NOBODY".into());
    o.text_centered_shadowed(w * 0.5, h * 0.38, &format!("{} WINS", winner), 3.4, color::QUAD, 0.0);
    o.text_centered(w * 0.5, h * 0.38 + 52.0, "PRESS R TO RESTART", 1.6, color::WHITE, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::entities::ItemSpawn;
    use crate::math::Vec3;

    fn ctx_state() -> GameState {
        let mut s = GameState::new(&["me", "bot"], vec![ItemSpawn::new(
            crate::game::entities::ItemKind::Health,
            Vec3::ZERO,
        )], 30, 600.0);
        s.actors[0].pos = Vec3::ZERO;
        s.actors[1].pos = Vec3::new(200.0, 0.0, 0.0);
        s
    }

    fn overlay() -> OverlayCmds {
        // A CPU-only command list: the HUD logic is tested without a GPU.
        OverlayCmds::new(1280.0, 720.0)
    }

    #[test]
    fn fps_graph_tracks_and_caps() {
        let mut g = FpsGraph::new(4);
        for i in 0..10 {
            g.push(i as f32);
        }
        assert_eq!(g.samples.len(), 4);
        assert_eq!(g.samples, vec![6.0, 7.0, 8.0, 9.0]);
        assert!((g.average() - 7.5).abs() < 1e-4);
        assert_eq!(FpsGraph::new(4).average(), 0.0);
    }

    #[test]
    fn draw_produces_geometry() {
        let state = ctx_state();
        let stats = TickStats::default();
        let mut graph = FpsGraph::new(60);
        graph.push(60.0);
        let mut o = overlay();
        o.begin(1280.0, 720.0);
        draw(
            &mut o,
            &HudContext {
                state: &state,
                stats: &stats,
                fps: 60.0,
                fps_graph: &graph,
                show_scoreboard: false,
                show_help: false,
                audio_enabled: true,
                ping_ms: 0.0,
            },
        );
        assert!(o.vertex_count() > 40, "hud drew only {} vertices", o.vertex_count());
    }

    #[test]
    fn scoreboard_and_help_add_geometry() {
        let state = ctx_state();
        let stats = TickStats::default();
        let graph = FpsGraph::new(60);
        let mut plain = overlay();
        plain.begin(1280.0, 720.0);
        draw(
            &mut plain,
            &HudContext {
                state: &state,
                stats: &stats,
                fps: 60.0,
                fps_graph: &graph,
                show_scoreboard: false,
                show_help: false,
                audio_enabled: true,
                ping_ms: 0.0,
            },
        );
        let mut full = overlay();
        full.begin(1280.0, 720.0);
        draw(
            &mut full,
            &HudContext {
                state: &state,
                stats: &stats,
                fps: 60.0,
                fps_graph: &graph,
                show_scoreboard: true,
                show_help: true,
                audio_enabled: true,
                ping_ms: 0.0,
            },
        );
        assert!(full.vertex_count() > plain.vertex_count());
    }

    #[test]
    fn dead_player_gets_the_death_screen() {
        let mut state = ctx_state();
        state.actors[0].alive = false;
        let stats = TickStats::default();
        let graph = FpsGraph::new(60);
        let mut o = overlay();
        o.begin(1280.0, 720.0);
        draw(
            &mut o,
            &HudContext {
                state: &state,
                stats: &stats,
                fps: 60.0,
                fps_graph: &graph,
                show_scoreboard: false,
                show_help: false,
                audio_enabled: true,
                ping_ms: 0.0,
            },
        );
        // The death screen is a full-screen quad plus text.
        assert!(o.vertex_count() > 60);
    }

    #[test]
    fn hurt_flash_only_draws_when_hurt() {
        let mut state = ctx_state();
        let stats = TickStats::default();
        let graph = FpsGraph::new(60);
        let mut calm = overlay();
        calm.begin(800.0, 600.0);
        draw(
            &mut calm,
            &HudContext {
                state: &state,
                stats: &stats,
                fps: 60.0,
                fps_graph: &graph,
                show_scoreboard: false,
                show_help: false,
                audio_enabled: true,
                ping_ms: 0.0,
            },
        );
        let calm_count = calm.vertex_count();
        state.actors[0].hurt_flash = 0.3;
        let mut hurt = overlay();
        hurt.begin(800.0, 600.0);
        draw(
            &mut hurt,
            &HudContext {
                state: &state,
                stats: &stats,
                fps: 60.0,
                fps_graph: &graph,
                show_scoreboard: false,
                show_help: false,
                audio_enabled: true,
                ping_ms: 0.0,
            },
        );
        assert!(hurt.vertex_count() > calm_count);
    }
}