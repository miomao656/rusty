# Lane spec — `src/game/bots.rs` (combat AI)

You own **exactly one file**: `src/game/bots.rs`. Do not touch any other file.
`src/game/mod.rs` already declares `pub mod bots;`.

## What it is

The bot brain. A bot is an ordinary `Actor` with a `BotBrain`; it moves with the
exact same `crate::game::player::move_actor` the player uses, so it can air-strafe,
step up lips, rocket-jump and fall. It sees the world with ray traces and it
shoots with the same weapon table the player uses.

## Required public API (exact)

```rust
use crate::game::entities::GameState;
use crate::game::player::{Actor, Input, move_actor};
use crate::game::tuning;
use crate::game::weapons::WeaponId;
use crate::math::Vec3;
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
    pub target: u32,
    pub target_pos: Vec3,
    pub target_eye: Vec3,
    pub visible: bool,
    pub distance: f32,
    /// Seconds since the target was last seen.
    pub last_seen: f32,
    pub item: Option<(u32, Vec3)>,
    pub health_low: bool,
    pub ammo_low: bool,
}

/// Decide one bot's input for this frame. Pure: it reads the world and the
/// state, and returns an `Input` plus the intent it chose.
pub fn think(
    world: &World,
    state: &GameState,
    bot: &Actor,
    dt: f32,
) -> (Input, BotIntent);

/// Update the bot's brain timers (reaction, retarget, strafe flip, jump).
/// Call once per tick before `think`.
pub fn tick_brain(bot: &mut Actor, state: &GameState, world: &World, dt: f32);

/// Pick the best weapon for a target at `distance` with the ammo the bot has.
pub fn choose_weapon(bot: &Actor, distance: f32, visible: bool) -> WeaponId;

/// Build the aim direction at the target's eye, with skill-based error and
/// lead for moving targets.
pub fn aim_at(bot: &Actor, target_eye: Vec3, target_vel: Vec3, dt: f32) -> Vec3;

/// True when the bot should fire this frame.
pub fn wants_to_fire(bot: &Actor, perception: &BotPerception) -> bool;

/// Rebuild the perception for a bot.
pub fn perceive(world: &World, state: &GameState, bot: &Actor) -> BotPerception;
```

## Behaviour rules

- **Targeting**: pick the nearest living actor with line of sight. Re-evaluate
  every `retarget` seconds (0.4..0.9, randomised). Prefer the actor that has
  recently shot it.
- **Reaction**: after acquiring or re-acquiring a target, hold fire for
  `reaction` seconds drawn from `tuning::BOT_REACTION_MIN..MAX`.
- **Movement**:
  - Ground combat: strafe perpendicular to the target while keeping
    `stand_off` distance (120..420 ups depending on the weapon). Flip the strafe
    direction every `strafe_time` seconds (0.4..1.0).
  - Too close: back off. Too far and the weapon is a hitscan: close in.
  - Air control: while airborne, keep yawing so the strafe direction stays
    perpendicular to the velocity — that is what makes a bot air-strafe. Use
    `tuning::BOT_STRAFE_SKILL` to blend between a perfect strafe and a naive one.
  - Jump: hop every 0.8..2.0 seconds while moving, and jump when the path to
    the target is blocked by a lip under `tuning::STEP_SIZE`.
  - Rocket jump: when the target is more than 600 ups above and the bot carries
    a rocket, fire at the floor near its own feet and jump on the frame the
    rocket would land.
- **Aim**: `aim_at` leads the target by `distance / projectile_speed` for
  projectiles, adds Gaussian error scaled by `tuning::BOT_AIM_ERROR` (standing
  still) or `BOT_AIM_ERROR_MOVING` (moving), and clamps the result to the
  target's visible direction. Error shrinks as `aim_lock` counts down.
- **Weapon choice** (`choose_weapon`):
  - under 200 ups and visible: shotgun, else rocket if it has rockets and the
    target is behind cover.
  - 200..700 ups: rocket launcher, falling back to grenade then blaster.
  - over 700 ups and visible: railgun, falling back to blaster.
  - never pick a weapon with zero ammo for it.
- **Item seeking**: when health is below 40 and a health item is active and
  within 900 ups with line of sight, head for it instead of the target.
- **Retreat**: when health is below 35 and the target is within 250 ups, back
  away for 0.6..1.2 seconds while firing the shotgun or blaster.
- **No cheating**: the bot may only use information a player would have —
  line-of-sight traces and distance. It must not read other actors' health.
- **Determinism**: use `state.rng` for every random choice so a seeded match
  replays identically.

## Tests (all must pass; `cargo test --lib bots`)

Build a tiny flat test world (a 2000x2000 floor at z = 0 plus four walls) and a
`GameState` with two actors.

1. `perceive` reports `visible = true` and the right distance when two actors
   stand in the open, and `visible = false` when a wall is between them.
2. `choose_weapon` picks the shotgun under 200 ups, the rocket at 400 ups, the
   railgun at 900 ups, and never a weapon with zero ammo.
3. `aim_at` points at a stationary target within `BOT_AIM_ERROR` when
   `aim_lock` is zero and the error seed is fixed; with `aim_lock` high it is
   within a tenth of that.
4. `aim_at` leads a moving target: for a target moving perpendicular at 320 ups
   at 500 ups distance, the aim direction is angled ahead of the target's
   current position by roughly `distance / speed`.
5. `think` returns `Advance` when the target is far and `Retreat` when the bot
   is low on health and close.
6. `think` produces a non-zero `forward` or `right` component whenever the
   intent is not `Idle`.
7. A bot driven by `think` + `move_actor` for 600 ticks in the flat world stays
   inside the walls, stays grounded most of the time, and never ends up inside
   a brush (`world.solid_at(actor.hull_center())` is false).
8. Two bots driven by `think` + `move_actor` for 1200 ticks with one shooting
   the other eventually reduce the target's health, proving the whole loop
   (perceive -> think -> fire -> damage) works end to end. Use
   `crate::game::combat::fire` if it exists, otherwise drive the weapon by
   calling `combat::try_fire` — if neither exists yet, assert on the input's
   `attack` flag instead and note it in your report.
9. `tick_brain` flips the strafe direction within `strafe_time` and resets
   `reaction` when the target changes.
10. Everything is deterministic: running the 600-tick simulation twice with the
    same seed produces identical positions.

## Style

- `std` only plus the crate's own modules. No dependencies.
- Keep `think` free of allocation: no `Vec`, no `String`, no `format!`.
- Document every public item, and comment each behaviour rule where it is applied.