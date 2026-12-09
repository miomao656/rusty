# quake3rs

A Quake III Arena-style first person shooter, written from scratch in Rust on
[wgpu](https://wgpu.rs). No engine, no asset pipeline, no downloads: every
texture, every glyph and every sound is generated in code at startup.

![arena](art/bench.bmp)

## Run it

```sh
cargo run --release                 # windowed, mouse captured
cargo run --release -- --offscreen --frames 600 --screenshot art/bench.bmp
```

Options:

| flag | meaning |
| --- | --- |
| `--offscreen` | run without a window (bench mode) |
| `--frames N` | stop after N simulated frames (default 600) |
| `--width W --height H` | render size (default 1280x720) |
| `--seed N` | match seed (default 24301) |
| `--no-audio` | skip the audio device |
| `--no-post` | skip bloom and tonemapping |
| `--screenshot PATH` | write a 24-bit BMP of the last frame |
| `--help` | the same table |

Environment hooks used by the bench mode: `Q3RS_DEBUG=1` prints the draw and
light counts per frame, `Q3RS_DUMP=scene|msaa` writes the HDR scene target
instead of the composited frame, and `Q3RS_DEBUG_HUD=1` draws four pure colour
probes in the top-left corner.

## Controls

| key | action |
| --- | --- |
| `W A S D` | move |
| `Space` | jump |
| `Ctrl` / `Shift` | crouch |
| mouse | look |
| left mouse | fire |
| `1`-`5` | blaster, shotgun, grenade, rocket, rail |
| wheel | cycle weapons |
| `Tab` | scoreboard |
| `F1` | help overlay |
| `F2` | mute |
| `R` | restart the match |
| `Esc` | release the mouse |

## What is in it

**Movement** is a direct port of Quake III's `Pm_*` chain: friction, gravity,
ground and air acceleration, jump, then `PM_StepSlideMove` with an 18-unit step.
The air acceleration term is what makes air strafing work — it adds up to
`AIR_ACCEL * wishspeed * dt` along the wish direction every frame, so strafing
perpendicular to your motion keeps adding speed. Rocket jumps work because
explosions apply an impulse with an upward bias.

**Combat**: five weapons (blaster, shotgun, grenade launcher, rocket launcher,
railgun), hitscan and projectile traces, splash damage with line-of-sight
blocking, self-damage, quad damage, armour that absorbs two thirds, fall damage,
health/armour/ammo pickups and a quad room.

**Bots**: three AI fighters that perceive with ray traces, pick weapons by
range, strafe, air-strafe, hop, retreat when hurt, seek health, and rocket-jump
when the target is above them. They move through the same `move_actor` the
player uses, so they are bound by the same collision and the same physics.

**Match**: frag limit, time limit, respawn queue, spawn selection that avoids
living enemies, kill feed, scoreboard, centre messages and damage direction
indicators.

**Renderer**: directional shadow map, procedural sky with a sun disk and a
drifting cloud band, PBR-ish materials with normal mapping, up to sixteen
dynamic point lights, exponential fog, MSAA, a bloom chain and an ACES tonemap.
The HUD is an immediate-mode overlay drawn in pixel space with a hand-authored
8x16 bitmap font.

**Audio**: a cpal output stream mixing twenty-four synthesised clips with
distance attenuation and equal-power panning. If there is no audio device the
game runs silently instead of failing.

## Tests

```sh
cargo test          # 177 tests
```

The suite covers the math (vectors, matrices, planes, rays, AABBs), the
collision world (brush construction, ray casts, axis-separated sweeping,
step-up, no tunnelling, no jitter), the movement chain (jump height, max speed,
friction, air strafe, crouch, damage and armour), combat (traces, splash
falloff, wall-blocked splash, quad scaling, kills, self-kills, grenade bounce,
fall damage, pickups), the match loop (spawns, respawns, frag limit, weapon
wheel), the bot brain (perception, weapon choice, aim lead, determinism), the
renderer's uniform layouts and mip chain, the overlay's vertex bookkeeping, the
HUD's draw counts, and the three generated asset modules (font, textures, sfx).

## Layout

```
src/
  main.rs        window, input, fixed-timestep loop, scene assembly, bench mode
  lib.rs
  math.rs        vec/mat/plane/ray/AABB, all unit-tested
  rng.rs         PCG32, so every match is reproducible from a seed
  world.rs       convex brushes, box-hull collision, traces, radius damage
  gfx/
    backend.rs   wgpu device, surface, swapchain, camera, mip chain
    mesh.rs      vertex format, mesh builder, brush-to-mesh
    renderer.rs  shadow pass, sky, lit scene, bloom, ACES composite
    overlay.rs   immediate-mode HUD in pixel space
    font.rs      8x16 bitmap font, 95 glyphs, packed atlas
    texture.rs   ten seamless procedural materials + normal maps
    shaders/     scene, shadow, sky, post, overlay (WGSL)
  game/
    tuning.rs    every tunable number, in one place
    weapons.rs   the five weapons and five ammo types
    player.rs    actor state and the Quake III movement chain
    combat.rs    traces, projectiles, explosions, damage, pickups
    entities.rs  shared simulation state and the event queues
    bots.rs      perception, targeting, strafing, aim, weapon choice
    match_loop.rs the fixed-timestep server tick
    hud.rs       the HUD layout
    audio.rs     cpal mixer with spatial panning
    sfx.rs       twenty-four synthesised clips
    map.rs       the deathmatch arena
docs/            lane specs, architecture, balance
art/             screenshots written by the bench mode
```

See [docs/architecture.md](docs/architecture.md) for the frame pipeline and
[docs/balance.md](docs/balance.md) for the weapon and damage table.