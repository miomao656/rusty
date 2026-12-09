# Lane spec — `src/game/sfx.rs` (procedural sound effects)

You own **exactly one file**: `/Users/miomao/projects/engine/src/game/sfx.rs`.
Do not touch any other file. `src/game/mod.rs` already declares `pub mod sfx;`.

## What it is

Every sound in the game is synthesised at startup into mono f32 PCM — no audio files,
no downloads. The audio engine (written separately) mixes these clips into a stereo
stream, so your job is only: **make the clips**.

## Required public API (exact)

```rust
/// Sample rate every clip is synthesised at. The audio engine resamples if needed.
pub const SAMPLE_RATE: u32 = 48_000;

/// One synthesised sound.
#[derive(Clone, Debug)]
pub struct Clip {
    pub name: &'static str,
    /// Mono f32 samples in -1.0..=1.0, already peak-normalised to at most 1.0.
    pub samples: Vec<f32>,
    /// Length in seconds.
    pub seconds: f32,
}

/// Every sound the game can play.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sfx {
    Blaster,        // rapid electric zip, short, punchy
    Shotgun,        // broad low-mid boom with a metallic tail
    RocketFire,     // whoosh + thump as the rocket leaves
    RocketExplosion,// big low boom, noise burst, long decay
    GrenadeFire,    // tighter thump than the rocket
    GrenadeBounce,  // short metallic tick
    Rail,           // sharp cracking zap with a bright tail
    RailImpact,     // the railgun punching through something
    Hit,            // bullet/shotgun ping on metal
    HitFlesh,       // wet thud on a body
    Footstep,       // short scuff; the engine varies pitch
    Jump,           // soft cloth/impact blip
    Land,           // heavier footfall
    Pickup,         // bright ascending arpeggio blip
 PickupQuad,        // dramatic low riser + hit when quad damage is taken
    Armor,          // metallic shimmer pickup
    Health,         // soft chime pickup
    Ammo,           // mechanical clack pickup
    Spawn,          // teleport-in swell
    Death,          // descending collapse
    Score,          // two-tone frag confirmation
    UiClick,        // tiny menu tick
    Ambient,        // long looping-ish hum, at least 4 seconds
}

impl Sfx {
    /// Every variant in a stable order.
    pub const ALL: &'static [Sfx];
    /// Stable snake_case name, e.g. "rocket_explosion".
    pub fn name(self) -> &'static str;
    /// Base gain the mixer should use before distance attenuation (0..1).
    pub fn base_gain(self) -> f32;
    /// Whether the clip should loop (only `Ambient`).
    pub fn loops(self) -> bool;
    /// Rough pitch multiplier the engine may randomise per shot (e.g. footsteps).
    pub fn pitch_jitter(self) -> f32;
}

/// Synthesise every clip. Deterministic: identical output on every call.
pub fn synth() -> Vec<Clip>;

/// Synthesise one clip by id.
pub fn synth_one(id: Sfx) -> Clip;

/// Additively mix `clip` into `out` starting at `start`, scaled by `gain`.
/// Samples past the end of `out` are dropped. `out` is NOT cleared first.
pub fn mix(out: &mut [f32], clip: &Clip, start: usize, gain: f32);

/// Mix with linear interpolation playback rate (for pitch jitter) — `rate` 1.0 = normal.
pub fn mix_resampled(out: &mut [f32], clip: &Clip, start: usize, gain: f32, rate: f32);
```

## Sound design rules

- 48 kHz mono f32. Lengths: blaster 0.12 s, shotgun 0.35 s, rocket fire 0.25 s,
  rocket explosion 1.1 s, grenade fire 0.2 s, bounce 0.08 s, rail 0.3 s, rail impact 0.25 s,
  hit 0.09 s, hit flesh 0.12 s, footstep 0.07 s, jump 0.09 s, land 0.12 s, pickup 0.18 s,
  quad 1.2 s, armor 0.25 s, health 0.3 s, ammo 0.15 s, spawn 0.7 s, death 0.9 s,
  score 0.25 s, ui click 0.04 s, ambient 4.0 s.
- Build sounds from a small set of primitives inside the file: `sine`, `saw`, `square`,
  `triangle`, `noise` (seeded, deterministic), `envelope` (attack/decay/sustain/release,
  plus exponential decay), `lowpass`/`highpass` one-pole filters, `pitch sweep`,
  and a simple comb/feedback delay for metallic tails.
- Every clip must start and end at (or very near) zero amplitude — no clicks.
- Peak-normalise every clip to exactly 1.0 (or leave headroom if it sounds better, but
  never exceed 1.0).
- No `SystemTime`, no global state, no randomness without an explicit seeded LCG.
- `mix` and `mix_resampled` must clamp writes inside `out` and never panic on
  `start >= out.len()`.

## Tests (all must pass; `cargo test --lib sfx`)

1. Determinism: `synth()` twice → identical sample bytes for every clip.
2. Every clip is non-empty, finite (no NaN/inf), and `abs() <= 1.0`.
3. Every clip's first and last 64 samples have `abs() < 0.02` (no clicks).
4. Lengths match the table above within 10%.
5. `Sfx::ALL.len() == 24` and names are unique.
6. `mix` into a zero buffer produces non-zero output, and mixing at `start = out.len()`
   does not panic and writes nothing.
7. `mix_resampled` with `rate = 2.0` produces a clip that ends roughly half as far into
   the buffer as `rate = 1.0` (assert the last non-zero index is within 20%).
8. Spectral sanity: the blaster clip's zero-crossing rate is higher than the rocket
   explosion's (bright vs low), and the ambient clip's RMS is lower than the explosion's.
9. `loops()` is true only for `Ambient`; `base_gain()` is in 0.05..=1.0 for all.

## Style

- `std` only. No dependencies, no `unsafe`.
- One private `Synth` struct holding the seeded LCG and a scratch buffer.
- Document every public item, and put a short comment above each clip describing its
  recipe (e.g. "saw sweep 880->110 Hz through a lowpass, plus a noise click").