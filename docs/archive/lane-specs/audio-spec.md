# Lane spec — `src/game/audio.rs` (cpal mixer)

You own **exactly one file**: `src/game/audio.rs`. Do not touch any other file.
`src/game/mod.rs` already declares `pub mod audio;`.

## What it is

A real-time stereo mixer over a cpal output stream. The sfx bank in
`crate::game::sfx` is synthesised once at startup; your job is to play those
clips, spatialise them, and never block the game thread.

## Required public API (exact)

```rust
use crate::game::sfx::{self, Sfx, Clip};
use crate::math::Vec3;

/// One queued sound request.
#[derive(Clone, Debug)]
pub struct Voice {
    pub id: Sfx,
    pub pos: Vec3,
    pub gain: f32,
    pub rate: f32,
    pub started: bool,
    /// Samples already consumed.
    pub cursor: usize,
}

/// A looping ambient source.
#[derive(Clone, Debug)]
pub struct Loop {
    pub id: Sfx,
    pub cursor: usize,
    pub gain: f32,
}

/// The mixer. Cheap to create, must be `Send`.
pub struct Mixer {
    // fields yours
}

impl Mixer {
    /// Try to open the default output device. Returns `None` when no device
    /// exists or the stream fails — the game must keep running silently.
    pub fn new() -> Option<Mixer>;

    /// True when audio is actually playing.
    pub fn enabled(&self) -> bool;

    /// Queue a one-shot sound at a world position.
    pub fn play(&mut self, id: Sfx, pos: Vec3, gain: f32, rate: f32);

    /// Start or stop a looping sound.
    pub fn set_loop(&mut self, id: Sfx, on: bool, gain: f32);

    /// Move the listener. `right` is the camera's right vector, used for panning.
    pub fn set_listener(&mut self, pos: Vec3, right: Vec3, forward: Vec3);

    /// Master volume, 0..1.
    pub fn set_volume(&mut self, v: f32);

    /// Master volume getter.
    pub fn volume(&self) -> f32;

    /// Number of active voices, for the HUD and the tests.
    pub fn voice_count(&self) -> usize;

    /// Drop voices that have finished.
    pub fn reap(&mut self);

    /// Stop everything.
    pub fn stop_all(&mut self);

    /// Mix one block of stereo samples into `out` (`out.len()` is a multiple of 2).
    /// Called by the cpal callback; must not allocate and must not block.
    pub fn render_block(&mut self, out: &mut [f32]);

    /// Total samples played since start, for tests and the bench mode.
    pub fn samples_played(&self) -> u64;
}
```

## Behaviour rules

- Sample rate: use the device's default, but resample the 48 kHz clips by
  linear interpolation when the device runs at another rate.
- Distance attenuation: inverse-clamped, `gain / (1 + dist / reference)` with
  `reference = 220.0` ups, and silence beyond 4000 ups.
- Panning: `pan = clamp(dot(normalise(pos - listener), right), -1, 1)`, then
  equal-power: `left = cos((pan + 1) * pi/4)`, `right = sin((pan + 1) * pi/4)`.
- A voice whose clip has finished is dropped on the next `reap()`.
- Cap active voices at 24; the oldest non-looping voice is replaced when full.
- `render_block` must be allocation-free: keep a scratch buffer in the struct.
- Clipping: sum, then soft-clip with `x / (1 + |x|)` * 1.6 so a rocket volley
  does not crackle, and never exceed +-1.0.
- `Mixer::new()` returning `None` must be a normal outcome, not a panic. The
  game runs silently when it happens.
- The cpal stream callback must lock a mutex briefly and copy; never synthesise
  inside the callback.

## Tests (all must pass; `cargo test --lib audio`)

Tests must not depend on a real audio device — test the mixing maths directly by
constructing a `Mixer` with a synthetic clip bank.

1. `Mixer::mix_stereo` (expose it as a pub helper or test through `render_block`
   on a mixer built without a device) produces non-zero output for a voice at
   the listener position.
2. Panning: a voice straight ahead produces equal left and right; a voice fully
   to the right produces a louder right channel than left; a voice fully left
   the opposite.
3. Attenuation: a voice at 1000 ups is quieter than the same voice at 100 ups,
   and a voice at 5000 ups is silent.
4. `play` then `reap` after the clip length drops the voice.
5. Voice cap: pushing 40 one-shots leaves at most 24 voices.
6. `set_loop(true)` then `set_loop(false)` stops the loop; `voice_count` reflects it.
7. `render_block` with a silent mixer writes zeros and does not panic, including
   for an odd-length buffer (it must round down to whole frames).
8. Soft clipping: feeding a voice with gain 8.0 keeps every sample within +-1.0.
9. `samples_played` increases by the number of frames rendered.
10. `Mixer::new()` either returns a mixer or `None` without panicking, and
    `enabled()` agrees with which happened.

## Style

- Use only `cpal`, `crate::game::sfx` and `crate::math`. No other dependencies.
- `std::sync::Mutex` for the shared state between the game thread and the cpal
  callback; keep the critical section tiny.
- Document every public item, and comment the attenuation and panning formulas
  where they are applied.