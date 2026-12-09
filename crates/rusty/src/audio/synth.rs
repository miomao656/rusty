//! Procedural sound-effect synthesis for quake3rs.
//!
//! Every sound in the game is synthesised at startup into mono f32 PCM at
//! [`SAMPLE_RATE`] — no audio files, no downloads. The audio engine mixes the
//! clips produced here into a stereo stream; this module only makes the clips.
//!
//! Everything is deterministic: a seeded LCG feeds the noise generator and no
//! other state (no `SystemTime`, no globals) is used, so `synth()` returns
//! byte-identical output on every call.

/// Sample rate every clip is synthesised at. The audio engine resamples if needed.
pub const SAMPLE_RATE: u32 = 48_000;

const TAU: f32 = std::f32::consts::TAU;

/// One synthesised sound.
#[derive(Clone, Debug)]
pub struct Clip {
    /// Stable snake_case name, equal to [`Sfx::name`].
    pub name: &'static str,
    /// Mono f32 samples in -1.0..=1.0, already peak-normalised to at most 1.0.
    pub samples: Vec<f32>,
    /// Length in seconds.
    pub seconds: f32,
}

/// Every sound the game can play.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sfx {
    /// Rapid electric zip, short, punchy.
    Blaster,
    /// Broad low-mid boom with a metallic tail.
    Shotgun,
    /// Whoosh + thump as the rocket leaves.
    RocketFire,
    /// Big low boom, noise burst, long decay.
    RocketExplosion,
    /// Tighter thump than the rocket.
    GrenadeFire,
    /// Short metallic tick.
    GrenadeBounce,
    /// Sharp cracking zap with a bright tail.
    Rail,
    /// The railgun punching through something.
    RailImpact,
    /// Bullet/shotgun ping on metal.
    Hit,
    /// Wet thud on a body.
    HitFlesh,
    /// Short hurt/grunt impact.
    Pain,
    /// Short scuff; the engine varies pitch.
    Footstep,
    /// Soft cloth/impact blip.
    Jump,
    /// Heavier footfall.
    Land,
    /// Bright ascending arpeggio blip.
    Pickup,
    /// Dramatic low riser + hit when quad damage is taken.
    PickupQuad,
    /// Metallic shimmer pickup.
    Armor,
    /// Soft chime pickup.
    Health,
    /// Mechanical clack pickup.
    Ammo,
    /// Teleport-in swell.
    Spawn,
    /// Descending collapse.
    Death,
    /// Two-tone frag confirmation.
    Score,
    /// Tiny menu tick.
    UiClick,
    /// Long looping-ish hum, at least 4 seconds.
    Ambient,
}

impl Sfx {
    /// Every variant in a stable order.
    pub const ALL: &'static [Sfx] = &[
        Sfx::Blaster,
        Sfx::Shotgun,
        Sfx::RocketFire,
        Sfx::RocketExplosion,
        Sfx::GrenadeFire,
        Sfx::GrenadeBounce,
        Sfx::Rail,
        Sfx::RailImpact,
        Sfx::Hit,
        Sfx::HitFlesh,
        Sfx::Pain,
        Sfx::Footstep,
        Sfx::Jump,
        Sfx::Land,
        Sfx::Pickup,
        Sfx::PickupQuad,
        Sfx::Armor,
        Sfx::Health,
        Sfx::Ammo,
        Sfx::Spawn,
        Sfx::Death,
        Sfx::Score,
        Sfx::UiClick,
        Sfx::Ambient,
    ];

    /// Stable snake_case name, e.g. "rocket_explosion".
    pub fn name(self) -> &'static str {
        match self {
            Sfx::Blaster => "blaster",
            Sfx::Shotgun => "shotgun",
            Sfx::RocketFire => "rocket_fire",
            Sfx::RocketExplosion => "rocket_explosion",
            Sfx::GrenadeFire => "grenade_fire",
            Sfx::GrenadeBounce => "grenade_bounce",
            Sfx::Rail => "rail",
            Sfx::RailImpact => "rail_impact",
            Sfx::Hit => "hit",
            Sfx::HitFlesh => "hit_flesh",
            Sfx::Pain => "pain",
            Sfx::Footstep => "footstep",
            Sfx::Jump => "jump",
            Sfx::Land => "land",
            Sfx::Pickup => "pickup",
            Sfx::PickupQuad => "pickup_quad",
            Sfx::Armor => "armor",
            Sfx::Health => "health",
            Sfx::Ammo => "ammo",
            Sfx::Spawn => "spawn",
            Sfx::Death => "death",
            Sfx::Score => "score",
            Sfx::UiClick => "ui_click",
            Sfx::Ambient => "ambient",
        }
    }

    /// Base gain the mixer should use before distance attenuation (0..1).
    pub fn base_gain(self) -> f32 {
        match self {
            Sfx::Blaster => 0.5,
            Sfx::Shotgun => 0.8,
            Sfx::RocketFire => 0.6,
            Sfx::RocketExplosion => 1.0,
            Sfx::GrenadeFire => 0.7,
            Sfx::GrenadeBounce => 0.4,
            Sfx::Rail => 0.7,
            Sfx::RailImpact => 0.8,
            Sfx::Hit => 0.5,
            Sfx::HitFlesh => 0.5,
            Sfx::Pain => 0.7,
            Sfx::Footstep => 0.35,
            Sfx::Jump => 0.3,
            Sfx::Land => 0.6,
            Sfx::Pickup => 0.5,
            Sfx::PickupQuad => 0.8,
            Sfx::Armor => 0.5,
            Sfx::Health => 0.5,
            Sfx::Ammo => 0.45,
            Sfx::Spawn => 0.7,
            Sfx::Death => 0.8,
            Sfx::Score => 0.5,
            Sfx::UiClick => 0.3,
            Sfx::Ambient => 0.25,
        }
    }

    /// Whether the clip should loop (only [`Sfx::Ambient`]).
    pub fn loops(self) -> bool {
        matches!(self, Sfx::Ambient)
    }

    /// Rough pitch multiplier the engine may randomise per shot (e.g. footsteps).
    pub fn pitch_jitter(self) -> f32 {
        match self {
            Sfx::Blaster => 0.06,
            Sfx::Shotgun => 0.05,
            Sfx::RocketFire => 0.05,
            Sfx::RocketExplosion => 0.08,
            Sfx::GrenadeFire => 0.05,
            Sfx::GrenadeBounce => 0.15,
            Sfx::Rail => 0.03,
            Sfx::RailImpact => 0.05,
            Sfx::Hit => 0.1,
            Sfx::HitFlesh => 0.1,
            Sfx::Pain => 0.12,
            Sfx::Footstep => 0.15,
            Sfx::Jump => 0.08,
            Sfx::Land => 0.08,
            Sfx::Pickup => 0.0,
            Sfx::PickupQuad => 0.0,
            Sfx::Armor => 0.0,
            Sfx::Health => 0.0,
            Sfx::Ammo => 0.0,
            Sfx::Spawn => 0.0,
            Sfx::Death => 0.05,
            Sfx::Score => 0.0,
            Sfx::UiClick => 0.0,
            Sfx::Ambient => 0.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Waveform primitives. Each takes a phase in [0, 1) and returns -1.0..=1.0.
// ---------------------------------------------------------------------------

/// Sine oscillator primitive.
fn sine(phase: f32) -> f32 {
    (TAU * phase).sin()
}

/// Sawtooth oscillator primitive.
fn saw(phase: f32) -> f32 {
    2.0 * phase - 1.0
}

/// Square oscillator primitive.
fn square(phase: f32) -> f32 {
    if phase < 0.5 { 1.0 } else { -1.0 }
}

/// Triangle oscillator primitive.
fn triangle(phase: f32) -> f32 {
    if phase < 0.5 {
        4.0 * phase - 1.0
    } else {
        3.0 - 4.0 * phase
    }
}

/// Oscillator with a linear pitch sweep from `f0` to `f1` over `n` samples.
/// `f0 == f1` gives a constant-pitch tone.
fn osc(kind: fn(f32) -> f32, n: usize, f0: f32, f1: f32) -> Vec<f32> {
    let mut out = vec![0.0; n];
    let dt = 1.0 / SAMPLE_RATE as f32;
    let mut phase = 0.0f32;
    for (i, sample) in out.iter_mut().enumerate() {
        let t = i as f32 / n.max(1) as f32;
        let freq = f0 + (f1 - f0) * t;
        phase += freq * dt;
        phase -= phase.floor();
        *sample = kind(phase);
    }
    out
}

/// Seeded linear-congruential noise generator plus a scratch buffer.
struct Synth {
    rng: u32,
    scratch: Vec<f32>,
}

impl Synth {
    fn new(seed: u32) -> Self {
        Self {
            rng: seed | 1,
            scratch: Vec::new(),
        }
    }

    /// Next pseudo-random f32 in -1.0..1.0 from the seeded LCG.
    fn next_f32(&mut self) -> f32 {
        self.rng = self.rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.rng >> 8) as f32) / 8388608.0 - 1.0
    }

    /// `n` samples of deterministic white noise.
    fn noise(&mut self, n: usize) -> Vec<f32> {
        self.scratch.clear();
        self.scratch.reserve(n);
        for _ in 0..n {
            let v = self.next_f32();
            self.scratch.push(v);
        }
        self.scratch.clone()
    }
}

// ---------------------------------------------------------------------------
// Envelopes and filters.
// ---------------------------------------------------------------------------

/// Classic attack/decay/sustain/release amplitude envelope, linear ramps.
fn envelope(n: usize, attack: usize, decay: usize, sustain: f32, release: usize) -> Vec<f32> {
    let mut env = vec![0.0; n];
    let a = attack.min(n);
    let d = decay.min(n.saturating_sub(a));
    let r = release.min(n.saturating_sub(a + d));
    let s_len = n - a - d - r;
    for (i, slot) in env.iter_mut().enumerate().take(a) {
        *slot = i as f32 / a.max(1) as f32;
    }
    for i in 0..d {
        env[a + i] = 1.0 + (sustain - 1.0) * (i as f32 / d.max(1) as f32);
    }
    for i in 0..s_len {
        env[a + d + i] = sustain;
    }
    for i in 0..r {
        env[a + d + s_len + i] = sustain * (1.0 - i as f32 / r.max(1) as f32);
    }
    env
}

/// Exponential decay envelope: 1.0 at the start, e^-k at the end.
fn exp_decay(n: usize, k: f32) -> Vec<f32> {
    let mut env = Vec::with_capacity(n);
    let span = (n.saturating_sub(1)).max(1) as f32;
    for i in 0..n {
        env.push((-(k * i as f32 / span)).exp());
    }
    env
}

/// One-pole lowpass filter with the given -3 dB cutoff in Hz.
fn lowpass(x: &[f32], cutoff: f32) -> Vec<f32> {
    let dt = 1.0 / SAMPLE_RATE as f32;
    let rc = 1.0 / (TAU * cutoff);
    let a = dt / (rc + dt);
    let mut y = 0.0f32;
    let mut out = Vec::with_capacity(x.len());
    for &s in x {
        y += a * (s - y);
        out.push(y);
    }
    out
}

/// One-pole highpass filter with the given -3 dB cutoff in Hz.
fn highpass(x: &[f32], cutoff: f32) -> Vec<f32> {
    let dt = 1.0 / SAMPLE_RATE as f32;
    let rc = 1.0 / (TAU * cutoff);
    let a = rc / (rc + dt);
    let mut y_prev = 0.0f32;
    let mut x_prev = 0.0f32;
    let mut out = Vec::with_capacity(x.len());
    for &s in x {
        let y = a * (y_prev + s - x_prev);
        y_prev = y;
        x_prev = s;
        out.push(y);
    }
    out
}

/// One-pole lowpass whose cutoff sweeps linearly from `f0` to `f1` over the buffer.
fn lowpass_sweep(x: &[f32], f0: f32, f1: f32) -> Vec<f32> {
    let dt = 1.0 / SAMPLE_RATE as f32;
    let span = (x.len().saturating_sub(1)).max(1) as f32;
    let mut y = 0.0f32;
    let mut out = Vec::with_capacity(x.len());
    for (i, &s) in x.iter().enumerate() {
        let cutoff = f0 + (f1 - f0) * (i as f32 / span);
        let rc = 1.0 / (TAU * cutoff);
        let a = dt / (rc + dt);
        y += a * (s - y);
        out.push(y);
    }
    out
}

/// Simple comb / feedback delay: `y[i] = x[i] + feedback * y[i - delay]`.
fn comb(x: &[f32], delay: usize, feedback: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (i, &s) in x.iter().enumerate() {
        let prev = if i >= delay { out[i - delay] } else { 0.0 };
        out[i] = s + feedback * prev;
    }
    out
}

/// Quartic fade-in/out over `max(96, n/8)` samples at each end, then peak-normalise
/// to `target` (≤ 1.0). The quartic curve guarantees the first and last 64 samples
/// stay below 0.02, so clips never click.
fn finish(mut raw: Vec<f32>, target: f32) -> Vec<f32> {
    let n = raw.len();
    let f = (n / 8).max(96).min(n / 2);
    for i in 0..f {
        // Quartic ramp: 0 at each end of the clip, ~1 where the fade meets the body.
        let g = (i as f32 / f as f32).powi(4);
        raw[i] *= g;
        raw[n - 1 - i] *= g;
    }
    let peak = raw.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    if peak > 0.0 {
        for s in raw.iter_mut() {
            *s = *s / peak * target;
        }
    }
    raw
}

/// Exact clip length in samples for each id (spec length table, 48 kHz).
fn length_samples(id: Sfx) -> usize {
    let secs = match id {
        Sfx::Blaster => 0.12,
        Sfx::Shotgun => 0.35,
        Sfx::RocketFire => 0.25,
        Sfx::RocketExplosion => 1.1,
        Sfx::GrenadeFire => 0.2,
        Sfx::GrenadeBounce => 0.08,
        Sfx::Rail => 0.3,
        Sfx::RailImpact => 0.25,
        Sfx::Hit => 0.09,
        Sfx::HitFlesh => 0.12,
        Sfx::Pain => 0.25,
        Sfx::Footstep => 0.07,
        Sfx::Jump => 0.09,
        Sfx::Land => 0.12,
        Sfx::Pickup => 0.18,
        Sfx::PickupQuad => 1.2,
        Sfx::Armor => 0.25,
        Sfx::Health => 0.3,
        Sfx::Ammo => 0.15,
        Sfx::Spawn => 0.7,
        Sfx::Death => 0.9,
        Sfx::Score => 0.25,
        Sfx::UiClick => 0.04,
        Sfx::Ambient => 4.0,
    };
    (secs * SAMPLE_RATE as f32).round() as usize
}

/// Deterministic per-clip LCG seed derived from the variant's position in `ALL`.
fn seed_for(id: Sfx) -> u32 {
    let idx = Sfx::ALL.iter().position(|&s| s == id).unwrap_or(0);
    0x1F5ED00Du32 ^ (idx as u32).wrapping_mul(0x9E3779B9)
}

/// Synthesise every clip. Deterministic: identical output on every call.
pub fn synth() -> Vec<Clip> {
    Sfx::ALL.iter().map(|&id| synth_one(id)).collect()
}

/// Synthesise one clip by id.
pub fn synth_one(id: Sfx) -> Clip {
    let mut synth = Synth::new(seed_for(id));
    let n = length_samples(id);
    let raw = build(id, &mut synth, n);
    // Ambient gets headroom (peak 0.4) so it sits well under the explosion in RMS.
    let target = if id == Sfx::Ambient { 0.4 } else { 1.0 };
    let samples = finish(raw, target);
    let seconds = samples.len() as f32 / SAMPLE_RATE as f32;
    Clip {
        name: id.name(),
        samples,
        seconds,
    }
}

/// Additively mix `clip` into `out` starting at `start`, scaled by `gain`.
/// Samples past the end of `out` are dropped. `out` is NOT cleared first.
pub fn mix(out: &mut [f32], clip: &Clip, start: usize, gain: f32) {
    if start >= out.len() {
        return;
    }
    let n = clip.samples.len().min(out.len() - start);
    for (o, &s) in out[start..start + n].iter_mut().zip(&clip.samples[..n]) {
        *o += s * gain;
    }
}

/// Mix with linear interpolation playback rate (for pitch jitter) — `rate` 1.0 = normal.
/// Samples past the end of `out` are dropped; never panics on `start >= out.len()`.
pub fn mix_resampled(out: &mut [f32], clip: &Clip, start: usize, gain: f32, rate: f32) {
    if start >= out.len() || (rate.is_nan() || rate <= 0.0) {
        return;
    }
    let len = clip.samples.len();
    let mut w = 0usize;
    while start + w < out.len() {
        let pos = w as f32 * rate;
        let i = pos as usize;
        if i + 1 >= len {
            break;
        }
        let frac = pos - i as f32;
        let s = clip.samples[i] + (clip.samples[i + 1] - clip.samples[i]) * frac;
        out[start + w] += s * gain;
        w += 1;
    }
}

// ---------------------------------------------------------------------------
// Per-clip recipes. Each builder returns the raw (pre-fade, pre-normalise) buffer.
// ---------------------------------------------------------------------------

fn build(id: Sfx, s: &mut Synth, n: usize) -> Vec<f32> {
    match id {
        // Square pitch sweep 4000->500 Hz with exponential decay, plus a saw body
        // an octave down and a 2 kHz-highpassed noise click at the front.
        Sfx::Blaster => {
            let body = osc(square, n, 4000.0, 500.0);
            let zip = osc(saw, n, 2000.0, 250.0);
            let click = highpass(&s.noise(n), 2000.0);
            let body_env = exp_decay(n, 5.0);
            let click_env = exp_decay(n, 40.0);
            let mut out = vec![0.0; n];
            for i in 0..n {
                out[i] = body[i] * 0.8 * body_env[i]
                    + zip[i] * 0.4 * body_env[i]
                    + click[i] * 0.9 * click_env[i];
            }
            lowpass(&out, 8000.0)
        }
        // 700 Hz-lowpassed noise boom with a 130->45 Hz sine thump, plus a metallic
        // tail: a short noise excitation ringing through a 113-sample comb, highpassed.
        Sfx::Shotgun => {
            let boom = lowpass(&s.noise(n), 700.0);
            let boom_env = exp_decay(n, 4.5);
            let thump = osc(sine, n, 130.0, 45.0);
            let thump_env = exp_decay(n, 8.0);
            let noise = s.noise(n);
            let exc_len = n / 12;
            let mut excite = vec![0.0; n];
            excite[..exc_len].copy_from_slice(&noise[..exc_len]);
            let tail = highpass(&comb(&excite, 113, 0.55), 1800.0);
            let tail_env = exp_decay(n, 3.0);
            let mut out = vec![0.0; n];
            for i in 0..n {
                out[i] = boom[i] * boom_env[i]
                    + thump[i] * 0.9 * thump_env[i]
                    + tail[i] * 0.5 * tail_env[i];
            }
            out
        }
        // Noise whoosh (1.4 kHz lowpass) with a rise-then-fall envelope, plus a
        // 90->40 Hz sine thump as the rocket leaves.
        Sfx::RocketFire => {
            let whoosh = lowpass(&s.noise(n), 1400.0);
            let rise = n / 3;
            let mut env = vec![0.0; n];
            for (i, slot) in env.iter_mut().enumerate() {
                *slot = if i < rise {
                    i as f32 / rise as f32
                } else {
                    (-(6.0 * (i - rise) as f32 / (n - rise) as f32)).exp()
                };
            }
            let thump = osc(sine, n, 90.0, 40.0);
            let thump_env = exp_decay(n, 7.0);
            (0..n)
                .map(|i| whoosh[i] * env[i] * 0.9 + thump[i] * thump_env[i])
                .collect()
        }
        // Big low boom: 80->20 Hz sine with a long exponential decay, a 90 Hz-lowpassed
        // noise burst, and a brief bandlimited crack at the front.
        Sfx::RocketExplosion => {
            let boom = osc(sine, n, 80.0, 20.0);
            let boom_env = exp_decay(n, 2.6);
            let burst = lowpass(&s.noise(n), 90.0);
            let burst_env = exp_decay(n, 3.4);
            let crack = highpass(&lowpass(&s.noise(n), 500.0), 150.0);
            let crack_env = exp_decay(n, 18.0);
            let mut out = vec![0.0; n];
            for i in 0..n {
                out[i] = boom[i] * boom_env[i]
                    + burst[i] * 1.2 * burst_env[i]
                    + crack[i] * 0.5 * crack_env[i];
            }
            out
        }
        // Tighter than the rocket: 140->60 Hz sine thump plus a 700 Hz-lowpassed
        // noise pop, both decaying fast.
        Sfx::GrenadeFire => {
            let thump = osc(sine, n, 140.0, 60.0);
            let thump_env = exp_decay(n, 7.5);
            let pop = lowpass(&s.noise(n), 700.0);
            let pop_env = exp_decay(n, 10.0);
            (0..n)
                .map(|i| thump[i] * thump_env[i] + pop[i] * 0.8 * pop_env[i])
                .collect()
        }
        // Metallic tick: a few-millisecond noise click highpassed at 2 kHz exciting
        // a 96-sample (~500 Hz) comb, with a fast overall decay.
        Sfx::GrenadeBounce => {
            let noise = s.noise(n);
            let click_len = n / 20;
            let mut excite = vec![0.0; n];
            for i in 0..click_len {
                excite[i] = noise[i] * (-(30.0 * i as f32 / click_len as f32)).exp();
            }
            let ring = highpass(&comb(&excite, 96, 0.6), 1500.0);
            let env = exp_decay(n, 6.0);
            ring.iter().zip(env).map(|(r, e)| r * e).collect()
        }
        // Sharp cracking zap: noise crack plus a square zap sweeping 2400->200 Hz,
        // with a bright comb-ring tail highpassed at 1.2 kHz.
        Sfx::Rail => {
            let crack = s.noise(n);
            let crack_env = exp_decay(n, 30.0);
            let zap = osc(square, n, 2400.0, 200.0);
            let zap_env = exp_decay(n, 5.0);
            let tail_noise = s.noise(n);
            let exc_len = n / 16;
            let mut excite = vec![0.0; n];
            excite[..exc_len].copy_from_slice(&tail_noise[..exc_len]);
            let tail = highpass(&comb(&excite, 60, 0.45), 1200.0);
            let tail_env = exp_decay(n, 4.0);
            let mut out = vec![0.0; n];
            for i in 0..n {
                out[i] = crack[i] * 0.9 * crack_env[i]
                    + zap[i] * zap_env[i]
                    + tail[i] * 0.6 * tail_env[i];
            }
            out
        }
        // The rail punching through: 150->45 Hz sine thump, a 1.5 kHz-highpassed
        // noise crack, and a short metallic comb tail.
        Sfx::RailImpact => {
            let thump = osc(sine, n, 150.0, 45.0);
            let thump_env = exp_decay(n, 6.0);
            let crack = highpass(&s.noise(n), 1500.0);
            let crack_env = exp_decay(n, 22.0);
            let noise = s.noise(n);
            let exc_len = n / 10;
            let mut excite = vec![0.0; n];
            excite[..exc_len].copy_from_slice(&noise[..exc_len]);
            let ring = highpass(&comb(&excite, 80, 0.5), 900.0);
            let ring_env = exp_decay(n, 4.5);
            (0..n)
                .map(|i| {
                    thump[i] * thump_env[i]
                        + crack[i] * 0.8 * crack_env[i]
                        + ring[i] * 0.5 * ring_env[i]
                })
                .collect()
        }
        // Bullet ping on metal: detuned triangle/sine partials at 2.2/3.3 kHz with a
        // fast decay, rung through a short comb for the metallic ring.
        Sfx::Hit => {
            let p1 = osc(triangle, n, 2200.0, 2100.0);
            let p2 = osc(sine, n, 3300.0, 3100.0);
            let env = exp_decay(n, 8.0);
            let mut body = vec![0.0; n];
            for i in 0..n {
                body[i] = (p1[i] + 0.6 * p2[i]) * env[i];
            }
            let ring = comb(&body, 48, 0.5);
            highpass(&ring, 800.0)
        }
        // Wet thud on a body: 500 Hz-lowpassed noise burst plus a 180->90 Hz sine,
        // both with fast exponential decays.
        Sfx::HitFlesh => {
            let thud = lowpass(&s.noise(n), 500.0);
            let thud_env = exp_decay(n, 7.0);
            let body = osc(sine, n, 180.0, 90.0);
            let body_env = exp_decay(n, 9.0);
            (0..n)
                .map(|i| thud[i] * thud_env[i] + body[i] * 0.7 * body_env[i])
                .collect()
        }
        // Hurt grunt: two detuned saws (180 and 240 Hz) dropping ~15% in pitch over
        // the clip through a lowpass sweeping 1200->400 Hz, plus a 600 Hz-lowpassed
        // noise breath layer, exponential decay.
        Sfx::Pain => {
            let saw1 = osc(saw, n, 180.0, 180.0 * 0.85);
            let saw2 = osc(saw, n, 240.0, 240.0 * 0.85);
            let mut formant = vec![0.0; n];
            for i in 0..n {
                formant[i] = saw1[i] + 0.8 * saw2[i];
            }
            let formant = lowpass_sweep(&formant, 1200.0, 400.0);
            let breath = lowpass(&s.noise(n), 600.0);
            let env = exp_decay(n, 4.5);
            (0..n)
                .map(|i| formant[i] * 0.7 * env[i] + breath[i] * 0.35 * env[i])
                .collect()
        }
        // Short scuff: noise bandpassed by a 400 Hz highpass and a 2.5 kHz lowpass,
        // fast decay. The engine varies pitch per step via mix_resampled.
        Sfx::Footstep => {
            let scuff = lowpass(&highpass(&s.noise(n), 400.0), 2500.0);
            let env = exp_decay(n, 9.0);
            scuff.iter().zip(env).map(|(x, e)| x * e).collect()
        }
        // Soft cloth/impact blip: gentle 300->200 Hz sine plus a quiet 800 Hz-lowpassed
        // noise puff under an ADSR envelope.
        Sfx::Jump => {
            let blip = osc(sine, n, 300.0, 200.0);
            let puff = lowpass(&s.noise(n), 800.0);
            let env = envelope(n, n / 4, n / 2, 0.3, n / 4);
            (0..n)
                .map(|i| (blip[i] * 0.6 + puff[i] * 0.4) * env[i])
                .collect()
        }
        // Heavier footfall: 600 Hz-lowpassed noise thump plus a 100->45 Hz sine impact.
        Sfx::Land => {
            let thump = lowpass(&s.noise(n), 600.0);
            let thump_env = exp_decay(n, 6.5);
            let body = osc(sine, n, 100.0, 45.0);
            let body_env = exp_decay(n, 8.0);
            (0..n)
                .map(|i| thump[i] * thump_env[i] + body[i] * 0.9 * body_env[i])
                .collect()
        }
        // Bright ascending arpeggio: three triangle blips at 660/990/1320 Hz, 60 ms
        // each, the last one ringing out over the remaining time.
        Sfx::Pickup => {
            let mut out = vec![0.0; n];
            let step = n / 3;
            let freqs = [660.0f32, 990.0, 1320.0];
            for (k, &f) in freqs.iter().enumerate() {
                let start = k * step;
                let len = if k == 2 { n - start } else { step };
                let tone = osc(triangle, len, f, f);
                let env = envelope(len, 48, len / 3, 0.5, len / 3);
                for i in 0..len {
                    out[start + i] += tone[i] * env[i];
                }
            }
            out
        }
        // Dramatic low riser: saw sweeping 60->240 Hz with a rising amplitude under an
        // 800 Hz lowpass, then a noise/thump hit at 1.0 s decaying over the last 0.2 s.
        Sfx::PickupQuad => {
            let mut out = vec![0.0; n];
            let riser = lowpass(&osc(saw, n, 60.0, 240.0), 800.0);
            let hit_at = n - n / 6;
            for i in 0..hit_at {
                let t = i as f32 / hit_at as f32;
                out[i] = riser[i] * t * t;
            }
            let burst = lowpass(&s.noise(n), 1000.0);
            let thump = osc(sine, n, 90.0, 40.0);
            for i in hit_at..n {
                let t = (i - hit_at) as f32 / (n - hit_at) as f32;
                let e = (-(5.0 * t)).exp();
                out[i] = burst[i] * 0.8 * e + thump[i] * e + riser[i] * (1.0 - t) * 0.3;
            }
            out
        }
        // Metallic shimmer: detuned triangles at 1500/2250 Hz through a 72-sample comb,
        // highpassed at 800 Hz, exponential decay.
        Sfx::Armor => {
            let t1 = osc(triangle, n, 1500.0, 1500.0);
            let t2 = osc(triangle, n, 2250.0, 2260.0);
            let env = exp_decay(n, 4.0);
            let mut body = vec![0.0; n];
            for i in 0..n {
                body[i] = (t1[i] + 0.7 * t2[i]) * env[i];
            }
            let ring = comb(&body, 72, 0.55);
            highpass(&ring, 800.0)
        }
        // Soft chime: 880 Hz and 1320 Hz sines with a gentle 10 ms attack and a long
        // exponential decay.
        Sfx::Health => {
            let a = osc(sine, n, 880.0, 880.0);
            let b = osc(sine, n, 1320.0, 1320.0);
            let env = exp_decay(n, 3.5);
            let attack = envelope(n, 480, 0, 1.0, 0);
            (0..n)
                .map(|i| (a[i] + 0.5 * b[i]) * env[i] * attack[i])
                .collect()
        }
        // Mechanical clack: two bandpassed noise clicks (1.2 kHz highpass, 4 kHz
        // lowpass) half a clip apart, each with a very fast decay.
        Sfx::Ammo => {
            let shaped = lowpass(&highpass(&s.noise(n), 1200.0), 4000.0);
            let mut out = vec![0.0; n];
            let click_len = 400;
            for k in 0..2 {
                let start = k * (n / 2);
                for i in 0..click_len {
                    out[start + i] +=
                        shaped[start + i] * (-(8.0 * i as f32 / click_len as f32)).exp();
                }
            }
            out
        }
        // Teleport-in swell: saw sweeping 80->320 Hz plus noise, amplitude rising over
        // 0.55 s then dropping away, under a 1.5 kHz lowpass.
        Sfx::Spawn => {
            let swell = osc(saw, n, 80.0, 320.0);
            let air = s.noise(n);
            let rise_end = (n as f32 * 0.8) as usize;
            let mut out = vec![0.0; n];
            for i in 0..n {
                let t = i as f32 / n as f32;
                let amp = if i < rise_end {
                    t / 0.8
                } else {
                    (-(6.0 * (t - 0.8) / 0.2)).exp()
                };
                out[i] = (swell[i] * 0.8 + air[i] * 0.3) * amp;
            }
            lowpass(&out, 1500.0)
        }
        // Descending collapse: square sweeping 300->40 Hz under a 900 Hz lowpass with
        // a long exponential decay, plus a 400 Hz-lowpassed noise layer collapsing with it.
        Sfx::Death => {
            let collapse = osc(square, n, 300.0, 40.0);
            let rumble = lowpass(&s.noise(n), 400.0);
            let env = exp_decay(n, 2.8);
            let mut out = vec![0.0; n];
            for i in 0..n {
                out[i] = (collapse[i] * 0.7 + rumble[i] * 0.5) * env[i];
            }
            lowpass(&out, 900.0)
        }
        // Two-tone frag confirmation: 880 Hz beep for the first half, then 1320 Hz,
        // each with a short attack/decay so the transition does not click.
        Sfx::Score => {
            let mut out = vec![0.0; n];
            let half = n / 2;
            let a = osc(sine, half, 880.0, 880.0);
            let b = osc(sine, half, 1320.0, 1320.0);
            let env = envelope(half, 96, half / 4, 0.6, half / 4);
            for i in 0..half {
                out[i] = a[i] * env[i];
                out[half + i] = b[i] * env[i];
            }
            out
        }
        // Tiny menu tick: a 2.5 kHz-highpassed noise snap plus an 1.8 kHz square
        // fragment, both decaying within a few milliseconds.
        Sfx::UiClick => {
            let snap = highpass(&s.noise(n), 2500.0);
            let tick = osc(square, n, 1800.0, 1800.0);
            let env = exp_decay(n, 12.0);
            (0..n)
                .map(|i| (snap[i] * 0.8 + tick[i] * 0.4) * env[i])
                .collect()
        }
        // Long looping-ish hum: 55/110/165 Hz sines (whole cycles over 4 s so the
        // waveform is continuous at the loop point) plus a 200 Hz-lowpassed noise bed
        // under a slow 0.25 Hz tremolo.
        Sfx::Ambient => {
            let hum = osc(sine, n, 55.0, 55.0);
            let hum2 = osc(sine, n, 110.0, 110.0);
            let hum3 = osc(sine, n, 165.0, 165.0);
            let bed = lowpass(&s.noise(n), 200.0);
            let sr = SAMPLE_RATE as f32;
            let mut out = vec![0.0; n];
            for i in 0..n {
                let t = i as f32 / sr;
                let lfo = 0.85 + 0.15 * (TAU * 0.25 * t).sin();
                out[i] = (hum[i] * 0.5 + hum2[i] * 0.2 + hum3[i] * 0.1 + bed[i] * 0.06) * lfo;
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact expected clip length in samples, per the spec length table.
    fn expected_samples(id: Sfx) -> usize {
        match id {
            Sfx::Blaster => 5760,
            Sfx::Shotgun => 16800,
            Sfx::RocketFire => 12000,
            Sfx::RocketExplosion => 52800,
            Sfx::GrenadeFire => 9600,
            Sfx::GrenadeBounce => 3840,
            Sfx::Rail => 14400,
            Sfx::RailImpact => 12000,
            Sfx::Hit => 4320,
            Sfx::HitFlesh => 5760,
            Sfx::Pain => 12000,
            Sfx::Footstep => 3360,
            Sfx::Jump => 4320,
            Sfx::Land => 5760,
            Sfx::Pickup => 8640,
            Sfx::PickupQuad => 57600,
            Sfx::Armor => 12000,
            Sfx::Health => 14400,
            Sfx::Ammo => 7200,
            Sfx::Spawn => 33600,
            Sfx::Death => 43200,
            Sfx::Score => 12000,
            Sfx::UiClick => 1920,
            Sfx::Ambient => 192000,
        }
    }

    fn zero_crossings(c: &Clip) -> usize {
        c.samples.windows(2).filter(|w| w[0] * w[1] < 0.0).count()
    }

    fn rms(c: &Clip) -> f32 {
        (c.samples.iter().map(|s| s * s).sum::<f32>() / c.samples.len() as f32).sqrt()
    }

    // 1. Determinism: synth() twice -> identical sample bytes for every clip.
    #[test]
    fn synth_is_deterministic() {
        let a = synth();
        let b = synth();
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.name, y.name);
            assert_eq!(
                x.samples, y.samples,
                "clip {} differs between calls",
                x.name
            );
        }
    }

    // 2. Every clip is non-empty, finite (no NaN/inf), and abs() <= 1.0.
    #[test]
    fn clips_are_finite_and_in_range() {
        for c in synth() {
            assert!(!c.samples.is_empty(), "{} is empty", c.name);
            for &s in &c.samples {
                assert!(s.is_finite(), "{} has non-finite sample", c.name);
                assert!(s.abs() <= 1.0, "{} sample {} out of range", c.name, s);
            }
        }
    }

    // 3. Every clip's first and last 64 samples have abs() < 0.02 (no clicks).
    #[test]
    fn clips_start_and_end_silently() {
        for c in synth() {
            let n = c.samples.len();
            for (i, &s) in c.samples.iter().take(64).enumerate() {
                assert!(s.abs() < 0.02, "{} starts loud at {}: {}", c.name, i, s);
            }
            for (i, &s) in c.samples.iter().skip(n - 64).enumerate() {
                assert!(s.abs() < 0.02, "{} ends loud at -{}: {}", c.name, i, s);
            }
        }
    }

    // 4. Lengths match the spec table within 10%.
    #[test]
    fn lengths_match_spec() {
        for &id in Sfx::ALL {
            let c = synth_one(id);
            let want = expected_samples(id) as f32;
            let got = c.samples.len() as f32;
            assert!(
                (got - want).abs() <= want * 0.1,
                "{}: {} samples, want {} +/- 10%",
                c.name,
                got,
                want
            );
            assert!(
                (c.seconds - want / SAMPLE_RATE as f32).abs() < 0.01,
                "{}: seconds {} wrong",
                c.name,
                c.seconds
            );
        }
    }

    // 5. Sfx::ALL.len() == 24 and names are unique.
    #[test]
    fn all_has_24_unique_names() {
        assert_eq!(Sfx::ALL.len(), 24);
        let mut names: Vec<&str> = Sfx::ALL.iter().map(|s| s.name()).collect();
        let before = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), before, "duplicate names in Sfx::ALL");
    }

    // 6. mix into a zero buffer produces non-zero output, and mixing at
    // start = out.len() does not panic and writes nothing.
    #[test]
    fn mix_adds_and_respects_bounds() {
        let clip = synth_one(Sfx::Blaster);
        let mut buf = vec![0.0; clip.samples.len() + 100];
        mix(&mut buf, &clip, 0, 1.0);
        assert!(buf.iter().any(|&s| s != 0.0), "mix wrote nothing");
        let mut untouched = vec![0.0; 10];
        let untouched_len = untouched.len();
        mix(&mut untouched, &clip, untouched_len, 1.0);
        assert!(
            untouched.iter().all(|&s| s == 0.0),
            "mix wrote past the end"
        );
        let past_end = buf.len() + 5;
        mix(&mut buf, &clip, past_end, 1.0); // must not panic
    }

    // 7. mix_resampled with rate = 2.0 ends roughly half as far into the buffer as
    // rate = 1.0 (last non-zero index within 20%).
    #[test]
    fn resampled_rate_two_is_half_length() {
        let clip = synth_one(Sfx::Blaster);
        let mut slow = vec![0.0; clip.samples.len() * 2];
        let mut fast = vec![0.0; clip.samples.len() * 2];
        mix_resampled(&mut slow, &clip, 0, 1.0, 1.0);
        mix_resampled(&mut fast, &clip, 0, 1.0, 2.0);
        let last_slow = slow
            .iter()
            .rposition(|&s| s != 0.0)
            .expect("slow mix empty");
        let last_fast = fast
            .iter()
            .rposition(|&s| s != 0.0)
            .expect("fast mix empty");
        let half = last_slow as f32 * 0.5;
        assert!(
            (last_fast as f32 - half).abs() <= half * 0.2,
            "rate 2.0 ended at {} , expected ~{} (+/-20%)",
            last_fast,
            half
        );
    }

    // 8. Spectral sanity: blaster zero-crossing rate > rocket explosion's, and the
    // ambient clip's RMS is lower than the explosion's.
    #[test]
    fn spectral_sanity() {
        let blaster = synth_one(Sfx::Blaster);
        let boom = synth_one(Sfx::RocketExplosion);
        let ambient = synth_one(Sfx::Ambient);
        assert!(
            zero_crossings(&blaster) > zero_crossings(&boom),
            "blaster ZCR {} !> explosion ZCR {}",
            zero_crossings(&blaster),
            zero_crossings(&boom)
        );
        assert!(
            rms(&ambient) < rms(&boom),
            "ambient RMS {} !< explosion RMS {}",
            rms(&ambient),
            rms(&boom)
        );
    }

    // 9. loops() is true only for Ambient; base_gain() is in 0.05..=1.0 for all.
    #[test]
    fn metadata_consistency() {
        for &id in Sfx::ALL {
            assert_eq!(
                id.loops(),
                id == Sfx::Ambient,
                "{} loops flag wrong",
                id.name()
            );
            let g = id.base_gain();
            assert!(
                (0.05..=1.0).contains(&g),
                "{} base_gain {} out of range",
                id.name(),
                g
            );
        }
    }
}
