//! Audio: a cpal output stream that mixes the synthesised sfx bank in real time.
//!
//! The clip bank in [`crate::audio::synth`] is synthesised once, when the [`Mixer`] is
//! built. From then on the game thread only queues requests ([`Mixer::play`],
//! [`Mixer::set_loop`], [`Mixer::set_listener`]) and the cpal callback pulls them:
//! it locks a mutex, sums the active voices into two scratch buffers, pans and
//! soft-clips them, and copies the result into the device buffer. Nothing is
//! allocated and nothing blocks inside the callback.
//!
//! Every sound is spatialised the same way: inverse-clamped distance attenuation
//! followed by equal-power stereo panning against the camera's right vector.
//!
//! [`Mixer::new`] returns `None` when the machine has no output device or the
//! stream cannot be built; the game then runs silently. [`Mixer::offline`] builds
//! the same mixer over a supplied clip bank without touching a device, which is
//! what the unit tests and a headless run use.

use std::sync::{Arc, Mutex, MutexGuard};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::audio::synth::{self, Clip, SAMPLE_RATE, Sfx};
use crate::math::{Vec3, clamp};

/// Most voices that sound at once: one-shots plus loops. When a new one-shot
/// arrives and the mixer is full, the oldest one-shot is replaced.
const MAX_VOICES: usize = 24;

/// Distance in ups at which a source is attenuated to half its near-field gain.
const REFERENCE_DIST: f32 = 220.0;

/// Distance in ups beyond which a source is silent.
const MAX_DIST: f32 = 4000.0;

/// Drive applied before the soft-clip curve, so hot volleys compress instead of
/// cracking. The curve asymptotes at 1.6, hence the explicit clamp to +-1.0.
const SOFT_CLIP_DRIVE: f32 = 1.6;

/// Where a one-shot voice's samples come from: a bank [`Sfx`] id resolved
/// through the clip bank, or an arbitrary caller-supplied [`Clip`] owned by
/// the voice (e.g. decoded from a WAV file). Both mix identically.
#[derive(Clone, Debug)]
pub enum VoiceSource {
    /// A synthesised bank sound, looked up by id at render time.
    Sfx(Sfx),
    /// A clip carried by the voice itself.
    Clip(Clip),
}

/// One queued sound request.
#[derive(Clone, Debug)]
pub struct Voice {
    /// Which clip to play, and where its samples live.
    pub source: VoiceSource,
    /// World position the sound emanates from, in ups.
    pub pos: Vec3,
    /// Per-voice gain applied before distance attenuation.
    pub gain: f32,
    /// Playback rate multiplier; 1.0 is the clip's own pitch.
    pub rate: f32,
    /// False once the whole clip has been consumed; [`Mixer::reap`] drops those.
    pub started: bool,
    /// Samples already consumed, i.e. the read offset into the clip.
    pub cursor: usize,
}

/// A looping ambient source. Loops are not spatialised: they play at `gain`
/// equally in both channels.
#[derive(Clone, Debug)]
pub struct Loop {
    /// Which clip to loop.
    pub id: Sfx,
    /// Read offset into the clip, wrapped to the clip length every frame.
    pub cursor: usize,
    /// Gain applied to both channels.
    pub gain: f32,
}

/// Mixer state shared between the game thread and the cpal callback.
struct State {
    /// Clips indexed by [`Sfx::ALL`] position; `None` means "this id is silent".
    bank: Vec<Option<Clip>>,
    /// Active one-shots, oldest first.
    voices: Vec<Voice>,
    /// Active loops.
    loops: Vec<Loop>,
    /// Listener eye position, in ups.
    listener_pos: Vec3,
    /// Camera right vector; the only axis panning is measured against.
    listener_right: Vec3,
    /// Camera forward vector. Panning uses [`State::listener_right`] only, but the
    /// camera basis is handed over as a unit by [`Mixer::set_listener`], so it is
    /// kept here rather than dropped.
    #[allow(dead_code)]
    listener_forward: Vec3,
    /// Master volume, 0..=1.
    volume: f32,
    /// Device sample rate the stream runs at.
    rate: u32,
    /// Left-channel scratch, reused across blocks so rendering never allocates.
    left: Vec<f32>,
    /// Right-channel scratch, reused across blocks so rendering never allocates.
    right: Vec<f32>,
    /// Total frames rendered since the mixer was built.
    samples_played: u64,
}

impl State {
    fn new(bank: Vec<Option<Clip>>, rate: u32) -> State {
        State {
            bank,
            voices: Vec::new(),
            loops: Vec::new(),
            listener_pos: Vec3::ZERO,
            listener_right: Vec3::X,
            listener_forward: Vec3::Y,
            volume: 1.0,
            rate,
            left: Vec::new(),
            right: Vec::new(),
            samples_played: 0,
        }
    }

    /// Clip samples consumed per output frame: the device rate over the clip rate.
    fn resample_ratio(&self) -> f32 {
        self.rate as f32 / SAMPLE_RATE as f32
    }

    /// Mix every active voice and loop into `out`, which holds `frames` stereo frames.
    fn render_block(&mut self, out: &mut [f32]) {
        let frames = out.len() / 2;
        if frames == 0 {
            return;
        }
        let ratio = self.resample_ratio();
        let listener = self.listener_pos;
        let right_axis = self.listener_right;
        let volume = self.volume;

        if self.left.len() < frames {
            self.left.resize(frames, 0.0);
            self.right.resize(frames, 0.0);
        }
        let left = &mut self.left[..frames];
        let right = &mut self.right[..frames];
        left.fill(0.0);
        right.fill(0.0);

        let bank = &self.bank;
        for v in self.voices.iter_mut() {
            // Resolve the clip and mix through the one shared one-shot path;
            // bank voices and clip voices sound identical from here on.
            let outcome = match &v.source {
                VoiceSource::Sfx(id) => match clip_in(bank, *id) {
                    Some(clip) => Some(mix_voice(
                        left,
                        right,
                        clip,
                        v.cursor,
                        v.pos,
                        v.gain,
                        v.rate * ratio,
                        listener,
                        right_axis,
                        frames,
                    )),
                    None => None,
                },
                VoiceSource::Clip(clip) => Some(mix_voice(
                    left,
                    right,
                    clip,
                    v.cursor,
                    v.pos,
                    v.gain,
                    v.rate * ratio,
                    listener,
                    right_axis,
                    frames,
                )),
            };
            match outcome {
                Some((cursor, finished)) => {
                    v.cursor = cursor;
                    if finished {
                        v.started = false;
                    }
                }
                None => v.started = false,
            }
        }

        for l in self.loops.iter_mut() {
            let Some(clip) = clip_in(bank, l.id) else {
                continue;
            };
            let total = clip_frames(clip, ratio);
            if total == 0 {
                continue;
            }
            let gain = l.gain;
            let mut done = 0;
            while done < frames {
                let start = l.cursor % total;
                let n = (frames - done).min(total - start);
                mix_at(&mut left[done..done + n], clip, start, gain, ratio);
                mix_at(&mut right[done..done + n], clip, start, gain, ratio);
                l.cursor = (start + n) % total;
                done += n;
            }
        }

        for i in 0..frames {
            out[2 * i] = soft_clip(left[i] * volume);
            out[2 * i + 1] = soft_clip(right[i] * volume);
        }
        self.samples_played += frames as u64;
    }
}

/// The mixer: a cpal output stream plus the state its callback mixes from.
///
/// The game thread owns it and calls the `&mut self` methods; the cpal callback
/// reaches the same state through the shared mutex. Dropping the mixer drops the
/// stream and silences the device.
pub struct Mixer {
    state: Arc<Mutex<State>>,
    stream: Option<Box<dyn StreamTrait + Send>>,
}

// The spec requires the mixer to cross threads; the cpal stream is `Send` on every
// platform cpal supports, and the shared state is a `Mutex` of plain data.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<Mixer>();
};

impl Mixer {
    /// Try to open the default output device. Returns `None` when no device exists
    /// or the stream fails — the game must keep running silently.
    pub fn new() -> Option<Mixer> {
        let device = cpal::default_host().default_output_device()?;
        let config = output_config(&device)?;
        let rate = config.sample_rate;

        let state = Arc::new(Mutex::new(State::new(place_bank(synth::synth()), rate)));
        let callback_state = Arc::clone(&state);
        let stream = device
            .build_output_stream::<f32, _, _>(
                config,
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    // Lock, mix into the device buffer, unlock. No synthesis, no
                    // allocation, no waiting on the game thread.
                    if let Ok(mut st) = callback_state.lock() {
                        st.render_block(data);
                    }
                },
                |err| eprintln!("quake3rs audio stream error: {err}"),
                None,
            )
            .ok()?;
        stream.play().ok()?;
        Some(Mixer {
            state,
            stream: Some(Box::new(stream)),
        })
    }

    /// Build a mixer over `bank` at `sample_rate` without opening a device.
    ///
    /// `bank` holds the clips to play, matched to ids by [`Clip::name`]; ids with no
    /// entry are silent. No stream is created, so [`Mixer::enabled`] is false and
    /// [`Mixer::render_block`] is driven by the caller instead of by cpal.
    pub fn offline(bank: Vec<Clip>, sample_rate: u32) -> Mixer {
        Mixer {
            state: Arc::new(Mutex::new(State::new(place_bank(bank), sample_rate))),
            stream: None,
        }
    }

    /// True when audio is actually playing.
    pub fn enabled(&self) -> bool {
        self.stream.is_some()
    }

    /// Queue a one-shot sound at a world position.
    pub fn play(&mut self, id: Sfx, pos: Vec3, gain: f32, rate: f32) {
        self.queue_one_shot(VoiceSource::Sfx(id), pos, gain, rate);
    }

    /// Queue a one-shot playing an arbitrary clip (e.g. decoded from a WAV
    /// file) at a world position. It mixes exactly like a bank voice:
    /// distance attenuation, panning, gain/rate, the shared voice cap,
    /// [`Mixer::reap`] and [`Mixer::stop_all`] all apply.
    pub fn play_clip(&mut self, clip: Clip, pos: Vec3, gain: f32, rate: f32) {
        self.queue_one_shot(VoiceSource::Clip(clip), pos, gain, rate);
    }

    /// Push a one-shot voice, evicting the oldest one-shot when the cap is
    /// full (or dropping the new voice when only loops are active).
    fn queue_one_shot(&mut self, source: VoiceSource, pos: Vec3, gain: f32, rate: f32) {
        let mut st = self.lock();
        if st.voices.len() + st.loops.len() >= MAX_VOICES {
            // Full: replace the oldest one-shot. If only loops are active there is
            // nothing to replace, so the new one-shot is dropped.
            match st.voices.first_mut() {
                Some(_) => {
                    st.voices.remove(0);
                }
                None => return,
            }
        }
        st.voices.push(Voice {
            source,
            pos,
            gain,
            rate,
            started: true,
            cursor: 0,
        });
    }

    /// Start or stop a looping sound. Starting a loop that already runs only
    /// changes its gain.
    pub fn set_loop(&mut self, id: Sfx, on: bool, gain: f32) {
        let mut st = self.lock();
        if on {
            if let Some(l) = st.loops.iter_mut().find(|l| l.id == id) {
                l.gain = gain;
                return;
            }
            if st.voices.len() + st.loops.len() >= MAX_VOICES {
                if st.voices.is_empty() {
                    return;
                }
                st.voices.remove(0);
            }
            st.loops.push(Loop {
                id,
                cursor: 0,
                gain,
            });
        } else {
            st.loops.retain(|l| l.id != id);
        }
    }

    /// Move the listener. `right` is the camera's right vector, used for panning.
    pub fn set_listener(&mut self, pos: Vec3, right: Vec3, forward: Vec3) {
        let mut st = self.lock();
        st.listener_pos = pos;
        st.listener_right = right;
        st.listener_forward = forward;
    }

    /// Master volume, 0..1.
    pub fn set_volume(&mut self, v: f32) {
        self.lock().volume = clamp(v, 0.0, 1.0);
    }

    /// Master volume getter.
    pub fn volume(&self) -> f32 {
        self.lock().volume
    }

    /// Number of active voices, for the HUD and the tests. Counts one-shots and
    /// loops together.
    pub fn voice_count(&self) -> usize {
        let st = self.lock();
        st.voices.len() + st.loops.len()
    }

    /// Drop voices that have finished.
    pub fn reap(&mut self) {
        self.lock().voices.retain(|v| v.started);
    }

    /// Stop everything.
    pub fn stop_all(&mut self) {
        let mut st = self.lock();
        st.voices.clear();
        st.loops.clear();
    }

    /// Mix one block of stereo samples into `out` (`out.len()` is a multiple of 2).
    /// Called by the cpal callback; must not allocate and must not block.
    pub fn render_block(&mut self, out: &mut [f32]) {
        if let Ok(mut st) = self.state.lock() {
            st.render_block(out);
        }
    }

    /// Total samples played since start, for tests and the bench mode.
    pub fn samples_played(&self) -> u64 {
        self.lock().samples_played
    }

    /// Lock the shared state, recovering from a poisoned lock rather than panicking:
    /// a failed mix must not take the game down.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Pick the stream configuration to run: the device default when it is 32-bit
/// float, otherwise the first supported float configuration at the default rate.
fn output_config(device: &impl DeviceTrait) -> Option<cpal::StreamConfig> {
    use cpal::SampleFormat;
    let default = device.default_output_config().ok()?;
    if default.sample_format() == SampleFormat::F32 {
        return Some(default.config());
    }
    device
        .supported_output_configs()
        .ok()?
        .find(|r| r.sample_format() == SampleFormat::F32)
        .map(|r| r.with_sample_rate(default.sample_rate()).config())
}

/// Place `bank` into slots indexed by [`Sfx::ALL`] position, matching on
/// [`Clip::name`]. Clips whose name is not a known [`Sfx`] are ignored.
fn place_bank(bank: Vec<Clip>) -> Vec<Option<Clip>> {
    let mut slots: Vec<Option<Clip>> = (0..Sfx::ALL.len()).map(|_| None).collect();
    for clip in bank {
        if let Some(slot) = Sfx::ALL.iter().position(|&id| id.name() == clip.name) {
            slots[slot] = Some(clip);
        }
    }
    slots
}

/// The clip for `id`, or `None` when the bank has no entry for it.
fn clip_in(bank: &[Option<Clip>], id: Sfx) -> Option<&Clip> {
    let slot = Sfx::ALL.iter().position(|&s| s == id)?;
    bank.get(slot)?.as_ref()
}

/// Output frames a clip occupies at playback rate `rate`.
fn clip_frames(clip: &Clip, rate: f32) -> usize {
    let rate = if rate > 0.0 { rate } else { 1.0 };
    (clip.samples.len() as f32 / rate).ceil() as usize
}

/// Inverse-clamped distance attenuation: `1 / (1 + dist / 220)`, silent past
/// 4000 ups.
fn attenuation(pos: Vec3, listener: Vec3) -> f32 {
    let dist = pos.dist(listener);
    if dist >= MAX_DIST {
        0.0
    } else {
        1.0 / (1.0 + dist / REFERENCE_DIST)
    }
}

/// Equal-power stereo gains for a source at `pos`.
///
/// `pan = clamp(dot(normalise(pos - listener), right), -1, 1)`, then
/// `left = cos((pan + 1) * pi/4)` and `right = sin((pan + 1) * pi/4)`, so a source
/// dead ahead sits at both channels equally, fully right puts everything in the
/// right channel, and fully left the opposite.
fn pan(pos: Vec3, listener: Vec3, right: Vec3) -> (f32, f32) {
    let dir = (pos - listener).normalized();
    let p = clamp(dir.dot(right), -1.0, 1.0);
    let angle = (p + 1.0) * std::f32::consts::PI / 4.0;
    (angle.cos(), angle.sin())
}

/// Soft-clip a summed sample so a rocket volley compresses instead of crackling,
/// and never let the result leave +-1.0.
#[inline]
fn soft_clip(x: f32) -> f32 {
    let y = x / (1.0 + x.abs()) * SOFT_CLIP_DRIVE;
    y.clamp(-1.0, 1.0)
}

/// Mix one one-shot voice into a block: distance attenuation, equal-power
/// pan, and resampled mixing — the single path bank voices and clip voices
/// share. Returns the voice's new cursor and whether it is finished (the
/// cursor reached the clip's length at this rate, or started past it).
#[allow(clippy::too_many_arguments)]
fn mix_voice(
    left: &mut [f32],
    right: &mut [f32],
    clip: &Clip,
    cursor: usize,
    pos: Vec3,
    gain: f32,
    rate: f32,
    listener: Vec3,
    right_axis: Vec3,
    frames: usize,
) -> (usize, bool) {
    let total = clip_frames(clip, rate);
    if cursor >= total {
        return (cursor, true);
    }
    // A one-shot always writes from the start of this block; `cursor` is the
    // read offset into the clip, so the block length is whatever is left of
    // both the block and the clip.
    let n = frames.min(total - cursor);
    let attenuated = gain * attenuation(pos, listener);
    if attenuated > 0.0 {
        let (pl, pr) = pan(pos, listener, right_axis);
        mix_at(&mut left[..n], clip, cursor, attenuated * pl, rate);
        mix_at(&mut right[..n], clip, cursor, attenuated * pr, rate);
    }
    let cursor = cursor + n;
    (cursor, cursor >= total)
}

/// Add `clip` from clip sample `from`, resampled by `rate`, into `out`.
///
/// This is [`sfx::mix_resampled`] with a clip offset: that helper always starts at
/// clip sample 0, but a voice that spans several audio blocks has to resume part-way
/// through its clip. Linear interpolation, same as the bank helper.
fn mix_at(out: &mut [f32], clip: &Clip, from: usize, gain: f32, rate: f32) {
    let len = clip.samples.len();
    if from >= len || (rate.is_nan() || rate <= 0.0) || out.is_empty() {
        return;
    }
    let mut w = 0usize;
    while w < out.len() {
        let pos = from as f32 + w as f32 * rate;
        let i = pos as usize;
        if i + 1 >= len {
            break;
        }
        let frac = pos - i as f32;
        out[w] += (clip.samples[i] + (clip.samples[i + 1] - clip.samples[i]) * frac) * gain;
        w += 1;
    }
}

impl crate::audio::backend::AudioBackend for Mixer {
    fn name(&self) -> &'static str {
        "cpal-mixer"
    }

    fn enabled(&self) -> bool {
        self.enabled()
    }

    fn volume(&self) -> f32 {
        self.volume()
    }

    fn set_volume(&mut self, volume: f32) {
        self.set_volume(volume);
    }

    fn set_listener(&mut self, position: Vec3, right: Vec3, forward: Vec3) {
        self.set_listener(position, right, forward);
    }

    fn play(&mut self, request: crate::audio::backend::PlayRequest) {
        self.play(request.id, request.position, request.gain, request.rate);
    }

    fn play_clip(&mut self, clip: Clip, position: Vec3, gain: f32, rate: f32) {
        self.play_clip(clip, position, gain, rate);
    }

    fn set_loop(&mut self, id: Sfx, on: bool, gain: f32) {
        self.set_loop(id, on, gain);
    }

    fn reap(&mut self) {
        self.reap();
    }

    fn stop_all(&mut self) {
        self.stop_all();
    }

    fn render_block(&mut self, out: &mut [f32]) {
        self.render_block(out);
    }

    fn samples_played(&self) -> u64 {
        self.samples_played()
    }

    fn voice_count(&self) -> usize {
        self.voice_count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames per rendered block in the tests: 1024 stereo frames = 2048 samples.
    const FRAMES: usize = 1024;

    /// A device-free mixer holding only the clips the test asks for.
    fn mixer_with(ids: &[Sfx]) -> Mixer {
        let bank = ids.iter().map(|&id| synth::synth_one(id)).collect();
        Mixer::offline(bank, SAMPLE_RATE)
    }

    /// Render `frames` stereo frames into a zeroed buffer and return it.
    fn render(m: &mut Mixer, frames: usize) -> Vec<f32> {
        let mut buf = vec![0.0; frames * 2];
        m.render_block(&mut buf);
        buf
    }

    /// Energy of one channel of an interleaved stereo buffer.
    fn channel_energy(buf: &[f32], channel: usize) -> f32 {
        buf.iter().skip(channel).step_by(2).map(|s| s * s).sum()
    }

    // 1. A voice sitting on the listener is audible: the mixer is not silent and
    //    both channels carry signal.
    #[test]
    fn voice_at_the_listener_produces_non_zero_output() {
        let mut m = mixer_with(&[Sfx::RocketExplosion]);
        m.set_listener(Vec3::ZERO, Vec3::X, Vec3::Y);
        m.play(Sfx::RocketExplosion, Vec3::ZERO, 1.0, 1.0);
        let buf = render(&mut m, FRAMES);
        assert!(buf.iter().any(|&s| s != 0.0), "mixer rendered silence");
        assert!(channel_energy(&buf, 0) > 0.0, "left channel silent");
        assert!(channel_energy(&buf, 1) > 0.0, "right channel silent");
    }

    // 2. Equal-power panning: ahead is balanced, right leans right, left leans left.
    #[test]
    fn panning_is_equal_power() {
        let ahead = {
            let mut m = mixer_with(&[Sfx::RocketExplosion]);
            m.set_listener(Vec3::ZERO, Vec3::X, Vec3::Y);
            m.play(Sfx::RocketExplosion, Vec3::new(0.0, 400.0, 0.0), 1.0, 1.0);
            render(&mut m, FRAMES)
        };
        let left = channel_energy(&ahead, 0);
        let right = channel_energy(&ahead, 1);
        assert!(
            (left - right).abs() <= left * 1e-3,
            "ahead: left {left} right {right}"
        );

        let to_right = {
            let mut m = mixer_with(&[Sfx::RocketExplosion]);
            m.set_listener(Vec3::ZERO, Vec3::X, Vec3::Y);
            m.play(Sfx::RocketExplosion, Vec3::new(400.0, 0.0, 0.0), 1.0, 1.0);
            render(&mut m, FRAMES)
        };
        assert!(
            channel_energy(&to_right, 1) > channel_energy(&to_right, 0) * 100.0,
            "right source: left {} right {}",
            channel_energy(&to_right, 0),
            channel_energy(&to_right, 1)
        );

        let to_left = {
            let mut m = mixer_with(&[Sfx::RocketExplosion]);
            m.set_listener(Vec3::ZERO, Vec3::X, Vec3::Y);
            m.play(Sfx::RocketExplosion, Vec3::new(-400.0, 0.0, 0.0), 1.0, 1.0);
            render(&mut m, FRAMES)
        };
        assert!(
            channel_energy(&to_left, 0) > channel_energy(&to_left, 1) * 100.0,
            "left source: left {} right {}",
            channel_energy(&to_left, 0),
            channel_energy(&to_left, 1)
        );
    }

    // 3. Inverse-clamped attenuation: 1000 ups is quieter than 100 ups, and 5000 ups
    //    is silent.
    #[test]
    fn attenuation_falls_with_distance_and_goes_silent() {
        let at = |dist: f32| {
            let mut m = mixer_with(&[Sfx::RocketExplosion]);
            m.set_listener(Vec3::ZERO, Vec3::X, Vec3::Y);
            m.play(Sfx::RocketExplosion, Vec3::new(dist, 0.0, 0.0), 1.0, 1.0);
            render(&mut m, FRAMES)
        };
        let near = channel_energy(&at(100.0), 1);
        let far = channel_energy(&at(1000.0), 1);
        assert!(near > 0.0, "100 ups was silent");
        assert!(
            far < near,
            "1000 ups energy {far} not below 100 ups energy {near}"
        );
        let gone = at(5000.0);
        assert!(
            gone.iter().all(|&s| s == 0.0),
            "5000 ups should be silent, got {gone:?}"
        );
    }

    // 4. A voice whose clip has run out is dropped by reap().
    #[test]
    fn reap_drops_a_finished_voice() {
        let mut m = mixer_with(&[Sfx::UiClick]);
        let clip_len = synth::synth_one(Sfx::UiClick).samples.len();
        m.play(Sfx::UiClick, Vec3::ZERO, 1.0, 1.0);
        assert_eq!(m.voice_count(), 1);
        render(&mut m, clip_len);
        m.reap();
        assert_eq!(m.voice_count(), 0, "finished voice survived reap()");
    }

    // 5. Forty one-shots in a row leave at most the 24-voice cap.
    #[test]
    fn voice_cap_holds_at_24() {
        let mut m = mixer_with(&[Sfx::Blaster]);
        for _ in 0..40 {
            m.play(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
        }
        assert_eq!(m.voice_count(), MAX_VOICES);
        assert!(m.voice_count() <= 24);
    }

    // 6. set_loop(true) starts a loop that voice_count sees, set_loop(false) stops it.
    #[test]
    fn set_loop_starts_and_stops() {
        let mut m = mixer_with(&[Sfx::Ambient]);
        assert_eq!(m.voice_count(), 0);
        m.set_loop(Sfx::Ambient, true, 0.5);
        assert_eq!(m.voice_count(), 1);
        render(&mut m, FRAMES);
        assert!(
            channel_energy(&render(&mut m, FRAMES), 0) > 0.0,
            "loop was silent"
        );
        m.set_loop(Sfx::Ambient, false, 0.0);
        assert_eq!(m.voice_count(), 0);
        let buf = render(&mut m, FRAMES);
        assert!(buf.iter().all(|&s| s == 0.0), "loop kept sounding");
    }

    // 7. A silent mixer writes zeros, and an odd-length buffer rounds down to whole
    //    frames without panicking.
    #[test]
    fn silent_mixer_writes_zeros_and_tolerates_odd_length() {
        let mut m = mixer_with(&[Sfx::Blaster]);
        let mut even = vec![7.0; FRAMES * 2];
        m.render_block(&mut even);
        assert!(
            even.iter().all(|&s| s == 0.0),
            "silent mixer wrote {even:?}"
        );

        let mut odd = vec![0.0; FRAMES * 2 + 1];
        m.render_block(&mut odd);
        assert!(
            odd.iter().all(|&s| s == 0.0),
            "odd-length buffer left stray samples"
        );
        let mut one = vec![0.0; 1];
        m.render_block(&mut one);
        assert_eq!(one, vec![0.0], "sub-frame buffer was written");
    }

    // 8. A gain-8.0 voice is soft-clipped, never exceeding +-1.0.
    #[test]
    fn soft_clip_bounds_a_hot_voice() {
        let mut m = mixer_with(&[Sfx::RocketExplosion]);
        m.set_listener(Vec3::ZERO, Vec3::X, Vec3::Y);
        m.play(Sfx::RocketExplosion, Vec3::ZERO, 8.0, 1.0);
        // Past the clip's fade-in (n/8 = 6600 samples) so the body is at full level.
        let buf = render(&mut m, 12_000);
        assert!(
            buf.iter().any(|&s| s.abs() > 0.9),
            "nothing was clipped hot"
        );
        for (i, &s) in buf.iter().enumerate() {
            assert!(s.abs() <= 1.0, "sample {i} out of range: {s}");
        }
    }

    // 9. samples_played counts the frames rendered.
    #[test]
    fn samples_played_counts_rendered_frames() {
        let mut m = mixer_with(&[Sfx::Blaster]);
        assert_eq!(m.samples_played(), 0);
        render(&mut m, FRAMES);
        assert_eq!(m.samples_played(), FRAMES as u64);
        render(&mut m, 7);
        assert_eq!(m.samples_played(), (FRAMES + 7) as u64);
    }

    // 10. Mixer::new() never panics: it either yields an enabled mixer or None.
    #[test]
    fn new_is_safe_without_a_device() {
        if let Some(m) = Mixer::new() {
            assert!(m.enabled(), "a live mixer reports enabled() == false");
        }
    }
}
