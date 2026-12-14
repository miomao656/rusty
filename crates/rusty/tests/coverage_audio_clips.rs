//! Clip playback (plan B4): arbitrary [`Clip`]s through the audio seam —
//! the offline mixer's clip voices, the `play_clip` default for backends
//! that cannot play clips, and `Engine::play_sound` by handle.
//!
//! Everything runs device-free: [`Mixer::offline`] mixes by hand, and the
//! engine tests use an offscreen engine whose backend records requests.

use rusty::asset::server::SoundHandle;
use rusty::audio::Mixer;
use rusty::audio::backend::{AudioBackend, ClipPlayRequest, NullAudio, PlayRequest};
use rusty::audio::synth::{Clip, SAMPLE_RATE};
use rusty::engine::Engine;
use rusty::math::Vec3;
use std::sync::{Arc, Mutex};

/// Serialise GPU device creation across this test binary.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A constant-amplitude clip of `n` samples at the bank sample rate.
fn tone_clip(n: usize, amp: f32) -> Clip {
    Clip {
        name: "wav",
        samples: vec![amp; n],
        seconds: n as f32 / SAMPLE_RATE as f32,
    }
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

#[test]
fn clip_voice_at_the_listener_produces_sound_and_counts() {
    let mut m = Mixer::offline(vec![], SAMPLE_RATE);
    m.set_listener(Vec3::ZERO, Vec3::X, Vec3::Y);
    // Through the trait, so the Mixer AudioBackend delegation is exercised.
    AudioBackend::play_clip(&mut m, tone_clip(4800, 0.5), Vec3::ZERO, 1.0, 1.0);
    assert_eq!(m.voice_count(), 1, "the clip voice was not counted");
    let buf = render(&mut m, 1024);
    assert!(channel_energy(&buf, 0) > 0.0, "left channel silent");
    assert!(channel_energy(&buf, 1) > 0.0, "right channel silent");
}

#[test]
fn clip_beyond_max_dist_is_silent() {
    let mut m = Mixer::offline(vec![], SAMPLE_RATE);
    m.set_listener(Vec3::ZERO, Vec3::X, Vec3::Y);
    m.play_clip(tone_clip(4800, 0.5), Vec3::new(5000.0, 0.0, 0.0), 1.0, 1.0);
    let buf = render(&mut m, 1024);
    assert!(
        buf.iter().all(|&s| s == 0.0),
        "a clip past MAX_DIST produced sound"
    );
}

#[test]
fn clip_respects_master_volume() {
    let at = |volume: f32| {
        let mut m = Mixer::offline(vec![], SAMPLE_RATE);
        m.set_listener(Vec3::ZERO, Vec3::X, Vec3::Y);
        m.set_volume(volume);
        m.play_clip(tone_clip(4800, 0.5), Vec3::ZERO, 1.0, 1.0);
        render(&mut m, 1024)
    };
    let full = at(1.0);
    assert!(channel_energy(&full, 0) > 0.0, "the clip was silent");
    assert!(
        channel_energy(&at(0.5), 0) < channel_energy(&full, 0),
        "half volume was not quieter"
    );
    assert!(
        at(0.0).iter().all(|&s| s == 0.0),
        "volume 0 did not mute the clip"
    );
}

#[test]
fn clip_voice_reaps_after_finishing_and_stop_all_clears_it() {
    let mut m = Mixer::offline(vec![], SAMPLE_RATE);
    m.set_listener(Vec3::ZERO, Vec3::X, Vec3::Y);
    m.play_clip(tone_clip(100, 0.5), Vec3::ZERO, 1.0, 1.0);
    assert_eq!(m.voice_count(), 1);
    let _ = render(&mut m, 100);
    m.reap();
    assert_eq!(
        m.voice_count(),
        0,
        "the finished clip voice survived reap()"
    );

    m.play_clip(tone_clip(4800, 0.5), Vec3::ZERO, 1.0, 1.0);
    assert_eq!(m.voice_count(), 1);
    m.stop_all();
    assert_eq!(m.voice_count(), 0, "stop_all left the clip voice behind");
}

/// A backend that forwards everything to [`NullAudio`] except `play_clip`,
/// which keeps the trait default: ignore the request.
struct ClipLess(NullAudio);

impl AudioBackend for ClipLess {
    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn enabled(&self) -> bool {
        self.0.enabled()
    }
    fn volume(&self) -> f32 {
        self.0.volume()
    }
    fn set_volume(&mut self, volume: f32) {
        self.0.set_volume(volume)
    }
    fn set_listener(&mut self, position: Vec3, right: Vec3, forward: Vec3) {
        self.0.set_listener(position, right, forward)
    }
    fn play(&mut self, request: PlayRequest) {
        self.0.play(request)
    }
    fn set_loop(&mut self, id: rusty::audio::Sfx, on: bool, gain: f32) {
        self.0.set_loop(id, on, gain)
    }
    fn reap(&mut self) {
        self.0.reap()
    }
    fn stop_all(&mut self) {
        self.0.stop_all()
    }
    fn render_block(&mut self, out: &mut [f32]) {
        self.0.render_block(out)
    }
    fn samples_played(&self) -> u64 {
        self.0.samples_played()
    }
    fn voice_count(&self) -> usize {
        self.0.voice_count()
    }
}

#[test]
fn a_backend_without_play_clip_ignores_the_request() {
    let mut backend = ClipLess(NullAudio::new());
    backend.play_clip(tone_clip(16, 0.5), Vec3::ZERO, 1.0, 1.0);
    assert_eq!(backend.voice_count(), 0, "the clip voice was not dropped");
    assert!(backend.0.clip_voices.is_empty());
}

/// A backend recording clip plays alongside a [`NullAudio`] inner.
struct RecordingClips {
    inner: NullAudio,
    clips: Arc<Mutex<Vec<ClipPlayRequest>>>,
}

impl AudioBackend for RecordingClips {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn enabled(&self) -> bool {
        self.inner.enabled()
    }
    fn volume(&self) -> f32 {
        self.inner.volume()
    }
    fn set_volume(&mut self, volume: f32) {
        self.inner.set_volume(volume)
    }
    fn set_listener(&mut self, position: Vec3, right: Vec3, forward: Vec3) {
        self.inner.set_listener(position, right, forward)
    }
    fn play(&mut self, request: PlayRequest) {
        self.inner.play(request)
    }
    fn play_clip(&mut self, clip: Clip, position: Vec3, gain: f32, rate: f32) {
        self.clips.lock().unwrap().push(ClipPlayRequest {
            clip: clip.clone(),
            position,
            gain,
            rate,
        });
        self.inner.play_clip(clip, position, gain, rate);
    }
    fn set_loop(&mut self, id: rusty::audio::Sfx, on: bool, gain: f32) {
        self.inner.set_loop(id, on, gain)
    }
    fn reap(&mut self) {
        self.inner.reap()
    }
    fn stop_all(&mut self) {
        self.inner.stop_all()
    }
    fn render_block(&mut self, out: &mut [f32]) {
        self.inner.render_block(out)
    }
    fn samples_played(&self) -> u64 {
        self.inner.samples_played()
    }
    fn voice_count(&self) -> usize {
        self.inner.voice_count()
    }
}

/// A minimal 16-bit mono 48 kHz WAV holding `samples` (raw i16 values).
fn wav16_mono(samples: &[i16]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        payload.extend_from_slice(&sample.to_le_bytes());
    }
    let mut fmt = Vec::with_capacity(24);
    fmt.extend_from_slice(b"fmt ");
    fmt.extend_from_slice(&16u32.to_le_bytes());
    fmt.extend_from_slice(&1u16.to_le_bytes());
    fmt.extend_from_slice(&1u16.to_le_bytes());
    fmt.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    fmt.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    fmt.extend_from_slice(&2u16.to_le_bytes());
    fmt.extend_from_slice(&16u16.to_le_bytes());
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((4 + fmt.len() + 8 + payload.len()) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(&fmt);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

#[test]
fn engine_play_sound_dispatches_by_handle_and_unknown_handles_degrade() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    let clips = Arc::new(Mutex::new(Vec::new()));
    engine.set_audio_backend(Some(Box::new(RecordingClips {
        inner: NullAudio::new(),
        clips: Arc::clone(&clips),
    })));

    let mut path = std::env::temp_dir();
    path.push(format!("engine_audio_clip_play_{}.wav", std::process::id()));
    std::fs::write(&path, wav16_mono(&[0, 16384, -16384, 32767])).expect("temp WAV written");
    let handle = engine
        .assets
        .load_file_sound(path.to_str().unwrap())
        .expect("WAV loads into the engine");
    let _ = std::fs::remove_file(&path);

    assert!(engine.play_sound(handle, Vec3::new(1.0, 2.0, 3.0), 0.7, 1.25));
    {
        let recorded = clips.lock().unwrap();
        assert_eq!(recorded.len(), 1, "the backend did not get the clip");
        assert_eq!(recorded[0].clip.samples.len(), 4);
        assert_eq!(recorded[0].position, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(recorded[0].gain, 0.7);
        assert_eq!(recorded[0].rate, 1.25);
    }

    assert!(
        !engine.play_sound(SoundHandle(999), Vec3::ZERO, 1.0, 1.0),
        "an unknown handle reported success"
    );
    assert_eq!(
        clips.lock().unwrap().len(),
        1,
        "an unknown handle reached the backend"
    );
}
