//! Audio backends: the seam that lets a different audio system replace the
//! cpal mixer without the rest of the engine knowing.
//!
//! The engine talks to audio only through [`AudioBackend`]. The built-in
//! implementation is the cpal mixer over the synthesised bank; a game can swap
//! in another, or run silent, by calling `Engine::audio.set_backend`.

use crate::audio::synth::{Clip, Sfx};
use crate::math::Vec3;

/// Where a sound is, in world space.
#[derive(Clone, Debug)]
pub enum SoundSource {
    /// A one-shot at a world position.
    OneShot {
        clip: Clip,
        position: Vec3,
        gain: f32,
        rate: f32,
    },
    /// A looping ambient bed.
    Loop { clip: Clip, gain: f32 },
}

/// How a sound was requested.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayRequest {
    pub id: Sfx,
    pub position: Vec3,
    pub gain: f32,
    pub rate: f32,
}

/// The contract every audio backend implements.
pub trait AudioBackend: Send {
    /// Stable name, for logs and the editor.
    fn name(&self) -> &'static str;
    /// True when audio is actually producing sound.
    fn enabled(&self) -> bool;
    /// Master volume, 0..1.
    fn volume(&self) -> f32;
    fn set_volume(&mut self, volume: f32);
    /// Move the listener. `right` and `forward` are the camera basis.
    fn set_listener(&mut self, position: Vec3, right: Vec3, forward: Vec3);
    /// Queue a one-shot.
    fn play(&mut self, request: PlayRequest);
    /// Start or stop a looping bed.
    fn set_loop(&mut self, id: Sfx, on: bool, gain: f32);
    /// Drop finished voices.
    fn reap(&mut self);
    /// Stop everything.
    fn stop_all(&mut self);
    /// Mix one block of stereo samples into `out`; `out.len()` is a multiple
    /// of two. Called by the output callback, so it must not allocate.
    fn render_block(&mut self, out: &mut [f32]);
    /// Total samples played since start.
    fn samples_played(&self) -> u64;
    /// Active voice count.
    fn voice_count(&self) -> usize;
}

/// A backend that mixes but never opens a device, used when audio is off and
/// as the test double.
pub struct NullAudio {
    pub volume: f32,
    pub listener: Vec3,
    pub right: Vec3,
    pub forward: Vec3,
    pub voices: Vec<PlayRequest>,
    pub loops: Vec<(Sfx, f32)>,
    pub played: u64,
    pub stopped: usize,
}

impl Default for NullAudio {
    fn default() -> Self {
        Self::new()
    }
}

impl NullAudio {
    pub fn new() -> NullAudio {
        NullAudio {
            volume: 0.8,
            listener: Vec3::ZERO,
            right: Vec3::X,
            forward: Vec3::Y,
            voices: Vec::new(),
            loops: Vec::new(),
            played: 0,
            stopped: 0,
        }
    }
}

impl AudioBackend for NullAudio {
    fn name(&self) -> &'static str {
        "null"
    }
    fn enabled(&self) -> bool {
        false
    }
    fn volume(&self) -> f32 {
        self.volume
    }
    fn set_volume(&mut self, volume: f32) {
        self.volume = volume.clamp(0.0, 1.0);
    }
    fn set_listener(&mut self, position: Vec3, right: Vec3, forward: Vec3) {
        self.listener = position;
        self.right = right;
        self.forward = forward;
    }
    fn play(&mut self, request: PlayRequest) {
        self.voices.push(request);
    }
    fn set_loop(&mut self, id: Sfx, on: bool, gain: f32) {
        self.loops.retain(|(l, _)| *l != id);
        if on {
            self.loops.push((id, gain));
        }
    }
    fn reap(&mut self) {
        self.voices.clear();
    }
    fn stop_all(&mut self) {
        self.stopped += 1;
        self.voices.clear();
        self.loops.clear();
    }
    fn render_block(&mut self, out: &mut [f32]) {
        for sample in out.iter_mut() {
            *sample = 0.0;
        }
        self.played += (out.len() / 2) as u64;
    }
    fn samples_played(&self) -> u64 {
        self.played
    }
    fn voice_count(&self) -> usize {
        self.voices.len() + self.loops.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_backend_tracks_state() {
        let mut a = NullAudio::new();
        assert!(!a.enabled());
        assert_eq!(a.name(), "null");
        assert_eq!(a.volume(), 0.8);
        a.set_volume(2.0);
        assert_eq!(a.volume(), 1.0);
        a.set_volume(-1.0);
        assert_eq!(a.volume(), 0.0);

        a.set_listener(Vec3::X, Vec3::Y, Vec3::Z);
        assert_eq!(a.listener, Vec3::X);
        assert_eq!(a.right, Vec3::Y);
        assert_eq!(a.forward, Vec3::Z);

        a.play(PlayRequest {
            id: Sfx::Blaster,
            position: Vec3::ZERO,
            gain: 1.0,
            rate: 1.0,
        });
        assert_eq!(a.voice_count(), 1);
        a.set_loop(Sfx::Ambient, true, 0.5);
        assert_eq!(a.voice_count(), 2);
        a.set_loop(Sfx::Ambient, false, 0.0);
        assert_eq!(a.voice_count(), 1);
        a.reap();
        assert_eq!(a.voice_count(), 0);
        a.stop_all();
        assert_eq!(a.stopped, 1);
    }

    #[test]
    fn null_backend_renders_silence_and_counts() {
        let mut a = NullAudio::new();
        let mut buf = vec![1.0f32; 64];
        a.render_block(&mut buf);
        assert!(buf.iter().all(|s| *s == 0.0));
        assert_eq!(a.samples_played(), 32);
        a.render_block(&mut buf);
        assert_eq!(a.samples_played(), 64);
    }

    #[test]
    fn play_request_carries_its_fields() {
        let r = PlayRequest {
            id: Sfx::Rail,
            position: Vec3::X,
            gain: 0.5,
            rate: 1.25,
        };
        assert_eq!(r.id, Sfx::Rail);
        assert_eq!(r.position, Vec3::X);
        assert_eq!(r.gain, 0.5);
        assert_eq!(r.rate, 1.25);
    }

    #[test]
    fn sound_source_variants_exist() {
        let clip = Clip {
            name: "x",
            samples: vec![0.0; 8],
            seconds: 0.001,
        };
        let one = SoundSource::OneShot {
            clip: clip.clone(),
            position: Vec3::ZERO,
            gain: 1.0,
            rate: 1.0,
        };
        let looped = SoundSource::Loop { clip, gain: 0.5 };
        match one {
            SoundSource::OneShot { gain, .. } => assert_eq!(gain, 1.0),
            _ => panic!(),
        }
        match looped {
            SoundSource::Loop { gain, .. } => assert_eq!(gain, 0.5),
            _ => panic!(),
        }
    }
}
