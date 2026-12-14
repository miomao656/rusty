//! Audio: a cpal output stream over a synthesised sound bank, plus WAV
//! file playback ([`wav::decode_wav`] into a [`Clip`], played through
//! the [`backend::AudioBackend::play_clip`] seam).

pub mod backend;
pub mod mixer;
pub mod synth;
pub mod wav;

pub use mixer::Mixer;
pub use synth::{Clip, Sfx, synth, synth_one};
pub use wav::decode_wav;
