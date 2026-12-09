//! Audio: a cpal output stream over a synthesised sound bank.

pub mod backend;
pub mod mixer;
pub mod synth;

pub use mixer::Mixer;
pub use synth::{Clip, Sfx, synth, synth_one};
