//! Integration coverage for the audio group: the mixer's device-free mixing
//! maths and the synthesiser's public surface.
//!
//! Every test drives `engine::audio::*` through its public API only and needs
//! no output device. [`Mixer::offline`] builds the same mixer over a supplied
//! clip bank without opening a stream, so the mixing maths is driven directly;
//! [`Mixer::new`] is only asserted never to panic.
//!
//! `audio::backend` is left to its own in-crate tests: its only uncovered
//! regions are the two unreachable `_ => panic!()` arms in
//! `sound_source_variants_exist`.

use engine::audio::mixer::Mixer;
use engine::audio::synth::{self, Clip, SAMPLE_RATE, Sfx};
use engine::math::Vec3;

/// Frames per rendered block: 1024 stereo frames = 2048 interleaved samples.
const FRAMES: usize = 1024;

/// A mixer over `bank` at `sample_rate`, with no device behind it.
fn mixer(bank: Vec<Clip>, sample_rate: u32) -> Mixer {
    Mixer::offline(bank, sample_rate)
}

/// The whole synthesised bank, one clip per [`Sfx`] id.
fn whole_bank() -> Vec<Clip> {
    synth::synth()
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

/// A listener at the origin looking down +Y with +X to the right.
fn at_origin(m: &mut Mixer) {
    m.set_listener(Vec3::ZERO, Vec3::X, Vec3::Y);
}

// ---------------------------------------------------------------------------
// Bank gaps: an id with no clip, and a clip with no samples.
// ---------------------------------------------------------------------------

// 1. A voice whose id has no clip in the bank is marked finished in the very
//    block that first sees it, and writes nothing.
#[test]
fn a_voice_with_no_clip_in_the_bank_is_finished_in_place() {
    let mut m = mixer(vec![synth::synth_one(Sfx::Blaster)], SAMPLE_RATE);
    at_origin(&mut m);
    m.play(Sfx::RocketExplosion, Vec3::ZERO, 1.0, 1.0);
    assert_eq!(m.voice_count(), 1);

    let buf = render(&mut m, FRAMES);
    assert!(
        buf.iter().all(|&s| s == 0.0),
        "a missing clip produced sound"
    );

    m.reap();
    assert_eq!(m.voice_count(), 0, "the clip-less voice survived reap()");
}

// 2. A loop whose id has no clip in the bank is skipped every block but stays
//    registered until it is stopped.
#[test]
fn a_loop_with_no_clip_in_the_bank_stays_silent() {
    let mut m = mixer(vec![synth::synth_one(Sfx::Blaster)], SAMPLE_RATE);
    m.set_loop(Sfx::Ambient, true, 1.0);
    assert_eq!(m.voice_count(), 1);

    let buf = render(&mut m, FRAMES);
    assert!(
        buf.iter().all(|&s| s == 0.0),
        "a clip-less loop produced sound"
    );

    m.set_loop(Sfx::Ambient, false, 0.0);
    assert_eq!(
        m.voice_count(),
        0,
        "stopping a clip-less loop did not remove it"
    );
}

// 3. A clip with no samples occupies zero frames: a voice ends in the block
//    that started it, and a loop is skipped without advancing.
#[test]
fn an_empty_clip_ends_a_voice_and_is_skipped_by_a_loop() {
    let empty = Clip {
        name: Sfx::Blaster.name(),
        samples: Vec::new(),
        seconds: 0.0,
    };

    let mut m = mixer(vec![empty.clone()], SAMPLE_RATE);
    at_origin(&mut m);
    m.play(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
    assert_eq!(m.voice_count(), 1);
    let buf = render(&mut m, FRAMES);
    assert!(
        buf.iter().all(|&s| s == 0.0),
        "an empty clip produced sound"
    );
    m.reap();
    assert_eq!(m.voice_count(), 0, "an empty clip's voice survived reap()");

    let mut l = mixer(vec![empty], SAMPLE_RATE);
    l.set_loop(Sfx::Blaster, true, 1.0);
    let buf = render(&mut l, FRAMES);
    assert!(
        buf.iter().all(|&s| s == 0.0),
        "an empty clip's loop produced sound"
    );
    assert_eq!(l.voice_count(), 1, "an empty clip's loop was dropped");
}

// ---------------------------------------------------------------------------
// The 24-voice cap, shared by one-shots and loops.
// ---------------------------------------------------------------------------

// 4. With the cap full of loops there is no one-shot left to replace, so a new
//    one-shot is dropped instead of queueing.
#[test]
fn a_one_shot_is_dropped_when_the_cap_holds_only_loops() {
    let mut m = mixer(whole_bank(), SAMPLE_RATE);
    for &id in Sfx::ALL {
        m.set_loop(id, true, 0.1);
    }
    assert_eq!(
        m.voice_count(),
        Sfx::ALL.len(),
        "not every id could be looped"
    );

    m.play(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
    assert_eq!(
        m.voice_count(),
        Sfx::ALL.len(),
        "the one-shot was queued anyway"
    );
}

// 5. Restarting a loop that already runs only changes its gain; it does not add
//    a second loop and it does not rewind the cursor.
#[test]
fn restarting_a_loop_only_changes_its_gain() {
    let regained = {
        let mut m = mixer(vec![synth::synth_one(Sfx::Ambient)], SAMPLE_RATE);
        m.set_loop(Sfx::Ambient, true, 0.25);
        m.set_loop(Sfx::Ambient, true, 0.75);
        assert_eq!(m.voice_count(), 1, "the second set_loop added a loop");
        render(&mut m, FRAMES)
    };
    let fresh = {
        let mut m = mixer(vec![synth::synth_one(Sfx::Ambient)], SAMPLE_RATE);
        m.set_loop(Sfx::Ambient, true, 0.75);
        render(&mut m, FRAMES)
    };
    assert!(channel_energy(&regained, 0) > 0.0, "the loop was silent");
    assert_eq!(
        regained, fresh,
        "re-gaining a loop did not apply the new gain"
    );
}

// 6. A new loop evicts the oldest one-shot when the cap is full, and keeps
//    evicting one per loop after that.
#[test]
fn a_new_loop_evicts_the_oldest_voice_when_the_cap_is_full() {
    let mut m = mixer(whole_bank(), SAMPLE_RATE);
    for _ in 0..23 {
        m.play(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
    }
    m.set_loop(Sfx::Ambient, true, 0.5);
    assert_eq!(
        m.voice_count(),
        24,
        "23 voices + 1 loop should fill the cap"
    );

    m.play(Sfx::Shotgun, Vec3::ZERO, 1.0, 1.0);
    assert_eq!(
        m.voice_count(),
        24,
        "the one-shot did not replace the oldest"
    );

    m.set_loop(Sfx::Rail, true, 0.5);
    assert_eq!(
        m.voice_count(),
        24,
        "the new loop did not take the freed slot"
    );
    m.set_loop(Sfx::Rail, false, 0.0);
    assert_eq!(m.voice_count(), 23);
}

// ---------------------------------------------------------------------------
// Master volume and stop_all.
// ---------------------------------------------------------------------------

// 7. set_volume clamps into 0..=1 and volume() reads the clamped value back.
#[test]
fn set_volume_clamps_and_volume_reads_it_back() {
    let mut m = mixer(vec![synth::synth_one(Sfx::Blaster)], SAMPLE_RATE);
    assert_eq!(m.volume(), 1.0, "a fresh mixer is not at full volume");
    m.set_volume(2.0);
    assert_eq!(m.volume(), 1.0);
    m.set_volume(-1.0);
    assert_eq!(m.volume(), 0.0);
    m.set_volume(0.5);
    assert_eq!(m.volume(), 0.5);
}

// 8. Master volume scales the block: an over-driven volume is clamped to the
//    same output as 1.0, half volume is quieter, and zero mutes completely.
#[test]
fn master_volume_scales_and_mutes_the_block() {
    let at = |v: f32| {
        let mut m = mixer(vec![synth::synth_one(Sfx::RocketExplosion)], SAMPLE_RATE);
        at_origin(&mut m);
        m.set_volume(v);
        m.play(Sfx::RocketExplosion, Vec3::ZERO, 1.0, 1.0);
        render(&mut m, 4000)
    };
    let full = at(1.0);
    assert!(channel_energy(&full, 0) > 0.0, "the voice was silent");
    assert_eq!(at(3.0), full, "a volume above 1.0 was not clamped to 1.0");

    let half = at(0.5);
    assert!(channel_energy(&half, 0) > 0.0, "half volume was silent");
    assert!(
        channel_energy(&half, 0) < channel_energy(&full, 0),
        "half volume was not quieter"
    );

    let muted = at(0.0);
    assert!(
        muted.iter().all(|&s| s == 0.0),
        "volume 0 did not mute the block"
    );
}

// 9. stop_all drops every voice and loop at once and silences the next block.
#[test]
fn stop_all_clears_voices_and_loops() {
    let mut m = mixer(vec![synth::synth_one(Sfx::Blaster)], SAMPLE_RATE);
    at_origin(&mut m);
    m.play(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
    m.play(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
    m.set_loop(Sfx::Blaster, true, 1.0);
    assert_eq!(m.voice_count(), 3);

    assert!(
        channel_energy(&render(&mut m, FRAMES), 0) > 0.0,
        "nothing sounded before stop_all"
    );
    m.stop_all();
    assert_eq!(m.voice_count(), 0, "stop_all left voices or loops behind");
    assert!(
        render(&mut m, FRAMES).iter().all(|&s| s == 0.0),
        "stop_all left sound running"
    );
}

// ---------------------------------------------------------------------------
// The resampler's guards and the bank's name matching.
// ---------------------------------------------------------------------------

// 10. A voice queued at a non-positive rate still consumes the clip's own
//     length in frames, but the resampler rejects the rate and writes nothing.
#[test]
fn a_non_positive_playback_rate_writes_nothing() {
    let clip = synth::synth_one(Sfx::UiClick);
    let len = clip.samples.len();
    let mut m = mixer(vec![clip], SAMPLE_RATE);
    at_origin(&mut m);
    m.play(Sfx::UiClick, Vec3::ZERO, 1.0, 0.0);
    m.play(Sfx::UiClick, Vec3::ZERO, 1.0, -2.0);
    assert_eq!(m.voice_count(), 2);

    let buf = render(&mut m, len);
    assert!(
        buf.iter().all(|&s| s == 0.0),
        "a non-positive rate made a sound"
    );
    m.reap();
    assert_eq!(
        m.voice_count(),
        0,
        "a non-positive-rate voice never finished"
    );
}

// 11. place_bank matches clips to ids by name, so a clip whose name is not a
//     known Sfx occupies no slot at all.
#[test]
fn a_clip_with_an_unknown_name_is_ignored_by_the_bank() {
    let stranger = Clip {
        name: "not_a_sound",
        samples: vec![0.5; 64],
        seconds: 0.1,
    };

    let mut m = mixer(
        vec![stranger.clone(), synth::synth_one(Sfx::Blaster)],
        SAMPLE_RATE,
    );
    at_origin(&mut m);
    m.play(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
    assert!(
        channel_energy(&render(&mut m, FRAMES), 0) > 0.0,
        "the known clip did not play"
    );

    let mut other = mixer(vec![stranger], SAMPLE_RATE);
    at_origin(&mut other);
    other.play(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
    let buf = render(&mut other, FRAMES);
    assert!(
        buf.iter().all(|&s| s == 0.0),
        "the unknown clip landed in a slot"
    );
}

// 12. A device rate below the clip rate stretches a voice over twice as many
//     frames as the clip has samples, so the tail blocks read past the end of
//     the clip and the resampler stops writing.
#[test]
fn a_slow_device_rate_stretches_a_voice_over_more_blocks() {
    let clip = synth::synth_one(Sfx::UiClick);
    let len = clip.samples.len();
    let mut m = mixer(vec![clip], SAMPLE_RATE / 2);
    at_origin(&mut m);
    m.play(Sfx::UiClick, Vec3::ZERO, 1.0, 1.0);

    let first = render(&mut m, len);
    assert!(
        channel_energy(&first, 0) > 0.0,
        "the stretched voice was silent"
    );
    assert_eq!(m.samples_played(), len as u64);
    m.reap();
    assert_eq!(m.voice_count(), 1, "the half-rate voice ended early");

    let second = render(&mut m, len);
    assert_eq!(m.samples_played(), 2 * len as u64);
    assert!(
        second.iter().all(|&s| s == 0.0),
        "the tail past the clip made sound"
    );
    m.reap();
    assert_eq!(m.voice_count(), 0, "the half-rate voice never finished");
}

// ---------------------------------------------------------------------------
// The device seam.
// ---------------------------------------------------------------------------

// 13. An offline mixer never claims a device; Mixer::new() either yields an
//     enabled mixer or None, and never panics.
#[test]
fn an_offline_mixer_is_not_enabled_and_new_never_panics() {
    let mut m = mixer(vec![], SAMPLE_RATE);
    assert!(!m.enabled(), "an offline mixer claims a device");
    at_origin(&mut m);
    m.play(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
    assert!(
        render(&mut m, FRAMES).iter().all(|&s| s == 0.0),
        "an empty bank made a sound"
    );

    match Mixer::new() {
        Some(live) => assert!(live.enabled(), "a live mixer reports enabled() == false"),
        None => {}
    }
}

// ---------------------------------------------------------------------------
// The synthesiser's public surface.
// ---------------------------------------------------------------------------

// 14. pitch_jitter reports the per-id multiplier the engine randomises with:
//     a bounded positive number for the transient sounds, exactly zero for the
//     steady ones.
#[test]
fn pitch_jitter_is_reported_per_sfx() {
    let mut steady = Vec::new();
    for &id in Sfx::ALL {
        let jitter = id.pitch_jitter();
        assert!(
            (0.0..=0.15).contains(&jitter),
            "{} jitter {} out of range",
            id.name(),
            jitter
        );
        if jitter == 0.0 {
            steady.push(id.name());
        }
    }

    assert_eq!(Sfx::Blaster.pitch_jitter(), 0.06);
    assert_eq!(Sfx::RocketExplosion.pitch_jitter(), 0.08);
    assert_eq!(Sfx::GrenadeBounce.pitch_jitter(), 0.15);
    assert_eq!(Sfx::Footstep.pitch_jitter(), 0.15);
    assert_eq!(Sfx::Pain.pitch_jitter(), 0.12);
    assert_eq!(Sfx::Rail.pitch_jitter(), 0.03);
    assert_eq!(Sfx::Death.pitch_jitter(), 0.05);
    assert_eq!(Sfx::Pickup.pitch_jitter(), 0.0);
    assert_eq!(Sfx::Ambient.pitch_jitter(), 0.0);

    assert_eq!(
        steady,
        vec![
            "pickup",
            "pickup_quad",
            "armor",
            "health",
            "ammo",
            "spawn",
            "score",
            "ui_click",
            "ambient"
        ],
        "the set of jitter-free ids changed"
    );
}

// 15. mix_resampled bails out on a non-positive rate and on a start at or past
//     the end of the buffer, and still mixes at a positive rate.
#[test]
fn mix_resampled_rejects_a_bad_rate_and_a_past_the_end_start() {
    let clip = synth::synth_one(Sfx::Blaster);
    let mut buf = vec![0.25f32; 64];

    synth::mix_resampled(&mut buf, &clip, 0, 1.0, 0.0);
    assert_eq!(buf, vec![0.25; 64], "rate 0.0 wrote into the buffer");
    synth::mix_resampled(&mut buf, &clip, 0, 1.0, -1.5);
    assert_eq!(buf, vec![0.25; 64], "a negative rate wrote into the buffer");
    let len = buf.len();
    synth::mix_resampled(&mut buf, &clip, len, 1.0, 1.0);
    assert_eq!(buf, vec![0.25; 64], "start == len wrote into the buffer");
    synth::mix_resampled(&mut buf, &clip, len + 999, 1.0, 1.0);
    assert_eq!(
        buf,
        vec![0.25; 64],
        "a start past the end wrote into the buffer"
    );

    synth::mix_resampled(&mut buf, &clip, 0, 1.0, 1.0);
    assert!(buf.iter().any(|&s| s != 0.25), "rate 1.0 wrote nothing");
}

// 16. mix adds the clip scaled by its gain and stops at the end of the buffer,
//     so a clip longer than the buffer is truncated rather than panicking.
#[test]
fn mix_truncates_a_clip_that_is_longer_than_the_buffer() {
    let clip = synth::synth_one(Sfx::UiClick);
    assert!(clip.samples.len() > 16);

    let mut buf = vec![0.0f32; 16];
    synth::mix(&mut buf, &clip, 0, 2.0);
    for (i, &s) in buf.iter().enumerate() {
        assert_eq!(
            s,
            clip.samples[i] * 2.0,
            "sample {i} was not the clip scaled by the gain"
        );
    }

    let mut tail = vec![1.0f32; 4];
    let start = tail.len() - 2;
    synth::mix(&mut tail, &clip, start, 1.0);
    assert_eq!(tail[start], 1.0 + clip.samples[0]);
    assert_eq!(tail[start + 1], 1.0 + clip.samples[1]);
}
