//! WAV file decoding into a [`Clip`] at [`SAMPLE_RATE`].
//!
//! A small, dependency-free RIFF/WAVE parser: PCM (format tag 1) only,
//! 8-bit unsigned or 16-bit signed little-endian samples, mono or stereo
//! (stereo is downmixed to mono by averaging the channels). Any source
//! sample rate is accepted and resampled to 48 kHz by linear
//! interpolation; a clip already at 48 kHz is copied unchanged. Unknown
//! chunks (`LIST`, `fact`, …) are skipped. Clips longer than
//! [`MAX_SECONDS`] are rejected so a hostile file cannot force a huge
//! allocation. Every failure is an `Err` naming the problem — decoding
//! never panics on malformed input.

use crate::audio::synth::{Clip, SAMPLE_RATE};

/// Longest WAV clip accepted, in seconds (measured at the source rate).
pub const MAX_SECONDS: f64 = 120.0;

fn u16le(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

fn u32le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Decode WAV `bytes` into a mono [`Clip`] at [`SAMPLE_RATE`].
///
/// The returned clip is named `"wav"`; callers that register it (such as
/// `AssetServer::load_file_sound`) keep the file's name in their own slot.
/// `seconds` is the resampled length divided by [`SAMPLE_RATE`].
///
/// # Errors
///
/// Returns a message naming the problem for: input too short for a
/// RIFF/WAVE header, missing `RIFF` or `WAVE` magic, a truncated chunk
/// header or chunk body, a missing `fmt ` or `data` chunk, a `fmt `
/// chunk smaller than 16 bytes, a non-PCM format tag (the tag is named),
/// a channel count other than 1 or 2, a zero sample rate, a bit depth
/// other than 8 or 16, an empty `data` chunk, or a clip longer than
/// [`MAX_SECONDS`].
pub fn decode_wav(bytes: &[u8]) -> Result<Clip, String> {
    if bytes.len() < 12 {
        return Err("not a WAV file: too short for a RIFF/WAVE header".to_string());
    }
    if &bytes[0..4] != b"RIFF" {
        return Err("not a WAV file: missing RIFF header".to_string());
    }
    if &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file: missing WAVE header".to_string());
    }

    // (format tag, channels, sample rate, bits per sample)
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<&[u8]> = None;
    let mut off = 12usize;
    while off < bytes.len() {
        if bytes.len() - off < 8 {
            return Err("truncated WAV: incomplete chunk header".to_string());
        }
        let id = &bytes[off..off + 4];
        let size = u32le(&bytes[off + 4..off + 8]) as usize;
        let start = off + 8;
        let end = start
            .checked_add(size)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| {
                format!(
                    "truncated WAV: chunk '{}' declares {size} bytes past the end of the file",
                    String::from_utf8_lossy(id)
                )
            })?;
        match id {
            b"fmt " => {
                if size < 16 {
                    return Err("malformed WAV: fmt chunk is smaller than 16 bytes".to_string());
                }
                let chunk = &bytes[start..end];
                fmt = Some((
                    u16le(&chunk[0..2]),
                    u16le(&chunk[2..4]),
                    u32le(&chunk[4..8]),
                    u16le(&chunk[14..16]),
                ));
            }
            b"data" => data = Some(&bytes[start..end]),
            _ => {}
        }
        // Chunks are word-aligned: an odd size carries one pad byte.
        off = end + (size % 2);
    }

    let Some((tag, channels, sample_rate, bits)) = fmt else {
        return Err("malformed WAV: missing fmt chunk".to_string());
    };
    let Some(data) = data else {
        return Err("malformed WAV: missing data chunk".to_string());
    };
    if tag != 1 {
        return Err(format!(
            "unsupported WAV format tag {tag}: only PCM (1) can be decoded"
        ));
    }
    if channels != 1 && channels != 2 {
        return Err(format!(
            "unsupported WAV channel count {channels}: only mono or stereo can be decoded"
        ));
    }
    if sample_rate == 0 {
        return Err("malformed WAV: sample rate is zero".to_string());
    }
    if bits != 8 && bits != 16 {
        return Err(format!(
            "unsupported WAV bit depth {bits}: only 8-bit and 16-bit PCM can be decoded"
        ));
    }

    let bytes_per_sample = (bits / 8) as usize;
    let frame_size = channels as usize * bytes_per_sample;
    let frames = data.len() / frame_size;
    if frames == 0 {
        return Err("malformed WAV: data chunk holds no complete frames".to_string());
    }
    if frames as f64 / sample_rate as f64 > MAX_SECONDS {
        return Err(format!(
            "WAV is too long: {:.1} seconds exceeds the {MAX_SECONDS:.0} second limit",
            frames as f64 / sample_rate as f64
        ));
    }

    let decode_sample = |sample: &[u8]| -> f32 {
        if bits == 8 {
            (sample[0] as f32 - 128.0) / 128.0
        } else {
            i16::from_le_bytes([sample[0], sample[1]]) as f32 / 32768.0
        }
    };
    let usable = &data[..frames * frame_size];
    let mut mono: Vec<f32> = Vec::with_capacity(frames);
    for frame in usable.chunks_exact(frame_size) {
        if channels == 1 {
            mono.push(decode_sample(&frame[..bytes_per_sample]));
        } else {
            let left = decode_sample(&frame[..bytes_per_sample]);
            let right = decode_sample(&frame[bytes_per_sample..]);
            mono.push((left + right) * 0.5);
        }
    }

    let samples = if sample_rate == SAMPLE_RATE {
        mono
    } else {
        let out_len =
            ((frames as f64 * SAMPLE_RATE as f64 / sample_rate as f64).round() as usize).max(1);
        let mut out: Vec<f32> = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let pos = i as f64 * sample_rate as f64 / SAMPLE_RATE as f64;
            let idx = pos.floor() as usize;
            if idx + 1 < mono.len() {
                let frac = (pos - idx as f64) as f32;
                out.push(mono[idx] + (mono[idx + 1] - mono[idx]) * frac);
            } else {
                out.push(mono[idx.min(mono.len() - 1)]);
            }
        }
        out
    };

    let seconds = samples.len() as f32 / SAMPLE_RATE as f32;
    Ok(Clip {
        name: "wav",
        samples,
        seconds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(id);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    fn fmt_chunk(tag: u16, channels: u16, sample_rate: u32, bits: u16) -> Vec<u8> {
        let block_align = channels * (bits / 8);
        let mut payload = Vec::with_capacity(16);
        payload.extend_from_slice(&tag.to_le_bytes());
        payload.extend_from_slice(&channels.to_le_bytes());
        payload.extend_from_slice(&sample_rate.to_le_bytes());
        payload.extend_from_slice(&(sample_rate * block_align as u32).to_le_bytes());
        payload.extend_from_slice(&block_align.to_le_bytes());
        payload.extend_from_slice(&bits.to_le_bytes());
        chunk(b"fmt ", &payload)
    }

    fn wav(chunks: &[Vec<u8>]) -> Vec<u8> {
        let body: usize = chunks.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(12 + body);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((4 + body) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        for chunk in chunks {
            out.extend_from_slice(chunk);
        }
        out
    }

    fn mono16(samples: &[i32]) -> Vec<u8> {
        let mut payload = Vec::with_capacity(samples.len() * 2);
        for &sample in samples {
            payload.extend_from_slice(&(sample as i16).to_le_bytes());
        }
        chunk(b"data", &payload)
    }

    fn assert_samples(actual: &[f32], expected: &[f32]) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "length {actual:?} vs {expected:?}"
        );
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() < 1e-6, "sample {i}: {a} vs expected {e}");
        }
    }

    #[test]
    fn decodes_16bit_mono_including_negative_values() {
        let bytes = wav(&[
            fmt_chunk(1, 1, SAMPLE_RATE, 16),
            mono16(&[0, 16384, -16384, 32767, -32768]),
        ]);
        let clip = decode_wav(&bytes).expect("16-bit mono WAV decodes");
        assert_eq!(clip.name, "wav");
        assert_samples(&clip.samples, &[0.0, 0.5, -0.5, 32767.0 / 32768.0, -1.0]);
        assert!((clip.seconds - 5.0 / SAMPLE_RATE as f32).abs() < 1e-9);
    }

    #[test]
    fn decodes_8bit_unsigned() {
        let bytes = wav(&[
            fmt_chunk(1, 1, SAMPLE_RATE, 8),
            chunk(b"data", &[0, 128, 255, 64]),
        ]);
        let clip = decode_wav(&bytes).expect("8-bit mono WAV decodes");
        assert_samples(&clip.samples, &[-1.0, 0.0, 127.0 / 128.0, -0.5]);
    }

    #[test]
    fn stereo_downmix_averages_the_channels() {
        let mut payload = Vec::new();
        for (left, right) in [(16384i32, -16384i32), (32767, 0), (-32768, -32768)] {
            payload.extend_from_slice(&(left as i16).to_le_bytes());
            payload.extend_from_slice(&(right as i16).to_le_bytes());
        }
        let bytes = wav(&[fmt_chunk(1, 2, SAMPLE_RATE, 16), chunk(b"data", &payload)]);
        let clip = decode_wav(&bytes).expect("stereo WAV decodes");
        assert_samples(&clip.samples, &[0.0, (32767.0 / 32768.0) * 0.5, -1.0]);
    }

    #[test]
    fn resamples_24k_to_48k_by_linear_interpolation() {
        let bytes = wav(&[fmt_chunk(1, 1, 24_000, 16), mono16(&[0, 16384])]);
        let clip = decode_wav(&bytes).expect("24 kHz WAV decodes");
        assert_eq!(clip.samples.len(), 4, "24 kHz must double to 48 kHz");
        assert_samples(&clip.samples, &[0.0, 0.25, 0.5, 0.5]);
        assert!((clip.seconds - 4.0 / SAMPLE_RATE as f32).abs() < 1e-9);
    }

    #[test]
    fn a_very_high_source_rate_still_yields_one_frame() {
        let bytes = wav(&[fmt_chunk(1, 1, 192_000, 16), mono16(&[16384])]);
        let clip = decode_wav(&bytes).expect("192 kHz WAV decodes");
        assert_samples(&clip.samples, &[0.5]);
    }

    #[test]
    fn unknown_chunks_are_skipped_including_odd_sized_ones() {
        let bytes = wav(&[
            fmt_chunk(1, 1, SAMPLE_RATE, 16),
            chunk(b"LIST", b"abc"),
            chunk(b"fact", &[4, 0, 0, 0]),
            mono16(&[8192]),
        ]);
        let clip = decode_wav(&bytes).expect("WAV with unknown chunks decodes");
        assert_samples(&clip.samples, &[0.25]);
    }

    #[test]
    fn data_before_fmt_still_decodes() {
        let bytes = wav(&[mono16(&[-8192]), fmt_chunk(1, 1, SAMPLE_RATE, 16)]);
        let clip = decode_wav(&bytes).expect("chunk order does not matter");
        assert_samples(&clip.samples, &[-0.25]);
    }

    #[test]
    fn rejects_too_short_and_bad_magic() {
        assert!(decode_wav(b"RIFF").unwrap_err().contains("too short"));
        let mut bad_riff = wav(&[fmt_chunk(1, 1, SAMPLE_RATE, 16), mono16(&[0])]);
        bad_riff[0..4].copy_from_slice(b"RIFX");
        assert!(decode_wav(&bad_riff).unwrap_err().contains("RIFF"));
        let mut bad_wave = wav(&[fmt_chunk(1, 1, SAMPLE_RATE, 16), mono16(&[0])]);
        bad_wave[8..12].copy_from_slice(b"WVAE");
        assert!(decode_wav(&bad_wave).unwrap_err().contains("WAVE"));
    }

    #[test]
    fn rejects_missing_fmt_and_missing_data() {
        let no_fmt = wav(&[mono16(&[0])]);
        assert!(decode_wav(&no_fmt).unwrap_err().contains("fmt"));
        let no_data = wav(&[fmt_chunk(1, 1, SAMPLE_RATE, 16)]);
        assert!(decode_wav(&no_data).unwrap_err().contains("data"));
    }

    #[test]
    fn rejects_non_pcm_format_tag_naming_it() {
        let bytes = wav(&[fmt_chunk(3, 1, SAMPLE_RATE, 16), mono16(&[0])]);
        let err = decode_wav(&bytes).unwrap_err();
        assert!(err.contains("format tag 3"), "{err}");
    }

    #[test]
    fn rejects_truncated_chunks() {
        // A data chunk declaring more bytes than the file holds.
        let mut truncated = wav(&[fmt_chunk(1, 1, SAMPLE_RATE, 16)]);
        truncated.extend_from_slice(b"data");
        truncated.extend_from_slice(&100u32.to_le_bytes());
        truncated.extend_from_slice(&[0, 0]);
        assert!(decode_wav(&truncated).unwrap_err().contains("truncated"));
        // A trailing partial chunk header after a complete fmt chunk.
        let mut partial = wav(&[fmt_chunk(1, 1, SAMPLE_RATE, 16)]);
        partial.extend_from_slice(b"dat");
        assert!(decode_wav(&partial).unwrap_err().contains("truncated"));
        // A fmt chunk smaller than the 16-byte PCM layout.
        let tiny_fmt = wav(&[chunk(b"fmt ", &[1, 0, 1, 0]), mono16(&[0])]);
        assert!(decode_wav(&tiny_fmt).unwrap_err().contains("fmt"));
    }

    #[test]
    fn rejects_bad_channels_rate_bits_and_empty_data() {
        let three_ch = wav(&[fmt_chunk(1, 3, SAMPLE_RATE, 16), mono16(&[0, 0, 0])]);
        assert!(
            decode_wav(&three_ch)
                .unwrap_err()
                .contains("channel count 3")
        );
        let zero_rate = wav(&[fmt_chunk(1, 1, 0, 16), mono16(&[0])]);
        assert!(
            decode_wav(&zero_rate)
                .unwrap_err()
                .contains("sample rate is zero")
        );
        let bits24 = wav(&[fmt_chunk(1, 1, SAMPLE_RATE, 24), chunk(b"data", &[0, 0, 0])]);
        assert!(decode_wav(&bits24).unwrap_err().contains("bit depth 24"));
        let empty = wav(&[fmt_chunk(1, 1, SAMPLE_RATE, 16), chunk(b"data", &[])]);
        assert!(
            decode_wav(&empty)
                .unwrap_err()
                .contains("no complete frames")
        );
    }

    #[test]
    fn rejects_clips_longer_than_the_limit() {
        // 960_001 frames at 8 kHz is just over 120 seconds.
        let payload = vec![128u8; 960_001];
        let bytes = wav(&[fmt_chunk(1, 1, 8_000, 8), chunk(b"data", &payload)]);
        let err = decode_wav(&bytes).unwrap_err();
        assert!(err.contains("too long"), "{err}");
    }
}
