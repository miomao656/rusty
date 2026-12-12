//! Atmospheric sky and image-based lighting: the CPU mirror of the sky shader
//! used for ambient light, plus the irradiance and prefiltered-specular
//! cubemap builders.

use crate::math::{Vec3, clamp, lerp};

/// Everything the sky model needs: the sun, the gradient colours, the disk
/// shape, the cloud band and the exposure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkySettings {
    /// Direction the sun points *towards* (from the scene to the sun).
    pub sun_dir: Vec3,
    /// Multiplier on the sun disk and halo.
    pub sun_intensity: f32,
    /// Zenith gradient colour, linear RGB.
    pub zenith: [f32; 3],
    /// Horizon gradient colour, linear RGB.
    pub horizon: [f32; 3],
    /// Below-horizon ground colour, linear RGB.
    pub ground: [f32; 3],
    /// Angular radius of the sun disk, radians.
    pub sun_size: f32,
    /// How softly the disk edge falls off, 0..1.
    pub sun_softness: f32,
    /// Cloud coverage threshold, 0..1; higher is clearer.
    pub cloud_coverage: f32,
    /// Cloud drift speed in world units per second.
    pub cloud_speed: f32,
    /// Final exposure multiplier applied by the sample.
    pub exposure: f32,
}

impl Default for SkySettings {
    fn default() -> SkySettings {
        SkySettings {
            sun_dir: Vec3::new(-0.4, 0.3, 0.87).normalized(),
            sun_intensity: 6.0,
            zenith: [0.08, 0.16, 0.34],
            horizon: [0.42, 0.55, 0.72],
            ground: [0.10, 0.10, 0.12],
            sun_size: 0.02,
            sun_softness: 0.3,
            cloud_coverage: 0.5,
            cloud_speed: 2.0,
            exposure: 1.0,
        }
    }
}

// ---- noise, mirroring sky.wgsl -------------------------------------------

fn hash21(p: Vec2like) -> f32 {
    let h = (p.x * 127.1 + p.y * 311.7).sin() * 43758.545;
    h - h.floor()
}

/// A minimal (x, y) pair so the noise mirrors the WGSL without pulling in
/// `crate::math::Vec2`'s full API.
#[derive(Clone, Copy)]
struct Vec2like {
    x: f32,
    y: f32,
}

fn fract(v: f32) -> f32 {
    v - v.floor()
}

fn value_noise2(p: Vec2like) -> f32 {
    let i = Vec2like {
        x: p.x.floor(),
        y: p.y.floor(),
    };
    let f = Vec2like {
        x: fract(p.x),
        y: fract(p.y),
    };
    let u = Vec2like {
        x: f.x * f.x * (3.0 - 2.0 * f.x),
        y: f.y * f.y * (3.0 - 2.0 * f.y),
    };
    let a = hash21(i);
    let b = hash21(Vec2like {
        x: i.x + 1.0,
        y: i.y,
    });
    let c = hash21(Vec2like {
        x: i.x,
        y: i.y + 1.0,
    });
    let d = hash21(Vec2like {
        x: i.x + 1.0,
        y: i.y + 1.0,
    });
    lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y)
}

fn fbm2(p: Vec2like) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut q = p;
    for _ in 0..5 {
        sum += value_noise2(q) * amp;
        q = Vec2like {
            x: q.x * 2.02,
            y: q.y * 2.02,
        };
        amp *= 0.5;
    }
    sum
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---- the sky sample ---------------------------------------------------------

/// Sample the sky for a direction — the CPU mirror of the sky shader, used for
/// ambient light and for the IBL prefilter. `time` drives the cloud drift.
pub fn sample_sky(settings: &SkySettings, dir: Vec3, time: f32) -> [f32; 3] {
    let dir = if dir.length_sq() > 1e-8 {
        dir.normalized()
    } else {
        Vec3::Z
    };
    let sun = if settings.sun_dir.length_sq() > 1e-8 {
        settings.sun_dir.normalized()
    } else {
        Vec3::Z
    };
    let up = clamp(dir.z, -1.0, 1.0);

    // Sky gradient: zenith overhead, horizon colour at the rim, ground below.
    let horizon_mix = (1.0 - up.abs()).powf(3.0);
    let mut color = [
        lerp(settings.zenith[0], settings.horizon[0], horizon_mix),
        lerp(settings.zenith[1], settings.horizon[1], horizon_mix),
        lerp(settings.zenith[2], settings.horizon[2], horizon_mix),
    ];
    if up < 0.0 {
        let ground_mix = clamp(-up * 4.0, 0.0, 1.0);
        for c in 0..3 {
            color[c] = lerp(color[c], settings.ground[c], ground_mix);
        }
    }

    // Sun disk and halo.
    let sun_dot = dir.dot(sun).max(0.0);
    let edge = lerp(
        1.0 - settings.sun_softness,
        1.0,
        clamp(settings.sun_softness, 0.0, 1.0),
    );
    let disk = smoothstep(edge - settings.sun_size, edge + settings.sun_size, sun_dot);
    for c in 0..3 {
        color[c] += disk * settings.sun_intensity * [1.0, 0.92, 0.78][c];
    }
    let halo = sun_dot.powf(24.0) * 0.35;
    for c in 0..3 {
        color[c] += halo * [1.0, 0.8, 0.6][c];
    }

    // Cloud band, projected onto a plane 900 units above the origin.
    if dir.z > 0.02 {
        let t = (900.0 - 0.0) / dir.z;
        let cloud_pos = Vec2like {
            x: dir.x * t * 0.00035 + time * settings.cloud_speed * 0.002,
            y: dir.y * t * 0.00035,
        };
        let clouds = fbm2(cloud_pos);
        let cover = smoothstep(
            settings.cloud_coverage - 0.04,
            settings.cloud_coverage + 0.28,
            clouds,
        );
        let fade = smoothstep(0.02, 0.25, dir.z);
        let cloud = [0.86, 0.88, 0.92];
        for c in 0..3 {
            color[c] = lerp(color[c], cloud[c], cover * fade * 0.75);
        }
    }

    [
        color[0] * settings.exposure,
        color[1] * settings.exposure,
        color[2] * settings.exposure,
    ]
}

/// Luminance of a linear RGB triple.
pub fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

// ---- cube faces -------------------------------------------------------------

/// The direction of a texel on cubemap face `face` at (u, v) in 0..1, with the
/// standard cross layout: +X, -X, +Y, -Y, +Z, -Z.
fn cube_dir(face: usize, u: f32, v: f32) -> Vec3 {
    // u, v in -1..1.
    let (s, t) = (u * 2.0 - 1.0, v * 2.0 - 1.0);
    match face {
        0 => Vec3::new(1.0, -t, -s),
        1 => Vec3::new(-1.0, -t, s),
        2 => Vec3::new(s, 1.0, -t),
        3 => Vec3::new(s, -1.0, t),
        4 => Vec3::new(s, -t, 1.0),
        _ => Vec3::new(-s, -t, -1.0),
    }
}

/// Encode a linear RGB triple as RGBA8.
fn encode(c: [f32; 3]) -> [u8; 4] {
    [
        (clamp(c[0], 0.0, 1.0) * 255.0).round() as u8,
        (clamp(c[1], 0.0, 1.0) * 255.0).round() as u8,
        (clamp(c[2], 0.0, 1.0) * 255.0).round() as u8,
        255,
    ]
}

/// Build an irradiance cubemap (diffuse IBL) by integrating the sky over each
/// texel's hemisphere. Returns `size * size * 6` RGBA8 texels, face-major in
/// the +X, -X, +Y, -Y, +Z, -Z order.
pub fn build_irradiance(settings: &SkySettings, size: u32, time: f32) -> Vec<[u8; 4]> {
    let size = size.max(1);
    let mut out = vec![[0u8; 4]; (size * size * 6) as usize];
    let samples = 32;
    for face in 0..6 {
        for y in 0..size {
            for x in 0..size {
                let u = (x as f32 + 0.5) / size as f32;
                let v = (y as f32 + 0.5) / size as f32;
                let n = cube_dir(face, u, v).normalized();
                let mut acc = [0.0f32; 3];
                let mut weight = 0.0;
                for i in 0..samples {
                    let dir = hemisphere_dir(n, i, samples);
                    let s = sample_sky(settings, dir, time);
                    let cos = dir.dot(n).max(0.0);
                    for c in 0..3 {
                        acc[c] += s[c] * cos;
                    }
                    weight += cos;
                }
                if weight > 0.0 {
                    acc = [acc[0] / weight, acc[1] / weight, acc[2] / weight];
                }
                out[(face as u32 * size * size + y * size + x) as usize] = encode(acc);
            }
        }
    }
    out
}

/// Build a prefiltered specular cubemap with roughness-based mip levels.
/// Level `i` has size `>> i` and roughness `i / (mips - 1)`; returns one RGBA8
/// buffer per level, largest first.
pub fn build_prefiltered(
    settings: &SkySettings,
    size: u32,
    mips: u32,
    time: f32,
) -> Vec<Vec<[u8; 4]>> {
    let size = size.max(1);
    let mips = mips.clamp(1, 12);
    let mut out = Vec::with_capacity(mips as usize);
    for mip in 0..mips {
        let level_size = (size >> mip).max(1);
        let roughness = if mips > 1 {
            mip as f32 / (mips - 1) as f32
        } else {
            0.0
        };
        let mut level = vec![[0u8; 4]; (level_size * level_size * 6) as usize];
        let samples = 32;
        for face in 0..6 {
            for y in 0..level_size {
                for x in 0..level_size {
                    let u = (x as f32 + 0.5) / level_size as f32;
                    let v = (y as f32 + 0.5) / level_size as f32;
                    let n = cube_dir(face, u, v).normalized();
                    let mut acc = [0.0f32; 3];
                    for i in 0..samples {
                        // Roughness spreads the sample direction away from the
                        // mirror direction; at roughness 1 it covers the whole
                        // hemisphere.
                        let mirror = reflect_dir(n, i, samples);
                        let dir = Vec3::new(
                            lerp(mirror.x, n.x, roughness),
                            lerp(mirror.y, n.y, roughness),
                            lerp(mirror.z, n.z, roughness),
                        )
                        .normalized();
                        let s = sample_sky(settings, dir, time);
                        for c in 0..3 {
                            acc[c] += s[c];
                        }
                    }
                    acc = [
                        acc[0] / samples as f32,
                        acc[1] / samples as f32,
                        acc[2] / samples as f32,
                    ];
                    level[(face as u32 * level_size * level_size + y * level_size + x) as usize] =
                        encode(acc);
                }
            }
        }
        out.push(level);
    }
    out
}

/// A deterministic point on the unit hemisphere around `n`, evenly spread over
/// `samples` samples.
fn hemisphere_dir(n: Vec3, i: usize, samples: usize) -> Vec3 {
    // Fibonacci spiral on the disc, mapped onto the hemisphere.
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    let t = (i as f32 + 0.5) / samples as f32;
    let r = t.sqrt();
    let theta = golden * i as f32;
    let dx = r * theta.cos();
    let dy = r * theta.sin();
    let dz = (1.0 - r * r).sqrt();
    // Build a tangent basis around n.
    let up = if n.z.abs() > 0.99 { Vec3::X } else { Vec3::Z };
    let tangent = up.cross(n).normalized();
    let bitangent = n.cross(tangent);
    (tangent * dx + bitangent * dy + n * dz).normalized()
}

/// A deterministic mirror-ish direction around `n` for the prefilter: the
/// sample direction `h` mirrored about `n`.
fn reflect_dir(n: Vec3, i: usize, samples: usize) -> Vec3 {
    let h = hemisphere_dir(n, i, samples);
    h * 2.0 * h.dot(n) - n
}

/// Average irradiance for a normal direction, for cheap ambient: the sky
/// integrated over the hemisphere around `normal`, cosine-weighted.
pub fn irradiance_for_normal(settings: &SkySettings, normal: Vec3, time: f32) -> [f32; 3] {
    let n = if normal.length_sq() > 1e-8 {
        normal.normalized()
    } else {
        Vec3::Z
    };
    let samples = 64;
    let mut acc = [0.0f32; 3];
    let mut weight = 0.0;
    for i in 0..samples {
        let dir = hemisphere_dir(n, i, samples);
        let s = sample_sky(settings, dir, time);
        let cos = dir.dot(n).max(0.0);
        for c in 0..3 {
            acc[c] += s[c] * cos;
        }
        weight += cos;
    }
    if weight > 0.0 {
        [acc[0] / weight, acc[1] / weight, acc[2] / weight]
    } else {
        [0.0; 3]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sun_side_is_brighter_than_anti_sun() {
        let s = SkySettings::default();
        let sun = sample_sky(&s, s.sun_dir, 0.0);
        let anti = sample_sky(&s, -s.sun_dir, 0.0);
        assert!(
            luminance(sun) > luminance(anti) * 2.0,
            "sun {} vs anti-sun {}",
            luminance(sun),
            luminance(anti)
        );
    }

    #[test]
    fn zenith_is_bluer_than_the_horizon() {
        let s = SkySettings::default();
        let zenith_ratio = s.zenith[2] / s.zenith[0];
        let horizon_ratio = s.horizon[2] / s.horizon[0];
        assert!(
            zenith_ratio > horizon_ratio * 2.0,
            "{zenith_ratio} vs {horizon_ratio}"
        );
        // And the sampled sky agrees: with the sun off, looking up is bluer
        // than looking at the rim. The default sun sits near the zenith, so its
        // disk would dominate the comparison.
        let mut no_sun = s;
        no_sun.sun_intensity = 0.0;
        let up = sample_sky(&no_sun, Vec3::Z, 0.0);
        let rim = sample_sky(&no_sun, Vec3::X, 0.0);
        assert!(up[2] / up[0] > rim[2] / rim[0], "up {:?} rim {:?}", up, rim);
    }

    #[test]
    fn cubemaps_have_the_requested_shape() {
        let s = SkySettings::default();
        let irr = build_irradiance(&s, 8, 0.0);
        assert_eq!(irr.len(), 8 * 8 * 6);
        let pre = build_prefiltered(&s, 16, 4, 0.0);
        assert_eq!(pre.len(), 4);
        let sizes: Vec<usize> = pre.iter().map(|l| l.len()).collect();
        assert_eq!(
            sizes,
            vec![
                (16 * 16 * 6) as usize,
                (8 * 8 * 6) as usize,
                (4 * 4 * 6) as usize,
                (2 * 2 * 6) as usize
            ]
        );
    }

    /// The builders are pure CPU functions over the settings: the same input
    /// produces byte-identical maps, which is what makes the renderer's
    /// "rebuild on settings change" deterministic.
    #[test]
    fn cubemap_builds_are_deterministic() {
        let s = SkySettings::default();
        assert_eq!(build_irradiance(&s, 8, 0.0), build_irradiance(&s, 8, 0.0));
        assert_eq!(
            build_prefiltered(&s, 8, 3, 0.5),
            build_prefiltered(&s, 8, 3, 0.5)
        );
        // A different setting changes the bytes (the maps really track the
        // sky, not a constant).
        let mut red = s;
        red.zenith = [0.9, 0.1, 0.1];
        assert_ne!(build_irradiance(&s, 8, 0.0), build_irradiance(&red, 8, 0.0));
    }

    #[test]
    fn up_facing_irradiance_beats_down_facing() {
        let s = SkySettings::default();
        let up = irradiance_for_normal(&s, Vec3::Z, 0.0);
        let down = irradiance_for_normal(&s, -Vec3::Z, 0.0);
        assert!(
            luminance(up) > luminance(down),
            "up {} vs down {}",
            luminance(up),
            luminance(down)
        );
    }
}
