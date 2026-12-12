//! Procedural terrain: a seeded heightfield with height, normal and
//! splat-weight queries, plus a MeshBuilder output for the renderer.
//! Deterministic: the same seed always produces the same terrain.
//!
//! Conventions:
//!
//! - **Heights** live in `[0, amplitude]` ups (Z-up, world units). The
//!   noise field is normalised to 0..1 before scaling, so the floor is 0.
//! - **Flatten** blends heights toward 0 inside a centre disk of radius
//!   `0.15·extent` (a flat spawn plaza at sea level), fading out by
//!   `0.30·extent`.
//! - **Splat weights** are `[grass, rock, dirt, snow]`, always summing to
//!   exactly 1.0: rock grows with slope (full by slope 0.70), snow grows
//!   with height (fading in above `0.75·amplitude` over `0.15·amplitude`),
//!   dirt fills the moderate-slope band between grass and rock, and grass
//!   takes the remainder (flat, low ground).
//! - **Mesh** uv is the world XY normalised to 0..1 across the extent;
//!   vertices are shared (grid²), two CCW triangles per cell as seen from
//!   +Z. Grids up to 65535² keep indices inside u32.

use crate::asset::texture::noise::{fbm, ridged};
use crate::math::Vec3;
use crate::render::mesh::{MeshBuilder, Vertex};
use crate::rng::Rng;

/// Lattice cells the base noise frequency spans across the whole map. Each
/// fbm/ridged octave doubles this, so the finest detail is
/// `BASE_CELLS·2^(octaves−1)` cells across the map.
const BASE_CELLS: f32 = 6.0;

/// Plaza radius as a fraction of `extent`: fully flat inside, faded out by
/// twice this distance.
const PLAZA_RADIUS: f32 = 0.15;

/// Hermite smoothstep between edges `e0` and `e1`.
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Everything that shapes a [`Heightfield`].
#[derive(Clone)]
pub struct TerrainConfig {
    /// Seed for the PCG32 stream that derives the noise seeds.
    pub seed: u64,
    /// Terrain spans `[-extent, extent]` in X and Y (ups). Default 2000.0.
    pub extent: f32,
    /// Samples per side of the height grid; the grid is `grid × grid`.
    /// Default 257 (power-of-two + 1). Clamped to at least 2.
    pub grid: usize,
    /// Peak-to-peak height in ups; heights live in `[0, amplitude]`.
    /// Default 400.0.
    pub amplitude: f32,
    /// fbm octaves (1..=64, default 6).
    pub octaves: u32,
    /// 0..1 mix of ridged-multifractal over fbm; default 0.5.
    pub ridge_weight: f32,
    /// 0..1: fraction of the map forced toward flat (spawn plaza);
    /// default 0.0.
    pub flatten: f32,
}

impl Default for TerrainConfig {
    fn default() -> TerrainConfig {
        TerrainConfig {
            seed: 0,
            extent: 2000.0,
            grid: 257,
            amplitude: 400.0,
            octaves: 6,
            ridge_weight: 0.5,
            flatten: 0.0,
        }
    }
}

/// A seeded procedural heightfield: `grid × grid` samples over
/// `[-extent, extent]²`, built once from the config and queried by world
/// position. Every query clamps out-of-extent coordinates to the edge, so
/// nothing panics.
pub struct Heightfield {
    cfg: TerrainConfig,
    /// Row-major `grid × grid` heights in `[0, amplitude]`.
    heights: Vec<f32>,
}

impl Heightfield {
    /// Build the grid once. The config is clamped to a workable range
    /// (grid ≥ 2, positive extent, non-negative amplitude, 1..=64 octaves,
    /// weights in 0..1) so a degenerate config degrades instead of panicking.
    pub fn new(cfg: TerrainConfig) -> Self {
        let cfg = TerrainConfig {
            seed: cfg.seed,
            extent: if cfg.extent.is_finite() && cfg.extent > 1e-3 {
                cfg.extent
            } else {
                1e-3
            },
            grid: cfg.grid.max(2),
            amplitude: cfg.amplitude.max(0.0),
            octaves: cfg.octaves.clamp(1, 64),
            ridge_weight: cfg.ridge_weight.clamp(0.0, 1.0),
            flatten: cfg.flatten.clamp(0.0, 1.0),
        };

        // Derive the two noise seeds from one PCG32 stream: decorrelated
        // from cfg.seed and from each other, fully deterministic.
        let mut rng = Rng::new(cfg.seed);
        let seed_fbm = rng.next_u32();
        let seed_ridged = rng.next_u32();

        let mut heights = vec![0.0f32; cfg.grid * cfg.grid];
        let span = (cfg.grid - 1) as f32;
        // One lattice cell wider than the sample range, so the periodic
        // noise never wraps inside the map (no edge tiling).
        let period = BASE_CELLS + 1.0;
        let plaza_r = PLAZA_RADIUS * cfg.extent;
        for j in 0..cfg.grid {
            for i in 0..cfg.grid {
                let u = i as f32 / span;
                let v = j as f32 / span;
                let nx = u * BASE_CELLS;
                let ny = v * BASE_CELLS;
                // fbm and ridged both return 0..1, so the mix does too and
                // heights land in [0, amplitude].
                let base = cfg.ridge_weight
                    * ridged(nx, ny, period, period, cfg.octaves, seed_ridged)
                    + (1.0 - cfg.ridge_weight) * fbm(nx, ny, period, period, cfg.octaves, seed_fbm);
                let mut h = cfg.amplitude * base;
                // Flatten: blend toward 0 inside the plaza disk, fading to
                // nothing by twice the plaza radius.
                let wx = -cfg.extent + 2.0 * cfg.extent * u;
                let wy = -cfg.extent + 2.0 * cfg.extent * v;
                let dist = (wx * wx + wy * wy).sqrt();
                let w = cfg.flatten * (1.0 - smoothstep(plaza_r, 2.0 * plaza_r, dist));
                h *= 1.0 - w;
                heights[j * cfg.grid + i] = h;
            }
        }
        Self { cfg, heights }
    }

    /// The (clamped) config this heightfield was built from.
    pub fn config(&self) -> &TerrainConfig {
        &self.cfg
    }

    /// Bilinear-interpolated height at world (x, y); outside the extent
    /// clamps to the edge.
    pub fn height(&self, x: f32, y: f32) -> f32 {
        let e = self.cfg.extent;
        let n = (self.cfg.grid - 1) as f32;
        let fx = (((x.clamp(-e, e) + e) / (2.0 * e)) * n).clamp(0.0, n);
        let fy = (((y.clamp(-e, e) + e) / (2.0 * e)) * n).clamp(0.0, n);
        let i0 = (fx.floor() as usize).min(self.cfg.grid - 2);
        let j0 = (fy.floor() as usize).min(self.cfg.grid - 2);
        let tx = fx - i0 as f32;
        let ty = fy - j0 as f32;
        let g = self.cfg.grid;
        let a = self.heights[j0 * g + i0];
        let b = self.heights[j0 * g + i0 + 1];
        let c = self.heights[(j0 + 1) * g + i0];
        let d = self.heights[(j0 + 1) * g + i0 + 1];
        let top = a + (b - a) * tx;
        let bot = c + (d - c) * tx;
        top + (bot - top) * ty
    }

    /// Central-difference normal (unit length, +Z up convention): the
    /// gradient of the height field negated and lifted. At the edges uses
    /// one-sided differences; outside the extent clamps to the edge.
    pub fn normal(&self, x: f32, y: f32) -> Vec3 {
        let e = self.cfg.extent;
        let step = 2.0 * e / (self.cfg.grid - 1) as f32;
        let x = x.clamp(-e, e);
        let y = y.clamp(-e, e);
        let (xm, xp) = if x - step < -e {
            (x, x + step)
        } else if x + step > e {
            (x - step, x)
        } else {
            (x - step, x + step)
        };
        let (ym, yp) = if y - step < -e {
            (y, y + step)
        } else if y + step > e {
            (y - step, y)
        } else {
            (y - step, y + step)
        };
        let gx = (self.height(xp, y) - self.height(xm, y)) / (xp - xm);
        let gy = (self.height(x, yp) - self.height(x, ym)) / (yp - ym);
        Vec3::new(-gx, -gy, 1.0).normalized()
    }

    /// Slope 0..1 (0 flat, 1 vertical-ish) from the normal's Z.
    pub fn slope(&self, x: f32, y: f32) -> f32 {
        (1.0 - self.normal(x, y).z).clamp(0.0, 1.0)
    }

    /// Splat weights `[grass, rock, dirt, snow]`, summing to exactly 1.0.
    ///
    /// Bands (all smoothstep): rock grows with slope from 0.40 to 0.70;
    /// snow grows with height, fading in above `0.75·amplitude` over
    /// `0.15·amplitude`; dirt fills the moderate-slope gap from 0.10 to
    /// 0.30 and yields to rock; grass takes the remainder, so it dominates
    /// flat low ground. Weights are clamped non-negative and normalised.
    pub fn splat_weights(&self, x: f32, y: f32) -> [f32; 4] {
        let amp = self.cfg.amplitude;
        let h = self.height(x, y);
        let s = self.slope(x, y);
        let rock = smoothstep(0.40, 0.70, s);
        let snow = if amp > 0.0 {
            smoothstep(0.75 * amp, 0.90 * amp, h)
        } else {
            0.0
        };
        let dirt = smoothstep(0.10, 0.30, s) * (1.0 - rock);
        let grass = (1.0 - rock - dirt - snow).max(0.0);
        // grass + rock + dirt + snow is always > 0 (grass alone carries
        // anything the bands leave), so the normalisation never divides by
        // zero.
        let sum = grass + rock + dirt + snow;
        [grass / sum, rock / sum, dirt / sum, snow / sum]
    }

    /// The splat weights as an RGBA8 image at grid resolution: one texel
    /// per grid sample, R=grass, G=rock, B=dirt, A=snow, each weight
    /// quantised to the nearest 0..255 (round-trip within 1/255). Row-major,
    /// first row `j = 0`, the layout [`Self::build_mesh`] vertices and the
    /// texture upload expect; the renderer uploads it through
    /// [`crate::render::backend::Gpu::upload_texture`] and the scene shader
    /// samples it by the mesh's world-XY uv.
    pub fn splat_rgba(&self) -> Vec<u8> {
        let g = self.cfg.grid;
        let e = self.cfg.extent;
        let span = (g - 1) as f32;
        let mut out = vec![0u8; g * g * 4];
        for j in 0..g {
            let wy = -e + 2.0 * e * j as f32 / span;
            for i in 0..g {
                let wx = -e + 2.0 * e * i as f32 / span;
                let w = self.splat_weights(wx, wy);
                let o = (j * g + i) * 4;
                for (k, channel) in out[o..o + 4].iter_mut().enumerate() {
                    *channel = (w[k].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        out
    }

    /// Triangulated mesh over the grid: `grid²` shared vertices (position,
    /// interpolated normal, world-XY uv normalised to 0..1, tangent +X) and
    /// `(grid−1)²·6` indices — two counter-clockwise triangles per cell as
    /// seen from +Z, the winding [`crate::render::mesh::MeshBuilder::quad`]
    /// uses. Indices are u32, so grids up to 65535² are safe.
    pub fn build_mesh(&self) -> MeshBuilder {
        let g = self.cfg.grid;
        let e = self.cfg.extent;
        let inv = 1.0 / (2.0 * e);
        let span = (g - 1) as f32;
        let mut mb = MeshBuilder::new();
        mb.vertices.reserve(g * g);
        mb.indices.reserve((g - 1) * (g - 1) * 6);
        for j in 0..g {
            let wy = -e + 2.0 * e * j as f32 / span;
            for i in 0..g {
                let wx = -e + 2.0 * e * i as f32 / span;
                let n = self.normal(wx, wy);
                mb.vertices.push(Vertex::new(
                    Vec3::new(wx, wy, self.heights[j * g + i]),
                    n,
                    [(wx + e) * inv, (wy + e) * inv],
                    Vec3::X,
                ));
            }
        }
        for j in 0..g - 1 {
            for i in 0..g - 1 {
                let a = j * g + i;
                let b = a + 1;
                let c = a + g + 1;
                let d = a + g;
                mb.indices.extend_from_slice(&[
                    a as u32, b as u32, c as u32, a as u32, c as u32, d as u32,
                ]);
            }
        }
        mb
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sample world points inside the extent, deterministic via PCG32.
    fn sample_points(cfg: &TerrainConfig, n: usize, seed: u64) -> Vec<(f32, f32)> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|_| {
                (
                    rng.range(-cfg.extent, cfg.extent),
                    rng.range(-cfg.extent, cfg.extent),
                )
            })
            .collect()
    }

    #[test]
    fn same_seed_produces_identical_terrain() {
        let cfg = TerrainConfig {
            seed: 42,
            ..Default::default()
        };
        let a = Heightfield::new(cfg.clone());
        let b = Heightfield::new(cfg);
        assert_eq!(a.heights, b.heights);
        assert_eq!(a.height(123.0, -456.0), b.height(123.0, -456.0));
        assert_eq!(a.splat_weights(7.0, 7.0), b.splat_weights(7.0, 7.0));
    }

    #[test]
    fn different_seeds_produce_different_terrain() {
        let mk = |seed: u64| {
            Heightfield::new(TerrainConfig {
                seed,
                grid: 65,
                ..Default::default()
            })
        };
        let a = mk(1);
        let b = mk(2);
        let g = a.config().grid;
        let mut acc = 0.0f64;
        let mut n = 0;
        for j in (0..g).step_by(4) {
            for i in (0..g).step_by(4) {
                acc += (a.heights[j * g + i] - b.heights[j * g + i]).abs() as f64;
                n += 1;
            }
        }
        assert!(acc / n as f64 > 0.0, "mean |Δ| should be positive");
    }

    #[test]
    fn heights_stay_within_amplitude() {
        let cfg = TerrainConfig {
            amplitude: 400.0,
            ..Default::default()
        };
        let t = Heightfield::new(cfg.clone());
        let e = cfg.extent;
        let g = cfg.grid;
        let span = (g - 1) as f32;
        for j in 0..g {
            for i in 0..g {
                let x = -e + 2.0 * e * i as f32 / span;
                let y = -e + 2.0 * e * j as f32 / span;
                let h = t.height(x, y);
                assert!(
                    (-1e-3..=cfg.amplitude + 1e-3).contains(&h),
                    "height {h} out of [0, {}] at ({i},{j})",
                    cfg.amplitude
                );
            }
        }
    }

    #[test]
    fn normals_are_unit_and_upward() {
        let t = Heightfield::new(TerrainConfig {
            seed: 3,
            ..Default::default()
        });
        let e = t.config().extent;
        let mut pts = sample_points(t.config(), 64, 9);
        // Edges, corners and out-of-extent exercise the one-sided and
        // clamp branches.
        pts.extend_from_slice(&[
            (-e, -e),
            (e, e),
            (-e, 0.0),
            (0.0, e),
            (e, -e),
            (3.0 * e, -2.0 * e),
        ]);
        for (x, y) in pts {
            let n = t.normal(x, y);
            assert!(
                (n.length() - 1.0).abs() < 1e-5,
                "normal length {}",
                n.length()
            );
            assert!(n.z > 0.0, "normal not upward: {n:?}");
        }
    }

    #[test]
    fn out_of_extent_queries_clamp_to_the_edge() {
        let t = Heightfield::new(TerrainConfig {
            seed: 5,
            ..Default::default()
        });
        let e = t.config().extent;
        assert_eq!(t.height(1e6, -1e6), t.height(e, -e));
        assert_eq!(t.height(10.0 * e, 10.0 * e), t.height(e, e));
        let n = t.normal(1e6, 1e6);
        assert!(n.z > 0.0 && (n.length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn splat_weights_sum_to_one_everywhere() {
        let t = Heightfield::new(TerrainConfig {
            seed: 11,
            ..Default::default()
        });
        for (x, y) in sample_points(t.config(), 200, 4) {
            let w = t.splat_weights(x, y);
            let sum: f32 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "sum {sum} at ({x},{y})");
            for (k, v) in w.iter().enumerate() {
                assert!((0.0..=1.0).contains(v), "weight {v} out of range at {k}");
            }
        }
    }

    /// The RGBA8 upload quantises every channel to the nearest 0..255, so
    /// each byte round-trips to its weight within 1/255.
    #[test]
    fn splat_weights_upload_matches_heightfield() {
        let t = Heightfield::new(TerrainConfig {
            seed: 13,
            grid: 33,
            extent: 256.0,
            amplitude: 300.0,
            ..Default::default()
        });
        let g = t.config().grid;
        let rgba = t.splat_rgba();
        assert_eq!(rgba.len(), g * g * 4);
        let e = t.config().extent;
        let span = (g - 1) as f32;
        // Every texel, not a sample: the whole image must round-trip.
        for j in 0..g {
            for i in 0..g {
                let x = -e + 2.0 * e * i as f32 / span;
                let y = -e + 2.0 * e * j as f32 / span;
                let w = t.splat_weights(x, y);
                let o = (j * g + i) * 4;
                for k in 0..4 {
                    let quantised = rgba[o + k] as f32 / 255.0;
                    assert!(
                        (quantised - w[k]).abs() <= 1.0 / 255.0 + 1e-6,
                        "channel {k}: {quantised} vs {} at ({i},{j})",
                        w[k]
                    );
                }
                // The channels still sum to about one after quantisation.
                let sum: f32 = (0..4).map(|k| rgba[o + k] as f32).sum();
                assert!((sum - 255.0).abs() <= 2.0, "sum {sum} at ({i},{j})");
            }
        }
    }

    #[test]
    fn flat_low_ground_is_grass() {
        let t = Heightfield::new(TerrainConfig {
            seed: 8,
            flatten: 1.0,
            ..Default::default()
        });
        for (x, y) in [(0.0, 0.0), (12.0, -8.0), (-20.0, 15.0)] {
            let w = t.splat_weights(x, y);
            assert!(t.height(x, y) < 1e-3, "plaza not flat: {}", t.height(x, y));
            assert!(w[0] > 0.8, "grass weight {} at ({x},{y})", w[0]);
        }
    }

    #[test]
    fn steep_slope_is_rock() {
        // A steep, high-amplitude config guarantees gradients past the rock
        // band; find the steepest grid point and check its rock weight.
        let cfg = TerrainConfig {
            seed: 7,
            extent: 300.0,
            grid: 129,
            amplitude: 4000.0,
            ..Default::default()
        };
        let t = Heightfield::new(cfg.clone());
        let e = cfg.extent;
        let g = cfg.grid;
        let span = (g - 1) as f32;
        let mut best = (0usize, 0usize, f32::MIN);
        for j in 0..g {
            for i in 0..g {
                let x = -e + 2.0 * e * i as f32 / span;
                let y = -e + 2.0 * e * j as f32 / span;
                let s = t.slope(x, y);
                assert!((0.0..=1.0).contains(&s));
                if s > best.2 {
                    best = (i, j, s);
                }
            }
        }
        let x = -e + 2.0 * e * best.0 as f32 / span;
        let y = -e + 2.0 * e * best.1 as f32 / span;
        let w = t.splat_weights(x, y);
        assert!(best.2 > 0.55, "steepest slope only {}", best.2);
        assert!(w[1] > 0.5, "rock weight {} at steepest point", w[1]);
    }

    #[test]
    fn high_peaks_get_snow() {
        // Ridge-heavy mix: sharp crests reach the snow band (above
        // 0.75·amplitude). Find the max-height grid point.
        let cfg = TerrainConfig {
            seed: 12,
            ridge_weight: 1.0,
            ..Default::default()
        };
        let t = Heightfield::new(cfg.clone());
        let e = cfg.extent;
        let g = cfg.grid;
        let span = (g - 1) as f32;
        let mut best = (0usize, 0usize, f32::MIN);
        for j in 0..g {
            for i in 0..g {
                let x = -e + 2.0 * e * i as f32 / span;
                let y = -e + 2.0 * e * j as f32 / span;
                let h = t.height(x, y);
                if h > best.2 {
                    best = (i, j, h);
                }
            }
        }
        let x = -e + 2.0 * e * best.0 as f32 / span;
        let y = -e + 2.0 * e * best.1 as f32 / span;
        let w = t.splat_weights(x, y);
        assert!(
            best.2 > 0.80 * cfg.amplitude,
            "highest peak only {} of {}",
            best.2,
            cfg.amplitude
        );
        assert!(w[3] > 0.3, "snow weight {} at highest peak", w[3]);
    }

    #[test]
    fn flatten_makes_a_flat_plaza() {
        let cfg = TerrainConfig {
            seed: 6,
            flatten: 1.0,
            ..Default::default()
        };
        let t = Heightfield::new(cfg.clone());
        // Stay well inside the plaza radius so no interpolation cell can
        // straddle the fade band.
        let r = PLAZA_RADIUS * cfg.extent * 0.7;
        let pts = sample_points(&cfg, 512, 17)
            .into_iter()
            .filter(|(x, y)| x * x + y * y < r * r)
            .take(64)
            .collect::<Vec<_>>();
        assert!(!pts.is_empty());
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for (x, y) in pts {
            let h = t.height(x, y);
            lo = lo.min(h);
            hi = hi.max(h);
        }
        assert!(hi - lo < 1e-3, "plaza varies: {lo}..{hi}");
        assert!(hi < 1e-3, "plaza not at 0: {hi}");
    }

    #[test]
    fn degenerate_config_degrades_not_panics() {
        let t = Heightfield::new(TerrainConfig {
            seed: 0,
            grid: 0,
            extent: 0.0,
            amplitude: 0.0,
            octaves: 0,
            ridge_weight: 2.0,
            flatten: -1.0,
        });
        let cfg = t.config();
        assert_eq!(cfg.grid, 2);
        assert!(cfg.extent > 0.0);
        assert_eq!(cfg.octaves, 1);
        assert_eq!(cfg.ridge_weight, 1.0);
        assert_eq!(cfg.flatten, 0.0);
        // Zero amplitude: no NaN anywhere, splats still normalise.
        let w = t.splat_weights(0.0, 0.0);
        let sum: f32 = w.iter().sum();
        assert!(w.iter().all(|v| v.is_finite()));
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(t.normal(0.0, 0.0).z > 0.0);
        let mb = t.build_mesh();
        assert_eq!(mb.vertex_count(), 4);
        assert_eq!(mb.index_count(), 6);
    }

    #[test]
    fn mesh_covers_the_grid() {
        let t = Heightfield::new(TerrainConfig {
            seed: 2,
            grid: 17,
            ..Default::default()
        });
        let mb = t.build_mesh();
        let g = t.config().grid;
        assert_eq!(mb.vertex_count() as usize, g * g);
        assert_eq!(mb.index_count() as usize, (g - 1) * (g - 1) * 6);
        // First vertex is the (-extent, -extent) corner at the grid height.
        let e = t.config().extent;
        let v0 = &mb.vertices[0];
        assert_eq!(v0.pos[0], -e);
        assert_eq!(v0.pos[1], -e);
        assert_eq!(v0.pos[2], t.height(-e, -e));
        assert_eq!(v0.uv, [0.0, 0.0]);
        // A second mesh at the default grid keeps the same relation.
        let big = Heightfield::new(TerrainConfig::default());
        let mb = big.build_mesh();
        assert_eq!(mb.vertex_count(), 257 * 257);
        assert_eq!(mb.index_count(), 256 * 256 * 6);
    }
}
