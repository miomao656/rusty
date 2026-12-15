//! Procedural, seamless, tileable textures generated on the CPU at startup.
//!
//! Every texture in the game is generated here — no image files, no downloads,
//! no licensing. Textures are seamless (tileable in U and V) and deterministic:
//! all randomness comes from an internal integer hash, never from the clock or
//! global state. See `docs/texture-spec.md` for the full contract.

const TAU: f32 = std::f32::consts::TAU;

/// Clamp to the 0..1 range.
fn clamp01(t: f32) -> f32 {
    t.clamp(0.0, 1.0)
}

/// Linear interpolation between `a` and `b`.
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Hermite smoothstep between edges `e0` and `e1`.
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp01((x - e0) / (e1 - e0));
    t * t * (3.0 - 2.0 * t)
}

/// Fractional part of `x`.
fn fract(x: f32) -> f32 {
    x - x.floor()
}

/// Shared internal noise primitives. Every function here is periodic
/// (tileable) and seeded per material, so all textures are deterministic.
/// Crate-visible: `crate::terrain` reuses `fbm`/`ridged` for its heightfield.
pub(crate) mod noise {
    use super::{clamp01, mix};

    /// Deterministic integer hash of a lattice point, returning a value in 0..1.
    /// Uses a PCG-style mix on `x * 747796405 ^ y * 2891336453 ^ seed`.
    pub fn hash2(x: i32, y: i32, seed: u32) -> f32 {
        let mut h = (x as u64).wrapping_mul(747796405)
            ^ (y as u64).wrapping_mul(2891336453)
            ^ (seed as u64).wrapping_mul(6364136223846793005);
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
        h ^= h >> 33;
        (h >> 40) as f32 * (1.0 / 16_777_216.0)
    }

    /// Periodic 2D value noise with smoothstep interpolation.
    /// `x` in `0..px`, `y` in `0..py`; the lattice wraps modulo `(px, py)`,
    /// so the result tiles seamlessly over one period in each axis.
    pub fn value_noise(x: f32, y: f32, px: f32, py: f32, seed: u32) -> f32 {
        let xi = x.floor();
        let yi = y.floor();
        let xf = x - xi;
        let yf = y - yi;
        let u = xf * xf * (3.0 - 2.0 * xf);
        let v = yf * yf * (3.0 - 2.0 * yf);
        let x0 = xi.rem_euclid(px) as i32;
        let y0 = yi.rem_euclid(py) as i32;
        let x1 = (x0 + 1) % px as i32;
        let y1 = (y0 + 1) % py as i32;
        let a = hash2(x0, y0, seed);
        let b = hash2(x1, y0, seed);
        let c = hash2(x0, y1, seed);
        let d = hash2(x1, y1, seed);
        mix(mix(a, b, u), mix(c, d, u), v)
    }

    /// Fractal Brownian motion built from periodic [`value_noise`].
    /// `x` in `0..px`, `y` in `0..py`; each octave doubles both frequencies,
    /// preserving tileability. Returns roughly 0..1.
    pub fn fbm(x: f32, y: f32, px: f32, py: f32, octaves: u32, seed: u32) -> f32 {
        let mut sum = 0.0;
        let mut amp = 0.5;
        let mut norm = 0.0;
        let mut fx = px;
        let mut fy = py;
        let mut sx = x;
        let mut sy = y;
        for i in 0..octaves {
            sum += amp * value_noise(sx, sy, fx, fy, seed.wrapping_add(i.wrapping_mul(101)));
            norm += amp;
            amp *= 0.5;
            fx *= 2.0;
            fy *= 2.0;
            sx *= 2.0;
            sy *= 2.0;
        }
        sum / norm
    }

    /// Ridged multifractal: `1 - |2n - 1|` per octave of periodic
    /// [`value_noise`], summed and normalised to roughly 0..1.
    /// Sharp creases where the value approaches 1 — good for cracks and strata.
    pub fn ridged(x: f32, y: f32, px: f32, py: f32, octaves: u32, seed: u32) -> f32 {
        let mut sum = 0.0;
        let mut amp = 0.5;
        let mut norm = 0.0;
        let mut fx = px;
        let mut fy = py;
        let mut sx = x;
        let mut sy = y;
        for i in 0..octaves {
            let n = value_noise(sx, sy, fx, fy, seed.wrapping_add(i.wrapping_mul(101)));
            sum += amp * (1.0 - (2.0 * n - 1.0).abs());
            norm += amp;
            amp *= 0.5;
            fx *= 2.0;
            fy *= 2.0;
            sx *= 2.0;
            sy *= 2.0;
        }
        sum / norm
    }

    /// Periodic Worley (cellular) noise: F1 distance from `(x, y)` to the
    /// nearest feature point, normalised to 0..1. `x` in `0..cells`,
    /// `y` in `0..cells`; feature points live on a lattice that wraps
    /// modulo `cells`, so the pattern tiles seamlessly.
    pub fn worley(x: f32, y: f32, cells: f32, seed: u32) -> f32 {
        let c = cells as i32;
        let cx = x.floor() as i32;
        let cy = y.floor() as i32;
        let mut best = f32::MAX;
        for oy in -1..=1 {
            for ox in -1..=1 {
                let gx = (cx + ox).rem_euclid(c);
                let gy = (cy + oy).rem_euclid(c);
                let px = gx as f32 + hash2(gx, gy, seed);
                let py = gy as f32 + hash2(gx, gy, seed.wrapping_add(7777));
                let dx = px - x;
                let dy = py - y;
                let d = (dx * dx + dy * dy).sqrt();
                if d < best {
                    best = d;
                }
            }
        }
        clamp01(best)
    }
}

/// Identifiers for every material texture the arena uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TexId {
    /// Poured concrete, form-tie holes, stains.
    ConcreteWall,
    /// Worn floor slabs with expansion joints.
    ConcreteFloor,
    /// Diamond-plate / brushed metal panels with rivets.
    MetalPlate,
    /// Corroded metal, orange-brown bloom over grey.
    Rust,
    /// Square ceramic tiles with grout lines.
    Tile,
    /// Natural rock face, strata and cracks.
    Rock,
    /// Fine rippled sand.
    Sand,
    /// Metal grate with holes (alpha carries a real mask).
    Grate,
    /// Plank wood with grain.
    Wood,
    /// Sci-fi hex/tech panel trim for ramps and platforms.
    HexPanel,
    /// Featureless pure white: flat albedo, flat normal. The base slot
    /// flat-colour material defs ([`crate::render::material::MaterialDef`])
    /// map onto — their colour rides the material tint, so this slot only
    /// has to be a neutral white multiplier. Appended last so the existing
    /// variant indices (the renderer's material slot space) stay stable.
    Flat,
}

impl TexId {
    /// Every variant, in a stable order.
    pub const ALL: &'static [TexId] = &[
        TexId::ConcreteWall,
        TexId::ConcreteFloor,
        TexId::MetalPlate,
        TexId::Rust,
        TexId::Tile,
        TexId::Rock,
        TexId::Sand,
        TexId::Grate,
        TexId::Wood,
        TexId::HexPanel,
        TexId::Flat,
    ];

    /// Short stable name, e.g. `"concrete_wall"` — used for filenames and logs.
    pub fn name(self) -> &'static str {
        match self {
            TexId::ConcreteWall => "concrete_wall",
            TexId::ConcreteFloor => "concrete_floor",
            TexId::MetalPlate => "metal_plate",
            TexId::Rust => "rust",
            TexId::Tile => "tile",
            TexId::Rock => "rock",
            TexId::Sand => "sand",
            TexId::Grate => "grate",
            TexId::Wood => "wood",
            TexId::HexPanel => "hex_panel",
            TexId::Flat => "flat",
        }
    }

    /// Tile size in world units for one repeat of this texture.
    pub fn world_tile(self) -> f32 {
        match self {
            TexId::ConcreteWall => 128.0,
            TexId::ConcreteFloor => 256.0,
            TexId::MetalPlate => 64.0,
            TexId::Rust => 96.0,
            TexId::Tile => 128.0,
            TexId::Rock => 256.0,
            TexId::Sand => 192.0,
            TexId::Grate => 64.0,
            TexId::Wood => 128.0,
            TexId::HexPanel => 96.0,
            // Unused for colour (the texture is constant) but kept positive
            // and in family with the other ids.
            TexId::Flat => 128.0,
        }
    }
}

/// One generated texture: RGBA8, `width * height * 4` bytes, row-major,
/// top row first.
#[derive(Clone, Debug)]
pub struct TextureData {
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// RGBA8 bytes, row-major, top row first, `width * height * 4` long.
    pub rgba: Vec<u8>,
    /// True when the alpha channel carries a real mask (only `Grate`).
    pub has_alpha: bool,
    /// True when the texels are sRGB-encoded. Every source the engine makes
    /// or imports is sRGB today — `Gpu::upload_texture` samples uploads as
    /// `Rgba8UnormSrgb`, and a PNG is sRGB by specification — and the flag
    /// records the source colour space so a linear upload path can tell them
    /// apart.
    pub srgb: bool,
}

impl TextureData {
    /// RGBA of the texel at `(x, y)`; out-of-range coordinates wrap around
    /// (the texture is tileable).
    pub fn get(&self, x: u32, y: u32) -> [u8; 4] {
        let x = x % self.width;
        let y = y % self.height;
        let i = ((y * self.width + x) as usize) * 4;
        [
            self.rgba[i],
            self.rgba[i + 1],
            self.rgba[i + 2],
            self.rgba[i + 3],
        ]
    }

    /// Average colour in 0..255 per channel, used for particle/decant tints
    /// and minimap colours.
    pub fn average(&self) -> [f32; 3] {
        let n = (self.width * self.height) as f32;
        let mut sum = [0f32; 3];
        for px in self.rgba.chunks(4) {
            sum[0] += px[0] as f32;
            sum[1] += px[1] as f32;
            sum[2] += px[2] as f32;
        }
        [sum[0] / n, sum[1] / n, sum[2] / n]
    }

    /// Roughness per texel packed from the luminance of the albedo, 0..1.
    /// Darker, more porous areas are rougher.
    pub fn roughness(&self, x: u32, y: u32) -> f32 {
        let [r, g, b, _] = self.get(x, y);
        let lum = (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) / 255.0;
        1.0 - lum.clamp(0.0, 1.0)
    }
}

/// Intermediate per-material result: RGBA8 bytes plus a height field in 0..1
/// used to derive the tangent-space normal map.
struct Material {
    rgba: Vec<u8>,
    height: Vec<f32>,
    has_alpha: bool,
}

/// Shade one texel of material `id` at normalized coordinates `u, v` in 0..1.
/// Returns `(rgba in 0..255, height in 0..1)`. Every branch is periodic in
/// `u` and `v` with period 1, so the result tiles seamlessly.
fn shade(id: TexId, u: f32, v: f32) -> ([f32; 4], f32) {
    match id {
        TexId::ConcreteWall => {
            // Poured concrete: mottled grey, large damp stains, form-tie holes.
            let n = noise::fbm(u * 8.0, v * 8.0, 8.0, 8.0, 4, 11);
            let fine = noise::value_noise(u * 64.0, v * 64.0, 64.0, 64.0, 12);
            let stain = noise::fbm(u * 3.0, v * 3.0, 3.0, 3.0, 3, 18);
            let mut g = 90.0 + n * 50.0;
            g -= smoothstep(0.55, 0.8, stain) * 25.0;
            g += (fine - 0.5) * 10.0;
            // Form-tie holes on a 2x2 grid.
            let hu = fract(u * 2.0 + 0.25) - 0.5;
            let hv = fract(v * 2.0 + 0.25) - 0.5;
            let hd = (hu * hu + hv * hv).sqrt();
            let mut h = 0.5 + (n - 0.5) * 0.5 + (fine - 0.5) * 0.15;
            if hd < 0.055 {
                let t = smoothstep(0.055, 0.03, hd);
                g *= 1.0 - 0.45 * t;
                h -= 0.35 * t;
            } else if hd < 0.08 {
                h += 0.05; // raised rim around the hole
            }
            let gg = g.clamp(90.0, 140.0);
            ([gg, gg, gg * 0.98, 255.0], h)
        }
        TexId::ConcreteFloor => {
            // Worn floor slabs with expansion joints and hairline cracks.
            let n = noise::fbm(u * 6.0, v * 6.0, 6.0, 6.0, 4, 23);
            let wear = noise::fbm(u * 2.0, v * 2.0, 2.0, 2.0, 3, 29);
            let cracks = noise::ridged(u * 5.0, v * 5.0, 5.0, 5.0, 3, 31);
            let mut g = 95.0 + n * 45.0;
            g -= smoothstep(0.5, 0.75, wear) * 20.0;
            // Expansion joints: 2x2 slabs, grooves along cell borders.
            let ju = fract(u * 2.0);
            let jv = fract(v * 2.0);
            let jd = ju.min(1.0 - ju).min(jv.min(1.0 - jv));
            let joint = smoothstep(0.06, 0.02, jd);
            g *= 1.0 - 0.35 * joint;
            let crack = smoothstep(0.82, 0.92, cracks);
            g *= 1.0 - 0.3 * crack;
            let gg = g.clamp(80.0, 140.0);
            let mut h = 0.55 + (n - 0.5) * 0.3 + (wear - 0.5) * 0.15;
            h -= joint * 0.4;
            h -= crack * 0.25;
            ([gg, gg, gg * 0.99, 255.0], h)
        }
        TexId::MetalPlate => {
            // Diamond-plate / brushed metal panels with rivets.
            let brushed = noise::fbm(u * 96.0, v * 8.0, 96.0, 8.0, 3, 37);
            let base = 120.0 + brushed * 40.0;
            // Diamond lugs: squares in rotated space become diamonds in UV.
            let du = fract(u * 8.0 + v * 8.0) - 0.5;
            let dv = fract(u * 8.0 - v * 8.0) - 0.5;
            let lug = smoothstep(0.42, 0.18, du.abs().max(dv.abs()));
            let shade_f = 0.85 + lug * 0.25;
            // Rivets on a 4x4 grid at cell corners.
            let ru = fract(u * 4.0) - 0.5;
            let rv = fract(v * 4.0) - 0.5;
            let rd = (ru * ru + rv * rv).sqrt();
            let rivet = smoothstep(0.09, 0.05, rd);
            let ring = smoothstep(0.09, 0.12, rd) * smoothstep(0.16, 0.12, rd);
            let f = shade_f * (1.0 + rivet * 0.15 - ring * 0.25);
            let r = (base * 0.95 * f).clamp(110.0, 180.0);
            let g = (base * 0.98 * f).clamp(110.0, 180.0);
            let b = (base * 1.10 * f).clamp(110.0, 180.0); // blue-grey tint
            let mut h = 0.4 + lug * 0.35 + rivet * 0.25 - ring * 0.1;
            h += (brushed - 0.5) * 0.05;
            ([r, g, b, 255.0], h)
        }
        TexId::Rust => {
            // Corroded metal: orange-brown bloom over grey, with pitting.
            let grain = noise::fbm(u * 24.0, v * 24.0, 24.0, 24.0, 4, 53);
            let patch = noise::fbm(u * 5.0, v * 5.0, 5.0, 5.0, 4, 59);
            let pit = noise::worley(u * 6.0, v * 6.0, 6.0, 61);
            let rust = smoothstep(0.48, 0.62, patch + (grain - 0.5) * 0.15);
            let pit_d = smoothstep(0.25, 0.05, pit); // 1 at pit centres
            let mr = 100.0 + grain * 30.0; // grey metal base
            let rr = 120.0 + grain * 70.0; // rust red 120..190
            let rg = 60.0 + grain * 50.0; // rust green 60..110
            let rb = 30.0 + grain * 40.0; // rust blue 30..70
            let pit_f = 1.0 - pit_d * 0.35;
            let r = mix(mr, rr, rust) * pit_f;
            let g = mix(mr, rg, rust) * pit_f;
            let b = mix(mr * 1.08, rb, rust) * pit_f;
            let h = 0.45 + rust * 0.3 - pit_d * 0.3 + (grain - 0.5) * 0.1;
            (
                [
                    r.clamp(0.0, 255.0),
                    g.clamp(0.0, 255.0),
                    b.clamp(0.0, 255.0),
                    255.0,
                ],
                h,
            )
        }
        TexId::Tile => {
            // Square ceramic tiles with recessed dark grout.
            let tu = u * 4.0;
            let tv = v * 4.0;
            let iu = tu.floor();
            let iv = tv.floor();
            let fu = tu - iu;
            let fv = tv - iv;
            let gd = fu.min(1.0 - fu).min(fv.min(1.0 - fv));
            let grout = smoothstep(0.07, 0.03, gd);
            let tint = noise::hash2(iu as i32, iv as i32, 71);
            let n = noise::fbm(u * 16.0, v * 16.0, 16.0, 16.0, 3, 73);
            let tile = (200.0 + n * 35.0 + (tint - 0.5) * 10.0).clamp(195.0, 240.0);
            let gr = 95.0 + n * 15.0; // dark grout
            let r = mix(tile, gr, grout);
            let g = mix(tile, gr * 0.98, grout);
            let b = mix(tile * 0.99, gr * 0.95, grout);
            let h = mix(0.65 + (n - 0.5) * 0.08, 0.2, grout);
            ([r, g, b, 255.0], h)
        }
        TexId::Rock => {
            // Natural rock face: warped strata bands and ridged cracks.
            let warp = noise::fbm(u * 3.0, v * 3.0, 3.0, 3.0, 3, 89);
            let strata = v * 8.0 + warp * 1.5;
            let band = 0.5 + 0.5 * (strata * TAU).sin();
            let n = noise::fbm(u * 8.0, v * 8.0, 8.0, 8.0, 4, 90);
            let cracks = noise::ridged(u * 4.0, v * 4.0, 4.0, 4.0, 3, 92);
            let mut g = 70.0 + band * 25.0 + n * 25.0;
            let crack = smoothstep(0.78, 0.9, cracks);
            g *= 1.0 - crack * 0.4;
            let gg = g.clamp(60.0, 125.0);
            let r = (gg * 1.05).clamp(60.0, 130.0); // grey-brown
            let b = (gg * 0.9).clamp(50.0, 120.0);
            let h = 0.5 + (band - 0.5) * 0.3 + (n - 0.5) * 0.3 - crack * 0.3;
            ([r, gg, b, 255.0], h)
        }
        TexId::Sand => {
            // Fine rippled sand with a warm tint.
            let warp = noise::fbm(u * 4.0, v * 4.0, 4.0, 4.0, 3, 101);
            let ripple = 0.5 + 0.5 * ((u * 16.0 + warp * 2.0) * TAU).sin();
            let grain = noise::value_noise(u * 96.0, v * 96.0, 96.0, 96.0, 102);
            let base = 190.0 + grain * 20.0 + ripple * 15.0; // 190..225
            let r = base;
            let g = base * 0.93;
            let b = base * 0.74;
            let h = 0.5 + (ripple - 0.5) * 0.35 + (grain - 0.5) * 0.08;
            ([r, g, b, 255.0], h)
        }
        TexId::Grate => {
            // Metal grate: near-black holes with bright metal edges.
            let cu = fract(u * 6.0) - 0.5;
            let cv = fract(v * 6.0) - 0.5;
            let d = cu.abs().max(cv.abs());
            let hole = smoothstep(0.30, 0.26, d); // 1 inside the hole
            let brushed = noise::fbm(u * 48.0, v * 4.0, 48.0, 4.0, 4, 113);
            let metal = 110.0 + brushed * 45.0;
            let edge = smoothstep(0.26, 0.34, d) * smoothstep(0.46, 0.36, d);
            let bright = 1.0 + edge * 0.35;
            let dark = 1.0 - hole * 0.85; // holes read near-black
            let r = (metal * 0.98 * bright * dark).clamp(0.0, 255.0);
            let g = (metal * bright * dark).clamp(0.0, 255.0);
            let b = (metal * 1.06 * bright * dark).clamp(0.0, 255.0);
            let alpha = (1.0 - hole) * 255.0;
            let h = mix(0.75 + edge * 0.15, 0.0, hole);
            ([r, g, b, alpha], h)
        }
        TexId::Wood => {
            // Plank wood: four horizontal planks with stretched grain.
            let rowf = v * 4.0;
            let row = rowf.floor() as i32;
            let pv = rowf - rowf.floor();
            let row_seed = 131u32.wrapping_add(row.unsigned_abs().wrapping_mul(17));
            let grain = noise::fbm(
                u * 4.0 + row as f32 * 0.37,
                pv * 24.0,
                4.0,
                24.0,
                3,
                row_seed,
            );
            let pv_edge = pv.min(1.0 - pv);
            let seam = smoothstep(0.06, 0.02, pv_edge);
            let tint = noise::hash2(row, 5, 131) - 0.5;
            let mut base = 110.0 + grain * 60.0 + tint * 15.0; // 110..170
            base *= 1.0 - seam * 0.45;
            let base = base.clamp(95.0, 180.0);
            let r = base;
            let g = base * 0.72; // warm brown
            let b = base * 0.5;
            let h = 0.55 + (grain - 0.5) * 0.25 - seam * 0.3;
            ([r, g, b, 255.0], h)
        }
        TexId::HexPanel => {
            // Sci-fi hex/tech panels: dark grey fill, cyan trim on hex edges.
            // Hex lattice: 6 columns x 6 rows (even count so the odd-column
            // row offset repeats seamlessly across the U and V borders).
            // The +0.5 shift puts a hex centre on the U seam so the trim
            // band does not phase-jump across the wraparound.
            let hx = u * 6.0 + 0.5;
            let hy = v * 6.0;
            let col = hx.floor();
            let row = hy.floor();
            let dx = hx - (col + 0.5);
            let dy = hy - (row + 0.5 + ((col as i32) & 1) as f32 * 0.5);
            let hd = dx.abs().max(dx.abs() * 0.5 + dy.abs() * 0.8660254);
            let trim = smoothstep(0.05, 0.02, (hd - 0.46).abs());
            let bevel = smoothstep(0.46, 0.30, hd);
            let n = noise::fbm(u * 12.0, v * 12.0, 12.0, 12.0, 3, 149);
            let panel = 60.0 + n * 30.0; // dark grey 60..90
            let mut r = panel * 0.95;
            let mut g = panel;
            let mut b = panel * 1.05;
            r = mix(r, 70.0, trim); // bright saturated cyan trim
            g = mix(g, 225.0, trim);
            b = mix(b, 235.0, trim);
            let h = (0.45 + bevel * 0.3 - trim * 0.15 + (n - 0.5) * 0.05).clamp(0.0, 1.0);
            ([r, g, b, 255.0], h)
        }
        TexId::Flat => {
            // Pure white albedo at a constant height: the derived normal is
            // the flat (0, 0, 1) normal everywhere, and every texel is
            // opaque white, so a flat-colour material's tint is the whole
            // colour story.
            ([255.0, 255.0, 255.0, 255.0], 0.5)
        }
    }
}

/// Generate material `id` at `size` x `size`: RGBA8 bytes plus height field.
fn material(id: TexId, size: u32) -> Material {
    let n = (size * size) as usize;
    let mut rgba = vec![0u8; n * 4];
    let mut height = vec![0f32; n];
    let s = size as f32;
    for y in 0..size {
        for x in 0..size {
            let (c, h) = shade(id, x as f32 / s, y as f32 / s);
            let i = (y * size + x) as usize;
            for k in 0..4 {
                rgba[i * 4 + k] = c[k].clamp(0.0, 255.0) as u8;
            }
            height[i] = h;
        }
    }
    Material {
        rgba,
        height,
        has_alpha: id == TexId::Grate,
    }
}

/// Derive a tangent-space normal map from a height field by central
/// differences with wraparound. R = x, G = y, B = z with z pointing +Z
/// (towards the viewer), encoded 0..255.
fn normal_from_height(height: &[f32], size: u32) -> TextureData {
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let strength = 2.5;
    for y in 0..size {
        for x in 0..size {
            let xl = (x + size - 1) % size;
            let xr = (x + 1) % size;
            let yu = (y + size - 1) % size;
            let yd = (y + 1) % size;
            let dx =
                (height[(y * size + xr) as usize] - height[(y * size + xl) as usize]) * strength;
            let dy =
                (height[(yd * size + x) as usize] - height[(yu * size + x) as usize]) * strength;
            let inv = 1.0 / (dx * dx + dy * dy + 1.0).sqrt();
            let nx = -dx * inv;
            let ny = -dy * inv;
            let nz = inv; // always positive: z points towards the viewer
            let i = ((y * size + x) as usize) * 4;
            rgba[i] = ((nx * 0.5 + 0.5) * 255.0) as u8;
            rgba[i + 1] = ((ny * 0.5 + 0.5) * 255.0) as u8;
            rgba[i + 2] = ((nz * 0.5 + 0.5) * 255.0) as u8;
            rgba[i + 3] = 255;
        }
    }
    TextureData {
        width: size,
        height: size,
        rgba,
        has_alpha: false,
        srgb: true,
    }
}

/// Generate the albedo texture for `id` at `size` x `size`
/// (`size` must be 64, 128 or 256).
pub fn albedo(id: TexId, size: u32) -> TextureData {
    assert!(
        matches!(size, 64 | 128 | 256),
        "texture size must be 64, 128 or 256"
    );
    let m = material(id, size);
    TextureData {
        width: size,
        height: size,
        rgba: m.rgba,
        has_alpha: m.has_alpha,
        srgb: true,
    }
}

/// Generate a tangent-space normal map derived from the albedo's height
/// field. R = x, G = y, B = z, with z pointing +Z (towards the viewer).
/// Encoded 0..255.
pub fn normal(id: TexId, size: u32) -> TextureData {
    assert!(
        matches!(size, 64 | 128 | 256),
        "texture size must be 64, 128 or 256"
    );
    let m = material(id, size);
    normal_from_height(&m.height, size)
}

/// A 1D-ish noise texture used by the sky and fog shaders (RGBA8, tileable).
pub fn noise(size: u32) -> TextureData {
    assert!(
        matches!(size, 64 | 128 | 256),
        "texture size must be 64, 128 or 256"
    );
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let s = size as f32;
    for y in 0..size {
        for x in 0..size {
            let u = x as f32 / s;
            let v = y as f32 / s;
            let r = noise::fbm(u * 8.0, v * 8.0, 8.0, 8.0, 4, 5001);
            let g = noise::fbm(u * 8.0, v * 8.0, 8.0, 8.0, 4, 6001);
            let b = noise::fbm(u * 16.0, v * 16.0, 16.0, 16.0, 3, 7001);
            let a = noise::value_noise(u * 32.0, v * 32.0, 32.0, 32.0, 8001);
            let i = ((y * size + x) as usize) * 4;
            rgba[i] = (r * 255.0) as u8;
            rgba[i + 1] = (g * 255.0) as u8;
            rgba[i + 2] = (b * 255.0) as u8;
            rgba[i + 3] = (a * 255.0) as u8;
        }
    }
    TextureData {
        width: size,
        height: size,
        rgba,
        has_alpha: false,
        srgb: true,
    }
}

/// The placeholder handed out for a texture whose pixels are not ready yet
/// (an async prefetch still pending or failed — see
/// `AssetServer::load_file_texture_async`): a 4x4 magenta/black checker,
/// deliberately unmistakable so a missing texture never masquerades as art.
pub fn placeholder() -> TextureData {
    let mut rgba = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4u32 {
        for x in 0..4u32 {
            if (x + y) % 2 == 0 {
                rgba.extend_from_slice(&[255, 0, 255, 255]);
            } else {
                rgba.extend_from_slice(&[0, 0, 0, 255]);
            }
        }
    }
    TextureData {
        width: 4,
        height: 4,
        rgba,
        has_alpha: false,
        srgb: true,
    }
}

/// Generate every albedo+normal pair for every [`TexId`] at the given size.
pub fn generate_all(size: u32) -> Vec<(TexId, TextureData, TextureData)> {
    TexId::ALL
        .iter()
        .map(|&id| (id, albedo(id, size), normal(id, size)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Perceptual luminance of an RGBA8 texel.
    fn lum(px: [u8; 4]) -> f32 {
        0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32
    }

    /// Mean absolute luminance difference between column `a` and column `b`.
    fn col_diff(t: &TextureData, a: u32, b: u32) -> f32 {
        let mut sum = 0.0;
        for y in 0..t.height {
            sum += (lum(t.get(a, y)) - lum(t.get(b, y))).abs();
        }
        sum / t.height as f32
    }

    /// Mean absolute luminance difference between row `a` and row `b`.
    fn row_diff(t: &TextureData, a: u32, b: u32) -> f32 {
        let mut sum = 0.0;
        for x in 0..t.width {
            sum += (lum(t.get(x, a)) - lum(t.get(x, b))).abs();
        }
        sum / t.width as f32
    }

    /// 1. Determinism: `albedo(id, 256)` twice produces identical bytes,
    ///    for every `TexId` (normals too).
    #[test]
    fn deterministic() {
        for &id in TexId::ALL {
            let a = albedo(id, 256);
            let b = albedo(id, 256);
            assert_eq!(a.rgba, b.rgba, "{} albedo not deterministic", id.name());
            let na = normal(id, 256);
            let nb = normal(id, 256);
            assert_eq!(na.rgba, nb.rgba, "{} normal not deterministic", id.name());
        }
    }

    /// 2. Dimensions and length: `rgba.len() == width * height * 4` for
    ///    every id and every supported size.
    #[test]
    fn dimensions_and_length() {
        for &id in TexId::ALL {
            for &size in &[64u32, 128, 256] {
                let t = albedo(id, size);
                assert_eq!(t.width, size);
                assert_eq!(t.height, size);
                assert_eq!(t.rgba.len(), (t.width * t.height * 4) as usize);
                let n = normal(id, size);
                assert_eq!(n.rgba.len(), (n.width * n.height * 4) as usize);
            }
        }
        let nz = noise(256);
        assert_eq!(nz.rgba.len(), (256 * 256 * 4) as usize);
    }

    /// 3. Seamlessness: wraparound continuity — the mean luminance
    ///    difference between column 0 and column size-1 (and likewise rows)
    ///    is below 24 for every material.
    #[test]
    fn seamlessness() {
        for &id in TexId::ALL {
            let t = albedo(id, 128);
            let cd = col_diff(&t, 0, 127);
            let rd = row_diff(&t, 0, 127);
            assert!(cd < 24.0, "{} column seam: {cd}", id.name());
            assert!(rd < 24.0, "{} row seam: {rd}", id.name());
        }
    }

    /// 4. Normal maps: every texel has `b >= 100`; the mean of
    ///    `|r-128| + |g-128|` is > 4 for every id except `Sand` and `Flat`
    ///    (> 1 — both are near-flat by construction).
    #[test]
    fn normal_maps() {
        for &id in TexId::ALL {
            let n = normal(id, 256);
            let mut sum = 0.0f64;
            for i in (0..n.rgba.len()).step_by(4) {
                assert!(n.rgba[i + 2] >= 100, "{} normal b too low", id.name());
                sum += (n.rgba[i] as i64 - 128).unsigned_abs() as f64;
                sum += (n.rgba[i + 1] as i64 - 128).unsigned_abs() as f64;
            }
            let mean = sum / (n.rgba.len() / 4) as f64;
            // `Sand` ripples only faintly; `Flat`'s height is constant, so
            // its derived normal is the flat normal (127, 127, 255 after the
            // 0..255 quantisation) and the deviation is ~2 by construction.
            let min = if matches!(id, TexId::Sand | TexId::Flat) {
                1.0
            } else {
                4.0
            };
            assert!(mean > min, "{} normal map too flat: {mean}", id.name());
        }
    }

    /// 5. `average()` of `ConcreteWall` is grey-ish: channel spread < 40.
    #[test]
    fn concrete_average_is_grey() {
        let avg = albedo(TexId::ConcreteWall, 256).average();
        let spread = avg.iter().fold(f32::MIN, |m, &c| m.max(c))
            - avg.iter().fold(f32::MAX, |m, &c| m.min(c));
        assert!(spread < 40.0, "concrete average spread {spread}: {avg:?}");
    }

    /// 6. `Grate` has both fully transparent and fully opaque texels;
    ///    every other id has alpha == 255 everywhere and `has_alpha == false`.
    #[test]
    fn grate_alpha_mask() {
        let g = albedo(TexId::Grate, 256);
        assert!(g.has_alpha);
        let mut transparent = 0;
        let mut opaque = 0;
        for px in g.rgba.chunks(4) {
            if px[3] == 0 {
                transparent += 1;
            } else if px[3] == 255 {
                opaque += 1;
            }
        }
        assert!(transparent > 0, "grate has no fully transparent texels");
        assert!(opaque > 0, "grate has no fully opaque texels");
        for &id in TexId::ALL {
            if id == TexId::Grate {
                continue;
            }
            let t = albedo(id, 128);
            assert!(!t.has_alpha, "{} should not have alpha", id.name());
            assert!(
                t.rgba.chunks(4).all(|px| px[3] == 255),
                "{} has non-opaque texels",
                id.name()
            );
        }
    }

    /// 7. `TexId::ALL` contains exactly 11 entries (the ten noise-derived
    ///    materials plus `Flat`, appended last) and `name()` values are
    ///    unique.
    #[test]
    fn tex_id_list() {
        assert_eq!(TexId::ALL.len(), 11);
        assert_eq!(TexId::ALL.last(), Some(&TexId::Flat));
        let mut names: Vec<&str> = TexId::ALL.iter().map(|id| id.name()).collect();
        let before = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), before, "duplicate TexId::name() values");
    }

    /// 8. `world_tile()` is > 0 for every id.
    #[test]
    fn world_tiles_positive() {
        for &id in TexId::ALL {
            assert!(
                id.world_tile() > 0.0,
                "{} world_tile not positive",
                id.name()
            );
        }
    }
}
