//! Procedural, seamless, tileable textures generated on the CPU at startup.
//!
//! This is the spine version of the module: it defines the exact public contract
//! the renderer and the world use, with a compact implementation. The texture
//! lane replaces the body with the full material set (fbm/ridged/worley, derived
//! normal maps, seam tests) while keeping this API identical.

/// Identifiers for every material texture the arena uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TexId {
    ConcreteWall,
    ConcreteFloor,
    MetalPlate,
    Rust,
    Tile,
    Rock,
    Sand,
    Grate,
    Wood,
    HexPanel,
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
    ];

    /// Short stable name, used for filenames and logs.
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
        }
    }

    /// World units per repeat of this texture.
    pub fn world_tile(self) -> f32 {
        match self {
            TexId::ConcreteWall => 128.0,
            TexId::ConcreteFloor => 160.0,
            TexId::MetalPlate => 96.0,
            TexId::Rust => 112.0,
            TexId::Tile => 64.0,
            TexId::Rock => 192.0,
            TexId::Sand => 144.0,
            TexId::Grate => 64.0,
            TexId::Wood => 96.0,
            TexId::HexPanel => 80.0,
        }
    }

    /// Base tint used for particles, decals and the minimap.
    pub fn tint(self) -> [f32; 3] {
        match self {
            TexId::ConcreteWall => [0.46, 0.46, 0.45],
            TexId::ConcreteFloor => [0.38, 0.38, 0.37],
            TexId::MetalPlate => [0.55, 0.57, 0.60],
            TexId::Rust => [0.55, 0.30, 0.16],
            TexId::Tile => [0.80, 0.80, 0.78],
            TexId::Rock => [0.36, 0.33, 0.30],
            TexId::Sand => [0.78, 0.70, 0.52],
            TexId::Grate => [0.30, 0.31, 0.33],
            TexId::Wood => [0.52, 0.36, 0.22],
            TexId::HexPanel => [0.24, 0.27, 0.32],
        }
    }
}

/// One generated texture: RGBA8, `width * height * 4` bytes, row-major.
#[derive(Clone, Debug)]
pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// True when the alpha channel carries a real mask (only `Grate`).
    pub has_alpha: bool,
}

impl TextureData {
    pub fn get(&self, x: u32, y: u32) -> [u8; 4] {
        let x = x % self.width;
        let y = y % self.height;
        let i = ((y * self.width + x) * 4) as usize;
        [
            self.rgba[i],
            self.rgba[i + 1],
            self.rgba[i + 2],
            self.rgba[i + 3],
        ]
    }

    pub fn set(&mut self, x: u32, y: u32, c: [u8; 4]) {
        let i = ((y * self.width + x) * 4) as usize;
        self.rgba[i..i + 4].copy_from_slice(&c);
    }

    /// Average colour, used for particle tints and minimap colours.
    pub fn average(&self) -> [f32; 3] {
        let mut sum = [0.0f32; 3];
        let n = (self.width * self.height).max(1) as f32;
        for p in self.rgba.chunks(4) {
            sum[0] += p[0] as f32;
            sum[1] += p[1] as f32;
            sum[2] += p[2] as f32;
        }
        [sum[0] / n / 255.0, sum[1] / n / 255.0, sum[2] / n / 255.0]
    }

    /// Roughness per texel, derived from albedo luminance: dark and porous is rough.
    pub fn roughness(&self, x: u32, y: u32) -> f32 {
        let [r, g, b, _] = self.get(x, y);
        let lum = (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) / 255.0;
        (1.0 - lum * 0.6).clamp(0.05, 1.0)
    }
}

/// Deterministic integer hash for a 2D coordinate and seed.
fn hash2(x: i32, y: i32, seed: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(747796405) ^ (y as u32).wrapping_mul(2891336453);
    h ^= seed.wrapping_mul(668265263);
    h = h.wrapping_mul(277803737);
    h ^ (h >> 15)
}

fn hash_f(x: i32, y: i32, seed: u32) -> f32 {
    (hash2(x, y, seed) >> 8) as f32 / 16_777_216.0
}

/// Tileable value noise on a `period` x `period` lattice.
fn value_noise(x: f32, y: f32, period: f32, seed: u32) -> f32 {
    let xi = x.floor();
    let yi = y.floor();
    let xf = x - xi;
    let yf = y - yi;
    let u = xf * xf * (3.0 - 2.0 * xf);
    let v = yf * yf * (3.0 - 2.0 * yf);
    let w = |a: f32, b: f32| {
        let px = a.rem_euclid(period) as i32;
        let py = b.rem_euclid(period) as i32;
        hash_f(px, py, seed)
    };
    let a = w(xi, yi);
    let b = w(xi + 1.0, yi);
    let c = w(xi, yi + 1.0);
    let d = w(xi + 1.0, yi + 1.0);
    let top = a + (b - a) * u;
    let bot = c + (d - c) * u;
    top + (bot - top) * v
}

/// Tileable fractal noise.
fn fbm(x: f32, y: f32, period: f32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut p = period;
    let mut fx = x;
    let mut fy = y;
    for _ in 0..octaves {
        sum += value_noise(fx, fy, p, seed) * amp;
        norm += amp;
        amp *= 0.5;
        p *= 2.0;
        fx *= 2.0;
        fy *= 2.0;
    }
    sum / norm.max(1e-6)
}

/// Generate the albedo texture for `id`.
pub fn albedo(id: TexId, size: u32) -> TextureData {
    let size = size.clamp(64, 256);
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let seed = match id {
        TexId::ConcreteWall => 1,
        TexId::ConcreteFloor => 2,
        TexId::MetalPlate => 3,
        TexId::Rust => 4,
        TexId::Tile => 5,
        TexId::Rock => 6,
        TexId::Sand => 7,
        TexId::Grate => 8,
        TexId::Wood => 9,
        TexId::HexPanel => 10,
    };
    let tint = id.tint();
    let base = fbm(size as f32, size as f32, 8.0, 4, seed);
    for y in 0..size {
        for x in 0..size {
            let fx = x as f32 / size as f32 * 8.0;
            let fy = y as f32 / size as f32 * 8.0;
            let mut n = fbm(fx, fy, 8.0, 4, seed);
            let mut r = tint[0];
            let mut g = tint[1];
            let mut b = tint[2];
            let mut alpha = 255u8;

            match id {
                TexId::ConcreteWall | TexId::ConcreteFloor => {
                    let stain = fbm(fx * 0.5, fy * 0.5, 4.0, 3, seed + 77);
                    let k = 0.75 + n * 0.5 - stain * 0.25;
                    r *= k;
                    g *= k;
                    b *= k;
                    if id == TexId::ConcreteFloor {
                        // Expansion joints every half tile.
                        let jx = (x as f32 / size as f32 * 2.0).fract();
                        let jy = (y as f32 / size as f32 * 2.0).fract();
                        if jx < 0.012 || jy < 0.012 {
                            r *= 0.55;
                            g *= 0.55;
                            b *= 0.55;
                        }
                    }
                }
                TexId::MetalPlate => {
                    let brush = value_noise(fx * 8.0, fy * 0.5, 64.0, seed + 3);
                    let k = 0.8 + n * 0.3 + brush * 0.15;
                    r *= k;
                    g *= k;
                    b *= k * 1.05;
                    // Rivets on a grid.
                    let cx = ((x as f32 / size as f32 * 4.0).fract() - 0.5).abs();
                    let cy = ((y as f32 / size as f32 * 4.0).fract() - 0.5).abs();
                    if cx * cx + cy * cy < 0.0025 {
                        r *= 1.3;
                        g *= 1.3;
                        b *= 1.3;
                    }
                }
                TexId::Rust => {
                    let bloom = fbm(fx * 1.5, fy * 1.5, 12.0, 4, seed + 11);
                    let k = 0.6 + n * 0.5;
                    r = r * k + bloom * 0.25;
                    g = g * k + bloom * 0.08;
                    b = b * k;
                }
                TexId::Tile => {
                    let tx = (x as f32 / size as f32 * 4.0).fract();
                    let ty = (y as f32 / size as f32 * 4.0).fract();
                    let grout = tx < 0.03 || ty < 0.03;
                    let k = 0.9 + n * 0.2;
                    if grout {
                        r *= 0.45;
                        g *= 0.45;
                        b *= 0.45;
                    } else {
                        r *= k;
                        g *= k;
                        b *= k;
                    }
                }
                TexId::Rock => {
                    let strata = value_noise(fx * 0.7, fy * 3.0, 24.0, seed + 5);
                    let k = 0.6 + n * 0.5 + strata * 0.25;
                    r *= k;
                    g *= k;
                    b *= k;
                }
                TexId::Sand => {
                    let ripple = value_noise(fx * 2.0, fy * 6.0, 48.0, seed + 9);
                    let k = 0.85 + n * 0.2 + ripple * 0.12;
                    r *= k;
                    g *= k;
                    b *= k;
                }
                TexId::Grate => {
                    let cx = (x as f32 / size as f32 * 4.0).fract() - 0.5;
                    let cy = (y as f32 / size as f32 * 4.0).fract() - 0.5;
                    let d = (cx * cx + cy * cy).sqrt();
                    if d < 0.3 {
                        alpha = 0;
                        r = 0.0;
                        g = 0.0;
                        b = 0.0;
                    } else {
                        let k = 0.8 + n * 0.4;
                        r *= k * 1.4;
                        g *= k * 1.4;
                        b *= k * 1.5;
                    }
                }
                TexId::Wood => {
                    let grain = value_noise(fx * 1.0, fy * 12.0, 96.0, seed + 13);
                    let k = 0.7 + n * 0.3 + grain * 0.3;
                    r *= k;
                    g *= k;
                    b *= k;
                }
                TexId::HexPanel => {
                    let hx = (x as f32 / size as f32 * 4.0).fract() - 0.5;
                    let hy = (y as f32 / size as f32 * 4.0).fract() - 0.5;
                    let edge = (hx.abs() + hy.abs()).max(hx.abs() * 0.5 + hy.abs());
                    let k = 0.7 + n * 0.4;
                    r *= k;
                    g *= k;
                    b *= k;
                    if edge > 0.44 {
                        r = 0.25;
                        g = 0.85;
                        b = 1.0;
                    }
                }
                _ => {}
            }

            let _ = base;
            let i = ((y * size + x) * 4) as usize;
            rgba[i] = (r * 255.0).clamp(0.0, 255.0) as u8;
            rgba[i + 1] = (g * 255.0).clamp(0.0, 255.0) as u8;
            rgba[i + 2] = (b * 255.0).clamp(0.0, 255.0) as u8;
            rgba[i + 3] = alpha;
        }
    }

    TextureData {
        width: size,
        height: size,
        rgba,
        has_alpha: id == TexId::Grate,
    }
}

/// Generate a tangent-space normal map from the albedo's luminance height field.
pub fn normal(id: TexId, size: u32) -> TextureData {
    let alb = albedo(id, size);
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let h = |x: u32, y: u32| -> f32 {
        let [r, g, b, _] = alb.get(x, y);
        (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) / 255.0
    };
    let strength = 2.0f32;
    for y in 0..size {
        for x in 0..size {
            let xl = (x + size - 1) % size;
            let xr = (x + 1) % size;
            let yd = (y + size - 1) % size;
            let yu = (y + 1) % size;
            let dx = (h(xr, y) - h(xl, y)) * strength;
            let dy = (h(x, yu) - h(x, yd)) * strength;
            let n = Vec3Like::new(-dx, -dy, 1.0).normalized();
            let i = ((y * size + x) * 4) as usize;
            rgba[i] = ((n.x * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            rgba[i + 1] = ((n.y * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            rgba[i + 2] = ((n.z * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            rgba[i + 3] = 255;
        }
    }
    TextureData {
        width: size,
        height: size,
        rgba,
        has_alpha: false,
    }
}

/// A tiny local vector helper so this module stays free of `crate::math`.
struct Vec3Like {
    x: f32,
    y: f32,
    z: f32,
}

impl Vec3Like {
    fn new(x: f32, y: f32, z: f32) -> Vec3Like {
        Vec3Like { x, y, z }
    }
    fn normalized(self) -> Vec3Like {
        let l = (self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if l < 1e-8 {
            Vec3Like {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            }
        } else {
            Vec3Like {
                x: self.x / l,
                y: self.y / l,
                z: self.z / l,
            }
        }
    }
}

/// A tileable noise texture used by the sky and fog shaders.
pub fn noise(size: u32) -> TextureData {
    let size = size.clamp(64, 256);
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let fx = x as f32 / size as f32 * 8.0;
            let fy = y as f32 / size as f32 * 8.0;
            let i = ((y * size + x) * 4) as usize;
            rgba[i] = (fbm(fx, fy, 8.0, 4, 21) * 255.0) as u8;
            rgba[i + 1] = (fbm(fx * 2.0, fy * 2.0, 16.0, 3, 22) * 255.0) as u8;
            rgba[i + 2] = (fbm(fx * 4.0, fy * 4.0, 32.0, 2, 23) * 255.0) as u8;
            rgba[i + 3] = 255;
        }
    }
    TextureData {
        width: size,
        height: size,
        rgba,
        has_alpha: false,
    }
}

/// Generate every albedo+normal pair at the given size.
pub fn generate_all(size: u32) -> Vec<(TexId, TextureData, TextureData)> {
    TexId::ALL
        .iter()
        .map(|id| (*id, albedo(*id, size), normal(*id, size)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic() {
        for id in TexId::ALL {
            let a = albedo(*id, 128);
            let b = albedo(*id, 128);
            assert_eq!(a.rgba, b.rgba, "{}", id.name());
        }
    }

    #[test]
    fn ids_and_names() {
        assert_eq!(TexId::ALL.len(), 10);
        let mut names: Vec<&str> = TexId::ALL.iter().map(|i| i.name()).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before);
        for id in TexId::ALL {
            assert!(id.world_tile() > 0.0);
        }
    }

    #[test]
    fn grate_has_alpha_others_do_not() {
        for id in TexId::ALL {
            let t = albedo(*id, 64);
            assert_eq!(t.has_alpha, *id == TexId::Grate);
            if *id != TexId::Grate {
                assert!(t.rgba.iter().skip(3).step_by(4).all(|a| *a == 255));
            } else {
                assert!(t.rgba.iter().skip(3).step_by(4).any(|a| *a == 0));
                assert!(t.rgba.iter().skip(3).step_by(4).any(|a| *a == 255));
            }
        }
    }
}