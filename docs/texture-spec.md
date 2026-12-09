# Lane spec — `src/gfx/texture.rs` (procedural textures)

You own **exactly one file**: `/Users/miomao/projects/engine/src/gfx/texture.rs`.
Do not touch any other file. `src/gfx/mod.rs` already declares `pub mod texture;`.

## What it is

Every texture in the game is generated on the CPU at startup — no image files, no
downloads, no licensing. Textures are seamless (tileable in U and V) and deterministic.

## Required public API (exact)

```rust
/// Identifiers for every material texture the arena uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TexId {
    ConcreteWall,   // poured concrete, form-tie holes, stains
    ConcreteFloor,  // worn floor slabs with expansion joints
    MetalPlate,     // diamond-plate / brushed metal panels with rivets
    Rust,           // corroded metal, orange-brown bloom over grey
    Tile,           // square ceramic tiles with grout lines
    Rock,           // natural rock face, strata and cracks
    Sand,           // fine rippled sand
    Grate,          // metal grate with holes (alpha matters, see below)
    Wood,           // plank wood with grain
    HexPanel,       // sci-fi hex/tech panel trim for ramps and platforms
}

impl TexId {
    /// Every variant, in a stable order.
    pub const ALL: &'static [TexId];
    /// Short stable name, e.g. "concrete_wall" — used for filenames and logs.
    pub fn name(self) -> &'static str;
    /// Tile size in world units for one repeat of this texture (e.g. 128.0).
    pub fn world_tile(self) -> f32;
}

/// One generated texture: RGBA8, `width * height * 4` bytes, row-major, top row first.
#[derive(Clone, Debug)]
pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// True when the alpha channel carries a real mask (only `Grate`).
    pub has_alpha: bool,
}

impl TextureData {
    pub fn get(&self, x: u32, y: u32) -> [u8; 4];
    /// Average colour, used for particle/decant tints and minimap colours.
    pub fn average(&self) -> [f32; 3];
    /// Roughness per texel packed from the luminance of the albedo, 0..1.
    /// Darker, more porous areas are rougher.
    pub fn roughness(&self, x: u32, y: u32) -> f32;
}

/// Generate the albedo texture for `id` at `size` x `size` (size must be 64, 128 or 256).
pub fn albedo(id: TexId, size: u32) -> TextureData;

/// Generate a tangent-space normal map derived from the albedo's height field.
/// R = x, G = y, B = z, with z pointing +Z (towards the viewer). Encoded 0..255.
pub fn normal(id: TexId, size: u32) -> TextureData;

/// A 1D-ish noise texture used by the sky and fog shaders (RGBA8, tileable).
pub fn noise(size: u32) -> TextureData;

/// Generate every albedo+normal pair for every TexId at the given size.
pub fn generate_all(size: u32) -> Vec<(TexId, TextureData, TextureData)>;
```

## Content rules

- **Seamless**: the texture must tile. Compute noise on a torus (wrap coordinates modulo
  the period) or use a periodic value-noise lattice; a hard seam is a bug.
- **Deterministic**: no `SystemTime`, no global mutable state, no hash randomisation.
  Use your own integer hash (e.g. a PCG/xorshift on `x * 747796405 + y * 2891336453 + seed`).
- **Colour**: sRGB-ish albedo values in 0..255. Concrete is grey 90..140, metal 120..170
  with blue-grey tint, rust 120..190 red / 60..110 green / 30..70 blue, sand 190..225 with
  a warm tint, rock 70..120 grey-brown, tile off-white 200..235 with dark grout,
  wood 110..170 warm brown, grate near-black holes with bright metal edges,
  hex panel dark grey 60..90 with cyan-ish emissive-looking trim lines (bright, saturated).
- **Height field**: each material must imply a height (grout recessed, rivets raised,
  cracks recessed, plate seams raised). `normal()` derives tangents from that height by
  central differences with wraparound, and must produce a mostly-blue map (z near 255)
  with reasonable x/y variation — a flat 128,128,255 map means the height field is missing.
- **Grate alpha**: `Grate` alpha is 0 inside the holes and 255 on the metal;
  `has_alpha` is true only for `Grate`.
- Size 256 is the default; 64 and 128 must also work (the renderer downscales for mips).

## Tests (all must pass; `cargo test --lib texture`)

1. Determinism: `albedo(id, 256)` twice → identical bytes, for every `TexId`.
2. Dimensions and length: `rgba.len() == (width * height * 4) as usize` for every id and size.
3. Seamlessness: for every id, column 0 equals column `size-1` shifted by one noise period
   — practically: `|pixel(0,y) - pixel(size-1,y)|` averaged over y is < 24 for the
   luminance, and likewise for rows. (Wraparound continuity, not exact equality.)
4. Normal maps: every texel has `b >= 100`; the mean of `|r-128| + |g-128|` is > 4 for
   every id except `Sand` (which is allowed to be flatter, but still > 1).
5. `average()` of `ConcreteWall` is grey-ish: max-min channel spread < 40.
6. `Grate` has both fully transparent texels (alpha == 0) and fully opaque ones (alpha == 255);
   every other id has alpha == 255 everywhere and `has_alpha == false`.
7. `TexId::ALL` contains exactly 10 entries and `name()` values are unique.
8. `world_tile()` is > 0 for every id.

## Style

- `std` only. No dependencies, no `unsafe`.
- One shared internal noise module inside the file: `hash2`, `value_noise`, `fbm`,
  `ridged`, `worley` — all periodic (tileable) and seeded per material.
- Document every public item.