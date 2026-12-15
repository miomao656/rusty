# Subsystems — generated content, verified against the code

The engine's default content is generated in code at startup: no image files,
no audio files, no font files, no downloads for anything the core ships. The
demo's landscape additionally **vendors open-source content with credits** —
CC0 glb packs in `assets/models/` (KayKit Forest Nature Pack, Kenney Nature
Kit) and CC0 PBR terrain textures in `assets/textures/` (Poly Haven) — each
directory carrying its own `CREDITS.md`; those files are content, not engine
defaults, and every renderer seam that consumes them degrades to the
procedural path when absent. This page documents the generated-content
subsystems against their **current** paths and signatures. The lane specs that
originally prescribed them are in [`archive/lane-specs/`](archive/lane-specs/README.md).

## Textures — `crates/rusty/src/asset/texture.rs`

Ten materials, each generated as an albedo and a derived tangent-space normal
map. Every texture is seamless (tileable in U and V) and deterministic: the same
`TexId` and size always produce identical bytes.

```rust
pub enum TexId {
    ConcreteWall, ConcreteFloor, MetalPlate, Rust, Tile,
    Rock, Sand, Grate, Wood, HexPanel,
}

impl TexId {
    pub const ALL: &'static [TexId];
    pub fn name(self) -> &'static str;   // "concrete_wall" — filenames and logs
    pub fn world_tile(self) -> f32;      // world units per repeat
}

pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,        // RGBA8, row-major, top row first
    pub has_alpha: bool,      // only `Grate` carries a real mask
}

impl TextureData {
    pub fn get(&self, x: u32, y: u32) -> [u8; 4];
    pub fn average(&self) -> [f32; 3];
    pub fn roughness(&self, x: u32, y: u32) -> f32;
}

pub fn albedo(id: TexId, size: u32) -> TextureData;   // size ∈ {64, 128, 256}
pub fn normal(id: TexId, size: u32) -> TextureData;
pub fn placeholder() -> TextureData;                  // 4x4 magenta/black, async-pending slots
pub fn noise(size: u32) -> TextureData;
pub fn generate_all(size: u32) -> Vec<(TexId, TextureData, TextureData)>;
```

The noise toolkit the generators are built from is public, because the editor
and the demo reuse it:

```rust
pub fn hash2(x: i32, y: i32, seed: u32) -> f32;
pub fn value_noise(x: f32, y: f32, px: f32, py: f32, seed: u32) -> f32;
pub fn fbm(x: f32, y: f32, px: f32, py: f32, octaves: u32, seed: u32) -> f32;
pub fn ridged(x: f32, y: f32, px: f32, py: f32, octaves: u32, seed: u32) -> f32;
pub fn worley(x: f32, y: f32, cells: f32, seed: u32) -> f32;
```

`px` and `py` are the tile period, which is what makes the result seamless: the
lattice wraps at the period instead of running off the edge.

`roughness` is packed from the albedo's luminance — darker, more porous areas
are rougher — so a material needs no separate roughness map.

**Invariants the tests hold:** `albedo(id, n)` twice is byte-identical for every
`TexId` and every supported size, normals included; `rgba.len() == w*h*4`;
column 0 and column size-1 are continuous (and likewise rows), which is the
seamlessness check; every texel of a normal map has `b >= 100`; `Grate` has both
fully transparent and fully opaque texels while every other id has
`has_alpha == false`; `TexId::ALL` has exactly ten entries with unique names.

## Bitmap font — `crates/rusty/src/asset/font.rs`

An 8×16 bitmap font rasterised in code into one atlas, so the HUD and the
editor's debug text need no font file.

```rust
pub struct Glyph { /* … */ }
pub struct FontAtlas { /* … */ }
pub struct GlyphUv { /* … */ }

pub fn build() -> FontAtlas;
pub fn glyph_for(ch: char) -> Glyph;
pub fn uv_for(ch: char) -> GlyphUv;
pub fn text_width(s: &str, scale: f32, spacing: f32) -> f32;
```

`uv_for` is the seam the overlay renderer uses: it returns the glyph's UV rect
in the atlas, so the renderer never needs to know the atlas layout.

## Sound effects — `crates/rusty/src/audio/synth.rs`

Every sound is synthesised at startup into mono f32 PCM.

```rust
pub struct Clip { /* mono f32 samples plus their rate */ }

pub enum Sfx { /* the bank */ }

impl Sfx {
    pub fn name(self) -> &'static str;
    pub fn base_gain(self) -> f32;
    pub fn loops(self) -> bool;
    pub fn pitch_jitter(self) -> f32;
}

pub fn synth() -> Vec<Clip>;
pub fn synth_one(id: Sfx) -> Clip;
pub fn mix(out: &mut [f32], clip: &Clip, start: usize, gain: f32);
pub fn mix_resampled(out: &mut [f32], clip: &Clip, start: usize, gain: f32, rate: f32);
```

`base_gain` and `pitch_jitter` are per-sound, so the bank carries its own
mixing character rather than a global fudge. `loops` marks the ambient sources
the mixer holds open instead of re-triggering.

`mix_resampled` takes a `rate` and resamples on the fly; a non-positive or NaN
rate is treated as "do not play" rather than dividing by zero.

## Mixer — `crates/rusty/src/audio/mixer.rs`

A real-time stereo mixer over a cpal output stream. It never blocks the game
thread and it never fails the program: with no output device the game runs
silently.

```rust
pub struct Mixer { /* … */ }

impl Mixer {
    pub fn new() -> Option<Mixer>;                  // None when no device exists
    pub fn offline(bank: Vec<Clip>, sample_rate: u32) -> Mixer;
    pub fn enabled(&self) -> bool;
    pub fn play(&mut self, id: Sfx, pos: Vec3, gain: f32, rate: f32);
    pub fn set_loop(&mut self, id: Sfx, on: bool, gain: f32);
    pub fn set_listener(&mut self, pos: Vec3, right: Vec3, forward: Vec3);
    pub fn set_volume(&mut self, v: f32);
    pub fn volume(&self) -> f32;
    pub fn voice_count(&self) -> usize;
    pub fn reap(&mut self);
    pub fn stop_all(&mut self);
    pub fn render_block(&mut self, out: &mut [f32]);
    pub fn samples_played(&self) -> u64;
}
```

`offline` is the test seam: it builds a mixer over a supplied bank with no
device, so the whole mixing path is exercised headlessly.

Spatialisation uses the listener's `right` vector for panning and distance for
gain. Summed samples pass through a soft clip so a volley of sounds compresses
instead of crackling:

```rust
fn soft_clip(x: f32) -> f32 {
    let y = x / (1.0 + x.abs()) * SOFT_CLIP_DRIVE;
    y.clamp(-1.0, 1.0)
}
```

`NullAudio` in `audio/backend.rs` is the `AudioBackend` implementation used when
cpal is unavailable or when a test wants a sink that counts calls instead of
making noise.

## Where the generated content is registered

`AssetServer` (`crates/rusty/src/asset/server.rs`) holds the textures, meshes
and clips. `add_procedural_texture`, `add_rgba_texture`, `add_mesh` and
`add_clip` populate it; `load_png` and the glTF importer add content from disk.
Handles are plain newtypes over `u32`, so they are cheap to store in scenes and
stable across a hot reload.

File textures load synchronously through `load_file_texture`/
`load_file_image` (cached by canonicalized path), or by prefetch through
`load_file_texture_async`/`load_file_image_async` (plan §A3): the call
registers a slot at once with `placeholder()` pixels, spawns one worker
thread running the same decode, and returns; `poll_async` (per frame) or
`wait_async(handle, timeout)` collects the result, after which the slot is a
normal file texture (hot reload included) and the app uploads it on its next
frame. A failed prefetch keeps the placeholder, reports its message through
`async_error`, and stays cached under its canonical key — for all three
states (pending, ready, failed) a path prefetches/loads exactly once per
server. Only file-texture decode is async; mesh and sound import stay on the
calling thread.