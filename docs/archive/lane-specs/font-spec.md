# Lane spec — `src/gfx/font.rs` (bitmap font)

You own **exactly one file**: `/Users/miomao/projects/engine/src/gfx/font.rs`.
Do not touch any other file. `src/gfx/mod.rs` already declares `pub mod font;`.

## What it is

A hand-authored bitmap font for a Quake III-style HUD: 8x16 cells, ASCII 32..=126,
packed into one RGBA8 atlas texture that the renderer uploads as-is.

## Required public API (exact — the rest of the engine calls these)

```rust
/// One glyph's metrics, in font pixels (1 font pixel = 1 texture texel).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glyph {
    /// Left bearing in pixels, usually 0 or 1.
    pub x_offset: u8,
    /// Top bearing in pixels; 0 means the glyph touches the top of its cell.
    pub y_offset: u8,
    /// Horizontal advance in pixels (cell width minus right side bearing).
    pub advance: u8,
    /// 16 rows of 8-bit bitmaps, row 0 = top row of the cell.
    /// Bit 7 (0x80) is the LEFTMOST pixel of the row.
    pub rows: [u8; 16],
}

/// A packed atlas plus per-glyph UV/advance metadata.
#[derive(Clone, Debug)]
pub struct FontAtlas {
    /// Atlas width in texels (a power of two, >= 128).
    pub width: u32,
    /// Atlas height in texels (a power of two, >= 32).
    pub height: u32,
    /// RGBA8 texels, row-major, `width * height * 4` bytes, all zero initially.
    pub rgba: Vec<u8>,
    /// Cell width in texels (8).
    pub cell_w: u32,
    /// Cell height in texels (16).
    pub cell_h: u32,
    /// Per-glyph metadata keyed by character.
    pub glyphs: std::collections::HashMap<char, GlyphUv>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphUv {
    /// Normalised atlas coordinates of the glyph cell's top-left corner.
    pub u0: f32,
    pub v0: f32,
    /// Normalised atlas coordinates of the glyph cell's bottom-right corner.
    pub u1: f32,
    pub v1: f32,
    /// Advance in *font pixels* (not scaled).
    pub advance: f32,
}

/// Build the whole atlas. Deterministic: same output every call.
pub fn build() -> FontAtlas;

/// Width of `s` in *pixels* at the given scale (scale 1.0 == 1 font pixel per screen pixel).
/// `spacing` is extra pixels inserted between glyphs.
pub fn text_width(s: &str, scale: f32, spacing: f32) -> f32;

/// Look up a glyph, falling back to the '?' cell for unknown characters.
pub fn glyph_for(ch: char) -> Glyph;

/// UV metadata for a character, falling back to '?'.
pub fn uv_for(ch: char) -> GlyphUv;
```

## Glyph design rules

- Cell is 8 wide x 16 tall. Draw the glyph in a **5x7** box (columns 1..=5, rows 5..=11
  counted from the top, i.e. baseline at row 12) so descenders (g, j, p, q, y) can use
  rows 12..=13 and caps/diacritics use rows 4..=5. Uppercase letters occupy rows 5..=11.
- Left column 0 and right columns 6..=7 stay empty for normal glyphs; `advance` is 6 for
  most glyphs, 3 for `.` `,` `:` `;` `!` `'` `|` `(` `)`, 4 for `i` `l` `` ` ``, 8 for space.
- Every one of ASCII 32..=126 must be present and legible at 1:1. Digits, upper and lower
  case, and these punctuation marks must be unambiguous: `IL1|`, `0OQD`, `5S`, `8B`,
  `,:;'".`, `()[]{}`, `<>=+-*/\\_%$#@&`, `?!!`.
- Space (32) is an empty cell with advance 4.
- No anti-aliasing: a texel is either fully on (255,255,255,255) or fully off (0,0,0,0).
- Pack glyphs left-to-right, top-to-bottom into rows of 16 cells; the atlas is
  128 wide x 112 tall (8 rows of 16-cell rows x 16 texels = 128 x 128 is fine too —
  pick whatever power-of-two fits 95 glyphs at 8x16 and record it in `width`/`height`).

## Tests (all must pass; `cargo test --lib font`)

1. `build()` is deterministic: two calls produce identical `rgba`.
2. `rgba.len() == (width * height * 4) as usize`, width/height are powers of two.
3. Every character 32..=126 has a `GlyphUv`, and every `GlyphUv` lies inside the atlas.
4. No glyph is entirely blank except space (32).
5. `glyph_for('A')` differs from `glyph_for('B')`; `glyph_for('\u{263A}') == glyph_for('?')`.
6. `text_width("WWW", 1.0, 0.0)` is greater than `text_width("iii", 1.0, 0.0)`, and
   `text_width("", 1.0, 0.0) == 0.0`, and `text_width("AB", 2.0, 1.0) == 2.0 * text_width("AB", 1.0, 0.0) + 1.0`.
7. A visual smoke test: render `"QUAKE3RS 0123"` into a bool grid and assert the grid is
   not more than 40% filled (catches a solid-block bug) and that the row containing the
   baseline has ink.

## Style

- `std` only. No dependencies, no `unsafe`, no panics outside of index arithmetic that
  cannot fail.
- Keep the glyph table as a `const` array indexed by `ch as usize - 32`.
- Document every public item with a doc comment.