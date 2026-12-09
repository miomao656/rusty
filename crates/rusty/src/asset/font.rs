//! Bitmap font: hand-authored 8x16 glyph bitmaps packed into an RGBA atlas.
//!
//! Contract: `docs/font-spec.md`. Cells are 8x16; glyphs are drawn in a 5x7 box
//! (columns 1..=5, rows 5..=11, baseline at row 12) so descenders may use rows
//! 12..=13. Bit 7 (0x80) of each row byte is the leftmost texel of the cell.
//! ASCII 32..=126 are packed left-to-right, top-to-bottom into 16-cell rows of
//! a 128x128 RGBA8 atlas (power-of-two, 96 cells available for 95 glyphs).

use std::collections::HashMap;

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
    pub glyphs: HashMap<char, GlyphUv>,
}

/// Normalised UV rectangle and unscaled advance for one glyph cell.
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

/// Atlas geometry: 16 cells of 8x16 fit across 128 texels; 95 glyphs need
/// 6 cell rows, so 128 texels (power of two) of height is the smallest fit.
const ATLAS_W: u32 = 128;
const ATLAS_H: u32 = 128;
/// Cells packed per atlas row.
const CELLS_PER_ROW: u32 = 16;

/// Glyph cell width in texels.
pub const CELL_W: u32 = 8;
/// Glyph cell height in texels.
pub const CELL_H: u32 = 16;
/// First character of the table.
const FIRST_CH: u32 = 32;
/// Last character of the table (inclusive).
const LAST_CH: u32 = 126;
/// Index of '?' within the glyph table (used as the fallback cell).
const QMARK_IDX: usize = '?' as usize - FIRST_CH as usize;
/// First cell row (from the top) that glyph ink may occupy.
const INK_TOP_ROW: u32 = 5;

/// Raw glyph definitions indexed by `ch as usize - 32`: `(advance, pattern)`.
/// Each pattern is up to 8 rows of 5-bit bitmaps (bit 4 = leftmost column of
/// the 5-wide box); pattern row `i` lands on cell row `5 + i`, so descender
/// glyphs (g j p q y and , ;) use pattern row 7 for cell row 12.
const GLYPH_DEFS: [(u8, [u8; 8]); 95] = [
    // 32 ' ' — empty cell, advance 4.
    (4, [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    // 33 '!'
    (3, [0x08, 0x08, 0x08, 0x08, 0x08, 0x00, 0x08, 0x00]),
    // 34 '"'
    (6, [0x14, 0x14, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00]),
    // 35 '#'
    (6, [0x14, 0x14, 0x1F, 0x14, 0x1F, 0x14, 0x14, 0x00]),
    // 36 '$'
    (6, [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04, 0x00]),
    // 37 '%'
    (6, [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03, 0x00]),
    // 38 '&'
    (6, [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D, 0x00]),
    // 39 '''
    (3, [0x08, 0x08, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00]),
    // 40 '('
    (3, [0x06, 0x08, 0x10, 0x10, 0x10, 0x08, 0x06, 0x00]),
    // 41 ')'
    (3, [0x0C, 0x02, 0x01, 0x01, 0x01, 0x02, 0x0C, 0x00]),
    // 42 '*'
    (6, [0x00, 0x14, 0x08, 0x1F, 0x08, 0x14, 0x00, 0x00]),
    // 43 '+'
    (6, [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00, 0x00]),
    // 44 ',' — dot on the baseline plus a descender tail.
    (3, [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x10]),
    // 45 '-'
    (6, [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00, 0x00]),
    // 46 '.'
    (3, [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00]),
    // 47 '/'
    (6, [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10, 0x00]),
    // 48 '0' — slash inside to distinguish from 'O'.
    (6, [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E, 0x00]),
    // 49 '1'
    (6, [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00]),
    // 50 '2'
    (6, [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F, 0x00]),
    // 51 '3'
    (6, [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E, 0x00]),
    // 52 '4'
    (6, [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02, 0x00]),
    // 53 '5'
    (6, [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E, 0x00]),
    // 54 '6'
    (6, [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E, 0x00]),
    // 55 '7'
    (6, [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08, 0x00]),
    // 56 '8'
    (6, [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E, 0x00]),
    // 57 '9'
    (6, [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C, 0x00]),
    // 58 ':'
    (3, [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00, 0x00]),
    // 59 ';' — dots plus a descender tail.
    (3, [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x10, 0x00]),
    // 60 '<'
    (6, [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02, 0x00]),
    // 61 '='
    (6, [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00, 0x00]),
    // 62 '>'
    (6, [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08, 0x00]),
    // 63 '?'
    (6, [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04, 0x00]),
    // 64 '@'
    (6, [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E, 0x00]),
    // 65 'A'
    (6, [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11, 0x00]),
    // 66 'B'
    (6, [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E, 0x00]),
    // 67 'C'
    (6, [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E, 0x00]),
    // 68 'D' — flat left edge to distinguish from 'O'.
    (6, [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C, 0x00]),
    // 69 'E'
    (6, [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F, 0x00]),
    // 70 'F'
    (6, [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10, 0x00]),
    // 71 'G' — bar into the bowl to distinguish from 'C'.
    (6, [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F, 0x00]),
    // 72 'H'
    (6, [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11, 0x00]),
    // 73 'I' — serifs top and bottom to distinguish from '1' and 'l'.
    (6, [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00]),
    // 74 'J'
    (6, [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C, 0x00]),
    // 75 'K'
    (6, [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11, 0x00]),
    // 76 'L'
    (6, [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F, 0x00]),
    // 77 'M'
    (6, [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11, 0x00]),
    // 78 'N'
    (6, [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11, 0x00]),
    // 79 'O'
    (6, [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E, 0x00]),
    // 80 'P'
    (6, [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10, 0x00]),
    // 81 'Q' — tail below the bowl to distinguish from 'O'.
    (6, [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D, 0x00]),
    // 82 'R'
    (6, [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11, 0x00]),
    // 83 'S'
    (6, [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E, 0x00]),
    // 84 'T'
    (6, [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00]),
    // 85 'U'
    (6, [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E, 0x00]),
    // 86 'V'
    (6, [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04, 0x00]),
    // 87 'W'
    (6, [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11, 0x00]),
    // 88 'X'
    (6, [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11, 0x00]),
    // 89 'Y'
    (6, [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04, 0x00]),
    // 90 'Z'
    (6, [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F, 0x00]),
    // 91 '['
    (6, [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E, 0x00]),
    // 92 '\'
    (6, [0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01, 0x00]),
    // 93 ']'
    (6, [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E, 0x00]),
    // 94 '^'
    (6, [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00, 0x00]),
    // 95 '_'
    (6, [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F, 0x00]),
    // 96 '`' — narrow like 'i' and 'l'.
    (4, [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    // 97 'a'
    (6, [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F, 0x00]),
    // 98 'b'
    (6, [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E, 0x00]),
    // 99 'c'
    (6, [0x00, 0x00, 0x0F, 0x10, 0x10, 0x10, 0x0F, 0x00]),
    // 100 'd'
    (6, [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F, 0x00]),
    // 101 'e'
    (6, [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E, 0x00]),
    // 102 'f'
    (6, [0x06, 0x08, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x00]),
    // 103 'g' — descender on pattern row 7 (cell row 12).
    (6, [0x00, 0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C]),
    // 104 'h'
    (6, [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11, 0x00]),
    // 105 'i' — dot, gap, stem; narrow advance.
    (4, [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E, 0x00]),
    // 106 'j' — dot, stem, descender hook on pattern row 7.
    (6, [0x04, 0x00, 0x04, 0x04, 0x04, 0x04, 0x14, 0x08]),
    // 107 'k'
    (6, [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12, 0x00]),
    // 108 'l' — stem with foot serif; narrow advance.
    (4, [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00]),
    // 109 'm'
    (6, [0x00, 0x00, 0x15, 0x1F, 0x15, 0x15, 0x15, 0x00]),
    // 110 'n'
    (6, [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11, 0x00]),
    // 111 'o'
    (6, [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E, 0x00]),
    // 112 'p' — descender stem on pattern rows 6..=7.
    (6, [0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10]),
    // 113 'q' — descender stem on pattern rows 6..=7.
    (6, [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x01]),
    // 114 'r'
    (6, [0x00, 0x00, 0x16, 0x18, 0x10, 0x10, 0x10, 0x00]),
    // 115 's'
    (6, [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E, 0x00]),
    // 116 't'
    (6, [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06, 0x00]),
    // 117 'u'
    (6, [0x00, 0x00, 0x11, 0x11, 0x11, 0x11, 0x0F, 0x00]),
    // 118 'v'
    (6, [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04, 0x00]),
    // 119 'w'
    (6, [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A, 0x00]),
    // 120 'x'
    (6, [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x00]),
    // 121 'y' — descender curl on pattern rows 6..=7.
    (6, [0x00, 0x00, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x0E]),
    // 122 'z'
    (6, [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F, 0x00]),
    // 123 '{'
    (6, [0x06, 0x08, 0x08, 0x0C, 0x08, 0x08, 0x06, 0x00]),
    // 124 '|'
    (3, [0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x00]),
    // 125 '}'
    (6, [0x0C, 0x02, 0x02, 0x06, 0x02, 0x02, 0x0C, 0x00]),
    // 126 '~'
    (6, [0x00, 0x00, 0x00, 0x09, 0x16, 0x00, 0x00, 0x00]),
];

/// Expand one raw definition into a full 8x16 `Glyph`.
///
/// Pattern bit 4 (leftmost of the 5-wide box) maps to cell bit 6, because the
/// cell keeps column 0 empty (left bearing 1). Ink always starts at cell row 5,
/// so `y_offset` is 5; `x_offset` is 0 only for the blank space cell.
const fn glyph_from(advance: u8, pattern: [u8; 8]) -> Glyph {
    let mut rows = [0u8; 16];
    let mut blank = true;
    let mut i = 0;
    while i < 8 {
        rows[5 + i] = pattern[i] << 2;
        if pattern[i] != 0 {
            blank = false;
        }
        i += 1;
    }
    Glyph {
        x_offset: if advance == 4 && blank { 0 } else { 1 },
        y_offset: INK_TOP_ROW as u8,
        advance,
        rows,
    }
}

/// Raw `Glyph` for a table index, falling back to '?' when out of range.
const fn glyph_at(idx: usize) -> Glyph {
    if idx < GLYPH_DEFS.len() {
        glyph_from(GLYPH_DEFS[idx].0, GLYPH_DEFS[idx].1)
    } else {
        glyph_from(GLYPH_DEFS[QMARK_IDX].0, GLYPH_DEFS[QMARK_IDX].1)
    }
}

/// Build the whole atlas. Deterministic: same output every call.
pub fn build() -> FontAtlas {
    let mut rgba = vec![0u8; (ATLAS_W * ATLAS_H * 4) as usize];
    let mut glyphs = HashMap::with_capacity(GLYPH_DEFS.len());
    for (i, &def) in GLYPH_DEFS.iter().enumerate() {
        let ch = char::from_u32(FIRST_CH + i as u32).expect("ASCII 32..=126 is valid UTF-8");
        let glyph = glyph_from(def.0, def.1);
        // Pack left-to-right, top-to-bottom into rows of 16 cells.
        let cell = i as u32;
        let cx = cell % CELLS_PER_ROW;
        let cy = cell / CELLS_PER_ROW;
        for row in 0..16u32 {
            let bits = glyph.rows[row as usize];
            for col in 0..8u32 {
                if bits & (0x80 >> col) != 0 {
                    let px = cx * 8 + col;
                    let py = cy * 16 + row;
                    let off = ((py * ATLAS_W + px) * 4) as usize;
                    rgba[off] = 255;
                    rgba[off + 1] = 255;
                    rgba[off + 2] = 255;
                    rgba[off + 3] = 255;
                }
            }
        }
        glyphs.insert(
            ch,
            GlyphUv {
                u0: (cx * 8) as f32 / ATLAS_W as f32,
                v0: (cy * 16) as f32 / ATLAS_H as f32,
                u1: ((cx * 8 + 8) as f32) / ATLAS_W as f32,
                v1: ((cy * 16 + 16) as f32) / ATLAS_H as f32,
                advance: def.0 as f32,
            },
        );
    }
    FontAtlas {
        width: ATLAS_W,
        height: ATLAS_H,
        rgba,
        cell_w: 8,
        cell_h: 16,
        glyphs,
    }
}

/// Width of `s` in *pixels* at the given scale (scale 1.0 == 1 font pixel per
/// screen pixel). `spacing` is extra pixels inserted between glyphs.
pub fn text_width(s: &str, scale: f32, spacing: f32) -> f32 {
    let mut total = 0.0f32;
    let mut count = 0.0f32;
    for ch in s.chars() {
        total += uv_for(ch).advance;
        count += 1.0;
    }
    if count == 0.0 {
        return 0.0;
    }
    total * scale + spacing * (count - 1.0)
}

/// Look up a glyph, falling back to the '?' cell for unknown characters.
pub fn glyph_for(ch: char) -> Glyph {
    let idx = ch as u32;
    if !(FIRST_CH..=LAST_CH).contains(&idx) {
        return glyph_at(QMARK_IDX);
    }
    glyph_at((idx - FIRST_CH) as usize)
}

/// UV metadata for a character, falling back to '?'.
pub fn uv_for(ch: char) -> GlyphUv {
    let idx = ch as u32;
    if !(FIRST_CH..=LAST_CH).contains(&idx) {
        return uv_at(QMARK_IDX);
    }
    uv_at((idx - FIRST_CH) as usize)
}

/// UV metadata for a table index, computed from the same packing math as `build`.
fn uv_at(idx: usize) -> GlyphUv {
    let cell = idx as u32;
    let cx = cell % CELLS_PER_ROW;
    let cy = cell / CELLS_PER_ROW;
    GlyphUv {
        u0: (cx * 8) as f32 / ATLAS_W as f32,
        v0: (cy * 16) as f32 / ATLAS_H as f32,
        u1: ((cx * 8 + 8) as f32) / ATLAS_W as f32,
        v1: ((cy * 16 + 16) as f32) / ATLAS_H as f32,
        advance: GLYPH_DEFS[idx].0 as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Render `s` into a bool grid (16 rows tall, one column per font pixel of
    /// advance), placing each glyph at the running advance position.
    fn render(s: &str) -> Vec<Vec<bool>> {
        let width = s.chars().map(|ch| glyph_for(ch).advance as usize).sum();
        let mut grid = vec![vec![false; width]; 16];
        let mut x = 0usize;
        for ch in s.chars() {
            let g = glyph_for(ch);
            for (row, &bits) in g.rows.iter().enumerate() {
                for col in 0..8 {
                    if bits & (0x80 >> col) != 0 && x + col < width {
                        grid[row][x + col] = true;
                    }
                }
            }
            x += g.advance as usize;
        }
        grid
    }

    #[test]
    fn build_is_deterministic() {
        let a = build();
        let b = build();
        assert_eq!(a.rgba, b.rgba);
        assert_eq!(a.width, b.width);
        assert_eq!(a.height, b.height);
        assert_eq!(a.glyphs.len(), b.glyphs.len());
    }

    #[test]
    fn atlas_size_matches_rgba_and_is_power_of_two() {
        let atlas = build();
        assert_eq!(atlas.rgba.len(), (atlas.width * atlas.height * 4) as usize);
        assert!(atlas.width >= 128 && atlas.width.is_power_of_two());
        assert!(atlas.height >= 32 && atlas.height.is_power_of_two());
        assert_eq!(atlas.cell_w, 8);
        assert_eq!(atlas.cell_h, 16);
    }

    #[test]
    fn every_ascii_char_has_uv_inside_atlas() {
        let atlas = build();
        for code in FIRST_CH..=LAST_CH {
            let ch = char::from_u32(code).unwrap();
            let uv = *atlas.glyphs.get(&ch).expect("glyph missing");
            assert!(
                uv.u0 >= 0.0 && uv.u0 < uv.u1 && uv.u1 <= 1.0,
                "bad u for {}",
                ch
            );
            assert!(
                uv.v0 >= 0.0 && uv.v0 < uv.v1 && uv.v1 <= 1.0,
                "bad v for {}",
                ch
            );
            assert!(uv.advance > 0.0);
        }
        assert_eq!(atlas.glyphs.len(), 95);
    }

    #[test]
    fn no_glyph_is_blank_except_space() {
        for code in FIRST_CH..=LAST_CH {
            let ch = char::from_u32(code).unwrap();
            let g = glyph_for(ch);
            let blank = g.rows.iter().all(|&row| row == 0);
            if ch == ' ' {
                assert!(blank, "space must be empty");
            } else {
                assert!(!blank, "glyph {} must have ink", ch);
            }
        }
    }

    #[test]
    fn distinct_glyphs_and_unknown_fallback() {
        assert_ne!(glyph_for('A'), glyph_for('B'));
        assert_eq!(glyph_for('\u{263A}'), glyph_for('?'));
        assert_eq!(uv_for('\u{263A}'), uv_for('?'));
    }

    #[test]
    fn text_width_scales_and_spaces() {
        assert!(text_width("WWW", 1.0, 0.0) > text_width("iii", 1.0, 0.0));
        assert_eq!(text_width("", 1.0, 0.0), 0.0);
        assert_eq!(
            text_width("AB", 2.0, 1.0),
            2.0 * text_width("AB", 1.0, 0.0) + 1.0
        );
    }

    #[test]
    fn visual_smoke_test() {
        let grid = render("QUAKE3RS 0123");
        let total = grid.len() * grid[0].len();
        let ink = grid.iter().flatten().filter(|&&on| on).count();
        assert!(
            (ink as f32) / (total as f32) <= 0.40,
            "grid too filled: {}/{}",
            ink,
            total
        );
        // Baseline sits at cell row 12; caps/digits rest on it at row 11.
        assert!(grid[11].iter().any(|&on| on), "baseline row has no ink");
    }
}
