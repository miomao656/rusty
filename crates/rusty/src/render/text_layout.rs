//! Pure text layout: measure, word-wrap and block lay-out for the bitmap font.
//!
//! No GPU and no allocation beyond the returned lines; every rule here is
//! expressed in terms of [`crate::asset::font::text_width`], so what layout
//! measures is exactly what the overlay draws. Explicit `\n` always starts a
//! new line and never reaches `text_width` (which is single-line and would
//! count it as a glyph).

use crate::asset::font;

/// Horizontal alignment of a line inside a [`TextBlock`]'s width box.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Align {
    /// Lines start at the box's left edge.
    #[default]
    Left,
    /// Lines are centred in the box.
    Center,
    /// Lines end at the box's right edge.
    Right,
}

/// Measured size of a piece of text: widest line, total height, line count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextMetrics {
    /// Width of the widest line in pixels.
    pub width: f32,
    /// `lines * CELL_H * scale`.
    pub height: f32,
    /// Number of lines, counting empty lines and a trailing newline.
    pub lines: usize,
}

/// Lay-out text may be measured or wrapped against: with `Some(w)` the block
/// width box is `w` pixels (see [`layout`]).
#[derive(Clone, Debug, PartialEq)]
pub struct TextBlock {
    /// The laid-out lines, no `\n` inside any of them.
    pub lines: Vec<String>,
    /// Width box in pixels that alignment is computed against.
    pub width: f32,
    /// `lines.len() * CELL_H * scale` for the scale the block was laid out at.
    pub height: f32,
}

/// Measure `text` without wrapping: split on `\n`, measure each line with
/// [`font::text_width`].
///
/// The width is the widest line; the height is
/// `line_count * CELL_H * scale`. Empty lines count, and a trailing newline
/// adds one more (empty) line: `"a\n"` measures as two lines, `""` as one.
pub fn measure(text: &str, scale: f32, spacing: f32) -> TextMetrics {
    let mut width = 0.0f32;
    let mut lines = 0usize;
    for line in text.split('\n') {
        width = width.max(font::text_width(line, scale, spacing));
        lines += 1;
    }
    TextMetrics {
        width,
        height: lines as f32 * font::CELL_H as f32 * scale,
        lines,
    }
}

/// Greedy word wrap on ASCII whitespace.
///
/// Rules: an explicit `\n` starts a new line; runs of whitespace collapse to
/// the single space joining two words, and leading/trailing whitespace of a
/// line is stripped; a word wider than `max_width` is broken by characters;
/// the one empty line produced by a blank explicit line is preserved. The
/// result is never empty — empty input yields `vec![""]`.
///
/// Degenerate widths degrade instead of looping: when `max_width` is
/// non-positive (or NaN) or a single character does not fit, one character
/// goes per line — layout always makes progress and those lines overflow
/// `max_width` by that one character.
pub fn wrap(text: &str, max_width: f32, scale: f32, spacing: f32) -> Vec<String> {
    // NaN would make every comparison false and never break a line; fold
    // non-positive widths to 0 so the one-char-per-line path always fires.
    let max_width = if max_width > 0.0 { max_width } else { 0.0 };
    let mut out: Vec<String> = Vec::new();
    for segment in text.split('\n') {
        let mut current = String::new();
        let mut saw_word = false;
        for word in segment.split_ascii_whitespace() {
            saw_word = true;
            if !current.is_empty() {
                let candidate = format!("{current} {word}");
                if font::text_width(&candidate, scale, spacing) <= max_width {
                    current = candidate;
                    continue;
                }
                out.push(std::mem::take(&mut current));
            }
            if font::text_width(word, scale, spacing) <= max_width {
                current = word.to_string();
            } else {
                // Break the word by characters. A single character that
                // still does not fit goes on its own line (see module doc).
                let mut chunk = String::new();
                for ch in word.chars() {
                    let mut next = chunk.clone();
                    next.push(ch);
                    if !chunk.is_empty() && font::text_width(&next, scale, spacing) > max_width {
                        out.push(std::mem::take(&mut chunk));
                        chunk.push(ch);
                    } else {
                        chunk = next;
                    }
                }
                current = chunk;
            }
        }
        // Flush the segment: an all-whitespace or empty segment is one
        // preserved empty line; otherwise the pending line continues it.
        if saw_word {
            out.push(current);
        } else {
            out.push(String::new());
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

/// Lay out `text` into a [`TextBlock`].
///
/// `None` keeps only the explicit newlines (lines are the `\n`-split
/// segments, untrimmed) and the width box is the widest line, so
/// `layout(text, None, ..)` agrees with [`measure`]. `Some(max_width)` wraps
/// greedily (see [`wrap`]) and the width box is `max_width` itself (when
/// positive), so alignment centres/rights lines against the full box rather
/// than the widest wrapped line; with a non-positive `max_width` the box
/// falls back to the widest laid-out line.
pub fn layout(text: &str, max_width: Option<f32>, scale: f32, spacing: f32) -> TextBlock {
    let lines: Vec<String> = match max_width {
        None => text.split('\n').map(str::to_string).collect(),
        Some(w) => wrap(text, w, scale, spacing),
    };
    let widest = lines
        .iter()
        .map(|line| font::text_width(line, scale, spacing))
        .fold(0.0f32, f32::max);
    let width = match max_width {
        Some(w) if w > 0.0 => w,
        _ => widest,
    };
    let height = lines.len() as f32 * font::CELL_H as f32 * scale;
    TextBlock {
        lines,
        width,
        height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::font;

    fn w(s: &str) -> f32 {
        font::text_width(s, 1.0, 0.0)
    }

    #[test]
    fn measure_single_line() {
        let m = measure("AB", 1.0, 0.0);
        assert_eq!(m.width, w("AB"));
        assert_eq!(m.height, font::CELL_H as f32);
        assert_eq!(m.lines, 1);
    }

    #[test]
    fn measure_multi_line_and_trailing_newline() {
        let m = measure("ABCD\nA", 1.0, 0.0);
        assert_eq!(m.width, w("ABCD"));
        assert_eq!(m.lines, 2);
        assert_eq!(m.height, 2.0 * font::CELL_H as f32);
        let t = measure("A\n", 2.0, 0.0);
        assert_eq!(t.lines, 2, "trailing newline adds an empty line");
        assert_eq!(t.height, 2.0 * font::CELL_H as f32 * 2.0);
        assert_eq!(t.width, font::text_width("A", 2.0, 0.0));
        let blank = measure("A\n\nB", 1.0, 0.0);
        assert_eq!(blank.lines, 3, "interior empty line counts");
    }

    #[test]
    fn measure_empty_is_one_line_zero_width() {
        let m = measure("", 1.5, 1.0);
        assert_eq!(m.width, 0.0);
        assert_eq!(m.lines, 1);
        assert_eq!(m.height, font::CELL_H as f32 * 1.5);
    }

    #[test]
    fn wrap_short_text_is_one_line() {
        assert_eq!(wrap("hello world", 10_000.0, 1.0, 0.0), vec!["hello world"]);
    }

    #[test]
    fn wrap_long_sentence_greedy() {
        let max = w("aa bb");
        let lines = wrap("aa bb cc dd", max, 1.0, 0.0);
        assert_eq!(lines, vec!["aa bb", "cc dd"]);
        for line in &lines {
            assert!(font::text_width(line, 1.0, 0.0) <= max + 1e-4);
        }
    }

    #[test]
    fn wrap_explicit_newlines_and_blank_lines() {
        let lines = wrap("aa bb\n\ncc", 10_000.0, 1.0, 0.0);
        assert_eq!(lines, vec!["aa bb", "", "cc"]);
        let trailing = wrap("aa\n", 10_000.0, 1.0, 0.0);
        assert_eq!(trailing, vec!["aa", ""]);
    }

    #[test]
    fn wrap_long_word_broken_by_characters() {
        let lines = wrap("abcdefgh", w("abc"), 1.0, 0.0);
        assert_eq!(lines, vec!["abc", "def", "gh"]);
        // A long word after a short one: short line flushes first.
        let mixed = wrap("aa abcdefgh", w("abc"), 1.0, 0.0);
        assert_eq!(mixed, vec!["aa", "abc", "def", "gh"]);
    }

    #[test]
    fn wrap_whitespace_runs_collapse_and_trim() {
        assert_eq!(
            wrap("  aa   bb\tcc  ", 10_000.0, 1.0, 0.0),
            vec!["aa bb cc"]
        );
        assert_eq!(wrap("   ", 10_000.0, 1.0, 0.0), vec![""]);
    }

    #[test]
    fn wrap_empty_and_zero_width_never_empty_or_looping() {
        assert_eq!(wrap("", 100.0, 1.0, 0.0), vec![""]);
        assert_eq!(wrap("", 0.0, 1.0, 0.0), vec![""]);
        // Zero / negative width: one character per line, always progressing.
        assert_eq!(wrap("abc", 0.0, 1.0, 0.0), vec!["a", "b", "c"]);
        assert_eq!(wrap("ab cd", -5.0, 1.0, 0.0), vec!["a", "b", "c", "d"]);
        assert_eq!(wrap("ab", f32::NAN, 1.0, 0.0), vec!["a", "b"]);
    }

    #[test]
    fn layout_block_metrics_and_no_wrap_consistency() {
        let text = "ABCD\nA";
        let m = measure(text, 1.5, 1.0);
        let block = layout(text, None, 1.5, 1.0);
        assert_eq!(block.lines, vec!["ABCD", "A"]);
        assert_eq!(block.width, m.width);
        assert_eq!(block.height, m.height);
        assert_eq!(block.lines.len(), m.lines);

        let wrapped = layout("aa bb cc", Some(w("aa bb")), 1.0, 0.0);
        assert_eq!(wrapped.lines, vec!["aa bb", "cc"]);
        assert_eq!(wrapped.width, w("aa bb"), "wrapped box is max_width");
        assert_eq!(wrapped.height, 2.0 * font::CELL_H as f32);

        let empty = layout("", None, 1.0, 0.0);
        assert_eq!(empty.lines, vec![""]);
        assert_eq!(empty.width, 0.0);
        assert_eq!(empty.height, font::CELL_H as f32);
    }
}
