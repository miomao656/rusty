//! Minimal immediate-mode UI over [`OverlayCmds`]: rects, hit-testing and
//! button / toggle / slider widgets.
//!
//! Pure CPU drawing — the caller feeds the mouse position and a click edge
//! in each frame (e.g. from `rusty::input::InputState`) and the widgets draw
//! themselves and report activations. No winit dependency, no persistent
//! widget state beyond the current frame's mouse/click, so a click-to-set
//! slider needs no drag state.

use super::overlay::OverlayCmds;
use super::text_layout::{Align, layout};

/// Axis-aligned rectangle in overlay pixel space.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    /// The right edge (`x + w`).
    pub fn right(&self) -> f32 {
        self.x + self.w
    }

    /// The bottom edge (`y + h`).
    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }

    /// Whether `p` is inside, edges inclusive (a click exactly on the right
    /// or bottom edge still counts).
    pub fn contains(&self, p: (f32, f32)) -> bool {
        p.0 >= self.x && p.0 <= self.right() && p.1 >= self.y && p.1 <= self.bottom()
    }

    /// Whether `other` lies wholly inside this rectangle.
    pub fn contains_rect(&self, other: Rect) -> bool {
        other.x >= self.x
            && other.y >= self.y
            && other.right() <= self.right()
            && other.bottom() <= self.bottom()
    }
}

/// Widget colours: panel fill, hover fill, 1px outline, label ink, the
/// toggle-on / slider-fill green and the off/track grey.
pub const PANEL: [f32; 4] = [0.16, 0.18, 0.24, 0.96];
pub const HOVER: [f32; 4] = [0.28, 0.34, 0.46, 0.95];
pub const OUTLINE: [f32; 4] = [0.45, 0.50, 0.60, 1.0];
pub const TEXT: [f32; 4] = [0.95, 0.97, 1.0, 1.0];
pub const ON: [f32; 4] = [0.35, 0.75, 0.45, 1.0];
pub const OFF: [f32; 4] = [0.35, 0.38, 0.45, 1.0];

/// Label type size used by every widget.
const LABEL_SCALE: f32 = 1.5;
/// Label tracking (spacing between glyphs).
const LABEL_SPACING: f32 = 1.0;
/// Inset between a widget's rect edge and its label.
const PAD: f32 = 4.0;

/// One frame of immediate-mode UI state: where the mouse is and whether a
/// click edge landed this frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ui {
    mouse: (f32, f32),
    clicked: bool,
}

impl Ui {
    /// A fresh UI with the mouse at the origin and no click.
    pub fn new() -> Ui {
        Ui::default()
    }

    /// Start a frame: record the mouse position and this frame's click
    /// edge. Both are fully replaced, so last frame's click never leaks.
    pub fn begin_frame(&mut self, mouse: (f32, f32), clicked: bool) {
        self.mouse = mouse;
        self.clicked = clicked;
    }

    /// The mouse position from the last [`Ui::begin_frame`].
    pub fn mouse(&self) -> (f32, f32) {
        self.mouse
    }

    /// Whether a click landed this frame.
    pub fn clicked(&self) -> bool {
        self.clicked
    }

    /// Whether the mouse is over `rect` right now (click or not).
    pub fn hit(&self, rect: Rect) -> bool {
        rect.contains(self.mouse)
    }

    fn activated(&self, rect: Rect) -> bool {
        self.clicked && self.hit(rect)
    }

    fn fill(&self, cmds: &mut OverlayCmds, rect: Rect) {
        let color = if self.hit(rect) { HOVER } else { PANEL };
        cmds.rect(rect.x, rect.y, rect.w, rect.h, color);
        cmds.rect_outline(rect.x, rect.y, rect.w, rect.h, 1.0, OUTLINE);
    }

    /// A button: filled panel, 1px outline, hover highlight, and the label
    /// centred — wrapped inside the rect (see [`super::text_layout::wrap`])
    /// instead of overflowing it. Returns `true` when a click landed inside
    /// this frame.
    pub fn button(&mut self, cmds: &mut OverlayCmds, rect: Rect, label: &str) -> bool {
        self.fill(cmds, rect);
        let avail = (rect.w - 2.0 * PAD).max(0.0);
        let block = layout(label, Some(avail), LABEL_SCALE, LABEL_SPACING);
        let ly = rect.y + ((rect.h - block.height) * 0.5).max(0.0);
        cmds.text_block(
            rect.x + PAD,
            ly,
            &block,
            LABEL_SCALE,
            TEXT,
            LABEL_SPACING,
            Align::Center,
        );
        self.activated(rect)
    }

    /// A toggle: panel and hover highlight, a track with a knob at its
    /// right end (green) when `on` and its left end (grey) when off, and the
    /// label left-aligned after the track. Returns `true` on a click inside
    /// this frame; the caller flips its own state.
    pub fn toggle(&mut self, cmds: &mut OverlayCmds, rect: Rect, on: bool, label: &str) -> bool {
        self.fill(cmds, rect);
        let track_w = (rect.w - 12.0).clamp(0.0, 40.0);
        let track_h = rect.h.clamp(0.0, 16.0);
        let tx = rect.x + 6.0;
        let ty = rect.y + ((rect.h - track_h) * 0.5).max(0.0);
        cmds.rect(tx, ty, track_w, track_h, OFF);
        let knob_w = (track_w * 0.5).max(0.0);
        let kx = if on { tx + track_w - knob_w } else { tx };
        cmds.rect(kx, ty, knob_w, track_h, if on { ON } else { TEXT });
        let label_x = tx + track_w + 6.0;
        let avail = (rect.right() - label_x - PAD).max(0.0);
        let block = layout(label, Some(avail), LABEL_SCALE, LABEL_SPACING);
        let ly = rect.y + ((rect.h - block.height) * 0.5).max(0.0);
        cmds.text_block(
            label_x,
            ly,
            &block,
            LABEL_SCALE,
            TEXT,
            LABEL_SPACING,
            Align::Left,
        );
        self.activated(rect)
    }

    /// A slider: a track bar with the filled proportion for `value`
    /// (clamped to 0..=1), the label at the left and the value as a
    /// percentage at the right. Click-to-set with no drag state: a click
    /// inside returns `Some(t)` where `t` is the mouse x across the track,
    /// clamped to 0..=1; otherwise — and on a zero-width track, where no
    /// proportion exists; a zero-width rect clicked exactly on it reports
    /// `Some(0.0)` so callers need no special case. The caller maps `t`
    /// back onto its own range.
    pub fn slider(
        &mut self,
        cmds: &mut OverlayCmds,
        rect: Rect,
        value: f32,
        label: &str,
    ) -> Option<f32> {
        self.fill(cmds, rect);
        let v = value.clamp(0.0, 1.0);
        cmds.bar(rect.x, rect.y, rect.w, rect.h, v, ON, OFF);
        let ly =
            rect.y + ((rect.h - crate::asset::font::CELL_H as f32 * LABEL_SCALE) * 0.5).max(0.0);
        cmds.text(rect.x + PAD, ly, label, LABEL_SCALE, TEXT, LABEL_SPACING);
        let shown = format!("{:.0}%", (v * 100.0).round());
        // Right-aligned inside a 4px inset: draw the value ending at the
        // rect's right edge minus the padding.
        cmds.text_block(
            rect.x + PAD,
            ly,
            &layout(
                &shown,
                Some((rect.w - 2.0 * PAD).max(0.0)),
                LABEL_SCALE,
                LABEL_SPACING,
            ),
            LABEL_SCALE,
            TEXT,
            LABEL_SPACING,
            Align::Right,
        );
        if self.activated(rect) {
            if rect.w <= 0.0 {
                Some(0.0)
            } else {
                Some(((self.mouse.0 - rect.x) / rect.w).clamp(0.0, 1.0))
            }
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect() -> Rect {
        Rect {
            x: 100.0,
            y: 50.0,
            w: 120.0,
            h: 36.0,
        }
    }

    fn has_color(cmds: &OverlayCmds, color: [f32; 4]) -> bool {
        cmds.vertices.iter().any(|v| v.color == color)
    }

    #[test]
    fn rect_edges_and_containment() {
        let r = rect();
        assert_eq!(r.right(), 220.0);
        assert_eq!(r.bottom(), 86.0);
        assert!(r.contains((100.0, 50.0)));
        assert!(r.contains((220.0, 86.0)), "edges inclusive");
        assert!(!r.contains((99.0, 60.0)));
        assert!(r.contains_rect(Rect {
            x: 110.0,
            y: 60.0,
            w: 10.0,
            h: 10.0
        }));
        assert!(!r.contains_rect(Rect {
            x: 90.0,
            y: 60.0,
            w: 10.0,
            h: 10.0
        }));
    }

    #[test]
    fn hit_and_click_inside_outside() {
        let mut ui = Ui::new();
        let mut cmds = OverlayCmds::new(800.0, 600.0);
        ui.begin_frame((160.0, 68.0), false);
        assert!(ui.hit(rect()));
        assert!(!ui.button(&mut cmds, rect(), "OK"), "no click, no fire");
        ui.begin_frame((160.0, 68.0), true);
        assert!(ui.button(&mut cmds, rect(), "OK"), "click inside fires");
        ui.begin_frame((10.0, 10.0), true);
        assert!(!ui.hit(rect()));
        assert!(!ui.button(&mut cmds, rect(), "OK"), "click outside misses");
    }

    #[test]
    fn begin_frame_resets_edges() {
        let mut ui = Ui::new();
        ui.begin_frame((160.0, 68.0), true);
        assert!(ui.clicked());
        ui.begin_frame((160.0, 68.0), false);
        assert!(!ui.clicked(), "last frame's click must not leak");
        assert_eq!(ui.mouse(), (160.0, 68.0));
        let mut cmds = OverlayCmds::new(800.0, 600.0);
        assert!(!ui.button(&mut cmds, rect(), "OK"));
    }

    #[test]
    fn button_draws_and_hover_differs() {
        let mut ui = Ui::new();
        ui.begin_frame((10.0, 10.0), false);
        let mut plain = OverlayCmds::new(800.0, 600.0);
        ui.button(&mut plain, rect(), "OK");
        assert!(!plain.vertices.is_empty(), "button draws vertices");
        assert!(has_color(&plain, PANEL));
        assert!(!has_color(&plain, HOVER));

        ui.begin_frame((160.0, 68.0), false);
        let mut hover = OverlayCmds::new(800.0, 600.0);
        ui.button(&mut hover, rect(), "OK");
        assert!(has_color(&hover, HOVER), "hover highlight differs");
        assert!(!has_color(&hover, PANEL));
    }

    #[test]
    fn button_long_label_wraps_within_rect_width() {
        let mut ui = Ui::new();
        ui.begin_frame((10.0, 10.0), false);
        let mut cmds = OverlayCmds::new(800.0, 600.0);
        let label = "a very long label that certainly overflows this button rect";
        assert!(!ui.button(&mut cmds, rect(), label));
        for v in &cmds.vertices {
            assert!(
                v.pos[0] >= rect().x - 1e-3 && v.pos[0] <= rect().right() + 1e-3,
                "vertex x {} escaped the rect",
                v.pos[0]
            );
        }
        // The wrapped form also drew more glyphs than the short label does.
        let mut short = OverlayCmds::new(800.0, 600.0);
        ui.button(&mut short, rect(), "OK");
        assert!(cmds.vertices.len() > short.vertices.len());
    }

    #[test]
    fn toggle_indicator_reflects_state_and_clicks() {
        let mut ui = Ui::new();
        ui.begin_frame((160.0, 68.0), true);
        let mut on_cmds = OverlayCmds::new(800.0, 600.0);
        assert!(ui.toggle(&mut on_cmds, rect(), true, "Sound"));
        let mut off_cmds = OverlayCmds::new(800.0, 600.0);
        ui.begin_frame((160.0, 68.0), false);
        assert!(!ui.toggle(&mut off_cmds, rect(), false, "Sound"));
        assert!(has_color(&on_cmds, ON), "on knob is green");
        assert!(has_color(&off_cmds, OFF), "off track is grey");
        assert_ne!(on_cmds.vertices, off_cmds.vertices);
    }

    #[test]
    fn slider_maps_x_to_value_and_clamps() {
        let r = rect();
        let mut ui = Ui::new();
        let mut cmds = OverlayCmds::new(800.0, 600.0);
        let mid = (r.x + r.w * 0.5, r.y + r.h * 0.5);
        ui.begin_frame(mid, true);
        let v = ui.slider(&mut cmds, r, 0.25, "Vol").expect("click sets");
        assert!((v - 0.5).abs() < 1e-6, "middle is 0.5, got {v}");
        ui.begin_frame((r.x, mid.1), true);
        assert_eq!(ui.slider(&mut cmds, r, 0.25, "Vol"), Some(0.0));
        ui.begin_frame((r.right(), mid.1), true);
        assert_eq!(ui.slider(&mut cmds, r, 0.25, "Vol"), Some(1.0));
        // No click: no value, even dead centre.
        ui.begin_frame(mid, false);
        assert_eq!(ui.slider(&mut cmds, r, 0.25, "Vol"), None);
        // Click outside the rect: no value.
        ui.begin_frame((r.x - 20.0, mid.1), true);
        assert_eq!(ui.slider(&mut cmds, r, 0.25, "Vol"), None);
        // Over-range `value` clamps for display and never panics.
        ui.begin_frame((10.0, 10.0), false);
        let _ = ui.slider(&mut cmds, r, 7.5, "Vol");
    }

    #[test]
    fn zero_size_rect_never_panics() {
        let z = Rect {
            x: 5.0,
            y: 5.0,
            w: 0.0,
            h: 0.0,
        };
        let mut ui = Ui::new();
        ui.begin_frame((5.0, 5.0), true);
        let mut cmds = OverlayCmds::new(800.0, 600.0);
        let _ = ui.button(&mut cmds, z, "OK");
        let _ = ui.toggle(&mut cmds, z, true, "On");
        assert_eq!(ui.slider(&mut cmds, z, 0.5, "Vol"), Some(0.0));
    }
}
