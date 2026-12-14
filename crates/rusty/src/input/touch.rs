//! Touch → input mapping (the engine touch state machine).
//!
//! winit delivers Android touch only as `WindowEvent::Touch` (phase,
//! location, id) — never as cursor motion or mouse buttons — so the windowed
//! app maps touches onto the same [`InputState`](super::InputState)
//! the player already reads: a virtual move stick on the left half of the
//! screen, look-drag on the right half, and a tap-jump on the right half.
//! This module is the pure state machine behind that mapping — no winit, no
//! device, no engine, coordinates in and control deltas out — so every rule
//! below is unit-tested on the desktop (the `tests` module at the bottom).
//! [`InputState::apply_touch`](super::InputState::apply_touch) folds an
//! event into an `InputState` (axes → gamepad axes, look → mouse delta,
//! jump → Space edge); walk's Android path is the reference wiring.
//!
//! The rules:
//!
//! - **Screen halves.** `x < width / 2` is the MOVE zone, `x >= width / 2`
//!   the LOOK zone. A zero-size screen degrades to "everything is LOOK" —
//!   the half test divides by two, never by the screen size, so there is no
//!   panic path.
//! - **MOVE stick.** The first finger down in the left half sets the origin
//!   and recentres the axes; later fingers in that half are ignored until it
//!   lifts. Each move sets the stick to
//!   `((px - ox) / STICK_RADIUS, (oy - py) / STICK_RADIUS)` clamped to unit
//!   length (screen y grows downward, so dragging up is forward — the same
//!   sign convention as the gamepad left stick the player folds in). Lift or
//!   cancel recentres the axes to `(0, 0)`.
//! - **LOOK.** The first finger down in the right half tracks look; each
//!   move adds `(dx, dy)` to the frame's mouse delta — the windowed loop's
//!   `end_frame` clears it exactly like the desktop mouse's. Lift clears the
//!   tracking; a second finger in that half is ignored until the first lifts.
//! - **JUMP.** A right-half finger that goes down and up within
//!   [`TAP_SLOP`] pixels and [`TAP_SECONDS`] seconds fires one jump edge; a
//!   drag never jumps, and a system-cancelled touch never jumps (the user
//!   never lifted to tap).
//! - **Identity.** Touch ids track fingers independently, so a stick finger
//!   and a look finger never cross-talk; `force` is ignored (winit always
//!   reports a normalised value on Android and pressure carries no intent
//!   here). Moves and lifts for ids nobody registered are ignored.

/// The move stick's full-deflection radius, in pixels. Fixed, not scaled by
/// screen size: on the ~1080 px-wide phones this targets that is ≈11% of the
/// width — a comfortable thumb travel — and a constant keeps the mapping
/// identical (and testable) on every screen.
pub const STICK_RADIUS: f32 = 120.0;

/// A right-half touch that moved less than this many pixels from its origin
/// is a tap, not a look drag.
pub const TAP_SLOP: f32 = 16.0;

/// A right-half tap must complete within this many seconds to jump.
pub const TAP_SECONDS: f64 = 0.3;

/// What one touch event produced. The app folds these into the engine's
/// [`InputState`](super::InputState) via
/// [`InputState::apply_touch`](super::InputState::apply_touch): `axes`
/// into the gamepad axes, `look` into `mouse_delta`, `jump` as a
/// `Key::Space` press edge.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TouchEvent {
    /// The move stick's axes after this event, or `None` when the event did
    /// not touch the stick — a look move must not recentre or zero it while
    /// another finger is steering.
    pub axes: Option<(f32, f32)>,
    /// Look pixels this event adds to the frame's mouse delta.
    pub look: (f32, f32),
    /// This event fired a tap-jump edge.
    pub jump: bool,
}

/// The touch state machine: which finger owns the stick, which owns look,
/// and the pending tap. One per run; fed winit touch events in arrival
/// order, queried for the [`TouchEvent`] each produced.
#[derive(Debug, Default)]
pub struct TouchState {
    width: f32,
    height: f32,
    /// The finger that owns the move stick, if any.
    move_id: Option<u64>,
    /// Where the stick finger went down.
    move_origin: (f32, f32),
    /// The finger that owns look, if any.
    look_id: Option<u64>,
    /// Where the look finger was last seen.
    look_last: (f32, f32),
    /// The look finger's down, for the tap-jump check.
    tap: Option<Tap>,
}

/// A right-half finger's down, remembered until it lifts so the lift can
/// tell a tap from a drag. The tap always belongs to the tracked look
/// finger (both are set and cleared together), so it needs no id of its own.
#[derive(Debug, Clone, Copy)]
struct Tap {
    x: f32,
    y: f32,
    t: f64,
}

impl TouchState {
    /// A machine for a `width`×`height` screen, in physical pixels.
    pub fn new(width: f32, height: f32) -> Self {
        Self {
            width,
            height,
            ..Self::default()
        }
    }

    /// Follow a resize or rotation: the halves are recomputed from the next
    /// event. Active fingers keep their ids and origins.
    pub fn set_size(&mut self, width: f32, height: f32) {
        self.width = width;
        self.height = height;
    }

    /// A finger went down at `(x, y)` at time `t` (seconds, monotonic). The
    /// first finger in each half claims it; the second is ignored.
    pub fn down(&mut self, x: f32, y: f32, id: u64, t: f64) -> TouchEvent {
        if x < self.width / 2.0 {
            if self.move_id.is_none() {
                self.move_id = Some(id);
                self.move_origin = (x, y);
                TouchEvent {
                    axes: Some((0.0, 0.0)),
                    ..TouchEvent::default()
                }
            } else {
                TouchEvent::default()
            }
        } else {
            if self.look_id.is_none() {
                self.look_id = Some(id);
                self.look_last = (x, y);
                self.tap = Some(Tap { x, y, t });
            }
            TouchEvent::default()
        }
    }

    /// The finger `id` moved to `(x, y)`; `t` is the event's time (unused —
    /// look deltas are positional). Stick moves report axes; look moves
    /// report the delta since the previous move; anything else is ignored.
    pub fn move_(&mut self, x: f32, y: f32, id: u64, _t: f64) -> TouchEvent {
        if self.move_id == Some(id) {
            let dx = (x - self.move_origin.0) / STICK_RADIUS;
            let dy = (self.move_origin.1 - y) / STICK_RADIUS;
            let len = (dx * dx + dy * dy).sqrt();
            let axes = if len > 1.0 {
                (dx / len, dy / len)
            } else {
                (dx, dy)
            };
            TouchEvent {
                axes: Some(axes),
                ..TouchEvent::default()
            }
        } else if self.look_id == Some(id) {
            let look = (x - self.look_last.0, y - self.look_last.1);
            self.look_last = (x, y);
            TouchEvent {
                look,
                ..TouchEvent::default()
            }
        } else {
            TouchEvent::default()
        }
    }

    /// The finger `id` lifted at `(x, y)` at time `t`. The stick recentres;
    /// a quick, still lift in the look zone is a tap-jump.
    pub fn up(&mut self, x: f32, y: f32, id: u64, t: f64) -> TouchEvent {
        if self.move_id == Some(id) {
            self.move_id = None;
            TouchEvent {
                axes: Some((0.0, 0.0)),
                ..TouchEvent::default()
            }
        } else if self.look_id == Some(id) {
            self.look_id = None;
            self.look_last = (0.0, 0.0);
            let jump = self.tap.is_some_and(|tap| {
                (x - tap.x).hypot(y - tap.y) < TAP_SLOP && (t - tap.t) < TAP_SECONDS
            });
            self.tap = None;
            TouchEvent {
                jump,
                ..TouchEvent::default()
            }
        } else {
            TouchEvent::default()
        }
    }

    /// The system took the finger `id` away (focus loss, gesture takeover):
    /// the same clean-up as a lift, minus the tap-jump.
    pub fn cancel(&mut self, x: f32, y: f32, id: u64, t: f64) -> TouchEvent {
        let mut event = self.up(x, y, id, t);
        event.jump = false;
        event
    }
}

#[cfg(test)]
mod tests {
    use super::{STICK_RADIUS, TAP_SECONDS, TouchEvent, TouchState};

    /// An 800×600 screen: the left half is x < 400.
    fn state() -> TouchState {
        TouchState::new(800.0, 600.0)
    }

    /// 1. The stick maps a drag to normalised axes: 60 px right and 60 px up
    ///    of a 120 px radius is (0.5, 0.5); a move beyond the radius clamps
    ///    to unit length, keeping the direction.
    #[test]
    fn stick_maps_drag_to_normalized_axes() {
        let mut s = state();
        let ev = s.down(100.0, 500.0, 1, 0.0);
        assert_eq!(
            ev,
            TouchEvent {
                axes: Some((0.0, 0.0)),
                ..TouchEvent::default()
            },
            "a fresh stick touch recentres the axes"
        );
        let ev = s.move_(160.0, 440.0, 1, 0.1);
        let (ax, ay) = ev.axes.expect("a stick move reports axes");
        assert!((ax - 0.5).abs() < 1e-3, "axis_x = {ax}, expected 0.5");
        assert!((ay - 0.5).abs() < 1e-3, "axis_y = {ay}, expected 0.5");
        let ev = s.move_(100.0 + 3.0 * STICK_RADIUS, 500.0, 1, 0.2);
        let (ax, ay) = ev.axes.expect("a stick move reports axes");
        assert!((ax - 1.0).abs() < 1e-3, "axis_x = {ax}, expected 1.0");
        assert!(ay.abs() < 1e-3, "axis_y = {ay}, expected 0.0");
    }

    /// 2. Right-half moves accumulate into the mouse delta; the lift ends
    ///    the tracking, so later moves for that id are ignored.
    #[test]
    fn look_drag_accumulates_mouse_delta() {
        let mut s = state();
        let ev = s.down(600.0, 300.0, 2, 0.0);
        assert_eq!(ev, TouchEvent::default());
        let ev = s.move_(610.0, 310.0, 2, 0.1);
        assert_eq!(ev.look, (10.0, 10.0));
        assert_eq!(ev.axes, None, "a look move never touches the stick");
        let ev = s.move_(620.0, 320.0, 2, 0.2);
        assert_eq!(ev.look, (10.0, 10.0));
        let ev = s.up(620.0, 320.0, 2, 0.3);
        assert!(!ev.jump, "a 28 px drag is not a tap");
        let ev = s.move_(700.0, 400.0, 2, 0.4);
        assert_eq!(ev, TouchEvent::default(), "tracking ended with the lift");
    }

    /// 3. A short, still right-half touch is a jump with zero look delta; a
    ///    100 px drag is look with no jump; a slow lift is no jump.
    #[test]
    fn tap_in_look_zone_is_jump_not_look() {
        let mut s = state();
        s.down(600.0, 300.0, 3, 0.0);
        let ev = s.up(605.0, 302.0, 3, 0.1);
        assert!(ev.jump, "a quick still touch in the look zone must jump");
        assert_eq!(ev.look, (0.0, 0.0));
        assert_eq!(ev.axes, None);

        let mut s = state();
        s.down(600.0, 300.0, 4, 0.0);
        let ev = s.move_(700.0, 300.0, 4, 0.1);
        assert_eq!(ev.look, (100.0, 0.0));
        let ev = s.up(700.0, 300.0, 4, 0.2);
        assert!(!ev.jump, "a 100 px drag must not jump");

        let mut s = state();
        s.down(600.0, 300.0, 5, 0.0);
        let ev = s.up(600.0, 300.0, 5, TAP_SECONDS + 0.1);
        assert!(!ev.jump, "a {:.1} s hold must not jump", TAP_SECONDS + 0.1);
    }

    /// 4. Two simultaneous fingers — one per half — drive stick and look
    ///    without cross-talk; lifting one keeps the other; a second finger
    ///    in an already-claimed half is ignored.
    #[test]
    fn multi_touch_tracks_ids_independently() {
        let mut s = state();
        let ev = s.down(100.0, 500.0, 1, 0.0);
        assert_eq!(ev.axes, Some((0.0, 0.0)), "left half: the stick");
        let ev = s.down(600.0, 300.0, 2, 0.0);
        assert_eq!(ev, TouchEvent::default(), "right half: look");
        let ev = s.down(200.0, 550.0, 3, 0.05);
        assert_eq!(
            ev,
            TouchEvent::default(),
            "a second left-half finger is ignored"
        );

        let ev = s.move_(150.0, 450.0, 1, 0.1);
        let (ax, ay) = ev.axes.expect("stick axes");
        assert!((ax - 50.0 / STICK_RADIUS).abs() < 1e-3);
        assert!((ay - 50.0 / STICK_RADIUS).abs() < 1e-3);
        assert_eq!(ev.look, (0.0, 0.0));
        let ev = s.move_(620.0, 320.0, 2, 0.2);
        assert_eq!(ev.look, (20.0, 20.0));
        assert_eq!(ev.axes, None, "a look move must not touch the stick");

        // Lift the look finger: the stick keeps working.
        let ev = s.up(620.0, 320.0, 2, 0.3);
        assert!(!ev.jump);
        let ev = s.move_(160.0, 440.0, 1, 0.4);
        assert_eq!(ev.axes, Some((0.5, 0.5)));

        // Lift the stick finger: axes recentre; the old look id is gone.
        let ev = s.up(160.0, 440.0, 1, 0.5);
        assert_eq!(ev.axes, Some((0.0, 0.0)));
        let ev = s.move_(700.0, 400.0, 2, 0.6);
        assert_eq!(ev, TouchEvent::default());
    }

    /// 5. Lift and cancel both recentre the stick axes to zero.
    #[test]
    fn axes_zero_on_release() {
        let mut s = state();
        s.down(100.0, 500.0, 1, 0.0);
        let ev = s.move_(130.0, 470.0, 1, 0.1);
        assert_eq!(ev.axes, Some((0.25, 0.25)));
        let ev = s.up(130.0, 470.0, 1, 0.2);
        assert_eq!(ev.axes, Some((0.0, 0.0)), "a lift recentres the stick");

        s.down(100.0, 500.0, 2, 0.3);
        s.move_(130.0, 470.0, 2, 0.4);
        let ev = s.cancel(130.0, 470.0, 2, 0.5);
        assert_eq!(ev.axes, Some((0.0, 0.0)), "a cancel recentres the stick");
        assert!(!ev.jump);
    }

    /// A zero-size screen degrades to "everything is look" — no division, no
    /// panic (the guard the Android wiring leans on).
    #[test]
    fn zero_size_screen_degrades_without_panicking() {
        let mut s = TouchState::new(0.0, 0.0);
        let ev = s.down(10.0, 10.0, 1, 0.0);
        assert_eq!(ev, TouchEvent::default());
        let ev = s.move_(40.0, 40.0, 1, 0.1);
        assert_eq!(ev.look, (30.0, 30.0));
        let ev = s.up(40.0, 40.0, 1, 0.2);
        assert!(!ev.jump, "a 42 px drag is not a tap");
    }

    /// Moves and lifts for ids nobody registered are ignored; the registered
    /// finger keeps working.
    #[test]
    fn unknown_ids_are_ignored() {
        let mut s = state();
        s.down(100.0, 500.0, 1, 0.0);
        let ev = s.move_(200.0, 400.0, 9, 0.1);
        assert_eq!(ev, TouchEvent::default());
        let ev = s.up(200.0, 400.0, 9, 0.2);
        assert_eq!(ev, TouchEvent::default());
        let ev = s.move_(150.0, 450.0, 1, 0.3);
        assert_eq!(
            ev.axes,
            Some((50.0 / STICK_RADIUS, 50.0 / STICK_RADIUS)),
            "the registered finger is unaffected"
        );
    }
}
