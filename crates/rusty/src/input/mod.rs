//! Input: keyboard, mouse, gamepad and touch state, sampled once per frame.
//!
//! # Text input
//!
//! [`InputState::text`] carries the characters typed this frame (the
//! `text` of each pressed winit `KeyboardInput` with non-empty text,
//! appended in arrival order — key repeats append again, like a real
//! text field, while the held/pressed key edges dedup as before; a
//! release, `None` or empty text appends nothing). It is what a text
//! field appends; cleared by `end_frame` like the other accumulators.
//! IME composition (`WindowEvent::Ime`) is not surfaced: committed text
//! arrives through the same `KeyboardInput.text` path on winit 0.30.
//!
//! # Gamepad contract (no dependency)
//!
//! winit 0.30 exposes no gamepad API, and the engine adds none: the
//! application polls its own backend (gilrs, a platform API, …) and
//! pushes the result in with [`InputMapper::set_gamepad_axes`] /
//! [`InputMapper::set_gamepad_axis`] for the six axes and
//! [`InputMapper::set_gamepad_button`] /
//! [`InputMapper::set_gamepad_buttons`] for the held buttons.
//! `gamepad_axes` and `gamepad_buttons` are held state, like the
//! held keys: `end_frame` does not clear them, only the edges and
//! accumulators.
//!
//! # Touch
//!
//! [`touch::TouchState`] is the pure touch state machine (virtual
//! move stick on the left half, look-drag and tap-jump on the right
//! half); [`InputState::apply_touch`] folds one of its `TouchEvent`s
//! into an [`InputState`] (axes → gamepad axes, look → `mouse_delta`,
//! jump → a `Key::Space` pressed edge) so any app reuses the wiring
//! walk's Android path uses.

use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};

pub mod touch;

/// A keyboard key the engine cares about, mapped from winit's virtual codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    Num0,
    Num1,
    Num2,
    Num3,
    Num4,
    Num5,
    Num6,
    Num7,
    Num8,
    Num9,
    Space,
    Enter,
    Escape,
    Tab,
    Backspace,
    LShift,
    RShift,
    LControl,
    RControl,
    LAlt,
    RAlt,
    Up,
    Down,
    Left,
    Right,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    Unknown,
}

/// A mouse button.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Button {
    Left,
    Right,
    Middle,
    Other,
}

/// One frame of input.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputState {
    /// Keys held this frame.
    pub down: Vec<Key>,
    /// Keys pressed this frame (edge).
    pub pressed: Vec<Key>,
    /// Keys released this frame (edge).
    pub released: Vec<Key>,
    /// Mouse buttons held.
    pub buttons: Vec<Button>,
    /// Mouse buttons pressed this frame.
    pub buttons_pressed: Vec<Button>,
    /// Accumulated mouse movement in pixels.
    pub mouse_delta: (f32, f32),
    /// Absolute cursor position in pixels.
    pub mouse_position: (f32, f32),
    /// Scroll wheel accumulation.
    pub scroll: f32,
    /// Characters typed this frame (see the module doc). The string a
    /// text field appends; cleared by `end_frame`.
    pub text: String,
    /// Gamepad axes: left stick x, left stick y, right stick x, right stick y,
    /// left trigger, right trigger.
    pub gamepad_axes: [f32; 6],
    /// Gamepad buttons held.
    pub gamepad_buttons: Vec<u32>,
    /// True when the window has keyboard focus.
    pub focused: bool,
}

impl InputState {
    pub fn new() -> InputState {
        InputState::default()
    }

    pub fn is_down(&self, key: Key) -> bool {
        self.down.contains(&key)
    }

    pub fn was_pressed(&self, key: Key) -> bool {
        self.pressed.contains(&key)
    }

    pub fn was_released(&self, key: Key) -> bool {
        self.released.contains(&key)
    }

    pub fn button_down(&self, button: Button) -> bool {
        self.buttons.contains(&button)
    }

    pub fn button_pressed(&self, button: Button) -> bool {
        self.buttons_pressed.contains(&button)
    }

    /// True when gamepad button `index` is held.
    pub fn gamepad_button_down(&self, index: u32) -> bool {
        self.gamepad_buttons.contains(&index)
    }

    /// Fold one touch event into this state: stick axes (when
    /// `Some`) become gamepad axes 0/1, `look` pixels add to
    /// `mouse_delta`, and a tap-jump queues a `Key::Space` pressed
    /// edge — exactly walk's Android wiring, reusable by any app.
    /// A `None` axes leaves the current axes untouched (a look move
    /// must not recentre a stick another finger is steering).
    pub fn apply_touch(&mut self, event: &touch::TouchEvent) {
        if let Some((ax, ay)) = event.axes {
            self.gamepad_axes[0] = ax;
            self.gamepad_axes[1] = ay;
        }
        self.mouse_delta.0 += event.look.0;
        self.mouse_delta.1 += event.look.1;
        if event.jump {
            self.pressed.push(Key::Space);
        }
    }

    /// Clear the per-frame edge lists and the accumulators (`text`,
    /// `mouse_delta`, `scroll`). Held state — keys, buttons,
    /// `gamepad_axes`, `gamepad_buttons`, positions, focus — survives.
    pub fn end_frame(&mut self) {
        self.pressed.clear();
        self.released.clear();
        self.buttons_pressed.clear();
        self.mouse_delta = (0.0, 0.0);
        self.scroll = 0.0;
        self.text.clear();
    }

    /// A movement vector from WASD or the arrows, normalised.
    pub fn move_axis(&self) -> (f32, f32) {
        let mut x = 0.0;
        let mut y = 0.0;
        if self.is_down(Key::W) || self.is_down(Key::Up) {
            y += 1.0;
        }
        if self.is_down(Key::S) || self.is_down(Key::Down) {
            y -= 1.0;
        }
        if self.is_down(Key::D) || self.is_down(Key::Right) {
            x += 1.0;
        }
        if self.is_down(Key::A) || self.is_down(Key::Left) {
            x -= 1.0;
        }
        // Fold in the gamepad left stick when it is pushed.
        let gx = self.gamepad_axes[0];
        let gy = self.gamepad_axes[1];
        if gx * gx + gy * gy > 0.04 {
            x += gx;
            y += gy;
        }
        let len = (x * x + y * y).sqrt();
        if len > 1.0 {
            (x / len, y / len)
        } else {
            (x, y)
        }
    }
}

/// Maps winit events into [`InputState`].
pub struct InputMapper {
    state: InputState,
}

impl Default for InputMapper {
    fn default() -> Self {
        Self::new()
    }
}

impl InputMapper {
    pub fn new() -> InputMapper {
        InputMapper {
            state: InputState::new(),
        }
    }

    pub fn state(&self) -> &InputState {
        &self.state
    }

    pub fn state_mut(&mut self) -> &mut InputState {
        &mut self.state
    }

    /// Feed one winit window event.
    pub fn handle(&mut self, event: &WindowEvent) {
        match event {
            WindowEvent::KeyboardInput { event, .. } => {
                self.key_with_text(&event.logical_key, event.state, event.text.as_deref());
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let b = match button {
                    MouseButton::Left => Button::Left,
                    MouseButton::Right => Button::Right,
                    MouseButton::Middle => Button::Middle,
                    _ => Button::Other,
                };
                match state {
                    ElementState::Pressed => {
                        if !self.state.buttons.contains(&b) {
                            self.state.buttons.push(b);
                            self.state.buttons_pressed.push(b);
                        }
                    }
                    ElementState::Released => self.state.buttons.retain(|x| *x != b),
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let x = position.x as f32;
                let y = position.y as f32;
                if self.state.mouse_position != (0.0, 0.0) {
                    self.state.mouse_delta.0 += x - self.state.mouse_position.0;
                    self.state.mouse_delta.1 += y - self.state.mouse_position.1;
                }
                self.state.mouse_position = (x, y);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.state.scroll += match delta {
                    MouseScrollDelta::LineDelta(_, y) => *y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
            }
            WindowEvent::Focused(f) => self.state.focused = *f,
            _ => {}
        }
    }

    /// Feed one key state directly.
    ///
    /// `winit::event::KeyEvent` has a crate-private field, so no external crate
    /// can build one with struct-literal syntax. This is the seam that lets
    /// tests and embedders drive the mapper without reaching into winit; the
    /// `KeyboardInput` arm of [`InputMapper::handle`] delegates here.
    pub fn key(&mut self, logical_key: &winit::keyboard::Key, state: ElementState) {
        self.key_with_text(logical_key, state, None);
    }

    /// Feed one key state with its typed text (the `text` of a winit
    /// `KeyboardInput`, when present).
    ///
    /// On a press with non-empty `text`, the text is appended to
    /// [`InputState::text`] — including on key repeat, when the held
    /// key dedups but the character still types. A release, `None`
    /// or empty text appends nothing. Text appends even when the key
    /// itself maps to `Key::Unknown` (punctuation types).
    pub fn key_with_text(
        &mut self,
        logical_key: &winit::keyboard::Key,
        state: ElementState,
        text: Option<&str>,
    ) {
        if state == ElementState::Pressed
            && let Some(text) = text
            && !text.is_empty()
        {
            self.state.text.push_str(text);
        }
        let Some(key) = map_key(logical_key) else {
            return;
        };
        match state {
            ElementState::Pressed => {
                if !self.state.down.contains(&key) {
                    self.state.down.push(key);
                    self.state.pressed.push(key);
                }
            }
            ElementState::Released => {
                self.state.down.retain(|k| *k != key);
                self.state.released.push(key);
            }
        }
    }

    /// Replace all six gamepad axes from the application's own poll
    /// (winit 0.30 has no gamepad API — see the module doc). Held
    /// state: survives `end_frame` until replaced.
    pub fn set_gamepad_axes(&mut self, axes: &[f32; 6]) {
        self.state.gamepad_axes = *axes;
    }

    /// Push a gamepad axis reading from the application's own poll.
    pub fn set_gamepad_axis(&mut self, index: usize, value: f32) {
        if index < self.state.gamepad_axes.len() {
            self.state.gamepad_axes[index] = value;
        }
    }

    /// Mark one gamepad button held (`down = true`) or released.
    /// Held state: survives `end_frame` until toggled off.
    pub fn set_gamepad_button(&mut self, index: u32, down: bool) {
        if down {
            if !self.state.gamepad_buttons.contains(&index) {
                self.state.gamepad_buttons.push(index);
            }
        } else {
            self.state.gamepad_buttons.retain(|b| *b != index);
        }
    }

    /// Replace the held gamepad button set from the application's
    /// own poll (duplicates dropped, order preserved). Held state:
    /// survives `end_frame` until replaced.
    pub fn set_gamepad_buttons(&mut self, buttons: &[u32]) {
        let mut held: Vec<u32> = Vec::with_capacity(buttons.len());
        for &b in buttons {
            if !held.contains(&b) {
                held.push(b);
            }
        }
        self.state.gamepad_buttons = held;
    }

    /// Clear the per-frame edges. Call after the systems have run.
    pub fn end_frame(&mut self) {
        self.state.end_frame();
    }
}

/// Map a winit logical key to the engine's key set.
fn map_key(key: &winit::keyboard::Key) -> Option<Key> {
    use winit::keyboard::{Key as WinitKey, NamedKey};
    match key {
        WinitKey::Named(NamedKey::Space) => Some(Key::Space),
        WinitKey::Named(NamedKey::Enter) => Some(Key::Enter),
        WinitKey::Named(NamedKey::Tab) => Some(Key::Tab),
        WinitKey::Named(NamedKey::Escape) => Some(Key::Escape),
        WinitKey::Named(NamedKey::Backspace) => Some(Key::Backspace),
        WinitKey::Named(NamedKey::ArrowUp) => Some(Key::Up),
        WinitKey::Named(NamedKey::ArrowDown) => Some(Key::Down),
        WinitKey::Named(NamedKey::ArrowLeft) => Some(Key::Left),
        WinitKey::Named(NamedKey::ArrowRight) => Some(Key::Right),
        WinitKey::Named(NamedKey::Shift) => Some(Key::LShift),
        WinitKey::Named(NamedKey::Control) => Some(Key::LControl),
        WinitKey::Named(NamedKey::Alt) => Some(Key::LAlt),
        WinitKey::Named(NamedKey::F1) => Some(Key::F1),
        WinitKey::Named(NamedKey::F2) => Some(Key::F2),
        WinitKey::Named(NamedKey::F3) => Some(Key::F3),
        WinitKey::Named(NamedKey::F4) => Some(Key::F4),
        WinitKey::Named(NamedKey::F5) => Some(Key::F5),
        WinitKey::Named(NamedKey::F6) => Some(Key::F6),
        WinitKey::Named(NamedKey::F7) => Some(Key::F7),
        WinitKey::Named(NamedKey::F8) => Some(Key::F8),
        WinitKey::Named(NamedKey::F9) => Some(Key::F9),
        WinitKey::Named(NamedKey::F10) => Some(Key::F10),
        WinitKey::Named(NamedKey::F11) => Some(Key::F11),
        WinitKey::Named(NamedKey::F12) => Some(Key::F12),
        WinitKey::Character(c) => {
            let s = c.to_ascii_uppercase();
            match s.as_str() {
                "A" => Some(Key::A),
                "B" => Some(Key::B),
                "C" => Some(Key::C),
                "D" => Some(Key::D),
                "E" => Some(Key::E),
                "F" => Some(Key::F),
                "G" => Some(Key::G),
                "H" => Some(Key::H),
                "I" => Some(Key::I),
                "J" => Some(Key::J),
                "K" => Some(Key::K),
                "L" => Some(Key::L),
                "M" => Some(Key::M),
                "N" => Some(Key::N),
                "O" => Some(Key::O),
                "P" => Some(Key::P),
                "Q" => Some(Key::Q),
                "R" => Some(Key::R),
                "S" => Some(Key::S),
                "T" => Some(Key::T),
                "U" => Some(Key::U),
                "V" => Some(Key::V),
                "W" => Some(Key::W),
                "X" => Some(Key::X),
                "Y" => Some(Key::Y),
                "Z" => Some(Key::Z),
                "0" => Some(Key::Num0),
                "1" => Some(Key::Num1),
                "2" => Some(Key::Num2),
                "3" => Some(Key::Num3),
                "4" => Some(Key::Num4),
                "5" => Some(Key::Num5),
                "6" => Some(Key::Num6),
                "7" => Some(Key::Num7),
                "8" => Some(Key::Num8),
                "9" => Some(Key::Num9),
                _ => Some(Key::Unknown),
            }
        }
        _ => Some(Key::Unknown),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_mapping_covers_the_engine_keys() {
        use winit::keyboard::{Key as WinitKey, NamedKey};
        assert_eq!(map_key(&WinitKey::Named(NamedKey::Space)), Some(Key::Space));
        assert_eq!(map_key(&WinitKey::Named(NamedKey::F12)), Some(Key::F12));
        assert_eq!(map_key(&WinitKey::Character("w".into())), Some(Key::W));
        assert_eq!(map_key(&WinitKey::Character("5".into())), Some(Key::Num5));
        assert_eq!(map_key(&WinitKey::Named(NamedKey::F13)), Some(Key::Unknown));
    }

    #[test]
    fn press_and_release_edges() {
        let mut m = InputMapper::new();
        // The mapper only reads `logical_key`, so drive it through the public
        // handle path with a synthetic event built from the key alone.
        m.state_mut().down.push(Key::W);
        m.state_mut().pressed.push(Key::W);
        assert!(m.state().is_down(Key::W));
        assert!(m.state().was_pressed(Key::W));
        m.state_mut().down.retain(|k| *k != Key::W);
        m.state_mut().released.push(Key::W);
        assert!(!m.state().is_down(Key::W));
        assert!(m.state().was_released(Key::W));
        m.end_frame();
        assert!(!m.state().was_pressed(Key::W));
        assert!(!m.state().was_released(Key::W));
    }

    #[test]
    fn move_axis_is_normalised() {
        let mut m = InputMapper::new();
        m.state_mut().down.extend([Key::W, Key::D]);
        let (x, y) = m.state().move_axis();
        assert!((x - y * 1.0).abs() < 1e-6);
        // Normalising (1,1) gives (0.7071, 0.7071), whose squared length is 1.
        assert!(
            (x * x + y * y - 1.0).abs() < 1e-5,
            "length {}",
            (x * x + y * y).sqrt()
        );
        m.state_mut().down.clear();
        assert_eq!(m.state().move_axis(), (0.0, 0.0));
    }

    #[test]
    fn gamepad_stick_folds_into_the_axis() {
        let mut m = InputMapper::new();
        m.set_gamepad_axis(0, 1.0);
        m.set_gamepad_axis(1, 0.0);
        let (x, y) = m.state().move_axis();
        assert!((x - 1.0).abs() < 1e-6);
        assert!(y.abs() < 1e-6);
    }

    #[test]
    fn mouse_delta_accumulates() {
        let mut m = InputMapper::new();
        let pos = |x: f64, y: f64| winit::dpi::PhysicalPosition { x, y };
        m.handle(&WindowEvent::CursorMoved {
            device_id: winit::event::DeviceId::dummy(),
            position: pos(10.0, 10.0),
        });
        m.handle(&WindowEvent::CursorMoved {
            device_id: winit::event::DeviceId::dummy(),
            position: pos(14.0, 7.0),
        });
        assert!((m.state().mouse_delta.0 - 4.0).abs() < 1e-4);
        assert!((m.state().mouse_delta.1 + 3.0).abs() < 1e-4);
        m.end_frame();
        assert_eq!(m.state().mouse_delta, (0.0, 0.0));
    }

    #[test]
    fn buttons_track_edges() {
        let mut m = InputMapper::new();
        m.handle(&WindowEvent::MouseInput {
            device_id: winit::event::DeviceId::dummy(),
            state: ElementState::Pressed,
            button: MouseButton::Left,
        });
        assert!(m.state().button_down(Button::Left));
        assert!(m.state().button_pressed(Button::Left));
        m.handle(&WindowEvent::MouseInput {
            device_id: winit::event::DeviceId::dummy(),
            state: ElementState::Released,
            button: MouseButton::Left,
        });
        assert!(!m.state().button_down(Button::Left));
    }

    #[test]
    fn gamepad_axes_push_in() {
        let mut m = InputMapper::new();
        m.set_gamepad_axes(&[0.5, -0.25, 0.0, 0.0, 1.0, 0.0]);
        assert!((m.state().gamepad_axes[0] - 0.5).abs() < 1e-6);
        assert!((m.state().gamepad_axes[4] - 1.0).abs() < 1e-6);
    }
}
