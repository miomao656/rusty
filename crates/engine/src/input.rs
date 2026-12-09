//! Input: keyboard, mouse and gamepad state, sampled once per frame.

use winit::event::{ElementState, MouseButton, MouseScrollDelta, VirtualKeyCode, WindowEvent};

/// A keyboard key the engine cares about, mapped from winit's virtual codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
    Num0, Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9,
    Space, Enter, Escape, Tab, Backspace, LShift, RShift, LControl, RControl,
    LAlt, RAlt, Up, Down, Left, Right, F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,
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

    /// Clear the per-frame edge lists and the accumulators.
    pub fn end_frame(&mut self) {
        self.pressed.clear();
        self.released.clear();
        self.buttons_pressed.clear();
        self.mouse_delta = (0.0, 0.0);
        self.scroll = 0.0;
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
                if let Some(key) = map_key(&event.logical_key) {
                    match event.state {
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
            WindowEvent::KeyboardFocusLost => self.state.focused = false,
            _ => {}
        }
    }

    /// Poll connected gamepads through winit and fold them into the state.
    pub fn poll_gamepads(&mut self, events: &winit::event_loop::EventLoop<()>) {
        use winit::event_loop::EventLoopWindowTarget;
        let _ = events;
        // winit exposes gamepads through the window target; the axes are read
        // by the application that owns the event loop and pushed here.
    }

    /// Push a gamepad axis reading from the application's own poll.
    pub fn set_gamepad_axis(&mut self, index: usize, value: f32) {
        if index < self.state.gamepad_axes.len() {
            self.state.gamepad_axes[index] = value;
        }
    }

    /// Clear the per-frame edges. Call after the systems have run.
    pub fn end_frame(&mut self) {
        self.state.end_frame();
    }
}

/// Map a winit logical key to the engine's key set.
fn map_key(key: &winit::keyboard::Key) -> Option<Key> {
    use winit::keyboard::{Key, NamedKey};
    match key {
        Key::Named(NamedKey::Space) => Some(Key::Space),
        Key::Named(NamedKey::Enter) => Some(Key::Enter),
        Key::Named(NamedKey::Tab) => Some(Key::Tab),
        Key::Named(NamedKey::Escape) => Some(Key::Escape),
        Key::Named(NamedKey::Backspace) => Some(Key::Backspace),
        Key::Named(NamedKey::ArrowUp) => Some(Key::Up),
        Key::Named(NamedKey::ArrowDown) => Some(Key::Down),
        Key::Named(NamedKey::ArrowLeft) => Some(Key::Left),
        Key::Named(NamedKey::ArrowRight) => Some(Key::Right),
        Key::Named(NamedKey::Shift) => Some(Key::LShift),
        Key::Named(NamedKey::Control) => Some(Key::LControl),
        Key::Named(NamedKey::Alt) => Some(Key::LAlt),
        Key::Named(NamedKey::F(1)) => Some(Key::F1),
        Key::Named(NamedKey::F(2)) => Some(Key::F2),
        Key::Named(NamedKey::F(3)) => Some(Key::F3),
        Key::Named(NamedKey::F(4)) => Some(Key::F4),
        Key::Named(NamedKey::F(5)) => Some(Key::F5),
        Key::Named(NamedKey::F(6)) => Some(Key::F6),
        Key::Named(NamedKey::F(7)) => Some(Key::F7),
        Key::Named(NamedKey::F(8)) => Some(Key::F8),
        Key::Named(NamedKey::F(9)) => Some(Key::F9),
        Key::Named(NamedKey::F(10)) => Some(Key::F10),
        Key::Named(NamedKey::F(11)) => Some(Key::F11),
        Key::Named(NamedKey::F(12)) => Some(Key::F12),
        Key::Character(c) => {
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

/// Map a winit virtual key code, for callers still on the old API.
pub fn map_virtual_code(code: VirtualKeyCode) -> Option<Key> {
    use VirtualKeyCode::*;
    Some(match code {
        A => Key::A, B => Key::B, C => Key::C, D => Key::D, E => Key::E, F => Key::F,
        G => Key::G, H => Key::H, I => Key::I, J => Key::J, K => Key::K, L => Key::L,
        M => Key::M, N => Key::N, O => Key::O, P => Key::P, Q => Key::Q, R => Key::R,
        S => Key::S, T => Key::T, U => Key::U, V => Key::V, W => Key::W, X => Key::X,
        Y => Key::Y, Z => Key::Z,
        Key1 => Key::Num1, Key2 => Key::Num2, Key3 => Key::Num3, Key4 => Key::Num4,
        Key5 => Key::Num5, Key6 => Key::Num6, Key7 => Key::Num7, Key8 => Key::Num8,
        Key9 => Key::Num9, Key0 => Key::Num0,
        Space => Key::Space, Return => Key::Enter, Escape => Key::Escape, Tab => Key::Tab,
        Back => Key::Backspace, LShift => Key::LShift, RShift => Key::RShift,
        LControl => Key::LControl, RControl => Key::RControl,
        LMenu => Key::LAlt, RMenu => Key::RAlt,
        Up => Key::Up, Down => Key::Down, Left => Key::Left, Right => Key::Right,
        F1 => Key::F1, F2 => Key::F2, F3 => Key::F3, F4 => Key::F4, F5 => Key::F5,
        F6 => Key::F6, F7 => Key::F7, F8 => Key::F8, F9 => Key::F9, F10 => Key::F10,
        F11 => Key::F11, F12 => Key::F12,
        _ => Key::Unknown,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn press_and_release_edges() {
        let mut m = InputMapper::new();
        let key = winit::keyboard::Key::Character("w".into());
        m.handle(&WindowEvent::KeyboardInput {
            device_id: winit::event::DeviceId::NULL,
            is_synthetic: false,
            event: winit::event::KeyEvent {
                logical_key: key.clone(),
                native_key_code: None,
                state: ElementState::Pressed,
                text: None,
                location: winit::keyboard::KeyLocation::Standard,
                repeat: false,
                modifiers: winit::keyboard::Modifiers::empty(),
            },
        });
        assert!(m.state().is_down(Key::W));
        assert!(m.state().was_pressed(Key::W));
        m.handle(&WindowEvent::KeyboardInput {
            device_id: winit::event::DeviceId::NULL,
            is_synthetic: false,
            event: winit::event::KeyEvent {
                logical_key: key,
                native_key_code: None,
                state: ElementState::Released,
                text: None,
                location: winit::keyboard::KeyLocation::Standard,
                repeat: false,
                modifiers: winit::keyboard::Modifiers::empty(),
            },
        });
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
        assert!((x * x + y * y - 0.5).abs() < 1e-6, "length {}", (x*x+y*y).sqrt());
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
            device_id: winit::event::DeviceId::NULL,
            position: pos(10.0, 10.0),
        });
        m.handle(&WindowEvent::CursorMoved {
            device_id: winit::event::DeviceId::NULL,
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
            device_id: winit::event::DeviceId::NULL,
            state: ElementState::Pressed,
            button: MouseButton::Left,
        });
        assert!(m.state().button_down(Button::Left));
        assert!(m.state().button_pressed(Button::Left));
        m.handle(&WindowEvent::MouseInput {
            device_id: winit::event::DeviceId::NULL,
            state: ElementState::Released,
            button: MouseButton::Left,
        });
        assert!(!m.state().button_down(Button::Left));
    }

    #[test]
    fn virtual_codes_map() {
        assert_eq!(map_virtual_code(VirtualKeyCode::W), Some(Key::W));
        assert_eq!(map_virtual_code(VirtualKeyCode::F12), Some(Key::F12));
        assert_eq!(map_virtual_code(VirtualKeyCode::Snapshot), Some(Key::Unknown));
    }
}