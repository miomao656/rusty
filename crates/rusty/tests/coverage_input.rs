//! Coverage for `rusty::input`: every key mapping arm, every event arm of
//! `InputMapper::handle`, every `InputState` accessor, text input
//! (`key_with_text` / `InputState::text`), the gamepad
//! `set_gamepad_*` contract, and the engine touch state machine
//! (`rusty::input::touch` + `InputState::apply_touch`).
//!
//! `winit::event::KeyEvent` has a crate-private field, so no external crate can
//! build one. The mapper therefore exposes `InputMapper::key`, and the
//! `KeyboardInput` arm of `handle` delegates to it; this test drives the mapper
//! through that seam and through the event arms winit does let us construct.

use rusty::input::touch::{TouchEvent, TouchState};
use rusty::input::{Button, InputMapper, InputState, Key};
use winit::dpi::PhysicalPosition;
use winit::event::{
    DeviceId, ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent,
};
use winit::keyboard::{Key as WinitKey, NamedKey};

/// Every named key the engine maps, and the engine key it must produce.
fn named_keys() -> Vec<(NamedKey, Key)> {
    vec![
        (NamedKey::Space, Key::Space),
        (NamedKey::Enter, Key::Enter),
        (NamedKey::Tab, Key::Tab),
        (NamedKey::Escape, Key::Escape),
        (NamedKey::Backspace, Key::Backspace),
        (NamedKey::ArrowUp, Key::Up),
        (NamedKey::ArrowDown, Key::Down),
        (NamedKey::ArrowLeft, Key::Left),
        (NamedKey::ArrowRight, Key::Right),
        (NamedKey::Shift, Key::LShift),
        (NamedKey::Control, Key::LControl),
        (NamedKey::Alt, Key::LAlt),
        (NamedKey::F1, Key::F1),
        (NamedKey::F2, Key::F2),
        (NamedKey::F3, Key::F3),
        (NamedKey::F4, Key::F4),
        (NamedKey::F5, Key::F5),
        (NamedKey::F6, Key::F6),
        (NamedKey::F7, Key::F7),
        (NamedKey::F8, Key::F8),
        (NamedKey::F9, Key::F9),
        (NamedKey::F10, Key::F10),
        (NamedKey::F11, Key::F11),
        (NamedKey::F12, Key::F12),
    ]
}

/// Every character the engine maps, and the engine key it must produce.
fn character_keys() -> Vec<(char, Key)> {
    let mut v = Vec::new();
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ".chars() {
        v.push((
            c,
            match c {
                'A' => Key::A,
                'B' => Key::B,
                'C' => Key::C,
                'D' => Key::D,
                'E' => Key::E,
                'F' => Key::F,
                'G' => Key::G,
                'H' => Key::H,
                'I' => Key::I,
                'J' => Key::J,
                'K' => Key::K,
                'L' => Key::L,
                'M' => Key::M,
                'N' => Key::N,
                'O' => Key::O,
                'P' => Key::P,
                'Q' => Key::Q,
                'R' => Key::R,
                'S' => Key::S,
                'T' => Key::T,
                'U' => Key::U,
                'V' => Key::V,
                'W' => Key::W,
                'X' => Key::X,
                'Y' => Key::Y,
                'Z' => Key::Z,
                _ => Key::Unknown,
            },
        ));
    }
    for (c, k) in [
        ('0', Key::Num0),
        ('1', Key::Num1),
        ('2', Key::Num2),
        ('3', Key::Num3),
        ('4', Key::Num4),
        ('5', Key::Num5),
        ('6', Key::Num6),
        ('7', Key::Num7),
        ('8', Key::Num8),
        ('9', Key::Num9),
    ] {
        v.push((c, k));
    }
    v
}

#[test]
fn every_named_key_maps_and_drives_the_state() {
    for (named, expected) in named_keys() {
        let mut m = InputMapper::new();
        m.key(&WinitKey::Named(named), ElementState::Pressed);
        assert!(
            m.state().is_down(expected),
            "{named:?} did not map to {expected:?}"
        );
        assert!(m.state().was_pressed(expected));
        m.key(&WinitKey::Named(named), ElementState::Released);
        assert!(!m.state().is_down(expected));
        assert!(m.state().was_released(expected));
    }
}

#[test]
fn every_character_maps_in_both_cases() {
    for (c, expected) in character_keys() {
        // Lower case exercises the to_ascii_uppercase path.
        let mut m = InputMapper::new();
        m.key(
            &WinitKey::Character(c.to_lowercase().to_string().into()),
            ElementState::Pressed,
        );
        assert!(
            m.state().is_down(expected),
            "{c:?} did not map to {expected:?}"
        );
        // Upper case exercises the same arm from the other direction.
        let mut m2 = InputMapper::new();
        m2.key(
            &WinitKey::Character(c.to_uppercase().to_string().into()),
            ElementState::Pressed,
        );
        assert!(m2.state().is_down(expected));
    }
}

#[test]
fn an_unmapped_key_falls_through_to_unknown() {
    let mut m = InputMapper::new();
    m.key(&WinitKey::Character("~".into()), ElementState::Pressed);
    assert!(m.state().is_down(Key::Unknown));
    m.key(&WinitKey::Named(NamedKey::F13), ElementState::Pressed);
    assert!(m.state().is_down(Key::Unknown));
}

#[test]
fn a_repeated_press_does_not_double_queue() {
    let mut m = InputMapper::new();
    m.key(&WinitKey::Character("w".into()), ElementState::Pressed);
    m.key(&WinitKey::Character("w".into()), ElementState::Pressed);
    assert_eq!(m.state().down.iter().filter(|k| **k == Key::W).count(), 1);
    assert_eq!(
        m.state().pressed.iter().filter(|k| **k == Key::W).count(),
        1
    );
}

#[test]
fn mouse_buttons_track_edges() {
    let mut m = InputMapper::new();
    for (button, expected) in [
        (MouseButton::Left, Button::Left),
        (MouseButton::Right, Button::Right),
        (MouseButton::Middle, Button::Middle),
        (MouseButton::Other(3), Button::Other),
    ] {
        m.handle(&WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state: ElementState::Pressed,
            button,
        });
        assert!(m.state().button_down(expected), "{button:?}");
        assert!(m.state().button_pressed(expected));
        m.handle(&WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state: ElementState::Released,
            button,
        });
        assert!(!m.state().button_down(expected));
    }
}

#[test]
fn a_repeated_button_press_does_not_double_queue() {
    let mut m = InputMapper::new();
    for _ in 0..2 {
        m.handle(&WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state: ElementState::Pressed,
            button: MouseButton::Left,
        });
    }
    assert_eq!(
        m.state()
            .buttons
            .iter()
            .filter(|b| **b == Button::Left)
            .count(),
        1
    );
}

#[test]
fn cursor_movement_accumulates_a_delta_and_resets() {
    let mut m = InputMapper::new();
    let move_to = |x: f64, y: f64| WindowEvent::CursorMoved {
        device_id: DeviceId::dummy(),
        position: PhysicalPosition::new(x, y),
    };
    // The first move establishes the position without a delta.
    m.handle(&move_to(10.0, 10.0));
    assert_eq!(m.state().mouse_delta, (0.0, 0.0));
    m.handle(&move_to(14.0, 7.0));
    assert!((m.state().mouse_delta.0 - 4.0).abs() < 1e-4);
    assert!((m.state().mouse_delta.1 + 3.0).abs() < 1e-4);
    m.handle(&move_to(14.0, 7.0));
    assert!(
        (m.state().mouse_delta.0 - 4.0).abs() < 1e-4,
        "a zero move added delta"
    );
    m.end_frame();
    assert_eq!(m.state().mouse_delta, (0.0, 0.0));
    assert_eq!(
        m.state().mouse_position,
        (14.0, 7.0),
        "position survives the reset"
    );
}

#[test]
fn scroll_accumulates_from_both_delta_forms() {
    let mut m = InputMapper::new();
    m.handle(&WindowEvent::MouseWheel {
        device_id: DeviceId::dummy(),
        delta: MouseScrollDelta::LineDelta(0.0, 1.5),
        phase: TouchPhase::Started,
    });
    assert!((m.state().scroll - 1.5).abs() < 1e-4);
    m.handle(&WindowEvent::MouseWheel {
        device_id: DeviceId::dummy(),
        delta: MouseScrollDelta::PixelDelta(PhysicalPosition::new(0.0, 80.0)),
        phase: TouchPhase::Started,
    });
    assert!((m.state().scroll - 3.5).abs() < 1e-4);
    m.end_frame();
    assert_eq!(m.state().scroll, 0.0);
}

#[test]
fn focus_tracks_both_directions() {
    let mut m = InputMapper::new();
    m.handle(&WindowEvent::Focused(true));
    assert!(m.state().focused);
    m.handle(&WindowEvent::Focused(false));
    assert!(!m.state().focused);
}

#[test]
fn an_ignored_event_leaves_the_state_alone() {
    let mut m = InputMapper::new();
    m.handle(&WindowEvent::Occluded(true));
    m.handle(&WindowEvent::HoveredFileCancelled);
    assert_eq!(m.state().down, [] as [rusty::input::Key; 0]);
    assert_eq!(m.state().buttons, [] as [rusty::input::Button; 0]);
    assert_eq!(m.state().scroll, 0.0);
}

#[test]
fn end_frame_clears_every_edge_but_keeps_the_held_state() {
    let mut m = InputMapper::new();
    m.key(&WinitKey::Character("w".into()), ElementState::Pressed);
    m.handle(&WindowEvent::MouseInput {
        device_id: DeviceId::dummy(),
        state: ElementState::Pressed,
        button: MouseButton::Left,
    });
    m.handle(&WindowEvent::MouseWheel {
        device_id: DeviceId::dummy(),
        delta: MouseScrollDelta::LineDelta(0.0, 1.0),
        phase: TouchPhase::Started,
    });
    m.end_frame();
    assert_eq!(m.state().pressed, [] as [rusty::input::Key; 0]);
    assert_eq!(m.state().released, [] as [rusty::input::Key; 0]);
    assert_eq!(m.state().buttons_pressed, [] as [rusty::input::Button; 0]);
    assert_eq!(m.state().scroll, 0.0);
    assert!(m.state().is_down(Key::W));
    assert!(m.state().button_down(Button::Left));
}

#[test]
fn gamepad_axes_fold_into_the_move_axis() {
    let mut m = InputMapper::new();
    m.set_gamepad_axes(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let (x, y) = m.state().move_axis();
    assert!((x - 1.0).abs() < 1e-6);
    assert!(y.abs() < 1e-6);

    m.set_gamepad_axes(&[0.0; 6]);
    assert_eq!(m.state().move_axis(), (0.0, 0.0));

    // A stick below the dead zone does not move the axis.
    m.set_gamepad_axes(&[0.1, 0.1, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(m.state().move_axis(), (0.0, 0.0));

    m.set_gamepad_axis(0, 0.5);
    m.set_gamepad_axis(1, -0.5);
    let (x, y) = m.state().move_axis();
    assert!(x > 0.0 && y < 0.0);
    // An out-of-range index is ignored rather than panicking.
    m.set_gamepad_axis(99, 1.0);
}

#[test]
fn keyboard_and_stick_combine_and_normalise() {
    let mut m = InputMapper::new();
    m.key(&WinitKey::Character("w".into()), ElementState::Pressed);
    m.key(&WinitKey::Character("d".into()), ElementState::Pressed);
    m.set_gamepad_axes(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let (x, y) = m.state().move_axis();
    let len = x.hypot(y);
    assert!(len <= 1.0 + 1e-6, "length {len}");
    assert!(x > 0.0 && y > 0.0);
}

#[test]
fn state_accessors_round_trip() {
    let mut m = InputMapper::new();
    let s = m.state();
    assert_eq!(s.down, [] as [rusty::input::Key; 0]);
    assert_eq!(s.pressed, [] as [rusty::input::Key; 0]);
    assert_eq!(s.released, [] as [rusty::input::Key; 0]);
    assert_eq!(s.buttons, [] as [rusty::input::Button; 0]);
    assert_eq!(s.buttons_pressed, [] as [rusty::input::Button; 0]);
    assert_eq!(s.mouse_position, (0.0, 0.0));
    assert!(s.text.is_empty());
    assert!(s.gamepad_buttons.is_empty());
    assert!(!s.focused);

    let s2 = m.state_mut();
    s2.down.push(Key::W);
    s2.pressed.push(Key::W);
    s2.released.push(Key::S);
    s2.buttons.push(Button::Left);
    s2.buttons_pressed.push(Button::Right);
    s2.mouse_position = (3.0, 4.0);
    s2.text.push_str("hi");
    s2.gamepad_buttons.push(4);
    s2.focused = true;
    assert!(m.state().is_down(Key::W));
    assert!(m.state().was_pressed(Key::W));
    assert!(m.state().was_released(Key::S));
    assert!(m.state().button_down(Button::Left));
    assert!(m.state().button_pressed(Button::Right));
    assert_eq!(m.state().mouse_position, (3.0, 4.0));
    assert_eq!(m.state().text, "hi");
    assert!(m.state().gamepad_button_down(4));
    assert!(!m.state().gamepad_button_down(5));
    assert!(m.state().focused);
    assert!(!m.state().is_down(Key::A));
}

// ---------------------------------------------------------------------------
// Text input (plan B5): `key_with_text` appends typed text; `key` never does.
// ---------------------------------------------------------------------------

#[test]
fn a_typed_key_appends_its_text() {
    let mut m = InputMapper::new();
    m.key_with_text(
        &WinitKey::Character("a".into()),
        ElementState::Pressed,
        Some("a"),
    );
    assert_eq!(m.state().text, "a");
    assert!(m.state().is_down(Key::A));
    assert!(m.state().was_pressed(Key::A));
}

#[test]
fn no_text_no_append() {
    let mut m = InputMapper::new();
    // None (a control key) and empty text append nothing.
    m.key_with_text(
        &WinitKey::Named(NamedKey::Escape),
        ElementState::Pressed,
        None,
    );
    m.key_with_text(
        &WinitKey::Character("a".into()),
        ElementState::Pressed,
        Some(""),
    );
    // A release never appends, even when text rides along.
    m.key_with_text(
        &WinitKey::Character("b".into()),
        ElementState::Released,
        Some("b"),
    );
    assert_eq!(m.state().text, "");
    assert!(m.state().is_down(Key::A));
}

#[test]
fn two_typed_keys_append_in_order_and_repeat_retypes() {
    let mut m = InputMapper::new();
    m.key_with_text(
        &WinitKey::Character("a".into()),
        ElementState::Pressed,
        Some("a"),
    );
    m.key_with_text(
        &WinitKey::Character("b".into()),
        ElementState::Pressed,
        Some("b"),
    );
    assert_eq!(m.state().text, "ab");
    // Key repeat: the character types again, the pressed edge does not dup.
    m.key_with_text(
        &WinitKey::Character("a".into()),
        ElementState::Pressed,
        Some("a"),
    );
    assert_eq!(m.state().text, "aba");
    assert_eq!(
        m.state().pressed.iter().filter(|k| **k == Key::A).count(),
        1
    );
}

#[test]
fn text_clears_on_end_frame_but_held_key_survives() {
    let mut m = InputMapper::new();
    m.key_with_text(
        &WinitKey::Character("x".into()),
        ElementState::Pressed,
        Some("x"),
    );
    m.end_frame();
    assert_eq!(m.state().text, "");
    assert!(m.state().is_down(Key::X));
    assert!(!m.state().was_pressed(Key::X));
}

#[test]
fn key_without_text_entry_point_never_appends() {
    let mut m = InputMapper::new();
    m.key(&WinitKey::Character("a".into()), ElementState::Pressed);
    assert_eq!(m.state().text, "");
    assert!(m.state().is_down(Key::A));
}

#[test]
fn unmapped_key_text_still_appends() {
    // Punctuation maps to Key::Unknown, but the character still types.
    let mut m = InputMapper::new();
    m.key_with_text(
        &WinitKey::Character("~".into()),
        ElementState::Pressed,
        Some("~"),
    );
    assert_eq!(m.state().text, "~");
    assert!(m.state().is_down(Key::Unknown));
}

// ---------------------------------------------------------------------------
// Gamepad buttons (plan B8): held set, toggle, bulk replace; survives
// end_frame (held state, not an edge).
// ---------------------------------------------------------------------------

#[test]
fn gamepad_buttons_are_held_across_end_frame_and_toggle() {
    let mut m = InputMapper::new();
    m.set_gamepad_button(0, true);
    m.set_gamepad_button(2, true);
    // Re-pressing a held button does not duplicate it.
    m.set_gamepad_button(0, true);
    assert_eq!(m.state().gamepad_buttons, [0, 2]);
    assert!(m.state().gamepad_button_down(0));
    assert!(m.state().gamepad_button_down(2));
    assert!(!m.state().gamepad_button_down(1));
    m.end_frame();
    assert_eq!(
        m.state().gamepad_buttons,
        [0, 2],
        "held gamepad buttons survive end_frame"
    );
    m.set_gamepad_button(0, false);
    assert_eq!(m.state().gamepad_buttons, [2]);
    assert!(!m.state().gamepad_button_down(0));
    // Releasing an unheld button is a no-op, not a panic.
    m.set_gamepad_button(9, false);
    assert_eq!(m.state().gamepad_buttons, [2]);
}

#[test]
fn gamepad_buttons_bulk_replace_dedupes_and_survives_end_frame() {
    let mut m = InputMapper::new();
    m.set_gamepad_buttons(&[3, 1, 3]);
    assert_eq!(m.state().gamepad_buttons, [3, 1]);
    m.end_frame();
    assert_eq!(m.state().gamepad_buttons, [3, 1]);
    m.set_gamepad_buttons(&[]);
    assert!(m.state().gamepad_buttons.is_empty());
}

#[test]
fn gamepad_axes_survive_end_frame() {
    let mut m = InputMapper::new();
    m.set_gamepad_axes(&[0.25, -0.5, 0.0, 0.0, 1.0, 0.0]);
    m.end_frame();
    assert_eq!(m.state().gamepad_axes, [0.25, -0.5, 0.0, 0.0, 1.0, 0.0]);
}

// ---------------------------------------------------------------------------
// Touch (plan B8): the state machine lives in the engine now; apply_touch
// is the wiring walk uses. (The machine's own unit tests moved with it
// into `rusty::input::touch`.)
// ---------------------------------------------------------------------------

#[test]
fn apply_touch_folds_axes_look_and_jump() {
    let mut s = InputState::default();
    s.apply_touch(&TouchEvent {
        axes: Some((0.5, -0.25)),
        look: (10.0, 20.0),
        jump: true,
    });
    assert!((s.gamepad_axes[0] - 0.5).abs() < 1e-6);
    assert!((s.gamepad_axes[1] + 0.25).abs() < 1e-6);
    assert_eq!(s.mouse_delta, (10.0, 20.0));
    assert_eq!(s.pressed, [Key::Space]);
    assert!(s.was_pressed(Key::Space));

    // A look-only event leaves the stick axes alone and adds no edge.
    s.apply_touch(&TouchEvent {
        axes: None,
        look: (1.0, 2.0),
        jump: false,
    });
    assert!((s.gamepad_axes[0] - 0.5).abs() < 1e-6);
    assert_eq!(s.mouse_delta, (11.0, 22.0));
    assert_eq!(s.pressed, [Key::Space], "no second jump edge");
}

#[test]
fn engine_touch_machine_drives_apply_touch_end_to_end() {
    // 800x600: left half stick, right half look/tap — via the public path.
    let mut touch = TouchState::new(800.0, 600.0);
    let mut s = InputState::default();
    s.apply_touch(&touch.down(100.0, 500.0, 1, 0.0));
    s.apply_touch(&touch.move_(160.0, 440.0, 1, 0.1));
    assert_eq!(s.gamepad_axes[0], 0.5);
    assert_eq!(s.gamepad_axes[1], 0.5);
    let (x, y) = s.move_axis();
    assert!((x - 0.5).abs() < 1e-6 && (y - 0.5).abs() < 1e-6);
    // Stick lift recentres through the same folding.
    s.apply_touch(&touch.up(160.0, 440.0, 1, 0.2));
    assert_eq!(s.gamepad_axes[0], 0.0);
    // A quick right-half tap is a jump edge, with no look delta.
    s.apply_touch(&touch.down(600.0, 300.0, 2, 0.0));
    s.apply_touch(&touch.up(605.0, 302.0, 2, 0.1));
    assert!(s.was_pressed(Key::Space));
    assert_eq!(s.mouse_delta, (0.0, 0.0));
}
