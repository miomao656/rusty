//! Integration coverage for the window policy (plan §B10/§A7): the swapchain
//! present mode behind the vsync row, borderless-fullscreen state, cursor
//! capture state, and `Engine::apply_video_settings`.
//!
//! Honest limits: these tests run headless (no window, no surface), so the
//! surface-caps branch of `Gpu::set_present_mode` — rejecting an explicit
//! mode the surface does not list — is NOT exercised here; no test covers it
//! today (the engine's tests never create a window). The always-accepted
//! set (`AutoVsync`/`AutoNoVsync`/`Fifo`), the headless store-and-track
//! behavior, and the settings wiring are what is pinned below. The MSAA row
//! is asserted registry-only (the renderer stays at a fixed 4x), matching
//! the documented follow-up.

use rusty::engine::Engine;
use rusty::settings::{SettingValue, Settings, SettingsRegistry};

/// Serialise GPU device creation across this test binary (the crate's own
/// lock is `#[cfg(test)]`, so integration tests keep their own).
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A small offscreen engine.
fn engine() -> Engine {
    let _gpu = gpu_lock();
    Engine::new(None, None, 64, 48, 1.0 / 60.0, 1)
}

#[test]
fn window_policy_defaults_match_the_old_hardcoded_behavior() {
    let e = engine();
    assert_eq!(e.gpu.present_mode, wgpu::PresentMode::Fifo);
    assert_eq!(e.renderer.gpu.present_mode, wgpu::PresentMode::Fifo);
    assert!(!e.fullscreen);
    assert!(!e.cursor_captured);
    assert!(e.window.is_none(), "this suite is headless by construction");
}

#[test]
fn set_vsync_toggles_the_present_mode_on_both_gpus() {
    let mut e = engine();
    assert!(e.set_vsync(false), "vsync off must be accepted");
    assert_eq!(e.gpu.present_mode, wgpu::PresentMode::AutoNoVsync);
    assert_eq!(
        e.renderer.gpu.present_mode,
        wgpu::PresentMode::AutoNoVsync,
        "the surface-owning gpu did not follow"
    );
    assert!(e.set_vsync(true));
    assert_eq!(e.gpu.present_mode, wgpu::PresentMode::Fifo);
    assert_eq!(e.renderer.gpu.present_mode, wgpu::PresentMode::Fifo);
}

#[test]
fn set_present_mode_headless_stores_without_a_surface() {
    let mut e = engine();
    // No surface: the mode is stored and true returned (nothing to configure).
    assert!(e.gpu.set_present_mode(wgpu::PresentMode::Mailbox));
    assert_eq!(e.gpu.present_mode, wgpu::PresentMode::Mailbox);
    assert!(e.gpu.set_present_mode(wgpu::PresentMode::FifoRelaxed));
    assert_eq!(e.gpu.present_mode, wgpu::PresentMode::FifoRelaxed);
    assert!(e.gpu.set_present_mode(wgpu::PresentMode::Fifo));
    assert_eq!(e.gpu.present_mode, wgpu::PresentMode::Fifo);
}

#[test]
fn fullscreen_and_cursor_track_state_headless_without_panicking() {
    let mut e = engine();
    // Headless: no window to update (false), but the state still tracks.
    assert!(!e.set_fullscreen(true));
    assert!(e.fullscreen);
    assert!(!e.set_fullscreen(false));
    assert!(!e.fullscreen);

    assert!(!e.set_cursor_captured(true));
    assert!(e.cursor_captured);
    assert!(!e.set_cursor_captured(false));
    assert!(!e.cursor_captured);
}

#[test]
fn apply_video_settings_drives_vsync_and_fullscreen_from_the_registry() {
    let mut e = engine();
    let mut settings = Settings::default();
    assert!(
        settings
            .registry
            .set("video.vsync", SettingValue::Bool(false))
    );
    assert!(
        settings
            .registry
            .set("video.fullscreen", SettingValue::Bool(true))
    );
    e.apply_video_settings(&settings);
    assert_eq!(e.gpu.present_mode, wgpu::PresentMode::AutoNoVsync);
    assert_eq!(e.renderer.gpu.present_mode, wgpu::PresentMode::AutoNoVsync);
    assert!(e.fullscreen);

    // The defaults (vsync on, fullscreen off) drive it back.
    let defaults = Settings::default();
    e.apply_video_settings(&defaults);
    assert_eq!(e.gpu.present_mode, wgpu::PresentMode::Fifo);
    assert!(!e.fullscreen);
}

#[test]
fn apply_video_settings_leaves_the_msaa_row_unapplied() {
    let mut e = engine();
    let mut settings = Settings::default();
    // Request MSAA off; the renderer is fixed at 4x, so nothing may move.
    assert!(settings.registry.set("video.msaa", SettingValue::Choice(0)));
    assert_eq!(settings.video().expect("video page").msaa, 1);
    e.apply_video_settings(&settings);
    assert_eq!(e.gpu.msaa_samples, 4, "the msaa row reached the gpu mirror");
    assert_eq!(
        e.renderer.gpu.msaa_samples, 4,
        "the msaa row reached the renderer's gpu"
    );
}

#[test]
fn apply_video_settings_tolerates_missing_and_wrong_shaped_rows() {
    let mut e = engine();
    // No video group at all: nothing changes, nothing panics.
    let bare = Settings {
        registry: SettingsRegistry::new(),
        ..Settings::default()
    };
    e.apply_video_settings(&bare);
    assert_eq!(e.gpu.present_mode, wgpu::PresentMode::Fifo);
    assert!(!e.fullscreen);

    // Wrong-shaped values are refused by the registry setter, so apply
    // still sees the defaults.
    let mut settings = Settings::default();
    assert!(
        !settings
            .registry
            .set("video.vsync", SettingValue::Float(0.0))
    );
    assert!(
        !settings
            .registry
            .set("video.fullscreen", SettingValue::Choice(1))
    );
    e.apply_video_settings(&settings);
    assert_eq!(e.gpu.present_mode, wgpu::PresentMode::Fifo);
    assert!(!e.fullscreen);
}
