//! Platform entry: the engine-owned native event-loop glue.
//!
//! An application is a winit `ApplicationHandler`; this module builds the
//! event loop around it so an app does not reimplement the platform entry.
//! The factory runs *after* the event loop is built (the loop is built
//! first, then `make()` constructs the handler, then `run_app` drives it),
//! on the main thread, exactly as the desktop `EventLoop::new()` +
//! `run_app` and Android `EventLoop::builder()` + `with_android_app` +
//! `build()` + `run_app` sequences the examples used to spell out by hand.
//!
//! Desktop (and every non-Android target): [`run_native`].
//!
//! Android: `run_android` plus the unmangled `android_main` symbol.
//! That symbol must live in the *application's* cdylib crate, not in
//! `rusty` — android-activity resolves `android_main` in the library named
//! by the manifest's `android.app.lib_name` meta-data, so the app crate
//! (a cdylib, e.g. `examples/walk`, whose lib is `libmain`) exports a
//! three-line wrapper:
//!
//! ```ignore
//! #[cfg(target_os = "android")]
//! #[unsafe(no_mangle)]
//! pub fn android_main(app: rusty::platform::AndroidApp) {
//!     rusty::platform::run_android(app, || MyApp::new())
//!         .unwrap_or_else(|e| fail(&e));
//! }
//! ```
//!
//! `run_native` is desktop-only by design: on Android `EventLoop::new()`
//! is the wrong constructor (there is no loop to create until the
//! platform hands us an `AndroidApp`), so it is gated
//! `#[cfg(not(target_os = "android"))]` and `run_android` exists only on
//! Android. Errors name the failing step: `"event loop: …"` when the
//! loop cannot be built, `"run: …"` when `run_app` fails — the wording
//! the walk/demo windowed entries already printed through their `fail`
//! helpers, so migrating changes no log line.
//!
//! Real event loops are not unit-testable (they own the main thread and
//! a window), so the only logic unit-tested here is the error-writing
//! seam; the loops themselves are proven by the android-target compile
//! checks and by running walk on a device.

use std::fmt::Display;

/// The engine's error wording for a loop that cannot be built.
fn event_loop_err(err: impl Display) -> String {
    format!("event loop: {err}")
}

/// The engine's error wording for a `run_app` failure.
fn run_err(err: impl Display) -> String {
    format!("run: {err}")
}

/// Run an `ApplicationHandler` on the desktop/main-thread loop:
/// `EventLoop::new()`, then `make()`, then `run_app`.
///
/// Desktop only — on Android use `run_android` from the app's
/// `android_main` symbol (see the module doc). The factory runs after
/// the event loop is built, mirroring the hand-rolled entries this
/// replaces. Errors name the failing step (`event loop: …` /
/// `run: …`); callers keep their own exit/report policy.
#[cfg(not(target_os = "android"))]
pub fn run_native<A>(make: impl FnOnce() -> A) -> Result<(), String>
where
    A: winit::application::ApplicationHandler,
{
    let event_loop = winit::event_loop::EventLoop::new().map_err(event_loop_err)?;
    let mut app = make();
    event_loop.run_app(&mut app).map_err(run_err)
}

/// The Android activity handle winit hands the app's `android_main`:
/// the loop is built around it with `with_android_app`.
#[cfg(target_os = "android")]
pub use winit::platform::android::activity::AndroidApp;

/// Run an `ApplicationHandler` on Android: build the event loop around
/// the platform's [`AndroidApp`], then `make()`, then `run_app`.
///
/// Call this from the app cdylib's `#[unsafe(no_mangle)] android_main`
/// (see the module doc); the symbol cannot live in `rusty`. The factory
/// runs after the event loop is built. Errors name the failing step
/// (`event loop: …` / `run: …`); callers keep their own exit/report
/// policy.
#[cfg(target_os = "android")]
pub fn run_android<A>(app: AndroidApp, make: impl FnOnce() -> A) -> Result<(), String>
where
    A: winit::application::ApplicationHandler,
{
    use winit::platform::android::EventLoopBuilderExtAndroid;
    let mut builder = winit::event_loop::EventLoop::builder();
    builder.with_android_app(app);
    let event_loop = builder.build().map_err(event_loop_err)?;
    let mut app = make();
    event_loop.run_app(&mut app).map_err(run_err)
}

#[cfg(test)]
mod tests {
    use super::{event_loop_err, run_err};

    /// The platform entry's error wording is the contract the examples'
    /// `fail` lines already print (`walk: event loop: …` / `walk: run: …`),
    /// so pin it here — the loops themselves cannot run in a unit test.
    #[test]
    fn error_words_name_the_failing_step() {
        assert_eq!(event_loop_err("boom"), "event loop: boom");
        assert_eq!(run_err("boom"), "run: boom");
        // Display errors (the real `EventLoopError`/`OsError` shape) pass
        // through unchanged after the prefix.
        let e = std::io::Error::other("nope");
        assert_eq!(event_loop_err(e), "event loop: nope");
    }
}
