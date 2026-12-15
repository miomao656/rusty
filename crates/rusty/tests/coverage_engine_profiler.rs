//! Integration coverage for the engine-owned profiler (plan §A10):
//! `Engine::frame` clears and re-begins the sample list at the clock's frame
//! number and records `frame`/`simulate`/`render` scopes; standalone
//! `simulate`/`render_view`/`render_view_with_overlay` calls append to the
//! current sample set without a `begin`.
//!
//! Same ground rules as the other coverage files: the public API only, a
//! real wgpu device, serialised through a local GPU lock.

use rusty::engine::Engine;
use rusty::render::overlay::OverlayCmds;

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

/// Sample names in record order.
fn names(e: &Engine) -> Vec<&'static str> {
    e.profiler().samples().iter().map(|s| s.name).collect()
}

/// Bank two fixed steps so `frame()` simulates even when the real-clock
/// delta since the last tick is far below one step.
fn seed_steps(e: &mut Engine) {
    e.clock.time.accumulator = 2.0 * e.step;
}

#[test]
fn frame_records_frame_simulate_and_render_scopes() {
    let mut e = engine();
    seed_steps(&mut e);
    e.frame();
    let n = names(&e);
    assert!(n.contains(&"frame"), "no frame scope in {n:?}");
    assert!(n.contains(&"simulate"), "no simulate scope in {n:?}");
    assert!(n.contains(&"render"), "no render scope in {n:?}");
    for s in e.profiler().samples() {
        assert!(s.ms.is_finite() && s.ms >= 0.0, "{} = {} ms", s.name, s.ms);
        assert_eq!(
            s.frame, e.clock.time.frame,
            "{} sample does not carry the engine frame number",
            s.name
        );
    }
    // Exactly one frame scope, recorded last (it spans the whole frame).
    assert_eq!(n.iter().filter(|&&x| x == "frame").count(), 1);
    assert_eq!(n.last(), Some(&"frame"));
}

#[test]
fn frame_resets_samples_and_advances_the_frame_number() {
    let mut e = engine();
    // A sample recorded before the frame must not survive it.
    e.profiler_mut().scope("custom", 1.5);
    seed_steps(&mut e);
    e.frame();
    assert!(
        !names(&e).contains(&"custom"),
        "pre-frame sample survived frame()"
    );
    let first = e.clock.time.frame;
    assert!(e.profiler().samples().iter().all(|s| s.frame == first));

    // A manual sample after the frame is visible until the next frame.
    e.profiler_mut().scope("custom", 2.5);
    assert!(names(&e).contains(&"custom"));
    seed_steps(&mut e);
    e.frame();
    assert_eq!(
        e.clock.time.frame,
        first + 1,
        "frame number did not advance"
    );
    assert!(
        !names(&e).contains(&"custom"),
        "custom sample survived the next frame"
    );
    assert!(
        e.profiler().samples().iter().all(|s| s.frame == first + 1),
        "stale-frame samples survived the reset"
    );
}

#[test]
fn simulate_alone_records_and_accumulates_until_clear() {
    let mut e = engine();
    e.simulate(1.0 / 60.0);
    assert_eq!(names(&e), vec!["simulate"]);
    let s = e.profiler().samples()[0];
    assert!(s.ms.is_finite() && s.ms >= 0.0);
    // No begin on the standalone path: calls accumulate.
    e.simulate(1.0 / 60.0);
    assert_eq!(
        names(&e).len(),
        2,
        "direct simulate calls did not accumulate"
    );
    e.profiler_mut().clear();
    assert!(
        e.profiler().samples().is_empty(),
        "clear() did not empty the sample set"
    );
}

#[test]
fn render_view_alone_records_render() {
    let mut e = engine();
    let view = e.build_scene_view();
    e.render_view(view);
    assert_eq!(names(&e), vec!["render"]);
    let s = e.profiler().samples()[0];
    assert!(s.ms.is_finite() && s.ms >= 0.0);
}

#[test]
fn render_view_with_overlay_records_render() {
    let mut e = engine();
    let view = e.build_scene_view();
    let mut overlay = OverlayCmds::new(e.width as f32, e.height as f32);
    e.render_view_with_overlay(view, &mut overlay);
    assert_eq!(
        names(&e),
        vec!["render"],
        "the overlay path did not record its render scope"
    );
}

#[test]
fn profiler_field_and_accessors_agree() {
    let mut e = engine();
    e.profiler.scope("direct", 1.25);
    assert_eq!(e.profiler().samples().len(), 1);
    assert_eq!(e.profiler().samples()[0].name, "direct");
    assert!((e.profiler().samples()[0].ms - 1.25).abs() < 1e-6);
    e.profiler_mut().scope("via-mut", 2.5);
    assert_eq!(e.profiler.samples().len(), 2);
    assert_eq!(e.profiler.samples()[1].name, "via-mut");
}

#[test]
fn average_and_peak_cover_recorded_samples() {
    let mut e = engine();
    e.profiler_mut().scope("custom", 1.0);
    e.profiler_mut().scope("custom", 3.0);
    e.profiler_mut().scope("other", 10.0);
    assert!((e.profiler().average("custom") - 2.0).abs() < 1e-6);
    assert!((e.profiler().average("other") - 10.0).abs() < 1e-6);
    assert_eq!(e.profiler().average("never-ran"), 0.0);
    assert!((e.profiler().peak() - 10.0).abs() < 1e-6);
    e.profiler.clear();
    assert!(e.profiler().samples().is_empty());
    assert_eq!(e.profiler().peak(), 0.0);
    assert_eq!(e.profiler().average("custom"), 0.0);
}
