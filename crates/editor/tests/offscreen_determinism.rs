//! Regression test for the editor's cross-process offscreen nondeterminism.
//!
//! Two runs of the same binary with the same frame sequence used to write
//! different BMPs: the offscreen loop advanced the wall clock, and the wall
//! clock feeds `time.elapsed` (the sky's cloud animation and the renderer's
//! per-draw velocity delta through `SceneView::time`) and `frame_ms` (the
//! profiler panel's timeline). The loop now advances a fixed virtual
//! [`OFFSCREEN_DT`](editor::app::OFFSCREEN_DT) clock
//! (`EditorApp::tick_offscreen`), so the whole evidence path is a pure
//! function of the frame index. This test runs the whole offscreen path
//! twice in one process and compares the screenshots byte for byte; with the
//! wall clock the two runs disagree and it fails.

use editor::app::{Args, run_offscreen};

/// Device creation is serialised across the test binary (lavapipe segfaults
/// on concurrent device use); same contract as the other GPU test files.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn args_for(path: &std::path::Path) -> Args {
    Args {
        offscreen: true,
        frames: 6,
        screenshot: Some(path.to_str().expect("utf8 path").to_string()),
        scene: None,
        width: 1280,
        height: 720,
    }
}

#[test]
fn two_offscreen_runs_write_byte_identical_bmps() {
    let _guard = gpu_lock();
    let a = std::env::temp_dir().join("editor_offscreen_determinism_a.bmp");
    let b = std::env::temp_dir().join("editor_offscreen_determinism_b.bmp");
    for p in [&a, &b] {
        let _ = std::fs::remove_file(p);
    }
    run_offscreen(&args_for(&a));
    run_offscreen(&args_for(&b));
    let ba = std::fs::read(&a).expect("read first screenshot");
    let bb = std::fs::read(&b).expect("read second screenshot");
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(&b);
    assert_eq!(
        ba, bb,
        "two offscreen runs of the same frame sequence differ — the evidence path is not deterministic"
    );
}
