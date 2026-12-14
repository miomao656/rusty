//! Editor-visible B1 regression: a node transform changes the rendered frame.
//!
//! Two otherwise identical RON scenes place their only mesh node at (0,0,0) and
//! (5,0,0). Before B1 the viewport passed the world transform to `Draw`, but
//! the raster vertex stage ignored it, so both screenshots were identical.

use editor::app::{Args, run_offscreen};
use rusty::scene::serialize::{NodeFile, SceneFile, VERSION, to_ron};

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn scene_for(position: [f32; 3]) -> SceneFile {
    let mut node = NodeFile::new("Moved cube");
    node.position = position;
    node.scale = [4.0, 4.0, 4.0];
    node.components = vec![(
        "MeshHandle".to_string(),
        "(mesh: 0, material: 0)".to_string(),
    )];
    SceneFile {
        version: VERSION,
        nodes: vec![node],
    }
}

fn args_for(path: &std::path::Path, scene: &str) -> Args {
    Args {
        offscreen: true,
        frames: 2,
        screenshot: Some(path.to_str().expect("utf8 path").to_string()),
        scene: Some(scene.to_string()),
        // 1280x720, not a tiny test frame: below roughly 1000 px wide the dock's
        // panel grid leaves the viewport with no drawn area, so the 3D scene is
        // not in the screenshot at all. The editor's own default is 1600x900.
        width: 1280,
        height: 720,
    }
}

fn render_scene(tag: &str, position: [f32; 3]) -> (Vec<u8>, Vec<u8>) {
    let dir = std::env::temp_dir().join(format!("engine_draw_model_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scene directory");
    let scene = dir.join("scene.ron");
    let bmp = dir.join("editor.bmp");
    std::fs::write(&scene, to_ron(&scene_for(position))).expect("write scene");
    let _ = std::fs::remove_file(&bmp);
    run_offscreen(&args_for(&bmp, scene.to_str().expect("utf8 scene")));
    // `run_offscreen` intentionally owns the full evidence path; open a second
    // app with the same scene to read the raw 3D viewport as well as the final
    // egui BMP. The BMP is still the user-visible assertion below.
    let bytes = std::fs::read(&bmp).expect("read editor screenshot");
    let raw = {
        let engine = rusty::Engine::new(None, None, 640, 480, 1.0 / 60.0, 4);
        let mut app = editor::app::EditorApp::new(engine, (640, 480), true, None);
        app.open_scene(scene.to_str().expect("utf8 scene"))
            .expect("open scene");
        for _ in 0..2 {
            app.tick_offscreen();
            app.render_scene();
        }
        app.readback_scene()
    };
    (bytes, raw)
}

#[test]
fn editor_scene_positions_produce_different_nonblack_bmps() {
    let _guard = gpu_lock();
    let (origin, origin_raw) = render_scene("origin", [0.0, 0.0, 0.0]);
    let (moved, moved_raw) = render_scene("moved", [5.0, 0.0, 0.0]);
    assert_ne!(
        origin_raw,
        moved_raw,
        "raw node position did not reach pixels: {} vs {}",
        origin_raw.len(),
        moved_raw.len()
    );
    assert!(
        origin != moved,
        "node position did not reach rendered pixels: {} bytes",
        origin.len()
    );
    assert!(origin.iter().any(|&b| b != 0), "origin screenshot is black");
    assert!(moved.iter().any(|&b| b != 0), "moved screenshot is black");
    let differing_bytes = origin
        .iter()
        .zip(moved.iter())
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "editor draw_model: origin_len={} moved_len={} differing_bytes={differing_bytes}",
        origin.len(),
        moved.len()
    );
}
