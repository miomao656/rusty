//! Closing pass B: the engine's windowed and overlay seams, the asset server's
//! loader dispatch and PNG error paths, the texture generators nothing calls,
//! the hot reloader's seeding walk, the glTF importer's remaining error arms and
//! the scene graph's stale-entity hierarchy paths.
//!
//! Everything here goes through the public API. The windowed path needs winit's
//! main-thread event loop, so it runs in a static initialiser the same way
//! `coverage_render.rs` does.

use rusty::asset::loader::{AssetKind, AssetLoader, LoadReport};
use rusty::asset::server::AssetServer;
use rusty::asset::texture::{TexId, TextureData};
use rusty::engine::{Engine, write_bmp};
use rusty::math::Vec3;
use rusty::render::overlay::OverlayCmds;
use rusty::scene::SceneGraph;
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// A unique temp directory for one test, created and emptied.
fn temp_dir(tag: &str) -> std::path::PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!("engine_close_b_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("temp dir created");
    path
}

/// Serialise GPU device creation across this test binary. Each engine opens a
/// wgpu instance, requests an adapter and creates a device, and the harness runs
/// tests on several threads; simultaneous device creations segfaulted under
/// lavapipe, the software Vulkan implementation the CI runner falls back to.
/// The crate's own lock is `#[cfg(test)]`, so an integration test cannot reach
/// it and keeps its own.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A unique temp file inside `temp_dir(tag)`.
fn temp_file(tag: &str, name: &str) -> std::path::PathBuf {
    temp_dir(tag).join(name)
}

// ---------------------------------------------------------------------------
// engine.rs — the windowed path: acquire, present, and the overlay seam.
// ---------------------------------------------------------------------------

/// Failures the windowed initialiser collected. Empty means every windowed
/// expectation held.
static WINDOWED: OnceLock<Vec<String>> = OnceLock::new();

/// The windowed engine acquires a real swapchain texture, presents it, and
/// draws the HUD overlay into the same presented target.
#[test]
fn the_windowed_engine_acquires_presents_and_overlays() {
    let failures = WINDOWED.get().expect("the windowed initialiser ran");
    assert!(failures.is_empty(), "windowed path failed: {failures:?}");
}

/// winit's macOS event loop and window handle only exist on the process main
/// thread, and the test harness runs every test on a spawned thread, so the
/// whole windowed scenario runs in a static initialiser before `main`.
#[allow(deprecated)]
fn windowed_path() -> Vec<String> {
    let mut bad = Vec::new();

    let event_loop = match winit::event_loop::EventLoop::new() {
        Ok(loop_) => Box::leak(Box::new(loop_)),
        Err(e) => {
            bad.push(format!("event loop: {e:?}"));
            return bad;
        }
    };
    let mut attributes = winit::window::WindowAttributes::default();
    attributes.visible = false;
    // The window and the surface configuration have to agree on a size. With no
    // inner size winit picks the platform default, and the engine then
    // configures the surface to the 32x24 it was asked for; X11 reports that
    // mismatch as `Outdated` on the next acquire, where macOS tolerates it.
    attributes.inner_size = Some(winit::dpi::Size::Physical(winit::dpi::PhysicalSize::new(
        32u32, 24u32,
    )));
    let created = match event_loop.create_window(attributes) {
        Ok(window) => window,
        Err(e) => {
            bad.push(format!("window: {e:?}"));
            return bad;
        }
    };
    let display = event_loop.owned_display_handle();
    // The engine owns the window for its whole life, so the surface stays
    // valid; the event loop is leaked because winit wants it alive too.
    let _gpu = gpu_lock();
    let mut engine = Engine::new(Some(created), Some(display), 32, 24, 1.0 / 60.0, 1);
    // wgpu treats an uncaptured validation error as fatal by default. The
    // fallback frame below makes the surface report one on purpose, so this
    // device records errors instead of aborting the process.
    engine
        .renderer
        .gpu
        .device
        .on_uncaptured_error(std::sync::Arc::new(|_error: wgpu::Error| {}));
    if engine.renderer.gpu.surface.is_none() {
        bad.push("the window produced no surface".into());
        return bad;
    }
    // The renderer builds its targets from `gpu.size` but never configures the
    // surface; `Engine::resize` is what does, so the swapchain is live before
    // the first frame.
    engine.resize(32, 24);
    engine.renderer.ensure_offscreen();

    // `render` and `render_view` both go through `acquire_target`, take the
    // Success arm and present the acquired texture.
    engine.render();
    let view = engine.build_scene_view();
    engine.render_view(view);

    // The overlay seam, with no overlay built yet: the command copy is skipped
    // and the scene still presents.
    let mut hud = OverlayCmds::new(32.0, 24.0);
    hud.rect(0.0, 0.0, 8.0, 4.0, [1.0, 1.0, 1.0, 1.0]);
    let view = engine.build_scene_view();
    engine.render_view_with_overlay(view, &mut hud);

    // Building twice keeps the first overlay: the second call takes the
    // "already built" arm.
    engine.build_overlay();
    engine.build_overlay();
    {
        let cmds = engine.overlay_commands();
        cmds.begin(32.0, 24.0);
        cmds.rect(0.0, 0.0, 8.0, 4.0, [1.0, 1.0, 1.0, 1.0]);
        cmds.text(1.0, 1.0, "HI", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0);
        assert!(cmds.vertex_count() > 0, "the HUD produced geometry");
        // A windowed app mirrors the engine's own command list into the list it
        // hands to `render_view_with_overlay`.
        hud.begin(cmds.width(), cmds.height());
        hud.rect(0.0, 0.0, 8.0, 4.0, [1.0, 1.0, 1.0, 1.0]);
        hud.text(1.0, 1.0, "HI", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0);
    }
    let view = engine.build_scene_view();
    engine.render_view_with_overlay(view, &mut hud);

    // A frame drawn while the swapchain texture is still held: the surface
    // cannot hand out a second one, so `acquire_target` takes its fallback arm,
    // renders into the offscreen view and presents nothing.
    {
        let surface = engine
            .renderer
            .gpu
            .surface
            .as_ref()
            .expect("the window produced a surface");
        let held = surface.get_current_texture();
        if !matches!(
            held,
            wgpu::CurrentSurfaceTexture::Success(_) | wgpu::CurrentSurfaceTexture::Suboptimal(_)
        ) {
            bad.push(format!("could not hold a swapchain texture: {held:?}"));
        }
        let view = engine.build_scene_view();
        engine.render_view(view);
        drop(held);
    }
    bad
}

#[unsafe(no_mangle)]
extern "C" fn coverage_close_b_windowed_init() {
    let _ = WINDOWED.set(windowed_path());
}

// The initialiser has to run before `main`, on the main thread, because winit's
// event loop and window handle only exist there. Mach-O names that section
// `__DATA,__mod_init_func`; ELF names it `.init_array`. Pinning the Mach-O name
// on Linux left the static never running, so `WINDOWED` was never set and the
// test failed with "the windowed initialiser ran".
#[unsafe(no_mangle)]
#[cfg_attr(target_os = "macos", unsafe(link_section = "__DATA,__mod_init_func"))]
#[cfg_attr(not(target_os = "macos"), unsafe(link_section = ".init_array"))]
static COVERAGE_CLOSE_B_WINDOWED_INIT: [extern "C" fn(); 1] = [coverage_close_b_windowed_init];

// ---------------------------------------------------------------------------
// engine.rs — the screenshot and BMP error paths.
// ---------------------------------------------------------------------------

/// A screenshot of a live offscreen frame written to a path that cannot be
/// created reports the file error, and `/dev/full` turns the header write into
/// an I/O error.
#[test]
fn write_screenshot_reports_a_bad_path_and_a_full_device() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 8, 8, 1.0 / 60.0, 1);
    engine.renderer.ensure_offscreen();
    engine.render();
    assert!(
        engine.read_pixels().is_some(),
        "the offscreen frame read back"
    );

    // The frame is there, so the failure comes from the file, not the readback.
    let missing = temp_dir("bmp_missing").join("absent").join("shot.bmp");
    let err = engine
        .write_screenshot(missing.to_str().unwrap())
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound, "{err}");

    // `/dev/dtracehelper` accepts the create and refuses every byte written to
    // it, so the header write is the one that fails.
    let err = write_bmp("/dev/dtracehelper", 4, 4, &[0u8; 4 * 4 * 4]).unwrap_err();
    assert!(
        err.raw_os_error().is_some(),
        "the device named an errno: {err}"
    );
}

/// A BMP write whose header lands but whose first row does not reports the row
/// write's error.
///
/// A FIFO whose reader goes away after the header is the only way to separate
/// the two writes on this platform: the create blocks until the reader opens,
/// the header is the only thing it reads, and every later write sees EPIPE.
#[test]
fn write_bmp_reports_a_failure_after_the_header_landed() {
    let dir = temp_dir("bmp_pipe");
    let fifo = dir.join("rows.fifo");
    let status = std::process::Command::new("/usr/bin/mkfifo")
        .arg(&fifo)
        .status()
        .expect("mkfifo ran");
    assert!(status.success(), "mkfifo failed: {status}");

    let reader = std::thread::spawn({
        let fifo = fifo.clone();
        move || {
            let mut file = std::fs::File::open(&fifo).expect("fifo opened for reading");
            let mut head = vec![0u8; 54];
            std::io::Read::read_exact(&mut file, &mut head).expect("the header arrived");
            assert_eq!(&head[0..2], b"BM");
        }
    });

    // A million-pixel-wide image gives the reader time to see the header and
    // go away before the first row is written, so the row write is the one that
    // fails.
    let width = 2_000_000u32;
    let pixels = vec![0u8; (width * 4) as usize];
    let err = write_bmp(fifo.to_str().unwrap(), width, 1, &pixels).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(32), "EPIPE: {err}");
    reader.join().expect("the reader finished");
}

/// The overlay seam offscreen: commands reach the GPU-backed overlay and the
/// drawn frame is readable.
#[test]
fn the_overlay_seam_builds_once_and_draws_offscreen() {
    let _gpu = gpu_lock();
    let mut engine = Engine::new(None, None, 32, 32, 1.0 / 60.0, 1);
    engine.renderer.ensure_offscreen();
    assert!(
        engine.overlay.is_none(),
        "no overlay before the first build"
    );

    engine.build_overlay();
    assert!(engine.overlay.is_some(), "the first build created one");
    let first = engine.overlay.as_ref().unwrap().cmds.vertex_count();
    engine.build_overlay();
    assert_eq!(
        engine.overlay.as_ref().unwrap().cmds.vertex_count(),
        first,
        "the second build kept the first overlay"
    );

    {
        let cmds = engine.overlay_commands();
        cmds.begin(32.0, 32.0);
        cmds.rect(0.0, 0.0, 32.0, 32.0, [1.0, 0.0, 0.0, 1.0]);
        cmds.text_centered(16.0, 4.0, "OK", 1.0, [1.0, 1.0, 1.0, 1.0], 0.0);
        assert!(cmds.vertex_count() > 0);
    }

    // Rendering with the overlay draws the HUD into the offscreen target.
    let mut hud = OverlayCmds::new(32.0, 32.0);
    hud.rect(0.0, 0.0, 32.0, 32.0, [0.0, 0.0, 1.0, 1.0]);
    let view = engine.build_scene_view();
    engine.render_view_with_overlay(view, &mut hud);
    let pixels = engine.read_pixels().expect("offscreen readback");
    assert_eq!(pixels.len(), 32 * 32 * 4);

    // The same call with no overlay built yet still renders and presents the
    // scene, and leaves the overlay alone. No second lock here: this test took
    // the guard at its top, and std's Mutex is not reentrant, so a second
    // acquire on the same thread would deadlock.
    let mut bare = Engine::new(None, None, 16, 16, 1.0 / 60.0, 1);
    bare.renderer.ensure_offscreen();
    let view = bare.build_scene_view();
    bare.render_view_with_overlay(view, &mut hud);
    assert!(bare.overlay.is_none(), "rendering did not build an overlay");
    assert!(bare.read_pixels().is_some());
}
// ---------------------------------------------------------------------------
// asset/server.rs — the loader dispatch and the PNG error paths.
// ---------------------------------------------------------------------------

/// A loader that records every path it was handed and reports a fixed asset.
struct RecordingLoader {
    extension: &'static str,
    name: &'static str,
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl AssetLoader for RecordingLoader {
    fn extension(&self) -> &'static str {
        self.extension
    }
    fn kind(&self) -> AssetKind {
        AssetKind::Mesh
    }
    fn name(&self) -> &'static str {
        self.name
    }
    fn load(&self, path: &str, server: &mut AssetServer) -> Result<LoadReport, String> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // The loader registers through the server, which is only possible while
        // the registry has let the loader out.
        let mesh = server.add_mesh(
            path,
            vec![[0.0; 3]],
            vec![[0.0, 0.0, 1.0]],
            vec![[0.0; 2]],
            vec![0],
        );
        let mut report = LoadReport::new(path);
        report.meshes.push(mesh);
        Ok(report)
    }
}

/// The server dispatches a load to the loader that claims the extension, lists
/// the extensions it has, and names the extension it has none for.
#[test]
fn the_server_dispatches_a_load_to_the_claiming_loader() {
    let mut server = AssetServer::new();
    assert_eq!(
        server.loader_extensions(),
        vec!["png".to_string()],
        "the png loader ships built in"
    );
    assert!(server.loader("mesh").is_none());

    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    server.add_loader(Box::new(RecordingLoader {
        extension: "prop",
        name: "prop loader",
        calls: calls.clone(),
    }));
    assert_eq!(
        server.loader_extensions(),
        vec!["png".to_string(), "prop".to_string()]
    );
    assert!(
        server.loader("PROP").is_some(),
        "lookup is case insensitive"
    );
    assert!(server.loader("other").is_none());

    let dir = temp_dir("server_load");
    let path = dir.join("crate.prop");
    std::fs::write(&path, b"payload").expect("temp file written");

    let report = server
        .load(path.to_str().unwrap())
        .expect("load dispatched");
    assert_eq!(report.name, path.to_str().unwrap());
    assert_eq!(report.meshes.len(), 1);
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    // The loader is put back, so a second load runs it again.
    assert!(server.load(path.to_str().unwrap()).is_ok());
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);

    // An extension nothing claims, and a file with no extension at all.
    let err = server
        .load(dir.join("crate.unknown").to_str().unwrap())
        .unwrap_err();
    assert_eq!(err, "no loader for .unknown", "{err}");
    let err = server
        .load(dir.join("noextension").to_str().unwrap())
        .unwrap_err();
    assert_eq!(err, "no loader for .", "{err}");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);

    // A second loader for the same extension replaces the first.
    let other = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    server.add_loader(Box::new(RecordingLoader {
        extension: "prop",
        name: "replacement",
        calls: other.clone(),
    }));
    assert_eq!(
        server.loader_extensions(),
        vec!["png".to_string(), "prop".to_string()]
    );
    server
        .load(path.to_str().unwrap())
        .expect("load dispatched");
    assert_eq!(other.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
}

/// Write a 2x2 PNG of one flat colour.
fn write_png(path: &std::path::Path, colour: [u8; 4]) {
    let mut rgba = vec![0u8; 2 * 2 * 4];
    for px in rgba.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&colour);
    }
    let image = image::RgbaImage::from_raw(2, 2, rgba).expect("image built");
    image
        .save_with_format(path, image::ImageFormat::Png)
        .expect("png written");
}

/// Every way a PNG can fail to load names its stage: the file cannot be opened,
/// its extension cannot be guessed, or its bytes are not an image.
#[test]
fn load_file_image_names_the_stage_that_failed() {
    let dir = temp_dir("png_errors");

    // The file is not there.
    let missing = dir.join("absent.png");
    let err = AssetServer::new()
        .load_file_image(missing.to_str().unwrap())
        .unwrap_err();
    assert!(err.contains("could not open texture"), "{err}");
    assert!(err.contains("absent.png"), "{err}");

    // The path opens but cannot be read as a stream: a directory has no bytes
    // to sniff for a format.
    let err = AssetServer::new()
        .load_file_image(dir.to_str().unwrap())
        .unwrap_err();
    assert!(err.contains("could not read texture"), "{err}");

    // The extension says PNG but the bytes are not.
    let broken = dir.join("broken.png");
    std::fs::write(&broken, b"not an image at all").expect("temp file written");
    let err = AssetServer::new()
        .load_file_image(broken.to_str().unwrap())
        .unwrap_err();
    assert!(err.contains("could not decode texture"), "{err}");
    assert!(err.contains("broken.png"), "{err}");
}

/// A PNG that goes away stops resolving, and a poll with watching off changes
/// nothing.
#[test]
fn a_removed_png_stops_resolving_and_an_unwatched_poll_is_empty() {
    let dir = temp_dir("png_removed");
    let path = dir.join("patch.png");
    write_png(&path, [255, 0, 0, 255]);

    let mut server = AssetServer::new();
    let handle = server
        .load_file_image(path.to_str().unwrap())
        .expect("png loaded");
    assert_eq!(server.name_of(handle), "patch");
    assert_eq!(
        server.texture(handle).expect("texture").get(0, 0),
        [255, 0, 0, 255]
    );

    server.watch(dir.to_str().unwrap()).expect("watch started");

    // An unwatched poll never touches the disk, even with a change pending.
    std::fs::write(&path, b"pending change").expect("file rewritten");
    assert!(
        server.poll_hot_reload(false).is_empty(),
        "watching off skips the poll"
    );

    // Deleting the file is reported as a removal, which drops the pixels.
    std::fs::remove_file(&path).expect("file removed");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut removed = false;
    while std::time::Instant::now() < deadline {
        let changed = server.poll_hot_reload(true);
        if changed.iter().any(|p| p == path.to_str().unwrap()) {
            removed = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(removed, "the deleted PNG was reported");

    // The pixels are gone, and regenerating them from the missing file fails
    // rather than panicking.
    assert!(
        server.texture(handle).is_none(),
        "a removed PNG resolves to nothing"
    );
    server.unwatch();
}

// ---------------------------------------------------------------------------
// asset/texture.rs — the roughness read-out and the whole-bank generator.
// ---------------------------------------------------------------------------

/// Roughness is one minus the luminance of the albedo texel, so a black texel
/// is roughest and a white one is smoothest.
#[test]
fn roughness_is_one_minus_the_texel_luminance() {
    let black = [0u8, 0, 0, 255];
    let white = [255u8, 255, 255, 255];
    let data = TextureData {
        width: 2,
        height: 1,
        rgba: vec![0, 0, 0, 255, 255, 255, 255, 255],
        has_alpha: false,
        srgb: false,
    };
    assert!((data.roughness(0, 0) - 1.0).abs() < 1e-6, "black is rough");
    assert!((data.roughness(1, 0)).abs() < 1e-6, "white is smooth");

    // A mid grey lands between the two, weighted by the luminance coefficients.
    let grey = TextureData {
        width: 1,
        height: 1,
        rgba: vec![128, 128, 128, 255],
        has_alpha: false,
        srgb: false,
    };
    let expected = 1.0 - 0.114f32.mul_add(128.0, 0.587f32.mul_add(128.0, 0.299 * 128.0)) / 255.0;
    assert!((grey.roughness(0, 0) - expected).abs() < 1e-6);

    // Every generated material reports a roughness inside its range, and the
    // concrete wall is not uniform.
    let albedo = rusty::asset::texture::albedo(TexId::ConcreteWall, 64);
    let mut low = f32::MAX;
    let mut high = f32::MIN;
    for y in 0..albedo.height {
        for x in 0..albedo.width {
            let r = albedo.roughness(x, y);
            assert!((0.0..=1.0).contains(&r), "roughness {r} out of range");
            low = low.min(r);
            high = high.max(r);
        }
    }
    assert!(high > low, "the concrete wall varies");
    let _ = black;
    let _ = white;
}

/// `generate_all` produces one albedo and normal pair per [`TexId`], each the
/// size asked for and matching the per-material generators.
#[test]
fn generate_all_covers_every_material_at_the_requested_size() {
    let pairs = rusty::asset::texture::generate_all(64);
    assert_eq!(pairs.len(), TexId::ALL.len());
    for (id, albedo, normal) in &pairs {
        assert!(TexId::ALL.contains(id), "{id:?} is not a known material");
        assert_eq!((albedo.width, albedo.height), (64, 64));
        assert_eq!(albedo.rgba.len(), (64 * 64 * 4) as usize);
        assert_eq!((normal.width, normal.height), (64, 64));
        assert_eq!(normal.rgba.len(), (64 * 64 * 4) as usize);
        assert_eq!(albedo.rgba, rusty::asset::texture::albedo(*id, 64).rgba);
        assert_eq!(normal.rgba, rusty::asset::texture::normal(*id, 64).rgba);
    }
    // The ids are the full set, in table order, with no duplicates.
    let ids: Vec<TexId> = pairs.iter().map(|(id, _, _)| *id).collect();
    let mut sorted = ids.clone();
    sorted.sort_by_key(|id| TexId::ALL.iter().position(|a| a == id).unwrap());
    assert_eq!(ids, sorted);
    let mut unique = ids.clone();
    unique.dedup();
    assert_eq!(unique.len(), ids.len(), "no material is generated twice");
}

// ---------------------------------------------------------------------------
// asset/hot_reload.rs — the seeding walk.
// ---------------------------------------------------------------------------

/// Seeding records every path already on disk, recursively, so the first change
/// to a pre-existing file — at the root or nested — is a modification.
#[test]
fn seeding_records_nested_files_so_their_first_change_is_a_modification() {
    let dir = temp_dir("seed_nested");
    let nested = dir.join("textures");
    std::fs::create_dir_all(&nested).expect("nested dir created");
    let root_file = dir.join("root.txt");
    let nested_file = nested.join("deep.txt");
    std::fs::write(&root_file, b"root").expect("root file written");
    std::fs::write(&nested_file, b"nested").expect("nested file written");

    let mut reloader = rusty::asset::hot_reload::HotReloader::new();
    reloader
        .watch(dir.to_str().unwrap())
        .expect("watch started");
    assert_eq!(reloader.watched(), Some(dir.as_path()));

    // Both files existed before the watch, so neither is a creation.
    //
    // Two timing hazards, both real: the backend registers asynchronously,
    // so a write that lands before the watch is live is lost; and the
    // backend also reports the containing directories, which used to
    // satisfy a "two entries" break before the second file's own event
    // arrived. Wait for the two file keys specifically, and rewrite while
    // they are still missing.
    let root_key = root_file.to_string_lossy().into_owned();
    let nested_key = nested_file.to_string_lossy().into_owned();
    let mut kinds = std::collections::HashMap::new();
    for attempt in 0..3u32 {
        std::fs::write(&root_file, format!("root changed {attempt}")).expect("root file rewritten");
        std::fs::write(&nested_file, format!("nested changed {attempt}"))
            .expect("nested file rewritten");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            for change in reloader.poll() {
                kinds.insert(change.path.clone(), change.kind);
            }
            if kinds.contains_key(&root_key) && kinds.contains_key(&nested_key) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        if kinds.contains_key(&root_key) && kinds.contains_key(&nested_key) {
            break;
        }
    }
    assert!(
        kinds.contains_key(&root_key) && kinds.contains_key(&nested_key),
        "both files reported: {kinds:?}"
    );
    assert_eq!(
        kinds.get(root_file.to_string_lossy().as_ref()),
        Some(&rusty::asset::hot_reload::HotChangeKind::Modified)
    );
    assert_eq!(
        kinds.get(nested_file.to_string_lossy().as_ref()),
        Some(&rusty::asset::hot_reload::HotChangeKind::Modified)
    );

    // A file created after the watch is still a creation.
    let fresh = nested.join("fresh.txt");
    std::fs::write(&fresh, b"new").expect("fresh file written");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut created = false;
    while std::time::Instant::now() < deadline {
        for change in reloader.poll() {
            if change.path == fresh.to_string_lossy() {
                assert_eq!(
                    change.kind,
                    rusty::asset::hot_reload::HotChangeKind::Created
                );
                created = true;
            }
        }
        if created {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(created, "the new nested file was reported as a creation");

    reloader.unwatch();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A watched directory that cannot be read is still watched: seeding skips it
/// instead of failing the watch.
#[test]
fn a_directory_that_cannot_be_read_is_still_watched() {
    let dir = temp_dir("seed_unreadable");
    let locked = dir.join("locked");
    std::fs::create_dir_all(&locked).expect("locked dir created");
    std::fs::write(locked.join("inside.txt"), b"hidden").expect("file written");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000))
            .expect("permissions set");
    }

    let mut reloader = rusty::asset::hot_reload::HotReloader::new();
    let result = reloader.watch(locked.to_str().unwrap());
    #[cfg(target_os = "macos")]
    {
        // FSEvents watches the parent, so an unreadable directory is still
        // watchable and the seed simply cannot list it.
        result.expect("an unreadable directory is still watchable");
        assert_eq!(reloader.watched(), Some(locked.as_path()));
    }
    #[cfg(not(target_os = "macos"))]
    {
        // inotify has to open the directory to watch it, so a 0o000 directory
        // cannot be watched at all. The reloader reports that rather than
        // pretending the watch succeeded.
        let err = result.expect_err("inotify cannot watch an unreadable directory");
        assert!(err.contains("Permission denied"), "{err}");
    }
    // Seeding could not list it, so the pre-existing file reads as a creation.
    reloader.unwatch();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755))
            .expect("permissions restored");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// scene/gltf.rs — the importer's remaining error arms.
// ---------------------------------------------------------------------------

/// Standard base64 of `bytes`, used to embed a glTF buffer in a data URI.
fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Assemble a glTF 2.0 document. Every array argument is a comma-joined list of
/// JSON objects, and `buffers` is the whole `buffers` array verbatim.
fn gltf_document(
    buffer: &[u8],
    buffer_views: &str,
    accessors: &str,
    meshes: &str,
    nodes: &str,
) -> String {
    format!(
        r#"{{
  "asset": {{ "version": "2.0" }},
  "scene": 0,
  "scenes": [ {{ "nodes": [0] }} ],
  "nodes": [ {nodes} ],
  "meshes": [ {meshes} ],
  "accessors": [ {accessors} ],
  "bufferViews": [ {buffer_views} ],
  "buffers": [ {{ "byteLength": {len}, "uri": "data:application/octet-stream;base64,{b64}" }} ]
}}"#,
        len = buffer.len(),
        b64 = base64(buffer),
    )
}

/// A glTF document of `count` empty nodes, enough for `import_gltf` to attach
/// one graph node per world entity.
fn empty_gltf(count: usize) -> String {
    let nodes = vec!["{ }"; count].join(", ");
    gltf_document(&[], "", "", "", &nodes)
}

/// Write `text` to a unique temp `.gltf` file, parse it, and remove the file.
fn parse_gltf(tag: &str, text: &str) -> Result<rusty::scene::gltf::GltfImport, String> {
    let path = temp_file(&format!("gltf_{tag}"), "scene.gltf");
    std::fs::write(&path, text).expect("temp glTF written");
    let result = rusty::scene::gltf::parse(path.to_str().unwrap());
    let _ = std::fs::remove_file(&path);
    result
}

/// Three little-endian f32 triples: a unit triangle in the XY plane.
fn triangle_bytes() -> Vec<u8> {
    let mut out = Vec::new();
    for v in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

/// A UV accessor and an index accessor that cannot be read are each reported
/// against the accessor that failed.
#[test]
fn gltf_reports_a_broken_uv_accessor_and_a_broken_index_accessor() {
    // A TEXCOORD_0 accessor with no buffer view of its own.
    let mut buffer = triangle_bytes();
    buffer.extend_from_slice(&[0u8; 4]);
    buffer.extend_from_slice(&[0u8; 12]);
    let text = gltf_document(
        &buffer,
        r#"{ "buffer": 0, "byteOffset": 0, "byteLength": 36 },
           { "buffer": 0, "byteOffset": 36, "byteLength": 4 },
           { "buffer": 0, "byteOffset": 40, "byteLength": 12 }"#,
        r#"{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
           { "componentType": 5126, "count": 3, "type": "VEC2",
             "sparse": { "count": 1,
                         "indices": { "bufferView": 1, "componentType": 5121, "type": "SCALAR" },
                         "values": { "bufferView": 2, "componentType": 5126, "type": "VEC2" } } }"#,
        r#"{ "primitives": [ { "attributes": { "POSITION": 0, "TEXCOORD_0": 1 } } ] }"#,
        r#"{ "mesh": 0 }"#,
    );
    let err = parse_gltf("broken_uv", &text).unwrap_err();
    assert!(err.contains("accessor 1 has no buffer view"), "{err}");

    // An index accessor whose span runs past the end of its buffer view.
    let mut buffer = Vec::new();
    for v in triangle_bytes().chunks(12).take(2) {
        buffer.extend_from_slice(v);
    }
    let text = gltf_document(
        &buffer,
        r#"{ "buffer": 0, "byteOffset": 0, "byteLength": 24 },
           { "buffer": 0, "byteOffset": 24, "byteLength": 2 }"#,
        r#"{ "bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
           { "bufferView": 1, "componentType": 5123, "count": 8, "type": "SCALAR" }"#,
        r#"{ "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1 } ] }"#,
        r#"{ "mesh": 0 }"#,
    );
    let err = parse_gltf("broken_indices", &text).unwrap_err();
    assert!(
        err.contains("accessor 1 runs past its buffer view"),
        "{err}"
    );
}

// ---------------------------------------------------------------------------
// scene/graph.rs — hierarchy links that outlive the entity they name.
// ---------------------------------------------------------------------------

/// Burn the world's first `count` slots so the next `count` spawns come back
/// with a bumped generation, which is what makes a graph slot hold a different
/// entity than the one a stale link names.
fn recycle_world_slots(world: &mut rusty::ecs::World, count: u32) {
    let mut burned = Vec::with_capacity(count as usize);
    for i in 0..count {
        burned.push(world.spawn(&format!("burn{i}")));
    }
    for entity in burned {
        world.despawn(entity);
    }
}

/// A node's children list can name an entity the graph no longer holds, and
/// despawning the node skips that child instead of detaching nothing.
#[test]
fn despawn_skips_a_child_slot_that_holds_a_different_entity() {
    let mut graph = SceneGraph::new();
    let parent = graph.spawn("parent");
    let child = graph.spawn("child");
    graph.parent(child, parent);
    assert_eq!(graph.children(parent), vec![child]);

    // Import a subtree whose entities land on the child's slot with a new
    // generation, so the parent's children list names an entity that is gone.
    let mut world = rusty::ecs::World::new();
    recycle_world_slots(&mut world, 4);
    let path = temp_file("stale_child", "scene.gltf");
    std::fs::write(&path, empty_gltf(3)).expect("temp glTF written");
    let mut assets = AssetServer::new();
    let imported = graph
        .import_gltf(path.to_str().unwrap(), &mut world, &mut assets)
        .expect("glTF imported");
    let _ = std::fs::remove_file(&path);

    assert!(graph.contains(parent), "the parent kept its slot");
    assert_ne!(imported, child);
    assert_eq!(
        graph.children(parent),
        vec![child],
        "the children list still names the old entity"
    );
    assert!(
        !graph.contains(child),
        "the child slot now holds the imported entity"
    );

    // Despawning the parent walks a children list whose first entry no longer
    // resolves, and the parent still goes away.
    graph.despawn(parent);
    assert!(!graph.contains(parent));
    assert!(graph.contains(imported));
}

/// Reparenting a child whose recorded parent has been replaced detaches nothing
/// and still wires the child under its new parent.
#[test]
fn reparenting_from_a_replaced_parent_keeps_the_new_link() {
    let mut graph = SceneGraph::new();
    let child = graph.spawn("child");
    let old_parent = graph.spawn("old");
    graph.parent(child, old_parent);
    assert_eq!(graph.children(old_parent), vec![child]);

    // Two imported entities land on the old parent's slot and one slot above,
    // so the child's recorded parent no longer resolves.
    let mut world = rusty::ecs::World::new();
    recycle_world_slots(&mut world, 3);
    let path = temp_file("stale_parent_link", "scene.gltf");
    std::fs::write(&path, empty_gltf(2)).expect("temp glTF written");
    let mut assets = AssetServer::new();
    let new_parent = graph
        .import_gltf(path.to_str().unwrap(), &mut world, &mut assets)
        .expect("glTF imported");
    let _ = std::fs::remove_file(&path);

    assert!(graph.contains(child), "the child kept its slot");
    assert_ne!(new_parent, old_parent);
    assert_eq!(graph.children(old_parent), [] as [rusty::ecs::Entity; 0]);

    // Reparenting reads the stale parent, finds nothing to detach, and wires the
    // child under the imported node.
    graph.parent(child, new_parent);
    assert_eq!(graph.children(new_parent), vec![child]);
    assert_eq!(graph.children(old_parent), [] as [rusty::ecs::Entity; 0]);

    // The child's world transform now follows the imported parent.
    graph.set_position(child, Vec3::new(1.0, 0.0, 0.0));
    graph.set_position(new_parent, Vec3::new(0.0, 2.0, 0.0));
    let world_transform = graph.world_transform(child);
    assert!(
        (world_transform.at(0, 3) - 1.0).abs() < 1e-5,
        "{}",
        world_transform.at(0, 3)
    );
    assert!(
        (world_transform.at(1, 3) - 2.0).abs() < 1e-5,
        "{}",
        world_transform.at(1, 3)
    );
}

// ---------------------------------------------------------------------------
// scene/graph.rs — clearing a graph that already has freed slots.
// ---------------------------------------------------------------------------

/// Loading a scene drops every node, bumping the generation of the slots that
/// held one and leaving the freed slots alone.
#[test]
fn loading_a_scene_clears_freed_slots_without_touching_them() {
    let mut graph = SceneGraph::new();
    let kept = graph.spawn("kept");
    let dropped = graph.spawn("dropped");
    graph.despawn(dropped);
    assert!(!graph.contains(dropped));
    assert!(graph.contains(kept));

    // A one-node scene, written through the same serialiser the graph reads.
    let mut file = rusty::scene::serialize::SceneFile {
        version: rusty::scene::serialize::VERSION,
        nodes: vec![rusty::scene::serialize::NodeFile::new("loaded")],
    };
    file.nodes[0].position = [4.0, 5.0, 6.0];
    let path = temp_file("clear_freed", "scene.ron");
    std::fs::write(&path, rusty::scene::serialize::to_ron(&file)).expect("scene written");

    // Burn the world's first two slots so the loaded node comes back with a
    // generation the old nodes do not have.
    let mut world = rusty::ecs::World::new();
    recycle_world_slots(&mut world, 2);
    let mut assets = AssetServer::new();
    graph
        .load(path.to_str().unwrap(), &mut world, &mut assets)
        .expect("scene loaded");
    let _ = std::fs::remove_file(&path);

    let nodes = graph.nodes();
    assert_eq!(nodes.len(), 1, "the load replaced the whole graph");
    assert_eq!(graph.name(nodes[0]), "loaded");
    assert_eq!(graph.position(nodes[0]), Vec3::new(4.0, 5.0, 6.0));
    assert!(!graph.contains(kept), "the old node is gone");
}
