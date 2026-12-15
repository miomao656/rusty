//! Coverage: async file-texture decode (plan §A3) — `AssetServer`'s
//! worker-thread prefetch queue: a handle that is valid immediately with
//! placeholder pixels, deterministic pending state until collection,
//! `poll_async`/`wait_async` collection, named failures that stay cached by
//! canonical key, and the worker-decode → poll → upload → next-frame proof
//! on an offscreen `Engine` (the sync loader's behaviour is covered by
//! `coverage_asset.rs` and unchanged here).
//!
//! Determinism note: a prefetch is "pending" purely from its slot state —
//! the worker finishing does not clear it, only collection does — so the
//! immediate-pending assertions hold however fast the worker runs. Poll
//! loops below run on `wait_async`-bounded deadlines, never unbounded.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use rusty::asset::server::{AssetServer, TextureHandle};
use rusty::asset::texture::{TexId, placeholder};
use rusty::engine::Engine;
use rusty::math::{Mat4, Vec3};
use rusty::render::backend::Camera;
use rusty::render::mesh::{GpuMesh, MeshBuilder, Vertex};
use rusty::render::renderer::{Draw, Material};

const WAIT: Duration = Duration::from_secs(5);

// ---------------------------------------------------------------------------
// Helpers (the `coverage_asset.rs` temp/PNG pattern).
// ---------------------------------------------------------------------------

/// A unique temp directory for one test, created and emptied.
fn temp_dir(tag: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!("engine_asset_async_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("temp dir created");
    path
}

/// Write a `width` x `height` PNG filled with one colour.
fn write_solid_png(path: &std::path::Path, width: u32, height: u32, color: [u8; 4]) {
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for px in rgba.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&color);
    }
    let img = image::RgbaImage::from_raw(width, height, rgba).expect("image built");
    img.save_with_format(path, image::ImageFormat::Png)
        .expect("png written");
}

/// Collect `handle` by polling (never `wait_async`) until it leaves the
/// pending state or the deadline passes; returns every handle any poll
/// reported, in order.
fn poll_until_settled(server: &mut AssetServer, handle: TextureHandle) -> Vec<TextureHandle> {
    let deadline = Instant::now() + WAIT;
    let mut reported = Vec::new();
    while server.is_async_pending(handle) && Instant::now() < deadline {
        reported.extend(server.poll_async());
        std::thread::sleep(Duration::from_millis(5));
    }
    // One last drain for a completion that landed as the loop exited.
    reported.extend(server.poll_async());
    reported
}

// ---------------------------------------------------------------------------
// Prefetch + placeholder: valid handle, pending state, placeholder pixels.
// ---------------------------------------------------------------------------

/// A prefetch returns at once: the handle is pending, `texture()` hands out
/// the 4x4 magenta/black placeholder, and there is no error yet.
#[test]
fn prefetch_is_pending_with_placeholder_pixels() {
    let dir = temp_dir("pending");
    let path = dir.join("wall.png");
    write_solid_png(&path, 8, 8, [200, 30, 30, 255]);

    let mut server = AssetServer::new();
    let handle = server.load_file_texture_async(path.to_str().unwrap());

    assert!(
        server.is_async_pending(handle),
        "a fresh prefetch is pending until collected, however fast the worker is"
    );
    assert_eq!(server.async_error(handle), None);
    let data = server.texture(handle).expect("placeholder resolves");
    let expected = placeholder();
    assert_eq!((data.width, data.height), (4, 4));
    assert_eq!(data.rgba, expected.rgba);
    assert_eq!(data.get(0, 0), [255, 0, 255, 255], "magenta corner");
    assert_eq!(data.get(1, 0), [0, 0, 0, 255], "black checker texel");
    assert!(data.srgb && !data.has_alpha);
    assert_eq!(server.name_of(handle), "wall");

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// wait_async: decoded pixels, settled state, empty poll afterwards.
// ---------------------------------------------------------------------------

/// `wait_async` collects the decode: the texture is byte-identical to the
/// synchronous loader's result, the handle is no longer pending, a later
/// poll reports nothing, and waiting again on the ready handle is `true`.
#[test]
fn wait_async_collects_the_decoded_pixels() {
    let dir = temp_dir("wait");
    let path = dir.join("floor.png");
    write_solid_png(&path, 4, 2, [10, 200, 60, 255]);

    // The synchronous oracle.
    let mut sync_server = AssetServer::new();
    let sync_handle = sync_server
        .load_file_texture(path.to_str().unwrap())
        .expect("sync load");
    let sync_data = sync_server
        .texture(sync_handle)
        .expect("sync texture")
        .clone();

    let mut server = AssetServer::new();
    let handle = server.load_file_texture_async(path.to_str().unwrap());
    assert!(server.is_async_pending(handle));
    assert!(
        server.wait_async(handle, WAIT),
        "the decode completes well within the timeout"
    );
    assert!(!server.is_async_pending(handle));
    assert_eq!(server.async_error(handle), None);

    let data = server.texture(handle).expect("decoded texture");
    assert_eq!((data.width, data.height), (4, 2));
    assert_eq!(data.rgba, sync_data.rgba, "async decode == sync decode");
    assert_eq!(data.get(3, 1), [10, 200, 60, 255]);

    assert!(
        server.poll_async().is_empty(),
        "wait_async already collected the job; poll must not repeat it"
    );
    assert!(
        server.wait_async(handle, Duration::ZERO),
        "an already-ready handle waits true, even with a zero timeout"
    );

    // The completed slot is cached like a sync load: the sync loader returns
    // the same handle instead of registering a second slot.
    let again = server
        .load_file_texture(path.to_str().unwrap())
        .expect("sync load after async");
    assert_eq!(again, handle);
    assert_eq!(server.handles().len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// poll_async: collects a finished job exactly once.
// ---------------------------------------------------------------------------

/// Polling collects the completed job exactly once: the handle appears in
/// exactly one poll's results, later polls are empty, and the pixels are the
/// decoded ones.
#[test]
fn poll_async_collects_a_completed_job_once() {
    let dir = temp_dir("poll");
    let path = dir.join("panel.png");
    write_solid_png(&path, 2, 2, [40, 50, 220, 255]);

    let mut server = AssetServer::new();
    let handle = server.load_file_texture_async(path.to_str().unwrap());

    let reported = poll_until_settled(&mut server, handle);
    assert_eq!(
        reported,
        vec![handle],
        "the completed job is reported exactly once"
    );
    assert!(!server.is_async_pending(handle));
    assert_eq!(server.async_error(handle), None);
    assert!(server.poll_async().is_empty(), "no repeat report");
    let data = server.texture(handle).expect("decoded texture");
    assert_eq!(data.get(0, 0), [40, 50, 220, 255]);

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Failures: named error, placeholder kept, sticky canonical cache.
// ---------------------------------------------------------------------------

/// A missing file fails the prefetch (never the call): `wait_async` is
/// `false`, `async_error` names the path, the placeholder stays, and both a
/// later async prefetch and the synchronous loader return the same cached
/// handle (the documented sticky-failure rule).
#[test]
fn missing_file_prefetch_fails_and_stays_cached() {
    let dir = temp_dir("missing");
    let missing = dir.join("ghost.png");

    let mut server = AssetServer::new();
    let handle = server.load_file_texture_async(missing.to_str().unwrap());
    assert!(server.is_async_pending(handle), "pending until collected");

    assert!(
        !server.wait_async(handle, WAIT),
        "a failed prefetch never reports ready"
    );
    assert!(!server.is_async_pending(handle));
    let error = server
        .async_error(handle)
        .expect("failure message recorded")
        .to_string();
    assert!(
        error.contains(missing.to_str().unwrap()),
        "the error names the path: {error}"
    );
    assert!(
        !server.wait_async(handle, Duration::ZERO),
        "a failed handle stays failed"
    );

    // The placeholder is what renders now.
    let data = server.texture(handle).expect("failed slot keeps pixels");
    assert_eq!((data.width, data.height), (4, 4));
    assert_eq!(data.rgba, placeholder().rgba);

    // Sticky cache: neither loader form registers a second slot or retries.
    assert_eq!(
        server.load_file_texture_async(missing.to_str().unwrap()),
        handle
    );
    assert_eq!(
        server
            .load_file_texture(missing.to_str().unwrap())
            .expect("cached failed slot returns its handle"),
        handle
    );
    assert_eq!(server.handles().len(), 1);
    assert!(server.async_error(handle).is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

/// A corrupt file fails the same way, and `poll_async` never reports the
/// failed handle as ready (failures surface only via `async_error`).
#[test]
fn corrupt_file_prefetch_fails_and_poll_never_reports_it() {
    let dir = temp_dir("corrupt");
    let corrupt = dir.join("broken.png");
    std::fs::write(&corrupt, b"definitely not a png").expect("temp file written");

    let mut server = AssetServer::new();
    let handle = server.load_file_texture_async(corrupt.to_str().unwrap());
    let reported = poll_until_settled(&mut server, handle);

    assert!(
        !reported.contains(&handle),
        "poll_async reports successes only; the failure is not dressed as ready"
    );
    assert!(!server.is_async_pending(handle));
    let error = server
        .async_error(handle)
        .expect("failure message recorded")
        .to_string();
    assert!(
        error.contains(corrupt.to_str().unwrap()),
        "the error names the path: {error}"
    );
    assert_eq!(
        server.texture(handle).expect("placeholder").rgba,
        placeholder().rgba
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Cache identity: same path, same handle, whichever loader comes first.
// ---------------------------------------------------------------------------

/// Prefetching one path twice is one slot and one handle; prefetching a
/// path the synchronous loader already loaded returns that handle, not
/// pending, with no second slot.
#[test]
fn prefetch_twice_and_after_sync_load_share_the_handle() {
    let dir = temp_dir("cache");
    let path = dir.join("tile.png");
    write_solid_png(&path, 2, 2, [1, 2, 3, 255]);
    let other = dir.join("stone.png");
    write_solid_png(&other, 2, 2, [9, 9, 9, 255]);

    let mut server = AssetServer::new();
    let first = server.load_file_texture_async(path.to_str().unwrap());
    let second = server.load_file_texture_async(path.to_str().unwrap());
    assert_eq!(first, second, "same path prefetches once");
    assert_eq!(server.handles().len(), 1);
    assert!(server.wait_async(first, WAIT));

    // Sync first, then async: the async call is a cache hit, never pending.
    let synced = server
        .load_file_texture(other.to_str().unwrap())
        .expect("sync load");
    let prefetched = server.load_file_texture_async(other.to_str().unwrap());
    assert_eq!(prefetched, synced);
    assert!(
        !server.is_async_pending(prefetched),
        "an already-loaded path is ready, not pending"
    );
    assert_eq!(server.handles().len(), 2);
    assert!(server.poll_async().is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Lifetime: dropping the server under a running worker is safe.
// ---------------------------------------------------------------------------

/// Dropping an `AssetServer` with an in-flight prefetch neither panics nor
/// hangs: the worker's late send simply fails. The test then keeps running
/// briefly so a wedged thread would surface as a slow/hung test.
#[test]
fn dropping_server_with_inflight_prefetch_is_safe() {
    let dir = temp_dir("drop");
    let path = dir.join("big.png");
    write_solid_png(&path, 64, 64, [123, 45, 67, 255]);

    {
        let mut server = AssetServer::new();
        let _handle = server.load_file_texture_async(path.to_str().unwrap());
        // Drop with the job uncollected (in flight or just finished — either
        // way the drop must be clean).
    }
    std::thread::sleep(Duration::from_millis(100));
    // A fresh server is unaffected by the dropped one's worker.
    let mut server = AssetServer::new();
    let handle = server.load_file_texture_async(path.to_str().unwrap());
    assert!(server.wait_async(handle, WAIT));
    assert_eq!(
        server.texture(handle).expect("texture").get(0, 0),
        [123, 45, 67, 255]
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// wait_async edges: unknown and already-ready handles.
// ---------------------------------------------------------------------------

/// `wait_async` answers immediately for handles that need no decode: an
/// unknown handle is `false` (and has no texture, error, or pending state);
/// an already-ready procedural texture is `true`.
#[test]
fn wait_async_unknown_is_false_and_ready_is_true() {
    let mut server = AssetServer::new();
    let unknown = TextureHandle(999);
    assert!(!server.is_async_pending(unknown));
    assert_eq!(server.async_error(unknown), None);
    assert!(server.texture(unknown).is_none());
    assert!(
        !server.wait_async(unknown, WAIT),
        "an unknown handle is never ready"
    );
    assert!(server.poll_async().is_empty());

    let ready = server.add_procedural_texture("rust", TexId::Rust, 64);
    assert!(server.wait_async(ready, Duration::ZERO));
    assert!(!server.is_async_pending(ready));
    assert_eq!(server.async_error(ready), None);
}

// ---------------------------------------------------------------------------
// Concurrency: several prefetches settle independently.
// ---------------------------------------------------------------------------

/// Two concurrent prefetches of different colours both settle: each is
/// reported once, each resolves to its own decoded pixels.
#[test]
fn concurrent_prefetches_settle_independently() {
    let dir = temp_dir("multi");
    let red = dir.join("red.png");
    write_solid_png(&red, 4, 4, [220, 30, 30, 255]);
    let blue = dir.join("blue.png");
    write_solid_png(&blue, 4, 4, [30, 30, 220, 255]);

    let mut server = AssetServer::new();
    let red_handle = server.load_file_texture_async(red.to_str().unwrap());
    let blue_handle = server.load_file_texture_async(blue.to_str().unwrap());
    assert_ne!(red_handle, blue_handle);

    let deadline = Instant::now() + WAIT;
    let mut reported: Vec<TextureHandle> = Vec::new();
    while reported.len() < 2 && Instant::now() < deadline {
        reported.extend(server.poll_async());
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(reported.len(), 2, "both jobs reported: {reported:?}");
    assert!(reported.contains(&red_handle) && reported.contains(&blue_handle));
    assert!(!server.is_async_pending(red_handle));
    assert!(!server.is_async_pending(blue_handle));
    assert_eq!(server.async_error(red_handle), None);
    assert_eq!(server.async_error(blue_handle), None);
    assert_eq!(
        server.texture(red_handle).expect("red").get(0, 0),
        [220, 30, 30, 255]
    );
    assert_eq!(
        server.texture(blue_handle).expect("blue").get(0, 0),
        [30, 30, 220, 255]
    );
    assert!(server.poll_async().is_empty(), "nothing is reported twice");

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Next-frame upload proof: placeholder frame → wait → upload → next frame.
// ---------------------------------------------------------------------------

/// Serialise GPU device creation across this test binary (the lavapipe
/// workaround `coverage_render.rs` documents).
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Disable the post chain so frames are a pure function of the draws
/// (mirrors `coverage_draw_model.rs`).
fn isolate(engine: &mut Engine) {
    let renderer = &mut engine.renderer;
    renderer.taa_enabled = false;
    renderer.fxaa_enabled = false;
    renderer.dof_enabled = false;
    renderer.ssao_enabled = false;
    renderer.ssr_enabled = false;
    renderer.bloom_iterations = 0;
    renderer.bloom_intensity = 0.0;
    renderer.vignette = 0.0;
    renderer.exposure = 1.0;
}

/// Mean (R, G, B) of the centre crop of an `Engine::read_pixels` frame.
/// `read_pixels` returns BGRA8 (the swapchain format — see
/// `coverage_transparency.rs`), so bytes 0/2 are un-swizzled here.
fn centre_means(frame: &[u8], w: u32, x0: u32, y0: u32, cw: u32, ch: u32) -> (f64, f64, f64) {
    let (mut sr, mut sg, mut sb, mut n) = (0u64, 0u64, 0u64, 0u64);
    for y in y0..y0 + ch {
        for x in x0..x0 + cw {
            let i = ((y * w + x) * 4) as usize;
            sb += frame[i] as u64;
            sg += frame[i + 1] as u64;
            sr += frame[i + 2] as u64;
            n += 1;
        }
    }
    let n = n as f64;
    (sr as f64 / n, sg as f64 / n, sb as f64 / n)
}

/// How many centre-crop pixels differ between two frames. (A mean-byte
/// comparison would be the wrong discriminator here: magenta/black and
/// green have similar luminance but disjoint hues.)
fn differing_pixels(a: &[u8], b: &[u8], w: u32, x0: u32, y0: u32, cw: u32, ch: u32) -> usize {
    let mut count = 0;
    for y in y0..y0 + ch {
        for x in x0..x0 + cw {
            let i = ((y * w + x) * 4) as usize;
            if a[i..i + 4] != b[i..i + 4] {
                count += 1;
            }
        }
    }
    count
}

/// The §A3 upload proof, end to end on an offscreen `Engine`: prefetch a
/// solid-green PNG, upload the *placeholder* bytes as a material override
/// and render (magenta-dominant pixels), collect the decode with
/// `wait_async`, re-upload the decoded bytes through a fresh override, and
/// render again (green-dominant pixels, a visibly different frame). The
/// upload step stays the app's, exactly as with the synchronous loader.
#[test]
fn async_decode_uploads_on_the_next_frame() {
    let _gpu = gpu_lock();
    let dir = temp_dir("upload");
    let path = dir.join("leaf.png");
    write_solid_png(&path, 4, 4, [30, 220, 40, 255]);

    let (w, h) = (128u32, 128u32);
    let mut engine = Engine::new(None, None, w, h, 1.0 / 60.0, 1);
    isolate(&mut engine);
    // Yaw π looks down -X at a YZ-plane quad; at 60 units the 64-unit quad
    // spans roughly pixels 30..98, so the 40..88 centre crop is all quad.
    engine.camera = Camera::new(
        Vec3::new(60.0, 0.0, 0.0),
        std::f32::consts::PI,
        0.0,
        w as f32 / h as f32,
    );

    let mut mb = MeshBuilder::new();
    let corner = |y: f32, z: f32, uv: [f32; 2]| {
        Vertex::colored(
            Vec3::new(0.0, y, z),
            Vec3::X,
            uv,
            Vec3::Y,
            [1.0, 1.0, 1.0, 1.0],
        )
    };
    mb.quad(
        corner(-32.0, -32.0, [0.0, 0.0]),
        corner(32.0, -32.0, [1.0, 0.0]),
        corner(32.0, 32.0, [1.0, 1.0]),
        corner(-32.0, 32.0, [0.0, 1.0]),
    );
    let mesh = engine
        .renderer
        .add_mesh(GpuMesh::new(&engine.gpu.device, &mb));

    let render_with = |engine: &mut Engine, material: u32| -> Vec<u8> {
        let mut view = engine.build_scene_view();
        view.time = 0.0;
        view.draws.push(Draw {
            mesh,
            material,
            model: Mat4::IDENTITY,
        });
        engine.render_view(view);
        engine.read_pixels().expect("offscreen frame")
    };

    // Frame 1: the prefetch is in flight; upload what `texture()` hands out
    // now — the placeholder.
    let handle = engine
        .assets
        .load_file_texture_async(path.to_str().unwrap());
    assert!(engine.assets.is_async_pending(handle));
    let placeholder_material = {
        let data = engine.assets.texture(handle).expect("placeholder");
        assert_eq!((data.width, data.height), (4, 4));
        engine.renderer.add_material_override(
            Material::new(TexId::Rock).rough(1.0).override_albedo(),
            Some((&data.rgba, data.width, data.height)),
            None,
        )
    };
    let placeholder_frame = render_with(&mut engine, placeholder_material);
    let (pr, pg, pb) = centre_means(&placeholder_frame, w, 40, 40, 48, 48);
    assert!(
        pr - pg > 30.0 && pb - pg > 30.0,
        "placeholder frame is not magenta-dominant: r={pr} g={pg} b={pb}"
    );

    // Collect the worker decode, then upload those bytes (next frame).
    assert!(engine.assets.wait_async(handle, WAIT), "decode completes");
    assert!(!engine.assets.is_async_pending(handle));
    let decoded_material = {
        let data = engine.assets.texture(handle).expect("decoded texture");
        assert_eq!(data.get(0, 0), [30, 220, 40, 255]);
        engine.renderer.add_material_override(
            Material::new(TexId::Rock).rough(1.0).override_albedo(),
            Some((&data.rgba, data.width, data.height)),
            None,
        )
    };
    let decoded_frame = render_with(&mut engine, decoded_material);
    let (dr, dg, db) = centre_means(&decoded_frame, w, 40, 40, 48, 48);
    assert!(
        dg - dr > 30.0 && dg - db > 30.0,
        "decoded frame is not green-dominant: r={dr} g={dg} b={db}"
    );
    assert!(
        differing_pixels(&decoded_frame, &placeholder_frame, w, 40, 40, 48, 48) > 500,
        "the decoded upload did not change the frame"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
