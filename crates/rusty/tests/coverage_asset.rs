//! Coverage: file-based texture import — the PNG loader registered in the
//! `LoaderRegistry`, the `AssetServer`'s cached file-texture path (one slot
//! per canonicalized file), the sRGB / mip decisions on imported data, and
//! hot reload re-decoding a changed file through the same slot.
//!
//! Everything here goes through the public API: `AssetServer::load` dispatches
//! to the loader that claims the extension, exactly as an editor or scene
//! loader would.

use rusty::asset::loader::AssetKind;
use rusty::asset::server::AssetServer;
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// A unique temp directory for one test, created and emptied.
fn temp_dir(tag: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!("engine_asset_import_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("temp dir created");
    path
}

/// Write a `width` x `height` PNG whose texel at `(x, y)` is
/// `[x*60, y*100, 128, 255]`, using the same `image` crate the server decodes
/// with.
fn write_gradient_png(path: &std::path::Path, width: u32, height: u32) {
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            rgba.extend_from_slice(&[(x * 60) as u8, (y * 100) as u8, 128, 255]);
        }
    }
    let img = image::RgbaImage::from_raw(width, height, rgba).expect("image built");
    img.save_with_format(path, image::ImageFormat::Png)
        .expect("png written");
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

// ---------------------------------------------------------------------------
// Import: dims, RGBA8, sRGB, alpha, and the per-file cache.
// ---------------------------------------------------------------------------

/// A PNG imported through the loader arrives as RGBA8 at its file dimensions,
/// flagged sRGB, with no invented alpha mask — and the same path loads again
/// from the cache instead of registering a second slot.
#[test]
fn png_file_imports_with_dims_and_srgb() {
    let dir = temp_dir("import");
    let path = dir.join("decal.png");
    write_gradient_png(&path, 4, 2);

    let mut server = AssetServer::new();
    let report = server.load(path.to_str().unwrap()).expect("png import");
    assert_eq!(report.name, "decal");
    assert_eq!(report.textures.len(), 1);
    assert!(report.meshes.is_empty() && report.sounds.is_empty());

    let handle = report.textures[0];
    let data = server.texture(handle).expect("texture");
    assert_eq!((data.width, data.height), (4, 2));
    // Base level only on the CPU side: the mip chain is generated at upload
    // time by the existing `Gpu::upload_texture` seam, not stored in the data.
    assert_eq!(data.rgba.len(), (4 * 2 * 4) as usize);
    assert!(data.srgb, "a PNG is sRGB by specification");
    assert!(!data.has_alpha, "an opaque PNG carries no mask");
    assert_eq!(data.get(0, 0), [0, 0, 128, 255]);
    assert_eq!(data.get(3, 1), [180, 100, 128, 255]);

    // The same path again: one slot, one handle.
    let again = server.load(path.to_str().unwrap()).expect("cached import");
    assert_eq!(again.textures[0], handle);
    assert_eq!(server.handles().len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

/// The same file reached through two different path spellings (given path and
/// canonicalized path) is one texture: the cache keys on the canonicalized
/// path.
#[test]
fn file_texture_cached_by_canonical_path() {
    let dir = temp_dir("cache");
    let as_given = dir.join("tile.png");
    write_solid_png(&as_given, 2, 2, [1, 2, 3, 255]);
    let canonical = std::fs::canonicalize(&as_given).expect("canonical path");

    let mut server = AssetServer::new();
    let first = server
        .load(as_given.to_str().unwrap())
        .expect("load by given path");
    let second = server
        .load(canonical.to_str().unwrap())
        .expect("load by canonical path");
    assert_eq!(
        second.textures[0], first.textures[0],
        "two spellings of one file are one texture"
    );
    assert_eq!(server.handles().len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Hot reload: a changed file re-decodes through the same slot.
// ---------------------------------------------------------------------------

/// Mutating the PNG on disk and polling the watcher updates the cached
/// texture in place — same handle, new pixels and dimensions.
#[test]
fn file_texture_reloads_on_change() {
    let dir = temp_dir("reload");
    let path = dir.join("panel.png");
    write_solid_png(&path, 2, 2, [255, 0, 0, 255]);

    let mut server = AssetServer::new();
    let report = server.load(path.to_str().unwrap()).expect("png import");
    let handle = report.textures[0];
    assert_eq!(
        server.texture(handle).expect("texture").get(0, 0),
        [255, 0, 0, 255]
    );

    server.watch(dir.to_str().unwrap()).expect("watch started");
    write_solid_png(&path, 4, 4, [0, 255, 0, 255]);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    let mut reloaded = false;
    while std::time::Instant::now() < deadline {
        server.poll_hot_reload(true);
        if let Some(data) = server.texture(handle)
            && data.width == 4
            && data.get(0, 0) == [0, 255, 0, 255]
        {
            reloaded = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(
        reloaded,
        "the changed PNG was re-decoded through the same slot"
    );
    server.unwatch();

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Degrade: missing and corrupt files are errors, never panics.
// ---------------------------------------------------------------------------

/// A missing or corrupt PNG fails with an error naming the file and leaves no
/// slot behind; a handle whose file later vanishes resolves to `None`. None of
/// these panic.
#[test]
fn missing_file_degrades_without_panic() {
    let dir = temp_dir("degrade");
    let mut server = AssetServer::new();

    // Missing file.
    let missing = dir.join("ghost.png");
    let err = server.load(missing.to_str().unwrap()).unwrap_err();
    assert!(err.contains(missing.to_str().unwrap()), "{err}");

    // Corrupt file: well-named extension, undecodable content.
    let corrupt = dir.join("corrupt.png");
    std::fs::write(&corrupt, b"definitely not a png").expect("temp file written");
    let err = server.load(corrupt.to_str().unwrap()).unwrap_err();
    assert!(err.contains(corrupt.to_str().unwrap()), "{err}");
    assert!(
        server.handles().is_empty(),
        "a failed import leaves no slot"
    );

    // A file that vanishes after import degrades through the watcher: the
    // poll drops the cached pixels (the import itself stays cached until the
    // watcher says otherwise) and the handle resolves to None, not a panic.
    let path = dir.join("temp.png");
    write_solid_png(&path, 2, 2, [9, 9, 9, 255]);
    let handle = server
        .load(path.to_str().unwrap())
        .expect("png import")
        .textures[0];
    server.watch(dir.to_str().unwrap()).expect("watch started");
    std::fs::remove_file(&path).expect("file removed");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    let mut gone = false;
    while std::time::Instant::now() < deadline {
        server.poll_hot_reload(true);
        if server.texture(handle).is_none() {
            gone = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(gone, "a vanished file degrades to None through the watcher");
    server.unwatch();

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Registration: the PNG loader ships with the server, case-insensitively.
// ---------------------------------------------------------------------------

/// Every `AssetServer` claims `.png` out of the box — lookup is case
/// insensitive, so `PNG` finds the same loader.
#[test]
fn png_loader_registered_by_default() {
    let server = AssetServer::new();
    assert!(
        server.loader("png").is_some(),
        "the png loader ships built in"
    );
    assert!(server.loader("PNG").is_some(), "lookup is case insensitive");
    assert_eq!(server.loader_extensions(), vec!["png".to_string()]);

    let loader = server.loader("png").expect("loader");
    assert_eq!(loader.kind(), AssetKind::Texture);
    assert_eq!(loader.name(), "png texture");
    assert!(loader.hot_reloads(), "a file texture re-decodes on change");
}

// ---------------------------------------------------------------------------
// Sound import: WAV files register as clips under their file stem.
// ---------------------------------------------------------------------------

/// A minimal 16-bit mono 48 kHz WAV holding raw i16 `samples`.
fn wav16_mono48k(samples: &[i16]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        payload.extend_from_slice(&sample.to_le_bytes());
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + payload.len()) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&48_000u32.to_le_bytes());
    out.extend_from_slice(&96_000u32.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

/// A WAV on disk loads through `load_file_sound`, registers under its file
/// stem, and resolves through the returned handle with the decoded samples.
#[test]
fn load_file_sound_registers_the_decoded_clip_under_its_stem() {
    let dir = temp_dir("sound");
    let path = dir.join("jump.wav");
    std::fs::write(&path, wav16_mono48k(&[0, 16384, -16384])).expect("temp WAV written");

    let mut server = AssetServer::new();
    let handle = server
        .load_file_sound(path.to_str().unwrap())
        .expect("WAV sound loads");
    assert_eq!(server.find_clip("jump"), Some(handle));
    assert_eq!(server.clips(), vec![handle]);
    let clip = server.clip(handle).expect("clip resolves");
    assert_eq!(
        clip.name, "wav",
        "the slot keeps the file stem, not the clip name"
    );
    assert_eq!(clip.samples.len(), 3);
    assert!((clip.samples[1] - 0.5).abs() < 1e-6);
    assert!((clip.samples[2] + 0.5).abs() < 1e-6);

    let _ = std::fs::remove_dir_all(&dir);
}

/// A missing file and a non-WAV file fail with errors naming the path and
/// register no clip slot.
#[test]
fn load_file_sound_missing_and_non_wav_degrade() {
    let dir = temp_dir("sound_degrade");
    let mut server = AssetServer::new();

    let missing = dir.join("ghost.wav");
    let err = server
        .load_file_sound(missing.to_str().unwrap())
        .unwrap_err();
    assert!(err.contains(missing.to_str().unwrap()), "{err}");

    let bogus = dir.join("bogus.wav");
    std::fs::write(&bogus, b"definitely not a wav").expect("temp file written");
    let err = server.load_file_sound(bogus.to_str().unwrap()).unwrap_err();
    assert!(err.contains(bogus.to_str().unwrap()), "{err}");
    assert!(server.clips().is_empty(), "a failed load leaves no slot");

    let _ = std::fs::remove_dir_all(&dir);
}
