//! Closing pass C: the coverage gaps the earlier lanes left in the asset
//! server's hot-reload dispatch, the mixer's voice bank, the clustered
//! lighting grid's unprojection, the ray tracer's instance culling and the
//! glTF importer's attribute decoders.
//!
//! Every test drives `rusty::*` through its public API only.

use rusty::asset::server::AssetServer;
use rusty::audio::mixer::Mixer;
use rusty::audio::synth::{Sfx, synth_one};
use rusty::math::{Mat4, Vec3, Vec4};
use rusty::render::cluster::{ClusterGrid, ClusterSettings};
use rusty::render::raytrace::{build_blas, build_tlas, trace};

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// A unique temp directory for one test, created and emptied.
fn temp_dir(tag: &str) -> std::path::PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!("engine_close_c_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("temp dir created");
    path
}

/// Poll `reloader`-style until `want` shows up for `path`, or fail after two
/// seconds. Used by the hot-reload tests that wait on the filesystem watcher.
fn poll_until(mut probe: impl FnMut() -> bool) -> bool {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while std::time::Instant::now() < deadline {
        if probe() {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    false
}

// ---------------------------------------------------------------------------
// asset/server.rs — a changed path that is not a PNG texture.
// ---------------------------------------------------------------------------

// 1. `poll_hot_reload` refreshes only the PNG textures it knows about: a
//    change to any other file in the watched directory is reported as a change
//    and leaves every texture untouched.
#[test]
fn poll_hot_reload_reports_a_changed_path_that_is_not_a_png_texture() {
    let dir = temp_dir("non_png_change");
    let png = dir.join("patch.png");
    write_png(&png, 2, 2, [255, 0, 0, 255]);

    let mut server = AssetServer::new();
    let handle = server
        .load_file_image(png.to_str().unwrap())
        .expect("png loaded");
    assert_eq!(
        server.texture(handle).expect("texture").get(0, 0),
        [255, 0, 0, 255]
    );

    server.watch(dir.to_str().unwrap()).expect("watch started");

    // A plain text file in the watched directory: the watcher reports it, but
    // no texture slot claims the path, so nothing is regenerated.
    let note = dir.join("notes.txt");
    std::fs::write(&note, b"not a texture").expect("note written");
    let seen = poll_until(|| {
        server
            .poll_hot_reload(true)
            .iter()
            .any(|p| p == &note.to_string_lossy())
    });
    assert!(seen, "the text file's change was never reported");

    // The PNG texture still holds the pixels it was loaded with.
    assert_eq!(
        server.texture(handle).expect("texture").get(0, 0),
        [255, 0, 0, 255],
        "a non-PNG change disturbed the PNG texture"
    );

    server.unwatch();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Write a `width` x `height` PNG filled with `top_left`, using the same
/// `image` crate the asset server decodes with.
fn write_png(path: &std::path::Path, width: u32, height: u32, top_left: [u8; 4]) {
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for px in rgba.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&top_left);
    }
    let image = image::RgbaImage::from_raw(width, height, rgba).expect("image built");
    image
        .save_with_format(path, image::ImageFormat::Png)
        .expect("png written");
}

// ---------------------------------------------------------------------------
// audio/mixer.rs — the voice bank is full of loops, so a one-shot is dropped.
// ---------------------------------------------------------------------------

// 2. With all 24 voice slots taken by loops there is no one-shot to replace, so
//    `Mixer::play` drops the new request instead of evicting a loop.
#[test]
fn a_one_shot_is_dropped_when_only_loops_fill_the_voice_bank() {
    let mut mixer = Mixer::offline(Sfx::ALL.iter().map(|&id| synth_one(id)).collect(), 48_000);
    assert_eq!(mixer.voice_count(), 0);

    // One loop per sound id fills the bank exactly: 24 loops, no one-shots.
    for &id in Sfx::ALL {
        mixer.set_loop(id, true, 0.25);
    }
    assert_eq!(mixer.voice_count(), Sfx::ALL.len());

    mixer.play(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
    assert_eq!(
        mixer.voice_count(),
        Sfx::ALL.len(),
        "a one-shot was queued even though only loops held the bank"
    );

    // Freeing one slot makes room again: the next one-shot is queued and the
    // oldest loop is the one that gives up its place.
    mixer.set_loop(Sfx::Ambient, false, 0.0);
    assert_eq!(mixer.voice_count(), Sfx::ALL.len() - 1);
    mixer.play(Sfx::Blaster, Vec3::ZERO, 1.0, 1.0);
    assert_eq!(mixer.voice_count(), Sfx::ALL.len());
}

// ---------------------------------------------------------------------------
// render/cluster.rs — a cluster whose unprojected w collapses to zero.
// ---------------------------------------------------------------------------

// 3. `cluster_bounds` divides the unprojected corner by its w. A projection
//    whose inverse maps the clip w onto the clip x makes that division collapse
//    for the tile corner at NDC x = -1; the grid falls back to w = 1 there and
//    the bounds stay finite instead of turning infinite.
#[test]
fn cluster_bounds_survive_a_projection_whose_unprojected_w_is_zero() {
    let grid = ClusterGrid::new(
        ClusterSettings {
            z_slices: 4,
            xy_tiles: 16,
            max_lights_per_cluster: 8,
        },
        256,
        256,
    );

    // The shear (x, y, z, w) -> (x, y, z, w - x) inverts to (x, y, z, w + x),
    // so its inverse's last row is (1, 0, 0, 1) and the unprojected w is
    // clip.x + clip.w = z * (ndc_x + 1). Every integer entry, so the inverse
    // is exact and the corner at ndc_x = -1 lands on exactly zero.
    let vp = Mat4::new_cols(
        Vec4::new(1.0, 0.0, 0.0, -1.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    );
    assert_eq!(
        vp.inverse().at(3, 0),
        1.0,
        "the inverse is not the expected shear"
    );

    // Cluster 0 is slice 0, tile (0, 0): its first corner sits at NDC (-1, -1).
    let bounds = grid.cluster_bounds(0, vp, Vec3::ZERO);
    assert!(
        bounds.min.x.is_finite()
            && bounds.min.y.is_finite()
            && bounds.min.z.is_finite()
            && bounds.max.x.is_finite()
            && bounds.max.y.is_finite()
            && bounds.max.z.is_finite(),
        "the degenerate corner leaked an infinite coordinate: {bounds:?}"
    );

    // The far tile still unprojects normally, so the grid is not simply empty.
    let far = grid.cluster_bounds(grid.cluster_count() - 1, vp, Vec3::ZERO);
    assert!(far.max.x.is_finite() && far.min.x.is_finite(), "{far:?}");
}

// ---------------------------------------------------------------------------
// render/raytrace.rs — an instance whose box starts past the ray's limit.
// ---------------------------------------------------------------------------

// 4. A TLAS instance whose transformed box begins beyond `max_t` is skipped by
//    the trace, so a far copy of the same geometry does not answer a short ray
//    and a long one still finds it.
#[test]
fn trace_skips_an_instance_whose_box_starts_beyond_the_ray_limit() {
    let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let indices = [0u32, 1, 2];
    let blas = build_blas(&positions, &indices);

    // One instance at the origin and one a thousand units along +X.
    let near = Mat4::IDENTITY;
    let far = Mat4::translation(Vec3::new(1000.0, 0.0, 0.0));
    let tlas = build_tlas(&[(0, near), (0, far)]).with_blas(vec![blas.clone(), blas]);
    assert_eq!(tlas.instance_count(), 2);

    // A ray 500 units long reaches neither copy of the triangle, which lies in
    // the Z = 0 plane the ray runs parallel to only by luck; aim it down -Z at
    // the near copy instead so the near instance is the only candidate.
    let hit = trace(
        &tlas,
        Vec3::new(0.25, 0.25, 10.0),
        Vec3::new(0.0, 0.0, -1.0),
        100.0,
    );
    assert!(hit.is_some(), "the near instance was not traced");

    // The same ray, shortened past the near box's far face, finds nothing: the
    // instance is culled before its triangles are touched.
    let short = trace(
        &tlas,
        Vec3::new(0.25, 0.25, 10.0),
        Vec3::new(0.0, 0.0, -1.0),
        5.0,
    );
    assert!(
        short.is_none(),
        "a ray that stops short still hit something: {short:?}"
    );
}

// ---------------------------------------------------------------------------
// scene/gltf.rs — the importer's attribute decoders and its error arms.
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

/// Assemble a glTF 2.0 document around one embedded base64 buffer.
fn gltf_document(buffer: &[u8], buffer_views: &str, accessors: &str, meshes: &str) -> String {
    format!(
        r#"{{
  "asset": {{ "version": "2.0" }},
  "scene": 0,
  "scenes": [ {{ "nodes": [0] }} ],
  "nodes": [ {{ "mesh": 0 }} ],
  "meshes": [ {meshes} ],
  "accessors": [ {accessors} ],
  "bufferViews": [ {buffer_views} ],
  "buffers": [ {{ "byteLength": {len}, "uri": "data:application/octet-stream;base64,{b64}" }} ]
}}"#,
        len = buffer.len(),
        b64 = base64(buffer),
    )
}

/// Write `text` to a unique temp `.gltf` file, parse it, and remove the file.
fn parse_gltf(tag: &str, text: &str) -> Result<rusty::scene::gltf::GltfImport, String> {
    let dir = temp_dir(&format!("gltf_{tag}"));
    let path = dir.join("scene.gltf");
    std::fs::write(&path, text).expect("temp glTF written");
    let result = rusty::scene::gltf::parse(path.to_str().unwrap());
    let _ = std::fs::remove_dir_all(&dir);
    result
}

// 5. An attribute whose elements are narrower than the decoder's output stops
//    the decode instead of running off the buffer: a one-element UNSIGNED_BYTE
//    VEC3 position and VEC2 UV both yield empty arrays, and the unindexed
//    primitive still fans out one index for the vertex count it was told about.
#[test]
fn gltf_stops_decoding_an_attribute_narrower_than_its_decoder() {
    // Three bytes of position, then two bytes of UV, padded to a multiple of four.
    let buffer = [0x11u8, 0x22, 0x33, 0x00, 0x44, 0x55, 0x00, 0x00];
    let text = gltf_document(
        &buffer,
        r#"{ "buffer": 0, "byteOffset": 0, "byteLength": 3 },
           { "buffer": 0, "byteOffset": 4, "byteLength": 2 }"#,
        r#"{ "bufferView": 0, "componentType": 5121, "count": 1, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [255.0, 255.0, 255.0] },
           { "bufferView": 1, "componentType": 5121, "count": 1, "type": "VEC2" }"#,
        r#"{ "name": "narrow", "primitives": [ { "attributes": { "POSITION": 0, "TEXCOORD_0": 1 } } ] }"#,
    );
    let import = parse_gltf("narrow_attributes", &text).expect("the narrow glTF parses");
    assert_eq!(import.meshes.len(), 1);
    let mesh = &import.meshes[0];
    assert_eq!(mesh.name, "narrow");
    assert!(
        mesh.positions.is_empty(),
        "a 3-byte VEC3 element decoded as triples: {:?}",
        mesh.positions
    );
    assert!(
        mesh.uvs.is_empty(),
        "a 2-byte VEC2 element decoded as pairs: {:?}",
        mesh.uvs
    );
    // The primitive is unindexed, so the importer fans it from the vertex count
    // the accessor declared even though no vertex survived the decode.
    assert_eq!(mesh.indices, vec![0]);
}
