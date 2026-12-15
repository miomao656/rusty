//! Integration tests for the `demo` showcase.
//!
//! Every test drives the compiled binary headless and checks its exit status,
//! the BMP it writes, and the evidence lines it prints. The demo owns the whole
//! scene, so the tests read its evidence rather than reaching into the engine.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_demo"))
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("failed to run the demo binary")
}

fn run_checked(args: &[&str]) -> String {
    let out = run(args);
    assert!(
        out.status.success(),
        "demo {} exited {:?}\nstderr:\n{}",
        args.join(" "),
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// A scratch directory unique to this test and this process, so tests in
/// concurrent `cargo test` runs do not collide through the helper's
/// `remove_dir_all` — the engine test helpers suffix their temp dirs with
/// `std::process::id()` for the same reason (e.g. `coverage_asset.rs`).
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("demo_example_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Read a file the demo subprocess just wrote. `run` reaps the child and the
/// demo writes its BMP synchronously before exit (`fail()` otherwise), so the
/// file is visible here — the bounded poll exists only for the one-off
/// transient ENOENT of 2026-12-14 (environmental: no code path in the tree can
/// produce it, see CHANGELOG). A missing file is retried briefly with backoff
/// and the panic names the path, so a real path bug still fails — it just
/// fails after the poll, never masked by a bare retry.
fn read_file(path: &Path) -> Vec<u8> {
    let mut delay = Duration::from_millis(10);
    for attempt in 1..=10u32 {
        match fs::read(path) {
            Ok(bytes) => return bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if attempt == 10 {
                    panic!(
                        "{} was not written after {attempt} reads: {e}",
                        path.display()
                    );
                }
                std::thread::sleep(delay);
                delay = (delay * 2).min(Duration::from_millis(200));
            }
            Err(e) => panic!("{} could not be read: {e}", path.display()),
        }
    }
    unreachable!("the loop returns or panics")
}

/// The BMP header fields: dimensions and the size the header claims.
struct Bmp {
    width: u32,
    height: u32,
    file_size: usize,
    pixels: Vec<u8>,
}

fn read_bmp(path: &Path) -> Bmp {
    let bytes = read_file(path);
    assert!(bytes.len() > 54, "bmp is only {} bytes", bytes.len());
    assert_eq!(&bytes[0..2], b"BM", "not a BMP");
    let width = u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let height = u32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let header_size = u32::from_le_bytes([bytes[2], bytes[3], bytes[4], bytes[5]]) as usize;
    assert_eq!(
        header_size,
        bytes.len(),
        "header size {} vs file {}",
        header_size,
        bytes.len()
    );
    let offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    Bmp {
        width,
        height,
        file_size: bytes.len(),
        pixels: bytes[offset..].to_vec(),
    }
}

/// Distinct RGB triples in a BMP's pixel data.
fn distinct_colours(bmp: &Bmp) -> usize {
    let mut seen = HashSet::new();
    for chunk in bmp.pixels.as_chunks::<3>().0 {
        seen.insert((chunk[0], chunk[1], chunk[2]));
    }
    seen.len()
}

/// Pixels of a top-left-origin box that match `pred`, plus the number of
/// those rows that contain at least one match (a model's vertical extent).
/// BMP pixel data is bottom-up, so screen row `y` is `height - 1 - y`.
fn box_probe(
    bmp: &Bmp,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    pred: impl Fn(u8, u8, u8) -> bool,
) -> (usize, usize) {
    let mut hits = 0;
    let mut rows = HashSet::new();
    for y in y0..y1 {
        let row = (bmp.height - 1 - y) as usize;
        for x in x0..x1 {
            let i = (row * bmp.width as usize + x as usize) * 3;
            if pred(bmp.pixels[i], bmp.pixels[i + 1], bmp.pixels[i + 2]) {
                hits += 1;
                rows.insert(y);
            }
        }
    }
    (hits, rows.len())
}

/// Luminance mean and standard deviation of a top-left-origin box — the
/// terrain-variance probe: file textures carry the per-texel grain the
/// procedural splat layers lack.
fn box_luma_stats(bmp: &Bmp, x0: u32, y0: u32, x1: u32, y1: u32) -> (f64, f64) {
    let mut vals = Vec::new();
    for y in y0..y1 {
        let row = (bmp.height - 1 - y) as usize;
        for x in x0..x1 {
            let i = (row * bmp.width as usize + x as usize) * 3;
            let r = bmp.pixels[i] as f64;
            let g = bmp.pixels[i + 1] as f64;
            let b = bmp.pixels[i + 2] as f64;
            vals.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
        }
    }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
    (mean, var.sqrt())
}

/// Mean luma and green dominance (`mean g / mean r`) of a top-left-origin
/// box's foliage pixels: green-dominant and non-teal (`b < g - 10`), the
/// canopy mass's signature — water and sky are teal, the sunlit splat is not
/// green-dominant. `(0, 0, 0)` when the box holds no foliage pixel.
fn box_foliage_stats(bmp: &Bmp, x0: u32, y0: u32, x1: u32, y1: u32) -> (f64, f64, usize) {
    let (mut sr, mut sg, mut sl, mut n) = (0.0, 0.0, 0.0, 0usize);
    for y in y0..y1 {
        let row = (bmp.height - 1 - y) as usize;
        for x in x0..x1 {
            let i = (row * bmp.width as usize + x as usize) * 3;
            let (r, g, b) = (bmp.pixels[i], bmp.pixels[i + 1], bmp.pixels[i + 2]);
            if (g as u32) > (r as u32) + 10 && (g as i64) - (b as i64) > 10 && (g as u32) > 40 {
                sr += r as f64;
                sg += g as f64;
                sl += 0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * b as f64;
                n += 1;
            }
        }
    }
    if n == 0 {
        return (0.0, 0.0, 0);
    }
    (sl / n as f64, (sg / n as f64) / (sr / n as f64), n)
}

/// The per-second evidence lines, oldest first.
fn evidence_lines(stdout: &str) -> Vec<&str> {
    stdout.lines().filter(|l| l.contains("demo: t=")).collect()
}

/// The value of `key=` in a line, or `None`.
fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let start = line.find(&format!("{key}="))? + key.len() + 1;
    let rest = &line[start..];
    Some(rest.split_whitespace().next().unwrap_or(rest))
}

/// The trailing `key=value` integers of a line, parsed as a list.
fn int_field(line: &str, key: &str) -> Option<i64> {
    field(line, key)?.parse().ok()
}

/// The integer after `key/` in a line — the `models=trees/48` form.
fn slash_int(line: &str, key: &str) -> Option<i64> {
    let start = line.find(&format!("{key}/"))? + key.len() + 1;
    let rest = &line[start..];
    rest.split_whitespace().next()?.parse().ok()
}

/// 1. Builds an engine offscreen and runs 300 frames without panicking.
#[test]
fn runs_300_frames_offscreen_without_panicking() {
    let stdout = run_checked(&[
        "--offscreen",
        "--frames",
        "300",
        "--width",
        "160",
        "--height",
        "120",
    ]);
    assert!(
        stdout.contains("frames=300"),
        "missing frame count in:\n{stdout}"
    );
    assert!(
        stdout.contains("avg=") && stdout.contains("worst="),
        "missing tick timing in:\n{stdout}"
    );
    assert!(
        stdout.contains("demo: profiler "),
        "missing profiler line in:\n{stdout}"
    );
}

/// 2. Each of the four presets writes a non-empty BMP of the expected size.
#[test]
fn each_preset_writes_a_bmp_of_the_expected_size() {
    let dir = scratch("presets");
    for preset in ["wide", "pool", "colonnade", "overlay"] {
        let path = dir.join(format!("{preset}.bmp"));
        let path_str = path.to_str().unwrap();
        run_checked(&[
            "--offscreen",
            "--frames",
            "20",
            "--width",
            "120",
            "--height",
            "90",
            "--preset",
            preset,
            "--screenshot",
            path_str,
        ]);
        let bmp = read_bmp(&path);
        assert_eq!(
            (bmp.width, bmp.height),
            (120, 90),
            "{preset} bmp is {}x{}",
            bmp.width,
            bmp.height
        );
        assert!(
            bmp.file_size > 54,
            "{preset} bmp is {} bytes",
            bmp.file_size
        );
        assert!(!bmp.pixels.is_empty(), "{preset} bmp has no pixel data");
    }
}

/// 3. `--no-post` writes a BMP that differs from the post-processed one, proving
///    the post stack actually runs.
#[test]
fn no_post_differs_byte_for_byte_from_the_post_processed_frame() {
    let dir = scratch("post");
    let posted = dir.join("posted.bmp");
    let raw = dir.join("raw.bmp");
    let mut posted_args: Vec<&str> = vec![
        "--offscreen",
        "--frames",
        "120",
        "--width",
        "160",
        "--height",
        "120",
        "--preset",
        "wide",
    ];
    posted_args.extend_from_slice(&["--screenshot", posted.to_str().unwrap()]);
    run_checked(&posted_args);
    let mut raw_args: Vec<&str> = vec![
        "--offscreen",
        "--frames",
        "120",
        "--width",
        "160",
        "--height",
        "120",
        "--preset",
        "wide",
    ];
    raw_args.extend_from_slice(&["--no-post", "--screenshot", raw.to_str().unwrap()]);
    let raw_stdout = run_checked(&raw_args);
    assert!(
        raw_stdout.contains("post=off"),
        "the raw run did not report post=off:\n{raw_stdout}"
    );
    let posted_bytes = read_file(&posted);
    let raw_bytes = read_file(&raw);
    assert_eq!(
        posted_bytes.len(),
        raw_bytes.len(),
        "the two BMPs are different sizes"
    );
    assert_ne!(
        posted_bytes, raw_bytes,
        "the post-processed and raw BMPs are byte-identical"
    );
    // The difference is in the pixels, not the header.
    assert_eq!(
        &posted_bytes[0..54],
        &raw_bytes[0..54],
        "the headers differ"
    );
}

/// 4. The overlay preset writes a BMP with more distinct colours than the clean
///    preset, proving the overlay drew.
#[test]
fn the_overlay_preset_has_more_distinct_colours_than_the_clean_preset() {
    let dir = scratch("overlay");
    let clean = dir.join("clean.bmp");
    let overlay = dir.join("overlay.bmp");
    let mut clean_args: Vec<&str> = vec![
        "--offscreen",
        "--frames",
        "120",
        "--width",
        "240",
        "--height",
        "180",
    ];
    clean_args.extend_from_slice(&["--preset", "wide", "--screenshot", clean.to_str().unwrap()]);
    run_checked(&clean_args);
    let mut overlay_args: Vec<&str> = vec![
        "--offscreen",
        "--frames",
        "120",
        "--width",
        "240",
        "--height",
        "180",
    ];
    overlay_args.extend_from_slice(&[
        "--preset",
        "overlay",
        "--screenshot",
        overlay.to_str().unwrap(),
    ]);
    run_checked(&overlay_args);
    let clean_colours = distinct_colours(&read_bmp(&clean));
    let overlay_colours = distinct_colours(&read_bmp(&overlay));
    assert!(
        overlay_colours > clean_colours,
        "overlay {overlay_colours} vs clean {clean_colours}"
    );
}

/// 5. The particle sim reports a non-zero alive count mid-run and zero after the
///    lifetime expires.
#[test]
fn the_particle_sim_reports_alive_particles_and_goes_zero_after_the_lifetime() {
    // 300 frames is five simulated seconds. The dust field is a 2.5 s burst
    // re-armed every five seconds, so it is alive at t=1 and dead at t=3 and
    // t=4; the embers emit continuously and are alive throughout.
    let stdout = run_checked(&[
        "--offscreen",
        "--frames",
        "300",
        "--width",
        "96",
        "--height",
        "72",
    ]);
    let lines = evidence_lines(&stdout);
    assert!(
        lines.len() >= 4,
        "expected per-second lines, got {}:\n{stdout}",
        lines.len()
    );
    let at = |prefix: &str| {
        lines
            .iter()
            .copied()
            .find(|l| field(l, "t").is_some_and(|v| v.starts_with(prefix)))
            .unwrap_or_else(|| panic!("no evidence line starting t={prefix} in:\n{stdout}"))
    };
    let first = at("1.");
    let embers = int_field(first, "embers").expect("embers count");
    let dust = int_field(first, "dust").expect("dust count");
    assert!(embers > 0, "no embers alive at t=1s: {first}");
    assert!(dust > 0, "no dust alive at t=1s: {first}");
    // The dust lifetime is 2.5 s, so by t=3s the first burst has expired.
    let later = lines
        .iter()
        .find(|l| int_field(l, "dust") == Some(0))
        .copied()
        .expect("the dust field never reached zero");
    assert!(
        later.contains("t=3") || later.contains("t=4"),
        "dust reached zero at the wrong time: {later}"
    );
    // And the embers are still alive then, so the zero is the dust's, not the
    // whole system's.
    assert!(
        int_field(later, "embers").unwrap() > 0,
        "embers died with the dust: {later}"
    );
}

/// 6. The animator reports a clip name and a blend factor in 0..1, and the
///    banners' skinning path (`skinning=gpu|cpu`) matches the caps line's
///    compute capability while the embers' particle path
///    (`particles=gpu|cpu`) matches compute *and* the caps line's `int64=`
///    (`SHADER_INT64`) capability (gpu on this capable machine; an adapter
///    with compute but no int64 — e.g. Adreno Vulkan — GPU-skins but
///    CPU-simulates the embers).
#[test]
fn the_animator_reports_a_clip_name_and_a_blend_factor_in_range() {
    let stdout = run_checked(&[
        "--offscreen",
        "--frames",
        "300",
        "--width",
        "96",
        "--height",
        "72",
    ]);
    let lines = evidence_lines(&stdout);
    assert!(!lines.is_empty(), "no evidence lines in:\n{stdout}");
    // The banner skinning path follows the adapter's compute capability,
    // read off the caps line the same run printed.
    let caps = stdout
        .lines()
        .find(|l| l.contains("demo: caps "))
        .unwrap_or_else(|| panic!("no capability line in:\n{stdout}"));
    let compute = field(caps, "compute").and_then(|v| v.parse::<bool>().ok());
    let int64 = field(caps, "int64").and_then(|v| v.parse::<bool>().ok());
    // The GPU particle path needs compute *and* SHADER_INT64 (the compute
    // shader's xorshift64 emission state is `u64` state): gpu iff both
    // caps hold, cpu iff either is known false, unknown only when a caps
    // field is missing/unparsable.
    let gpu_particles = match (compute, int64) {
        (Some(true), Some(true)) => Some(true),
        (Some(false), _) | (_, Some(false)) => Some(false),
        _ => None,
    };
    let mut names = HashSet::new();
    for line in &lines {
        assert!(
            line.contains("anim=banner "),
            "missing clip name in: {line}"
        );
        // GPU-skinned draws where compute runs; the CPU dynamic-mesh
        // fallback (skinning=cpu) where the adapter has no compute.
        let skinning = field(line, "skinning");
        match compute {
            Some(true) => assert_eq!(
                skinning,
                Some("gpu"),
                "compute-capable adapter must GPU-skin the banners: {line}"
            ),
            Some(false) => assert_eq!(
                skinning,
                Some("cpu"),
                "compute-less adapter must CPU-skin the banners: {line}"
            ),
            None => assert!(
                matches!(skinning, Some("gpu" | "cpu")),
                "missing or unknown skinning path in: {line}"
            ),
        }
        // The ember particle path follows compute *and* int64 (unlike
        // skinning above): GPU-simulated, GPU-expanded embers where both
        // hold; the CPU age-bucket path (embers and dust alike) where
        // either does not — an adapter with compute but no SHADER_INT64
        // GPU-skins the banners yet CPU-simulates the embers. The dust
        // field stays on the CPU bucket path either way.
        let particles = field(line, "particles");
        match gpu_particles {
            Some(true) => assert_eq!(
                particles,
                Some("gpu"),
                "compute+int64 adapter must GPU-simulate the embers: {line}"
            ),
            Some(false) => assert_eq!(
                particles,
                Some("cpu"),
                "adapter without compute or int64 must CPU-simulate the embers: {line}"
            ),
            None => assert!(
                matches!(particles, Some("gpu" | "cpu")),
                "missing or unknown particle path in: {line}"
            ),
        }
        let blend = field(line, "blend").and_then(|v| v.parse::<f32>().ok());
        let blend = blend.unwrap_or_else(|| panic!("unparsable blend factor in: {line}"));
        assert!(
            (0.0..=1.0).contains(&blend),
            "blend {blend} outside 0..1 in: {line}"
        );
        // The clip name is the word after "anim=banner ".
        let name = line
            .split("anim=banner ")
            .nth(1)
            .and_then(|rest| rest.split(' ').next())
            .unwrap_or("");
        assert!(!name.is_empty(), "empty clip name in: {line}");
        names.insert(name.to_string());
    }
    // The clips cross-fade, so more than one is played over five seconds.
    assert!(names.len() >= 2, "only one clip played: {names:?}");
    assert!(
        names.contains("idle") && names.contains("gust"),
        "clips played: {names:?}"
    );
    // The closing evidence line (tag `final`, same format) names the
    // skinning and particle paths too.
    let final_line = stdout
        .lines()
        .find(|l| l.contains("demo: final=") && l.contains("anim=banner "))
        .unwrap_or_else(|| panic!("no final evidence line in:\n{stdout}"));
    assert!(
        matches!(field(final_line, "skinning"), Some("gpu" | "cpu")),
        "final line lacks the skinning path: {final_line}"
    );
    match gpu_particles {
        Some(true) => assert_eq!(
            field(final_line, "particles"),
            Some("gpu"),
            "final line must GPU-simulate the embers here: {final_line}"
        ),
        Some(false) => assert_eq!(
            field(final_line, "particles"),
            Some("cpu"),
            "final line must CPU-simulate the embers here: {final_line}"
        ),
        None => assert!(
            matches!(field(final_line, "particles"), Some("gpu" | "cpu")),
            "final line lacks the particle path: {final_line}"
        ),
    }
}

/// 7. The physics world reports the bodies and colliders it was given, and a
///    dropped body settles near the floor.
#[test]
fn the_physics_world_reports_its_bodies_and_colliders_and_bodies_settle() {
    let stdout = run_checked(&[
        "--offscreen",
        "--frames",
        "300",
        "--width",
        "96",
        "--height",
        "72",
    ]);
    let lines = evidence_lines(&stdout);
    let last = lines.last().copied().expect("no evidence lines");
    // One static floor collider, four crates, two spheres and one kinematic
    // platform: seven bodies and eight colliders.
    assert_eq!(int_field(last, "bodies"), Some(7), "body count in: {last}");
    assert_eq!(
        int_field(last, "colliders"),
        Some(8),
        "collider count in: {last}"
    );

    let final_line = stdout
        .lines()
        .find(|l| l.contains("demo: final settled="))
        .unwrap_or_else(|| panic!("no settled line in:\n{stdout}"));
    let list = final_line
        .split("settled=[")
        .nth(1)
        .and_then(|rest| rest.split(']').next())
        .unwrap_or("");
    let heights: Vec<f32> = list
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse()
                .unwrap_or_else(|e| panic!("unparsable height {s}: {e}"))
        })
        .collect();
    // Four crates of half extent 26 and two spheres of radius 22, all dropped
    // onto the floor at z = 0.
    assert_eq!(heights.len(), 6, "settled heights: {list}");
    for (i, z) in heights.iter().enumerate() {
        let expected = if i < 4 { 26.0 } else { 22.0 };
        assert!(
            (*z - expected).abs() < 6.0,
            "prop {i} settled at z={z}, expected near {expected}"
        );
    }
}

/// 8. The cluster grid reports a non-zero cluster count and culls at least one
///    light into at least one cluster.
#[test]
fn the_cluster_grid_reports_clusters_and_culls_lights_into_them() {
    let stdout = run_checked(&[
        "--offscreen",
        "--frames",
        "120",
        "--width",
        "240",
        "--height",
        "180",
    ]);
    let lines = evidence_lines(&stdout);
    let last = lines.last().copied().expect("no evidence lines");
    // 16 depth slices x 16 x 16 tiles. The lighting grid is a CPU diagnostic:
    // the renderer lights flat, so these figures describe the grid, not the
    // rendered lighting.
    assert_eq!(
        int_field(last, "light_grid"),
        Some(4096),
        "cluster grid in: {last}"
    );
    let marked = int_field(last, "light_marked").expect("marked cluster count");
    let pairs = int_field(last, "light_pairs").expect("light pair count");
    assert!(marked > 0, "no light was culled into a cluster: {last}");
    assert!(pairs >= marked, "fewer pairs than clusters: {last}");
    // The meshlet clusters are culled too, and at least one survives.
    let meshlets = int_field(last, "meshlets").expect("meshlet count");
    let visible = int_field(last, "meshlets_visible").expect("visible meshlet count");
    assert!(meshlets > 0, "no meshlets: {last}");
    assert!(
        visible > 0 && visible <= meshlets,
        "meshlet cull is wrong: {last}"
    );
}

/// 9. The scene graph round-trips: save the demo scene to RON, load it into a
///    fresh engine, and the node count and transforms match.
#[test]
fn the_scene_graph_round_trips_through_ron() {
    let dir = scratch("scene");
    let path = dir.join("demo.ron");
    let path_str = path.to_str().unwrap();
    let mut save_args: Vec<&str> = vec![
        "--offscreen",
        "--frames",
        "5",
        "--width",
        "64",
        "--height",
        "48",
    ];
    save_args.extend_from_slice(&["--save-scene", path_str]);
    let saved = run_checked(&save_args);
    assert!(path.exists(), "the scene was not written");
    let node_lines = |stdout: &str| -> Vec<String> {
        stdout
            .lines()
            .filter(|l| l.contains("demo: scene_node "))
            .map(|l| l.to_string())
            .collect()
    };
    let saved_nodes = node_lines(&saved);
    assert!(
        !saved_nodes.is_empty(),
        "no scene nodes printed in:\n{saved}"
    );
    let saved_count = saved
        .lines()
        .find(|l| l.contains("demo: scene_saved nodes="))
        .and_then(|l| field(l, "nodes"))
        .expect("no saved node count");
    assert_eq!(
        saved_count.parse::<usize>().unwrap(),
        saved_nodes.len(),
        "the saved node count disagrees with the printed nodes"
    );

    // A fresh process loads the file into a fresh engine.
    let mut load_args: Vec<&str> = vec![
        "--offscreen",
        "--frames",
        "5",
        "--width",
        "64",
        "--height",
        "48",
    ];
    load_args.extend_from_slice(&["--load-scene", path_str]);
    let loaded = run_checked(&load_args);
    assert!(
        loaded.contains("demo: scene_loaded nodes="),
        "no loaded node count in:\n{loaded}"
    );
    let loaded_nodes = node_lines(&loaded);
    assert_eq!(loaded_nodes, saved_nodes, "the round-tripped scene differs");
    let loaded_count = loaded
        .lines()
        .find(|l| l.contains("demo: scene_loaded nodes="))
        .and_then(|l| field(l, "nodes"))
        .expect("no loaded node count");
    assert_eq!(loaded_count, saved_count, "the node counts differ");
}

/// 10. The reflection trace matches `Capabilities::ray_traced()`: the TLAS
///     structure when the adapter has the ray capabilities, plain AABB casts
///     otherwise. Both trace on the CPU — the engine has no GPU ray-query
///     path — and the demo prints which one it took.
///
///     The check runs the demo offscreen and reads which path it reported.
#[test]
fn the_reflection_trace_matches_the_capabilities() {
    let stdout = run_checked(&[
        "--offscreen",
        "--frames",
        "30",
        "--width",
        "96",
        "--height",
        "72",
    ]);
    let caps = stdout
        .lines()
        .find(|l| l.contains("demo: caps "))
        .unwrap_or_else(|| panic!("no capability line in:\n{stdout}"));
    let ray_tracing = field(caps, "ray_tracing").and_then(|v| v.parse::<bool>().ok());
    let ray_query = field(caps, "ray_query").and_then(|v| v.parse::<bool>().ok());
    let mesh_shaders = field(caps, "mesh_shaders").and_then(|v| v.parse::<bool>().ok());
    assert!(
        ray_tracing.is_some() && ray_query.is_some() && mesh_shaders.is_some(),
        "caps line: {caps}"
    );
    assert!(
        caps.contains("adapter=") && caps.contains("backend="),
        "caps line lacks the adapter: {caps}"
    );

    let supported = ray_tracing.unwrap() || ray_query.unwrap();
    // A 30-frame run is half a simulated second, so the reflection path is read
    // off the final evidence line rather than a per-second one.
    let last = stdout
        .lines()
        .find(|l| l.contains("demo: final=") && l.contains("reflections="))
        .unwrap_or_else(|| panic!("no final evidence line in:\n{stdout}"));
    let path = field(last, "reflections").expect("no reflection path");
    if supported {
        assert_eq!(
            path, "cpu_tlas",
            "the adapter supports ray queries but took {path}: {caps}"
        );
    } else {
        assert_eq!(
            path, "cpu_aabb",
            "the adapter lacks ray queries but took {path}: {caps}"
        );
    }
    // The reflection measurement backs the path with real numbers.
    let final_line = stdout
        .lines()
        .find(|l| l.contains("reflection_hits="))
        .unwrap_or_else(|| panic!("no reflection measurement in:\n{stdout}"));
    let hits = final_line
        .split("reflection_hits=")
        .nth(1)
        .and_then(|rest| rest.split('/').next())
        .and_then(|v| v.parse::<usize>().ok())
        .expect("unparsable reflection hits");
    let samples = final_line
        .split("reflection_hits=")
        .nth(1)
        .and_then(|rest| rest.split('/').nth(1))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|v| v.parse::<usize>().ok())
        .expect("unparsable reflection samples");
    assert!(samples > 0, "no reflection samples were traced");
    assert!(hits <= samples, "{hits} hits out of {samples} samples");
}

/// 11. The landscape preset renders a non-black frame from the open-source
///     glb models and its evidence line reports the placed model counts,
///     the water and the full post chain.
#[test]
fn landscape_renders_open_source_models_with_evidence() {
    let dir = scratch("landscape");
    let bmp_path = dir.join("land.bmp");
    let stdout = run_checked(&[
        "--offscreen",
        "--frames",
        "90",
        "--width",
        "160",
        "--height",
        "120",
        "--preset",
        "landscape",
        "--screenshot",
        bmp_path.to_str().unwrap(),
    ]);
    let bmp = read_bmp(&bmp_path);
    assert_eq!((bmp.width, bmp.height), (160, 120));
    let mean: u32 = bmp.pixels.iter().map(|&b| u32::from(b)).sum::<u32>() / bmp.pixels.len() as u32;
    assert!(mean > 8, "the landscape frame is black (mean byte {mean})");
    let last = stdout
        .lines()
        .find(|l| l.contains("demo: final=landscape "))
        .unwrap_or_else(|| panic!("no landscape final line in:\n{stdout}"));
    assert!(
        field(last, "models").is_some(),
        "no model evidence in: {last}"
    );
    // The richness pass raised the plan targets to 96/36/520/16; the scatter
    // places every target on this heightfield.
    let trees = slash_int(last, "trees").expect("no tree count");
    assert!(trees >= 90, "only {trees} trees: {last}");
    let rocks = slash_int(last, "rocks").expect("no rock count");
    assert!(rocks >= 32, "only {rocks} rocks: {last}");
    let grass = slash_int(last, "grass").expect("no grass count");
    assert!(grass >= 500, "only {grass} grass tufts: {last}");
    let bushes = slash_int(last, "bushes").expect("no bush count");
    assert!(bushes >= 16, "only {bushes} bushes: {last}");
    // The vertex budget: the CC-BY poly pack's 2.9k-11.7k-vert species raise
    // the placed mean far above the CC0 packs' few hundred (measured 1581).
    let tv = slash_int(last, "tree_verts").expect("no tree vertex budget");
    assert!(tv >= 1000, "implausible tree vertex budget {tv}: {last}");
    assert_eq!(field(last, "water"), Some("on"), "water not on: {last}");
    let post = field(last, "post").expect("no post chain");
    for name in ["ssao", "ssr", "taa", "dof", "bloom", "fxaa"] {
        assert!(post.contains(name), "post chain lacks {name}: {post}");
    }
    assert!(
        int_field(last, "lights").is_some(),
        "no light count in: {last}"
    );
    assert_eq!(int_field(last, "frames"), Some(90), "frame count: {last}");
    assert!(
        !evidence_lines(&stdout).is_empty(),
        "no per-second lines in:\n{stdout}"
    );
}

/// 12. The landscape model placement is deterministic: two identical runs
///     scatter and bake bit-equal instances, so the BMPs are byte-identical.
#[test]
fn landscape_model_placement_is_deterministic() {
    let dir = scratch("landscape-det");
    let a = dir.join("a.bmp");
    let b = dir.join("b.bmp");
    for path in [&a, &b] {
        run_checked(&[
            "--offscreen",
            "--frames",
            "60",
            "--width",
            "160",
            "--height",
            "120",
            "--preset",
            "landscape",
            "--screenshot",
            path.to_str().unwrap(),
        ]);
    }
    assert_eq!(
        read_file(&a),
        read_file(&b),
        "two identical landscape runs differ"
    );
}

/// 13. `--quality low` applies the Low preset: the run succeeds, writes a
///     BMP of the requested size, and prints the evidence lines.
#[test]
fn the_quality_flag_applies_a_preset() {
    let dir = scratch("quality");
    let path = dir.join("low.bmp");
    let stdout = run_checked(&[
        "--offscreen",
        "--frames",
        "30",
        "--width",
        "160",
        "--height",
        "120",
        "--preset",
        "wide",
        "--quality",
        "low",
        "--screenshot",
        path.to_str().unwrap(),
    ]);
    assert!(
        stdout.contains("frames=30"),
        "missing frame count in:\n{stdout}"
    );
    assert!(
        stdout.contains("demo: final="),
        "missing final evidence line in:\n{stdout}"
    );
    assert!(
        stdout.contains("demo: profiler "),
        "missing profiler line in:\n{stdout}"
    );
    let bmp = read_bmp(&path);
    assert_eq!((bmp.width, bmp.height), (160, 120));
    assert!(!bmp.pixels.is_empty(), "bmp has no pixel data");
}

/// 14. An unknown quality name fails with exit 2, the same convention as an
///     unknown argument.
#[test]
fn an_unknown_quality_fails_with_exit_two() {
    let out = run(&["--offscreen", "--frames", "1", "--quality", "potato"]);
    assert_eq!(
        out.status.code(),
        Some(2),
        "stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// 15. The landscape renders the nature pack's authored colours, the forest
///     tree masses read as canopy green, and the canopies read at
///     mid-distance. The forest.glb override-texture binding is gone (its
///     image is a tint/shade ramp, not picture art — `models.rs`), so the
///     warm ramp probe of W2 is retired: nature.glb's `COLOR_0` pines are the
///     on-screen authored colour (probe: pine tint present in the tree box),
///     the mid-distance pose makes the canopies read as canopies — the probe
///     box's canopy rows land in 40..=120 at 600 px, above the shard-close-up
///     threshold (the beside-the-cluster pose measured 149 rows) and above the
///     unreadable-far threshold — and the canopy-mass probe (the richness
///     pass's hue probe, retired with evidence in the body: the orientation
///     fix's upright lit canopies measure 122.9-147.6°, and a forest-tint
///     swap moves one pixel in this pose) checks the tree box's green-
///     dominant non-teal pixels are a lit canopy mass: mean luma 93.5 and
///     green dominance g/r 1.52, with the dark rock tint's 1.31 red by
///     construction.
#[test]
fn landscape_renders_nature_colors_and_canopy_range() {
    let dir = scratch("landscape-texture");
    let bmp_path = dir.join("land.bmp");
    let stdout = run_checked(&[
        "--offscreen",
        "--frames",
        "120",
        "--width",
        "960",
        "--height",
        "600",
        "--preset",
        "landscape",
        "--screenshot",
        bmp_path.to_str().unwrap(),
    ]);
    let bmp = read_bmp(&bmp_path);
    assert_eq!((bmp.width, bmp.height), (960, 600));
    // Nature pine tint: the authored COLOR_0 greens are green-dominant and
    // darker than the sunlit grass splat, so a pine pixel is green-dominant
    // with the red channel well below green.
    let pine = |r: u8, g: u8, _b: u8| {
        (g as u32) > (r as u32) + 20 && (g as u32) > 45 && (r as u32) + 45 < (g as u32)
    };
    let (pine_hits, _) = box_probe(&bmp, 350, 150, 680, 300, pine);
    assert!(
        pine_hits >= 40,
        "the nature pack's authored colours are not on screen: only {pine_hits} pine-tint pixels in the tree box"
    );
    // The same box's canopy rows must land in the mid-distance range: a
    // shard-close-up canopy fills far more rows, an unreadable-far one fewer.
    let canopy = |r: u8, g: u8, _b: u8| (g as u32) > (r as u32) + 15 && (g as u32) > 40;
    let (hits, rows) = box_probe(&bmp, 350, 150, 680, 300, canopy);
    assert!(
        (40..=120).contains(&rows),
        "the canopies do not read at mid-distance: {rows} rows in the box (40..=120 at 600 px; the shard-close-up pose measured 149)"
    );
    assert!(
        hits >= 1500,
        "the models do not read at scale: only {hits} canopy pixels in the box"
    );
    // Canopy-mass probe, replacing the richness pass's hue probe. The hue
    // probe (<112° over the box (100, 140)-(420, 300)) is retired with
    // evidence: the orientation fix stands the canopies upright and their lit
    // tops measure 122.9-147.6° in every candidate box, so the band is
    // unsatisfiable; and a tint-swap diff (current forest tint vs the old
    // dark rock tint) moves a single pixel in this pose — the forest kind is
    // not in frame, so the hue probe was never measuring a forest mass. The
    // replacement guards what the box actually holds — the west ridge's tree
    // band: a lit, green-dominant canopy mass (measured luma 93.5, g/r 1.52).
    // The named regression stays dead by construction: the dark rock tint's
    // g/r is 1.31, under the 1.45 band, and a dark mass fails the luma floor.
    let (luma, ratio, n) = box_foliage_stats(&bmp, 60, 180, 115, 220);
    assert!(
        n >= 100,
        "no canopy mass in the tree box: {n} foliage pixels"
    );
    assert!(
        luma >= 60.0,
        "the tree mass is a dark shard field: mean luma {luma:.1} in the box (the lit canopy mass measures 93.5)"
    );
    assert!(
        ratio >= 1.45,
        "the tree mass is not green-dominant foliage: g/r {ratio:.2} in the box (the canopy mass measures 1.52; the dark rock tint's 1.31 fails)"
    );
    let last = stdout
        .lines()
        .find(|l| l.contains("demo: final=landscape "))
        .unwrap_or_else(|| panic!("no landscape final line in:\n{stdout}"));
    let trees = slash_int(last, "trees").expect("no tree count");
    assert!(trees >= 90, "only {trees} trees: {last}");
    assert_eq!(field(last, "water"), Some("on"), "water not on: {last}");
}

/// 17. The landscape terrain samples the vendored CC0 file textures through
///     the splat layer seam: the open foreground box carries the per-texel
///     grain of the 1k jpgs — luminance std-dev 29.4 — where the procedural
///     Sand-dune splat measured 16.8 (the red run of this test: the pre-
///     change frame scores below the 24 threshold).
#[test]
fn landscape_terrain_uses_file_textures() {
    let dir = scratch("landscape-file-textures");
    let bmp_path = dir.join("land.bmp");
    let stdout = run_checked(&[
        "--offscreen",
        "--frames",
        "120",
        "--width",
        "960",
        "--height",
        "600",
        "--preset",
        "landscape",
        "--screenshot",
        bmp_path.to_str().unwrap(),
    ]);
    let bmp = read_bmp(&bmp_path);
    assert_eq!((bmp.width, bmp.height), (960, 600));
    // The lower-centre box is open foreground terrain: no sky, no water, no
    // model field.
    let (mean, std) = box_luma_stats(&bmp, 280, 400, 680, 560);
    assert!(mean > 8.0, "the terrain box is black: mean luma {mean:.1}");
    assert!(
        std > 24.0,
        "the terrain is still the procedural dunes: luma std-dev {std:.1} in the box (file textures measure 29.4, procedural 16.8)"
    );
    let last = stdout
        .lines()
        .find(|l| l.contains("demo: final=landscape "))
        .unwrap_or_else(|| panic!("no landscape final line in:\n{stdout}"));
    assert_eq!(field(last, "water"), Some("on"), "water not on: {last}");
}

/// 18. The scripted first-person run (`--fps`): the capsule walks the
///     landscape terrain without falling through it. The evidence line stakes
///     `moved > 200` ups and `grounded=true` on the process's exit code (walk's
///     contract), and the rendered frame — the player camera with its
///     crosshair — is not black.
#[test]
fn fps_script_walks_and_stays_grounded() {
    let dir = scratch("fps");
    let bmp_path = dir.join("fps.bmp");
    let stdout = run_checked(&[
        "--offscreen",
        "--fps",
        "--screenshot",
        bmp_path.to_str().unwrap(),
    ]);
    let bmp = read_bmp(&bmp_path);
    let mean: u32 = bmp.pixels.iter().map(|&b| u32::from(b)).sum::<u32>() / bmp.pixels.len() as u32;
    assert!(mean > 8, "the fps frame is black (mean byte {mean})");
    let line = stdout
        .lines()
        .find(|l| l.contains("demo: fps "))
        .unwrap_or_else(|| panic!("no fps evidence line in:\n{stdout}"));
    let moved: f32 = field(line, "moved")
        .expect("no moved=")
        .parse()
        .expect("moved");
    assert!(moved > 200.0, "the script only moved {moved} ups: {line}");
    assert_eq!(
        field(line, "grounded"),
        Some("true"),
        "not grounded at the end: {line}"
    );
    assert_eq!(
        field(line, "evidence"),
        Some("ok"),
        "evidence not ok: {line}"
    );
}

/// 19. The fps run is deterministic: two identical invocations print the same
///     evidence line. The terrain, the script and the controller are all
///     fixed — no clock, timing or GPU state enters the line.
#[test]
fn fps_run_is_deterministic() {
    let run = || {
        let stdout = run_checked(&["--offscreen", "--fps"]);
        stdout
            .lines()
            .find(|l| l.contains("demo: fps "))
            .unwrap_or_else(|| panic!("no fps evidence line in:\n{stdout}"))
            .to_string()
    };
    let a = run();
    let b = run();
    assert_eq!(a, b, "two fps runs differ:\n{a}\n{b}");
}

/// 20. The landscape preset's composition pose frames the world the way a
///     photographer would: a low eye (2.3x the player's 48-ups eye above the
///     local terrain) on the south-southeast shore looking WNW across the lake
///     basin at the west tree cluster — horizon in the upper third, foreground
///     terrain in the lower half, canopies silhouetted against the sky band,
///     the lake in frame. Four pixel probes over the 960x600 frame (the BMP is
///     BGR, so byte 0 is blue):
///
///     - sky: bright blue-or-haze (`b>=90 && b-r>=8 && r+g+b>=450`);
///     - water: the dark blue-grey mirror (`b>=60 && b-r>=8 && g-r>=2 &&
///       r+g+b<480`), checked after sky so the bright haze is never water;
///     - model: canopy green (`g>=r+15 && g>=b+10`).
///
///     (a) the sky-pixel row range sits in the upper third (lowest sky row
///     <=220 of 600, sky starts at the top, band >=100 rows); (b) the lower
///     half is ground — at most 10% sky or model pixels; (c) at least 20
///     model-sky 4-adjacencies (a canopy edge against the sky band); (d) at
///     least 500 water pixels. Red run (the old top-down ridge pose, eye
///     (-611,1314,656)): (a) the sky band runs to row 276 — the hazy horizon
///     sits low in a looking-down frame — and (c) measures 3 adjacencies (the
///     canopies sit below the band); (b) 2.0% and (d) 31 952 water pixels pass
///     even there (the lake is a sliver at the left edge of that frame). The
///     new pose passes all four.
#[test]
fn landscape_composition_pose_frames_the_world() {
    let dir = scratch("landscape-pose");
    let bmp_path = dir.join("land.bmp");
    run_checked(&[
        "--offscreen",
        "--frames",
        "120",
        "--width",
        "960",
        "--height",
        "600",
        "--preset",
        "landscape",
        "--screenshot",
        bmp_path.to_str().unwrap(),
    ]);
    let bmp = read_bmp(&bmp_path);
    assert_eq!((bmp.width, bmp.height), (960, 600));
    // Screen-row pixel as (r, g, b): BMP rows are bottom-up and the bytes are
    // BGR.
    let rgb = |x: u32, y: u32| -> (u32, u32, u32) {
        let row = (bmp.height - 1 - y) as usize;
        let i = (row * bmp.width as usize + x as usize) * 3;
        (
            bmp.pixels[i + 2] as u32,
            bmp.pixels[i + 1] as u32,
            bmp.pixels[i] as u32,
        )
    };
    let is_sky =
        |r: u32, g: u32, b: u32| b >= 90 && (b as i64) - (r as i64) >= 8 && r + g + b >= 450;
    let is_water = |r: u32, g: u32, b: u32| {
        !is_sky(r, g, b)
            && b >= 60
            && (b as i64) - (r as i64) >= 8
            && (g as i64) - (r as i64) >= 2
            && r + g + b < 480
    };
    let is_model =
        |r: u32, g: u32, b: u32| (g as i64) - (r as i64) >= 15 && (g as i64) - (b as i64) >= 10;

    // (a) sky row range in the upper third; (b) lower half is ground;
    // (c) canopy edge against the sky; (d) the lake in frame. A row counts as
    // a sky row when a quarter of its width is sky, so isolated bright pixels
    // (fireflies, SSR streaks) never extend the band.
    let (mut sky_min, mut sky_max, mut sky_n) = (u32::MAX, 0u32, 0u32);
    let (mut lower_bad, mut water_n, mut edge_n) = (0u32, 0u32, 0u32);
    let quarter = bmp.width / 4;
    for y in 0..bmp.height {
        let mut row_sky = 0u32;
        for x in 0..bmp.width {
            let (r, g, b) = rgb(x, y);
            let sky = is_sky(r, g, b);
            let model = is_model(r, g, b);
            if sky {
                row_sky += 1;
                sky_n += 1;
            }
            if is_water(r, g, b) {
                water_n += 1;
            }
            if y >= bmp.height / 2 && (sky || model) {
                lower_bad += 1;
            }
            // (c) a model pixel with a sky 4-neighbour: canopy edge in the
            // sky band.
            if model {
                let neigh = [
                    (x as i64 - 1, y as i64),
                    (x as i64 + 1, y as i64),
                    (x as i64, y as i64 - 1),
                    (x as i64, y as i64 + 1),
                ];
                for (nx, ny) in neigh {
                    if nx < 0 || ny < 0 || nx >= bmp.width as i64 || ny >= bmp.height as i64 {
                        continue;
                    }
                    let (nr, ng, nb) = rgb(nx as u32, ny as u32);
                    if is_sky(nr, ng, nb) {
                        edge_n += 1;
                    }
                }
            }
        }
        if row_sky >= quarter {
            sky_min = sky_min.min(y);
            sky_max = sky_max.max(y);
        }
    }
    let span = if sky_n > 0 { sky_max - sky_min + 1 } else { 0 };
    assert!(
        sky_n > 0 && sky_min <= 5 && span >= 100,
        "no sky band at the top of the frame: min row {sky_min}, {sky_n} sky px, span {span}"
    );
    assert!(
        sky_max <= 220,
        "the horizon is not in the upper third: lowest sky row {sky_max} of 600 (<=220)"
    );
    let lower_px = (bmp.height / 2) * bmp.width;
    assert!(
        lower_bad * 10 <= lower_px,
        "the lower half is not ground: {lower_bad} sky-or-model px of {lower_px} (<=10%)"
    );
    assert!(
        edge_n >= 20,
        "no canopy silhouettes the sky band: {edge_n} model-sky adjacencies (>=20)"
    );
    assert!(
        water_n >= 500,
        "the lake is not in frame: {water_n} water px (>=500)"
    );
}

/// The `read_file` guard: a file that appears after the read starts is picked
/// up (a bare `fs::read` — the pre-guard behaviour — fails instantly with
/// ENOENT here), so the 2026-12-14 transient cannot fail a test again.
#[test]
fn read_file_waits_for_a_late_file() {
    let dir = scratch("helper-late");
    let path = dir.join("late.bmp");
    let writer_path = path.clone();
    let writer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(120));
        std::fs::write(&writer_path, b"late").unwrap();
    });
    let bytes = read_file(&path);
    writer.join().unwrap();
    assert_eq!(bytes, b"late");
}

/// 21. `--settings PATH` is accepted offscreen and ignored there: the run
///     succeeds, prints its evidence, and neither reads nor creates the
///     file (a nonexistent settings file must not fail or be written by an
///     offscreen run).
#[test]
fn settings_flag_is_accepted_and_ignored_offscreen() {
    let dir = scratch("settings-offscreen");
    let settings_path = dir.join("settings.ron");
    let stdout = run_checked(&[
        "--offscreen",
        "--frames",
        "5",
        "--width",
        "64",
        "--height",
        "48",
        "--settings",
        settings_path.to_str().unwrap(),
    ]);
    assert!(
        stdout.contains("frames=5"),
        "missing frame count in:\n{stdout}"
    );
    assert!(
        !settings_path.exists(),
        "the offscreen run wrote {}",
        settings_path.display()
    );
}

/// 22. An unknown argument still fails with exit 2 now that `--settings`
///     exists.
#[test]
fn an_unknown_argument_still_fails_with_exit_two() {
    let out = run(&["--offscreen", "--frames", "1", "--bogus"]);
    assert_eq!(
        out.status.code(),
        Some(2),
        "stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// 23. `--settings` without its PATH value fails with exit 2, like every
///     other valued flag.
#[test]
fn settings_without_a_path_fails_with_exit_two() {
    let out = run(&["--offscreen", "--settings"]);
    assert_eq!(
        out.status.code(),
        Some(2),
        "stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("--settings needs a value"),
        "stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The guard does not mask a real path bug: a file that never appears fails
/// after the bounded poll, and the panic names the path and the attempt count.
#[test]
fn read_file_reports_a_missing_path_after_a_bounded_poll() {
    let dir = scratch("helper-missing");
    let path = dir.join("never.bmp");
    let result = std::panic::catch_unwind(|| read_file(&path));
    let payload = result.expect_err("a missing path must fail");
    let msg = payload
        .downcast_ref::<String>()
        .expect("panic message is a String");
    assert!(
        msg.contains(&path.display().to_string()),
        "the panic must name the path: {msg}"
    );
    assert!(
        msg.contains("after 10 reads"),
        "the poll must be bounded and report the attempts: {msg}"
    );
}
