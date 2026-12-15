//! Integration tests for the `walk` example.
//!
//! Every test drives the compiled binary headless and checks its exit status,
//! the BMP it writes, and the evidence lines it prints. The walk example owns
//! the whole run, so the tests read its evidence rather than reaching into the
//! engine.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_walk"))
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("failed to run the walk binary")
}

fn run_checked(args: &[&str]) -> String {
    let out = run(args);
    assert!(
        out.status.success(),
        "walk {} exited {:?}\nstderr:\n{}",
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
    let dir = std::env::temp_dir().join(format!("walk_example_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// The value of `key=` in a line, or `None`.
fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let start = line.find(&format!("{key}="))? + key.len() + 1;
    let rest = &line[start..];
    Some(rest.split_whitespace().next().unwrap_or(rest))
}

/// The final evidence line, `walk: moved=... ups ... evidence=...`.
fn final_line(stdout: &str) -> &str {
    stdout
        .lines()
        .rfind(|l| l.contains("walk: moved="))
        .expect("no final evidence line")
}

/// 1. Runs 300 frames offscreen and writes a 960×600 BMP.
#[test]
fn offscreen_run_exits_zero_and_writes_a_bmp() {
    let dir = scratch("bmp");
    let bmp = dir.join("walk.bmp");
    let stdout = run_checked(&[
        "--offscreen",
        "--frames",
        "300",
        "--screenshot",
        bmp.to_str().unwrap(),
    ]);
    assert!(
        stdout.contains("evidence=ok"),
        "run did not report convincing evidence:\n{stdout}"
    );
    let bytes = fs::read(&bmp).unwrap_or_else(|e| panic!("{} was not written: {e}", bmp.display()));
    assert!(bytes.len() > 54, "bmp is only {} bytes", bytes.len());
    assert_eq!(&bytes[0..2], b"BM", "not a BMP");
    let width = u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let height = u32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    assert_eq!((width, height), (960, 600), "bmp is {width}×{height}");
}

/// 2. The final evidence line carries movement, jump and grounding numbers
///    that clear the acceptance thresholds, and claims `evidence=ok`.
#[test]
fn evidence_line_reports_movement_jump_and_grounding() {
    let stdout = run_checked(&["--offscreen", "--frames", "300"]);
    let line = stdout
        .lines()
        .rfind(|l| l.contains("walk: moved="))
        .expect("no final evidence line");
    let moved: f32 = field(line, "moved")
        .unwrap_or_else(|| panic!("no moved= in {line}"))
        .parse()
        .unwrap();
    assert!(moved > 400.0, "moved={moved} ups, expected > 400");
    let jumps: i64 = field(line, "jumps")
        .unwrap_or_else(|| panic!("no jumps= in {line}"))
        .parse()
        .unwrap();
    assert!(jumps >= 1, "jumps={jumps}, expected >= 1");
    let grounded = field(line, "grounded").unwrap_or_else(|| panic!("no grounded= in {line}"));
    let mut parts = grounded.splitn(2, '/');
    let grounded_frames: i64 = parts.next().unwrap().parse().unwrap();
    let total: i64 = parts
        .next()
        .expect("grounded=P/N has no N")
        .parse()
        .unwrap();
    assert_eq!(total, 300, "grounded denominator is {total}, expected 300");
    assert!(
        (grounded_frames as f64) / (total as f64) > 0.5,
        "grounded {grounded_frames}/{total} is not over half the run"
    );
    assert!(
        line.contains("evidence=ok"),
        "line lacks evidence=ok: {line}"
    );
    assert!(line.contains("seed=0"), "line lacks seed=: {line}");
}

/// 3. An unknown argument is an error, in the examples' convention: exit 2.
#[test]
fn unknown_argument_fails_with_exit_2() {
    let out = run(&["--nonsense"]);
    assert_eq!(
        out.status.code(),
        Some(2),
        "expected exit 2, got {:?}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// 4. The default frame count is 300: five simulated seconds, so the
///    per-second evidence reaches t=5s and no further.
#[test]
fn default_frames_is_300() {
    let stdout = run_checked(&["--offscreen"]);
    assert!(
        stdout.contains("walk: t=5s"),
        "default run did not reach t=5s:\n{stdout}"
    );
    assert!(
        !stdout.contains("walk: t=6s"),
        "default run advanced past 300 frames:\n{stdout}"
    );
}

/// 5. The final evidence line reports the generated world — forest, stream,
///    house and mountains — with the walk gate fields still passing.
#[test]
fn scene_evidence_reports_forest_stream_house_mountains() {
    let stdout = run_checked(&["--offscreen", "--frames", "300"]);
    let line = final_line(&stdout);
    let trees: i64 = field(line, "trees")
        .unwrap_or_else(|| panic!("no trees= in {line}"))
        .parse()
        .unwrap();
    assert!(trees >= 30, "trees={trees}, expected >= 30");
    let mountains: i64 = field(line, "mountains")
        .unwrap_or_else(|| panic!("no mountains= in {line}"))
        .parse()
        .unwrap();
    assert!(mountains >= 8, "mountains={mountains}, expected >= 8");
    assert!(line.contains("stream=on"), "line lacks stream=on: {line}");
    assert!(line.contains("house=on"), "line lacks house=on: {line}");
    // The walk gate fields still pass.
    let moved: f32 = field(line, "moved")
        .unwrap_or_else(|| panic!("no moved= in {line}"))
        .parse()
        .unwrap();
    assert!(moved > 400.0, "moved={moved} ups, expected > 400");
    let jumps: i64 = field(line, "jumps")
        .unwrap_or_else(|| panic!("no jumps= in {line}"))
        .parse()
        .unwrap();
    assert!(jumps >= 1, "jumps={jumps}, expected >= 1");
    let grounded = field(line, "grounded").unwrap_or_else(|| panic!("no grounded= in {line}"));
    let mut parts = grounded.splitn(2, '/');
    let grounded_frames: i64 = parts.next().unwrap().parse().unwrap();
    let total: i64 = parts
        .next()
        .expect("grounded=P/N has no N")
        .parse()
        .unwrap();
    assert!(
        (grounded_frames as f64) / (total as f64) > 0.5,
        "grounded {grounded_frames}/{total} is not over half the run"
    );
    assert!(
        line.contains("evidence=ok"),
        "line lacks evidence=ok: {line}"
    );
}

/// 6. The screenshot is not black: the mean of every 97th pixel byte of the
///    24-bit BMP's pixel data is over 8.
#[test]
fn screenshot_is_not_black() {
    let dir = scratch("nonblack");
    let bmp = dir.join("scene.bmp");
    let _ = run_checked(&[
        "--offscreen",
        "--frames",
        "300",
        "--screenshot",
        bmp.to_str().unwrap(),
    ]);
    let bytes = fs::read(&bmp).unwrap_or_else(|e| panic!("{} was not written: {e}", bmp.display()));
    assert_eq!(&bytes[0..2], b"BM", "not a BMP");
    let start = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let pixels = &bytes[start..];
    assert!(!pixels.is_empty(), "bmp has no pixel data");
    let (mut sum, mut count) = (0u64, 0u64);
    let mut i = 0;
    while i < pixels.len() {
        sum += pixels[i] as u64;
        count += 1;
        i += 97;
    }
    let mean = sum as f64 / count as f64;
    assert!(
        mean > 8.0,
        "mean pixel byte {mean:.2} is not over 8 — the screenshot is black"
    );
}

/// 7. Two runs with the same seed print byte-identical stdout: the scene and
///    the walk are fully deterministic from the seed.
#[test]
fn same_seed_is_deterministic() {
    let a = run_checked(&["--offscreen", "--frames", "300", "--seed", "7"]);
    let b = run_checked(&["--offscreen", "--frames", "300", "--seed", "7"]);
    assert_eq!(
        a.as_bytes(),
        b.as_bytes(),
        "same seed produced different stdout"
    );
}

/// 8. Different seeds scatter different forests: the treehash of the tree
///    positions differs.
#[test]
fn different_seeds_give_different_forests() {
    let sa = run_checked(&["--offscreen", "--frames", "300", "--seed", "7"]);
    let sb = run_checked(&["--offscreen", "--frames", "300", "--seed", "8"]);
    let a = final_line(&sa);
    let b = final_line(&sb);
    let ha = field(a, "treehash").unwrap_or_else(|| panic!("no treehash= in {a}"));
    let hb = field(b, "treehash").unwrap_or_else(|| panic!("no treehash= in {b}"));
    assert_ne!(ha, hb, "seeds 7 and 8 produced the same treehash {ha}");
}

/// 9. The evidence line reports the herd: at least 3 animals, at least 30
///    frames with an animal walking, an animalhash — and every pre-existing
///    field still parses and passes its threshold.
#[test]
fn evidence_reports_animals_and_walking() {
    let stdout = run_checked(&["--offscreen", "--frames", "300"]);
    let line = final_line(&stdout);
    let animals: i64 = field(line, "animals")
        .unwrap_or_else(|| panic!("no animals= in {line}"))
        .parse()
        .unwrap();
    assert!(animals >= 3, "animals={animals}, expected >= 3");
    let walking: i64 = field(line, "walking")
        .unwrap_or_else(|| panic!("no walking= in {line}"))
        .parse()
        .unwrap();
    assert!(walking >= 30, "walking={walking}, expected >= 30");
    assert!(
        field(line, "animalhash").is_some(),
        "no animalhash= in {line}"
    );
    // The pre-existing fields still parse and pass.
    let moved: f32 = field(line, "moved")
        .unwrap_or_else(|| panic!("no moved= in {line}"))
        .parse()
        .unwrap();
    assert!(moved > 400.0, "moved={moved} ups, expected > 400");
    let jumps: i64 = field(line, "jumps")
        .unwrap_or_else(|| panic!("no jumps= in {line}"))
        .parse()
        .unwrap();
    assert!(jumps >= 1, "jumps={jumps}, expected >= 1");
    let grounded = field(line, "grounded").unwrap_or_else(|| panic!("no grounded= in {line}"));
    let mut parts = grounded.splitn(2, '/');
    let grounded_frames: i64 = parts.next().unwrap().parse().unwrap();
    let total: i64 = parts
        .next()
        .expect("grounded=P/N has no N")
        .parse()
        .unwrap();
    assert!(
        (grounded_frames as f64) / (total as f64) > 0.5,
        "grounded {grounded_frames}/{total} is not over half the run"
    );
    let trees: i64 = field(line, "trees")
        .unwrap_or_else(|| panic!("no trees= in {line}"))
        .parse()
        .unwrap();
    assert!(trees >= 30, "trees={trees}, expected >= 30");
    let mountains: i64 = field(line, "mountains")
        .unwrap_or_else(|| panic!("no mountains= in {line}"))
        .parse()
        .unwrap();
    assert!(mountains >= 8, "mountains={mountains}, expected >= 8");
    assert!(
        line.contains("evidence=ok"),
        "line lacks evidence=ok: {line}"
    );
}

/// 10. Two runs with the same seed print byte-identical stdout: the animals'
///     wander and animation are deterministic too.
#[test]
fn same_seed_animals_are_deterministic() {
    let a = run_checked(&["--offscreen", "--frames", "300", "--seed", "7"]);
    let b = run_checked(&["--offscreen", "--frames", "300", "--seed", "7"]);
    assert_eq!(
        a.as_bytes(),
        b.as_bytes(),
        "same seed produced different stdout"
    );
}

/// 11. Different seeds wander differently: the animalhash (seed + rounded
///     final positions) differs.
#[test]
fn different_seeds_wander_differently() {
    let sa = run_checked(&["--offscreen", "--frames", "300", "--seed", "7"]);
    let sb = run_checked(&["--offscreen", "--frames", "300", "--seed", "8"]);
    let a = final_line(&sa);
    let b = final_line(&sb);
    let ha = field(a, "animalhash").unwrap_or_else(|| panic!("no animalhash= in {a}"));
    let hb = field(b, "animalhash").unwrap_or_else(|| panic!("no animalhash= in {b}"));
    assert_ne!(ha, hb, "seeds 7 and 8 produced the same animalhash {ha}");
}

/// 12. The water animates: the wave phase — which drives every water
///     vertex's height and normal — advances across a 30-frame span and
///     stays inside `[0, TAU)`. The per-vertex motion itself is unit-tested
///     in `src/water.rs` (`grid_vertices_move_between_frames`); this pins
///     the evidence field that reports it.
#[test]
fn water_vertices_move_between_frames() {
    let tau = std::f32::consts::TAU;
    let a = run_checked(&["--offscreen", "--frames", "300"]);
    let b = run_checked(&["--offscreen", "--frames", "330"]);
    let pa: f32 = field(final_line(&a), "waterphase")
        .unwrap_or_else(|| panic!("no waterphase= in {}", final_line(&a)))
        .parse()
        .unwrap();
    let pb: f32 = field(final_line(&b), "waterphase")
        .unwrap_or_else(|| panic!("no waterphase= in {}", final_line(&b)))
        .parse()
        .unwrap();
    assert!((0.0..tau).contains(&pa), "waterphase {pa} outside [0, TAU)");
    assert!((0.0..tau).contains(&pb), "waterphase {pb} outside [0, TAU)");
    assert_ne!(pa, pb, "waterphase did not advance over 30 frames");
}

/// 13. The evidence line reports the water phase and the run stays
///     deterministic: two 300-frame runs with seed 7 print byte-identical
///     stdout — waterphase included — and the phase parses inside
///     `[0, TAU)` between `animalhash=` and `seed=`.
#[test]
fn evidence_reports_waterphase_and_stays_deterministic() {
    let a = run_checked(&["--offscreen", "--frames", "300", "--seed", "7"]);
    let b = run_checked(&["--offscreen", "--frames", "300", "--seed", "7"]);
    assert_eq!(
        a.as_bytes(),
        b.as_bytes(),
        "same seed produced different stdout"
    );
    let line = final_line(&a);
    let phase: f32 = field(line, "waterphase")
        .unwrap_or_else(|| panic!("no waterphase= in {line}"))
        .parse()
        .unwrap();
    assert!(
        (0.0..std::f32::consts::TAU).contains(&phase),
        "waterphase {phase} outside [0, TAU)"
    );
    assert!(
        line.contains("animalhash=") && line.contains("seed=7"),
        "line lost its neighbours: {line}"
    );
    assert!(
        line.contains("evidence=ok"),
        "line lacks evidence=ok: {line}"
    );
}

/// 14. The herd's skinning path (`skinning=gpu|cpu`) follows the caps
///     line's compute capability on the per-second and final lines: the
///     animals pose through `GpuSkin` where compute runs, the CPU
///     bake-into-vertices path where it does not.
#[test]
fn skinning_path_matches_compute_capability() {
    let stdout = run_checked(&["--offscreen", "--frames", "300"]);
    let caps = stdout
        .lines()
        .find(|l| l.contains("caps compute="))
        .unwrap_or_else(|| panic!("no caps line in:\n{stdout}"));
    let expected = match field(caps, "compute") {
        Some("true") => "gpu",
        Some("false") => "cpu",
        other => panic!("unparsable compute capability {other:?} in: {caps}"),
    };
    let per_second: Vec<&str> = stdout.lines().filter(|l| l.contains("walk: t=")).collect();
    assert!(
        !per_second.is_empty(),
        "no per-second evidence lines in:\n{stdout}"
    );
    for line in stdout.lines().filter(|l| l.contains("skinning=")) {
        assert_eq!(
            field(line, "skinning"),
            Some(expected),
            "skinning path does not follow the compute capability: {line}"
        );
    }
    assert_eq!(
        field(final_line(&stdout), "skinning"),
        Some(expected),
        "final line lacks the skinning path: {}",
        final_line(&stdout)
    );
    // The pre-existing evidence still passes alongside.
    assert!(
        final_line(&stdout).contains("evidence=ok"),
        "line lacks evidence=ok: {}",
        final_line(&stdout)
    );
}
