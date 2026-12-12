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

/// A scratch directory unique to this test, so parallel tests do not collide.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("walk_example_{name}"));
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
