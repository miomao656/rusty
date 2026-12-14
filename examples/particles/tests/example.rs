//! Integration tests for the `particles` example.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_particles"))
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("failed to run the particles binary")
}

fn stdout_of(out: &std::process::Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The example builds an engine offscreen and runs N frames without panicking.
#[test]
fn runs_offscreen_without_panicking() {
    let out = run(&[
        "--offscreen",
        "--frames",
        "40",
        "--width",
        "160",
        "--height",
        "120",
    ]);
    assert!(
        out.status.success(),
        "particles exited {:?}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = stdout_of(&out);
    assert!(
        stdout.contains("frames=40"),
        "missing frame count in:\n{stdout}"
    );
}

/// The screenshot path writes a non-empty BMP of the expected size.
#[test]
fn screenshot_is_a_bmp_of_the_expected_size() {
    let dir = std::env::temp_dir().join(format!("particles_example_bmp_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("shot.bmp");
    let path_str = path.to_str().unwrap();
    let out = run(&[
        "--offscreen",
        "--frames",
        "10",
        "--width",
        "64",
        "--height",
        "48",
        "--screenshot",
        path_str,
    ]);
    assert!(
        out.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = fs::read(&path).expect("screenshot was not written");
    assert!(bytes.len() > 54, "bmp is only {} bytes", bytes.len());
    assert_eq!(&bytes[0..2], b"BM", "not a BMP");
    let width = u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let height = u32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    assert_eq!((width, height), (64, 48), "bmp dimensions {width}x{height}");
    let header_size = u32::from_le_bytes([bytes[2], bytes[3], bytes[4], bytes[5]]) as usize;
    assert_eq!(
        header_size,
        bytes.len(),
        "header size {} vs file {}",
        header_size,
        bytes.len()
    );
    let _ = fs::remove_file(&path);
}

/// The example reports a non-zero alive count each simulated second.
#[test]
fn evidence_line_reports_a_nonzero_alive_count() {
    // 200 particles/s over 2.17 s ramps the alive count well above zero.
    let out = run(&[
        "--offscreen",
        "--frames",
        "130",
        "--width",
        "64",
        "--height",
        "48",
    ]);
    assert!(
        out.status.success(),
        "stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = stdout_of(&out);
    let alive: Vec<usize> = stdout
        .lines()
        .filter(|l| l.contains("alive="))
        .filter_map(|l| {
            l.split("alive=")
                .nth(1)?
                .split(|c: char| !c.is_ascii_digit())
                .next()?
                .parse()
                .ok()
        })
        .collect();
    assert!(!alive.is_empty(), "no alive-count lines in:\n{stdout}");
    let last = *alive.last().unwrap();
    assert!(last > 0, "alive count is zero: {alive:?}");
    // The steady state is roughly emit_rate * lifetime = 200 * 2.5 = 500.
    assert!(
        last > 100,
        "alive count {last} is implausibly low for 200/s over 2.5 s"
    );
    assert!(
        stdout.contains("avg_tick="),
        "missing tick timing in:\n{stdout}"
    );
}
