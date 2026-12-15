//! Integration tests for the `plugin_demo` example: the binary's evidence
//! line and the screenshot. The in-process seam effects and the degrade
//! behaviour live in `plugin_effects.rs`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_plugin_demo"))
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("failed to run the plugin_demo binary")
}

fn stdout_of(out: &std::process::Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The example runs 130 offscreen frames, prints the plugin evidence twice
/// (once per simulated second) and the totals line, and exits zero.
///
/// The counts are deterministic: the frame path runs the registered pass once
/// per frame and the schedule runs the system once per step, so at the end
/// `pass_runs=130` and `ticks=130` exactly.
#[test]
fn runs_offscreen_and_prints_the_plugin_evidence() {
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
        "plugin_demo exited {:?}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = stdout_of(&out);

    // The per-second evidence line carries all four registrations.
    let evidence: Vec<&str> = stdout
        .lines()
        .filter(|l| l.contains("plugin=tint_demo"))
        .collect();
    assert!(
        evidence.len() >= 2,
        "expected at least two evidence lines, got {}:\n{stdout}",
        evidence.len()
    );
    for line in &evidence {
        assert!(line.contains("v1.0.0"), "missing version in: {line}");
        assert!(
            line.contains("pass=tint_overlay runs="),
            "missing pass runs in: {line}"
        );
        assert!(line.contains("loader=txt"), "missing loader in: {line}");
        assert!(line.contains("ticks="), "missing ticks in: {line}");
        assert!(
            line.contains("shader=tint_stripes"),
            "custom shader not registered/live in: {line}"
        );
    }
    // The totals line proves the pass and the system ran every frame.
    assert!(
        stdout.contains("frames=130"),
        "missing frame count in:\n{stdout}"
    );
    assert!(
        stdout.contains("pass_runs=130"),
        "the registered pass did not run every frame:\n{stdout}"
    );
    assert!(
        stdout.contains("ticks=130"),
        "the registered system did not run every frame:\n{stdout}"
    );
    assert!(
        stdout.contains("shader=tint_stripes"),
        "the totals line does not report the live custom shader:\n{stdout}"
    );
}

/// The screenshot is a BMP of the expected size and a non-black frame: the
/// scene the demo renders must actually reach the target.
#[test]
fn screenshot_is_a_non_black_bmp() {
    let dir = std::env::temp_dir().join(format!("plugin_demo_example_bmp_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("shot.bmp");
    let path_str = path.to_str().unwrap();
    let out = run(&[
        "--offscreen",
        "--frames",
        "60",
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
    // Non-black: the pixel region carries real colour, not an all-zero frame.
    // The pixel-data offset is the BMP field at bytes 10..14.
    let pixel_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let pixels = bytes.get(pixel_offset..).unwrap_or(&[]);
    assert!(!pixels.is_empty(), "bmp has no pixel data");
    let non_zero = pixels.iter().filter(|b| **b != 0).count();
    assert!(
        non_zero * 100 > pixels.len(),
        "frame is black: {non_zero}/{} non-zero pixel bytes",
        pixels.len()
    );
    let _ = fs::remove_file(&path);
}
