//! Integration tests for the `raytracing` example.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_raytracing"))
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("failed to run the raytracing binary")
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
        "raytracing exited {:?}\nstderr:\n{}",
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
    let dir = std::env::temp_dir().join(format!("raytracing_example_bmp_{}", std::process::id()));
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

/// The example prints a capability line and which path the renderer took.
#[test]
fn evidence_line_reports_capabilities_and_path() {
    let out = run(&[
        "--offscreen",
        "--frames",
        "20",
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
    // The startup capability line names every feature the spec asks about.
    assert!(
        stdout.contains("ray_tracing_pipelines="),
        "missing ray-tracing pipelines in:\n{stdout}"
    );
    assert!(
        stdout.contains("ray_query="),
        "missing ray query in:\n{stdout}"
    );
    assert!(
        stdout.contains("mesh_shaders="),
        "missing mesh shaders in:\n{stdout}"
    );
    assert!(
        stdout.contains("adapter="),
        "missing adapter name in:\n{stdout}"
    );
    // The renderer reports which path it took.
    assert!(
        stdout.contains("path=ray-traced") || stdout.contains("path=raster-fallback"),
        "missing renderer path in:\n{stdout}"
    );
    // The measurement is sane: some samples, a bounded shadowed count.
    assert!(
        stdout.contains("shadow_samples="),
        "missing shadow sample count in:\n{stdout}"
    );
    assert!(
        stdout.contains("avg_tick="),
        "missing tick timing in:\n{stdout}"
    );
}
