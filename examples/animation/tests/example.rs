//! Integration tests for the `animation` example.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_animation"))
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("failed to run the animation binary")
}

fn stdout_of(out: &std::process::Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The value of `key=` in a line, or `None`.
fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let start = line.find(&format!("{key}="))? + key.len() + 1;
    let rest = &line[start..];
    Some(rest.split_whitespace().next().unwrap_or(rest))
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
        "animation exited {:?}\nstderr:\n{}",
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
    let dir = std::env::temp_dir().join(format!("animation_example_bmp_{}", std::process::id()));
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

/// The example reports a clip name and a blend factor in 0..1 each second.
#[test]
fn evidence_line_reports_a_clip_and_a_blend_factor() {
    // 130 frames at 1/60 s is 2.17 s, spanning at least one clip switch.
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
    let lines: Vec<&str> = stdout.lines().filter(|l| l.contains("clip=")).collect();
    assert!(!lines.is_empty(), "no clip lines in:\n{stdout}");
    for line in lines {
        assert!(
            line.contains("clip=idle") || line.contains("clip=wave"),
            "unexpected clip name in: {line}"
        );
        let blend_str = line.split("blend=").nth(1).expect("blend factor present");
        let blend: f32 = blend_str
            .split(|c: char| !(c.is_ascii_digit() || c == '.'))
            .next()
            .unwrap_or("")
            .parse()
            .unwrap_or_else(|_| panic!("blend factor not a number in: {line}"));
        assert!(
            (0.0..=1.0).contains(&blend),
            "blend factor {blend} out of range in: {line}"
        );
    }
    // Over 2.17 s with a switch every 2 s, both clips must appear.
    assert!(
        stdout.contains("clip=idle"),
        "idle clip never played:\n{stdout}"
    );
    assert!(
        stdout.contains("clip=wave"),
        "wave clip never played:\n{stdout}"
    );
    assert!(
        stdout.contains("avg_tick="),
        "missing tick timing in:\n{stdout}"
    );
}

/// The skinning path (`skinning=gpu|cpu`) matches the caps line's compute
/// capability on the per-second and final lines: GPU skinning where the
/// adapter reports compute, the CPU `skin()` fallback where it does not.
#[test]
fn skinning_path_matches_compute_capability() {
    // 130 frames at 1/60 s is 2.17 s, so at least one per-second line and
    // the final line print.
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
    let caps = stdout
        .lines()
        .find(|l| l.contains("caps compute="))
        .unwrap_or_else(|| panic!("no caps line in:\n{stdout}"));
    let expected = match field(caps, "compute") {
        Some("true") => "gpu",
        Some("false") => "cpu",
        other => panic!("unparsable compute capability {other:?} in: {caps}"),
    };
    let per_second: Vec<&str> = stdout
        .lines()
        .filter(|l| l.contains("animation: t="))
        .collect();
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
    let final_line = stdout
        .lines()
        .rfind(|l| l.contains("frames="))
        .expect("no final evidence line");
    assert_eq!(
        field(final_line, "skinning"),
        Some(expected),
        "final line lacks the skinning path: {final_line}"
    );
}
