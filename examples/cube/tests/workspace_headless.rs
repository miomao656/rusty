//! Workspace-level test: runs all four examples headless and asserts each one
//! exits zero and writes its BMP.
//!
//! It lives in the `cube` crate's test suite but exercises every example
//! binary. The binary paths are resolved from `CARGO_BIN_EXE_cube` (which is
//! `target/debug/cube`), so the other three are its siblings in the same target
//! directory; any that are missing are built on demand.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const EXAMPLES: [&str; 4] = ["cube", "particles", "animation", "raytracing"];

/// The target directory that holds the compiled example binaries.
fn target_dir() -> PathBuf {
    Path::new(env!("CARGO_BIN_EXE_cube"))
        .parent()
        .expect("CARGO_BIN_EXE_cube has a parent directory")
        .to_path_buf()
}

/// The path to an example binary, building it first if it is not present.
fn bin(name: &str) -> PathBuf {
    let path = target_dir().join(name);
    if !path.exists() {
        let status = Command::new("cargo")
            .args(["build", "-p", name, "--quiet"])
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke cargo to build {name}: {e}"));
        assert!(status.success(), "cargo build -p {name} failed");
    }
    assert!(path.exists(), "{name} binary missing at {}", path.display());
    path
}

#[test]
fn all_four_examples_run_headless_and_write_a_bmp() {
    let dir = std::env::temp_dir().join(format!(
        "examples_workspace_headless_{}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    for name in EXAMPLES {
        let exe = bin(name);
        let bmp = dir.join(format!("{name}.bmp"));
        let bmp_str = bmp.to_str().unwrap();
        let out = Command::new(&exe)
            .args([
                "--offscreen",
                "--frames",
                "30",
                "--width",
                "120",
                "--height",
                "90",
                "--screenshot",
                bmp_str,
            ])
            .output()
            .unwrap_or_else(|e| panic!("failed to run {name}: {e}"));
        assert!(
            out.status.success(),
            "{name} exited {:?}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = fs::read(&bmp).unwrap_or_else(|e| panic!("{name} wrote no bmp: {e}"));
        assert!(bytes.len() > 54, "{name} bmp is only {} bytes", bytes.len());
        assert_eq!(&bytes[0..2], b"BM", "{name} bmp is not a BMP");
        let width = u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let height = u32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        assert_eq!((width, height), (120, 90), "{name} bmp is {width}x{height}");
        let _ = fs::remove_file(&bmp);
    }
}
