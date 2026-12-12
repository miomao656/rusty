//! walk — the first-person walkthrough example: the desktop executable.
//!
//! The application lives in the library target — the Android build compiles
//! the same source as the `libmain` cdylib and enters through its own
//! `android_main` — so this binary is only the desktop entry: parse the
//! arguments, run offscreen (evidence) or windowed (the FPS). See the
//! library's crate doc for the example itself.
fn main() {
    main::run();
}
