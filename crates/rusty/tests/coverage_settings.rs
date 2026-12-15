//! Settings persistence: the versioned RON round-trip (`Settings::to_ron` /
//! `Settings::from_ron`) and the `load_settings` / `save_settings` file pair.
//!
//! `Settings`' `PartialEq` compares the scalar fields and the group count
//! only (a `dyn SettingsGroup` has no equality to compare), so these tests
//! compare every registry row explicitly beside the scalars — a round-trip
//! that dropped the registry values would otherwise pass `==` unnoticed.

use rusty::settings::{SETTINGS_VERSION, SettingValue, Settings, load_settings, save_settings};

/// Every registry row as `(key, value)`, in row order.
fn rows_of(settings: &Settings) -> Vec<(String, SettingValue)> {
    settings
        .registry
        .all_rows()
        .into_iter()
        .map(|row| (row.key.to_string(), row.value))
        .collect()
}

/// Scalar equality plus row-by-row equality — what a lossless round-trip
/// must preserve. (`video.width`/`video.height` are settable through the
/// registry but are not rows, so they are not part of the file format and
/// not compared here.)
fn assert_same_settings(a: &Settings, b: &Settings) {
    assert_eq!(a, b, "scalar fields differ");
    assert_eq!(rows_of(a), rows_of(b), "registry rows differ");
}

/// A scratch path unique to this test and this process, so concurrent
/// `cargo test` runs do not collide (the example tests' pid convention).
fn scratch_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("rusty_settings_{name}_{}", std::process::id()))
}

/// The default settings round-trip through RON unchanged, registry values
/// included, and the written text is stable (re-writing the loaded copy
/// gives byte-identical text naming every row).
#[test]
fn default_settings_round_trip_through_ron() {
    let settings = Settings::default();
    let text = settings.to_ron();
    assert!(
        text.contains(&format!("version: {SETTINGS_VERSION}")),
        "the file names its version:\n{text}"
    );
    for row in settings.registry.all_rows() {
        assert!(
            text.contains(row.key),
            "the file lists every row; missing {}:\n{text}",
            row.key
        );
    }
    let back = Settings::from_ron(&text).expect("written text parses");
    assert_same_settings(&settings, &back);
    assert_eq!(back.to_ron(), text, "the written form is not stable");
}

/// Modified scalars, a volume change, a vsync toggle, an MSAA choice and
/// a shadows toggle all survive the round-trip.
#[test]
fn modified_scalars_and_registry_values_round_trip() {
    let mut settings = Settings {
        mouse_sensitivity: 0.0016,
        invert_y: true,
        move_speed: 800.0,
        sprint_multiplier: 3.5,
        fov: 90.0,
        overlay: false,
        grid: true,
        ..Settings::default()
    };
    assert!(
        settings
            .registry
            .set("audio.volume", SettingValue::Float(0.4))
    );
    assert!(
        settings
            .registry
            .set("video.vsync", SettingValue::Bool(false))
    );
    assert!(settings.registry.set("video.msaa", SettingValue::Choice(3)));
    assert!(
        settings
            .registry
            .set("video.shadows", SettingValue::Bool(false))
    );

    let back = Settings::from_ron(&settings.to_ron()).expect("written text parses");
    assert_same_settings(&settings, &back);
    assert_eq!(
        back.registry.get("audio.volume"),
        Some(SettingValue::Float(0.4))
    );
    assert_eq!(
        back.registry.get("video.vsync"),
        Some(SettingValue::Bool(false))
    );
    assert_eq!(
        back.registry.get("video.shadows"),
        Some(SettingValue::Bool(false))
    );
    assert_eq!(back.video().expect("video page").msaa, 8, "the 8x choice");
}

/// A key this build does not know (a newer build's row) is ignored, while
/// the known keys around it still apply.
#[test]
fn unknown_keys_in_values_are_ignored() {
    let text = format!(
        "(version: {SETTINGS_VERSION}, values: [(\"future.key\", Bool(true)), \
         (\"audio.volume\", Float(0.5))])"
    );
    let settings = Settings::from_ron(&text).expect("unknown keys are tolerated");
    assert_eq!(
        settings.registry.get("audio.volume"),
        Some(SettingValue::Float(0.5)),
        "the known key still applied"
    );
    assert_eq!(settings.registry.get("future.key"), None);
}

/// Missing fields take defaults — including a missing `version` — and an
/// unknown top-level field is ignored.
#[test]
fn missing_fields_default_and_unknown_fields_are_ignored() {
    let partial = Settings::from_ron("(fov: 80.0)").expect("a partial file parses");
    assert_eq!(partial.fov, 80.0);
    assert_eq!(
        partial.mouse_sensitivity,
        rusty::settings::DEFAULT_SENSITIVITY
    );
    assert!(partial.overlay, "the default overlay=true survived");

    let future_field = Settings::from_ron("(version: 1, some_future_field: 42, fov: 70.0)")
        .expect("unknown top-level fields are ignored");
    assert_eq!(future_field.fov, 70.0);
}

/// Out-of-range values are clamped by the scalar `clamp()` and by each
/// group's setter; non-finite scalars fall back to their defaults and a
/// non-finite registry float is refused (its default stands). The
/// removed `video.bloom` key is simply ignored — it is not a row any
/// more, so nothing clamps it; it is dropped.
#[test]
fn out_of_range_and_non_finite_values_are_clamped() {
    let text = "\
        (version: 1, mouse_sensitivity: 0.0, move_speed: -5.0, \
         sprint_multiplier: 99.0, fov: 999.0, \
         values: [(\"audio.volume\", Float(5.0)), (\"video.bloom\", Float(99.0)), \
                  (\"video.msaa\", Choice(99)), (\"audio.sfx\", Float(NaN))])";
    let settings = Settings::from_ron(text).expect("out-of-range text parses");
    assert_eq!(settings.mouse_sensitivity, 0.00005, "the clamp floor");
    assert_eq!(settings.move_speed, 50.0);
    assert_eq!(settings.sprint_multiplier, 6.0);
    assert_eq!(settings.fov, 120.0);
    assert_eq!(
        settings.registry.get("audio.volume"),
        Some(SettingValue::Float(1.0)),
        "volume clamped to its slider maximum"
    );
    assert_eq!(
        settings.registry.get("video.bloom"),
        None,
        "the removed post key is ignored, not clamped"
    );
    assert_eq!(
        settings.video().expect("video page").msaa,
        4,
        "an out-of-range choice is refused, keeping the default 4x"
    );
    assert_eq!(
        settings.registry.get("audio.sfx"),
        Some(SettingValue::Float(rusty::settings::DEFAULT_VOLUME)),
        "a NaN slider value is refused"
    );
    assert!(settings.is_valid());

    let nan = Settings::from_ron("(version: 1, mouse_sensitivity: NaN, fov: NaN)")
        .expect("NaN scalars parse");
    assert_eq!(nan.mouse_sensitivity, rusty::settings::DEFAULT_SENSITIVITY);
    assert_eq!(nan.fov, rusty::settings::DEFAULT_FOV);
}

/// A file written by an older build carrying the seven removed post
/// keys loads without error, drops every one of them, and still
/// applies the live keys around them; re-writing names none of them.
#[test]
fn legacy_post_keys_are_dropped_on_load() {
    let text = "\
        (version: 1, values: [(\"video.reflections\", Bool(true)), \
         (\"video.ssao\", Bool(true)), (\"video.fxaa\", Bool(true)), \
         (\"video.dof\", Bool(false)), (\"video.bloom\", Float(1.25)), \
         (\"video.exposure\", Float(1.5)), (\"video.vignette\", Float(0.5)), \
         (\"video.shadows\", Bool(false)), (\"audio.volume\", Float(0.5))])";
    let settings = Settings::from_ron(text).expect("a legacy file loads cleanly");
    for key in [
        "video.reflections",
        "video.ssao",
        "video.fxaa",
        "video.dof",
        "video.bloom",
        "video.exposure",
        "video.vignette",
    ] {
        assert_eq!(settings.registry.get(key), None, "{key} must be dropped");
    }
    assert_eq!(
        settings.registry.get("video.shadows"),
        Some(SettingValue::Bool(false)),
        "the live key after the legacy ones still applied"
    );
    assert_eq!(
        settings.registry.get("audio.volume"),
        Some(SettingValue::Float(0.5))
    );
    let rewritten = settings.to_ron();
    for key in ["video.bloom", "video.ssao", "video.exposure"] {
        assert!(!rewritten.contains(key), "{key} must not be written back");
    }
}

/// Malformed RON is rejected with a message naming the problem.
#[test]
fn malformed_ron_is_rejected_by_name() {
    for text in [
        "SettingsFile(version: 1, values: [",
        "(version: 1, fov: \"wide\")",
        "not a settings file at all",
    ] {
        let err = Settings::from_ron(text).unwrap_err();
        assert!(
            err.contains("not valid RON"),
            "error names the problem for {text:?}: {err}"
        );
    }
}

/// A file from a newer format version is rejected by name, as is the
/// unsupported explicit version 0.
#[test]
fn future_version_is_rejected_by_name() {
    let err = Settings::from_ron("(version: 999, fov: 80.0)").unwrap_err();
    assert!(err.contains("999"), "the version is named: {err}");
    assert!(err.contains("newer"), "the problem is named: {err}");

    let zero = Settings::from_ron("(version: 0, fov: 80.0)").unwrap_err();
    assert!(zero.contains("version 0"), "version 0 is named: {zero}");
}

/// Loading a missing file fails with an error naming the path.
#[test]
fn load_settings_names_a_missing_path() {
    let path = scratch_path("missing");
    let _ = std::fs::remove_file(&path);
    let err = load_settings(path.to_str().expect("utf8 temp path")).unwrap_err();
    assert!(
        err.contains(&path.display().to_string()),
        "the path is named: {err}"
    );
    assert!(err.contains("cannot read"), "the problem is named: {err}");
}

/// `save_settings` then `load_settings` round-trips through a real file;
/// the temp file is cleaned up.
#[test]
fn save_then_load_round_trips_through_a_temp_file() {
    let path = scratch_path("roundtrip");
    let _ = std::fs::remove_file(&path);
    let path_str = path.to_str().expect("utf8 temp path");

    let mut settings = Settings {
        fov: 84.0,
        ..Settings::default()
    };
    settings
        .registry
        .set("audio.music", SettingValue::Float(0.25));
    save_settings(path_str, &settings).expect("the temp file writes");

    let loaded = load_settings(path_str).expect("the saved file reads back");
    assert_same_settings(&settings, &loaded);

    let _ = std::fs::remove_file(&path);
    assert!(!path.exists(), "the temp file was cleaned up");
}

/// An unwritable destination (a regular file where a directory is needed)
/// fails with an error naming the path, rather than panicking.
#[test]
fn save_settings_names_an_unwritable_path() {
    let blocker = scratch_path("blocker");
    std::fs::write(&blocker, b"not a directory").expect("the blocker file writes");
    let path = blocker.join("settings.ron");
    let err =
        save_settings(path.to_str().expect("utf8 temp path"), &Settings::default()).unwrap_err();
    assert!(
        err.contains(&path.display().to_string()),
        "the path is named: {err}"
    );
    assert!(err.contains("cannot write"), "the problem is named: {err}");
    let _ = std::fs::remove_file(&blocker);
}
