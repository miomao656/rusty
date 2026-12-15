//! Player-adjustable settings, and the seam a game extends them through.
//!
//! # Why this is a seam and not a struct
//!
//! An engine that hardcodes its sensitivity cannot be played by anyone whose
//! preference differs, and one with no way for a game to add its own options
//! forces every title to fork the settings code. So the engine's own audio and
//! video options are implemented as [`SettingsGroup`]s — the same trait a game
//! implements to add a graphics-quality page, a mod-config section or a
//! accessibility page. Nothing about them is special-cased in the core.
//!
//! ```
//! use rusty::settings::{Control, SettingRow, SettingValue, SettingsGroup, SettingsRegistry};
//!
//! /// A game's own page: it goes through the same interface the engine's
//! /// audio and video pages do.
//! struct GameplayGroup { difficulty: usize }
//!
//! impl SettingsGroup for GameplayGroup {
//!     fn id(&self) -> &'static str { "gameplay" }
//!     fn title(&self) -> &'static str { "Gameplay" }
//!     fn rows(&self) -> Vec<SettingRow> {
//!         vec![SettingRow {
//!             key: "difficulty",
//!             label: "Difficulty",
//!             control: Control::Choice { options: &["easy", "normal", "hard"] },
//!             value: SettingValue::Choice(self.difficulty),
//!         }]
//!     }
//!     fn set(&mut self, key: &str, value: SettingValue) -> bool {
//!         if key != "difficulty" { return false; }
//!         if let SettingValue::Choice(i) = value { self.difficulty = i; true } else { false }
//!     }
//!     fn as_any(&self) -> &(dyn std::any::Any + 'static) { self }
//! }
//!
//! let mut registry = SettingsRegistry::new();
//! registry.add(Box::new(GameplayGroup { difficulty: 1 }));
//! assert_eq!(registry.groups()[0].title(), "Gameplay");
//! ```
//!
//! # Settings files
//!
//! [`Settings::to_ron`] writes [`Settings`] as a versioned RON document
//! ([`SettingsFile`], [`SETTINGS_VERSION`] today) and [`Settings::from_ron`]
//! reads one back. The file carries the scalar fields plus every registry
//! row in row order ([`SettingsRegistry::all_rows`]), so it is
//! self-describing and its output is stable. [`load_settings`] and
//! [`save_settings`] are the file wrappers around that pair.
//!
//! Loading is tolerant, in the degrade-don't-panic spirit: a field the file
//! omits takes its default, an unknown top-level field is ignored, and an
//! unknown key in `values` is ignored (it may belong to a newer build). The
//! scalar fields are then clamped by [`Settings::clamp`] and each registry
//! value goes through its group's setter, which clamps sliders and refuses
//! wrong-shaped or out-of-range choices. What is *not* tolerated is a file
//! from a newer format version (rejected by name) or malformed RON. Keys a
//! group accepts through `set` but never lists as a row (today
//! `video.width`/`video.height`) are not persisted, because `values` is
//! built from the rows. The seven post keys an older build wrote
//! (`video.reflections`, `video.ssao`, `video.fxaa`, `video.dof`,
//! `video.bloom`, `video.exposure`, `video.vignette`) are unknown keys
//! now: a file carrying them loads cleanly and silently drops them, and
//! the next save no longer names them.

use ron::ser::{PrettyConfig, to_string_pretty};
use serde::{Deserialize, Serialize};

/// The fixed simulation step used by the movement defaults below.
pub const DEFAULT_SENSITIVITY: f32 = 0.0008;
/// Walking speed in world units per second.
pub const DEFAULT_MOVE_SPEED: f32 = 620.0;
/// Sprint multiplier.
pub const DEFAULT_SPRINT: f32 = 2.6;
/// Horizontal field of view in degrees.
pub const DEFAULT_FOV: f32 = 62.0;
/// Master volume.
pub const DEFAULT_VOLUME: f32 = 1.0;

/// A value a setting can hold.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum SettingValue {
    /// A checkbox.
    Bool(bool),
    /// A slider or a numeric field.
    Float(f32),
    /// An index into a [`Control::Choice`]'s options.
    Choice(usize),
}

/// How a setting is drawn in a menu.
#[derive(Clone, Debug)]
pub enum Control {
    /// A checkbox.
    Toggle,
    /// A slider between `min` and `max`.
    Slider {
        /// Lower bound.
        min: f32,
        /// Upper bound.
        max: f32,
        /// Snap increment; zero means continuous.
        step: f32,
    },
    /// A pick-one list.
    Choice {
        /// The options, in order.
        options: &'static [&'static str],
    },
}

/// One row in a settings menu: what to call it, how to draw it, and its value.
#[derive(Clone, Debug)]
pub struct SettingRow {
    /// Stable key [`SettingsGroup::set`] matches on.
    pub key: &'static str,
    /// Label shown to the player.
    pub label: &'static str,
    /// How to draw the control.
    pub control: Control,
    /// The current value.
    pub value: SettingValue,
}

/// A group of settings a menu can show.
///
/// The engine's audio and video options implement this trait, so a game adding
/// its own page is doing exactly what the engine does rather than reaching into
/// anything private.
pub trait SettingsGroup: Send + Sync {
    /// Stable identifier, used to find the group again.
    fn id(&self) -> &'static str;

    /// Title shown above the group's rows.
    fn title(&self) -> &'static str;

    /// The group's rows, in display order.
    fn rows(&self) -> Vec<SettingRow>;

    /// Apply a change. Returns false when the key is unknown or the value is
    /// the wrong shape, so a caller cannot silently corrupt a setting.
    fn set(&mut self, key: &str, value: SettingValue) -> bool;

    /// Downcast hook, so a caller that knows a group's concrete type can read
    /// its fields without the registry carrying type-erased accessors for
    /// every option the engine ships.
    fn as_any(&self) -> &dyn std::any::Any;
}

/// The groups a menu shows, in order.
#[derive(Default)]
pub struct SettingsRegistry {
    groups: Vec<Box<dyn SettingsGroup>>,
}

impl SettingsRegistry {
    /// An empty registry. Add the engine's built-in pages and any a game
    /// contributes.
    #[must_use]
    pub fn new() -> SettingsRegistry {
        SettingsRegistry { groups: Vec::new() }
    }

    /// A registry holding the engine's audio and video pages.
    #[must_use]
    pub fn with_builtin() -> SettingsRegistry {
        let mut r = SettingsRegistry::new();
        r.add(Box::new(AudioGroup::default()));
        r.add(Box::new(VideoGroup::default()));
        r
    }

    /// Append a group. A second group with the same id replaces the first, so a
    /// game can override an engine page without duplicating it.
    pub fn add(&mut self, group: Box<dyn SettingsGroup>) {
        let id = group.id();
        self.groups.retain(|g| g.id() != id);
        self.groups.push(group);
    }

    /// Every group, in order.
    #[must_use]
    pub fn groups(&self) -> &[Box<dyn SettingsGroup>] {
        &self.groups
    }

    /// Find a group by id.
    #[must_use]
    pub fn group(&self, id: &str) -> Option<&dyn SettingsGroup> {
        self.groups
            .iter()
            .find(|g| g.id() == id)
            .map(|g| g.as_ref())
    }

    /// Change one setting. Returns false when no group claims the key.
    pub fn set(&mut self, key: &str, value: SettingValue) -> bool {
        self.groups.iter_mut().any(|g| g.set(key, value))
    }

    /// Read one setting back, or None when no group holds the key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<SettingValue> {
        for g in &self.groups {
            for row in g.rows() {
                if row.key == key {
                    return Some(row.value);
                }
            }
        }
        None
    }

    /// Every row across every group, flattened.
    #[must_use]
    pub fn all_rows(&self) -> Vec<SettingRow> {
        self.groups.iter().flat_map(|g| g.rows()).collect()
    }
}

/// Audio settings. Volume is the one knob the engine's mixer already exposes;
/// the rest are recorded here so a game can bind them to its own banks.
#[derive(Clone, Debug)]
pub struct AudioGroup {
    /// Master volume, 0 to 1.
    pub volume: f32,
    /// Effects volume, 0 to 1.
    pub sfx_volume: f32,
    /// Music volume, 0 to 1.
    pub music_volume: f32,
    /// Mute everything.
    pub muted: bool,
    /// Index into [`AudioGroup::OUTPUTS`].
    pub output: usize,
}

impl AudioGroup {
    /// The output-device choices. Index 0 is the system default; the engine's
    /// `NullAudio` backend is the silent fallback when none is available.
    pub const OUTPUTS: [&'static str; 2] = ["system default", "silent"];
}

impl Default for AudioGroup {
    fn default() -> AudioGroup {
        AudioGroup {
            volume: DEFAULT_VOLUME,
            sfx_volume: DEFAULT_VOLUME,
            music_volume: 0.7,
            muted: false,
            output: 0,
        }
    }
}

impl SettingsGroup for AudioGroup {
    fn id(&self) -> &'static str {
        "audio"
    }

    fn title(&self) -> &'static str {
        "Audio"
    }

    fn rows(&self) -> Vec<SettingRow> {
        vec![
            SettingRow {
                key: "audio.muted",
                label: "Mute",
                control: Control::Toggle,
                value: SettingValue::Bool(self.muted),
            },
            SettingRow {
                key: "audio.volume",
                label: "Master volume",
                control: Control::Slider {
                    min: 0.0,
                    max: 1.0,
                    step: 0.05,
                },
                value: SettingValue::Float(self.volume),
            },
            SettingRow {
                key: "audio.sfx",
                label: "Effects",
                control: Control::Slider {
                    min: 0.0,
                    max: 1.0,
                    step: 0.05,
                },
                value: SettingValue::Float(self.sfx_volume),
            },
            SettingRow {
                key: "audio.music",
                label: "Music",
                control: Control::Slider {
                    min: 0.0,
                    max: 1.0,
                    step: 0.05,
                },
                value: SettingValue::Float(self.music_volume),
            },
            SettingRow {
                key: "audio.output",
                label: "Output device",
                control: Control::Choice {
                    options: &AudioGroup::OUTPUTS,
                },
                value: SettingValue::Choice(self.output),
            },
        ]
    }

    fn set(&mut self, key: &str, value: SettingValue) -> bool {
        match (key, value) {
            ("audio.muted", SettingValue::Bool(v)) => {
                self.muted = v;
                true
            }
            ("audio.volume", SettingValue::Float(v)) if v.is_finite() => {
                self.volume = v.clamp(0.0, 1.0);
                true
            }
            ("audio.sfx", SettingValue::Float(v)) if v.is_finite() => {
                self.sfx_volume = v.clamp(0.0, 1.0);
                true
            }
            ("audio.music", SettingValue::Float(v)) if v.is_finite() => {
                self.music_volume = v.clamp(0.0, 1.0);
                true
            }
            ("audio.output", SettingValue::Choice(i)) if i < AudioGroup::OUTPUTS.len() => {
                self.output = i;
                true
            }
            _ => false,
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Video settings. The page offers only rows that do something:
/// `vsync`, `fullscreen` and `shadows` are applied live
/// (`Engine::apply_video_settings` drives the swapchain present mode, the
/// window's fullscreen state and the renderer's shadow toggle).
/// `msaa` is a startup preference: the sample count is fixed at engine
/// creation (`Engine::new_with_msaa`), so changing the row takes effect
/// on the next launch. The post chain (screen-space reflections, SSAO,
/// FXAA, depth of field, bloom, exposure, vignette) is not a settings
/// page concern: an application drives it through the renderer's public
/// post fields and `Renderer::set_quality` presets (the demo tunes it
/// per scene and overrides with `--quality`), so seven inert rows that
/// never applied to anything were removed — files carrying their old
/// keys load and drop them (see the module docs).
#[derive(Clone, Debug)]
pub struct VideoGroup {
    /// Window width in pixels.
    pub width: u32,
    /// Window height in pixels.
    pub height: u32,
    /// Run borderless-fullscreen rather than windowed.
    pub fullscreen: bool,
    /// Cap frames to the display refresh rate.
    pub vsync: bool,
    /// MSAA sample count; 1 disables it. Startup-only: consumed when the
    /// engine is created (`Engine::new_with_msaa` supports 1/2/4; any
    /// other value, including this row's 8x option, falls back to 4), so
    /// a menu change takes effect on the next launch.
    pub msaa: u32,
    /// Draw shadows. Live: applied through `Engine::apply_video_settings`
    /// to the renderer's `shadows_enabled` toggle, so flipping the row
    /// takes effect on the next frame.
    pub shadows: bool,
}

impl Default for VideoGroup {
    fn default() -> VideoGroup {
        VideoGroup {
            width: 1280,
            height: 720,
            fullscreen: false,
            vsync: true,
            msaa: 4,
            shadows: true,
        }
    }
}

impl VideoGroup {
    /// The MSAA choices, as sample counts. The engine builds 1/2/4;
    /// the 8x choice is recorded but falls back to 4x at engine creation
    /// (see [`crate::render::backend::supported_msaa_samples`]).
    pub const MSAA_OPTIONS: [u32; 4] = [1, 2, 4, 8];
}

impl SettingsGroup for VideoGroup {
    fn id(&self) -> &'static str {
        "video"
    }

    fn title(&self) -> &'static str {
        "Video"
    }

    fn rows(&self) -> Vec<SettingRow> {
        let msaa_index = VideoGroup::MSAA_OPTIONS
            .iter()
            .position(|&m| m == self.msaa)
            .unwrap_or(2);
        vec![
            SettingRow {
                key: "video.fullscreen",
                label: "Fullscreen",
                control: Control::Toggle,
                value: SettingValue::Bool(self.fullscreen),
            },
            SettingRow {
                key: "video.vsync",
                label: "Vertical sync",
                control: Control::Toggle,
                value: SettingValue::Bool(self.vsync),
            },
            SettingRow {
                key: "video.msaa",
                label: "Anti-aliasing (MSAA)",
                control: Control::Choice {
                    options: &["off", "2x", "4x", "8x"],
                },
                value: SettingValue::Choice(msaa_index),
            },
            SettingRow {
                key: "video.shadows",
                label: "Shadows",
                control: Control::Toggle,
                value: SettingValue::Bool(self.shadows),
            },
        ]
    }

    fn set(&mut self, key: &str, value: SettingValue) -> bool {
        match (key, value) {
            ("video.fullscreen", SettingValue::Bool(v)) => {
                self.fullscreen = v;
                true
            }
            ("video.vsync", SettingValue::Bool(v)) => {
                self.vsync = v;
                true
            }
            ("video.msaa", SettingValue::Choice(i)) if i < VideoGroup::MSAA_OPTIONS.len() => {
                self.msaa = VideoGroup::MSAA_OPTIONS[i];
                true
            }
            ("video.shadows", SettingValue::Bool(v)) => {
                self.shadows = v;
                true
            }
            // Width and height are separate keys. Encoding both into one float
            // as width * 1e6 + height needs about 1.9e9 to be exact, and an
            // f32 only holds integers to 2^24, so the low digits were lost.
            ("video.width", SettingValue::Float(v)) if v.is_finite() && v > 0.0 => {
                self.width = (v as u32).clamp(1, 16384);
                true
            }
            ("video.height", SettingValue::Float(v)) if v.is_finite() && v > 0.0 => {
                self.height = (v as u32).clamp(1, 16384);
                true
            }
            _ => false,
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Settings file format version written by [`Settings::to_ron`] and accepted
/// by [`Settings::from_ron`]. A file naming a newer version is rejected by
/// name; a file that omits `version` takes this version through
/// [`SettingsFile`]’s `Default`.
pub const SETTINGS_VERSION: u32 = 1;

/// The on-disk shape of a [`Settings`]: the scalar fields plus every
/// registry row as a `(key, value)` pair, in row order.
///
/// `values` is a `Vec` rather than a map so the file lists rows in the
/// order [`SettingsRegistry::all_rows`] yields them — the same order a
/// settings menu shows — which keeps the written file stable and readable.
/// Every field defaults (see the `Default` impl, which mirrors
/// [`Settings::default`]’s scalars), so a hand-written file may carry only
/// the fields it overrides.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SettingsFile {
    /// Format version; [`SETTINGS_VERSION`] today.
    pub version: u32,
    /// Radians of yaw and pitch per pixel of mouse travel.
    pub mouse_sensitivity: f32,
    /// Invert the vertical mouse axis.
    pub invert_y: bool,
    /// Walking speed in world units per second.
    pub move_speed: f32,
    /// Speed multiplier while sprinting.
    pub sprint_multiplier: f32,
    /// Horizontal field of view in degrees.
    pub fov: f32,
    /// Draw the debug overlay.
    pub overlay: bool,
    /// Draw the cluster grid.
    pub grid: bool,
    /// Every registry row, in row order. Unknown keys are ignored on load.
    pub values: Vec<(String, SettingValue)>,
}

impl Default for SettingsFile {
    fn default() -> SettingsFile {
        SettingsFile {
            version: SETTINGS_VERSION,
            mouse_sensitivity: DEFAULT_SENSITIVITY,
            invert_y: false,
            move_speed: DEFAULT_MOVE_SPEED,
            sprint_multiplier: DEFAULT_SPRINT,
            fov: DEFAULT_FOV,
            overlay: true,
            grid: false,
            values: Vec::new(),
        }
    }
}

/// Everything a player can turn that is common to every game built on the
/// engine. Game-specific options belong in a [`SettingsGroup`], not here.
pub struct Settings {
    /// Radians of yaw and pitch per pixel of mouse travel.
    pub mouse_sensitivity: f32,
    /// Invert the vertical mouse axis.
    pub invert_y: bool,
    /// Walking speed in world units per second.
    pub move_speed: f32,
    /// Speed multiplier while sprinting.
    pub sprint_multiplier: f32,
    /// Horizontal field of view in degrees.
    pub fov: f32,
    /// Draw the debug overlay.
    pub overlay: bool,
    /// Draw the cluster grid.
    pub grid: bool,
    /// The engine's audio and video pages, plus any a game added.
    pub registry: SettingsRegistry,
}

impl std::fmt::Debug for Settings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Settings")
            .field("mouse_sensitivity", &self.mouse_sensitivity)
            .field("invert_y", &self.invert_y)
            .field("move_speed", &self.move_speed)
            .field("sprint_multiplier", &self.sprint_multiplier)
            .field("fov", &self.fov)
            .field("overlay", &self.overlay)
            .field("grid", &self.grid)
            .field("groups", &self.registry.groups().len())
            .finish()
    }
}

/// Two settings are equal when their own fields are. The registry is compared
/// by group count, because a `dyn SettingsGroup` has no equality to compare.
impl PartialEq for Settings {
    fn eq(&self, other: &Settings) -> bool {
        self.mouse_sensitivity == other.mouse_sensitivity
            && self.invert_y == other.invert_y
            && self.move_speed == other.move_speed
            && self.sprint_multiplier == other.sprint_multiplier
            && self.fov == other.fov
            && self.overlay == other.overlay
            && self.grid == other.grid
            && self.registry.groups().len() == other.registry.groups().len()
    }
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            mouse_sensitivity: DEFAULT_SENSITIVITY,
            invert_y: false,
            move_speed: DEFAULT_MOVE_SPEED,
            sprint_multiplier: DEFAULT_SPRINT,
            fov: DEFAULT_FOV,
            overlay: true,
            grid: false,
            registry: SettingsRegistry::with_builtin(),
        }
    }
}

impl Settings {
    /// True when every value is inside the range the engine can use.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.sensitivity_is_usable()
            && self.move_speed.is_finite()
            && self.move_speed > 0.0
            && self.sprint_multiplier >= 1.0
            && (30.0..=120.0).contains(&self.fov)
    }

    /// True when the sensitivity is usable. Split out so a menu can name the
    /// offending setting rather than rejecting the whole struct.
    #[must_use]
    pub fn sensitivity_is_usable(&self) -> bool {
        self.mouse_sensitivity.is_finite()
            && self.mouse_sensitivity > 0.0
            && self.mouse_sensitivity <= 0.02
    }

    /// Clamp every value into its usable range.
    ///
    /// A settings file written by an older version, or one edited by hand,
    /// should not produce an unplayable camera.
    pub fn clamp(&mut self) {
        self.mouse_sensitivity = self.mouse_sensitivity.clamp(0.00005, 0.02);
        self.move_speed = self.move_speed.clamp(50.0, 5000.0);
        self.sprint_multiplier = self.sprint_multiplier.clamp(1.0, 6.0);
        self.fov = self.fov.clamp(30.0, 120.0);
        if !self.mouse_sensitivity.is_finite() {
            self.mouse_sensitivity = DEFAULT_SENSITIVITY;
        }
        if !self.move_speed.is_finite() {
            self.move_speed = DEFAULT_MOVE_SPEED;
        }
        if !self.sprint_multiplier.is_finite() {
            self.sprint_multiplier = DEFAULT_SPRINT;
        }
        if !self.fov.is_finite() {
            self.fov = DEFAULT_FOV;
        }
    }

    /// Write these settings as pretty RON ([`SettingsFile`]).
    ///
    /// `values` lists *every* row from [`SettingsRegistry::all_rows`] in row
    /// order, including values still at their defaults, so the file is
    /// self-describing and the output is stable for a given `Settings`.
    /// Serialisation cannot fail for a well-formed [`SettingsFile`]; the
    /// error branch writes a comment line instead of panicking, which the
    /// reader then reports as a parse error (the `scene::serialize`
    /// pattern).
    #[must_use]
    pub fn to_ron(&self) -> String {
        let file = SettingsFile {
            version: SETTINGS_VERSION,
            mouse_sensitivity: self.mouse_sensitivity,
            invert_y: self.invert_y,
            move_speed: self.move_speed,
            sprint_multiplier: self.sprint_multiplier,
            fov: self.fov,
            overlay: self.overlay,
            grid: self.grid,
            values: self
                .registry
                .all_rows()
                .into_iter()
                .map(|row| (row.key.to_string(), row.value))
                .collect(),
        };
        match to_string_pretty(&file, PrettyConfig::default()) {
            Ok(text) => text,
            Err(e) => format!("// settings file could not be written: {e}\n"),
        }
    }

    /// Read settings back from RON text written by [`Settings::to_ron`].
    ///
    /// Starts from [`Settings::default`], applies the file’s scalar fields
    /// and clamps them ([`Settings::clamp`]), then applies each `values`
    /// entry through the registry: an unknown key (a newer build’s row) is
    /// ignored — including the seven removed post keys (`video.bloom`
    /// and friends) an older build wrote — and each group’s setter clamps
    /// or refuses out-of-range values. A field the file omits takes its
    /// default; an unknown
    /// top-level field is ignored.
    ///
    /// # Errors
    ///
    /// Returns a message naming the problem when the text is not valid RON,
    /// when its `version` is newer than [`SETTINGS_VERSION`], or when it
    /// names the unsupported version 0.
    pub fn from_ron(text: &str) -> Result<Settings, String> {
        let file: SettingsFile =
            ron::from_str(text).map_err(|e| format!("settings file is not valid RON: {e}"))?;
        if file.version > SETTINGS_VERSION {
            return Err(format!(
                "settings file version {} is newer than the supported version {SETTINGS_VERSION}",
                file.version
            ));
        }
        if file.version == 0 {
            return Err(format!(
                "settings file version 0 is not supported (expected {SETTINGS_VERSION})"
            ));
        }
        let mut settings = Settings {
            mouse_sensitivity: file.mouse_sensitivity,
            invert_y: file.invert_y,
            move_speed: file.move_speed,
            sprint_multiplier: file.sprint_multiplier,
            fov: file.fov,
            overlay: file.overlay,
            grid: file.grid,
            ..Settings::default()
        };
        settings.clamp();
        for (key, value) in &file.values {
            // Unknown keys from a newer version are tolerated: `set`
            // returns false and the entry is skipped.
            let _ = settings.registry.set(key, *value);
        }
        Ok(settings)
    }

    /// The signed yaw and pitch deltas for a frame of mouse travel.
    ///
    /// Keeping the sign convention here means an application cannot invert one
    /// axis and forget the other.
    #[must_use]
    pub fn look_delta(&self, dx: f32, dy: f32) -> (f32, f32) {
        let y = if self.invert_y { -dy } else { dy };
        (dx * -self.mouse_sensitivity, y * -self.mouse_sensitivity)
    }

    /// The audio page, if the registry has one.
    #[must_use]
    pub fn audio(&self) -> Option<&AudioGroup> {
        self.registry
            .group("audio")
            .and_then(|g| g.as_any().downcast_ref::<AudioGroup>())
    }

    /// The video page, if the registry has one.
    #[must_use]
    pub fn video(&self) -> Option<&VideoGroup> {
        self.registry
            .group("video")
            .and_then(|g| g.as_any().downcast_ref::<VideoGroup>())
    }
}

/// Load [`Settings`] from the RON file at `path` (see [`Settings::from_ron`]
/// for the format and its tolerance rules).
///
/// # Errors
///
/// Returns a message naming `path` when the file cannot be read or does not
/// parse as a settings file.
pub fn load_settings(path: &str) -> Result<Settings, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read settings file {path}: {e}"))?;
    Settings::from_ron(&text).map_err(|e| format!("settings file {path}: {e}"))
}

/// Save [`Settings`] to the RON file at `path`, overwriting any previous
/// file. Parent directories are not created.
///
/// # Errors
///
/// Returns a message naming `path` when the file cannot be written.
pub fn save_settings(path: &str, settings: &Settings) -> Result<(), String> {
    std::fs::write(path, settings.to_ron())
        .map_err(|e| format!("cannot write settings file {path}: {e}"))
}
/// The seam, proved.
///
/// Every previous "seam" in this engine has been a trait nothing dispatches
/// through, so this module's own contract is tested here: a group a game writes
/// must reach the registry, the menu rows and `set` through exactly the path the
/// engine's built-in pages use.
#[cfg(test)]
mod tests {
    use super::*;

    /// A game's own page, written the way a game outside this crate would.
    struct GameplayGroup {
        difficulty: usize,
        hud_scale: f32,
    }

    impl SettingsGroup for GameplayGroup {
        fn id(&self) -> &'static str {
            "gameplay"
        }
        fn title(&self) -> &'static str {
            "Gameplay"
        }
        fn rows(&self) -> Vec<SettingRow> {
            vec![
                SettingRow {
                    key: "gameplay.difficulty",
                    label: "Difficulty",
                    control: Control::Choice {
                        options: &["easy", "normal", "hard"],
                    },
                    value: SettingValue::Choice(self.difficulty),
                },
                SettingRow {
                    key: "gameplay.hud_scale",
                    label: "HUD scale",
                    control: Control::Slider {
                        min: 0.5,
                        max: 2.0,
                        step: 0.1,
                    },
                    value: SettingValue::Float(self.hud_scale),
                },
            ]
        }
        fn set(&mut self, key: &str, value: SettingValue) -> bool {
            match (key, value) {
                ("gameplay.difficulty", SettingValue::Choice(i)) if i < 3 => {
                    self.difficulty = i;
                    true
                }
                ("gameplay.hud_scale", SettingValue::Float(v)) if v.is_finite() => {
                    self.hud_scale = v.clamp(0.5, 2.0);
                    true
                }
                _ => false,
            }
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn a_game_group_reaches_the_registry_through_the_same_path() {
        let mut s = Settings::default();
        let builtin = s.registry.groups().len();
        assert_eq!(builtin, 2, "the engine ships audio and video");

        s.registry.add(Box::new(GameplayGroup {
            difficulty: 1,
            hud_scale: 1.0,
        }));
        assert_eq!(s.registry.groups().len(), 3, "the game's page was added");
        assert_eq!(
            s.registry.group("gameplay").map(|g| g.title()),
            Some("Gameplay")
        );

        // The menu sees the game's rows alongside the engine's.
        let keys: Vec<&str> = s.registry.all_rows().iter().map(|r| r.key).collect();
        assert!(keys.contains(&"gameplay.difficulty"));
        assert!(keys.contains(&"audio.volume"));
        assert!(keys.contains(&"video.shadows"));

        // And a change routes to the game's group, not the engine's.
        assert!(
            s.registry
                .set("gameplay.difficulty", SettingValue::Choice(2))
        );
        assert_eq!(
            s.registry.get("gameplay.difficulty"),
            Some(SettingValue::Choice(2))
        );
    }

    #[test]
    fn an_unknown_key_is_rejected_rather_than_applied_silently() {
        let mut s = Settings::default();
        assert!(!s.registry.set("nonsense", SettingValue::Bool(true)));
        // A wrong value shape for a known key is rejected too.
        assert!(!s.registry.set("audio.volume", SettingValue::Bool(true)));
        assert!(!s.registry.set("video.msaa", SettingValue::Float(4.0)));
    }

    #[test]
    fn a_second_group_with_the_same_id_replaces_the_first() {
        let mut s = Settings::default();
        s.registry.add(Box::new(GameplayGroup {
            difficulty: 0,
            hud_scale: 1.0,
        }));
        s.registry.add(Box::new(GameplayGroup {
            difficulty: 2,
            hud_scale: 1.5,
        }));
        assert_eq!(s.registry.groups().len(), 3, "no duplicate page");
        assert_eq!(
            s.registry.get("gameplay.difficulty"),
            Some(SettingValue::Choice(2)),
            "the later page won"
        );
    }

    #[test]
    fn the_audio_page_clamps_and_downcasts() {
        let mut s = Settings::default();
        let audio = s.audio().expect("the builtin audio page");
        assert_eq!(audio.volume, DEFAULT_VOLUME);

        s.registry.set("audio.volume", SettingValue::Float(9.0));
        assert_eq!(s.audio().unwrap().volume, 1.0, "clamped to the maximum");
        s.registry.set("audio.volume", SettingValue::Float(-3.0));
        assert_eq!(s.audio().unwrap().volume, 0.0, "clamped to the minimum");
        s.registry.set("audio.output", SettingValue::Choice(99));
        assert_eq!(
            s.audio().unwrap().output,
            0,
            "an out-of-range choice is refused"
        );
    }

    #[test]
    fn the_video_page_maps_choices_onto_real_values() {
        let mut s = Settings::default();
        assert_eq!(s.video().unwrap().msaa, 4);
        s.registry.set("video.msaa", SettingValue::Choice(3));
        assert_eq!(
            s.video().unwrap().msaa,
            8,
            "choice 3 is the 8x sample count"
        );
        s.registry.set("video.width", SettingValue::Float(1920.0));
        s.registry.set("video.height", SettingValue::Float(1080.0));
        let v = s.video().unwrap();
        assert_eq!((v.width, v.height), (1920, 1080));
        // A negative or zero size is refused rather than clamped into a window
        // nobody can see.
        assert!(!s.registry.set("video.width", SettingValue::Float(0.0)));
    }

    /// The Video page shows only rows that do something, in order:
    /// fullscreen, vertical sync, MSAA (startup-only) and shadows (live).
    /// The seven inert post rows are gone.
    #[test]
    fn video_page_rows_are_only_live_settings() {
        let video = VideoGroup::default();
        let rows = video.rows();
        let keys: Vec<&str> = rows.iter().map(|r| r.key).collect();
        assert_eq!(
            keys,
            [
                "video.fullscreen",
                "video.vsync",
                "video.msaa",
                "video.shadows"
            ]
        );
        let labels: Vec<&str> = rows.iter().map(|r| r.label).collect();
        assert_eq!(
            labels,
            [
                "Fullscreen",
                "Vertical sync",
                "Anti-aliasing (MSAA)",
                "Shadows"
            ]
        );
        assert!(matches!(rows[0].control, Control::Toggle));
        assert!(matches!(rows[1].control, Control::Toggle));
        match &rows[2].control {
            Control::Choice { options } => {
                assert_eq!(*options, ["off", "2x", "4x", "8x"]);
            }
            other => panic!("msaa row is not a choice: {other:?}"),
        }
        assert!(matches!(rows[3].control, Control::Toggle));
        assert_eq!(rows[0].value, SettingValue::Bool(false));
        assert_eq!(rows[1].value, SettingValue::Bool(true));
        assert_eq!(rows[2].value, SettingValue::Choice(2), "the 4x default");
        assert_eq!(rows[3].value, SettingValue::Bool(true));
    }

    /// A settings file written by an older build carrying the seven
    /// removed post keys loads cleanly, drops them (unknown keys are
    /// ignored), refuses them through `set`, and no longer writes them.
    #[test]
    fn removed_post_keys_are_ignored_on_load_and_refused_by_set() {
        let legacy: &[(&str, SettingValue)] = &[
            ("video.reflections", SettingValue::Bool(true)),
            ("video.ssao", SettingValue::Bool(true)),
            ("video.fxaa", SettingValue::Bool(false)),
            ("video.dof", SettingValue::Bool(true)),
            ("video.bloom", SettingValue::Float(1.0)),
            ("video.exposure", SettingValue::Float(1.5)),
            ("video.vignette", SettingValue::Float(0.5)),
        ];
        let values: Vec<String> = legacy
            .iter()
            .map(|(key, value)| match value {
                SettingValue::Bool(b) => format!("(\"{key}\", Bool({b}))"),
                SettingValue::Float(f) => format!("(\"{key}\", Float({f}))"),
                SettingValue::Choice(i) => format!("(\"{key}\", Choice({i}))"),
            })
            .collect();
        let text = format!(
            "(version: {SETTINGS_VERSION}, values: [{}])",
            values.join(", ")
        );
        let mut settings = Settings::from_ron(&text).expect("a legacy file loads");
        for (key, value) in legacy {
            assert_eq!(settings.registry.get(key), None, "{key} must not survive");
            assert!(
                !settings.registry.set(key, *value),
                "{key} must be refused by set"
            );
            assert!(
                !settings.to_ron().contains(key),
                "{key} must not be written back"
            );
        }
        // The live rows are untouched by the legacy entries.
        assert_eq!(
            settings.registry.get("video.shadows"),
            Some(SettingValue::Bool(true))
        );
        assert_eq!(settings.video().expect("video page").msaa, 4);
    }

    #[test]
    fn look_delta_inverts_only_the_axis_it_is_told_to() {
        let s = Settings::default();
        let (y, p) = s.look_delta(10.0, 10.0);
        assert!(y < 0.0 && p < 0.0, "both axes negate by default");

        let inv = Settings {
            invert_y: true,
            ..Settings::default()
        };
        let (y2, p2) = inv.look_delta(10.0, 10.0);
        assert!(y2 < 0.0, "yaw is unaffected by invert_y");
        assert!(p2 > 0.0, "pitch flips");
    }

    #[test]
    fn clamp_rescues_a_settings_file_written_by_hand() {
        let mut s = Settings {
            mouse_sensitivity: f32::NAN,
            invert_y: false,
            move_speed: -1.0,
            sprint_multiplier: 99.0,
            fov: 0.0,
            overlay: true,
            grid: false,
            registry: SettingsRegistry::with_builtin(),
        };
        s.clamp();
        assert!(s.sensitivity_is_usable());
        assert_eq!(s.mouse_sensitivity, DEFAULT_SENSITIVITY, "NaN falls back");
        assert_eq!(s.move_speed, 50.0);
        assert_eq!(s.sprint_multiplier, 6.0);
        assert_eq!(s.fov, 30.0);
        assert!(s.is_valid());
    }
}
