//! The console panel's data model.
//!
//! The console reads [`rusty::jobs::Log`] every frame and shows the last
//! [`VIEW_LIMIT`] entries, colour-coded by level, with a minimum-level filter,
//! a search box and an autoscroll toggle. The filtering is a pure function so
//! it can be tested without a window.

use rusty::jobs::{Log, LogEntry, LogLevel};

/// How many log entries the console keeps on screen.
pub const VIEW_LIMIT: usize = 50;

/// The console's view state: which entries are visible.
#[derive(Clone, Debug)]
pub struct ConsoleView {
    /// The entries to draw, oldest first.
    pub entries: Vec<LogEntry>,
    /// True when the view should autoscroll to the bottom.
    pub autoscroll: bool,
}

/// Build the console view from a log: the last [`VIEW_LIMIT`] entries, filtered
/// by a minimum level and a search substring.
///
/// `min_level` of `None` shows every level; `Some(level)` shows `level` and
/// above. `search` is a case-insensitive substring match on the message; empty
/// matches everything.
#[must_use]
pub fn console_view(
    log: &Log,
    min_level: Option<LogLevel>,
    search: &str,
    autoscroll: bool,
) -> ConsoleView {
    let snapshot = log.snapshot();
    let start = snapshot.len().saturating_sub(VIEW_LIMIT);
    let window = &snapshot[start..];
    let needle = search.to_lowercase();
    let entries = window
        .iter()
        .filter(|e| match min_level {
            None => true,
            Some(level) => e.level >= level,
        })
        .filter(|e| needle.is_empty() || e.message.to_lowercase().contains(&needle))
        .cloned()
        .collect();
    ConsoleView {
        entries,
        autoscroll,
    }
}

/// The colour a log level is drawn in.
#[must_use]
pub const fn level_color(level: LogLevel) -> [f32; 4] {
    match level {
        LogLevel::Trace => [0.6, 0.6, 0.6, 1.0],
        LogLevel::Info => [0.85, 0.85, 0.85, 1.0],
        LogLevel::Warn => [1.0, 0.85, 0.3, 1.0],
        LogLevel::Error => [1.0, 0.4, 0.35, 1.0],
    }
}
