//! Filesystem hot reloading: watch a directory and report what changed.
//!
//! A [`HotReloader`] owns one `notify` watcher and a channel of raw events.
//! [`HotReloader::poll`] drains that channel, folds several events about the
//! same path into one change, and hands back the result — so the engine can
//! ask "what changed since last frame?" once per frame instead of reacting on
//! a callback thread.
//!
//! FSEvents on macOS tags *every* change to a file with the creation flag, so
//! the backend's kind alone cannot tell a new file from a changed one. The
//! reloader therefore remembers which paths it has already seen: the first
//! change to an unseen path is a [`HotChangeKind::Created`], every later change
//! to a seen path is a [`HotChangeKind::Modified`], and a removal is a
//! [`HotChangeKind::Removed`] that forgets the path.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};

/// What happened to a watched path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotChangeKind {
    /// The path appeared.
    Created,
    /// The path's contents or metadata changed.
    Modified,
    /// The path disappeared.
    Removed,
}

/// One path and what happened to it.
#[derive(Clone, Debug, PartialEq)]
pub struct HotChange {
    /// The changed path, as reported by the watcher.
    pub path: String,
    /// What happened.
    pub kind: HotChangeKind,
}

/// A directory watch plus the changes waiting to be polled.
pub struct HotReloader {
    /// The live watcher, or `None` when nothing is watched.
    watcher: Option<RecommendedWatcher>,
    /// Raw events from the watcher's thread.
    rx: Option<mpsc::Receiver<notify::Result<Event>>>,
    /// The path currently watched, for `unwatch` and diagnostics.
    watched: Option<PathBuf>,
    /// Paths the watcher has already reported a change for.
    seen: HashSet<PathBuf>,
    /// Changes folded per path since the last poll, true when the path went away.
    pending: HashMap<PathBuf, bool>,
    /// Whether each pending path was unseen when its first event arrived.
    fresh: HashMap<PathBuf, bool>,
}

impl Default for HotReloader {
    fn default() -> Self {
        HotReloader::new()
    }
}

impl HotReloader {
    /// A reloader that watches nothing.
    pub fn new() -> HotReloader {
        HotReloader {
            watcher: None,
            rx: None,
            watched: None,
            seen: HashSet::new(),
            pending: HashMap::new(),
            fresh: HashMap::new(),
        }
    }

    /// Begin watching `path` and everything under it, replacing any current watch.
    ///
    /// Files already on disk are recorded as seen, so the first change to one of
    /// them is a modification rather than a creation.
    ///
    /// # Errors
    ///
    /// Returns a message naming the problem when the watcher cannot start or
    /// the path cannot be watched.
    pub fn watch(&mut self, path: &str) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        let mut watcher = notify::recommended_watcher(tx)
            .map_err(|e| format!("could not start the file watcher: {e}"))?;
        watcher
            .watch(Path::new(path), RecursiveMode::Recursive)
            .map_err(|e| format!("could not watch {path}: {e}"))?;
        self.watcher = Some(watcher);
        self.rx = Some(rx);
        self.watched = Some(PathBuf::from(path));
        self.seen.clear();
        self.pending.clear();
        self.fresh.clear();
        seed_seen(Path::new(path), &mut self.seen);
        Ok(())
    }

    /// The path currently watched, if any.
    pub fn watched(&self) -> Option<&Path> {
        self.watched.as_deref()
    }

    /// Stop watching and drop every change gathered so far.
    pub fn unwatch(&mut self) {
        self.watcher = None;
        self.rx = None;
        self.watched = None;
        self.seen.clear();
        self.pending.clear();
        self.fresh.clear();
    }

    /// Drain the watcher and return one change per path touched since the
    /// last poll, ordered by path.
    ///
    /// Several events about the same path collapse into one: a removal wins
    /// over everything, and otherwise the change is a creation when the path
    /// was unseen at the start of this burst and a modification when it was not.
    pub fn poll(&mut self) -> Vec<HotChange> {
        let Some(rx) = self.rx.as_ref() else {
            return Vec::new();
        };
        while let Ok(event) = rx.try_recv() {
            match event {
                Ok(event) => {
                    for path in event.paths {
                        self.fresh
                            .entry(path.clone())
                            .or_insert_with(|| !self.seen.contains(&path));
                        fold(&mut self.pending, path, event.kind);
                    }
                }
                // A watcher error is not a change; drop it and keep watching.
                Err(_) => continue,
            }
        }
        let mut changes: Vec<HotChange> = self
            .pending
            .drain()
            .map(|(path, removed)| {
                let fresh = self.fresh.remove(&path).unwrap_or(false);
                let kind = if removed {
                    HotChangeKind::Removed
                } else if fresh {
                    HotChangeKind::Created
                } else {
                    HotChangeKind::Modified
                };
                if removed {
                    self.seen.remove(&path);
                } else {
                    self.seen.insert(path.clone());
                }
                HotChange {
                    path: path.to_string_lossy().into_owned(),
                    kind,
                }
            })
            .collect();
        changes.sort_by(|a, b| a.path.cmp(&b.path));
        changes
    }
}

/// Fold one event into the pending change for `path`: a removal outranks every
/// other kind, and any other event marks the path as changed.
fn fold(pending: &mut HashMap<PathBuf, bool>, path: PathBuf, kind: EventKind) {
    match change_kind(&kind) {
        Some(HotChangeKind::Removed) => {
            pending.insert(path, true);
        }
        Some(_) => {
            pending.entry(path).or_insert(false);
        }
        None => {}
    }
}

/// Record every path already on disk under `root`, so their first change is a
/// modification rather than a creation. A directory that cannot be read is
/// skipped.
fn seed_seen(root: &Path, seen: &mut HashSet<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        seen.insert(path.clone());
        if entry.path().is_dir() {
            seed_seen(&path, seen);
        }
    }
}

/// Map a `notify` event kind onto whether it removes the path. Anything else
/// that speaks about a file's life cycle counts as a change.
fn change_kind(kind: &EventKind) -> Option<HotChangeKind> {
    match kind {
        EventKind::Remove(_) => Some(HotChangeKind::Removed),
        EventKind::Create(_) | EventKind::Modify(_) | EventKind::Other | EventKind::Any => {
            Some(HotChangeKind::Modified)
        }
        EventKind::Access(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unique temp directory for one test.
    fn temp_dir(tag: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!("engine_hot_reload_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("temp dir created");
        path
    }

    /// Poll until `want` shows up for `path`, or fail after two seconds.
    fn poll_for(reloader: &mut HotReloader, path: &Path, want: HotChangeKind) -> HotChange {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            for change in reloader.poll() {
                if change.path == path.to_string_lossy() && change.kind == want {
                    return change;
                }
            }
            assert!(
                std::time::Instant::now() < deadline,
                "no {want:?} event for {}",
                path.display()
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// Created, then Modified, then Removed, each reported by its own kind.
    #[test]
    fn reports_create_modify_remove() {
        let dir = temp_dir("kinds");
        let mut reloader = HotReloader::new();
        reloader
            .watch(dir.to_str().unwrap())
            .expect("watch started");

        let file = dir.join("asset.txt");
        std::fs::write(&file, b"first").expect("file written");
        let created = poll_for(&mut reloader, &file, HotChangeKind::Created);
        assert_eq!(created.path, file.to_string_lossy());

        std::fs::write(&file, b"second and longer").expect("file rewritten");
        let modified = poll_for(&mut reloader, &file, HotChangeKind::Modified);
        assert_eq!(modified.path, file.to_string_lossy());

        std::fs::remove_file(&file).expect("file removed");
        let removed = poll_for(&mut reloader, &file, HotChangeKind::Removed);
        assert_eq!(removed.path, file.to_string_lossy());

        reloader.unwatch();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Unwatching stops the reports, and polling an unwatched reloader is empty.
    #[test]
    fn unwatch_stops_the_reports() {
        let dir = temp_dir("unwatch");
        let mut reloader = HotReloader::new();
        assert!(reloader.poll().is_empty());
        reloader
            .watch(dir.to_str().unwrap())
            .expect("watch started");
        assert_eq!(reloader.watched(), Some(dir.as_path()));
        reloader.unwatch();
        assert_eq!(reloader.watched(), None);
        std::fs::write(dir.join("late.txt"), b"x").expect("file written");
        assert!(reloader.poll().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Watching a path that does not exist is an error naming the path.
    #[test]
    fn watching_a_missing_path_fails() {
        let mut reloader = HotReloader::new();
        let missing = std::env::temp_dir().join("engine_hot_reload_missing_dir");
        let _ = std::fs::remove_dir_all(&missing);
        let err = reloader.watch(missing.to_str().unwrap()).unwrap_err();
        assert!(err.contains("could not watch"), "{err}");
    }
}
