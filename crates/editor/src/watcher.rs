//! A filesystem watcher the content browser uses to refresh when assets change.
//!
//! The browser watches a content root; whenever a file is created, changed or
//! removed underneath it, [`ContentWatcher::poll`] reports the change so the
//! browser can re-read the asset server and rebuild its listing. The watcher is
//! optional: with no root set, [`ContentWatcher::poll`] reports nothing.

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::sync::mpsc;
use std::time::Instant;

/// A watcher over one content root.
pub struct ContentWatcher {
    root: Option<std::path::PathBuf>,
    watcher: Option<RecommendedWatcher>,
    receiver: Option<mpsc::Receiver<notify::Result<Event>>>,
    /// The last time a change was reported, for debouncing.
    last_change: Option<Instant>,
    /// True when a change arrived since the last settled report.
    pending: bool,
}

impl ContentWatcher {
    /// A watcher that is not watching anything yet.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            root: None,
            watcher: None,
            receiver: None,
            last_change: None,
            pending: false,
        }
    }

    /// Start watching `root`, replacing any previous watch.
    ///
    /// # Errors
    ///
    /// Returns a message naming the problem when the root cannot be watched.
    pub fn watch(&mut self, root: &str) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        let mut watcher = notify::recommended_watcher(move |res| {
            let _ = tx.send(res);
        })
        .map_err(|e| format!("could not start the content watcher: {e}"))?;
        let path = std::path::PathBuf::from(root);
        watcher
            .watch(&path, RecursiveMode::Recursive)
            .map_err(|e| format!("could not watch {root}: {e}"))?;
        self.root = Some(path);
        self.watcher = Some(watcher);
        self.receiver = Some(rx);
        Ok(())
    }

    /// Stop watching.
    pub fn unwatch(&mut self) {
        self.watcher = None;
        self.receiver = None;
        self.root = None;
    }

    /// The root being watched, if any.
    #[must_use]
    pub fn root(&self) -> Option<&std::path::Path> {
        self.root.as_deref()
    }

    /// Drain pending file-system events, returning true when anything changed.
    ///
    /// Create, remove and rename events count as changes; access-only events
    /// and errors do not — an error means the watch itself misbehaved, not
    /// that content moved, and counting it made a broken watcher spam the
    /// console as though the assets kept changing.
    pub fn poll(&mut self) -> bool {
        let Some(rx) = self.receiver.as_ref() else {
            return false;
        };
        let mut changed = false;
        while let Ok(event) = rx.try_recv() {
            match event {
                Ok(event) if is_change(&event.kind) => {
                    changed = true;
                    self.pending = true;
                    self.last_change = Some(Instant::now());
                }
                Ok(_) => {}
                Err(_) => {}
            }
        }
        changed
    }

    /// Drain events and report once the file system has been quiet for
    /// `quiet_secs`. Returns true on the frame where the quiet period elapsed
    /// after the most recent change — the moment a browser should rebuild.
    /// One save can emit a burst of events; this reports the burst once.
    pub fn poll_settled(&mut self, quiet_secs: f32) -> bool {
        self.poll();
        if !self.pending {
            return false;
        }
        let quiet = self
            .last_change
            .is_some_and(|t| t.elapsed().as_secs_f32() >= quiet_secs);
        if quiet {
            self.pending = false;
        }
        quiet
    }

    /// Seconds since the last reported change, or `None` when nothing has
    /// changed yet.
    #[must_use]
    pub fn since_last_change(&self) -> Option<f32> {
        self.last_change.map(|t| t.elapsed().as_secs_f32())
    }
}

impl Default for ContentWatcher {
    fn default() -> Self {
        Self::new()
    }
}

/// True when an event kind represents a content change.
const fn is_change(kind: &EventKind) -> bool {
    matches!(
        kind,
        EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_)
    )
}
