//! The profiler panel's data model.
//!
//! The profiler keeps a bounded timeline of the last [`ProfilerHistory::cap`]
//! frames. Each frame records its CPU and GPU scope samples and its frame time.
//! The panel draws the timeline as stacked bars, a table of average and peak per
//! scope name, and a frame-time graph with a 16 ms budget line. The history and
//! its aggregates are pure data so they can be tested without a GPU.

/// One scope sample: a name and its cost in milliseconds.
#[derive(Clone, Debug, PartialEq)]
pub struct Scope {
    /// The scope's name.
    pub name: String,
    /// The cost in milliseconds.
    pub ms: f32,
    /// True when the sample came from the GPU timeline.
    pub gpu: bool,
}

/// One frame's worth of profiler data.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameRecord {
    /// The frame number.
    pub frame: u64,
    /// CPU scope samples recorded this frame.
    pub cpu: Vec<Scope>,
    /// GPU scope samples recorded this frame.
    pub gpu: Vec<Scope>,
    /// The whole frame's time in milliseconds.
    pub frame_ms: f32,
}

impl FrameRecord {
    /// A record with no samples.
    #[must_use]
    pub const fn new(frame: u64, frame_ms: f32) -> Self {
        Self {
            frame,
            cpu: Vec::new(),
            gpu: Vec::new(),
            frame_ms,
        }
    }

    /// Every sample in the record, CPU then GPU.
    pub fn samples(&self) -> impl Iterator<Item = &Scope> {
        self.cpu.iter().chain(self.gpu.iter())
    }
}

/// The average and peak of one scope name across the history.
#[derive(Clone, Debug, PartialEq)]
pub struct ScopeStat {
    /// The scope's name.
    pub name: String,
    /// Mean milliseconds across every sample.
    pub average_ms: f32,
    /// Slowest single sample, in milliseconds.
    pub peak_ms: f32,
    /// How many samples were recorded.
    pub count: usize,
    /// True when the samples came from the GPU timeline.
    pub gpu: bool,
}

/// A bounded timeline of profiler frames.
#[derive(Clone, Debug)]
pub struct ProfilerHistory {
    /// The frames kept, oldest first.
    pub frames: Vec<FrameRecord>,
    /// The maximum number of frames kept.
    pub cap: usize,
}

impl ProfilerHistory {
    /// A new history holding at most `cap` frames.
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            frames: Vec::new(),
            cap: cap.max(1),
        }
    }

    /// Append a frame, dropping the oldest when the cap is exceeded.
    pub fn push(&mut self, frame: FrameRecord) {
        self.frames.push(frame);
        if self.frames.len() > self.cap {
            let excess = self.frames.len() - self.cap;
            self.frames.drain(0..excess);
        }
    }

    /// Number of frames held.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.frames.len()
    }

    /// True when no frame has been recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// The average and peak of every scope name, sorted by average descending.
    ///
    /// CPU and GPU samples of the same name are reported separately.
    #[must_use]
    pub fn stats(&self) -> Vec<ScopeStat> {
        let mut names: Vec<(String, bool)> = Vec::new();
        for frame in &self.frames {
            for sample in frame.samples() {
                if !names
                    .iter()
                    .any(|(n, g)| *n == sample.name && *g == sample.gpu)
                {
                    names.push((sample.name.clone(), sample.gpu));
                }
            }
        }
        let mut stats: Vec<ScopeStat> = names
            .into_iter()
            .map(|(name, gpu)| {
                let mut total = 0.0f32;
                let mut peak = 0.0f32;
                let mut count = 0usize;
                for frame in &self.frames {
                    for sample in frame.samples() {
                        if sample.name == name && sample.gpu == gpu {
                            total += sample.ms;
                            peak = peak.max(sample.ms);
                            count += 1;
                        }
                    }
                }
                ScopeStat {
                    name,
                    average_ms: if count == 0 {
                        0.0
                    } else {
                        total / count as f32
                    },
                    peak_ms: peak,
                    count,
                    gpu,
                }
            })
            .collect();
        stats.sort_by(|a, b| {
            b.average_ms
                .partial_cmp(&a.average_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        stats
    }

    /// The frame times of the last `frames` frames, oldest first.
    #[must_use]
    pub fn frame_times(&self, frames: usize) -> Vec<f32> {
        let start = self.frames.len().saturating_sub(frames);
        self.frames[start..].iter().map(|f| f.frame_ms).collect()
    }

    /// The peak frame time across the whole history, in milliseconds.
    pub fn peak_frame_ms(&self) -> f32 {
        self.frames
            .iter()
            .map(|f| f.frame_ms)
            .fold(0.0f32, f32::max)
    }
}

/// The frame-budget line drawn on the frame-time graph, in milliseconds.
pub const FRAME_BUDGET_MS: f32 = 16.0;
