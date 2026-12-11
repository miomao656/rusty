//! Jobs: a work scheduler over a rayon pool, with frame-scoped scopes.
//!
//! Systems declare how much work they are; the scheduler batches small work
//! onto the pool and runs large work inline, so a frame never pays for a thread
//! hand-off it cannot amortise.

use rayon::prelude::*;
use std::sync::{Arc, Mutex};

/// A unit of parallel work.
pub trait Job: Send + Sync {
    fn run(&self);
    /// Estimated cost in nanoseconds, used to decide inline vs pooled.
    fn cost_hint(&self) -> u64 {
        8_000
    }
    /// Names for the profiler.
    fn name(&self) -> &'static str {
        "job"
    }
}

impl<F: Fn() + Send + Sync> Job for F {
    fn run(&self) {
        self()
    }
}

/// A named job closure.
pub struct NamedJob<F: Fn() + Send + Sync> {
    pub name: &'static str,
    pub cost: u64,
    pub f: F,
}

impl<F: Fn() + Send + Sync> Job for NamedJob<F> {
    fn run(&self) {
        (self.f)()
    }
    fn cost_hint(&self) -> u64 {
        self.cost
    }
    fn name(&self) -> &'static str {
        self.name
    }
}

/// The scheduler. Holds the rayon pool and a per-frame timing record.
pub struct Scheduler {
    pool: rayon::ThreadPool,
    /// Worker threads the pool was built with (resolved at construction, so
    /// `threads()` reports the real count instead of a constant).
    threads: usize,
    /// Nanoseconds spent in the pool last frame.
    pub pooled_ns: u64,
    /// Nanoseconds spent inline last frame.
    pub inline_ns: u64,
    /// Jobs run last frame.
    pub jobs_run: u64,
    /// Cost hint above which a job runs inline instead of being pooled.
    pub inline_threshold_ns: u64,
}

impl Scheduler {
    /// Build a pool with `threads` workers; 0 means "let rayon decide".
    pub fn new(threads: usize) -> Scheduler {
        let builder = if threads == 0 {
            rayon::ThreadPoolBuilder::new()
        } else {
            rayon::ThreadPoolBuilder::new().num_threads(threads)
        };
        let pool = builder.build().expect("rayon pool");
        // Resolved inside the pool: `current_num_threads` reports the active
        // pool's worker count there, which is the number callers want.
        let threads = pool.install(rayon::current_num_threads);
        Scheduler {
            pool,
            threads,
            pooled_ns: 0,
            inline_ns: 0,
            jobs_run: 0,
            inline_threshold_ns: 64_000,
        }
    }

    /// Run every job, pooling the cheap ones and running the expensive ones
    /// inline so the pool is not saturated by a single long task.
    pub fn run(&mut self, jobs: Vec<&dyn Job>) {
        self.pooled_ns = 0;
        self.inline_ns = 0;
        self.jobs_run = 0;

        let mut pooled: Vec<&dyn Job> = Vec::with_capacity(jobs.len());
        for job in jobs.iter() {
            if job.cost_hint() >= self.inline_threshold_ns {
                let start = std::time::Instant::now();
                job.run();
                self.inline_ns += start.elapsed().as_nanos() as u64;
                self.jobs_run += 1;
            } else {
                pooled.push(*job);
            }
        }

        if !pooled.is_empty() {
            let start = std::time::Instant::now();
            pooled.par_iter().for_each(|job| job.run());
            self.pooled_ns += start.elapsed().as_nanos() as u64;
            self.jobs_run += pooled.len() as u64;
        }
    }

    /// Run one job on the pool and wait for it.
    pub fn spawn(&self, job: &dyn Job) {
        self.pool.install(|| job.run());
    }

    /// Map a slice in parallel.
    pub fn par_for_each<T: Send + Sync, F>(&self, items: &mut [T], f: F)
    where
        F: Fn(&mut T) + Sync,
    {
        // The wrapper captures `f` by reference, which is `Send` because `F` is
        // `Sync`; passing `f` by value would require `F: Send` as well.
        #[allow(clippy::redundant_closure)]
        let visit = |i: &mut T| f(i);
        self.pool.install(|| items.par_iter_mut().for_each(visit));
    }

    /// Number of worker threads.
    pub fn threads(&self) -> usize {
        self.threads
    }
}

/// A shared, lock-protected log the console panel reads from.
#[derive(Clone, Default)]
pub struct Log {
    entries: Arc<Mutex<Vec<LogEntry>>>,
    capacity: usize,
}

/// One log line.
#[derive(Clone, Debug, PartialEq)]
pub struct LogEntry {
    pub level: LogLevel,
    pub message: String,
    pub time: f32,
}

/// Severity of a log entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LogLevel {
    Trace,
    Info,
    Warn,
    Error,
}

impl LogLevel {
    pub fn label(self) -> &'static str {
        match self {
            LogLevel::Trace => "TRACE",
            LogLevel::Info => "INFO",
            LogLevel::Warn => "WARN",
            LogLevel::Error => "ERROR",
        }
    }
}

impl Log {
    pub fn new(capacity: usize) -> Log {
        Log {
            entries: Arc::new(Mutex::new(Vec::with_capacity(capacity.min(1024)))),
            capacity,
        }
    }

    pub fn push(&self, level: LogLevel, message: impl Into<String>, time: f32) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.push(LogEntry {
            level,
            message: message.into(),
            time,
        });
        if entries.len() > self.capacity {
            let excess = entries.len() - self.capacity;
            entries.drain(0..excess);
        }
    }

    pub fn info(&self, message: impl Into<String>, time: f32) {
        self.push(LogLevel::Info, message, time);
    }
    pub fn warn(&self, message: impl Into<String>, time: f32) {
        self.push(LogLevel::Warn, message, time);
    }
    pub fn error(&self, message: impl Into<String>, time: f32) {
        self.push(LogLevel::Error, message, time);
    }

    /// Snapshot of the current entries.
    pub fn snapshot(&self) -> Vec<LogEntry> {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn runs_every_job() {
        let mut s = Scheduler::new(2);
        let count = Arc::new(AtomicUsize::new(0));
        let owned: Vec<NamedJob<Box<dyn Fn() + Send + Sync>>> = (0..16)
            .map(|_| {
                let c = count.clone();
                NamedJob {
                    name: "inc",
                    cost: 1_000,
                    f: Box::new(move || {
                        c.fetch_add(1, Ordering::SeqCst);
                    }) as Box<dyn Fn() + Send + Sync>,
                }
            })
            .collect();
        let refs: Vec<&dyn Job> = owned.iter().map(|j| j as &dyn Job).collect();
        s.run(refs);
        assert_eq!(count.load(Ordering::SeqCst), 16);
        assert_eq!(s.jobs_run, 16);
    }

    #[test]
    fn expensive_jobs_run_inline() {
        let mut s = Scheduler::new(2);
        s.inline_threshold_ns = 1_000;
        let job = NamedJob {
            name: "big",
            cost: 10_000_000,
            f: || std::thread::sleep(std::time::Duration::from_millis(2)),
        };
        s.run(vec![&job]);
        assert!(s.inline_ns > 0, "expected inline timing");
        assert_eq!(s.pooled_ns, 0);
    }

    #[test]
    fn par_for_each_visits_every_item() {
        let s = Scheduler::new(4);
        let mut v: Vec<u32> = (0..1000).collect::<Vec<_>>();
        s.par_for_each(&mut v, |x| *x *= 2);
        assert_eq!(v[0], 0);
        assert_eq!(v[999], 1998);
    }

    #[test]
    fn log_caps_and_orders() {
        let log = Log::new(4);
        for i in 0..10 {
            log.info(format!("line {i}"), i as f32);
        }
        assert_eq!(log.len(), 4);
        let snap = log.snapshot();
        assert_eq!(snap[0].message, "line 6");
        assert_eq!(snap[3].message, "line 9");
        log.clear();
        assert!(log.is_empty());
    }

    #[test]
    fn log_levels_order() {
        assert!(LogLevel::Error > LogLevel::Warn);
        assert!(LogLevel::Warn > LogLevel::Info);
        assert!(LogLevel::Info > LogLevel::Trace);
        assert_eq!(LogLevel::Error.label(), "ERROR");
    }
}
