//! CPU scope timers and GPU timestamp queries.
//!
//! [`Profiler`] collects per-scope millisecond samples keyed by name, so the
//! editor's stats panel can show an average and a peak per scope. [`ProfileScope`]
//! is the RAII form: it starts on construction and records on drop, which means
//! an early `return` still closes the scope.
//!
//! GPU timings arrive through [`GpuTimer`] query sets; the renderer writes the
//! resolved milliseconds in with [`Profiler::gpu_scope`], which keeps the CPU
//! and GPU halves of the panel on the same sample type.

/// One GPU timestamp query slot.
///
/// The query set holds one timestamp per scope the renderer times; `index`
/// picks this timer's slot inside it. `pending` is true between the resolve and
/// the read-back, when the milliseconds are not yet available.
pub struct GpuTimer {
    pub query: wgpu::QuerySet,
    pub index: u32,
    pub pending: bool,
}

/// One CPU scope measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScopeSample {
    pub name: &'static str,
    pub ms: f32,
    pub frame: u64,
}

/// One GPU scope measurement, in the same shape as a CPU one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuScope {
    pub name: &'static str,
    pub ms: f32,
    pub frame: u64,
}

/// The frame profiler: per-scope samples plus the frame they came from.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Profiler {
    pub scopes: Vec<ScopeSample>,
    pub gpu_scopes: Vec<GpuScope>,
    /// Frame the current samples belong to.
    pub frame: u64,
    /// False discards every sample instead of recording it.
    pub enabled: bool,
}

impl Profiler {
    pub fn new() -> Profiler {
        Profiler {
            scopes: Vec::new(),
            gpu_scopes: Vec::new(),
            frame: 0,
            enabled: true,
        }
    }

    /// Start timing frame `frame`. Samples recorded afterwards carry that frame
    /// number; the history is only cleared by [`Profiler::clear`].
    pub fn begin(&mut self, frame: u64) {
        self.frame = frame;
    }

    /// Record one CPU scope measurement.
    pub fn scope(&mut self, name: &'static str, ms: f32) {
        if !self.enabled {
            return;
        }
        self.scopes.push(ScopeSample {
            name,
            ms,
            frame: self.frame,
        });
    }

    /// Record one GPU scope measurement, in milliseconds resolved from a
    /// timestamp query.
    pub fn gpu_scope(&mut self, name: &'static str, ms: f32) {
        if !self.enabled {
            return;
        }
        self.gpu_scopes.push(GpuScope {
            name,
            ms,
            frame: self.frame,
        });
    }

    /// Finish the frame. The frame counter advances here, so a frame can be
    /// timed without a matching [`Profiler::begin`].
    pub fn end(&mut self) {
        self.frame = self.frame.saturating_add(1);
    }

    /// Every CPU scope sample recorded so far, oldest first.
    pub fn samples(&self) -> &[ScopeSample] {
        &self.scopes
    }

    /// Every GPU scope sample recorded so far, oldest first.
    pub fn gpu_samples(&self) -> &[GpuScope] {
        &self.gpu_scopes
    }

    /// Mean milliseconds for `name` across every frame, or 0 when the scope
    /// has never run.
    pub fn average(&self, name: &str) -> f32 {
        let mut total = 0.0f32;
        let mut count = 0u32;
        for s in &self.scopes {
            if s.name == name {
                total += s.ms;
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            total / count as f32
        }
    }

    /// The slowest single CPU scope sample recorded so far, in milliseconds.
    pub fn peak(&self) -> f32 {
        self.scopes.iter().map(|s| s.ms).fold(0.0f32, f32::max)
    }

    /// Drop every sample, CPU and GPU alike.
    pub fn clear(&mut self) {
        self.scopes.clear();
        self.gpu_scopes.clear();
    }

    /// The last `frames` samples for `name`, oldest first.
    pub fn history(&self, name: &str, frames: usize) -> Vec<f32> {
        let matching: Vec<f32> = self
            .scopes
            .iter()
            .filter(|s| s.name == name)
            .map(|s| s.ms)
            .collect();
        let start = matching.len().saturating_sub(frames);
        matching[start..].to_vec()
    }
}

/// RAII timer that records into a Profiler when dropped.
pub struct ProfileScope<'a> {
    profiler: &'a mut Profiler,
    name: &'static str,
    start: std::time::Instant,
}

impl<'a> ProfileScope<'a> {
    /// Start timing `name`.
    pub fn new(profiler: &'a mut Profiler, name: &'static str) -> ProfileScope<'a> {
        ProfileScope {
            profiler,
            name,
            start: std::time::Instant::now(),
        }
    }
}

impl Drop for ProfileScope<'_> {
    fn drop(&mut self) {
        let ms = self.start.elapsed().as_secs_f32() * 1000.0;
        self.profiler.scope(self.name, ms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scopes_are_recorded_per_frame() {
        let mut p = Profiler::new();
        assert!(p.samples().is_empty());
        assert_eq!(p.frame, 0);

        p.begin(7);
        p.scope("shadow", 1.5);
        p.scope("scene", 2.5);
        p.gpu_scope("post", 0.5);
        p.end();
        assert_eq!(p.frame, 8, "end advances the frame");

        assert_eq!(p.samples().len(), 2);
        assert_eq!(p.samples()[0].name, "shadow");
        assert_eq!(p.samples()[0].frame, 7);
        assert_eq!(p.gpu_samples().len(), 1);
        assert_eq!(p.gpu_samples()[0].name, "post");
        assert_eq!(p.gpu_samples()[0].frame, 7);

        p.begin(8);
        p.scope("shadow", 3.5);
        assert_eq!(p.samples().len(), 3);
        assert_eq!(p.samples()[2].frame, 8);
    }

    #[test]
    fn average_and_peak_are_right() {
        let mut p = Profiler::new();
        assert_eq!(
            p.average("shadow"),
            0.0,
            "an unknown scope averages to zero"
        );
        assert_eq!(p.peak(), 0.0);

        p.scope("shadow", 1.0);
        p.scope("shadow", 3.0);
        p.scope("scene", 10.0);
        assert!((p.average("shadow") - 2.0).abs() < 1e-6);
        assert!((p.average("scene") - 10.0).abs() < 1e-6);
        assert!((p.peak() - 10.0).abs() < 1e-6);
        // GPU samples do not pollute the CPU average.
        p.gpu_scope("shadow", 99.0);
        assert!((p.average("shadow") - 2.0).abs() < 1e-6);
        assert!((p.peak() - 10.0).abs() < 1e-6);
    }

    #[test]
    fn history_returns_the_last_frames() {
        let mut p = Profiler::new();
        for i in 0..10 {
            p.scope("shadow", i as f32);
            p.scope("scene", 0.0);
        }
        let h = p.history("shadow", 3);
        assert_eq!(h, vec![7.0, 8.0, 9.0]);
        // Asking for more than exists returns everything, oldest first.
        assert_eq!(
            p.history("shadow", 100),
            (0..10).map(|i| i as f32).collect::<Vec<f32>>()
        );
        assert_eq!(p.history("shadow", 0), Vec::<f32>::new());
        assert!(p.history("nope", 5).is_empty());
    }

    #[test]
    fn clear_empties_both_halves() {
        let mut p = Profiler::new();
        p.scope("shadow", 1.0);
        p.gpu_scope("post", 2.0);
        assert!(!p.samples().is_empty());
        p.clear();
        assert!(p.samples().is_empty());
        assert!(p.gpu_samples().is_empty());
        assert_eq!(p.peak(), 0.0);
        assert_eq!(p.average("shadow"), 0.0);
    }

    #[test]
    fn disabled_records_nothing() {
        let mut p = Profiler::new();
        p.enabled = false;
        p.scope("shadow", 1.0);
        p.gpu_scope("post", 2.0);
        assert!(p.samples().is_empty());
        assert!(p.gpu_samples().is_empty());
        // The frame counter still moves.
        p.end();
        assert_eq!(p.frame, 1);
    }

    #[test]
    fn profile_scope_records_on_drop() {
        let mut p = Profiler::new();
        {
            let _scope = ProfileScope::new(&mut p, "scene");
            // Spin long enough that the recorded time is not zero.
            let spin = std::time::Instant::now();
            while spin.elapsed().as_micros() < 1000 {}
        }
        assert_eq!(p.samples().len(), 1);
        assert_eq!(p.samples()[0].name, "scene");
        assert!(p.samples()[0].ms > 0.0, "recorded {}", p.samples()[0].ms);
        // An early return still closes the scope.
        fn early(p: &mut Profiler) {
            let _scope = ProfileScope::new(p, "early");
        }
        early(&mut p);
        assert_eq!(p.samples().len(), 2);
        assert_eq!(p.samples()[1].name, "early");
    }
}
