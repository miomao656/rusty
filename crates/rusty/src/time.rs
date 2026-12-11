//! Time: a monotonic clock, a fixed-timestep accumulator and a frame clock.
//!
//! The simulation runs on a fixed step so physics and gameplay are
//! deterministic; rendering runs as fast as the swapchain allows and consumes
//! whatever whole steps have accumulated.

use std::time::Instant;

/// How the simulation advances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TimeStep {
    /// Fixed step, in seconds.
    Fixed(f32),
    /// Variable step, clamped to `max`.
    Variable { max: f32 },
}

impl TimeStep {
    pub fn seconds(&self) -> f32 {
        match self {
            TimeStep::Fixed(s) => *s,
            TimeStep::Variable { max } => *max,
        }
    }
}

/// One frame's worth of timing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Time {
    /// Seconds since the engine started.
    pub elapsed: f32,
    /// Seconds since the last frame, unscaled.
    pub delta: f32,
    /// `delta` multiplied by [`Time::time_scale`].
    pub scaled_delta: f32,
    /// Frames per second, smoothed.
    pub fps: f32,
    /// Milliseconds the last frame took to render.
    pub frame_ms: f32,
    /// Simulation time scale; 0 pauses.
    pub time_scale: f32,
    /// Fixed simulation step.
    pub step: f32,
    /// How many fixed steps ran this frame.
    pub steps: u32,
    /// Leftover time carried into the next frame.
    pub accumulator: f32,
    /// Total simulated seconds.
    pub simulated: f32,
    /// Frame counter.
    pub frame: u64,
}

impl Time {
    pub fn new(step: f32) -> Time {
        Time {
            elapsed: 0.0,
            delta: 0.0,
            scaled_delta: 0.0,
            fps: 0.0,
            frame_ms: 0.0,
            time_scale: 1.0,
            step,
            steps: 0,
            accumulator: 0.0,
            simulated: 0.0,
            frame: 0,
        }
    }

    /// Advance the clock by `raw_delta` real seconds.
    pub fn advance(&mut self, raw_delta: f32, frame_ms: f32) {
        let dt = raw_delta.clamp(0.0, 0.25);
        self.elapsed += dt;
        self.delta = dt;
        self.scaled_delta = dt * self.time_scale;
        self.frame_ms = frame_ms;
        self.frame += 1;
        let inst = if dt > 0.0 { 1.0 / dt } else { 0.0 };
        self.fps = if self.fps == 0.0 {
            inst
        } else {
            self.fps * 0.9 + inst * 0.1
        };
    }

    /// Consume the accumulator and return how many fixed steps to run.
    ///
    /// The loop is capped at eight steps so a slow frame cannot cascade into a
    /// death spiral. The surplus past the cap is dropped, not banked: keeping
    /// it would grow the accumulator without bound under a sustained slow
    /// frame and leave the simulation permanently behind after recovery.
    pub fn consume_steps(&mut self) -> u32 {
        self.accumulator += self.scaled_delta;
        let mut steps = 0;
        while self.accumulator >= self.step && steps < 8 {
            self.accumulator -= self.step;
            self.simulated += self.step;
            steps += 1;
        }
        if self.accumulator >= self.step {
            // The cap was hit with backlog left: discard the overrun.
            self.accumulator = 0.0;
        }
        self.steps = steps;
        steps
    }

    /// True when the simulation is paused.
    pub fn paused(&self) -> bool {
        self.time_scale == 0.0
    }

    /// Pause or resume.
    pub fn set_paused(&mut self, paused: bool) {
        self.time_scale = if paused { 0.0 } else { 1.0 };
    }
}

/// A wall clock that hands out [`Time`] frames.
pub struct Clock {
    start: Instant,
    last: Instant,
    pub time: Time,
}

impl Clock {
    pub fn new(step: f32) -> Clock {
        let now = Instant::now();
        Clock {
            start: now,
            last: now,
            time: Time::new(step),
        }
    }

    /// Poll the clock and update [`Clock::time`].
    pub fn tick(&mut self) -> &Time {
        let now = Instant::now();
        let delta = now.duration_since(self.last).as_secs_f32();
        self.last = now;
        self.time.advance(delta, delta * 1000.0);
        &self.time
    }

    /// Seconds since the engine started.
    pub fn elapsed(&self) -> f32 {
        self.start.elapsed().as_secs_f32()
    }
}

/// A stopwatch used by the profiler.
pub struct Scope {
    start: Instant,
    label: &'static str,
}

impl Scope {
    pub fn new(label: &'static str) -> Scope {
        Scope {
            start: Instant::now(),
            label,
        }
    }

    pub fn label(&self) -> &'static str {
        self.label
    }

    pub fn elapsed_ms(&self) -> f32 {
        self.start.elapsed().as_secs_f32() * 1000.0
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        // The profiler reads `elapsed_ms` before the scope drops; nothing to do.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advance_clamps_and_smooths_fps() {
        let mut t = Time::new(1.0 / 60.0);
        t.advance(0.2, 200.0);
        assert!((t.delta - 0.2).abs() < 1e-6, "delta {}", t.delta);
        assert_eq!(t.frame, 1);
        t.advance(10.0, 10_000.0);
        assert!(t.delta <= 0.25, "delta {}", t.delta);
        assert!(t.fps > 0.0);
    }

    #[test]
    fn steps_are_consumed_and_capped() {
        let mut t = Time::new(1.0 / 60.0);
        t.advance(0.25, 250.0);
        let steps = t.consume_steps();
        assert_eq!(steps, 8, "capped at eight steps, got {steps}");
        // Eight steps of 1/60 consume 8/60 = 0.1333 s of the 0.25 s budget.
        // The 0.1167 s remainder is backlog past the cap and is discarded:
        // banking it would grow the accumulator without bound under a
        // sustained slow frame and leave the sim permanently behind.
        assert_eq!(t.accumulator, 0.0, "backlog must be dropped at the cap");
        assert!((t.simulated - 8.0 / 60.0).abs() < 1e-4);
        // And with no new delta, nothing more runs.
        t.advance(0.0, 0.0);
        assert_eq!(t.consume_steps(), 0);
    }

    #[test]
    fn pausing_stops_the_simulation() {
        let mut t = Time::new(1.0 / 60.0);
        t.set_paused(true);
        assert!(t.paused());
        t.advance(1.0, 1000.0);
        assert_eq!(t.consume_steps(), 0);
        assert_eq!(t.simulated, 0.0);
        t.set_paused(false);
        assert!(!t.paused());
        t.advance(1.0, 1000.0);
        assert_eq!(t.consume_steps(), 8);
    }

    #[test]
    fn time_scale_scales_the_step_budget() {
        let mut t = Time::new(1.0 / 60.0);
        t.time_scale = 0.5;
        // advance clamps the raw delta to 0.25 s, so the scaled budget is 0.125 s,
        // which is 7.5 steps of 1/60 s — seven whole steps.
        t.advance(1.0, 1000.0);
        assert!(
            (t.scaled_delta - 0.125).abs() < 1e-6,
            "scaled {}",
            t.scaled_delta
        );
        assert_eq!(t.consume_steps(), 7);
    }

    #[test]
    fn clock_advances_and_measures() {
        let mut c = Clock::new(1.0 / 60.0);
        std::thread::sleep(std::time::Duration::from_millis(20));
        let t = c.tick();
        assert!(t.delta > 0.0, "delta {}", t.delta);
        assert!(c.elapsed() > 0.0);
    }

    #[test]
    fn scope_measures() {
        let s = Scope::new("test");
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(s.elapsed_ms() >= 4.0, "{}", s.elapsed_ms());
        assert_eq!(s.label(), "test");
    }

    #[test]
    fn time_step_reports_its_seconds() {
        assert!((TimeStep::Fixed(1.0 / 120.0).seconds() - 1.0 / 120.0).abs() < 1e-9);
        assert!((TimeStep::Variable { max: 0.1 }.seconds() - 0.1).abs() < 1e-9);
    }
}
