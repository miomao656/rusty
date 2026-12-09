//! Deterministic pseudo-random numbers.
//!
//! A PCG32 generator plus a few helpers, so the engine never depends on an
//! external rand crate and every run is reproducible from a seed.

/// PCG32 stream generator (PCG-XSL-RR 128/32).
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
    inc: u64,
}

impl Rng {
    /// Create a generator from a 64-bit seed.
    pub fn new(seed: u64) -> Rng {
        let mut g = Rng {
            state: 0,
            inc: (seed << 1) | 1,
        };
        g.state = g
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(g.inc);
        g.state = g
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(g.inc);
        g.state ^= seed;
        g.step();
        g
    }

    fn step(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(self.inc);
        // XSL-RR output function.
        let xorshifted = (((self.state >> 18) ^ self.state) >> 27) as u32;
        let rot = (self.state >> 59) as u32;
        xorshifted.rotate_right(rot) as u64
    }

    /// Next raw 32-bit value.
    pub fn next_u32(&mut self) -> u32 {
        self.step() as u32
    }

    /// Next raw 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        let hi = self.next_u32() as u64;
        let lo = self.next_u32() as u64;
        (hi << 32) | lo
    }

    /// Uniform float in `0..1`.
    pub fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Uniform float in `lo..hi`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }

    /// Uniform float in `-1..1`.
    pub fn signed(&mut self) -> f32 {
        self.f32() * 2.0 - 1.0
    }

    /// Uniform integer in `0..n`.
    pub fn uint(&mut self, n: u32) -> u32 {
        if n == 0 { 0 } else { self.next_u32() % n }
    }

    /// True with probability `p`.
    pub fn chance(&mut self, p: f32) -> bool {
        self.f32() < p
    }

    /// Pick an index in `0..len`.
    pub fn index(&mut self, len: usize) -> usize {
        if len == 0 {
            0
        } else {
            (self.next_u32() as usize) % len
        }
    }

    /// A uniformly distributed point on the unit sphere.
    pub fn sphere_dir(&mut self) -> crate::math::Vec3 {
        let z = self.range(-1.0, 1.0);
        let a = self.range(-std::f32::consts::PI, std::f32::consts::PI);
        let r = (1.0 - z * z).max(0.0).sqrt();
        crate::math::Vec3::new(a.cos() * r, a.sin() * r, z)
    }

    /// A point uniformly inside the unit sphere.
    pub fn sphere_point(&mut self) -> crate::math::Vec3 {
        self.sphere_dir() * self.f32().cbrt()
    }

    /// Fisher-Yates shuffle in place.
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.uint(i as u32 + 1) as usize;
            v.swap(i, j);
        }
    }
}

impl Default for Rng {
    fn default() -> Rng {
        Rng::new(0x2545f4914f6cdd1d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_for_a_seed() {
        let mut a = Rng::new(12345);
        let mut b = Rng::new(12345);
        for _ in 0..1000 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
        let mut c = Rng::new(12346);
        assert_ne!(a.next_u32(), c.next_u32());
    }

    #[test]
    fn float_range_is_respected() {
        let mut g = Rng::new(7);
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for _ in 0..10_000 {
            let v = g.f32();
            assert!((0.0..1.0).contains(&v), "out of range: {v}");
            lo = lo.min(v);
            hi = hi.max(v);
        }
        assert!(lo < 0.01, "low tail missing: {lo}");
        assert!(hi > 0.99, "high tail missing: {hi}");
    }

    #[test]
    fn range_and_signed() {
        let mut g = Rng::new(99);
        for _ in 0..1000 {
            let v = g.range(-3.0, 5.0);
            assert!((-3.0..5.0).contains(&v));
            let s = g.signed();
            assert!((-1.0..1.0).contains(&s));
        }
    }

    #[test]
    fn uint_and_index_stay_in_bounds() {
        let mut g = Rng::new(3);
        for _ in 0..1000 {
            assert!((g.uint(7) as usize) < 7);
            assert_eq!(g.uint(0), 0);
            assert!((g.index(5)) < 5);
            assert_eq!(g.index(0), 0);
        }
    }

    #[test]
    fn sphere_points_are_inside() {
        let mut g = Rng::new(11);
        for _ in 0..1000 {
            let d = g.sphere_dir();
            assert!((d.length() - 1.0).abs() < 1e-3, "dir length {}", d.length());
            let p = g.sphere_point();
            assert!(p.length() <= 1.0 + 1e-6);
        }
    }

    #[test]
    fn shuffle_is_a_permutation() {
        let mut g = Rng::new(5);
        let mut v: Vec<u32> = (0..64).collect();
        g.shuffle(&mut v);
        let mut sorted = v.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..64).collect::<Vec<u32>>());
        assert_ne!(v, (0..64).collect::<Vec<u32>>());
    }

    #[test]
    fn chance_matches_probability() {
        let mut g = Rng::new(13);
        let mut hits = 0;
        for _ in 0..10_000 {
            if g.chance(0.25) {
                hits += 1;
            }
        }
        assert!((hits as f32 / 10_000.0 - 0.25).abs() < 0.02, "hits {hits}");
    }
}
