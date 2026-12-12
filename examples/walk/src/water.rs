//! The animated stream water for the walk example.
//!
//! The canal's water surface is a [`MeshBuilder`] grid — 61 column samples
//! (60 quads at 50 ups spacing) over x∈[-1500, 1500], two rows on the canal
//! band y∈[400, 460] — whose vertex heights are two summed sine waves:
//!
//! ```text
//! z(x, y, t) = 6 + 1.2·sin(k1·x + 1.6·t) + 0.8·sin(k2·y + 2.3·t + 1.7)
//! k1 = 2π/120, k2 = 2π/70   (wavelengths 120 and 70 ups)
//! ```
//!
//! The long swell (wave 1) runs along the canal; the cross chop (wave 2)
//! ripples across it. Total amplitude is 1.2 + 0.8 = 2 ups, so the surface
//! stays in z∈[4, 8]: never below the ground, always inside the 14-ups
//! banks. Every frame [`Water::step`] recomputes the grid from the scene's
//! `sim_time` — a pure function of the sim clock, no rng, no wall clock, so
//! the same seed and frame count always produce byte-identical output — and
//! rewrites the vertex buffer through [`GpuMesh::update_vertices`], the same
//! dynamic-upload path the herd uses.
//!
//! Per-vertex normals come from the analytic gradient of the wave sum
//! (n ∝ (-∂z/∂x, -∂z/∂y, 1), exact for sines), so the water shimmers under
//! the sun instead of sitting flat like the old quad. The material is the
//! old one unchanged (Tile, dark blue tint, rough 0.05, metal 1.0) — the
//! geometry carries the effect.
//!
//! The pure helpers ([`wave_z`], [`wave_normal`], [`grid_vertices`],
//! [`water_phase`]) are unit-tested here: the amplitude bound, the gradient
//! agreement and the vertex motion between two times are all checked without
//! a GPU.

use rusty::asset::texture::TexId;
use rusty::render::mesh::{GpuMesh, Vertex};
use rusty::render::{Draw, Material};
use rusty::{Engine, Mat4, Vec3};

/// Base surface height, ups — the old quad's z.
const Z_BASE: f32 = 6.0;
/// Wave 1 (the long swell along the canal): wavelength, ups.
const WAVE1_LEN: f32 = 120.0;
/// Wave 1 angular speed, rad/s.
const WAVE1_SPEED: f32 = 1.6;
/// Wave 1 amplitude, ups.
const WAVE1_AMP: f32 = 1.2;
/// Wave 2 (the cross chop): wavelength, ups.
const WAVE2_LEN: f32 = 70.0;
/// Wave 2 angular speed, rad/s.
const WAVE2_SPEED: f32 = 2.3;
/// Wave 2 amplitude, ups. Wave 1 + wave 2 = 2 ups total, the bound the
/// bank-clearance test pins.
const WAVE2_AMP: f32 = 0.8;
/// Wave 2 fixed phase offset, rad — decorrelates it from wave 1 at t = 0.
const WAVE2_PHASE: f32 = 1.7;
/// The grid's x extent, ups: the canal spans the old quad's x∈[-1500, 1500].
const X0: f32 = -1500.0;
const X1: f32 = 1500.0;
/// The grid's y rows: the canal band's two edges, ups.
const Y0: f32 = 400.0;
const Y1: f32 = 460.0;
/// Column samples across x: 61 points at exactly 50 ups spacing → 60 quads.
pub const COLS: usize = 61;
/// Row samples across y: the canal band's two edges → one quad band.
pub const ROWS: usize = 2;

/// Wave 1's wavenumber, rad/ups.
const K1: f32 = std::f32::consts::TAU / WAVE1_LEN;
/// Wave 2's wavenumber, rad/ups.
const K2: f32 = std::f32::consts::TAU / WAVE2_LEN;

/// The water surface height at `(x, y)` and sim time `t`, ups. Pure: the
/// same inputs always give the same output, and `|wave_z - Z_BASE| ≤ 2`.
pub fn wave_z(x: f32, y: f32, t: f32) -> f32 {
    Z_BASE
        + WAVE1_AMP * (x * K1 + t * WAVE1_SPEED).sin()
        + WAVE2_AMP * (y * K2 + t * WAVE2_SPEED + WAVE2_PHASE).sin()
}

/// The surface normal at `(x, y)` and sim time `t`: the analytic gradient of
/// [`wave_z`] folded into n ∝ (-∂z/∂x, -∂z/∂y, 1), normalized. Exact for
/// the sine sum — no finite differences, no smoothing artifacts.
pub fn wave_normal(x: f32, y: f32, t: f32) -> Vec3 {
    let dzdx = WAVE1_AMP * K1 * (x * K1 + t * WAVE1_SPEED).cos();
    let dzdy = WAVE2_AMP * K2 * (y * K2 + t * WAVE2_SPEED + WAVE2_PHASE).cos();
    Vec3::new(-dzdx, -dzdy, 1.0).normalized()
}

/// The evidence line's `waterphase=`: wave 1's phase at time `t`, wrapped to
/// `[0, TAU)`. Deterministic from the sim clock alone.
pub fn water_phase(t: f32) -> f32 {
    (t * WAVE1_SPEED) % std::f32::consts::TAU
}

/// The grid's indices: one CCW-from-above quad per cell (matching the old
/// water quad's winding), two triangles each. Built once at [`Water::build`].
fn grid_indices() -> Vec<u32> {
    let mut idx = Vec::with_capacity((COLS - 1) * (ROWS - 1) * 6);
    for row in 0..ROWS - 1 {
        for col in 0..COLS - 1 {
            let a = row * COLS + col;
            let b = a + 1;
            let c = (row + 1) * COLS + col + 1;
            let d = (row + 1) * COLS + col;
            idx.extend_from_slice(&[a as u32, b as u32, c as u32, a as u32, c as u32, d as u32]);
        }
    }
    idx
}

/// Fill `out` (cleared first) with the grid's [`COLS`]·[`ROWS`] vertices at
/// sim time `t`: world-space UVs like the old quad, +X tangents, per-vertex
/// [`wave_normal`] normals. The pure seam the unit tests diff between two
/// times.
pub fn grid_vertices_into(out: &mut Vec<Vertex>, t: f32) {
    out.clear();
    out.reserve(COLS * ROWS);
    for row in 0..ROWS {
        let y = if row == 0 { Y0 } else { Y1 };
        for col in 0..COLS {
            let x = X0 + (X1 - X0) * col as f32 / (COLS - 1) as f32;
            out.push(Vertex::new(
                Vec3::new(x, y, wave_z(x, y, t)),
                wave_normal(x, y, t),
                [x / 64.0, y / 64.0],
                Vec3::X,
            ));
        }
    }
}

/// The animated water: one dynamic mesh whose vertex buffer is rewritten
/// every frame from [`grid_vertices_into`], plus its (unchanged) material.
pub struct Water {
    mesh: u32,
    material: u32,
    /// Per-frame scratch: the grid's vertices, rewritten in place.
    verts: Vec<Vertex>,
}

impl Water {
    /// Build the water: the grid's indices uploaded once, the vertices at
    /// t = 0 uploaded immediately so the first frame already shows the
    /// stream, and the old quad's material carried over unchanged.
    pub fn build(engine: &mut Engine) -> Water {
        let material = engine.renderer.add_material(
            Material::new(TexId::Tile)
                .tinted([0.10, 0.15, 0.30, 1.0])
                .rough(0.05)
                .metal(1.0),
        );
        let mut verts = Vec::with_capacity(COLS * ROWS);
        grid_vertices_into(&mut verts, 0.0);
        let indices = grid_indices();
        let index_count = indices.len() as u32;
        let mesh = {
            let device = &engine.gpu.device;
            engine.renderer.add_mesh(GpuMesh::dynamic(
                device,
                verts.len() as u64,
                indices.len() as u64,
            ))
        };
        let gpu = &mut engine.renderer.meshes[mesh as usize];
        gpu.update_indices(&engine.gpu.queue, &indices);
        gpu.update_vertices(&engine.gpu.queue, &verts);
        gpu.set_index_count(index_count);
        Water {
            mesh,
            material,
            verts,
        }
    }

    /// The water's draw: mesh + material under an identity model — the
    /// renderer draws identity and the grid is already world-space, like the
    /// herd's uploads.
    pub fn draw(&self) -> Draw {
        Draw {
            mesh: self.mesh,
            material: self.material,
            model: Mat4::IDENTITY,
        }
    }

    /// Recompute the grid at sim time `t` and upload it. Pure in `t`: the
    /// same time always produces the same buffer, so two runs of the same
    /// seed and frame count are byte-identical.
    pub fn step(&mut self, engine: &mut Engine, t: f32) {
        grid_vertices_into(&mut self.verts, t);
        let gpu = &mut engine.renderer.meshes[self.mesh as usize];
        gpu.update_vertices(&engine.gpu.queue, &self.verts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The vertex buffer differs between two simulated frames: the grid at
    /// t = 0 and t = 0.25 s differ (the wave has moved), with the same
    /// layout — the pure seam behind the water-motion acceptance.
    #[test]
    fn grid_vertices_move_between_frames() {
        let mut a = Vec::new();
        grid_vertices_into(&mut a, 0.0);
        let mut b = Vec::new();
        grid_vertices_into(&mut b, 0.25);
        assert_eq!(a.len(), COLS * ROWS);
        assert_eq!(b.len(), a.len());
        assert_ne!(a, b, "the water grid did not move between t=0 and t=0.25");
        // A quarter second at 1.6 rad/s is 0.4 rad of wave-1 phase: the
        // swell shifts nearly every vertex, not a stray few.
        let moved = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| (x.pos[2] - y.pos[2]).abs() > 1e-3)
            .count();
        assert!(
            moved >= COLS,
            "only {moved} of {} vertices moved",
            COLS * ROWS
        );
    }

    /// The bank-clearance bound: |z - 6| ≤ 2 for sampled (x, y, t), so the
    /// surface never dips below the ground or overtops the 14-ups banks.
    #[test]
    fn wave_z_stays_within_amplitude() {
        for i in 0..64 {
            let x = -1500.0 + i as f32 * 47.0;
            for j in 0..8 {
                let y = 400.0 + j as f32 * 8.0;
                for k in 0..16 {
                    let t = k as f32 * 0.137;
                    let z = wave_z(x, y, t);
                    assert!(
                        (z - Z_BASE).abs() <= 2.0 + 1e-6,
                        "z={z} at ({x}, {y}, {t}) exceeds the 2-ups amplitude"
                    );
                }
            }
        }
    }

    /// The normal is unit-length and matches the analytic gradient: against
    /// central differences of [`wave_z`] (the cross-check a finite-difference
    /// implementation would need anyway).
    #[test]
    fn wave_normal_matches_the_gradient() {
        let (x, y, t) = (137.0, 430.0, 2.5);
        let n = wave_normal(x, y, t);
        assert!((n.length() - 1.0).abs() < 1e-4, "normal not unit: {n:?}");
        let h = 0.5;
        let dzdx = (wave_z(x + h, y, t) - wave_z(x - h, y, t)) / (2.0 * h);
        let dzdy = (wave_z(x, y + h, t) - wave_z(x, y - h, t)) / (2.0 * h);
        let expect = Vec3::new(-dzdx, -dzdy, 1.0).normalized();
        assert!(
            (n - expect).length() < 1e-3,
            "normal {n:?} vs gradient {expect:?}"
        );
    }

    /// The evidence phase wraps into `[0, TAU)` and advances with time —
    /// deterministically, from the sim clock alone.
    #[test]
    fn water_phase_wraps_and_advances() {
        let tau = std::f32::consts::TAU;
        for k in 0..32 {
            let p = water_phase(k as f32 * 0.31);
            assert!((0.0..tau).contains(&p), "phase {p} outside [0, TAU)");
        }
        assert_ne!(water_phase(0.0), water_phase(0.5));
        // 0.5 s at 1.6 rad/s is 0.8 rad — no wrap crossed, so it is exact.
        assert!((water_phase(0.5) - 0.8).abs() < 1e-5);
    }

    /// The index buffer covers exactly one quad band: (COLS-1)·(ROWS-1)
    /// quads × 6 indices, every index inside the vertex range.
    #[test]
    fn grid_indices_cover_the_band() {
        let idx = grid_indices();
        assert_eq!(idx.len(), (COLS - 1) * (ROWS - 1) * 6);
        let n = (COLS * ROWS) as u32;
        assert!(idx.iter().all(|&i| i < n), "index outside the vertex range");
    }
}
