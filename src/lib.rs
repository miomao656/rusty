//! quake3rs — a Quake III Arena-style first person shooter engine.
//!
//! Crate layout:
//! - [`math`]   vector/matrix/plane/ray/AABB mathematics, all unit-tested.
//! - [`rng`]    deterministic PCG32 random numbers (no external rand crate).
//! - [`gfx`]    wgpu backend, meshes, procedural textures, bitmap font, renderer, overlay.
//! - [`world`]  brush geometry, box-hull collision, ray traces, explosion damage.
//! - [`game`]   movement, weapons, projectiles, pickups, items, bots, match, HUD, audio.
//! - [`net`]    command/snapshot model with client-side prediction and reconciliation.

pub mod game;
pub mod gfx;
pub mod math;
pub mod rng;
pub mod world;