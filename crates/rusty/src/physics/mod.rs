//! Physics: rapier rigid bodies plus the convex brush world for static geometry.
//!
//! The engine reaches physics only through [`backend::PhysicsBackend`]
//! (the built-in `RapierWorld`, or `NullPhysics` when switched off). The
//! seam carries collision events and sensors: `drain_collision_events`
//! reports the started/stopped pairs from the most recent step, and
//! `add_sensor` creates a non-blocking trigger collider (backends without
//! sensors degrade it to a solid static collider).

pub mod backend;
pub mod brush;
pub mod rapier;

pub use brush::{Brush, World, box_brush, wedge, yaw_box};
pub use rapier::RapierWorld;
