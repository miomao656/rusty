//! Physics: rapier rigid bodies plus the convex brush world for static geometry.

pub mod backend;
pub mod brush;
pub mod rapier;

pub use brush::{Brush, World, box_brush, wedge, yaw_box};
pub use rapier::RapierWorld;
