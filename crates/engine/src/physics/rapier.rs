//! Stub — filled in by the physics lane.
use crate::ecs::World;
use crate::math::Vec3;
pub struct RapierWorld;
impl RapierWorld {
    pub fn new() -> RapierWorld { RapierWorld }
    pub fn step(&mut self, _dt: f32, _world: &mut World) {}
    pub fn body_count(&self) -> usize { 0 }
    pub fn collider_count(&self) -> usize { 0 }
    pub fn is_empty(&self) -> bool { true }
}
