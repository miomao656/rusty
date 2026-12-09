//! Stub — filled in by the scene/asset lane.
use crate::ecs::entity::Entity;
use crate::math::{Mat4, Vec3};
pub struct SceneGraph;
impl SceneGraph {
    pub fn new() -> SceneGraph { SceneGraph }
    pub fn spawn(&mut self, _n: &str) -> Entity { Entity::NULL }
    pub fn despawn(&mut self, _e: Entity) {}
    pub fn contains(&self, _e: Entity) -> bool { false }
    pub fn name(&self, _e: Entity) -> String { String::new() }
    pub fn set_name(&mut self, _e: Entity, _n: &str) {}
    pub fn parent(&mut self, _c: Entity, _p: Entity) {}
    pub fn children(&self, _e: Entity) -> Vec<Entity> { Vec::new() }
    pub fn nodes(&self) -> Vec<Entity> { Vec::new() }
    pub fn position(&self, _e: Entity) -> Vec3 { Vec3::ZERO }
    pub fn set_position(&mut self, _e: Entity, _p: Vec3) {}
    pub fn rotation(&self, _e: Entity) -> [f32;4] { [0.0,0.0,0.0,1.0] }
    pub fn set_rotation(&mut self, _e: Entity, _r: [f32;4]) {}
    pub fn scale(&self, _e: Entity) -> Vec3 { Vec3::ONE }
    pub fn set_scale(&mut self, _e: Entity, _s: Vec3) {}
    pub fn world_transform(&self, _e: Entity) -> Mat4 { Mat4::IDENTITY }
    pub fn visible(&self, _e: Entity) -> bool { true }
    pub fn set_visible(&mut self, _e: Entity, _v: bool) {}
    pub fn set_component(&mut self, _e: Entity, _n: &str, _r: &str) -> bool { false }
    pub fn component(&self, _e: Entity, _n: &str) -> Option<String> { None }
    pub fn components(&self, _e: Entity) -> Vec<String> { Vec::new() }
    pub fn save(&self, _p: &str) -> Result<(), String> { Ok(()) }
    pub fn load(&mut self, _p: &str, _w: &mut crate::ecs::World, _a: &mut crate::asset::AssetServer) -> Result<(), String> { Ok(()) }
    pub fn import_gltf(&mut self, _p: &str, _w: &mut crate::ecs::World, _a: &mut crate::asset::AssetServer) -> Result<Entity, String> { Ok(Entity::NULL) }
}
