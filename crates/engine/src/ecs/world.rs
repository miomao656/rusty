//! Stub — filled in by the ECS lane.
use crate::ecs::entity::Entity;
use crate::jobs::Scheduler;
use crate::reflect::Registry;

pub struct World;

impl World {
    pub fn new() -> World {
        World
    }
    pub fn spawn(&mut self, _name: &str) -> Entity {
        Entity::NULL
    }
    pub fn despawn(&mut self, _e: Entity) {}
    pub fn contains(&self, _e: Entity) -> bool {
        false
    }
    pub fn entities(&self) -> Vec<Entity> {
        Vec::new()
    }
    pub fn len(&self) -> usize {
        0
    }
    pub fn is_empty(&self) -> bool {
        true
    }
    pub fn add_system(
        &mut self,
        _name: &str,
        _after: Vec<String>,
        _run: Box<dyn Fn(&mut World, f32, &mut Scheduler) + Send + Sync>,
    ) {
    }
    pub fn schedule_system(
        &mut self,
        _name: &str,
        _after: Vec<String>,
        _run: Box<dyn Fn(&mut World, f32, &mut Scheduler) + Send + Sync>,
    ) {
    }
    pub fn run_scheduled(&mut self, _dt: f32, _jobs: &mut Scheduler) {}
}

pub fn register_builtins(_registry: &mut Registry, _world: &mut World) {}