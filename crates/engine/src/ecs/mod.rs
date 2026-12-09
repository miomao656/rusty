//! Entity-component system: archetype storage, generational entities, queries,
//! deferred commands and a dependency-ordered schedule.

pub mod commands;
pub mod component;
pub mod entity;
pub mod query;
pub mod schedule;
pub mod world;

pub use entity::Entity;
pub use world::{World, register_builtins};
