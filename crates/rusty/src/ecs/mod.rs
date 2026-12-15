//! Entity-component system: archetype storage, generational entities, queries,
//! deferred commands and a dependency-ordered schedule.

pub mod commands;
pub mod component;
pub mod entity;
pub mod query;
pub mod schedule;
pub mod world;

pub use component::{
    Animator, Camera, Collider, ColliderShape, Component, Light, LightKind, MeshHandle, Name,
    ParticleSystem, RigidBody, Skeleton, Transform,
};
pub use entity::Entity;
pub use query::{Query1, Query2};
pub use schedule::{Schedule, SystemEntry};
pub use world::{EntitySnapshot, WORLD_SNAPSHOT_VERSION, World, WorldSnapshot, register_builtins};
