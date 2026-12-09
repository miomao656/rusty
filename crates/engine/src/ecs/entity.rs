//! Stub — filled in by the ECS lane.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Default)]
pub struct Entity { pub index: u32, pub generation: u32 }
impl Entity {
    pub const NULL: Entity = Entity { index: u32::MAX, generation: 0 };
    pub fn is_null(self) -> bool { self.index == u32::MAX }
    pub fn index(self) -> u32 { self.index }
}
