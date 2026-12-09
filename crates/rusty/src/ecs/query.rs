//! Typed query results.
//!
//! A [`Query1`] / [`Query2`] pair the entities that carry one or two component
//! types with raw pointers to those components, laid out in archetype order.
//! The world rebuilds them only when the archetype layout changes, so a system
//! that queries every frame reuses the previous result instead of rescanning.

use crate::ecs::component::Component;
use crate::ecs::entity::Entity;

/// Every entity with an `A`, and a pointer to each one's `A`.
///
/// The pointers are valid until the world's layout changes again; a system
/// must not hold a query across an insert, remove or despawn.
pub struct Query1<A: Component> {
    /// The matching entities, in archetype order.
    pub entities: Vec<Entity>,
    /// Parallel to `entities`: a mutable pointer to each entity's `A`.
    pub components: Vec<*mut A>,
}

impl<A: Component> Query1<A> {
    /// Number of matching entities.
    pub fn len(&self) -> usize {
        self.entities.len()
    }

    /// True when nothing matches.
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    /// Iterate `(entity, &A)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (Entity, &A)> + '_ {
        self.entities
            .iter()
            .zip(self.components.iter())
            .map(|(&e, p)| (e, unsafe { &**p }))
    }
}

/// Every entity with both an `A` and a `B`, and pointers to each.
pub struct Query2<A: Component, B: Component> {
    /// The matching entities, in archetype order.
    pub entities: Vec<Entity>,
    /// Parallel to `entities`: a mutable pointer to each entity's `A`.
    pub a: Vec<*mut A>,
    /// Parallel to `entities`: a mutable pointer to each entity's `B`.
    pub b: Vec<*mut B>,
}

impl<A: Component, B: Component> Query2<A, B> {
    /// Number of matching entities.
    pub fn len(&self) -> usize {
        self.entities.len()
    }

    /// True when nothing matches.
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    /// Iterate `(entity, &A, &B)` triples.
    pub fn iter(&self) -> impl Iterator<Item = (Entity, &A, &B)> + '_ {
        self.entities
            .iter()
            .zip(self.a.iter())
            .zip(self.b.iter())
            .map(|((&e, pa), pb)| (e, unsafe { &**pa }, unsafe { &**pb }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::component::Name;
    use crate::ecs::component::Transform;
    use crate::math::Vec3;

    #[test]
    fn query1_iter_visits_pairs() {
        let entities = vec![
            Entity {
                index: 0,
                generation: 0,
            },
            Entity {
                index: 1,
                generation: 0,
            },
        ];
        let mut a = Transform::default();
        let mut b = Transform::default();
        a.position = Vec3::ONE;
        b.position = Vec3::ZERO;
        let components = vec![&mut a as *mut Transform, &mut b as *mut Transform];
        let q = Query1 {
            entities,
            components,
        };
        assert_eq!(q.len(), 2);
        let mut sum = 0.0;
        for (_, t) in q.iter() {
            sum += t.position.x;
        }
        assert_eq!(sum, 1.0);
    }

    #[test]
    fn query2_is_empty_when_nothing_matches() {
        let q: Query2<Transform, Name> = Query2 {
            entities: Vec::new(),
            a: Vec::new(),
            b: Vec::new(),
        };
        assert!(q.is_empty());
        assert_eq!(q.len(), 0);
    }
}
