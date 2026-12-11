//! A dependency-ordered set of systems.
//!
//! Each [`SystemEntry`] declares which systems run after and before it.
//! [`Schedule::order`] returns a stable topological order of the system indices,
//! or the names of the systems involved when the graph has a cycle.

use crate::ecs::world::World;
use crate::jobs::Scheduler;

/// One system plus its ordering constraints.
pub struct SystemEntry {
    /// Unique name other systems refer to.
    pub name: String,
    /// Names that must run before this system.
    pub after: Vec<String>,
    /// Names that must run after this system.
    pub before: Vec<String>,
    /// The system body: world, delta time, shared scheduler.
    pub run: SystemBody,
}

/// A scheduled system body: world, delta time and the shared scheduler.
pub type SystemBody = Box<dyn FnMut(&mut World, f32, &mut Scheduler) + Send + Sync>;

/// An ordered collection of systems.
#[derive(Default)]
pub struct Schedule {
    /// Systems in insertion order.
    pub systems: Vec<SystemEntry>,
    /// The systems involved in the most recent cycle, as `order` reported it.
    /// A cyclic schedule runs *nothing*, every frame, forever — this is how
    /// that failure becomes visible instead of silent.
    pub cycle_error: Option<String>,
    /// The most recent system whose body panicked. The system is restored and
    /// the frame continues; this records that it happened.
    pub last_panicked: Option<String>,
}

impl Schedule {
    pub fn new() -> Schedule {
        Schedule {
            systems: Vec::new(),
            cycle_error: None,
            last_panicked: None,
        }
    }

    /// Add a system with its ordering constraints.
    pub fn add<F>(&mut self, name: &str, after: Vec<String>, before: Vec<String>, run: F)
    where
        F: FnMut(&mut World, f32, &mut Scheduler) + Send + Sync + 'static,
    {
        self.systems.push(SystemEntry {
            name: name.to_string(),
            after,
            before,
            run: Box::new(run),
        });
    }

    /// Stable topological order of the system indices.
    ///
    /// An edge `a -> b` means `a` runs before `b`: it comes from `b.after`
    /// containing `a` or `a.before` containing `b`. Ties are broken by insertion
    /// order, so the result is deterministic. On a cycle the `Err` carries the
    /// names of the systems that could not be ordered.
    pub fn order(&self) -> Result<Vec<usize>, Vec<String>> {
        let n = self.systems.len();
        let index_of = |name: &str| self.systems.iter().position(|s| s.name == name);

        // in_degree[i] = number of edges into i; edges[i] = outgoing adjacency.
        let mut in_degree = vec![0usize; n];
        let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];

        for (i, sys) in self.systems.iter().enumerate() {
            for after in &sys.after {
                if let Some(j) = index_of(after)
                    && j != i
                {
                    edges[j].push(i);
                    in_degree[i] += 1;
                }
            }
            for before in &sys.before {
                if let Some(j) = index_of(before)
                    && j != i
                {
                    edges[i].push(j);
                    in_degree[j] += 1;
                }
            }
        }

        // Kahn's algorithm with a min-heap on insertion index for stability.
        let mut ready: std::collections::BinaryHeap<std::cmp::Reverse<usize>> =
            std::collections::BinaryHeap::new();
        for (i, degree) in in_degree.iter().enumerate() {
            if *degree == 0 {
                ready.push(std::cmp::Reverse(i));
            }
        }

        let mut order = Vec::with_capacity(n);
        while let Some(std::cmp::Reverse(i)) = ready.pop() {
            order.push(i);
            for &j in &edges[i] {
                in_degree[j] -= 1;
                if in_degree[j] == 0 {
                    ready.push(std::cmp::Reverse(j));
                }
            }
        }

        if order.len() == n {
            Ok(order)
        } else {
            let mut names: Vec<String> = (0..n)
                .filter(|&i| !order.contains(&i))
                .map(|i| self.systems[i].name.clone())
                .collect();
            names.sort();
            Err(names)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noop(_w: &mut World, _dt: f32, _s: &mut Scheduler) {}

    #[test]
    fn order_respects_after_and_before() {
        let mut s = Schedule::new();
        s.add("c", vec!["b".into()], vec![], noop);
        s.add("a", vec![], vec!["b".into()], noop);
        s.add("b", vec![], vec![], noop);
        let order = s.order().unwrap();
        let names: Vec<&str> = order.iter().map(|&i| s.systems[i].name.as_str()).collect();
        // a before b, b before c.
        assert_eq!(names, vec!["a", "b", "c"]);
    }

    #[test]
    fn order_is_stable_without_constraints() {
        let mut s = Schedule::new();
        s.add("z", vec![], vec![], noop);
        s.add("y", vec![], vec![], noop);
        s.add("x", vec![], vec![], noop);
        let order = s.order().unwrap();
        let names: Vec<&str> = order.iter().map(|&i| s.systems[i].name.as_str()).collect();
        assert_eq!(names, vec!["z", "y", "x"], "insertion order preserved");
    }

    #[test]
    fn cycle_returns_involved_names() {
        let mut s = Schedule::new();
        s.add("a", vec!["b".into()], vec![], noop);
        s.add("b", vec!["a".into()], vec![], noop);
        s.add("free", vec![], vec![], noop);
        let err = s.order().unwrap_err();
        assert!(err.contains(&"a".to_string()), "names {err:?}");
        assert!(err.contains(&"b".to_string()), "names {err:?}");
        assert!(
            !err.contains(&"free".to_string()),
            "free system not in cycle"
        );
    }
}
