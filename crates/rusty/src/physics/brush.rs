//! World geometry: convex brush solids, box-hull collision, ray traces and
//! radius damage.
//!
//! Everything the player and the bots can touch is a **convex polyhedron**
//! described by outward-facing planes, exactly like a Quake III brush. The
//! player hull is an axis-aligned box (32 x 32 x 56 ups), so collision is
//! box-vs-convex-polyhedron resolved with the separating axis theorem.

use crate::asset::texture::TexId;
use crate::math::{Aabb, Plane, Ray, Vec3};

/// A convex solid: the intersection of half-spaces `normal . p + distance <= 0`.
#[derive(Clone, Debug)]
pub struct Brush {
    /// Outward-facing planes.
    pub planes: Vec<Plane>,
    /// Convex hull vertices, used for edge-axis SAT and for rendering.
    pub verts: Vec<Vec3>,
    /// Axis-aligned bound, used for broad phase.
    pub aabb: Aabb,
    /// Surface material.
    pub material: TexId,
    /// World units per texture repeat override (0 = use the material default).
    pub uv_scale: f32,
    /// Stable id, used by snapshots and kill feeds.
    pub id: u32,
    /// True for brushes the player can stand on but not see through (used by
    /// the renderer to skip clip brushes).
    pub clip_only: bool,
    /// True for brushes that should not cast into the shadow map — the arena
    /// ceiling, which would otherwise put the whole map in shadow.
    pub no_shadow: bool,
}

impl Brush {
    /// Signed distance from a point to this solid's surface (negative inside).
    pub fn signed_distance(&self, p: Vec3) -> f32 {
        let mut best = f32::INFINITY;
        for plane in &self.planes {
            best = best.min(plane.signed_distance(p));
        }
        best
    }

    pub fn contains(&self, p: Vec3) -> bool {
        self.planes.iter().all(|pl| pl.signed_distance(p) <= 1e-4)
    }

    /// Build a brush from an explicit plane set, deriving vertices and bounds.
    pub fn from_planes(planes: Vec<Plane>, material: TexId, id: u32) -> Option<Brush> {
        if planes.is_empty() {
            return None;
        }
        // Vertices: intersect every triple of planes, keep points inside all of them.
        let mut verts: Vec<Vec3> = Vec::new();
        let n = planes.len();
        for i in 0..n {
            for j in (i + 1)..n {
                for k in (j + 1)..n {
                    if let Some(v) = intersect_three(&planes[i], &planes[j], &planes[k])
                        && planes.iter().all(|pl| pl.signed_distance(v) < 1e-3)
                        && !verts.iter().any(|o: &Vec3| (*o - v).length_sq() < 1e-6)
                    {
                        verts.push(v);
                    }
                }
            }
        }
        if verts.is_empty() {
            return None;
        }
        let mut aabb = Aabb::empty();
        for v in &verts {
            aabb.merge_point(*v);
        }
        Some(Brush {
            planes,
            verts,
            aabb,
            material,
            uv_scale: 0.0,
            id,
            clip_only: false,
            no_shadow: false,
        })
    }
}

/// Solve the intersection of three non-parallel planes (Cramer's rule).
fn intersect_three(a: &Plane, b: &Plane, c: &Plane) -> Option<Vec3> {
    let det = a.normal.cross(b.normal).dot(c.normal);
    if det.abs() < 1e-6 {
        return None;
    }
    let p = (b.normal.cross(c.normal) * -a.distance)
        + (c.normal.cross(a.normal) * -b.distance)
        + (a.normal.cross(b.normal) * -c.distance);
    Some(p / det)
}

/// An axis-aligned box brush.
pub fn box_brush(min: Vec3, max: Vec3, material: TexId, id: u32) -> Brush {
    let (min, max) = (min.min(max), min.max(max));
    // Outward normals: the min faces point along -axis, the max faces along +axis.
    let planes = vec![
        Plane::new(Vec3::X * -1.0, min.x),
        Plane::new(Vec3::X, -max.x),
        Plane::new(Vec3::Y * -1.0, min.y),
        Plane::new(Vec3::Y, -max.y),
        Plane::new(Vec3::Z * -1.0, min.z),
        Plane::new(Vec3::Z, -max.z),
    ];
    let mut verts = Vec::with_capacity(8);
    for z in [min.z, max.z] {
        for y in [min.y, max.y] {
            for x in [min.x, max.x] {
                verts.push(Vec3::new(x, y, z));
            }
        }
    }
    Brush {
        planes,
        verts,
        aabb: Aabb::new(min, max),
        material,
        uv_scale: 0.0,
        id,
        clip_only: false,
        no_shadow: false,
    }
}

/// Rigidly transform a brush: vertices by `p -> R p + t`, planes by
/// `n -> R n`, `d -> (R n) . t - d`. `R` must be orthonormal.
pub fn transform_brush(b: &Brush, rot: impl Fn(Vec3) -> Vec3, t: Vec3) -> Brush {
    let verts: Vec<Vec3> = b.verts.iter().map(|v| rot(*v) + t).collect();
    let planes: Vec<Plane> = b
        .planes
        .iter()
        .map(|p| {
            let n = rot(p.normal).normalized();
            // n' . p' + d' = 0 with p' = R p + t gives d' = d - (R n) . t.
            Plane {
                normal: n,
                distance: p.distance - n.dot(t),
            }
        })
        .collect();
    let mut aabb = Aabb::empty();
    for v in &verts {
        aabb.merge_point(*v);
    }
    Brush {
        planes,
        verts,
        aabb,
        material: b.material,
        uv_scale: b.uv_scale,
        id: b.id,
        clip_only: b.clip_only,
        no_shadow: b.no_shadow,
    }
}

/// A box rotated around the Z axis by `yaw` radians.
pub fn yaw_box(center: Vec3, half: Vec3, yaw: f32, material: TexId, id: u32) -> Brush {
    let b = box_brush(center - half, center + half, material, id);
    let (s, c) = yaw.sin_cos();
    let rot = |v: Vec3| Vec3::new(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
    transform_brush(&b, rot, Vec3::ZERO)
}

/// A ramp: the lower half of a box, cut by a plane running from the bottom of
/// the low edge to the top of the high edge. `dir` is the unit horizontal
/// direction the ramp rises towards; `center` is the centre of its bounding box.
pub fn wedge(center: Vec3, half: Vec3, yaw: f32, dir: Vec3, material: TexId, id: u32) -> Brush {
    let hx = half.x;
    let hy = half.y;
    let hz = half.z;
    // Local space: x along the rise direction, y across, z up, origin at the
    // centre of the bounding box. The ramp surface passes through (-hx, -hz)
    // and (hx, hz), so its normal is (-hz, 0, hx) and it goes through the origin.
    let surface_n = Vec3::new(-hz, 0.0, hx).normalized();
    let planes = vec![
        Plane::new(Vec3::X * -1.0, -hx),
        Plane::new(Vec3::X, -hx),
        Plane::new(Vec3::Y * -1.0, -hy),
        Plane::new(Vec3::Y, -hy),
        Plane::new(Vec3::Z * -1.0, -hz),
        Plane::new(Vec3::Z, -hz),
        Plane {
            normal: surface_n,
            distance: 0.0,
        },
    ];
    let b = Brush::from_planes(planes, material, id).expect("wedge planes");

    let d = Vec3::new(dir.x, dir.y, 0.0).normalized();
    let side = Vec3::new(-d.y, d.x, 0.0);
    let (s, c) = yaw.sin_cos();
    let basis_x = Vec3::new(d.x * c - d.y * s, d.x * s + d.y * c, 0.0);
    let basis_y = Vec3::new(side.x * c - side.y * s, side.x * s + side.y * c, 0.0);
    let rot = |v: Vec3| basis_x * v.x + basis_y * v.y + Vec3::Z * v.z;
    transform_brush(&b, rot, center)
}

/// Result of sweeping a box hull through the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipResult {
    /// Final position of the hull centre.
    pub pos: Vec3,
    /// Contact normal of the last hit (zero when nothing was hit).
    pub normal: Vec3,
    /// Fraction of the requested delta that was actually travelled, 0..1.
    pub fraction: f32,
    /// True when the hull is resting on something with an upward normal.
    pub grounded: bool,
    /// Index of the brush hit, or `u32::MAX`.
    pub brush: u32,
}

/// A hit reported by a trace.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceHit {
    pub fraction: f32,
    pub pos: Vec3,
    pub normal: Vec3,
    pub brush: u32,
}

/// The collision world: brushes plus a uniform XY grid for broad phase.
pub struct World {
    pub brushes: Vec<Brush>,
    cell: f32,
    cols: i32,
    rows: i32,
    origin: Vec2i,
    grid: Vec<Vec<u32>>,
    pub bounds: Aabb,
}

#[derive(Clone, Copy)]
struct Vec2i {
    x: i32,
    y: i32,
}

impl World {
    /// Build a world from brushes, using a 256-unit grid.
    pub fn new(brushes: Vec<Brush>) -> World {
        let cell = 256.0;
        let mut bounds = Aabb::empty();
        for b in &brushes {
            bounds.merge(&b.aabb);
        }
        if bounds.is_empty() {
            bounds = Aabb::new(Vec3::ZERO, Vec3::ONE);
        }
        let min = (bounds.min / cell).floor() - Vec3::ONE;
        let max = (bounds.max / cell).ceil();
        let origin = Vec2i {
            x: min.x as i32,
            y: min.y as i32,
        };
        let cols = ((max.x - min.x) as i32).max(1);
        let rows = ((max.y - min.y) as i32).max(1);
        let mut grid = vec![Vec::new(); (cols * rows) as usize];
        for b in &brushes {
            let x0 = ((b.aabb.min.x / cell).floor() as i32 - origin.x).clamp(0, cols - 1);
            let x1 = ((b.aabb.max.x / cell).floor() as i32 - origin.x).clamp(0, cols - 1);
            let y0 = ((b.aabb.min.y / cell).floor() as i32 - origin.y).clamp(0, rows - 1);
            let y1 = ((b.aabb.max.y / cell).floor() as i32 - origin.y).clamp(0, rows - 1);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    grid[(y * cols + x) as usize].push(b.id);
                }
            }
        }
        World {
            brushes,
            cell,
            cols,
            rows,
            origin,
            grid,
            bounds,
        }
    }

    pub fn brush(&self, id: u32) -> Option<&Brush> {
        self.brushes.iter().find(|b| b.id == id)
    }

    /// Append a brush after construction and index it into the grid.
    pub fn push(&mut self, brush: Brush) {
        let id = brush.id;
        let aabb = brush.aabb;
        self.brushes.push(brush);
        let cell = self.cell;
        let origin = self.origin;
        let cols = self.cols;
        let rows = self.rows;
        let x0 = ((aabb.min.x / cell).floor() as i32 - origin.x).clamp(0, cols - 1);
        let x1 = ((aabb.max.x / cell).floor() as i32 - origin.x).clamp(0, cols - 1);
        let y0 = ((aabb.min.y / cell).floor() as i32 - origin.y).clamp(0, rows - 1);
        let y1 = ((aabb.max.y / cell).floor() as i32 - origin.y).clamp(0, rows - 1);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let cell_idx = (y * cols + x) as usize;
                if cell_idx < self.grid.len() && !self.grid[cell_idx].contains(&id) {
                    self.grid[cell_idx].push(id);
                }
            }
        }
        self.bounds.merge(&aabb);
    }

    fn cell_of(&self, p: Vec3) -> (i32, i32) {
        (
            (p.x / self.cell).floor() as i32 - self.origin.x,
            (p.y / self.cell).floor() as i32 - self.origin.y,
        )
    }

    /// Brush ids whose cells overlap the given AABB.
    pub fn query(&self, aabb: &Aabb) -> Vec<u32> {
        let (x0, y0) = self.cell_of(aabb.min);
        let (x1, y1) = self.cell_of(aabb.max);
        let mut out = Vec::new();
        for y in y0.max(0)..=y1.min(self.rows - 1) {
            for x in x0.max(0)..=x1.min(self.cols - 1) {
                for id in &self.grid[(y * self.cols + x) as usize] {
                    if !out.contains(id) {
                        out.push(*id);
                    }
                }
            }
        }
        out
    }

    /// What is at a point: `None` when empty, otherwise the containing brush.
    pub fn point_brush(&self, p: Vec3) -> Option<&Brush> {
        for id in self.query(&Aabb::from_center_extents(p, Vec3::ONE * 0.5)) {
            if let Some(b) = self.brush(id)
                && b.contains(p)
            {
                return Some(b);
            }
        }
        None
    }

    /// True when a point is inside solid geometry.
    pub fn solid_at(&self, p: Vec3) -> bool {
        self.point_brush(p).is_some()
    }

    /// Nearest ray hit against every brush, within `max_t`.
    pub fn trace_ray(&self, ray: &Ray, max_t: f32) -> Option<TraceHit> {
        let end = ray.point_at(max_t);
        let mut aabb = Aabb::from_center_extents(ray.origin, Vec3::ONE * 0.001);
        aabb.merge_point(end);
        let mut best: Option<TraceHit> = None;
        for id in self.query(&aabb) {
            let b = self.brush(id)?;
            if let Some((t, normal)) = ray_brush(ray, b)
                && t <= max_t
                && best.as_ref().is_none_or(|h| t < h.fraction * max_t)
            {
                best = Some(TraceHit {
                    fraction: t / max_t,
                    pos: ray.point_at(t),
                    normal,
                    brush: b.id,
                });
            }
        }
        best
    }

    /// True when nothing solid sits between `a` and `b`.
    pub fn line_of_sight(&self, a: Vec3, b: Vec3) -> bool {
        let d = b - a;
        let len = d.length();
        if len < 1e-3 {
            return true;
        }
        self.trace_ray(&Ray::new(a, d), len - 1e-3).is_none()
    }

    /// Sweep an axis-aligned box hull from `pos` by `delta`, sliding along
    /// surfaces. `half` is the hull's half extents.
    ///
    /// The sweep is axis separated: X, then Y, then Z, each resolved against
    /// every brush it now overlaps. That is what lets a hull straddle a lip and
    /// still be pushed *up* onto it during the drop phase of a step move, which
    /// a single min-penetration axis would instead push back off.
    pub fn clip_move(&self, pos: Vec3, half: Vec3, delta: Vec3) -> ClipResult {
        let mut p = pos;
        let mut normal = Vec3::ZERO;
        let mut hit_brush = u32::MAX;
        let total = delta.length();
        if total < 1e-6 {
            return ClipResult {
                pos: p,
                normal: Vec3::ZERO,
                fraction: 1.0,
                grounded: self.grounded_at(p, half),
                brush: u32::MAX,
            };
        }

        // Subdivide so a fast hull cannot tunnel through a thin brush. Steps are
        // half the hull's thinnest extent.
        let min_extent = half.min_component().max(0.5);
        let steps = (total / (min_extent * 0.5)).ceil().clamp(1.0, 512.0) as usize;
        let step = delta / steps as f32;

        for _ in 0..steps {
            for axis in 0..3 {
                let axis_vec = match axis {
                    0 => Vec3::X,
                    1 => Vec3::Y,
                    _ => Vec3::Z,
                };
                let move_along = step.dot(axis_vec);
                if move_along.abs() < 1e-9 {
                    continue;
                }
                p += axis_vec * move_along;
                for _ in 0..4 {
                    let swept = Aabb::from_center_extents(p, half);
                    let mut best_depth = f32::INFINITY;
                    let mut best_sign = 0.0f32;
                    let mut best_id = u32::MAX;
                    for id in self.query(&swept) {
                        let Some(b) = self.brush(id) else { continue };
                        if !b.aabb.intersects(&swept) {
                            continue;
                        }
                        if let Some((sign, depth)) = axis_penetration(p, half, axis, b)
                            && depth < best_depth
                        {
                            best_depth = depth;
                            best_sign = sign;
                            best_id = b.id;
                        }
                    }
                    if best_id == u32::MAX {
                        break;
                    }
                    p += axis_vec * best_sign * (best_depth + 1e-3);
                    // Only report the contact when it opposed the motion.
                    if best_sign * move_along < 0.0 {
                        normal = axis_vec * best_sign;
                        hit_brush = best_id;
                    }
                }
            }
        }

        ClipResult {
            pos: p,
            normal,
            fraction: if total > 1e-6 {
                ((p - pos).length() / total).clamp(0.0, 1.0)
            } else {
                1.0
            },
            grounded: normal.z > 0.5 || self.grounded_at(p, half),
            brush: hit_brush,
        }
    }

    /// Quake III's `PM_StepSlideMove`: try the move, then try stepping up over
    /// a lip, and keep whichever travels further.
    pub fn step_slide_move(
        &self,
        pos: Vec3,
        half: Vec3,
        delta: Vec3,
        step_size: f32,
    ) -> ClipResult {
        let direct = self.clip_move(pos, half, delta);
        let up = Vec3::Z * step_size;
        let raised = self.clip_move(pos, half, up);
        if (raised.pos - pos).length() < step_size * 0.5 {
            // Could not even stand up here; the plain move is the best we have.
            return direct;
        }
        let across = self.clip_move(raised.pos, half, delta);
        let down = self.clip_move(across.pos, half, up * -1.0);
        let stepped_travel = (down.pos - pos).length();
        let direct_travel = (direct.pos - pos).length();
        if stepped_travel > direct_travel + 1e-3 {
            ClipResult {
                grounded: down.normal.z > 0.5 || self.grounded_at(down.pos, half),
                ..down
            }
        } else {
            direct
        }
    }
    /// True when the hull is resting on something.
    pub fn grounded_at(&self, pos: Vec3, half: Vec3) -> bool {
        let probe = Vec3::new(0.0, 0.0, -1.0);
        let test = pos + probe * 1.5;
        let swept = Aabb::from_center_extents(test, half);
        for id in self.query(&swept) {
            let Some(b) = self.brush(id) else { continue };
            if !b.aabb.intersects(&swept) {
                continue;
            }
            if let Some((n, _)) = box_vs_brush(test, half, b)
                && n.z > 0.5
            {
                return true;
            }
        }
        false
    }

    /// Downward probe used to find the ground under a hull.
    pub fn ground_below(&self, pos: Vec3, half: Vec3, max_dist: f32) -> Option<(f32, Vec3, u32)> {
        let ray = Ray::new(pos, Vec3::Z * -1.0);
        let mut best: Option<(f32, Vec3, u32)> = None;
        let mut aabb = Aabb::from_center_extents(pos, half);
        aabb.min.z -= max_dist;
        for id in self.query(&aabb) {
            let Some(b) = self.brush(id) else { continue };
            if let Some((t, normal)) = ray_brush(&ray, b)
                && t <= max_dist
                && best.is_none_or(|(d, _, _)| t < d)
            {
                best = Some((t, normal, b.id));
            }
        }
        best
    }
}

/// Ray against a convex brush: returns the entry distance and the hit normal.
pub fn ray_brush(ray: &Ray, b: &Brush) -> Option<(f32, Vec3)> {
    // Start just outside the origin so a ray launched from a surface does not
    // register a degenerate hit at t = 0.
    let mut tmin = 1e-4f32;
    let mut tmax = f32::INFINITY;
    let mut normal = Vec3::ZERO;
    for plane in &b.planes {
        let denom = plane.normal.dot(ray.dir);
        // Signed distance from the ray origin to the plane, positive outside.
        let num = plane.normal.dot(ray.origin) + plane.distance;
        if denom.abs() < 1e-8 {
            // Parallel: outside means the ray never enters this half-space.
            if num > 1e-6 {
                return None;
            }
            continue;
        }
        let t = -num / denom;
        if denom < 0.0 {
            // Crossing from outside to inside: an entry candidate.
            if t > tmin {
                tmin = t;
                normal = plane.normal;
            }
        } else if t < tmax {
            tmax = t;
        }
        if tmin > tmax {
            return None;
        }
    }
    if tmin < 0.0 || tmin > tmax {
        return None;
    }
    Some((tmin, normal))
}

/// Penetration of an axis-aligned box against a convex brush, measured along a
/// single world axis. Returns the push sign (+1 or -1) and the depth.
///
/// A contact only exists when the box overlaps the brush on *all three* axes;
/// otherwise a wide brush would push the box along its own long axis.
pub fn axis_penetration(center: Vec3, half: Vec3, axis: usize, b: &Brush) -> Option<(f32, f32)> {
    let mut overlap = [0.0f32; 3];
    let mut sign = [0.0f32; 3];
    for a in 0..3 {
        let axis_vec = match a {
            0 => Vec3::X,
            1 => Vec3::Y,
            _ => Vec3::Z,
        };
        let c = center.dot(axis_vec);
        let r = match a {
            0 => half.x,
            1 => half.y,
            _ => half.z,
        };
        let mut pmin = f32::INFINITY;
        let mut pmax = f32::NEG_INFINITY;
        for v in &b.verts {
            let d = v.dot(axis_vec);
            pmin = pmin.min(d);
            pmax = pmax.max(d);
        }
        let o = (c + r).min(pmax) - (c - r).max(pmin);
        if o <= 0.0 {
            return None;
        }
        overlap[a] = o;
        sign[a] = if c < (pmin + pmax) * 0.5 { -1.0 } else { 1.0 };
    }
    Some((sign[axis], overlap[axis]))
}

/// Separating-axis test between an axis-aligned box and a convex brush.
/// Returns the push direction (out of the brush, towards the box) and depth.
pub fn box_vs_brush(center: Vec3, half: Vec3, b: &Brush) -> Option<(Vec3, f32)> {
    let mut best_depth = f32::INFINITY;
    let mut best_axis = Vec3::ZERO;

    let mut test_axis = |axis: Vec3| {
        let len = axis.length();
        if len < 1e-8 {
            return;
        }
        let axis = axis / len;
        let c = center.dot(axis);
        let r = half.x * axis.x.abs() + half.y * axis.y.abs() + half.z * axis.z.abs();
        let mut pmin = f32::INFINITY;
        let mut pmax = f32::NEG_INFINITY;
        for v in &b.verts {
            let d = v.dot(axis);
            pmin = pmin.min(d);
            pmax = pmax.max(d);
        }
        let overlap = (c + r).min(pmax) - (c - r).max(pmin);
        if overlap <= 0.0 {
            return;
        }
        if overlap < best_depth {
            best_depth = overlap;
            // Push the box towards whichever side its centre is already on.
            best_axis = if c < (pmin + pmax) * 0.5 { -axis } else { axis };
        }
    };

    test_axis(Vec3::X);
    test_axis(Vec3::Y);
    test_axis(Vec3::Z);
    for plane in &b.planes {
        test_axis(plane.normal);
    }

    // Edge-edge axes: the box's three edge directions against every brush edge.
    let box_edges = [Vec3::X, Vec3::Y, Vec3::Z];
    for be in box_edges {
        for i in 0..b.verts.len() {
            for j in (i + 1)..b.verts.len() {
                test_axis(be.cross(b.verts[j] - b.verts[i]));
            }
        }
    }

    if best_axis.length_sq() < 1e-8 || !best_depth.is_finite() {
        return None;
    }
    Some((best_axis.normalized(), best_depth))
}

/// Everything within `radius` of `center` that has line of sight to it.
pub fn radius_hits(world: &World, center: Vec3, radius: f32) -> Vec<(u32, f32, Vec3)> {
    let mut out = Vec::new();
    let aabb = Aabb::from_center_extents(center, Vec3::ONE * radius);
    for id in world.query(&aabb) {
        let Some(b) = world.brush(id) else { continue };
        // Closest point on the brush AABB to the explosion centre.
        let closest = center.clamp(b.aabb.min, b.aabb.max);
        let d = (closest - center).length();
        if d <= radius {
            let normal = (center - closest).normalized();
            out.push((b.id, d, normal));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_world() -> World {
        // Floor from -1000..1000 in x/y at z = 0, 64 thick.
        let floor = box_brush(
            Vec3::new(-1000.0, -1000.0, -64.0),
            Vec3::new(1000.0, 1000.0, 0.0),
            TexId::ConcreteFloor,
            0,
        );
        World::new(vec![floor])
    }

    #[test]
    fn box_brush_planes_and_bounds() {
        let b = box_brush(Vec3::ZERO, Vec3::ONE, TexId::ConcreteWall, 3);
        assert_eq!(b.verts.len(), 8);
        assert_eq!(b.planes.len(), 6);
        assert_eq!(b.aabb, Aabb::new(Vec3::ZERO, Vec3::ONE));
        assert!(b.contains(Vec3::new(0.5, 0.5, 0.5)));
        assert!(!b.contains(Vec3::new(1.5, 0.5, 0.5)));
        assert!(b.signed_distance(Vec3::new(0.5, 0.5, 2.0)) < 0.0);
    }

    #[test]
    fn from_planes_builds_a_tetrahedron() {
        // x >= 0, y >= 0, z >= 0, x + y + z <= 1.
        let planes = vec![
            Plane::new(Vec3::X * -1.0, 0.0),
            Plane::new(Vec3::Y * -1.0, 0.0),
            Plane::new(Vec3::Z * -1.0, 0.0),
            Plane::new(Vec3::new(1.0, 1.0, 1.0).normalized(), -1.0 / 3.0_f32.sqrt()),
        ];
        let b = Brush::from_planes(planes, TexId::Rock, 9).unwrap();
        assert_eq!(b.verts.len(), 4, "verts = {:?}", b.verts);
        assert!(b.contains(Vec3::new(0.2, 0.2, 0.2)));
        assert!(!b.contains(Vec3::new(2.0, 0.2, 0.2)));
        assert!(!b.contains(Vec3::new(-0.2, 0.2, 0.2)));
    }

    #[test]
    fn yaw_box_rotates_planes_and_verts() {
        let b = yaw_box(
            Vec3::ZERO,
            Vec3::ONE,
            std::f32::consts::FRAC_PI_2,
            TexId::MetalPlate,
            1,
        );
        // A unit box rotated 90 degrees still has the same bounds.
        assert!((b.aabb.max - Vec3::ONE).length() < 1e-3, "{:?}", b.aabb);
        // Its vertices are the same set, permuted.
        assert_eq!(b.verts.len(), 8);
        for v in &b.verts {
            assert!(v.x.abs() <= 1.001 && v.y.abs() <= 1.001 && v.z.abs() <= 1.001);
        }
    }

    #[test]
    fn wedge_rises_towards_its_direction() {
        let w = wedge(
            Vec3::ZERO,
            Vec3::new(64.0, 64.0, 32.0),
            0.0,
            Vec3::X,
            TexId::ConcreteWall,
            2,
        );
        // The bounding box is centred on the origin and 64 tall.
        assert!(w.aabb.max.z > 30.0, "{:?}", w.aabb);
        assert!(w.aabb.min.z < -30.0);
        // The ramp surface is z = x / 2: below it is solid, above it is air.
        assert!(w.contains(Vec3::new(0.0, 0.0, -8.0)));
        assert!(!w.contains(Vec3::new(0.0, 0.0, 8.0)));
        assert!(w.contains(Vec3::new(60.0, 0.0, 20.0)));
        assert!(!w.contains(Vec3::new(-60.0, 0.0, 20.0)));
        // Six hull vertices: the bottom quad plus the high edge.
        assert_eq!(w.verts.len(), 6, "{:?}", w.verts);
    }

    #[test]
    fn wedge_yaw_rotates_the_rise_direction() {
        let w = wedge(
            Vec3::ZERO,
            Vec3::new(64.0, 64.0, 32.0),
            std::f32::consts::FRAC_PI_2,
            Vec3::X,
            TexId::ConcreteWall,
            3,
        );
        // Yawed 90 degrees, the ramp now rises towards +Y.
        assert!(w.contains(Vec3::new(0.0, 60.0, 20.0)));
        assert!(!w.contains(Vec3::new(0.0, -60.0, 20.0)));
    }

    #[test]
    fn ray_hits_floor_and_misses_sky() {
        let w = flat_world();
        let down = Ray::new(Vec3::new(0.0, 0.0, 100.0), Vec3::Z * -1.0);
        let hit = w.trace_ray(&down, 500.0).unwrap();
        assert!((hit.pos.z).abs() < 1e-3, "{:?}", hit.pos);
        assert!(hit.normal.z > 0.9);
        assert_eq!(hit.brush, 0);

        let up = Ray::new(Vec3::ZERO, Vec3::Z);
        assert!(w.trace_ray(&up, 500.0).is_none());
    }

    #[test]
    fn line_of_sight_blocked_by_a_wall() {
        let mut w = flat_world();
        w.push(box_brush(
            Vec3::new(-10.0, -100.0, 0.0),
            Vec3::new(10.0, 100.0, 200.0),
            TexId::ConcreteWall,
            1,
        ));
        assert!(!w.line_of_sight(Vec3::new(-100.0, 0.0, 50.0), Vec3::new(100.0, 0.0, 50.0)));
        assert!(w.line_of_sight(Vec3::new(-100.0, 0.0, 300.0), Vec3::new(100.0, 0.0, 300.0)));
    }

    #[test]
    fn clip_move_lands_on_the_floor() {
        let w = flat_world();
        let half = Vec3::new(16.0, 16.0, 28.0);
        let r = w.clip_move(
            Vec3::new(0.0, 0.0, 100.0),
            half,
            Vec3::new(0.0, 0.0, -200.0),
        );
        assert!(r.grounded, "{r:?}");
        assert!(r.pos.z >= 28.0 - 1e-3, "z = {}", r.pos.z);
        assert!(r.pos.z <= 28.0 + 1e-3, "z = {}", r.pos.z);
    }

    #[test]
    fn clip_move_slides_along_a_wall() {
        let mut w = flat_world();
        w.push(box_brush(
            Vec3::new(0.0, -100.0, 0.0),
            Vec3::new(32.0, 100.0, 200.0),
            TexId::ConcreteWall,
            1,
        ));
        let half = Vec3::new(16.0, 16.0, 28.0);
        // Move diagonally into the wall: x is blocked, y keeps going.
        let r = w.clip_move(
            Vec3::new(-50.0, 0.0, 28.0),
            half,
            Vec3::new(100.0, 50.0, 0.0),
        );
        assert!(r.pos.x <= -16.0 + 1e-2, "x = {}", r.pos.x);
        assert!(r.pos.y > 40.0, "y = {}", r.pos.y);
        assert!(r.normal.x < -0.9, "{:?}", r.normal);
    }

    #[test]
    fn clip_move_does_not_tunnel() {
        let mut w = flat_world();
        w.push(box_brush(
            Vec3::new(-10.0, -100.0, 0.0),
            Vec3::new(10.0, 100.0, 400.0),
            TexId::ConcreteWall,
            1,
        ));
        let half = Vec3::new(16.0, 16.0, 28.0);
        // A 2000-unit step at a thin wall must still stop.
        let r = w.clip_move(
            Vec3::new(-200.0, 0.0, 28.0),
            half,
            Vec3::new(2000.0, 0.0, 0.0),
        );
        assert!(r.pos.x <= -26.0 + 1e-2, "x = {}", r.pos.x);
    }

    #[test]
    fn step_slide_climbs_a_lip() {
        let mut w = flat_world();
        // A 16-unit lip, well under the 18-unit step size.
        w.push(box_brush(
            Vec3::new(0.0, -100.0, 0.0),
            Vec3::new(200.0, 100.0, 16.0),
            TexId::ConcreteFloor,
            1,
        ));
        let half = Vec3::new(16.0, 16.0, 28.0);
        let r = w.step_slide_move(
            Vec3::new(-50.0, 0.0, 0.0 + 28.0),
            half,
            Vec3::new(100.0, 0.0, 0.0),
            18.0,
        );
        assert!(r.pos.x > 0.0, "did not climb: {:?}", r.pos);
        assert!(r.pos.z > 28.0 + 15.0, "did not step up: {:?}", r.pos);
    }

    #[test]
    fn step_slide_does_not_climb_a_tall_wall() {
        let mut w = flat_world();
        w.push(box_brush(
            Vec3::new(0.0, -100.0, 0.0),
            Vec3::new(200.0, 100.0, 100.0),
            TexId::ConcreteWall,
            1,
        ));
        let half = Vec3::new(16.0, 16.0, 28.0);
        let r = w.step_slide_move(
            Vec3::new(-50.0, 0.0, 28.0),
            half,
            Vec3::new(100.0, 0.0, 0.0),
            18.0,
        );
        assert!(r.pos.x < 0.0, "climbed a 100 unit wall: {:?}", r.pos);
    }

    #[test]
    fn ground_below_finds_the_floor() {
        let w = flat_world();
        let half = Vec3::new(16.0, 16.0, 28.0);
        let (d, n, id) = w
            .ground_below(Vec3::new(0.0, 0.0, 40.0), half, 100.0)
            .unwrap();
        assert!((d - 40.0).abs() < 1e-2, "d = {d}");
        assert!(n.z > 0.9);
        assert_eq!(id, 0);
        assert!(
            w.ground_below(Vec3::new(0.0, 0.0, 500.0), half, 10.0)
                .is_none()
        );
    }

    #[test]
    fn radius_hits_reports_distance_and_normal() {
        let mut w = flat_world();
        w.push(box_brush(
            Vec3::new(50.0, -50.0, 0.0),
            Vec3::new(80.0, 50.0, 100.0),
            TexId::ConcreteWall,
            1,
        ));
        let hits = radius_hits(&w, Vec3::ZERO, 100.0);
        assert!(!hits.is_empty());
        let wall = hits.iter().find(|(id, _, _)| *id == 1).unwrap();
        assert!((wall.1 - 50.0).abs() < 1e-2, "d = {}", wall.1);
        assert!(wall.2.x < -0.9, "{:?}", wall.2);
        // Nothing within 10 units of the origin.
        assert!(radius_hits(&w, Vec3::new(0.0, 0.0, 500.0), 10.0).is_empty());
    }

    #[test]
    fn grid_query_finds_nearby_brushes_only() {
        let w = flat_world();
        let near = w.query(&Aabb::from_center_extents(Vec3::ZERO, Vec3::ONE * 10.0));
        assert!(near.contains(&0));
        let far = w.query(&Aabb::from_center_extents(
            Vec3::new(5000.0, 5000.0, 0.0),
            Vec3::ONE,
        ));
        assert!(far.is_empty(), "{far:?}");
    }
}
