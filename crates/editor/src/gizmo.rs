//! Viewport gizmos: translate arrows, rotate rings and scale cubes.
//!
//! The drag maths lives in pure functions so it can be tested without a GPU:
//! [`gizmo_translate_delta`] projects a screen drag onto the gizmo axis, and
//! [`apply_gizmo_drag`] writes the result back to a node's transform. The
//! geometry builders turn each mode into a [`MeshBuilder`] the viewport uploads
//! once and then draws at the selected node.

use rusty::ecs::Entity;
use rusty::math::Vec3;
use rusty::render::mesh::{MeshBuilder, Vertex};
use rusty::scene::SceneGraph;

/// Which gizmo is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GizmoMode {
    /// Three axis arrows that move the node.
    #[default]
    Translate,
    /// Three rings that rotate the node.
    Rotate,
    /// Three cubes that scale the node.
    Scale,
}

impl GizmoMode {
    /// The label shown in the viewport toolbar.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Translate => "Translate",
            Self::Rotate => "Rotate",
            Self::Scale => "Scale",
        }
    }
}

/// One gizmo axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GizmoAxis {
    /// The world X axis, drawn red.
    X,
    /// The world Y axis, drawn green.
    Y,
    /// The world Z axis, drawn blue.
    Z,
}

impl GizmoAxis {
    /// The unit vector the axis points along.
    #[must_use]
    pub const fn unit(self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
        }
    }

    /// All three axes, in X Y Z order.
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];
}

/// The live state of a gizmo drag.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GizmoDrag {
    /// The axis being dragged.
    pub axis: GizmoAxis,
    /// The mode active when the drag started.
    pub mode: GizmoMode,
    /// The node being dragged.
    pub entity: Entity,
    /// The node's transform when the drag started.
    pub start_position: Vec3,
    pub start_rotation: [f32; 4],
    pub start_scale: Vec3,
}

/// Project a world-space drag delta onto a gizmo axis.
///
/// Only the component of `drag` along the axis survives, so dragging the X
/// arrow of a translate gizmo moves the node on X and nothing else.
#[must_use]
pub fn gizmo_translate_delta(axis: GizmoAxis, drag: Vec3) -> Vec3 {
    let unit = axis.unit();
    unit * drag.dot(unit)
}

/// Apply a translate-gizmo drag to a node: add the axis-projected delta to the
/// node's position, leaving rotation and scale untouched.
pub fn apply_translate_drag(scene: &mut SceneGraph, entity: Entity, axis: GizmoAxis, drag: Vec3) {
    let start = scene.position(entity);
    let delta = gizmo_translate_delta(axis, drag);
    scene.set_position(entity, start + delta);
}

/// Rotate a quaternion by an angle (radians) about `axis`.
#[must_use]
pub fn rotate_about(axis: GizmoAxis, angle: f32) -> [f32; 4] {
    let half = angle * 0.5;
    let (s, c) = (half.sin(), half.cos());
    let u = axis.unit();
    [u.x * s, u.y * s, u.z * s, c]
}

/// Multiply two quaternions in x y z w order.
#[must_use]
pub fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        f32::mul_add(az, -by, f32::mul_add(ay, bz, f32::mul_add(ax, bw, aw * bx))),
        f32::mul_add(az, bx, f32::mul_add(ay, bw, f32::mul_add(ax, -bz, aw * by))),
        f32::mul_add(az, bw, f32::mul_add(ay, -bx, f32::mul_add(ax, by, aw * bz))),
        f32::mul_add(
            az,
            -bz,
            f32::mul_add(ay, -by, f32::mul_add(ax, -bx, aw * bw)),
        ),
    ]
}

/// Normalise a quaternion in x y z w order; a degenerate quaternion gives the
/// identity.
#[must_use]
pub fn quat_normalize(r: [f32; 4]) -> [f32; 4] {
    let norm = r[3]
        .mul_add(r[3], r[2].mul_add(r[2], r[1].mul_add(r[1], r[0] * r[0])))
        .sqrt();
    if norm < 1e-8 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    [r[0] / norm, r[1] / norm, r[2] / norm, r[3] / norm]
}

/// Build the translate gizmo: three axis arrows, each a shaft box plus a tip
/// pyramid, pointing along +X, +Y and +Z.
#[must_use]
pub fn translate_gizmo_mesh(length: f32, thickness: f32) -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    for axis in GizmoAxis::ALL {
        let u = axis.unit();
        let shaft_end = u * (length * 0.8);
        let tip = u * length;
        // Shaft: a thin box from the origin to 80% of the length.
        box_between(&mut mb, Vec3::ZERO, shaft_end, thickness);
        // Tip: a four-sided pyramid converging on the axis end.
        let side = perpendicular(u) * thickness * 2.0;
        let up = perpendicular(perpendicular(u)) * thickness * 2.0;
        let base = [
            shaft_end + side,
            shaft_end - side,
            shaft_end - up,
            shaft_end + up,
        ];
        for i in 0..4 {
            mb.triangle(
                Vertex::plain(base[i], u),
                Vertex::plain(base[(i + 1) % 4], u),
                Vertex::plain(tip, u),
            );
        }
    }
    mb
}

/// Build the rotate gizmo: three rings, one per axis, each a circle of thin
/// boxes lying in the plane perpendicular to that axis.
#[must_use]
pub fn rotate_gizmo_mesh(radius: f32, thickness: f32, segments: usize) -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    for axis in GizmoAxis::ALL {
        let u = axis.unit();
        let a = perpendicular(u);
        let b = perpendicular(perpendicular(u));
        for i in 0..segments {
            let t0 = (i as f32 / segments as f32) * std::f32::consts::TAU;
            let t1 = ((i + 1) as f32 / segments as f32) * std::f32::consts::TAU;
            let p0 = (a * t0.cos() + b * t0.sin()) * radius;
            let p1 = (a * t1.cos() + b * t1.sin()) * radius;
            box_between(&mut mb, p0, p1, thickness);
        }
    }
    mb
}

/// Build the scale gizmo: three cubes sitting at the end of each axis.
#[must_use]
pub fn scale_gizmo_mesh(length: f32, cube: f32) -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    for axis in GizmoAxis::ALL {
        let u = axis.unit();
        let center = u * length;
        mb.box_at(center, Vec3::new(cube, cube, cube));
        // A short shaft connecting the cube back to the origin.
        box_between(&mut mb, Vec3::ZERO, center, cube * 0.4);
    }
    mb
}

/// A box stretched between two points, used for shafts and ring segments.
fn box_between(mb: &mut MeshBuilder, a: Vec3, b: Vec3, thickness: f32) {
    let dir = b - a;
    let len = dir.length();
    if len < 1e-6 {
        return;
    }
    let dir = dir / len;
    let side = perpendicular(dir) * thickness;
    let up = perpendicular(perpendicular(dir)) * thickness;
    // Eight corners of the stretched box.
    let c = [
        a + side + up,
        a - side + up,
        a - side - up,
        a + side - up,
        b + side + up,
        b - side + up,
        b - side - up,
        b + side - up,
    ];
    // Six faces as quads.
    let faces = [
        [0, 1, 5, 4],
        [3, 2, 6, 7],
        [0, 4, 7, 3],
        [1, 2, 6, 5],
        [0, 3, 2, 1],
        [4, 5, 6, 7],
    ];
    for [i, j, k, l] in faces {
        mb.quad(
            Vertex::plain(c[i], dir),
            Vertex::plain(c[j], dir),
            Vertex::plain(c[k], dir),
            Vertex::plain(c[l], dir),
        );
    }
}

/// A unit vector perpendicular to `v`.
fn perpendicular(v: Vec3) -> Vec3 {
    if v.x.abs() < 0.9 {
        v.cross(Vec3::X).normalized()
    } else {
        v.cross(Vec3::Y).normalized()
    }
}

/// The selection highlight: a wireframe unit cube drawn as twelve thin edge
/// boxes, scaled to the node's bounds by the caller's model matrix.
#[must_use]
pub fn wireframe_cube_mesh(thickness: f32) -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    let h = 0.5;
    let corners = [
        Vec3::new(-h, -h, -h),
        Vec3::new(h, -h, -h),
        Vec3::new(h, h, -h),
        Vec3::new(-h, h, -h),
        Vec3::new(-h, -h, h),
        Vec3::new(h, -h, h),
        Vec3::new(h, h, h),
        Vec3::new(-h, h, h),
    ];
    let edges = [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0], // bottom face
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4], // top face
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7], // verticals
    ];
    for [a, b] in edges {
        box_between(&mut mb, corners[a], corners[b], thickness);
    }
    mb
}

/// The ground grid: 1-unit lines across `extent` units, with every tenth line
/// drawn thicker. Built as thin quads in the XZ plane at y = 0.
#[must_use]
pub fn grid_mesh(extent: i32, thickness: f32) -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    let e = extent as f32;
    for i in -extent..=extent {
        let t = if i % 10 == 0 {
            thickness * 2.5
        } else {
            thickness
        };
        let c = i as f32;
        // Line along X at z = c.
        mb.quad(
            Vertex::plain(Vec3::new(-e, 0.0, c - t), Vec3::Y),
            Vertex::plain(Vec3::new(e, 0.0, c - t), Vec3::Y),
            Vertex::plain(Vec3::new(e, 0.0, c + t), Vec3::Y),
            Vertex::plain(Vec3::new(-e, 0.0, c + t), Vec3::Y),
        );
        // Line along Z at x = c.
        mb.quad(
            Vertex::plain(Vec3::new(c - t, 0.0, -e), Vec3::Y),
            Vertex::plain(Vec3::new(c + t, 0.0, -e), Vec3::Y),
            Vertex::plain(Vec3::new(c + t, 0.0, e), Vec3::Y),
            Vertex::plain(Vec3::new(c - t, 0.0, e), Vec3::Y),
        );
    }
    mb
}
