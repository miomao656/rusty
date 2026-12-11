//! The 3D viewport: the engine's own wgpu surface embedded in an egui panel.
//!
//! The viewport owns an orbit camera (middle-mouse orbit/pan, wheel zoom, WASD
//! fly when focused), builds the engine's [`SceneView`] from the scene graph —
//! ground grid, gizmos, selection highlight and every node's mesh — renders it
//! into the editor's viewport texture, and paints that texture into the panel.
//! Gizmo dragging picks the axis under the cursor and writes the drag back to
//! the selected node's transform through [`crate::scene_ops`].

use rusty::Engine;
use rusty::asset::texture::TexId;
use rusty::ecs::Entity;
use rusty::math::{Mat4, Vec3};
use rusty::render::Material;
use rusty::render::Renderer;
use rusty::render::backend::Camera as EngineCamera;
use rusty::render::mesh::{GpuMesh, MeshBuilder};
use rusty::render::renderer::{Draw, PointLightGpu, SceneView};
use rusty::scene::SceneGraph;

use crate::gizmo::{
    self, GizmoAxis, GizmoDrag, GizmoMode, grid_mesh, rotate_gizmo_mesh, scale_gizmo_mesh,
    translate_gizmo_mesh, wireframe_cube_mesh,
};

/// How far the gizmo arms reach, in world units at unit scale.
pub const GIZMO_LENGTH: f32 = 1.5;
/// The thickness of gizmo arms and grid lines.
pub const GIZMO_THICKNESS: f32 = 0.06;
/// The half-size of the ground grid, in units.
pub const GRID_EXTENT: i32 = 50;

/// An orbit camera around a target point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitCamera {
    /// The point the camera orbits.
    pub target: Vec3,
    /// The distance from the target to the eye.
    pub distance: f32,
    /// Yaw in radians, 0 looking along +X.
    pub yaw: f32,
    /// Pitch in radians, clamped to just under straight up/down.
    pub pitch: f32,
    /// The vertical field of view in radians.
    pub fov_y: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            distance: 12.0,
            yaw: -0.6,
            pitch: -0.4,
            fov_y: 60.0f32.to_radians(),
        }
    }
}

impl OrbitCamera {
    /// The view direction unit vector.
    #[must_use]
    pub fn dir(&self) -> Vec3 {
        Vec3::from_angles(self.yaw, self.pitch)
    }

    /// The eye position: back from the target along the view direction.
    #[must_use]
    pub fn eye(&self) -> Vec3 {
        self.target - self.dir() * self.distance
    }

    /// The camera's right vector on the screen-horizontal plane, matching the
    /// view matrix built by `Mat4::look_at` with an up of +Z: `dir × Z`.
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.dir().cross(Vec3::Z).normalized()
    }

    /// Convert to the engine's first-person camera for the given aspect.
    #[must_use]
    pub fn to_engine_camera(&self, aspect: f32) -> EngineCamera {
        EngineCamera::new(self.eye(), self.yaw, self.pitch, aspect)
    }

    /// Orbit by a yaw/pitch delta, clamping the pitch.
    pub fn orbit(&mut self, dyaw: f32, dpitch: f32) {
        self.yaw += dyaw;
        self.pitch = (self.pitch + dpitch).clamp(-1.5, 1.5);
    }

    /// Pan the target along the camera's right and up vectors.
    pub fn pan(&mut self, right: f32, up: f32) {
        let r = self.right();
        let u = r.cross(self.dir()).normalized();
        self.target = self.target + r * right + u * up;
    }

    /// Zoom by scaling the distance, clamped to a sane range.
    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(0.1, 5000.0);
    }

    /// Fly the target (and thus the eye) along the camera basis.
    pub fn fly(&mut self, forward: f32, right: f32, up: f32) {
        let f = self.dir();
        let r = self.right();
        let u = r.cross(f).normalized();
        self.target = self.target + f * forward + r * right + u * up;
    }
}

/// The GPU resources the viewport uploads once and then reuses: the grid, the
/// three gizmo modes, the selection wireframe and a unit cube, plus the
/// materials they are drawn with.
#[derive(Default)]
pub struct ViewportGfx {
    /// True once the meshes and materials have been uploaded.
    pub built: bool,
    /// The ground grid mesh index.
    pub grid_mesh: u32,
    /// The translate gizmo mesh index.
    pub translate_mesh: u32,
    /// The rotate gizmo mesh index.
    pub rotate_mesh: u32,
    /// The scale gizmo mesh index.
    pub scale_mesh: u32,
    /// The selection wireframe mesh index.
    pub wire_mesh: u32,
    /// The unit cube mesh index, used for nodes without a mesh.
    pub cube_mesh: u32,
    /// The grid material index.
    pub grid_mat: u32,
    /// The X-axis material index.
    pub axis_x_mat: u32,
    /// The Y-axis material index.
    pub axis_y_mat: u32,
    /// The Z-axis material index.
    pub axis_z_mat: u32,
    /// The selection material index.
    pub select_mat: u32,
    /// The default textured material index for scene meshes.
    pub mesh_mat: u32,
}

impl ViewportGfx {
    /// Upload the grid, gizmo, wireframe and cube meshes and their materials if
    /// they have not been built yet.
    pub fn ensure(&mut self, renderer: &mut Renderer) {
        if self.built {
            return;
        }
        let device = renderer.gpu.device.clone();
        self.grid_mesh = renderer.add_mesh(GpuMesh::new(
            &device,
            &grid_mesh(GRID_EXTENT, GIZMO_THICKNESS),
        ));
        self.translate_mesh = renderer.add_mesh(GpuMesh::new(
            &device,
            &translate_gizmo_mesh(GIZMO_LENGTH, GIZMO_THICKNESS),
        ));
        self.rotate_mesh = renderer.add_mesh(GpuMesh::new(
            &device,
            &rotate_gizmo_mesh(GIZMO_LENGTH, GIZMO_THICKNESS, 48),
        ));
        self.scale_mesh = renderer.add_mesh(GpuMesh::new(
            &device,
            &scale_gizmo_mesh(GIZMO_LENGTH, GIZMO_THICKNESS * 1.5),
        ));
        self.wire_mesh = renderer.add_mesh(GpuMesh::new(
            &device,
            &wireframe_cube_mesh(GIZMO_THICKNESS * 0.5),
        ));
        self.cube_mesh = renderer.add_mesh(GpuMesh::new(&device, &unit_cube_mesh()));

        self.grid_mat = renderer.add_material(
            Material::new(TexId::ConcreteFloor)
                .tinted([0.5, 0.52, 0.55, 1.0])
                .glow(0.15),
        );
        self.axis_x_mat = renderer.add_material(
            Material::new(TexId::MetalPlate)
                .tinted([1.0, 0.3, 0.3, 1.0])
                .glow(0.6),
        );
        self.axis_y_mat = renderer.add_material(
            Material::new(TexId::MetalPlate)
                .tinted([0.35, 1.0, 0.35, 1.0])
                .glow(0.6),
        );
        self.axis_z_mat = renderer.add_material(
            Material::new(TexId::MetalPlate)
                .tinted([0.4, 0.6, 1.0, 1.0])
                .glow(0.6),
        );
        self.select_mat = renderer.add_material(
            Material::new(TexId::MetalPlate)
                .tinted([1.0, 0.9, 0.2, 1.0])
                .glow(0.8),
        );
        self.mesh_mat = renderer.add_material(Material::new(TexId::ConcreteWall));
        self.built = true;
    }
}

/// A unit cube mesh for the exporter fallback and meshless nodes.
fn unit_cube_mesh() -> MeshBuilder {
    let mut mb = MeshBuilder::new();
    mb.box_at(Vec3::ZERO, Vec3::new(0.5, 0.5, 0.5));
    mb
}

/// The viewport's live state: camera, gizmo mode and drag, overlays and playback.
pub struct Viewport {
    /// The orbit camera.
    pub camera: OrbitCamera,
    /// The active gizmo mode.
    pub mode: GizmoMode,
    /// The live gizmo drag, when one is in progress.
    pub drag: Option<GizmoDrag>,
    /// True when the grid is drawn.
    pub show_grid: bool,
    /// True when gizmos are drawn.
    pub show_gizmos: bool,
    /// True when overlays (bounding boxes, light radii, frustums) are drawn.
    pub show_overlays: bool,
    /// True when the wireframe selection box is drawn.
    pub show_wireframe: bool,
    /// True when the axis triad is drawn in the corner.
    pub show_triad: bool,
    /// True when WASD flies the camera.
    pub fly_mode: bool,
    /// The GPU resources.
    pub gfx: ViewportGfx,
    /// The time scale driven by the playback slider, 0 pauses.
    pub time_scale: f32,
    /// True while the simulation is playing.
    pub playing: bool,
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            camera: OrbitCamera::default(),
            mode: GizmoMode::Translate,
            drag: None,
            show_grid: true,
            show_gizmos: true,
            show_overlays: true,
            show_wireframe: true,
            show_triad: true,
            fly_mode: false,
            gfx: ViewportGfx::default(),
            time_scale: 1.0,
            playing: true,
        }
    }
}

impl Viewport {
    /// Build the engine's [`SceneView`] for this frame from the engine's scene,
    /// world and camera, drawing the grid, gizmos, selection and node meshes.
    pub fn build_scene_view(&mut self, engine: &mut Engine, selected: Option<Entity>) -> SceneView {
        self.gfx.ensure(&mut engine.renderer);
        let gfx = &self.gfx;
        let scene = &engine.scene;
        let mut draws: Vec<Draw> = Vec::new();
        let mut lights: Vec<PointLightGpu> = Vec::new();

        // Ground grid.
        if self.show_grid {
            draws.push(Draw {
                mesh: gfx.grid_mesh,
                material: gfx.grid_mat,
                model: Mat4::IDENTITY,
            });
        }

        // A draw per visible scene node, using its world transform. Nodes with a
        // MeshHandle draw the shared unit cube scaled by the handle; the editor's
        // mesh geometry is uploaded by the content browser when a mesh is spawned.
        for node in scene.nodes() {
            if !scene.visible(node) {
                continue;
            }
            let model = scene.world_transform(node);
            draws.push(Draw {
                mesh: gfx.cube_mesh,
                material: gfx.mesh_mat,
                model,
            });
            // Point lights from Light components.
            if let Some(ron) = scene.component(node, "Light")
                && let Some(light) = parse_light(&ron)
            {
                let pos = model.transform_point(Vec3::ZERO);
                lights.push(PointLightGpu {
                    position: pos,
                    radius: light.2,
                    color: light.0,
                    intensity: light.1,
                });
            }
        }

        // Selection highlight and gizmo, at the selected node's world position.
        if let Some(entity) = selected
            && scene.contains(entity)
        {
            let center = scene.world_transform(entity).transform_point(Vec3::ZERO);
            let scale = scene.world_transform(entity);
            let sx = Vec3::new(scale.m[0], scale.m[1], scale.m[2]).length();
            let sy = Vec3::new(scale.m[4], scale.m[5], scale.m[6]).length();
            let sz = Vec3::new(scale.m[8], scale.m[9], scale.m[10]).length();
            let box_scale = Vec3::new(sx, sy, sz) * 1.05 + Vec3::new(0.1, 0.1, 0.1);

            if self.show_wireframe {
                draws.push(Draw {
                    mesh: gfx.wire_mesh,
                    material: gfx.select_mat,
                    model: Mat4::translation(center) * Mat4::scaling(box_scale),
                });
            }
            if self.show_gizmos {
                let gizmo_scale = self.camera.distance.mul_add(0.02, GIZMO_LENGTH * 0.5);
                let model = Mat4::translation(center)
                    * Mat4::scaling(Vec3::new(gizmo_scale, gizmo_scale, gizmo_scale));
                let mesh = match self.mode {
                    GizmoMode::Translate => gfx.translate_mesh,
                    GizmoMode::Rotate => gfx.rotate_mesh,
                    GizmoMode::Scale => gfx.scale_mesh,
                };
                // Draw the gizmo once per axis colour so each arm is tinted.
                draws.push(Draw {
                    mesh,
                    material: gfx.axis_x_mat,
                    model,
                });
                draws.push(Draw {
                    mesh,
                    material: gfx.axis_y_mat,
                    model,
                });
                draws.push(Draw {
                    mesh,
                    material: gfx.axis_z_mat,
                    model,
                });
            }
        }

        let aspect = engine.width as f32 / engine.height as f32;
        SceneView {
            camera: self.camera.to_engine_camera(aspect),
            sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
            fog_color: [0.42, 0.46, 0.52],
            fog_density: 0.00011,
            draws: draws.clone(),
            shadow_draws: draws,
            lights,
            time: engine.clock.elapsed(),
        }
    }
}

/// Parse a Light component RON of the form
/// `(kind: Point, color: (r, g, b), intensity: I, radius: R)` into
/// `(color, intensity, radius)`.
fn parse_light(ron: &str) -> Option<([f32; 3], f32, f32)> {
    let color = parse_vec3_field(ron, "color")?;
    let intensity = parse_f32_field(ron, "intensity")?;
    let radius = parse_f32_field(ron, "radius")?;
    Some((color, intensity, radius))
}

/// Read a float field out of a `(key: value, ...)` RON tuple.
fn parse_f32_field(ron: &str, key: &str) -> Option<f32> {
    let start = ron.find(key)? + key.len();
    let rest = &ron[start..];
    let colon = rest.find(':')?;
    let after = &rest[colon + 1..];
    let end = after.find([',', ')']).unwrap_or(after.len());
    after[..end].trim().parse::<f32>().ok()
}

/// Read a `(x, y, z)` vector field out of a `(key: (x, y, z), ...)` RON tuple.
fn parse_vec3_field(ron: &str, key: &str) -> Option<[f32; 3]> {
    let start = ron.find(key)? + key.len();
    let rest = &ron[start..];
    let open = rest.find('(')?;
    let close = rest[open..].find(')')? + open;
    let inner = &rest[open + 1..close];
    let mut parts = inner.split(',');
    let x: f32 = parts.next()?.trim().parse().ok()?;
    let y: f32 = parts.next()?.trim().parse().ok()?;
    let z: f32 = parts.next()?.trim().parse().ok()?;
    Some([x, y, z])
}

/// Project a world point to screen space, returning `None` when behind the eye.
///
/// `rect` is the viewport panel's rectangle in points; the result is in the same
/// point space.
#[must_use]
pub fn project(point: Vec3, view_proj: &Mat4, rect: egui::Rect) -> Option<egui::Pos2> {
    let clip = view_proj.transform_point4(point);
    if clip.w <= 1e-6 {
        return None;
    }
    let ndc_x = clip.x / clip.w;
    let ndc_y = clip.y / clip.w;
    let x = ndc_x.mul_add(0.5, 0.5).mul_add(rect.width(), rect.min.x);
    // NDC y is up; screen y is down.
    let y = ndc_y.mul_add(-0.5, 0.5).mul_add(rect.height(), rect.min.y);
    Some(egui::pos2(x, y))
}

/// Pick the gizmo axis whose screen-space arm is closest to `cursor`, within
/// `threshold` points. Returns `None` when no arm is close enough.
#[must_use]
pub fn pick_gizmo_axis(
    cursor: egui::Pos2,
    center_screen: egui::Pos2,
    view_proj: &Mat4,
    rect: egui::Rect,
    threshold: f32,
) -> Option<GizmoAxis> {
    let mut best: Option<(GizmoAxis, f32)> = None;
    for axis in GizmoAxis::ALL {
        let tip_world = axis.unit() * GIZMO_LENGTH;
        let Some(tip_screen) = project(tip_world, view_proj, rect) else {
            continue;
        };
        // The arm runs from the centre to the tip; measure the distance from the
        // cursor to that segment in screen space.
        let d = point_segment_distance(cursor, center_screen, tip_screen);
        if d < threshold && best.is_none_or(|(_, b)| d < b) {
            best = Some((axis, d));
        }
    }
    best.map(|(axis, _)| axis)
}

/// The distance from `p` to the segment `a`–`b` in 2D.
fn point_segment_distance(p: egui::Pos2, a: egui::Pos2, b: egui::Pos2) -> f32 {
    let ab = egui::vec2(b.x - a.x, b.y - a.y);
    let ap = egui::vec2(p.x - a.x, p.y - a.y);
    let len_sq = ab.y.mul_add(ab.y, ab.x * ab.x);
    if len_sq < 1e-6 {
        return ap.x.hypot(ap.y);
    }
    let t = ap.y.mul_add(ab.y, ap.x * ab.x) / len_sq;
    let t = t.clamp(0.0, 1.0);
    let closest = egui::pos2(ab.x.mul_add(t, a.x), ab.y.mul_add(t, a.y));
    (p.x - closest.x).hypot(p.y - closest.y)
}

/// Convert a screen-space drag delta to a world-space delta, scaled so that one
/// viewport height spans the same world distance the camera sees at `distance`.
///
/// Screen +x maps to the camera's right vector and screen +y (down) maps to the
/// camera's up vector negated. The caller projects the result onto the gizmo axis
/// with [`gizmo::gizmo_translate_delta`].
#[must_use]
pub fn screen_drag_to_world(
    delta: egui::Vec2,
    rect: egui::Rect,
    distance: f32,
    right: Vec3,
    up: Vec3,
    fov_y: f32,
) -> Vec3 {
    // One viewport height spans 2 * distance * tan(fov/2) world units at the
    // target plane, so one point is that divided by the panel's height in points.
    let world_per_point = (2.0 * distance * (fov_y * 0.5).tan()) / rect.height().max(1.0);
    right * (delta.x * world_per_point) + up * (-delta.y * world_per_point)
}

/// Apply the live gizmo drag to the scene, writing the result directly to the
/// node's transform without touching the undo stack.
///
/// The drag is computed from the values captured at press (`GizmoDrag`'s
/// start fields), so every frame writes an absolute value, never an
/// accumulation. The caller records ONE undo entry on release via
/// `scene_ops::record_move`/`record_rotate`/`record_scale` with the start and
/// final values — a per-frame command stack entry would consume the 200-entry
/// cap in a two-second drag.
pub fn apply_gizmo_drag(
    scene: &mut SceneGraph,
    drag: &GizmoDrag,
    world_delta: Vec3,
    angle: f32,
    scale_factor: f32,
) {
    match drag.mode {
        GizmoMode::Translate => {
            let delta = gizmo::gizmo_translate_delta(drag.axis, world_delta);
            scene.set_position(drag.entity, drag.start_position + delta);
        }
        GizmoMode::Rotate => {
            let rot = gizmo::rotate_about(drag.axis, angle);
            let new_rot = gizmo::quat_normalize(gizmo::quat_mul(rot, drag.start_rotation));
            scene.set_rotation(drag.entity, new_rot);
        }
        GizmoMode::Scale => {
            let axis = drag.axis.unit();
            let factor = Vec3::new(
                axis.x.mul_add(scale_factor - 1.0, 1.0),
                axis.y.mul_add(scale_factor - 1.0, 1.0),
                axis.z.mul_add(scale_factor - 1.0, 1.0),
            );
            let new_scale = Vec3::new(
                drag.start_scale.x * factor.x,
                drag.start_scale.y * factor.y,
                drag.start_scale.z * factor.z,
            );
            scene.set_scale(drag.entity, new_scale);
        }
    }
}
