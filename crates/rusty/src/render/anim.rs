//! Skeletal animation and GPU skinning, with a CPU reference implementation.
//!
//! A [`Skeleton`] is a flat list of bones with parent indices;
//! [`Skeleton::world_matrices`] composes them root-first. An [`AnimClip`] holds
//! per-bone keyframe tracks and is sampled into a local matrix per bone by
//! [`AnimClip::sample`]; an [`Animator`] plays clips, cross-fades between two
//! of them, and hands the result to [`skin`], which is the CPU mirror of the
//! vertex shader's skinning stage.
//! [`skin`] is the oracle and stays untouched; [`GpuSkin`] is its compute
//! mirror (storage buffers, one invocation per vertex, proven component for
//! component against `skin()` in `tests/coverage_compute.rs`) whose output
//! buffer is also directly drawable: input and output share one 64-byte
//! record (pos/normal transformed by the pass, uv/tangent/colour copied
//! through; colour alpha reads 1.0 — see [`GpuSkin`]), and
//! `Renderer::add_skinned_mesh` draws that buffer through the renderer's
//! skinned pipelines with no CPU readback (`tests/
//! coverage_gpu_skinning_draw.rs`). Skinned draws bypass the cull's indirect
//! records and the mesh-shader path; wind and custom shaders are ignored for
//! them, the instanced queue does not support them, and the ray-tracing path
//! skips them (their CPU mirror is empty). Depth pre-pass and shadow draws
//! use the same skinned layout.
//!
//! Quaternions are stored as `[x, y, z, w]` throughout, matching glTF.

use crate::engine::Capabilities;
use crate::math::{Mat4, Vec3, lerp};
use crate::render::compute;
use crate::render::mesh::{SKIN_RECORD_FLOATS, SKIN_STRIDE, Vertex};
use bytemuck::{Pod, Zeroable};

/// Seconds a cross-fade takes.
const CROSSFADE_SECS: f32 = 0.25;

/// One bone: a name, its parent, and its transform relative to that parent.
#[derive(Clone, Debug, PartialEq)]
pub struct Bone {
    pub name: String,
    /// Index of the parent bone, or -1 for a root.
    pub parent: i32,
    pub local: Mat4,
}

/// A flat bone hierarchy.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skeleton {
    pub bones: Vec<Bone>,
}

impl Skeleton {
    pub fn new() -> Skeleton {
        Skeleton { bones: Vec::new() }
    }

    /// Append a bone and return its index.
    pub fn add_bone(&mut self, name: &str, parent: i32, local: Mat4) -> usize {
        self.bones.push(Bone {
            name: name.to_string(),
            parent,
            local,
        });
        self.bones.len() - 1
    }

    /// The bone at `i`.
    pub fn bone(&self, i: usize) -> Option<&Bone> {
        self.bones.get(i)
    }

    /// Every bone's transform in skeleton space, root first.
    ///
    /// A bone whose parent is not an earlier bone in the list is treated as a
    /// root, which keeps a malformed hierarchy from looping forever.
    pub fn world_matrices(&self) -> Vec<Mat4> {
        let mut world = vec![Mat4::IDENTITY; self.bones.len()];
        for (i, bone) in self.bones.iter().enumerate() {
            let parent = bone.parent;
            world[i] = if parent >= 0 && (parent as usize) < i {
                world[parent as usize] * bone.local
            } else {
                bone.local
            };
        }
        world
    }

    /// The index of the bone called `name`.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.bones.iter().position(|b| b.name == name)
    }
}

/// One keyframe: a bone's transform at a point in the clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keyframe {
    /// Seconds from the start of the clip.
    pub time: f32,
    pub translation: Vec3,
    /// Rotation as `[x, y, z, w]`.
    pub rotation: [f32; 4],
    pub scale: Vec3,
}

impl Keyframe {
    /// A keyframe with no rotation and unit scale.
    pub fn new(time: f32, translation: Vec3) -> Keyframe {
        Keyframe {
            time,
            translation,
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: Vec3::ONE,
        }
    }

    /// A keyframe at the identity transform.
    pub fn identity(time: f32) -> Keyframe {
        Keyframe::new(time, Vec3::ZERO)
    }
}

/// One bone's keyframe track inside a clip.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimTrack {
    /// Index of the bone this track drives.
    pub bone: usize,
    /// Keyframes in increasing `time` order.
    pub keyframes: Vec<Keyframe>,
}

/// A named animation: a duration plus one track per animated bone.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimClip {
    pub name: String,
    pub duration: f32,
    pub tracks: Vec<AnimTrack>,
}

impl AnimClip {
    pub fn new(name: &str, duration: f32) -> AnimClip {
        AnimClip {
            name: name.to_string(),
            duration,
            tracks: Vec::new(),
        }
    }

    /// Add a track for `bone`.
    pub fn add_track(&mut self, bone: usize, keyframes: Vec<Keyframe>) {
        self.tracks.push(AnimTrack { bone, keyframes });
    }

    /// Sample the clip at `time`, writing a local matrix per bone.
    ///
    /// `time` is clamped to `0..=duration`. Bones with no track are left
    /// untouched, so the caller decides what an unanimated bone holds.
    pub fn sample(&self, time: f32, out: &mut [Mat4]) {
        let t = if self.duration > 0.0 {
            time.clamp(0.0, self.duration)
        } else {
            time.max(0.0)
        };
        for track in &self.tracks {
            let Some(slot) = out.get_mut(track.bone) else {
                continue;
            };
            *slot = sample_track(track, t);
        }
    }
}

/// Interpolate one track at `t`, clamped to its first and last keyframe.
fn sample_track(track: &AnimTrack, t: f32) -> Mat4 {
    let frames = &track.keyframes;
    let Some(first) = frames.first() else {
        return Mat4::IDENTITY;
    };
    if frames.len() == 1 || t <= first.time {
        return compose(first);
    }
    let last = &frames[frames.len() - 1];
    if t >= last.time {
        return compose(last);
    }
    // The keyframes are in increasing time order, so a linear scan finds the
    // segment; clips are short enough that this is cheaper than a search.
    for i in 0..frames.len() - 1 {
        let a = &frames[i];
        let b = &frames[i + 1];
        if t >= a.time && t <= b.time {
            let span = b.time - a.time;
            let u = if span.abs() > 1e-6 {
                ((t - a.time) / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return compose_blend(a, b, u);
        }
    }
    compose(last)
}

/// Build the local matrix `T * R * S` for one keyframe.
fn compose(k: &Keyframe) -> Mat4 {
    Mat4::translation(k.translation) * quat_to_mat4(k.rotation) * Mat4::scaling(k.scale)
}

/// Build the interpolated local matrix between two keyframes.
fn compose_blend(a: &Keyframe, b: &Keyframe, u: f32) -> Mat4 {
    let translation = a.translation.lerp(b.translation, u);
    let scale = a.scale.lerp(b.scale, u);
    let rotation = slerp(a.rotation, b.rotation, u);
    Mat4::translation(translation) * quat_to_mat4(rotation) * Mat4::scaling(scale)
}

/// A unit quaternion as a rotation matrix. A zero quaternion is the identity.
fn quat_to_mat4(q: [f32; 4]) -> Mat4 {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let n = x * x + y * y + z * z + w * w;
    if n < 1e-8 {
        return Mat4::IDENTITY;
    }
    let s = 2.0 / n;
    let xx = x * (x * s);
    let xy = x * (y * s);
    let xz = x * (z * s);
    let yy = y * (y * s);
    let yz = y * (z * s);
    let zz = z * (z * s);
    let wx = w * (x * s);
    let wy = w * (y * s);
    let wz = w * (z * s);
    Mat4::new_cols(
        crate::math::Vec4::new(1.0 - yy - zz, xy + wz, xz - wy, 0.0),
        crate::math::Vec4::new(xy - wz, 1.0 - xx - zz, yz + wx, 0.0),
        crate::math::Vec4::new(xz + wy, yz - wx, 1.0 - xx - yy, 0.0),
        crate::math::Vec4::new(0.0, 0.0, 0.0, 1.0),
    )
}

/// Shortest-arc spherical interpolation between two quaternions.
fn slerp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    // Flip the second quaternion when it takes the long way round.
    let (bx, by, bz, bw) = if dot < 0.0 {
        (-b[0], -b[1], -b[2], -b[3])
    } else {
        (b[0], b[1], b[2], b[3])
    };
    if dot.abs() > 1.0 - 1e-6 {
        // Nearly parallel: a plain normalised lerp is stable enough.
        return normalise([
            a[0] + (bx - a[0]) * t,
            a[1] + (by - a[1]) * t,
            a[2] + (bz - a[2]) * t,
            a[3] + (bw - a[3]) * t,
        ]);
    }
    let theta = dot.acos();
    let sin_theta = theta.sin();
    // Spherical linear interpolation: q = (sin((1-t)*w) * a + sin(t*w) * b) / sin(w).
    let wa = ((1.0 - t) * theta).sin() / sin_theta;
    let wb = (t * theta).sin() / sin_theta;
    normalise([
        a[0] * wa + bx * wb,
        a[1] * wa + by * wb,
        a[2] * wa + bz * wb,
        a[3] * wa + bw * wb,
    ])
}

/// Normalise a quaternion, falling back to the identity for a zero one.
fn normalise(q: [f32; 4]) -> [f32; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n < 1e-8 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    }
}

/// Split a local matrix back into translation, rotation and scale, so two
/// sampled poses can be blended component-wise instead of matrix-wise.
fn decompose(m: &Mat4) -> (Vec3, [f32; 4], Vec3) {
    let translation = m.col(3).xyz();
    let c0 = m.col(0);
    let c1 = m.col(1);
    let c2 = m.col(2);
    let sx = Vec3::new(c0.x, c0.y, c0.z).length();
    let sy = Vec3::new(c1.x, c1.y, c1.z).length();
    let sz = Vec3::new(c2.x, c2.y, c2.z).length();
    let scale = Vec3::new(sx, sy, sz);
    let degenerate = sx < 1e-6 || sy < 1e-6 || sz < 1e-6;
    if degenerate {
        return (translation, [0.0, 0.0, 0.0, 1.0], scale);
    }
    let r0 = Vec3::new(c0.x / sx, c0.y / sx, c0.z / sx);
    let r1 = Vec3::new(c1.x / sy, c1.y / sy, c1.z / sy);
    let r2 = Vec3::new(c2.x / sz, c2.y / sz, c2.z / sz);

    let trace = r0.x + r1.y + r2.z;
    // Shoemake's matrix-to-quaternion, written against the column vectors r0,
    // r1, r2 of R = [r0 r1 r2]. Getting the sign of each term wrong here
    // yields the conjugate, i.e. the inverse rotation.
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            (r1.z - r2.y) / s,
            (r2.x - r0.z) / s,
            (r0.y - r1.x) / s,
            0.25 * s,
        ]
    } else if r0.x > r1.y && r0.x > r2.z {
        let s = (1.0 + r0.x - r1.y - r2.z).sqrt() * 2.0;
        [
            0.25 * s,
            (r1.x + r0.y) / s,
            (r2.x + r0.z) / s,
            (r1.z - r2.y) / s,
        ]
    } else if r1.y > r2.z {
        let s = (1.0 + r1.y - r0.x - r2.z).sqrt() * 2.0;
        [
            (r1.x + r0.y) / s,
            0.25 * s,
            (r2.y + r1.z) / s,
            (r2.x - r0.z) / s,
        ]
    } else {
        let s = (1.0 + r2.z - r0.x - r1.y).sqrt() * 2.0;
        [
            (r2.x + r0.z) / s,
            (r2.y + r1.z) / s,
            0.25 * s,
            (r0.y - r1.x) / s,
        ]
    };
    (translation, normalise(q), scale)
}

/// Recompose a decomposed pose.
fn recompose(translation: Vec3, rotation: [f32; 4], scale: Vec3) -> Mat4 {
    Mat4::translation(translation) * quat_to_mat4(rotation) * Mat4::scaling(scale)
}

/// A clip player: which clip is current, which is fading out, and where in the
/// clip the playhead is.
#[derive(Clone, Debug, PartialEq)]
pub struct Animator {
    pub clips: Vec<AnimClip>,
    /// Index of the clip being played.
    pub current: usize,
    /// Playhead in seconds.
    pub time: f32,
    /// Playback rate multiplier.
    pub speed: f32,
    /// False holds the current pose without advancing the playhead.
    pub playing: bool,
    /// Whether the playhead wraps at the end of the clip.
    pub loop_clip: bool,
    /// Cross-fade progress from `previous` to `current`: 0 is entirely the
    /// previous clip, 1 is entirely the current one.
    pub blend: f32,
    /// The clip fading out, or [`Animator::NO_CLIP`] when there is none.
    pub previous: usize,
}

impl Default for Animator {
    fn default() -> Self {
        Self::new()
    }
}

impl Animator {
    /// Sentinel for "no clip to cross-fade from".
    pub const NO_CLIP: usize = usize::MAX;

    pub fn new() -> Animator {
        Animator {
            clips: Vec::new(),
            current: 0,
            time: 0.0,
            speed: 1.0,
            playing: false,
            loop_clip: true,
            blend: 1.0,
            previous: Animator::NO_CLIP,
        }
    }

    /// Append a clip and return its index.
    pub fn add_clip(&mut self, clip: AnimClip) -> usize {
        self.clips.push(clip);
        self.clips.len() - 1
    }

    /// Start playing clip `index`, cross-fading from whatever was playing.
    ///
    /// The first play after construction has nothing to fade from, so it keeps
    /// `previous` at [`Animator::NO_CLIP`] and starts fully blended in.
    pub fn play(&mut self, index: usize) {
        if index >= self.clips.len() {
            return;
        }
        if index != self.current && self.playing {
            self.previous = self.current;
            self.blend = 0.0;
        }
        self.current = index;
        self.time = 0.0;
        self.playing = true;
    }

    /// Stop playing and drop any cross-fade, leaving the playhead where it is.
    pub fn stop(&mut self) {
        self.playing = false;
        self.previous = Animator::NO_CLIP;
        self.blend = 1.0;
    }

    /// Advance the playhead and the cross-fade by `dt`.
    pub fn step(&mut self, dt: f32) {
        if !self.playing || dt <= 0.0 {
            return;
        }
        let duration = self.duration();
        self.time += dt * self.speed;
        if self.loop_clip && duration > 0.0 {
            self.time = self.time.rem_euclid(duration);
        } else if duration > 0.0 {
            self.time = self.time.min(duration);
        }
        self.blend = (self.blend + dt / CROSSFADE_SECS).clamp(0.0, 1.0);
    }

    /// Sample the current clip (and blend with the previous one during a
    /// cross-fade) into a per-bone local matrix array.
    ///
    /// Bones no clip animates are left at the identity.
    pub fn pose(&self, out: &mut [Mat4]) {
        for m in out.iter_mut() {
            *m = Mat4::IDENTITY;
        }
        let Some(clip) = self.clips.get(self.current) else {
            return;
        };
        clip.sample(self.time, out);

        let fading =
            self.previous != Animator::NO_CLIP && self.previous != self.current && self.blend < 1.0;
        if !fading {
            return;
        }
        let Some(from) = self.clips.get(self.previous) else {
            return;
        };
        let mut scratch = vec![Mat4::IDENTITY; out.len()];
        from.sample(self.time, &mut scratch);
        for (slot, previous) in out.iter_mut().zip(scratch.iter()) {
            let (from_t, from_r, from_s) = decompose(previous);
            let (to_t, to_r, to_s) = decompose(slot);
            *slot = recompose(
                Vec3::new(
                    lerp(from_t.x, to_t.x, self.blend),
                    lerp(from_t.y, to_t.y, self.blend),
                    lerp(from_t.z, to_t.z, self.blend),
                ),
                slerp(from_r, to_r, self.blend),
                Vec3::new(
                    lerp(from_s.x, to_s.x, self.blend),
                    lerp(from_s.y, to_s.y, self.blend),
                    lerp(from_s.z, to_s.z, self.blend),
                ),
            );
        }
    }

    /// Length of the current clip in seconds.
    pub fn duration(&self) -> f32 {
        self.clips
            .get(self.current)
            .map(|c| c.duration)
            .unwrap_or(0.0)
    }
}

/// CPU skinning: transform each vertex by the blended bone matrices.
///
/// `weights[i]` names up to four bones and `weight_values[i]` their weights.
/// The weights of a vertex are normalised first, so a vertex split over two
/// bones still lands on the surface rather than halfway to the origin.
/// `out_pos` and `out_nrm` are resized to match `positions`.
pub fn skin(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    weights: &[[u32; 4]],
    weight_values: &[[f32; 4]],
    bones: &[Mat4],
    out_pos: &mut Vec<[f32; 3]>,
    out_nrm: &mut Vec<[f32; 3]>,
) {
    out_pos.clear();
    out_pos.resize(positions.len(), [0.0; 3]);
    out_nrm.clear();
    out_nrm.resize(positions.len(), [0.0; 3]);

    for i in 0..positions.len() {
        let p = Vec3::new(positions[i][0], positions[i][1], positions[i][2]);
        let n = normals
            .get(i)
            .map(|n| Vec3::new(n[0], n[1], n[2]))
            .unwrap_or(Vec3::Z);
        let indices = weights.get(i).copied().unwrap_or([0; 4]);
        let mut values = weight_values.get(i).copied().unwrap_or([0.0; 4]);

        // Normalise the weights over the bones that actually exist.
        let mut total = 0.0f32;
        for k in 0..4 {
            if (indices[k] as usize) < bones.len() {
                total += values[k];
            }
        }
        if total > 1e-6 {
            for v in values.iter_mut() {
                *v /= total;
            }
        } else {
            // No usable bone: the vertex keeps its rest position.
            out_pos[i] = [p.x, p.y, p.z];
            out_nrm[i] = [n.x, n.y, n.z];
            continue;
        }

        let mut blended = Mat4::ZERO;
        for k in 0..4 {
            let bone = indices[k] as usize;
            if bone >= bones.len() || values[k] == 0.0 {
                continue;
            }
            // Mat4 has no scalar multiply or add in `crate::math`, so the
            // weighted sum is accumulated element-wise.
            let weight = values[k];
            let bone_matrix = bones[bone];
            for element in 0..16 {
                blended.m[element] += bone_matrix.m[element] * weight;
            }
        }

        let skinned = blended.transform_point(p);
        let skinned_normal = blended.normal_matrix().transform_dir(n).normalized();
        out_pos[i] = [skinned.x, skinned.y, skinned.z];
        out_nrm[i] = [skinned_normal.x, skinned_normal.y, skinned_normal.z];
    }
}

/// The skin pass's uniform block: the vertex and bone counts the shader
/// bounds-checks against. 16 bytes, mirrored in `shaders/skin.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SkinUniform {
    vertex_count: u32,
    bone_count: u32,
    _pad: [u32; 2],
}

/// One vertex's skinning record, shared by the rest input and the skinned
/// output: four `vec4`s — `a` = (pos.xyz, 0), `b` = (normal.xyz, 0),
/// `c` = (uv.xy, tangent.xy), `d` = (tangent.z, colour.rgb). 64 bytes,
/// mirrored in WGSL (`SkinVertex`) and in
/// [`crate::render::mesh::skinned_vertex_layout`]. Colour alpha is not
/// carried: the skinned layout exposes colour as `Float32x3`, so the scene
/// shader's `vec4` colour reads alpha 1.0.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SkinVertex {
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    d: [f32; 4],
}

impl SkinVertex {
    /// Pack one vertex's attributes into the record: position and normal in
    /// `a`/`b` (w unused), uv and tangent split across `c`/`d`, colour rgb
    /// in `d` (alpha dropped — see the struct doc).
    fn pack(
        pos: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 2],
        tangent: [f32; 3],
        color_rgb: [f32; 3],
    ) -> SkinVertex {
        SkinVertex {
            a: [pos[0], pos[1], pos[2], 0.0],
            b: [normal[0], normal[1], normal[2], 0.0],
            c: [uv[0], uv[1], tangent[0], tangent[1]],
            d: [tangent[2], color_rgb[0], color_rgb[1], color_rgb[2]],
        }
    }
}

/// One vertex's skinning weights: four bone indices and four weight values,
/// the [`skin`] shapes interleaved per vertex. 32 bytes, mirrored in WGSL.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SkinWeights {
    indices: [u32; 4],
    values: [f32; 4],
}

/// GPU skinning: [`skin`] as a compute pass, and the first consumer of the
/// [`compute`] foundation besides the particle sim.
///
/// The buffers: the rest pose (the full 64-byte [`SkinVertex`] record — see
/// [`GpuSkin::set_rest`]), per-vertex bone indices and weights (the
/// [`skin`] shapes interleaved), the bone matrices as column-major `mat4x4`
/// (the flat layout [`Mat4`] stores), and the skinned vertices out in the
/// same record: the pass transforms pos/normal (`a`/`b`) and copies
/// uv/tangent/colour (`c`/`d`) through. The output buffer carries `VERTEX`
/// usage ([`GpuSkin::vertex_buffer`]), so the renderer draws it directly
/// through its skinned pipelines (`Renderer::add_skinned_mesh`) with no CPU
/// readback; [`GpuSkin::skin_into`] remains the readback seam into
/// [`crate::render::mesh::GpuMesh::update_vertices`]. Colour alpha is not
/// carried by the record — skinned vertices read alpha 1.0 in the scene
/// shader.
///
/// The arithmetic mirrors [`skin`] for step: weights normalised over the
/// bones that exist, the blend accumulated k-ascending, the position through
/// the homogeneous divide guard, the normal through the inverse transpose of
/// the blend and renormalised — so the equivalence test in
/// `tests/coverage_compute.rs` holds the two paths to 1e-4 per component
/// (the GPU may contract some mul+adds into FMAs).
///
/// The pass itself is the draw path's producer: call [`GpuSkin::skin`] after
/// uploading rest/weights/bones, then draw (via `add_skinned_mesh`); the
/// demo's banners use this path on compute-capable devices and fall back to
/// the CPU `skin()` + dynamic-mesh path otherwise. The walk/animation
/// examples keep the CPU reference path (documented).
pub struct GpuSkin {
    device: wgpu::Device,
    queue: wgpu::Queue,
    vertex_count: u32,
    bone_count: u32,
    workgroup: u32,
    input: wgpu::Buffer,
    weights: wgpu::Buffer,
    bones: wgpu::Buffer,
    output: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipeline: wgpu::ComputePipeline,
    /// Last readback snapshot; `None` once the pass has run again.
    cache: Option<Vec<u8>>,
}

impl GpuSkin {
    /// Build the pass for a mesh of `vertex_count` vertices and a skeleton
    /// of `bone_count` bones: buffers, bind group and pipeline. `caps`
    /// supplies the adapter workgroup maximum that
    /// [`compute::compute_workgroup_size`] clamps the shader's
    /// `@workgroup_size` with.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        caps: &Capabilities,
        vertex_count: u32,
        bone_count: u32,
    ) -> GpuSkin {
        let workgroup = compute::compute_workgroup_size(caps.max_compute_workgroup_size);
        let input =
            compute::storage_buffer(device, u64::from(vertex_count) * SKIN_STRIDE, "skin input");
        let weights = compute::storage_buffer(device, u64::from(vertex_count) * 32, "skin weights");
        let bones = compute::storage_buffer(device, u64::from(bone_count) * 64, "skin bones");
        // The output is a drawable vertex buffer as well as the compute
        // target: `VERTEX` rides along so `add_skinned_mesh` can bind it
        // straight into the scene pass (no CPU readback). Created directly
        // rather than through `storage_buffer`, which knows nothing of the
        // vertex usage; `COPY_SRC` stays for the readback seam.
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skin output"),
            size: (u64::from(vertex_count) * SKIN_STRIDE).max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let uniform = compute::uniform_buffer(device, 16, "skin counts");
        queue.write_buffer(
            &uniform,
            0,
            bytemuck::bytes_of(&SkinUniform {
                vertex_count,
                bone_count,
                _pad: [0; 2],
            }),
        );

        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("skin layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("skin pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skin bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: weights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bones.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        // The workgroup edge is baked into the source: `@workgroup_size` is
        // fixed at compile time and the adapter may cap it below 64.
        let source =
            include_str!("shaders/skin.wgsl").replace("@WORKGROUP_SIZE@", &workgroup.to_string());
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skin compute"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(source)),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("skin pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("skin"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        GpuSkin {
            device: device.clone(),
            queue: queue.clone(),
            vertex_count,
            bone_count,
            workgroup,
            input,
            weights,
            bones,
            output,
            bind_group,
            pipeline,
            cache: None,
        }
    }

    /// Upload the rest pose from the mesh's CPU vertex data: positions and
    /// normals only, with the record's `c`/`d` lanes filled with the
    /// defaults (uv origin, tangent +X, white colour) — the drawable-output
    /// path wants [`GpuSkin::set_rest`] for real attributes; this seam keeps
    /// the pos/normal-only callers (and their equivalence proofs) unchanged.
    /// Missing normals default to +Z and missing positions to the origin,
    /// the same fallbacks [`skin`] applies to short slices.
    pub fn set_input(&self, positions: &[[f32; 3]], normals: &[[f32; 3]]) {
        let mut verts = Vec::with_capacity(self.vertex_count as usize);
        for i in 0..self.vertex_count as usize {
            let p = positions.get(i).copied().unwrap_or([0.0; 3]);
            let n = normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
            verts.push(SkinVertex::pack(
                p,
                n,
                [0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
            ));
        }
        self.queue
            .write_buffer(&self.input, 0, bytemuck::cast_slice(&verts));
    }

    /// Upload the rest pose with full vertex attributes (pos, normal, uv,
    /// tangent, colour rgb — alpha is dropped, see [`SkinVertex`]). Short
    /// slices default per missing vertex: position origin, normal +Z, uv
    /// origin, tangent +X, colour white. The pass transforms pos/normal and
    /// copies uv/tangent/colour through, so the output draws with the mesh's
    /// own attributes intact.
    pub fn set_rest(&self, verts: &[Vertex]) {
        let mut records = Vec::with_capacity(self.vertex_count as usize);
        for i in 0..self.vertex_count as usize {
            let v = verts.get(i).copied();
            records.push(match v {
                Some(v) => SkinVertex::pack(
                    v.pos,
                    v.normal,
                    v.uv,
                    v.tangent,
                    [v.color[0], v.color[1], v.color[2]],
                ),
                None => SkinVertex::pack(
                    [0.0; 3],
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                ),
            });
        }
        self.queue
            .write_buffer(&self.input, 0, bytemuck::cast_slice(&records));
    }

    /// Upload per-vertex bone indices and weights — the [`skin`] shapes,
    /// defaulting missing entries to no weights like [`skin`] does.
    pub fn set_weights(&self, indices: &[[u32; 4]], values: &[[f32; 4]]) {
        let mut weights = Vec::with_capacity(self.vertex_count as usize);
        for i in 0..self.vertex_count as usize {
            weights.push(SkinWeights {
                indices: indices.get(i).copied().unwrap_or([0; 4]),
                values: values.get(i).copied().unwrap_or([0.0; 4]),
            });
        }
        self.queue
            .write_buffer(&self.weights, 0, bytemuck::cast_slice(&weights));
    }

    /// Upload the current world bone matrices. Matrices past the count are
    /// dropped and missing ones read as zeros, like
    /// [`crate::render::mesh::GpuMesh::update_vertices`] dropping what does
    /// not fit; keep `bone_count` equal to the skeleton's bone count so the
    /// shader's index bound matches [`skin`]'s `bones.len()` check.
    pub fn set_bones(&self, bones: &[Mat4]) {
        let mut flat = vec![0.0f32; self.bone_count as usize * 16];
        for (i, bone) in bones.iter().enumerate().take(self.bone_count as usize) {
            flat[i * 16..i * 16 + 16].copy_from_slice(&bone.m);
        }
        self.queue
            .write_buffer(&self.bones, 0, bytemuck::cast_slice(&flat));
    }

    /// Run the pass: one invocation per vertex, the skinned pos/nrm landing
    /// in the output buffer. Invalidates the readback cache.
    pub fn skin(&mut self) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("skin compute"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("skin"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            compute::dispatch_workgroups(&mut pass, self.vertex_count, self.workgroup);
        }
        self.queue.submit([encoder.finish()]);
        self.cache = None;
    }

    /// The skinned positions and normals in dynamic-vertex order — the
    /// readback seam a consumer (or the equivalence test) reads through:
    /// pos from record lane `a` (floats 0..3), normal from `b` (4..7),
    /// sixteen floats per vertex.
    pub fn skinned(&mut self) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let floats = self.output_floats();
        let mut pos = Vec::with_capacity(self.vertex_count as usize);
        let mut nrm = Vec::with_capacity(self.vertex_count as usize);
        for i in 0..self.vertex_count as usize {
            let base = i * SKIN_RECORD_FLOATS;
            pos.push([floats[base], floats[base + 1], floats[base + 2]]);
            nrm.push([floats[base + 4], floats[base + 5], floats[base + 6]]);
        }
        (pos, nrm)
    }

    /// Skin and write the result into a vertex slice — the dynamic-buffer
    /// upload seam: `pos` and `normal` are overwritten in [`Vertex`]'s
    /// layout order, `uv`, `tangent` and `color` are left as the caller had
    /// them. Vertices past the slice are still skinned (the pass covers the
    /// whole mesh) but not written.
    pub fn skin_into(&mut self, verts: &mut [Vertex]) {
        self.skin();
        let floats = self.output_floats();
        let n = verts.len().min(self.vertex_count as usize);
        for (i, v) in verts.iter_mut().enumerate().take(n) {
            let base = i * SKIN_RECORD_FLOATS;
            v.pos = [floats[base], floats[base + 1], floats[base + 2]];
            v.normal = [floats[base + 4], floats[base + 5], floats[base + 6]];
        }
    }

    /// The skinned output buffer, ready to draw: the compute output in the
    /// 64-byte record layout ([`crate::render::mesh::skinned_vertex_layout`]),
    /// with `STORAGE | COPY_SRC | VERTEX` usage. `Renderer::add_skinned_mesh`
    /// clones this handle into a `GpuMesh`; run [`GpuSkin::skin`] first so
    /// the buffer holds the current pose.
    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.output
    }

    /// The vertex count the pass (and its buffers) were built for.
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    /// The output buffer as `f32`s, read back on demand and cached until the
    /// pass runs again: sixteen floats per vertex (the full record; `a.w`
    /// and `b.w` unused).
    fn output_floats(&mut self) -> Vec<f32> {
        if self.cache.is_none() {
            self.cache = Some(compute::readback(
                &self.device,
                &self.queue,
                &self.output,
                u64::from(self.vertex_count) * SKIN_STRIDE,
            ));
        }
        let cache = self.cache.as_ref().expect("readback cache");
        bytemuck::cast_slice::<u8, f32>(cache).to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{deg, feq};

    const EPS: f32 = 1e-4;

    #[test]
    fn gpu_skin_buffer_structs_mirror_the_wgsl_layouts() {
        // The WGSL mirrors: a 16-byte uniform (u32 counts + pad), 64 bytes
        // per skin record (input and output share `SkinVertex`) and 32
        // bytes per weights vertex. A size drift here desynchronises the
        // Rust and shader sides; the equivalence tests catch the rest.
        assert_eq!(std::mem::size_of::<SkinUniform>(), 16);
        assert_eq!(std::mem::size_of::<SkinVertex>(), 64);
        assert_eq!(
            std::mem::size_of::<SkinVertex>(),
            crate::render::mesh::SKIN_STRIDE as usize
        );
        assert_eq!(std::mem::size_of::<SkinWeights>(), 32);
        // The packing lanes: a = pos, b = normal, c = uv/tangent.xy,
        // d = tangent.z/colour.rgb (alpha dropped).
        let rec = SkinVertex::pack(
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0],
            [9.0, 10.0, 11.0],
            [12.0, 13.0, 14.0],
        );
        assert_eq!(rec.a, [1.0, 2.0, 3.0, 0.0]);
        assert_eq!(rec.b, [4.0, 5.0, 6.0, 0.0]);
        assert_eq!(rec.c, [7.0, 8.0, 9.0, 10.0]);
        assert_eq!(rec.d, [11.0, 12.0, 13.0, 14.0]);
    }

    #[test]
    fn skeleton_chains_world_matrices() {
        let mut sk = Skeleton::new();
        let root = Mat4::translation(Vec3::new(1.0, 0.0, 0.0));
        let a = sk.add_bone("root", -1, root);
        let b = sk.add_bone(
            "spine",
            a as i32,
            Mat4::translation(Vec3::new(0.0, 2.0, 0.0)),
        );
        let c = sk.add_bone(
            "head",
            b as i32,
            Mat4::translation(Vec3::new(0.0, 0.0, 3.0)),
        );
        let d = sk.add_bone("jaw", c as i32, Mat4::rotation_z(deg(45.0)));
        let e = sk.add_bone(
            "teeth",
            d as i32,
            Mat4::translation(Vec3::new(1.0, 0.0, 0.0)),
        );
        assert_eq!((a, b, c, d, e), (0, 1, 2, 3, 4));
        assert_eq!(sk.bones.len(), 5);
        assert!(sk.bone(4).is_some());
        assert!(sk.bone(5).is_none());

        let world = sk.world_matrices();
        assert_eq!(world.len(), 5);
        // The deepest bone is the composition of every parent above it.
        let expected = root
            * Mat4::translation(Vec3::new(0.0, 2.0, 0.0))
            * Mat4::translation(Vec3::new(0.0, 0.0, 3.0))
            * Mat4::rotation_z(deg(45.0))
            * Mat4::translation(Vec3::new(1.0, 0.0, 0.0));
        for r in 0..4 {
            for c in 0..4 {
                assert!(
                    feq(world[4].at(r, c), expected.at(r, c), 1e-4),
                    "({r},{c}) {} vs {}",
                    world[4].at(r, c),
                    expected.at(r, c)
                );
            }
        }
        // A middle bone is the composition of its own chain only, including
        // its own local matrix.
        assert_eq!(
            world[2],
            root * Mat4::translation(Vec3::new(0.0, 2.0, 0.0))
                * Mat4::translation(Vec3::new(0.0, 0.0, 3.0))
        );
        // A root bone is its local matrix.
        assert_eq!(world[0], root);
    }

    #[test]
    fn skeleton_finds_bones_by_name() {
        let mut sk = Skeleton::new();
        sk.add_bone("root", -1, Mat4::IDENTITY);
        sk.add_bone("spine", 0, Mat4::IDENTITY);
        assert_eq!(sk.find("spine"), Some(1));
        assert_eq!(sk.find("root"), Some(0));
        assert_eq!(sk.find("nope"), None);
        // A bone whose parent is not an earlier bone is treated as a root.
        let mut broken = Skeleton::new();
        broken.add_bone("child", 7, Mat4::translation(Vec3::X));
        assert_eq!(broken.world_matrices()[0], Mat4::translation(Vec3::X));
    }

    #[test]
    fn clip_samples_and_clamps() {
        let mut clip = AnimClip::new("walk", 1.0);
        clip.add_track(
            0,
            vec![
                Keyframe::new(0.0, Vec3::ZERO),
                Keyframe::new(1.0, Vec3::new(10.0, 0.0, 0.0)),
            ],
        );
        clip.add_track(
            1,
            vec![
                Keyframe::new(0.0, Vec3::new(0.0, 0.0, 0.0)),
                Keyframe::new(1.0, Vec3::new(0.0, 20.0, 0.0)),
            ],
        );

        let mut out = vec![Mat4::IDENTITY; 2];
        clip.sample(0.0, &mut out);
        assert_eq!(out[0], Mat4::translation(Vec3::ZERO));
        assert_eq!(out[1], Mat4::translation(Vec3::ZERO));

        clip.sample(0.5, &mut out);
        assert_eq!(out[0], Mat4::translation(Vec3::new(5.0, 0.0, 0.0)));
        assert_eq!(out[1], Mat4::translation(Vec3::new(0.0, 10.0, 0.0)));

        clip.sample(1.0, &mut out);
        assert_eq!(out[0], Mat4::translation(Vec3::new(10.0, 0.0, 0.0)));

        // Outside the duration clamps to the ends.
        clip.sample(-2.0, &mut out);
        assert_eq!(out[0], Mat4::translation(Vec3::ZERO));
        clip.sample(5.0, &mut out);
        assert_eq!(out[0], Mat4::translation(Vec3::new(10.0, 0.0, 0.0)));

        // A track for a bone past the end of the array is skipped, not panicked.
        let mut small = vec![Mat4::IDENTITY; 1];
        clip.sample(0.5, &mut small);

        // A rotation keyframe shows up in the matrix.
        let mut rotating = AnimClip::new("spin", 1.0);
        rotating.add_track(
            0,
            vec![
                Keyframe::new(0.0, Vec3::ZERO),
                Keyframe {
                    time: 1.0,
                    translation: Vec3::ZERO,
                    rotation: [0.0, 0.0, (deg(90.0) * 0.5).sin(), (deg(90.0) * 0.5).cos()],
                    scale: Vec3::ONE,
                },
            ],
        );
        let mut out = vec![Mat4::IDENTITY; 1];
        rotating.sample(1.0, &mut out);
        let rotated = out[0].transform_point(Vec3::new(1.0, 0.0, 0.0));
        assert!(
            feq(rotated.x, 0.0, EPS) && feq(rotated.y, 1.0, EPS),
            "{rotated:?}"
        );
    }

    #[test]
    fn animator_plays_and_cross_fades() {
        let mut anim = Animator::new();
        assert_eq!(anim.duration(), 0.0);
        assert!(!anim.playing);
        assert_eq!(anim.previous, Animator::NO_CLIP);

        let mut idle = AnimClip::new("idle", 2.0);
        idle.add_track(
            0,
            vec![
                Keyframe::new(0.0, Vec3::ZERO),
                Keyframe::new(2.0, Vec3::new(0.0, 0.0, 0.0)),
            ],
        );
        let mut run = AnimClip::new("run", 1.0);
        run.add_track(
            0,
            vec![
                Keyframe::new(0.0, Vec3::ZERO),
                Keyframe::new(1.0, Vec3::new(0.0, 0.0, 100.0)),
            ],
        );
        let idle_index = anim.add_clip(idle);
        let run_index = anim.add_clip(run);
        assert_eq!((idle_index, run_index), (0, 1));
        // The duration follows the clip that is current, which still points at
        // the idle clip before anything has been played.
        assert_eq!(anim.duration(), 2.0);

        anim.play(run_index);
        assert!(anim.playing);
        assert_eq!(anim.current, run_index);
        assert_eq!(anim.duration(), 1.0);
        assert_eq!(anim.previous, Animator::NO_CLIP);

        // Halfway through a one second clip at half speed.
        anim.speed = 0.5;
        anim.step(0.5);
        assert!(feq(anim.time, 0.25, EPS), "time {}", anim.time);
        let mut pose = vec![Mat4::IDENTITY; 4];
        anim.pose(&mut pose);
        assert_eq!(pose.len(), 4);
        // The unanimated bones stay at the identity.
        assert_eq!(pose[1], Mat4::IDENTITY);
        assert_eq!(pose[3], Mat4::IDENTITY);
        // The animated bone is at a quarter of the way along the track.
        assert!(feq(pose[0].at(2, 3), 25.0, 1e-2), "z {}", pose[0].at(2, 3));

        // Cross-fade from the idle clip into the run clip.
        anim.play(idle_index);
        assert_eq!(anim.previous, run_index);
        assert_eq!(anim.blend, 0.0);
        anim.time = 1.0;
        anim.pose(&mut pose);
        // At blend 0 the pose is entirely the previous clip.
        assert!(
            feq(pose[0].at(2, 3), 100.0, 1e-2),
            "blend 0 z {}",
            pose[0].at(2, 3)
        );
        // Halfway through the cross-fade it is the midpoint.
        anim.blend = 0.5;
        anim.pose(&mut pose);
        assert!(
            feq(pose[0].at(2, 3), 50.0, 1e-2),
            "blend 0.5 z {}",
            pose[0].at(2, 3)
        );
        // Fully blended in, it is the current clip.
        anim.blend = 1.0;
        anim.pose(&mut pose);
        assert!(
            feq(pose[0].at(2, 3), 0.0, 1e-2),
            "blend 1 z {}",
            pose[0].at(2, 3)
        );

        // Stepping finishes the cross-fade and loops the playhead.
        anim.play(run_index);
        anim.blend = 0.0;
        anim.time = 0.9;
        anim.step(0.5);
        assert!(anim.time < 0.5, "looped to {}", anim.time);
        assert_eq!(anim.blend, 1.0);
        // Stop freezes the playhead and drops the cross-fade.
        anim.stop();
        assert!(!anim.playing);
        assert_eq!(anim.previous, Animator::NO_CLIP);
        let frozen = anim.time;
        anim.step(1.0);
        assert_eq!(anim.time, frozen);
        // Playing an index past the end does nothing.
        anim.play(9);
        assert_eq!(anim.current, run_index);
    }

    #[test]
    fn skin_moves_a_vertex_by_its_bone() {
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let normals = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
        let weights = [[0u32; 4], [0; 4]];
        let values = [[1.0f32, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
        let bones = [Mat4::translation(Vec3::new(5.0, 0.0, 0.0))];

        let mut out_pos = Vec::new();
        let mut out_nrm = Vec::new();
        skin(
            &positions,
            &normals,
            &weights,
            &values,
            &bones,
            &mut out_pos,
            &mut out_nrm,
        );
        assert_eq!(out_pos.len(), 2);
        assert_eq!(out_nrm.len(), 2);
        // Weighted 1.0 to a translated bone means the vertex moves by exactly
        // that translation.
        assert_eq!(out_pos[0], [5.0, 0.0, 0.0]);
        assert_eq!(out_pos[1], [6.0, 0.0, 0.0]);
        // A pure translation leaves the normal alone.
        assert_eq!(out_nrm[0], [0.0, 0.0, 1.0]);

        // Weights that do not sum to one are normalised.
        let split_values = [[0.5f32, 0.25, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
        let mut out_pos = Vec::new();
        let mut out_nrm = Vec::new();
        skin(
            &positions,
            &normals,
            &weights,
            &split_values,
            &bones,
            &mut out_pos,
            &mut out_nrm,
        );
        assert_eq!(
            out_pos[0],
            [5.0, 0.0, 0.0],
            "normalised weights move the same"
        );

        // A vertex weighted across two bones lands between them.
        let bones = [
            Mat4::translation(Vec3::new(0.0, 0.0, 0.0)),
            Mat4::translation(Vec3::new(10.0, 0.0, 0.0)),
        ];
        let weights = [[0u32, 1, 0, 0], [0; 4]];
        let values = [[0.5f32, 0.5, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
        let mut out_pos = Vec::new();
        let mut out_nrm = Vec::new();
        skin(
            &positions,
            &normals,
            &weights,
            &values,
            &bones,
            &mut out_pos,
            &mut out_nrm,
        );
        assert_eq!(out_pos[0], [5.0, 0.0, 0.0]);

        // A bone index past the end of the list, or no weights at all, leaves
        // the vertex at its rest position.
        // A vertex with no weights at all keeps its rest position; one weighted
        // to bone 1 moves by that bone's translation.
        let weights = [[0u32; 4], [1, 0, 0, 0]];
        let values = [[0.0f32, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
        let mut out_pos = Vec::new();
        let mut out_nrm = Vec::new();
        skin(
            &positions,
            &normals,
            &weights,
            &values,
            &bones,
            &mut out_pos,
            &mut out_nrm,
        );
        assert_eq!(out_pos[0], [0.0, 0.0, 0.0]);
        // Vertex 1 sits at x = 1 and bone 1 translates by 10.
        assert_eq!(out_pos[1], [11.0, 0.0, 0.0]);

        // Mismatched slice lengths do not panic.
        let mut out_pos = Vec::new();
        let mut out_nrm = Vec::new();
        skin(
            &positions,
            &[],
            &[],
            &[],
            &bones,
            &mut out_pos,
            &mut out_nrm,
        );
        assert_eq!(out_pos.len(), 2);
        assert_eq!(out_nrm.len(), 2);
    }

    #[test]
    fn quaternion_helpers_round_trip() {
        // A 90 degree rotation about Z, as a quaternion and as a matrix.
        let half = (deg(90.0) * 0.5).sin();
        let q = [0.0, 0.0, half, (deg(90.0) * 0.5).cos()];
        let m = quat_to_mat4(q);
        let p = m.transform_point(Vec3::X);
        assert!(feq(p.x, 0.0, EPS) && feq(p.y, 1.0, EPS), "{p:?}");
        // The identity quaternion is the identity matrix.
        assert_eq!(quat_to_mat4([0.0, 0.0, 0.0, 1.0]), Mat4::IDENTITY);
        // A zero quaternion falls back to the identity rather than NaN.
        assert_eq!(quat_to_mat4([0.0; 4]), Mat4::IDENTITY);
        // Slerp at the ends returns the ends.
        let a = [0.0, 0.0, 0.0, 1.0];
        let b = [0.0, 0.0, half, (deg(90.0) * 0.5).cos()];
        assert!(feq(slerp(a, b, 0.0)[3], 1.0, EPS));
        let mid = slerp(a, b, 0.5);
        let mid_point = quat_to_mat4(mid).transform_point(Vec3::X);
        // Halfway between no rotation and 90 degrees is 45 degrees.
        assert!(
            feq(mid_point.x, deg(45.0).cos(), 0.05) && feq(mid_point.y, deg(45.0).sin(), 0.05),
            "{mid_point:?}"
        );
        // Decompose recovers what compose put in.
        let source = Mat4::translation(Vec3::new(1.0, 2.0, 3.0))
            * Mat4::rotation_z(deg(30.0))
            * Mat4::scaling(Vec3::new(2.0, 2.0, 2.0));
        let (t, r, s) = decompose(&source);
        assert_eq!(t, Vec3::new(1.0, 2.0, 3.0));
        assert!((s - Vec3::new(2.0, 2.0, 2.0)).length() < EPS);
        assert_eq!(recompose(t, r, s), source);
    }
}
