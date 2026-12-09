//! Vector, matrix, plane, ray and AABB mathematics.
//!
//! Column-major 4x4 matrices, matching the layout wgpu/Metal expect for a
//! `mat4x4<f32>` uniform: element `m[c * 4 + r]` is row `r`, column `c`.
//!
//! World units are Quake units ("ups", roughly inches): the player hull is 32
//! ups wide and 56 ups tall, and runs at 320 ups.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

/// Clamp `v` into `lo..=hi`.
#[inline]
pub fn clamp(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// Linear interpolation. `t` is not clamped.
#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Move `v` towards `target` by at most `max_delta`.
#[inline]
pub fn approach(v: f32, target: f32, max_delta: f32) -> f32 {
    if v < target {
        (v + max_delta).min(target)
    } else if v > target {
        (v - max_delta).max(target)
    } else {
        v
    }
}

/// Degrees to radians.
#[inline]
pub fn deg(d: f32) -> f32 {
    d * std::f32::consts::PI / 180.0
}

/// Radians to degrees.
#[inline]
pub fn rad(r: f32) -> f32 {
    r * 180.0 / std::f32::consts::PI
}

/// Wrap an angle into `-pi..pi`.
#[inline]
pub fn wrap_angle(a: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    let mut a = a.rem_euclid(tau);
    if a > std::f32::consts::PI {
        a -= tau;
    }
    a
}

/// True when `a` and `b` are within `eps` of each other.
#[inline]
pub fn feq(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

/// A 2D vector.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Vec2 = Vec2 { x: 0.0, y: 0.0 };
    pub const ONE: Vec2 = Vec2 { x: 1.0, y: 1.0 };

    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    pub fn dot(self, o: Vec2) -> f32 {
        self.x * o.x + self.y * o.y
    }

    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    pub fn normalized(self) -> Vec2 {
        let l = self.length();
        if l > 1e-8 {
            Vec2::new(self.x / l, self.y / l)
        } else {
            Vec2::ZERO
        }
    }

    pub fn lerp(self, o: Vec2, t: f32) -> Vec2 {
        Vec2::new(lerp(self.x, o.x, t), lerp(self.y, o.y, t))
    }

    pub fn min(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x.min(o.x), self.y.min(o.y))
    }

    pub fn max(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x.max(o.x), self.y.max(o.y))
    }
}

/// A 3D vector.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Vec3 = Vec3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const ONE: Vec3 = Vec3 {
        x: 1.0,
        y: 1.0,
        z: 1.0,
    };
    pub const X: Vec3 = Vec3 {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const Y: Vec3 = Vec3 {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    pub const Z: Vec3 = Vec3 {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    pub fn dist_sq(self, o: Vec3) -> f32 {
        (self - o).length_sq()
    }

    pub fn dist(self, o: Vec3) -> f32 {
        (self - o).length()
    }

    pub fn normalized(self) -> Vec3 {
        let l = self.length();
        if l > 1e-8 {
            Vec3::new(self.x / l, self.y / l, self.z / l)
        } else {
            Vec3::ZERO
        }
    }

    pub fn min_component(self) -> f32 {
        self.x.min(self.y).min(self.z)
    }

    pub fn max_component(self) -> f32 {
        self.x.max(self.y).max(self.z)
    }

    pub fn lerp(self, o: Vec3, t: f32) -> Vec3 {
        Vec3::new(
            lerp(self.x, o.x, t),
            lerp(self.y, o.y, t),
            lerp(self.z, o.z, t),
        )
    }

    pub fn min(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }

    pub fn max(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }

    pub fn abs(self) -> Vec3 {
        Vec3::new(self.x.abs(), self.y.abs(), self.z.abs())
    }

    pub fn floor(self) -> Vec3 {
        Vec3::new(self.x.floor(), self.y.floor(), self.z.floor())
    }

    pub fn ceil(self) -> Vec3 {
        Vec3::new(self.x.ceil(), self.y.ceil(), self.z.ceil())
    }

    pub fn round(self) -> Vec3 {
        Vec3::new(self.x.round(), self.y.round(), self.z.round())
    }

    /// Component-wise clamp into `lo..=hi`.
    pub fn clamp(self, lo: Vec3, hi: Vec3) -> Vec3 {
        Vec3::new(
            self.x.clamp(lo.x, hi.x),
            self.y.clamp(lo.y, hi.y),
            self.z.clamp(lo.z, hi.z),
        )
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Reflect `self` about a surface with unit normal `n`.
    pub fn reflect(self, n: Vec3) -> Vec3 {
        self - n * 2.0 * self.dot(n)
    }

    /// Rotate around the Z axis (yaw is around Z in this engine's right-handed,
    /// Z-up world frame).
    pub fn rotated_around_z(self, angle: f32) -> Vec3 {
        let (s, c) = angle.sin_cos();
        Vec3::new(self.x * c - self.y * s, self.x * s + self.y * c, self.z)
    }

    /// Yaw/pitch direction vector, Quake convention: yaw 0 looks down +X,
    /// pitch positive looks up.
    pub fn from_angles(yaw: f32, pitch: f32) -> Vec3 {
        let (sp, cp) = pitch.sin_cos();
        let (sy, cy) = yaw.sin_cos();
        Vec3::new(cy * cp, sy * cp, sp)
    }

    /// Yaw and pitch of a direction vector, with pitch clamped to +-90 degrees.
    pub fn to_angles(self) -> (f32, f32) {
        let len = self.length();
        if len < 1e-8 {
            return (0.0, 0.0);
        }
        let yaw = self.y.atan2(self.x);
        let pitch = (self.z / len).clamp(-1.0, 1.0).asin();
        (yaw, pitch)
    }
}

impl Add for Vec3 {
    type Output = Vec3;
    fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl AddAssign for Vec3 {
    fn add_assign(&mut self, o: Vec3) {
        *self = *self + o;
    }
}

impl Sub for Vec3 {
    type Output = Vec3;
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl Mul<f32> for Vec3 {
    type Output = Vec3;
    fn mul(self, s: f32) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }
}

impl Div<f32> for Vec3 {
    type Output = Vec3;
    fn div(self, s: f32) -> Vec3 {
        Vec3::new(self.x / s, self.y / s, self.z / s)
    }
}

impl Mul<Vec3> for f32 {
    type Output = Vec3;
    fn mul(self, v: Vec3) -> Vec3 {
        v * self
    }
}

impl Neg for Vec3 {
    type Output = Vec3;
    fn neg(self) -> Vec3 {
        Vec3::new(-self.x, -self.y, -self.z)
    }
}

/// A 4D vector, used for clip positions and homogeneous points.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Vec4 {
    pub const ZERO: Vec4 = Vec4 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 0.0,
    };

    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    pub fn from_point(p: Vec3, w: f32) -> Vec4 {
        Vec4::new(p.x, p.y, p.z, w)
    }

    pub fn xyz(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }

    pub fn dot(self, o: Vec4) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w
    }
}

/// Column-major 4x4 matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    pub m: [f32; 16],
}

impl Mat4 {
    pub const IDENTITY: Mat4 = Mat4 {
        m: [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ],
    };

    pub const ZERO: Mat4 = Mat4 { m: [0.0; 16] };

    /// Element at row `r`, column `c`.
    #[inline]
    pub fn at(&self, r: usize, c: usize) -> f32 {
        self.m[c * 4 + r]
    }

    pub fn new_cols(c0: Vec4, c1: Vec4, c2: Vec4, c3: Vec4) -> Mat4 {
        Mat4 {
            m: [
                c0.x, c0.y, c0.z, c0.w, //
                c1.x, c1.y, c1.z, c1.w, //
                c2.x, c2.y, c2.z, c2.w, //
                c3.x, c3.y, c3.z, c3.w, //
            ],
        }
    }

    pub fn col(&self, c: usize) -> Vec4 {
        Vec4::new(self.at(0, c), self.at(1, c), self.at(2, c), self.at(3, c))
    }

    pub fn with_col(&self, c: usize, v: Vec4) -> Mat4 {
        let mut m = *self;
        for r in 0..4 {
            m.m[c * 4 + r] = match c {
                0 => v.x,
                1 => v.y,
                2 => v.z,
                _ => v.w,
            };
        }
        m
    }

    /// Translation matrix.
    pub fn translation(t: Vec3) -> Mat4 {
        Mat4::new_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(t.x, t.y, t.z, 1.0),
        )
    }

    /// Scale matrix.
    pub fn scaling(s: Vec3) -> Mat4 {
        Mat4::new_cols(
            Vec4::new(s.x, 0.0, 0.0, 0.0),
            Vec4::new(0.0, s.y, 0.0, 0.0),
            Vec4::new(0.0, 0.0, s.z, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    /// Rotation around the Z axis by `angle` radians (right-handed, Z up).
    pub fn rotation_z(angle: f32) -> Mat4 {
        let (s, c) = angle.sin_cos();
        Mat4::new_cols(
            Vec4::new(c, s, 0.0, 0.0),
            Vec4::new(-s, c, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    /// Rotation around the X axis by `angle` radians.
    pub fn rotation_x(angle: f32) -> Mat4 {
        let (s, c) = angle.sin_cos();
        Mat4::new_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, c, s, 0.0),
            Vec4::new(0.0, -s, c, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    /// Rotation around the Y axis by `angle` radians.
    pub fn rotation_y(angle: f32) -> Mat4 {
        let (s, c) = angle.sin_cos();
        Mat4::new_cols(
            Vec4::new(c, 0.0, -s, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(s, 0.0, c, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    /// Compose yaw (around Z) then pitch (around the local X axis) then roll.
    pub fn rotation_yaw_pitch_roll(yaw: f32, pitch: f32, roll: f32) -> Mat4 {
        Mat4::rotation_z(yaw) * Mat4::rotation_x(pitch) * Mat4::rotation_z(roll)
    }

    /// Right-handed view matrix from an eye position and an orthonormal basis.
    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
        let f = (target - eye).normalized();
        let r = f.cross(up).normalized();
        let u = r.cross(f);
        Mat4::new_cols(
            Vec4::new(r.x, u.x, -f.x, 0.0),
            Vec4::new(r.y, u.y, -f.y, 0.0),
            Vec4::new(r.z, u.z, -f.z, 0.0),
            Vec4::new(-r.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        )
    }

    /// Right-handed perspective projection with a `[-1, 1]` depth range,
    /// which is what wgpu/Metal/Vulkan all expect after the NDC transform.
    pub fn perspective(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
        let f = 1.0 / (fov_y_rad * 0.5).tan();
        let nf = 1.0 / (near - far);
        Mat4::new_cols(
            Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, (far + near) * nf, -1.0),
            Vec4::new(0.0, 0.0, 2.0 * far * near * nf, 0.0),
        )
    }

    /// Right-handed orthographic projection with a `[-1, 1]` depth range.
    pub fn ortho(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
        Mat4::new_cols(
            Vec4::new(2.0 / (right - left), 0.0, 0.0, 0.0),
            Vec4::new(0.0, 2.0 / (top - bottom), 0.0, 0.0),
            Vec4::new(0.0, 0.0, -2.0 / (far - near), 0.0),
            Vec4::new(
                -(right + left) / (right - left),
                -(top + bottom) / (top - bottom),
                -(far + near) / (far - near),
                1.0,
            ),
        )
    }

    /// Matrix product. Named `mul` rather than implemented as `Mul` because the
    /// engine multiplies matrices in expressions where `*` would read as the
    /// element-wise product used everywhere else in this module.
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, o: Mat4) -> Mat4 {
        let mut out = [0.0f32; 16];
        for c in 0..4 {
            for r in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += self.m[k * 4 + r] * o.m[c * 4 + k];
                }
                out[c * 4 + r] = sum;
            }
        }
        Mat4 { m: out }
    }

    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let v = self.transform_point4(p);
        if v.w.abs() > 1e-8 {
            Vec3::new(v.x / v.w, v.y / v.w, v.z / v.w)
        } else {
            v.xyz()
        }
    }

    pub fn transform_point4(&self, p: Vec3) -> Vec4 {
        Vec4::new(
            self.m[0] * p.x + self.m[4] * p.y + self.m[8] * p.z + self.m[12],
            self.m[1] * p.x + self.m[5] * p.y + self.m[9] * p.z + self.m[13],
            self.m[2] * p.x + self.m[6] * p.y + self.m[10] * p.z + self.m[14],
            self.m[3] * p.x + self.m[7] * p.y + self.m[11] * p.z + self.m[15],
        )
    }

    pub fn transform_dir(&self, d: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0] * d.x + self.m[4] * d.y + self.m[8] * d.z,
            self.m[1] * d.x + self.m[5] * d.y + self.m[9] * d.z,
            self.m[2] * d.x + self.m[6] * d.y + self.m[10] * d.z,
        )
    }

    pub fn transpose(self) -> Mat4 {
        Mat4 {
            m: [
                self.m[0], self.m[4], self.m[8], self.m[12], //
                self.m[1], self.m[5], self.m[9], self.m[13], //
                self.m[2], self.m[6], self.m[10], self.m[14], //
                self.m[3], self.m[7], self.m[11], self.m[15], //
            ],
        }
    }

    /// Full 4x4 inverse. Returns the identity for a singular matrix.
    pub fn inverse(self) -> Mat4 {
        let m = self.m;
        let mut inv = [0.0f32; 16];
        inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15]
            + m[9] * m[7] * m[14]
            + m[13] * m[6] * m[11]
            - m[13] * m[7] * m[10];
        inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15]
            - m[8] * m[7] * m[14]
            - m[12] * m[6] * m[11]
            + m[12] * m[7] * m[10];
        inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15]
            + m[8] * m[7] * m[13]
            + m[12] * m[5] * m[11]
            - m[12] * m[7] * m[9];
        inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14]
            - m[8] * m[6] * m[13]
            - m[12] * m[5] * m[10]
            + m[12] * m[6] * m[9];
        inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15]
            - m[9] * m[3] * m[14]
            - m[13] * m[2] * m[11]
            + m[13] * m[3] * m[10];
        inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15]
            + m[8] * m[3] * m[14]
            + m[12] * m[2] * m[11]
            - m[12] * m[3] * m[10];
        inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15]
            - m[8] * m[3] * m[13]
            - m[12] * m[1] * m[11]
            + m[12] * m[3] * m[9];
        inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14]
            + m[8] * m[2] * m[13]
            + m[12] * m[1] * m[10]
            - m[12] * m[2] * m[9];
        inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15]
            + m[5] * m[3] * m[14]
            + m[13] * m[2] * m[7]
            - m[13] * m[3] * m[6];
        inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15]
            - m[4] * m[3] * m[14]
            - m[12] * m[2] * m[7]
            + m[12] * m[3] * m[6];
        inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15]
            + m[4] * m[3] * m[13]
            + m[12] * m[1] * m[7]
            - m[12] * m[3] * m[5];
        inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14]
            - m[4] * m[2] * m[13]
            - m[12] * m[1] * m[6]
            + m[12] * m[2] * m[5];
        inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11]
            - m[5] * m[3] * m[10]
            - m[9] * m[2] * m[7]
            + m[9] * m[3] * m[6];
        inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11]
            + m[4] * m[3] * m[10]
            + m[8] * m[2] * m[7]
            - m[8] * m[3] * m[6];
        inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11]
            - m[4] * m[3] * m[9]
            - m[8] * m[1] * m[7]
            + m[8] * m[3] * m[5];
        inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10]
            + m[4] * m[2] * m[9]
            + m[8] * m[1] * m[6]
            - m[8] * m[2] * m[5];

        let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
        if det.abs() < 1e-12 {
            return Mat4::IDENTITY;
        }
        let inv_det = 1.0 / det;
        Mat4 {
            m: std::array::from_fn(|i| inv[i] * inv_det),
        }
    }

    /// Normal matrix (inverse transpose of the upper 3x3), as a full Mat4.
    pub fn normal_matrix(&self) -> Mat4 {
        self.inverse().transpose()
    }
}

impl Mul for Mat4 {
    type Output = Mat4;
    fn mul(self, o: Mat4) -> Mat4 {
        self.mul(o)
    }
}

impl Mul<Vec4> for Mat4 {
    type Output = Vec4;
    fn mul(self, v: Vec4) -> Vec4 {
        Vec4::new(
            self.m[0] * v.x + self.m[4] * v.y + self.m[8] * v.z + self.m[12] * v.w,
            self.m[1] * v.x + self.m[5] * v.y + self.m[9] * v.z + self.m[13] * v.w,
            self.m[2] * v.x + self.m[6] * v.y + self.m[10] * v.z + self.m[14] * v.w,
            self.m[3] * v.x + self.m[7] * v.y + self.m[11] * v.z + self.m[15] * v.w,
        )
    }
}

/// A plane `normal . p + distance = 0` with a unit normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
    pub normal: Vec3,
    pub distance: f32,
}

impl Plane {
    pub fn new(normal: Vec3, distance: f32) -> Plane {
        let n = normal.normalized();
        Plane {
            normal: n,
            distance,
        }
    }

    /// Signed distance from a point to the plane (positive in front of the normal).
    pub fn signed_distance(&self, p: Vec3) -> f32 {
        self.normal.dot(p) + self.distance
    }

    /// Classify a point: 1 = front, -1 = back, 0 = on the plane.
    pub fn side(&self, p: Vec3, eps: f32) -> i32 {
        let d = self.signed_distance(p);
        if d > eps {
            1
        } else if d < -eps {
            -1
        } else {
            0
        }
    }

    /// Build a plane from three counter-clockwise points.
    pub fn from_points(a: Vec3, b: Vec3, c: Vec3) -> Plane {
        let n = (b - a).cross(c - a).normalized();
        Plane {
            normal: n,
            distance: -n.dot(a),
        }
    }
}

/// A ray `o + t * d` with `t >= 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl Ray {
    pub fn new(origin: Vec3, dir: Vec3) -> Ray {
        Ray {
            origin,
            dir: dir.normalized(),
        }
    }

    pub fn point_at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }
}

/// An axis-aligned bounding box, inclusive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn new(min: Vec3, max: Vec3) -> Aabb {
        Aabb {
            min: min.min(max),
            max: min.max(max),
        }
    }

    pub fn from_center_extents(center: Vec3, extents: Vec3) -> Aabb {
        Aabb::new(center - extents, center + extents)
    }

    pub fn empty() -> Aabb {
        Aabb {
            min: Vec3::ONE * f32::INFINITY,
            max: Vec3::ONE * f32::NEG_INFINITY,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.max.max_component() < self.min.min_component()
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn extents(&self) -> Vec3 {
        (self.max - self.min) * 0.5
    }

    pub fn contains(&self, p: Vec3) -> bool {
        p.x >= self.min.x
            && p.y >= self.min.y
            && p.z >= self.min.z
            && p.x <= self.max.x
            && p.y <= self.max.y
            && p.z <= self.max.z
    }

    pub fn intersects(&self, o: &Aabb) -> bool {
        self.min.x <= o.max.x
            && o.min.x <= self.max.x
            && self.min.y <= o.max.y
            && o.min.y <= self.max.y
            && self.min.z <= o.max.z
            && o.min.z <= self.max.z
    }

    pub fn merge(&mut self, o: &Aabb) {
        if o.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = *o;
            return;
        }
        self.min = self.min.min(o.min);
        self.max = self.max.max(o.max);
    }

    pub fn merge_point(&mut self, p: Vec3) {
        if self.is_empty() {
            *self = Aabb::new(p, p);
        } else {
            self.min = self.min.min(p);
            self.max = self.max.max(p);
        }
    }

    /// Ray/AABB intersection using the slab method. Returns the entry distance
    /// and the face normal, or `None` when the ray misses.
    pub fn ray_cast(&self, ray: &Ray, max_t: f32) -> Option<(f32, Vec3)> {
        let mut tmin = 0.0f32;
        let mut tmax = max_t;
        let mut normal = Vec3::ZERO;

        for axis in 0..3 {
            let origin = match axis {
                0 => ray.origin.x,
                1 => ray.origin.y,
                _ => ray.origin.z,
            };
            let dir = match axis {
                0 => ray.dir.x,
                1 => ray.dir.y,
                _ => ray.dir.z,
            };
            let lo = match axis {
                0 => self.min.x,
                1 => self.min.y,
                _ => self.min.z,
            };
            let hi = match axis {
                0 => self.max.x,
                1 => self.max.y,
                _ => self.max.z,
            };

            if dir.abs() < 1e-8 {
                if origin < lo || origin > hi {
                    return None;
                }
                continue;
            }

            let inv = 1.0 / dir;
            let mut t0 = (lo - origin) * inv;
            let mut t1 = (hi - origin) * inv;
            let mut sign = -1.0;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
                sign = 1.0;
            }
            if t0 > tmin {
                tmin = t0;
                normal = Vec3::ZERO;
                match axis {
                    0 => normal.x = sign,
                    1 => normal.y = sign,
                    _ => normal.z = sign,
                }
            }
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }

        if tmin > max_t {
            return None;
        }
        Some((tmin, normal))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-4;

    #[test]
    fn vec3_basics() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(4.0, 5.0, 6.0);
        assert_eq!(a.dot(b), 32.0);
        assert_eq!(a.cross(b), Vec3::new(-3.0, 6.0, -3.0));
        assert!((a.length() - 14.0_f32.sqrt()).abs() < EPS);
        assert_eq!((a + b), Vec3::new(5.0, 7.0, 9.0));
        assert_eq!((b - a), Vec3::new(3.0, 3.0, 3.0));
        assert_eq!(2.0 * a, Vec3::new(2.0, 4.0, 6.0));
        assert_eq!(-a, Vec3::new(-1.0, -2.0, -3.0));
        assert!((a.normalized().length() - 1.0).abs() < 1e-6);
        assert_eq!(Vec3::ZERO.normalized(), Vec3::ZERO);
        assert!(!Vec3::new(f32::NAN, 0.0, 0.0).is_finite());
    }

    #[test]
    fn vec3_reflect_and_rotate() {
        let v = Vec3::new(1.0, -1.0, 0.0);
        let n = Vec3::new(0.0, 1.0, 0.0);
        assert_eq!(v.reflect(n), Vec3::new(1.0, 1.0, 0.0));

        let r = Vec3::new(1.0, 0.0, 0.0).rotated_around_z(std::f32::consts::FRAC_PI_2);
        assert!(feq(r.x, 0.0, EPS) && feq(r.y, 1.0, EPS) && feq(r.z, 0.0, EPS));
    }

    #[test]
    fn vec3_angles_round_trip() {
        for &(yaw, pitch) in &[
            (0.0, 0.0),
            (1.0, 0.3),
            (-2.0, -0.7),
            (3.0, std::f32::consts::FRAC_PI_2 - 0.01),
        ] {
            let d = Vec3::from_angles(yaw, pitch);
            let (y2, p2) = d.to_angles();
            assert!(feq(yaw, y2, 1e-3), "yaw {yaw} -> {y2}");
            assert!(feq(pitch, p2, 1e-3), "pitch {pitch} -> {p2}");
        }
        assert_eq!(Vec3::ZERO.to_angles(), (0.0, 0.0));
    }

    #[test]
    fn scalar_helpers() {
        assert_eq!(clamp(5.0, 0.0, 1.0), 1.0);
        assert_eq!(clamp(-5.0, 0.0, 1.0), 0.0);
        assert_eq!(clamp(0.5, 0.0, 1.0), 0.5);
        assert_eq!(lerp(0.0, 10.0, 0.25), 2.5);
        assert_eq!(approach(0.0, 10.0, 3.0), 3.0);
        assert_eq!(approach(10.0, 0.0, 3.0), 7.0);
        assert_eq!(approach(5.0, 5.0, 3.0), 5.0);
        assert!(feq(deg(180.0), std::f32::consts::PI, EPS));
        assert!(feq(rad(std::f32::consts::PI), 180.0, EPS));
        assert!(feq(
            wrap_angle(std::f32::consts::PI * 3.0),
            std::f32::consts::PI,
            EPS
        ));
        assert!(feq(
            wrap_angle(-std::f32::consts::PI * 3.0),
            -std::f32::consts::PI,
            EPS
        ));
    }

    #[test]
    fn mat4_identity_and_translation() {
        assert_eq!(
            Mat4::IDENTITY.transform_point(Vec3::new(1.0, 2.0, 3.0)),
            Vec3::new(1.0, 2.0, 3.0)
        );
        let t = Mat4::translation(Vec3::new(10.0, 20.0, 30.0));
        assert_eq!(t.transform_point(Vec3::ZERO), Vec3::new(10.0, 20.0, 30.0));
        assert_eq!(t.transform_dir(Vec3::X), Vec3::X);
    }

    #[test]
    fn mat4_rotation_z() {
        let r = Mat4::rotation_z(std::f32::consts::FRAC_PI_2);
        let p = r.transform_point(Vec3::new(1.0, 0.0, 0.0));
        assert!(feq(p.x, 0.0, EPS) && feq(p.y, 1.0, EPS), "got {p:?}");
    }

    #[test]
    fn mat4_mul_is_associative_with_transform() {
        let a = Mat4::translation(Vec3::new(1.0, 2.0, 3.0));
        let b = Mat4::scaling(Vec3::new(2.0, 2.0, 2.0));
        let p = Vec3::new(1.0, 1.0, 1.0);
        let via_mul = (a * b).transform_point(p);
        let via_chain = a.transform_point(b.transform_point(p));
        assert!(
            (via_mul - via_chain).length() < EPS,
            "{via_mul:?} vs {via_chain:?}"
        );
    }

    #[test]
    fn mat4_inverse_round_trip() {
        let m = Mat4::translation(Vec3::new(3.0, -4.0, 5.0))
            * Mat4::rotation_z(0.7)
            * Mat4::scaling(Vec3::new(2.0, 3.0, 4.0));
        let inv = m.inverse();
        let id = m * inv;
        for r in 0..4 {
            for c in 0..4 {
                let expect = if r == c { 1.0 } else { 0.0 };
                assert!(
                    feq(id.at(r, c), expect, 1e-3),
                    "({r},{c}) = {}",
                    id.at(r, c)
                );
            }
        }
        assert_eq!(Mat4::ZERO.inverse(), Mat4::IDENTITY);
    }

    #[test]
    fn mat4_perspective_maps_ndc() {
        let p = Mat4::perspective(deg(90.0), 1.0, 1.0, 100.0);
        // A point on the near plane centre maps to the centre of NDC.
        let near_centre = p.transform_point4(Vec3::new(0.0, 0.0, -1.0));
        assert!(feq(near_centre.x, 0.0, EPS) && feq(near_centre.y, 0.0, EPS));
        assert!(feq(near_centre.z / near_centre.w, -1.0, 1e-3));
        // Far plane maps to +1 depth.
        let far = p.transform_point4(Vec3::new(0.0, 0.0, -100.0));
        assert!(feq(far.z / far.w, 1.0, 1e-3));
    }

    #[test]
    fn mat4_ortho_maps_ndc() {
        let o = Mat4::ortho(-1.0, 1.0, -1.0, 1.0, 0.0, 10.0);
        let a = o.transform_point4(Vec3::new(-1.0, -1.0, 0.0));
        assert!(feq(a.x, -1.0, EPS) && feq(a.y, -1.0, EPS) && feq(a.z, -1.0, EPS));
        let b = o.transform_point4(Vec3::new(1.0, 1.0, -10.0));
        assert!(feq(b.x, 1.0, EPS) && feq(b.y, 1.0, EPS) && feq(b.z, 1.0, EPS));
    }

    #[test]
    fn mat4_look_at() {
        let v = Mat4::look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Z);
        let eye_in_view = v.transform_point(Vec3::new(0.0, 0.0, 5.0));
        assert!(eye_in_view.length() < EPS, "{eye_in_view:?}");
        let ahead = v.transform_point(Vec3::ZERO);
        assert!(feq(ahead.z, -5.0, EPS), "{ahead:?}");
    }

    #[test]
    fn plane_side_and_distance() {
        let p = Plane::new(Vec3::Z, -10.0); // z = 10 plane, normal +Z
        assert!(feq(p.signed_distance(Vec3::new(0.0, 0.0, 12.0)), 2.0, EPS));
        assert_eq!(p.side(Vec3::new(0.0, 0.0, 12.0), 1e-4), 1);
        assert_eq!(p.side(Vec3::new(0.0, 0.0, 8.0), 1e-4), -1);
        assert_eq!(p.side(Vec3::new(0.0, 0.0, 10.0), 1e-4), 0);
        let q = Plane::from_points(
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        );
        assert!(feq(q.normal.z, 1.0, EPS));
    }

    #[test]
    fn aabb_contains_and_merge() {
        let mut b = Aabb::new(Vec3::ZERO, Vec3::ONE);
        assert!(b.contains(Vec3::new(0.5, 0.5, 0.5)));
        assert!(!b.contains(Vec3::new(1.5, 0.5, 0.5)));
        b.merge_point(Vec3::new(5.0, 5.0, 5.0));
        assert_eq!(b.max, Vec3::new(5.0, 5.0, 5.0));
        assert!(Aabb::empty().is_empty());
        let mut e = Aabb::empty();
        e.merge(&b);
        assert_eq!(e.min, b.min);
        assert!(b.intersects(&Aabb::new(
            Vec3::new(4.0, 4.0, 4.0),
            Vec3::new(6.0, 6.0, 6.0)
        )));
        assert!(!b.intersects(&Aabb::new(
            Vec3::new(9.0, 9.0, 9.0),
            Vec3::new(10.0, 10.0, 10.0)
        )));
    }

    #[test]
    fn aabb_ray_cast() {
        let b = Aabb::new(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0));
        let r = Ray::new(Vec3::new(-5.0, 0.0, 0.0), Vec3::X);
        let (t, n) = b.ray_cast(&r, 100.0).unwrap();
        assert!(feq(t, 4.0, EPS), "t={t}");
        assert!(feq(n.x, -1.0, EPS), "n={n:?}");

        // Miss.
        let r2 = Ray::new(Vec3::new(-5.0, 5.0, 0.0), Vec3::X);
        assert!(b.ray_cast(&r2, 100.0).is_none());

        // Ray starting inside.
        let r3 = Ray::new(Vec3::ZERO, Vec3::X);
        let (t3, _) = b.ray_cast(&r3, 100.0).unwrap();
        assert!(feq(t3, 0.0, EPS));

        // Beyond max_t.
        assert!(b.ray_cast(&r, 2.0).is_none());

        // Parallel ray outside the slab.
        let r4 = Ray::new(Vec3::new(-5.0, 5.0, 0.0), Vec3::Z);
        assert!(b.ray_cast(&r4, 100.0).is_none());
    }
}
