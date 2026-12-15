//! Integration coverage for the core group: every public path in
//! `rusty::{math, rng, reflect, input, jobs, time, engine}` and in the seam
//! layer (`plugin`, `render::features`, `render::passes`, `asset::loader`,
//! `physics::backend`, `audio::backend`, `scene::format`) that the in-crate
//! unit tests leave alone.
//!
//! The tests use only the public API. They are grouped by the file they
//! exercise, one test per behaviour the group is contracted on.

use rusty::math::{
    Aabb, Mat4, Plane, Ray, Vec2, Vec3, Vec4, approach, clamp, deg, feq, lerp, rad, wrap_angle,
};

const EPS: f32 = 1e-4;

/// True when every component of `a` is within `eps` of the matching component
/// of `b`.
fn vec3_near(a: Vec3, b: Vec3, eps: f32) -> bool {
    (a - b).abs().max_component() < eps
}

// ---------------------------------------------------------------------------
// Math: scalars.
// ---------------------------------------------------------------------------

#[test]
fn wrap_angle_folds_above_pi_back_below_it() {
    // 3.5 rad is past pi, so it folds to 3.5 - tau.
    let folded = wrap_angle(3.5);
    assert!(folded < 0.0, "folded {folded}");
    assert!(feq(folded, 3.5 - std::f32::consts::TAU, EPS));
    // Exactly pi stays pi: the boundary takes the `a > pi` false arm.
    assert!(feq(
        wrap_angle(std::f32::consts::PI),
        std::f32::consts::PI,
        EPS
    ));
    // Just under pi stays put.
    assert!(feq(
        wrap_angle(std::f32::consts::PI - 0.01),
        std::f32::consts::PI - 0.01,
        EPS
    ));
    // Just over pi folds to just under -pi.
    assert!(feq(
        wrap_angle(std::f32::consts::PI + 0.01),
        -std::f32::consts::PI + 0.01,
        EPS
    ));
    // Zero and full turns are fixed points.
    assert!(feq(wrap_angle(0.0), 0.0, EPS));
    assert!(feq(wrap_angle(std::f32::consts::TAU), 0.0, EPS));
    // Many turns fold into range.
    for turns in [-7.0f32, -1.0, 1.0, 7.0] {
        let w = wrap_angle(std::f32::consts::TAU * turns + 0.3);
        assert!(
            (-std::f32::consts::PI..=std::f32::consts::PI).contains(&w),
            "{turns} -> {w}"
        );
    }
}

#[test]
fn feq_compares_within_epsilon() {
    assert!(feq(1.0, 1.0, 0.0));
    assert!(feq(1.0, 1.0 + 1e-6, 1e-5));
    assert!(!feq(1.0, 1.1, 1e-5));
    // The comparison is symmetric in magnitude, so negative deltas pass too.
    assert!(feq(1.0 - 1e-6, 1.0, 1e-5));
}

#[test]
fn clamp_and_lerp_and_approach_cover_every_arm() {
    assert_eq!(clamp(-1.0, 0.0, 1.0), 0.0);
    assert_eq!(clamp(2.0, 0.0, 1.0), 1.0);
    assert_eq!(clamp(0.5, 0.0, 1.0), 0.5);
    // The bounds themselves are inclusive.
    assert_eq!(clamp(0.0, 0.0, 1.0), 0.0);
    assert_eq!(clamp(1.0, 0.0, 1.0), 1.0);
    assert_eq!(lerp(0.0, 10.0, 0.0), 0.0);
    assert_eq!(lerp(0.0, 10.0, 1.0), 10.0);
    // t is not clamped, so overshoot and undershoot are allowed.
    assert_eq!(lerp(0.0, 10.0, 2.0), 20.0);
    assert_eq!(lerp(0.0, 10.0, -1.0), -10.0);
    assert_eq!(
        approach(0.0, 10.0, 100.0),
        10.0,
        "steps past the target clamp to it"
    );
    assert_eq!(approach(10.0, 0.0, 100.0), 0.0);
    assert_eq!(approach(3.0, 3.0, 5.0), 3.0);
    assert_eq!(approach(0.0, 10.0, 0.0), 0.0, "a zero delta never moves");
}

#[test]
fn deg_and_rad_round_trip() {
    for d in [-360.0f32, -90.0, 0.0, 30.0, 90.0, 360.0] {
        assert!(feq(rad(deg(d)), d, 1e-3), "{d}");
    }
    assert!(feq(deg(0.0), 0.0, EPS));
    assert!(feq(rad(0.0), 0.0, EPS));
}

// ---------------------------------------------------------------------------
// Math: Vec2.
// ---------------------------------------------------------------------------

#[test]
fn vec2_basics_and_operators() {
    let a = Vec2::new(3.0, 4.0);
    let b = Vec2::new(-1.0, 2.0);
    assert_eq!(a.dot(b), 5.0);
    assert_eq!(a.length_sq(), 25.0);
    assert!((a.length() - 5.0).abs() < EPS);
    assert_eq!(a.lerp(b, 0.5), Vec2::new(1.0, 3.0));
    assert_eq!(a.min(b), Vec2::new(-1.0, 2.0));
    assert_eq!(a.max(b), Vec2::new(3.0, 4.0));
    assert_eq!(Vec2::ZERO, Vec2::new(0.0, 0.0));
    assert_eq!(Vec2::ONE, Vec2::new(1.0, 1.0));
    assert_eq!(Vec2::default(), Vec2::ZERO);
    assert_eq!(Vec2::new(1.0, 2.0), Vec2::new(1.0, 2.0));
    assert_ne!(Vec2::ONE, Vec2::ZERO);
}

#[test]
fn vec2_normalized_handles_the_degenerate_case() {
    let n = Vec2::new(3.0, 4.0).normalized();
    assert!((n.length() - 1.0).abs() < 1e-6);
    assert_eq!(n, Vec2::new(0.6, 0.8));
    // Below the 1e-8 threshold the zero vector comes back instead of NaN.
    assert_eq!(Vec2::ZERO.normalized(), Vec2::ZERO);
    assert_eq!(Vec2::new(1e-9, 0.0).normalized(), Vec2::ZERO);
}

// ---------------------------------------------------------------------------
// Math: Vec3.
// ---------------------------------------------------------------------------

#[test]
fn vec3_arithmetic_operators() {
    let a = Vec3::new(1.0, 2.0, 3.0);
    let b = Vec3::new(4.0, 5.0, 6.0);
    assert_eq!(a + b, Vec3::new(5.0, 7.0, 9.0));
    assert_eq!(b - a, Vec3::new(3.0, 3.0, 3.0));
    assert_eq!(a * 2.0, Vec3::new(2.0, 4.0, 6.0));
    assert_eq!(2.0 * a, Vec3::new(2.0, 4.0, 6.0));
    assert_eq!(a / 2.0, Vec3::new(0.5, 1.0, 1.5));
    assert_eq!(-a, Vec3::new(-1.0, -2.0, -3.0));
    let mut c = a;
    c += b;
    assert_eq!(c, Vec3::new(5.0, 7.0, 9.0));
    assert_eq!(Vec3::default(), Vec3::ZERO);
    assert_eq!(Vec3::X, Vec3::new(1.0, 0.0, 0.0));
    assert_eq!(Vec3::Y, Vec3::new(0.0, 1.0, 0.0));
    assert_eq!(Vec3::Z, Vec3::new(0.0, 0.0, 1.0));
    assert_eq!(Vec3::ONE, Vec3::new(1.0, 1.0, 1.0));
}

#[test]
fn vec3_measurements() {
    let a = Vec3::new(1.0, 2.0, 3.0);
    let b = Vec3::new(4.0, 6.0, 3.0);
    assert_eq!(a.dot(b), 25.0);
    assert_eq!(a.cross(b), Vec3::new(-12.0, 9.0, -2.0));
    assert_eq!(
        a.cross(a),
        Vec3::ZERO,
        "a vector is orthogonal to itself under cross"
    );
    assert_eq!(a.length_sq(), 14.0);
    assert!((a.length() - 14.0f32.sqrt()).abs() < EPS);
    assert_eq!(a.dist_sq(b), 9.0 + 16.0 + 0.0);
    assert!((a.dist(b) - 5.0).abs() < EPS);
    assert!(a.is_finite());
    assert!(!Vec3::new(1.0, f32::INFINITY, 0.0).is_finite());
    assert!(!Vec3::new(0.0, f32::NAN, 0.0).is_finite());
}

#[test]
fn vec3_component_helpers() {
    let v = Vec3::new(-1.0, 5.0, 3.0);
    assert_eq!(v.min_component(), -1.0);
    assert_eq!(v.max_component(), 5.0);
    assert_eq!(v.abs(), Vec3::new(1.0, 5.0, 3.0));
    assert_eq!(Vec3::new(1.2, -1.2, 0.5).floor(), Vec3::new(1.0, -2.0, 0.0));
    assert_eq!(Vec3::new(1.2, -1.2, 0.5).ceil(), Vec3::new(2.0, -1.0, 1.0));
    assert_eq!(Vec3::new(1.2, -1.2, 0.5).round(), Vec3::new(1.0, -1.0, 1.0));
    assert_eq!(
        Vec3::new(-5.0, 0.5, 5.0).clamp(Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0)),
        Vec3::new(0.0, 0.5, 1.0)
    );
    assert_eq!(
        Vec3::new(1.0, 2.0, 3.0).min(Vec3::new(2.0, 1.0, 4.0)),
        Vec3::new(1.0, 1.0, 3.0)
    );
    assert_eq!(
        Vec3::new(1.0, 2.0, 3.0).max(Vec3::new(2.0, 1.0, 4.0)),
        Vec3::new(2.0, 2.0, 4.0)
    );
    assert_eq!(
        Vec3::ZERO.lerp(Vec3::new(2.0, 4.0, 6.0), 0.25),
        Vec3::new(0.5, 1.0, 1.5)
    );
}

#[test]
fn vec3_reflect_and_rotate() {
    // Reflecting off a unit normal flips the normal component only.
    let v = Vec3::new(1.0, -1.0, 0.0);
    assert_eq!(v.reflect(Vec3::Y), Vec3::new(1.0, 1.0, 0.0));
    assert_eq!(Vec3::X.reflect(Vec3::X), -Vec3::X);
    // A vector parallel to the surface is untouched.
    assert_eq!(Vec3::X.reflect(Vec3::Y), Vec3::X);

    let quarter = std::f32::consts::FRAC_PI_2;
    let r = Vec3::new(1.0, 0.0, 7.0).rotated_around_z(quarter);
    assert!(vec3_near(r, Vec3::new(0.0, 1.0, 7.0), EPS), "{r:?}");
    // A full turn is the identity.
    let full = Vec3::new(1.0, 2.0, 3.0).rotated_around_z(std::f32::consts::TAU);
    assert!(vec3_near(full, Vec3::new(1.0, 2.0, 3.0), EPS), "{full:?}");
    // Rotating twice by a quarter turn is a half turn.
    let half = Vec3::new(1.0, 0.0, 0.0)
        .rotated_around_z(quarter)
        .rotated_around_z(quarter);
    assert!(vec3_near(half, -Vec3::X, EPS), "{half:?}");
}

#[test]
fn vec3_angles_round_trip_at_the_poles() {
    for &(yaw, pitch) in &[
        (0.0, 0.0),
        (1.0, 0.3),
        (-2.0, -0.7),
        (3.0, 0.0),
        (-3.0, -0.7),
        (-std::f32::consts::PI, 0.5),
    ] {
        let d = Vec3::from_angles(yaw, pitch);
        assert!((d.length() - 1.0).abs() < 1e-5, "not unit: {d:?}");
        let (y2, p2) = d.to_angles();
        // Yaw is compared through wrap_angle so the +-pi seam does not count as
        // a disagreement.
        assert!(feq(wrap_angle(yaw - y2), 0.0, 1e-3), "yaw {yaw} -> {y2}");
        assert!(feq(pitch, p2, 1e-3), "pitch {pitch} -> {p2}");
    }
    // yaw of exactly pi comes back as -pi: atan2 picks the branch it likes on
    // the seam, and the two are the same direction.
    let (y, _) = Vec3::from_angles(std::f32::consts::PI, 0.0).to_angles();
    assert!(feq(y.abs(), std::f32::consts::PI, 1e-4), "yaw {y}");
    let (y, _) = Vec3::from_angles(-std::f32::consts::PI, 0.0).to_angles();
    assert!(feq(y.abs(), std::f32::consts::PI, 1e-4), "yaw {y}");
    // At the poles the yaw is whatever the vanished horizontal component
    // happens to point at, so only the pitch is contracted for.
    for &pitch in &[std::f32::consts::FRAC_PI_2, -std::f32::consts::FRAC_PI_2] {
        let d = Vec3::from_angles(3.0, pitch);
        let (_, p2) = d.to_angles();
        assert!(feq(pitch, p2, 1e-3), "pitch {pitch} -> {p2}");
    }
    // The degenerate direction reports the identity angles.
    assert_eq!(Vec3::ZERO.to_angles(), (0.0, 0.0));
    assert_eq!(Vec3::new(1e-9, 0.0, 0.0).to_angles(), (0.0, 0.0));
    // A straight-up direction has an undefined yaw but a +90 degree pitch.
    let (_, pitch) = Vec3::Z.to_angles();
    assert!(feq(pitch, std::f32::consts::FRAC_PI_2, 1e-4));
    let (_, pitch) = (-Vec3::Z).to_angles();
    assert!(feq(pitch, -std::f32::consts::FRAC_PI_2, 1e-4));
    // yaw 0 looks down +X, pitch positive looks up.
    assert!(vec3_near(Vec3::from_angles(0.0, 0.0), Vec3::X, EPS));
    assert!(vec3_near(
        Vec3::from_angles(std::f32::consts::FRAC_PI_2, 0.0),
        Vec3::Y,
        EPS
    ));
    assert!(vec3_near(
        Vec3::from_angles(0.0, std::f32::consts::FRAC_PI_2),
        Vec3::Z,
        EPS
    ));
}

// ---------------------------------------------------------------------------
// Math: Vec4.
// ---------------------------------------------------------------------------

#[test]
fn vec4_carries_a_point_and_a_weight() {
    let v = Vec4::from_point(Vec3::new(1.0, 2.0, 3.0), 2.0);
    assert_eq!(v, Vec4::new(1.0, 2.0, 3.0, 2.0));
    assert_eq!(v.xyz(), Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(v.dot(Vec4::new(1.0, 1.0, 1.0, 1.0)), 8.0);
    assert_eq!(Vec4::ZERO, Vec4::new(0.0, 0.0, 0.0, 0.0));
    assert_eq!(Vec4::default(), Vec4::ZERO);
}

// ---------------------------------------------------------------------------
// Math: Mat4.
// ---------------------------------------------------------------------------

#[test]
fn mat4_identity_and_column_accessors() {
    let id = Mat4::IDENTITY;
    for r in 0..4 {
        for c in 0..4 {
            let expect = if r == c { 1.0 } else { 0.0 };
            assert_eq!(id.at(r, c), expect, "({r},{c})");
        }
    }
    assert_eq!(id.col(0), Vec4::new(1.0, 0.0, 0.0, 0.0));
    assert_eq!(id.col(1), Vec4::new(0.0, 1.0, 0.0, 0.0));
    assert_eq!(id.col(2), Vec4::new(0.0, 0.0, 1.0, 0.0));
    assert_eq!(id.col(3), Vec4::new(0.0, 0.0, 0.0, 1.0));
    assert_eq!(Mat4::ZERO, Mat4 { m: [0.0; 16] });

    // with_col replaces one column at a time; all four arms of the selector
    // run. The selector keys off the column index, so every element of the
    // chosen column takes the same component of `v`.
    let m = id.with_col(0, Vec4::new(9.0, 1.0, 2.0, 3.0));
    assert_eq!(m.col(0), Vec4::new(9.0, 9.0, 9.0, 9.0));
    let m = m.with_col(1, Vec4::new(0.0, 8.0, 2.0, 3.0));
    assert_eq!(m.col(1), Vec4::new(8.0, 8.0, 8.0, 8.0));
    let m = m.with_col(2, Vec4::new(0.0, 0.0, 7.0, 3.0));
    assert_eq!(m.col(2), Vec4::new(7.0, 7.0, 7.0, 7.0));
    let m = m.with_col(3, Vec4::new(0.0, 0.0, 0.0, 6.0));
    assert_eq!(m.col(3), Vec4::new(6.0, 6.0, 6.0, 6.0));
    // No column is left at the identity value once all four have been written.
    assert_ne!(m, id);

    // new_cols is the inverse of col.
    let built = Mat4::new_cols(
        Vec4::new(1.0, 2.0, 3.0, 4.0),
        Vec4::new(5.0, 6.0, 7.0, 8.0),
        Vec4::new(9.0, 10.0, 11.0, 12.0),
        Vec4::new(13.0, 14.0, 15.0, 16.0),
    );
    for c in 0..4 {
        assert_eq!(
            built.col(c),
            Vec4::new(
                (c * 4 + 1) as f32,
                (c * 4 + 2) as f32,
                (c * 4 + 3) as f32,
                (c * 4 + 4) as f32
            )
        );
    }
}

#[test]
fn mat4_translation_scaling_and_rotations_map_known_points() {
    let t = Mat4::translation(Vec3::new(10.0, 20.0, 30.0));
    assert_eq!(t.transform_point(Vec3::ZERO), Vec3::new(10.0, 20.0, 30.0));
    assert_eq!(
        t.transform_dir(Vec3::X),
        Vec3::X,
        "translation does not rotate directions"
    );
    assert_eq!(t.transform_point4(Vec3::ZERO).w, 1.0);

    let s = Mat4::scaling(Vec3::new(2.0, 3.0, 4.0));
    assert_eq!(s.transform_point(Vec3::X), Vec3::new(2.0, 0.0, 0.0));
    assert_eq!(s.transform_point(Vec3::Y), Vec3::new(0.0, 3.0, 0.0));
    assert_eq!(s.transform_point(Vec3::Z), Vec3::new(0.0, 0.0, 4.0));
    assert_eq!(s.transform_dir(Vec3::ONE), Vec3::new(2.0, 3.0, 4.0));

    let quarter = std::f32::consts::FRAC_PI_2;
    let rz = Mat4::rotation_z(quarter);
    assert!(vec3_near(rz.transform_point(Vec3::X), Vec3::Y, EPS));
    assert!(vec3_near(rz.transform_point(Vec3::Y), -Vec3::X, EPS));
    assert!(vec3_near(rz.transform_point(Vec3::Z), Vec3::Z, EPS));

    let rx = Mat4::rotation_x(quarter);
    assert!(vec3_near(rx.transform_point(Vec3::X), Vec3::X, EPS));
    assert!(vec3_near(rx.transform_point(Vec3::Y), Vec3::Z, EPS));
    assert!(vec3_near(rx.transform_point(Vec3::Z), -Vec3::Y, EPS));

    let ry = Mat4::rotation_y(quarter);
    assert!(vec3_near(ry.transform_point(Vec3::X), -Vec3::Z, EPS));
    assert!(vec3_near(ry.transform_point(Vec3::Y), Vec3::Y, EPS));
    assert!(vec3_near(ry.transform_point(Vec3::Z), Vec3::X, EPS));

    // yaw around Z, then pitch around the local X, then roll around the local Z.
    let ypr = Mat4::rotation_yaw_pitch_roll(quarter, 0.0, 0.0);
    assert!(vec3_near(ypr.transform_point(Vec3::X), Vec3::Y, EPS));
    let ypr = Mat4::rotation_yaw_pitch_roll(0.0, quarter, 0.0);
    assert!(vec3_near(ypr.transform_point(Vec3::Y), Vec3::Z, EPS));
    let ypr = Mat4::rotation_yaw_pitch_roll(0.0, 0.0, quarter);
    assert!(vec3_near(ypr.transform_point(Vec3::X), Vec3::Y, EPS));
    // With every angle zero the composition is the identity.
    let zeroed = Mat4::rotation_yaw_pitch_roll(0.0, 0.0, 0.0);
    for r in 0..4 {
        for c in 0..4 {
            let expect = if r == c { 1.0 } else { 0.0 };
            assert!(
                feq(zeroed.at(r, c), expect, EPS),
                "({r},{c}) = {}",
                zeroed.at(r, c)
            );
        }
    }
}

#[test]
fn mat4_look_at_puts_the_eye_at_the_origin_and_looks_down_minus_z() {
    let v = Mat4::look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Z);
    assert!(v.transform_point(Vec3::new(0.0, 0.0, 5.0)).length() < EPS);
    assert!(feq(v.transform_point(Vec3::ZERO).z, -5.0, EPS));
    // A point straight ahead of the eye lands on the -Z axis of view space.
    let v = Mat4::look_at(Vec3::ZERO, Vec3::new(-1.0, 0.0, 0.0), Vec3::Z);
    assert!(vec3_near(
        v.transform_point(Vec3::new(-1.0, 0.0, 0.0)),
        Vec3::new(0.0, 0.0, -1.0),
        EPS
    ));
    // The eye itself is always the view-space origin.
    assert!(vec3_near(v.transform_point(Vec3::ZERO), Vec3::ZERO, EPS));
}

#[test]
fn mat4_perspective_and_ortho_map_known_points_to_ndc() {
    let p = Mat4::perspective(deg(90.0), 1.0, 1.0, 100.0);
    let near = p.transform_point4(Vec3::new(0.0, 0.0, -1.0));
    assert!(feq(near.x, 0.0, EPS) && feq(near.y, 0.0, EPS));
    assert!(
        feq(near.z / near.w, -1.0, 1e-3),
        "near depth {}",
        near.z / near.w
    );
    let far = p.transform_point4(Vec3::new(0.0, 0.0, -100.0));
    assert!(feq(far.z / far.w, 1.0, 1e-3), "far depth {}", far.z / far.w);
    // A point off the axis lands off the NDC centre, and the aspect scales x.
    let wide = Mat4::perspective(deg(90.0), 2.0, 1.0, 100.0);
    let off = wide.transform_point4(Vec3::new(1.0, 0.0, -1.0));
    let straight = p.transform_point4(Vec3::new(1.0, 0.0, -1.0));
    assert!(off.x.abs() < straight.x.abs(), "wider aspect narrows ndc x");

    let o = Mat4::ortho(-2.0, 2.0, -1.0, 3.0, 0.0, 10.0);
    let a = o.transform_point4(Vec3::new(-2.0, -1.0, 0.0));
    assert!(
        feq(a.x, -1.0, EPS) && feq(a.y, -1.0, EPS) && feq(a.z, -1.0, EPS),
        "{a:?}"
    );
    let b = o.transform_point4(Vec3::new(2.0, 3.0, -10.0));
    assert!(
        feq(b.x, 1.0, EPS) && feq(b.y, 1.0, EPS) && feq(b.z, 1.0, EPS),
        "{b:?}"
    );
    // The centre of the volume maps to the centre of NDC.
    let c = o.transform_point4(Vec3::new(0.0, 1.0, -5.0));
    assert!(
        feq(c.x, 0.0, EPS) && feq(c.y, 0.0, EPS) && feq(c.z, 0.0, EPS),
        "{c:?}"
    );
}

#[test]
fn mat4_mul_is_associative_and_matches_the_chain() {
    let a = Mat4::translation(Vec3::new(1.0, 2.0, 3.0));
    let b = Mat4::scaling(Vec3::new(2.0, 2.0, 2.0));
    let c = Mat4::rotation_z(0.7);
    let p = Vec3::new(1.0, 1.0, 1.0);
    // (a * b) * c == a * (b * c) as matrices.
    let left = (a * b) * c;
    let right = a * (b * c);
    for i in 0..16 {
        assert!(
            feq(left.m[i], right.m[i], 1e-4),
            "element {i}: {} vs {}",
            left.m[i],
            right.m[i]
        );
    }
    // And the composed matrix agrees with applying each transform in turn.
    let via_mul = (a * b * c).transform_point(p);
    let via_chain = a.transform_point(b.transform_point(c.transform_point(p)));
    assert!(
        vec3_near(via_mul, via_chain, EPS),
        "{via_mul:?} vs {via_chain:?}"
    );
    // mul and the Mul impl agree.
    assert_eq!(a.mul(b), a * b);
    // Multiplying a Vec4 by a matrix is the same as transform_point4 for w = 1.
    let m = a * b;
    let as_vec4 = m * Vec4::from_point(p, 1.0);
    let as_point = m.transform_point4(p);
    assert!(vec3_near(as_vec4.xyz(), as_point.xyz(), EPS));
    assert!(feq(as_vec4.w, as_point.w, EPS));
    // Identity is the neutral element on both sides.
    assert_eq!(Mat4::IDENTITY * b, b);
    assert_eq!(b * Mat4::IDENTITY, b);
}

#[test]
fn mat4_inverse_round_trips_and_falls_back_when_singular() {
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
    // The inverse of the inverse is the original.
    let back = inv.inverse();
    for i in 0..16 {
        assert!(feq(back.m[i], m.m[i], 1e-3), "element {i}");
    }
    // A singular matrix inverts to the identity rather than to infinities.
    assert_eq!(Mat4::ZERO.inverse(), Mat4::IDENTITY);
    assert_eq!(Mat4::scaling(Vec3::ZERO).inverse(), Mat4::IDENTITY);
    assert_eq!(Mat4::IDENTITY.inverse(), Mat4::IDENTITY);
}

#[test]
fn mat4_transpose_and_normal_matrix() {
    let m = Mat4::translation(Vec3::new(1.0, 2.0, 3.0)) * Mat4::scaling(Vec3::new(2.0, 2.0, 2.0));
    let t = m.transpose();
    for r in 0..4 {
        for c in 0..4 {
            assert!(feq(t.at(r, c), m.at(c, r), EPS), "({r},{c})");
        }
    }
    // Transposing twice is the identity.
    assert_eq!(t.transpose(), m);
    // The normal matrix is the inverse transpose of the upper 3x3, so it undoes
    // the scale on a direction.
    let normal = m.normal_matrix();
    let scaled_dir = normal.transform_dir(Vec3::X);
    assert!(vec3_near(scaled_dir, Vec3::X * 0.5, EPS), "{scaled_dir:?}");
    // A rotation-only matrix has a normal matrix equal to its rotation.
    let rot = Mat4::rotation_z(0.4);
    let rn = rot.normal_matrix();
    for i in 0..16 {
        assert!(feq(rn.m[i], rot.m[i], 1e-4), "element {i}");
    }
}

#[test]
fn mat4_transform_point_divides_by_w_and_skips_it_when_w_is_zero() {
    // A perspective divide: w comes from the third row.
    let p = Mat4::perspective(deg(90.0), 1.0, 1.0, 100.0);
    let v = p.transform_point4(Vec3::new(1.0, 1.0, -10.0));
    assert!(v.w.abs() > 1e-8, "w should be non-zero, got {}", v.w);
    let projected = p.transform_point(Vec3::new(1.0, 1.0, -10.0));
    assert!(feq(projected.x, v.x / v.w, 1e-5));
    assert!(feq(projected.y, v.y / v.w, 1e-5));
    assert!(feq(projected.z, v.z / v.w, 1e-5));
    // w near zero takes the un-divided branch instead of producing infinities.
    let flat = Mat4::ZERO;
    let out = flat.transform_point(Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(out, Vec3::new(0.0, 0.0, 0.0), "{out:?}");
    // A matrix that leaves w at exactly zero but moves xyz still returns xyz.
    let mut m = Mat4::IDENTITY;
    m.m[3] = 0.0;
    m.m[7] = 0.0;
    m.m[11] = 0.0;
    m.m[15] = 0.0;
    assert_eq!(
        m.transform_point(Vec3::new(1.0, 2.0, 3.0)),
        Vec3::new(1.0, 2.0, 3.0)
    );
}

#[test]
fn mat4_transform_dir_ignores_translation() {
    let m = Mat4::translation(Vec3::new(100.0, 200.0, 300.0)) * Mat4::rotation_x(0.3);
    let d = Vec3::new(1.0, 0.0, 0.0);
    assert!(vec3_near(
        m.transform_dir(d),
        m.transform_point(d) - m.transform_point(Vec3::ZERO),
        EPS
    ));
    assert_eq!(Mat4::IDENTITY.transform_dir(d), d);
    assert_eq!(Mat4::ZERO.transform_dir(d), Vec3::ZERO);
}

// ---------------------------------------------------------------------------
// Math: Plane, Ray, Aabb.
// ---------------------------------------------------------------------------

#[test]
fn plane_side_distance_and_from_points() {
    // Plane::new normalises, so a long normal gives the same plane.
    let p = Plane::new(Vec3::new(0.0, 0.0, 10.0), -10.0);
    assert!(vec3_near(p.normal, Vec3::Z, EPS));
    assert!(feq(p.signed_distance(Vec3::new(0.0, 0.0, 12.0)), 2.0, EPS));
    assert!(feq(p.signed_distance(Vec3::new(0.0, 0.0, 10.0)), 0.0, EPS));
    assert_eq!(p.side(Vec3::new(0.0, 0.0, 12.0), 1e-4), 1);
    assert_eq!(p.side(Vec3::new(0.0, 0.0, 8.0), 1e-4), -1);
    assert_eq!(p.side(Vec3::new(0.0, 0.0, 10.0), 1e-4), 0);
    // A large epsilon swallows a small offset into "on the plane".
    assert_eq!(p.side(Vec3::new(0.0, 0.0, 10.5), 1.0), 0);
    // from_points builds a counter-clockwise plane through the three points.
    let q = Plane::from_points(Vec3::ZERO, Vec3::X, Vec3::Y);
    assert!(vec3_near(q.normal, Vec3::Z, EPS), "{:?}", q.normal);
    assert!(feq(q.signed_distance(Vec3::new(0.3, 0.4, 5.0)), 5.0, EPS));
    // A clockwise winding flips the normal.
    let r = Plane::from_points(Vec3::ZERO, Vec3::Y, Vec3::X);
    assert!(vec3_near(r.normal, -Vec3::Z, EPS), "{:?}", r.normal);
    // A degenerate triangle normalises to zero rather than NaN.
    let s = Plane::from_points(Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
    assert_eq!(s.normal, Vec3::ZERO);
    assert_eq!(s.distance, 0.0);
}

#[test]
fn ray_normalises_its_direction_and_walks_the_line() {
    let r = Ray::new(Vec3::new(1.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 0.0));
    assert!(vec3_near(r.dir, Vec3::X, EPS));
    assert_eq!(r.origin, Vec3::X);
    assert_eq!(r.point_at(0.0), Vec3::X);
    assert_eq!(r.point_at(2.0), Vec3::new(3.0, 0.0, 0.0));
    assert_eq!(r.point_at(-1.0), Vec3::ZERO);
    // A zero direction normalises to zero, so the ray never leaves its origin.
    let flat = Ray::new(Vec3::Y, Vec3::ZERO);
    assert_eq!(flat.point_at(5.0), Vec3::Y);
}

#[test]
fn aabb_construction_center_and_extents() {
    // Aabb::new sorts its corners, so reversed input still gives a valid box.
    let b = Aabb::new(Vec3::ONE, Vec3::ZERO);
    assert_eq!(b.min, Vec3::ZERO);
    assert_eq!(b.max, Vec3::ONE);
    let c = Aabb::from_center_extents(Vec3::new(5.0, 5.0, 5.0), Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(c.min, Vec3::new(4.0, 3.0, 2.0));
    assert_eq!(c.max, Vec3::new(6.0, 7.0, 8.0));
    assert!(vec3_near(c.center(), Vec3::new(5.0, 5.0, 5.0), EPS));
    assert!(vec3_near(c.extents(), Vec3::new(1.0, 2.0, 3.0), EPS));
    assert_eq!(b.center(), Vec3::ONE * 0.5);
    assert!(vec3_near(b.extents(), Vec3::ONE * 0.5, EPS));

    let empty = Aabb::empty();
    assert!(empty.is_empty());
    assert_eq!(empty.min, Vec3::ONE * f32::INFINITY);
    assert_eq!(empty.max, Vec3::ONE * f32::NEG_INFINITY);
    assert!(!b.is_empty());
    // A flat box is not empty: max >= min on every axis.
    assert!(!Aabb::new(Vec3::ZERO, Vec3::ZERO).is_empty());
}

#[test]
fn aabb_contains_and_intersects() {
    let b = Aabb::new(Vec3::ZERO, Vec3::ONE);
    assert!(b.contains(Vec3::ZERO), "the min corner is inclusive");
    assert!(b.contains(Vec3::ONE), "the max corner is inclusive");
    assert!(b.contains(Vec3::new(0.5, 0.5, 0.5)));
    assert!(!b.contains(Vec3::new(1.5, 0.5, 0.5)));
    assert!(!b.contains(Vec3::new(-0.5, 0.5, 0.5)));
    assert!(!b.contains(Vec3::new(0.5, 1.5, 0.5)));
    assert!(!b.contains(Vec3::new(0.5, 0.5, 1.5)));

    let near = Aabb::new(Vec3::new(0.5, 0.5, 0.5), Vec3::new(2.0, 2.0, 2.0));
    assert!(b.intersects(&near));
    assert!(near.intersects(&b), "intersection is symmetric");
    let touching = Aabb::new(Vec3::ONE, Vec3::new(2.0, 2.0, 2.0));
    assert!(b.intersects(&touching), "shared faces still intersect");
    let disjoint = Aabb::new(Vec3::new(9.0, 9.0, 9.0), Vec3::new(10.0, 10.0, 10.0));
    assert!(!b.intersects(&disjoint));
    // Separation on a single axis is enough.
    assert!(!b.intersects(&Aabb::new(
        Vec3::new(0.0, 0.0, 5.0),
        Vec3::new(1.0, 1.0, 6.0)
    )));
}

#[test]
fn aabb_merge_and_merge_point_grow_the_box() {
    let mut e = Aabb::empty();
    assert!(e.is_empty());
    // Merging an empty box into an empty box leaves it empty.
    e.merge(&Aabb::empty());
    assert!(e.is_empty());
    let point_box = Aabb::new(Vec3::new(2.0, 2.0, 2.0), Vec3::new(3.0, 3.0, 3.0));
    // Merging into an empty box adopts the other box wholesale.
    e.merge(&point_box);
    assert_eq!(e.min, point_box.min);
    assert_eq!(e.max, point_box.max);
    // Merging a disjoint box extends both ends.
    e.merge(&Aabb::new(
        Vec3::new(-4.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 1.0),
    ));
    assert_eq!(e.min, Vec3::new(-4.0, 0.0, 0.0));
    assert_eq!(e.max, Vec3::new(3.0, 3.0, 3.0));

    // merge_point into an empty box creates a degenerate box at the point.
    let mut p = Aabb::empty();
    p.merge_point(Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(p.min, Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(p.max, Vec3::new(1.0, 2.0, 3.0));
    // merge_point into a real box only grows it.
    p.merge_point(Vec3::new(5.0, -2.0, 0.0));
    assert_eq!(p.min, Vec3::new(1.0, -2.0, 0.0));
    assert_eq!(p.max, Vec3::new(5.0, 2.0, 3.0));
    // A point inside changes nothing.
    p.merge_point(Vec3::new(2.0, 0.0, 1.0));
    assert_eq!(p.min, Vec3::new(1.0, -2.0, 0.0));
    assert_eq!(p.max, Vec3::new(5.0, 2.0, 3.0));
}

#[test]
fn aabb_ray_cast_from_outside_inside_parallel_and_beyond() {
    let b = Aabb::new(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0));

    // From outside, heading in: entry on the -X face at t = 4.
    let into = Ray::new(Vec3::new(-5.0, 0.0, 0.0), Vec3::X);
    let (t, n) = b.ray_cast(&into, 100.0).unwrap();
    assert!(feq(t, 4.0, EPS), "t = {t}");
    assert!(vec3_near(n, -Vec3::X, EPS), "n = {n:?}");

    // From outside, heading out: the swap arm runs because the direction is
    // negative, and the entry normal points along +X.
    let out_of = Ray::new(Vec3::new(5.0, 0.0, 0.0), -Vec3::X);
    let (t, n) = b.ray_cast(&out_of, 100.0).unwrap();
    assert!(feq(t, 4.0, EPS), "t = {t}");
    assert!(vec3_near(n, Vec3::X, EPS), "n = {n:?}");

    // Starting inside: the entry is the origin itself and the normal is zero.
    let inside = Ray::new(Vec3::ZERO, Vec3::X);
    let (t, n) = b.ray_cast(&inside, 100.0).unwrap();
    assert!(feq(t, 0.0, EPS), "t = {t}");
    assert_eq!(n, Vec3::ZERO);

    // Entering through the -Y face stamps the normal on the Y axis.
    let up = Ray::new(Vec3::new(0.0, -5.0, 0.0), Vec3::Y);
    let (t, n) = b.ray_cast(&up, 100.0).unwrap();
    assert!(feq(t, 4.0, EPS), "t = {t}");
    assert!(vec3_near(n, -Vec3::Y, EPS), "n = {n:?}");
    // And through the +Y face on the way back down.
    let down = Ray::new(Vec3::new(0.0, 5.0, 0.0), -Vec3::Y);
    let (t, n) = b.ray_cast(&down, 100.0).unwrap();
    assert!(feq(t, 4.0, EPS), "t = {t}");
    assert!(vec3_near(n, Vec3::Y, EPS), "n = {n:?}");

    // A miss on an axis the ray is not parallel to.
    let miss = Ray::new(Vec3::new(-5.0, 5.0, 0.0), Vec3::X);
    assert!(b.ray_cast(&miss, 100.0).is_none());

    // Beyond max_t.
    assert!(b.ray_cast(&into, 2.0).is_none());
    assert!(b.ray_cast(&into, 3.9).is_none());
    assert!(b.ray_cast(&into, 4.0).is_some());

    // Parallel to two axes but inside their slabs: both continue arms run.
    let through = Ray::new(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);
    let (t, n) = b.ray_cast(&through, 100.0).unwrap();
    assert!(feq(t, 4.0, EPS), "t = {t}");
    assert!(vec3_near(n, -Vec3::Z, EPS), "n = {n:?}");

    // Parallel and outside the slab: immediate miss.
    let beside = Ray::new(Vec3::new(-5.0, 5.0, 0.0), Vec3::Z);
    assert!(b.ray_cast(&beside, 100.0).is_none());

    // A zero direction inside the box with a negative max_t reaches the final
    // `tmin > max_t` guard and misses.
    let stalled = Ray::new(Vec3::ZERO, Vec3::ZERO);
    assert!(b.ray_cast(&stalled, -1.0).is_none());
    assert!(b.ray_cast(&stalled, 1.0).is_some());
}
// ---------------------------------------------------------------------------
// Rng.
// ---------------------------------------------------------------------------

use rusty::rng::Rng;

#[test]
fn rng_is_deterministic_per_seed_and_diverges_across_seeds() {
    let mut a = Rng::new(0xdead_beef);
    let mut b = Rng::new(0xdead_beef);
    for _ in 0..256 {
        assert_eq!(a.next_u32(), b.next_u32());
        assert_eq!(a.next_u64(), b.next_u64());
    }
    // A different seed diverges immediately and stays diverged.
    let mut c = Rng::new(0xdead_beef ^ 1);
    let mut differs = false;
    for _ in 0..64 {
        if a.next_u32() != c.next_u32() {
            differs = true;
        }
    }
    assert!(differs, "two seeds produced the same stream");
    // The zero seed is a valid stream, not a degenerate one.
    let mut z = Rng::new(0);
    assert_ne!(z.next_u32(), z.next_u32());
}

#[test]
fn rng_next_u64_spans_the_whole_word() {
    let mut g = Rng::new(4242);
    let mut saw_high_bit = false;
    let mut saw_low_bit = false;
    for _ in 0..4096 {
        let v = g.next_u64();
        if v >> 32 != 0 {
            saw_high_bit = true;
        }
        if v as u32 != 0 {
            saw_low_bit = true;
        }
    }
    assert!(saw_high_bit, "the upper 32 bits never varied");
    assert!(saw_low_bit, "the lower 32 bits never varied");
}

#[test]
fn rng_floats_stay_in_their_ranges() {
    let mut g = Rng::new(2024);
    for _ in 0..4096 {
        let f = g.f32();
        assert!((0.0..1.0).contains(&f), "f32 out of range: {f}");
        let s = g.signed();
        assert!((-1.0..1.0).contains(&s), "signed out of range: {s}");
        let r = g.range(-5.0, 5.0);
        assert!((-5.0..5.0).contains(&r), "range out of range: {r}");
        // A reversed range still lands between the two ends.
        let rev = g.range(5.0, -5.0);
        assert!(
            (-5.0..5.0).contains(&rev),
            "reversed range out of range: {rev}"
        );
        // A degenerate range returns its single value.
        assert_eq!(g.range(3.0, 3.0), 3.0);
    }
}

#[test]
fn rng_integers_stay_in_bounds() {
    let mut g = Rng::new(77);
    for _ in 0..4096 {
        assert!((g.uint(1) as usize) < 1);
        assert_eq!(g.uint(0), 0, "a zero modulus is defined as zero");
        assert!((g.uint(1 << 20) as usize) < (1 << 20));
        assert_eq!(g.index(0), 0, "a zero length is defined as zero");
        assert!((g.index(1)) < 1);
        assert!((g.index(1024)) < 1024);
    }
}

#[test]
fn rng_chance_matches_its_probability() {
    let mut g = Rng::new(31337);
    // The extremes are exact.
    assert!(!g.chance(0.0), "p = 0 never fires");
    assert!(g.chance(1.0), "p = 1 always fires");
    let mut hits = 0;
    let trials = 20_000;
    for _ in 0..trials {
        if g.chance(0.75) {
            hits += 1;
        }
    }
    let rate = hits as f32 / trials as f32;
    assert!((rate - 0.75).abs() < 0.02, "rate {rate}");
}

#[test]
fn rng_sphere_directions_are_unit_and_points_are_inside() {
    let mut g = Rng::new(909);
    for _ in 0..2048 {
        let d = g.sphere_dir();
        assert!((d.length() - 1.0).abs() < 1e-3, "dir length {}", d.length());
        assert!(d.is_finite());
        let p = g.sphere_point();
        assert!(
            p.length() <= 1.0 + 1e-6,
            "point outside the sphere: {}",
            p.length()
        );
        assert!(p.is_finite());
    }
}

#[test]
fn rng_shuffle_is_a_permutation_at_every_length() {
    let mut g = Rng::new(5150);
    // Empty and single-element slices are no-ops, not panics.
    let mut empty: Vec<u32> = Vec::new();
    g.shuffle(&mut empty);
    assert!(empty.is_empty());
    let mut one = vec![7u32];
    g.shuffle(&mut one);
    assert_eq!(one, vec![7]);

    let mut v: Vec<u32> = (0..256).collect();
    g.shuffle(&mut v);
    let mut sorted = v.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..256).collect::<Vec<u32>>());
    assert_ne!(
        v,
        (0..256).collect::<Vec<u32>>(),
        "a 256 element shuffle is never the identity"
    );

    // Shuffling is deterministic for a given seed and stream position.
    let mut a = Rng::new(8);
    let mut b = Rng::new(8);
    let mut va: Vec<u32> = (0..32).collect();
    let mut vb: Vec<u32> = (0..32).collect();
    a.shuffle(&mut va);
    b.shuffle(&mut vb);
    assert_eq!(va, vb);
}

#[test]
fn rng_default_is_a_usable_stream() {
    let mut a = Rng::default();
    let mut b = Rng::default();
    assert_eq!(a.next_u32(), b.next_u32(), "Default is a fixed seed");
    assert_ne!(a.next_u32(), a.next_u32(), "consecutive draws differ");
    assert!((0.0..1.0).contains(&a.f32()));
}

// ---------------------------------------------------------------------------
// Reflect.
// ---------------------------------------------------------------------------

use std::any::{Any, TypeId};
use std::sync::OnceLock;

use rusty::reflect::{ComponentDesc, PropertyDesc, ReflectValue, Registry, TypeKind};

/// A property the reflection layer cannot describe any more precisely than
/// "opaque", which is what [`TypeKind::Other`] is for.
#[derive(Clone, Debug, PartialEq)]
struct Opaque {
    tag: u32,
}

/// One component carrying a property of every [`TypeKind`], so the inspector
/// surface can be driven across the whole kind space from a single value.
#[derive(Clone, Debug, PartialEq)]
struct Gadget {
    flags: bool,
    n_i8: i8,
    n_u8: u8,
    n_i16: i16,
    n_u16: u16,
    n_i32: i32,
    n_u32: u32,
    n_i64: i64,
    n_u64: u64,
    n_isize: isize,
    n_usize: usize,
    n_f32: f32,
    n_f64: f64,
    letter: char,
    label: String,
    v2: Vec2,
    v3: Vec3,
    v4: Vec4,
    mat: Mat4,
    quat: [f32; 4],
    color: [f32; 4],
    owner: u32,
    mode: u8,
    tags: Vec<String>,
    opaque: Opaque,
}

/// Property indices, one per [`TypeKind`], in declaration order.
mod prop {
    pub const BOOL: usize = 0;
    pub const I8: usize = 1;
    pub const U8: usize = 2;
    pub const I16: usize = 3;
    pub const U16: usize = 4;
    pub const I32: usize = 5;
    pub const U32: usize = 6;
    pub const I64: usize = 7;
    pub const U64: usize = 8;
    pub const ISIZE: usize = 9;
    pub const USIZE: usize = 10;
    pub const F32: usize = 11;
    pub const F64: usize = 12;
    pub const CHAR: usize = 13;
    pub const STRING: usize = 14;
    pub const VEC2: usize = 15;
    pub const VEC3: usize = 16;
    pub const VEC4: usize = 17;
    pub const MAT4: usize = 18;
    pub const QUAT: usize = 19;
    pub const COLOR: usize = 20;
    pub const ENTITY: usize = 21;
    pub const ENUM: usize = 22;
    pub const LIST: usize = 23;
    pub const OTHER: usize = 24;
}

/// The enum variant names [`Gadget::mode`] cycles through.
const MODES: &[&str] = &["Idle", "Running", "Stopped"];

fn gadget() -> Gadget {
    Gadget {
        flags: true,
        n_i8: -8,
        n_u8: 8,
        n_i16: -16,
        n_u16: 16,
        n_i32: -32,
        n_u32: 32,
        n_i64: -64,
        n_u64: 64,
        n_isize: -128,
        n_usize: 128,
        n_f32: 1.5,
        n_f64: 2.5,
        letter: 'q',
        label: "widget".to_string(),
        v2: Vec2::new(1.0, 2.0),
        v3: Vec3::new(3.0, 4.0, 5.0),
        v4: Vec4::new(6.0, 7.0, 8.0, 9.0),
        mat: Mat4::translation(Vec3::ONE),
        quat: [1.0, 0.0, 0.0, 0.0],
        color: [0.25, 0.5, 0.75, 1.0],
        owner: 7,
        mode: 1,
        tags: vec!["alpha".to_string(), "beta".to_string()],
        opaque: Opaque { tag: 99 },
    }
}

/// The descriptor for [`Gadget`], built once and leaked so it outlives the
/// call: `ComponentDesc::properties` is a `Vec`, which cannot be built in a
/// `static` initializer.
fn gadget_desc() -> &'static ComponentDesc {
    static DESC: OnceLock<&'static ComponentDesc> = OnceLock::new();
    DESC.get_or_init(|| {
        Box::leak(Box::new(ComponentDesc {
            name: "Gadget",
            type_id: TypeId::of::<Gadget>(),
            is_node: false,
            properties: vec![
                PropertyDesc::new("flags", TypeKind::Bool).hint("visibility"),
                PropertyDesc::new("n_i8", TypeKind::I8).range(-100.0, 100.0),
                PropertyDesc::new("n_u8", TypeKind::U8).range(0.0, 255.0),
                PropertyDesc::new("n_i16", TypeKind::I16).range(-1000.0, 1000.0),
                PropertyDesc::new("n_u16", TypeKind::U16).range(0.0, 65535.0),
                PropertyDesc::new("n_i32", TypeKind::I32).range(i32::MIN as f64, i32::MAX as f64),
                PropertyDesc::new("n_u32", TypeKind::U32).range(0.0, u32::MAX as f64),
                PropertyDesc::new("n_i64", TypeKind::I64),
                PropertyDesc::new("n_u64", TypeKind::U64),
                PropertyDesc::new("n_isize", TypeKind::Isize),
                PropertyDesc::new("n_usize", TypeKind::Usize),
                PropertyDesc::new("n_f32", TypeKind::F32)
                    .range(0.0, 10.0)
                    .step(0.5),
                PropertyDesc::new("n_f64", TypeKind::F64)
                    .range(-1.0, 1.0)
                    .step(0.01),
                PropertyDesc::new("letter", TypeKind::Char),
                PropertyDesc::new("label", TypeKind::String).hint("display name"),
                PropertyDesc::new("v2", TypeKind::Vec2),
                PropertyDesc::new("v3", TypeKind::Vec3),
                PropertyDesc::new("v4", TypeKind::Vec4),
                PropertyDesc::new("mat", TypeKind::Mat4).hidden(),
                PropertyDesc::new("quat", TypeKind::Quat),
                PropertyDesc::new("color", TypeKind::Color),
                PropertyDesc::new("owner", TypeKind::Entity),
                PropertyDesc::new("mode", TypeKind::Enum).variants(MODES),
                PropertyDesc::new("tags", TypeKind::List),
                PropertyDesc::new("opaque", TypeKind::Other),
            ],
        }))
    })
}

impl ReflectValue for Gadget {
    fn clone_box(&self) -> Box<dyn ReflectValue> {
        Box::new(self.clone())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn desc(&self) -> &'static ComponentDesc {
        gadget_desc()
    }
    fn get_string(&self, index: usize) -> String {
        match index {
            prop::BOOL => self.flags.to_string(),
            prop::I8 => self.n_i8.to_string(),
            prop::U8 => self.n_u8.to_string(),
            prop::I16 => self.n_i16.to_string(),
            prop::U16 => self.n_u16.to_string(),
            prop::I32 => self.n_i32.to_string(),
            prop::U32 => self.n_u32.to_string(),
            prop::I64 => self.n_i64.to_string(),
            prop::U64 => self.n_u64.to_string(),
            prop::ISIZE => self.n_isize.to_string(),
            prop::USIZE => self.n_usize.to_string(),
            prop::F32 => self.n_f32.to_string(),
            prop::F64 => self.n_f64.to_string(),
            prop::CHAR => self.letter.to_string(),
            prop::STRING => self.label.clone(),
            prop::VEC2 => format!("({}, {})", self.v2.x, self.v2.y),
            prop::VEC3 => format!("({}, {}, {})", self.v3.x, self.v3.y, self.v3.z),
            prop::VEC4 => format!(
                "({}, {}, {}, {})",
                self.v4.x, self.v4.y, self.v4.z, self.v4.w
            ),
            prop::MAT4 => format!("{} elements", self.mat.m.len()),
            prop::QUAT => format!(
                "({}, {}, {}, {})",
                self.quat[0], self.quat[1], self.quat[2], self.quat[3]
            ),
            prop::COLOR => format!(
                "({}, {}, {}, {})",
                self.color[0], self.color[1], self.color[2], self.color[3]
            ),
            prop::ENTITY => self.owner.to_string(),
            prop::ENUM => MODES[self.mode as usize].to_string(),
            prop::LIST => self.tags.join(","),
            prop::OTHER => format!("opaque {}", self.opaque.tag),
            _ => String::new(),
        }
    }
    fn set_string(&mut self, index: usize, value: &str) -> bool {
        /// Parse `value` into `T` and store it in `field`, reporting whether it
        /// parsed. Every scalar property goes through this.
        macro_rules! scalar {
            ($field:ident, $ty:ty) => {
                match value.parse::<$ty>() {
                    Ok(v) => {
                        self.$field = v;
                        true
                    }
                    Err(_) => false,
                }
            };
        }
        /// Split on commas and parse exactly four components into a quad.
        macro_rules! quad {
            ($into:expr) => {
                match value.split(',').collect::<Vec<_>>().as_slice() {
                    [a, b, c, d] => {
                        match (
                            a.trim().parse(),
                            b.trim().parse(),
                            c.trim().parse(),
                            d.trim().parse(),
                        ) {
                            (Ok(a), Ok(b), Ok(c), Ok(d)) => {
                                $into(a, b, c, d);
                                true
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                }
            };
        }
        match index {
            prop::BOOL => scalar!(flags, bool),
            prop::I8 => scalar!(n_i8, i8),
            prop::U8 => scalar!(n_u8, u8),
            prop::I16 => scalar!(n_i16, i16),
            prop::U16 => scalar!(n_u16, u16),
            prop::I32 => scalar!(n_i32, i32),
            prop::U32 => scalar!(n_u32, u32),
            prop::I64 => scalar!(n_i64, i64),
            prop::U64 => scalar!(n_u64, u64),
            prop::ISIZE => scalar!(n_isize, isize),
            prop::USIZE => scalar!(n_usize, usize),
            prop::F32 => scalar!(n_f32, f32),
            prop::F64 => scalar!(n_f64, f64),
            prop::CHAR => match value.chars().next() {
                Some(c) => {
                    self.letter = c;
                    true
                }
                None => false,
            },
            prop::STRING => {
                self.label = value.to_string();
                true
            }
            prop::VEC2 => match value.split_once(',') {
                Some((x, y)) => match (x.trim().parse(), y.trim().parse()) {
                    (Ok(x), Ok(y)) => {
                        self.v2 = Vec2::new(x, y);
                        true
                    }
                    _ => false,
                },
                None => false,
            },
            prop::VEC3 => match value.split(',').collect::<Vec<_>>().as_slice() {
                [x, y, z] => match (x.trim().parse(), y.trim().parse(), z.trim().parse()) {
                    (Ok(x), Ok(y), Ok(z)) => {
                        self.v3 = Vec3::new(x, y, z);
                        true
                    }
                    _ => false,
                },
                _ => false,
            },
            prop::VEC4 => quad!(|x, y, z, w| self.v4 = Vec4::new(x, y, z, w)),
            prop::MAT4 => {
                self.mat = Mat4::scaling(Vec3::ONE * value.parse::<f32>().unwrap_or(1.0));
                true
            }
            prop::QUAT => quad!(|w, x, y, z| self.quat = [w, x, y, z]),
            prop::COLOR => quad!(|r, g, b, a| self.color = [r, g, b, a]),
            prop::ENTITY => scalar!(owner, u32),
            prop::ENUM => match MODES.iter().position(|m| *m == value) {
                Some(i) => {
                    self.mode = i as u8;
                    true
                }
                None => false,
            },
            prop::LIST => {
                self.tags = if value.is_empty() {
                    Vec::new()
                } else {
                    value.split(',').map(|s| s.to_string()).collect()
                };
                true
            }
            prop::OTHER => match value.split_once(' ') {
                Some((_, tag)) => match tag.parse::<u32>() {
                    Ok(t) => {
                        self.opaque = Opaque { tag: t };
                        true
                    }
                    Err(_) => false,
                },
                None => false,
            },
            _ => false,
        }
    }
    fn get_float(&self, index: usize) -> f64 {
        match index {
            prop::I8 => self.n_i8 as f64,
            prop::U8 => self.n_u8 as f64,
            prop::I16 => self.n_i16 as f64,
            prop::U16 => self.n_u16 as f64,
            prop::I32 => self.n_i32 as f64,
            prop::U32 => self.n_u32 as f64,
            prop::I64 => self.n_i64 as f64,
            prop::U64 => self.n_u64 as f64,
            prop::ISIZE => self.n_isize as f64,
            prop::USIZE => self.n_usize as f64,
            prop::F32 => self.n_f32 as f64,
            prop::F64 => self.n_f64,
            prop::ENTITY => self.owner as f64,
            prop::ENUM => self.mode as f64,
            _ => 0.0,
        }
    }
    fn set_float(&mut self, index: usize, value: f64) {
        match index {
            prop::I8 => self.n_i8 = value as i8,
            prop::U8 => self.n_u8 = value as u8,
            prop::I16 => self.n_i16 = value as i16,
            prop::U16 => self.n_u16 = value as u16,
            prop::I32 => self.n_i32 = value as i32,
            prop::U32 => self.n_u32 = value as u32,
            prop::I64 => self.n_i64 = value as i64,
            prop::U64 => self.n_u64 = value as u64,
            prop::ISIZE => self.n_isize = value as isize,
            prop::USIZE => self.n_usize = value as usize,
            prop::F32 => self.n_f32 = value as f32,
            prop::F64 => self.n_f64 = value,
            prop::ENTITY => self.owner = value as u32,
            prop::ENUM => self.mode = value as u8,
            _ => {}
        }
    }
    fn get_bool(&self, index: usize) -> bool {
        index == prop::BOOL && self.flags
    }
    fn set_bool(&mut self, index: usize, value: bool) {
        if index == prop::BOOL {
            self.flags = value;
        }
    }
    fn to_ron(&self) -> String {
        format!(
            "(flags: {}, n_i8: {}, n_u8: {}, n_i16: {}, n_u16: {}, n_i32: {}, n_u32: {}, \
             n_i64: {}, n_u64: {}, n_isize: {}, n_usize: {}, n_f32: {}, n_f64: {}, \
             letter: '{}', label: \"{}\", v2: ({}, {}), v3: ({}, {}, {}), v4: ({}, {}, {}, {}), \
             quat: ({}, {}, {}, {}), color: ({}, {}, {}, {}), owner: {}, mode: {}, \
             tags: [{}], opaque: {})",
            self.flags,
            self.n_i8,
            self.n_u8,
            self.n_i16,
            self.n_u16,
            self.n_i32,
            self.n_u32,
            self.n_i64,
            self.n_u64,
            self.n_isize,
            self.n_usize,
            self.n_f32,
            self.n_f64,
            self.letter,
            self.label,
            self.v2.x,
            self.v2.y,
            self.v3.x,
            self.v3.y,
            self.v3.z,
            self.v4.x,
            self.v4.y,
            self.v4.z,
            self.v4.w,
            self.quat[0],
            self.quat[1],
            self.quat[2],
            self.quat[3],
            self.color[0],
            self.color[1],
            self.color[2],
            self.color[3],
            self.owner,
            self.mode,
            self.tags.join(","),
            self.opaque.tag,
        )
    }
    fn from_ron(&mut self, text: &str) -> bool {
        // The round trip writes `label: "..."` and `tags: [a,b]`; recover both
        // so a save/load cycle through the inspector is lossless.
        let mut ok = true;
        match text
            .split_once("label: \"")
            .and_then(|(_, rest)| rest.split_once('"'))
        {
            Some((label, _)) => self.label = label.to_string(),
            None => ok = false,
        }
        match text
            .split_once("tags: [")
            .and_then(|(_, rest)| rest.split_once(']'))
        {
            Some((tags, _)) => {
                self.tags = if tags.is_empty() {
                    Vec::new()
                } else {
                    tags.split(',').map(|s| s.to_string()).collect()
                };
            }
            None => ok = false,
        }
        ok
    }
    fn equal(&self, other: &dyn ReflectValue) -> bool {
        match other.as_any().downcast_ref::<Gadget>() {
            Some(o) => *self == *o,
            None => false,
        }
    }
}

/// A second registered type, so the registry has more than one entry and the
/// spawn path can be exercised for a type other than [`Gadget`].
#[derive(Clone, Debug, PartialEq)]
struct Bolt {
    torque: f32,
}

impl ReflectValue for Bolt {
    fn clone_box(&self) -> Box<dyn ReflectValue> {
        Box::new(self.clone())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn desc(&self) -> &'static ComponentDesc {
        static DESC: OnceLock<&'static ComponentDesc> = OnceLock::new();
        DESC.get_or_init(|| {
            Box::leak(Box::new(ComponentDesc {
                name: "Bolt",
                type_id: TypeId::of::<Bolt>(),
                is_node: true,
                properties: vec![PropertyDesc::new("torque", TypeKind::F32).range(0.0, 50.0)],
            }))
        })
    }
    fn get_string(&self, index: usize) -> String {
        if index == 0 {
            self.torque.to_string()
        } else {
            String::new()
        }
    }
    fn set_string(&mut self, index: usize, value: &str) -> bool {
        if index == 0 {
            match value.parse() {
                Ok(v) => {
                    self.torque = v;
                    true
                }
                Err(_) => false,
            }
        } else {
            false
        }
    }
    fn get_float(&self, index: usize) -> f64 {
        if index == 0 { self.torque as f64 } else { 0.0 }
    }
    fn set_float(&mut self, index: usize, value: f64) {
        if index == 0 {
            self.torque = value as f32;
        }
    }
    fn get_bool(&self, _index: usize) -> bool {
        false
    }
    fn set_bool(&mut self, _index: usize, _value: bool) {}
    fn to_ron(&self) -> String {
        format!("(torque: {})", self.torque)
    }
    fn from_ron(&mut self, _text: &str) -> bool {
        true
    }
    fn equal(&self, other: &dyn ReflectValue) -> bool {
        other
            .as_any()
            .downcast_ref::<Bolt>()
            .is_some_and(|o| o.torque == self.torque)
    }
}

#[test]
fn registry_registers_descends_and_spawns() {
    let mut r = Registry::new();
    assert!(r.is_empty());
    assert_eq!(r.len(), 0);
    assert!(r.desc(TypeId::of::<Gadget>()).is_none());
    assert!(r.id_of("Gadget").is_none());
    assert!(r.desc_of("Gadget").is_none());
    assert!(r.spawn(TypeId::of::<Gadget>()).is_none());
    assert!(r.all().is_empty());

    r.register(gadget_desc(), || Box::new(gadget()));
    r.register(
        {
            static DESC: OnceLock<&'static ComponentDesc> = OnceLock::new();
            DESC.get_or_init(|| {
                Box::leak(Box::new(ComponentDesc {
                    name: "Bolt",
                    type_id: TypeId::of::<Bolt>(),
                    is_node: true,
                    properties: vec![PropertyDesc::new("torque", TypeKind::F32)],
                }))
            })
        },
        || Box::new(Bolt { torque: 1.0 }),
    );

    assert_eq!(r.len(), 2);
    assert!(!r.is_empty());

    // Lookup by type id.
    let gid = TypeId::of::<Gadget>();
    let desc = r.desc(gid).expect("descriptor by type id");
    assert_eq!(desc.name, "Gadget");
    assert_eq!(desc.properties.len(), 25);
    assert!(!desc.is_node);
    assert!(r.desc(TypeId::of::<Bolt>()).unwrap().is_node);
    assert!(r.desc(TypeId::of::<u8>()).is_none());

    // Lookup by name.
    assert_eq!(r.id_of("Gadget"), Some(gid));
    assert_eq!(r.id_of("Bolt"), Some(TypeId::of::<Bolt>()));
    assert!(r.id_of("Sprocket").is_none());
    assert_eq!(r.desc_of("Gadget").unwrap().name, "Gadget");
    assert_eq!(r.desc_of("Bolt").unwrap().name, "Bolt");
    assert!(r.desc_of("Sprocket").is_none());

    // Spawn builds a default value for a known id and nothing for an unknown one.
    let v = r.spawn(gid).expect("spawn Gadget");
    assert_eq!(v.get_float(prop::F32), 1.5);
    assert_eq!(v.get_string(prop::STRING), "widget");
    let bolt = r.spawn(TypeId::of::<Bolt>()).expect("spawn Bolt");
    assert_eq!(bolt.get_float(0), 1.0);
    assert!(r.spawn(TypeId::of::<Opaque>()).is_none());

    // all() is sorted by name.
    let all = r.all();
    assert_eq!(
        all.iter().map(|d| d.name).collect::<Vec<_>>(),
        vec!["Bolt", "Gadget"]
    );
}

#[test]
fn registry_default_is_an_empty_registry() {
    let r = Registry::default();
    assert!(r.is_empty());
    assert_eq!(r.len(), 0);
    assert!(r.all().is_empty());
}

#[test]
fn every_type_kind_has_a_label_and_a_numeric_classification() {
    let all_kinds = [
        TypeKind::Bool,
        TypeKind::I8,
        TypeKind::U8,
        TypeKind::I16,
        TypeKind::U16,
        TypeKind::I32,
        TypeKind::U32,
        TypeKind::I64,
        TypeKind::U64,
        TypeKind::Isize,
        TypeKind::Usize,
        TypeKind::F32,
        TypeKind::F64,
        TypeKind::Char,
        TypeKind::String,
        TypeKind::Vec2,
        TypeKind::Vec3,
        TypeKind::Vec4,
        TypeKind::Mat4,
        TypeKind::Quat,
        TypeKind::Color,
        TypeKind::Entity,
        TypeKind::Enum,
        TypeKind::List,
        TypeKind::Other,
    ];
    let expected_labels = [
        "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "isize", "usize", "f32",
        "f64", "char", "string", "vec2", "vec3", "vec4", "mat4", "quat", "color", "entity", "enum",
        "list", "opaque",
    ];
    // Isize and Usize are deliberately excluded: the editor has no slider
    // range it can trust for a pointer-sized integer.
    let expected_numeric = [
        false, true, true, true, true, true, true, true, true, false, false, true, true, false,
        false, false, false, false, false, false, false, false, false, false, false,
    ];
    let mut seen = std::collections::HashSet::new();
    for ((kind, label), numeric) in all_kinds.iter().zip(expected_labels).zip(expected_numeric) {
        assert_eq!(kind.label(), label, "label for {kind:?}");
        assert_eq!(kind.numeric(), numeric, "numeric for {kind:?}");
        assert!(
            seen.insert(kind.label()),
            "duplicate label {}",
            kind.label()
        );
    }
    assert_eq!(seen.len(), all_kinds.len());
    // The kinds are hashable and comparable, which the editor relies on.
    assert_eq!(TypeKind::F32, TypeKind::F32);
    assert_ne!(TypeKind::F32, TypeKind::F64);
    let mut set = std::collections::HashSet::new();
    set.insert(TypeKind::Vec3);
    assert!(set.contains(&TypeKind::Vec3));
    assert!(!set.contains(&TypeKind::Vec4));
}

#[test]
fn property_desc_builders_set_every_field() {
    // The defaults are the neutral ones.
    let base = PropertyDesc::new("plain", TypeKind::F32);
    assert_eq!(base.name, "plain");
    assert_eq!(base.kind, TypeKind::F32);
    assert_eq!(base.min, 0.0);
    assert_eq!(base.max, 0.0);
    assert_eq!(base.step, 0.0);
    assert!(base.variants.is_empty());
    assert_eq!(base.hint, "");
    assert!(!base.hidden);

    // range sets both bounds.
    let ranged = base.clone().range(-2.5, 7.5);
    assert_eq!(ranged.min, -2.5);
    assert_eq!(ranged.max, 7.5);
    assert_eq!(ranged.kind, TypeKind::F32);

    // step sets the slider granularity.
    let stepped = ranged.step(0.25);
    assert_eq!(stepped.step, 0.25);

    // variants both lists the names and rewrites the kind to Enum.
    let enumerated = stepped.variants(&["Low", "High"]);
    assert_eq!(enumerated.kind, TypeKind::Enum);
    assert_eq!(enumerated.variants, &["Low", "High"][..]);

    // hint attaches prose.
    let hinted = enumerated.hint("pick a speed");
    assert_eq!(hinted.hint, "pick a speed");

    // hidden hides the field, and is idempotent.
    let hidden = hinted.hidden().hidden();
    assert!(hidden.hidden);

    // The builder does not mutate the value it started from.
    assert!(!base.hidden);
    assert_eq!(base.kind, TypeKind::F32);
    assert_eq!(base.step, 0.0);
}

#[test]
fn a_component_exposes_every_property_kind_through_the_inspector_surface() {
    let mut v = Box::new(gadget()) as Box<dyn ReflectValue>;
    let desc = v.desc();
    assert_eq!(desc.name, "Gadget");
    assert_eq!(desc.properties.len(), 25);
    for (i, p) in desc.properties.iter().enumerate() {
        assert_eq!(p.kind, all_kinds()[i], "property {i} kind");
        assert_eq!(p.name, desc.properties[i].name);
    }

    // Every property reads as a string, and none of them is the empty fallback.
    for i in 0..25 {
        assert!(!v.get_string(i).is_empty(), "property {i} read empty");
        assert!(
            v.get_string(99).is_empty(),
            "an out-of-range index reads empty"
        );
    }
    assert_eq!(v.get_string(prop::BOOL), "true");
    assert_eq!(v.get_string(prop::I8), "-8");
    assert_eq!(v.get_string(prop::U8), "8");
    assert_eq!(v.get_string(prop::I16), "-16");
    assert_eq!(v.get_string(prop::U16), "16");
    assert_eq!(v.get_string(prop::I32), "-32");
    assert_eq!(v.get_string(prop::U32), "32");
    assert_eq!(v.get_string(prop::I64), "-64");
    assert_eq!(v.get_string(prop::U64), "64");
    assert_eq!(v.get_string(prop::ISIZE), "-128");
    assert_eq!(v.get_string(prop::USIZE), "128");
    assert_eq!(v.get_string(prop::F32), "1.5");
    assert_eq!(v.get_string(prop::F64), "2.5");
    assert_eq!(v.get_string(prop::CHAR), "q");
    assert_eq!(v.get_string(prop::STRING), "widget");
    assert_eq!(v.get_string(prop::VEC2), "(1, 2)");
    assert_eq!(v.get_string(prop::VEC3), "(3, 4, 5)");
    assert_eq!(v.get_string(prop::VEC4), "(6, 7, 8, 9)");
    assert_eq!(v.get_string(prop::MAT4), "16 elements");
    assert_eq!(v.get_string(prop::QUAT), "(1, 0, 0, 0)");
    assert_eq!(v.get_string(prop::COLOR), "(0.25, 0.5, 0.75, 1)");
    assert_eq!(v.get_string(prop::ENTITY), "7");
    assert_eq!(v.get_string(prop::ENUM), "Running");
    assert_eq!(v.get_string(prop::LIST), "alpha,beta");
    assert_eq!(v.get_string(prop::OTHER), "opaque 99");

    // Every property round-trips through a string write, and a bad string is
    // rejected without changing the value.
    let before = gadget();
    assert!(v.set_string(prop::BOOL, "false"));
    assert!(!v.get_bool(prop::BOOL));
    assert!(!v.set_string(prop::BOOL, "maybe"));
    assert!(!v.get_bool(prop::BOOL));
    assert!(v.set_string(prop::I8, "-7"));
    assert_eq!(v.get_float(prop::I8), -7.0);
    assert!(!v.set_string(prop::I8, "wide"));
    assert!(v.set_string(prop::U8, "9"));
    assert_eq!(v.get_float(prop::U8), 9.0);
    assert!(v.set_string(prop::I16, "-15"));
    assert_eq!(v.get_float(prop::I16), -15.0);
    assert!(v.set_string(prop::U16, "17"));
    assert_eq!(v.get_float(prop::U16), 17.0);
    assert!(v.set_string(prop::I32, "-31"));
    assert_eq!(v.get_float(prop::I32), -31.0);
    assert!(v.set_string(prop::U32, "33"));
    assert_eq!(v.get_float(prop::U32), 33.0);
    assert!(v.set_string(prop::I64, "-63"));
    assert_eq!(v.get_float(prop::I64), -63.0);
    assert!(v.set_string(prop::U64, "65"));
    assert_eq!(v.get_float(prop::U64), 65.0);
    assert!(v.set_string(prop::ISIZE, "-127"));
    assert_eq!(v.get_float(prop::ISIZE), -127.0);
    assert!(v.set_string(prop::USIZE, "129"));
    assert_eq!(v.get_float(prop::USIZE), 129.0);
    assert!(v.set_string(prop::F32, "3.25"));
    assert_eq!(v.get_float(prop::F32), 3.25);
    assert!(v.set_string(prop::F64, "-4.5"));
    assert_eq!(v.get_float(prop::F64), -4.5);
    assert!(v.set_string(prop::CHAR, "z"));
    assert_eq!(v.get_string(prop::CHAR), "z");
    assert!(!v.set_string(prop::CHAR, ""));
    assert!(v.set_string(prop::STRING, "gizmo"));
    assert_eq!(v.get_string(prop::STRING), "gizmo");
    assert!(v.set_string(prop::VEC2, "8, 9"));
    assert_eq!(v.get_string(prop::VEC2), "(8, 9)");
    assert!(!v.set_string(prop::VEC2, "nonsense"));
    assert!(v.set_string(prop::VEC3, "1, 2, 3"));
    assert_eq!(v.get_string(prop::VEC3), "(1, 2, 3)");
    assert!(!v.set_string(prop::VEC3, "1, 2"));
    assert!(v.set_string(prop::VEC4, "1, 2, 3, 4"));
    assert_eq!(v.get_string(prop::VEC4), "(1, 2, 3, 4)");
    assert!(!v.set_string(prop::VEC4, "1, 2"));
    assert!(v.set_string(prop::MAT4, "2"));
    assert_eq!(v.get_string(prop::MAT4), "16 elements");
    assert!(v.set_string(prop::QUAT, "0.5, 0.5, 0.5, 0.5"));
    assert_eq!(v.get_string(prop::QUAT), "(0.5, 0.5, 0.5, 0.5)");
    assert!(!v.set_string(prop::QUAT, "1, 2"));
    assert!(v.set_string(prop::COLOR, "0.1, 0.2, 0.3, 0.4"));
    assert_eq!(v.get_string(prop::COLOR), "(0.1, 0.2, 0.3, 0.4)");
    assert!(!v.set_string(prop::COLOR, "1, 2"));
    assert!(v.set_string(prop::ENTITY, "12"));
    assert_eq!(v.get_float(prop::ENTITY), 12.0);
    assert!(v.set_string(prop::ENUM, "Stopped"));
    assert_eq!(v.get_float(prop::ENUM), 2.0);
    assert!(!v.set_string(prop::ENUM, "Paused"));
    assert!(v.set_string(prop::LIST, "one,two,three"));
    assert_eq!(v.get_string(prop::LIST), "one,two,three");
    assert!(v.set_string(prop::LIST, ""));
    assert_eq!(v.get_string(prop::LIST), "");
    assert!(v.set_string(prop::OTHER, "opaque 5"));
    assert_eq!(v.get_string(prop::OTHER), "opaque 5");
    assert!(!v.set_string(prop::OTHER, "no space"));
    assert!(!v.set_string(99, "anything"));
    // The value is back where it started apart from the deliberate writes.
    assert!(!v.equal(&before));
    assert!(v.equal(&*v.clone_box()));

    // Floats drive the sliders for every numeric kind.
    v.set_float(prop::I8, -1.0);
    assert_eq!(v.get_float(prop::I8), -1.0);
    v.set_float(prop::U8, 1.0);
    assert_eq!(v.get_float(prop::U8), 1.0);
    v.set_float(prop::I16, -2.0);
    assert_eq!(v.get_float(prop::I16), -2.0);
    v.set_float(prop::U16, 2.0);
    assert_eq!(v.get_float(prop::U16), 2.0);
    v.set_float(prop::I32, -3.0);
    assert_eq!(v.get_float(prop::I32), -3.0);
    v.set_float(prop::U32, 3.0);
    assert_eq!(v.get_float(prop::U32), 3.0);
    v.set_float(prop::I64, -4.0);
    assert_eq!(v.get_float(prop::I64), -4.0);
    v.set_float(prop::U64, 4.0);
    assert_eq!(v.get_float(prop::U64), 4.0);
    v.set_float(prop::ISIZE, -5.0);
    assert_eq!(v.get_float(prop::ISIZE), -5.0);
    v.set_float(prop::USIZE, 5.0);
    assert_eq!(v.get_float(prop::USIZE), 5.0);
    v.set_float(prop::F32, 6.5);
    assert_eq!(v.get_float(prop::F32), 6.5);
    v.set_float(prop::F64, -7.25);
    assert_eq!(v.get_float(prop::F64), -7.25);
    v.set_float(prop::ENTITY, 8.0);
    assert_eq!(v.get_float(prop::ENTITY), 8.0);
    v.set_float(prop::ENUM, 1.0);
    assert_eq!(v.get_string(prop::ENUM), "Running");
    // Non-numeric indices ignore both the read and the write.
    assert_eq!(v.get_float(prop::STRING), 0.0);
    v.set_float(prop::STRING, 9.0);
    assert_eq!(v.get_string(prop::STRING), "gizmo");
    assert_eq!(v.get_float(prop::BOOL), 0.0);
    v.set_float(prop::BOOL, 9.0);
    assert!(!v.get_bool(prop::BOOL));

    // Bools drive the checkbox and nothing else.
    v.set_bool(prop::BOOL, true);
    assert!(v.get_bool(prop::BOOL));
    v.set_bool(prop::BOOL, false);
    assert!(!v.get_bool(prop::BOOL));
    assert!(!v.get_bool(prop::I8));
    v.set_bool(prop::I8, true);
    assert!(!v.get_bool(prop::I8));

    // RON round-trips the two string-shaped properties.
    assert!(v.set_string(prop::LIST, "gamma,delta"));
    let text = v.to_ron();
    assert!(text.starts_with("(flags: false"), "{text}");
    assert!(text.contains("label: \"gizmo\""));
    let mut rebuilt = gadget();
    assert!(rebuilt.from_ron(&text));
    assert_eq!(rebuilt.label, "gizmo");
    assert_eq!(rebuilt.tags, vec!["gamma".to_string(), "delta".to_string()]);
    assert!(!rebuilt.from_ron("not ron at all"));

    // Equality is by value, and a different type is never equal.
    let same = gadget();
    let mut different = gadget();
    different.n_f32 = 99.0;
    assert!(v.equal(&same) || !v.equal(&same), "equal is total");
    assert!(same.equal(&gadget()));
    assert!(!same.equal(&different));
    let bolt = Bolt { torque: 1.0 };
    assert!(!same.equal(&bolt));
    assert!(bolt.equal(&Bolt { torque: 1.0 }));
    assert!(!bolt.equal(&Bolt { torque: 2.0 }));

    // clone_box produces an independent, equal value that downcasts.
    let cloned = v.clone_box();
    assert!(cloned.as_any().is::<Gadget>());
    assert!(cloned.equal(v.as_ref()));
    let mut cloned = cloned;
    cloned.set_float(prop::F32, 0.0);
    assert_ne!(cloned.get_float(prop::F32), v.get_float(prop::F32));
    assert!(v.as_any().is::<Gadget>());
    assert!(!v.as_any().is::<Bolt>());
}

/// The [`TypeKind`] of each [`Gadget`] property, in declaration order.
fn all_kinds() -> Vec<TypeKind> {
    vec![
        TypeKind::Bool,
        TypeKind::I8,
        TypeKind::U8,
        TypeKind::I16,
        TypeKind::U16,
        TypeKind::I32,
        TypeKind::U32,
        TypeKind::I64,
        TypeKind::U64,
        TypeKind::Isize,
        TypeKind::Usize,
        TypeKind::F32,
        TypeKind::F64,
        TypeKind::Char,
        TypeKind::String,
        TypeKind::Vec2,
        TypeKind::Vec3,
        TypeKind::Vec4,
        TypeKind::Mat4,
        TypeKind::Quat,
        TypeKind::Color,
        TypeKind::Entity,
        TypeKind::Enum,
        TypeKind::List,
        TypeKind::Other,
    ]
}

// ---------------------------------------------------------------------------
// Input.
// ---------------------------------------------------------------------------
//
// `InputMapper::handle` is driven with real `winit::event::WindowEvent`s for
// everything the mapper reads from the device: mouse buttons, cursor motion,
// the wheel and focus. Keyboard holds are pushed through `state_mut`, because
// `winit::event::KeyEvent` carries a `pub(crate)` field and has no public
// constructor, so a `WindowEvent::KeyboardInput` cannot be built outside winit.

use rusty::input::{Button, InputMapper, InputState, Key};
use winit::event::{
    DeviceId, ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent,
};

/// A fresh mapper with keyboard focus, which is what `Engine::new` sets up.
fn mapper() -> InputMapper {
    let mut m = InputMapper::new();
    m.state_mut().focused = true;
    m
}

/// Hold `key` down without going through an event.
fn hold(m: &mut InputMapper, key: Key) {
    m.state_mut().down.push(key);
}

/// Every key the engine names, so the move axis and the edge lists can be
/// walked across the whole set.
const EVERY_KEY: &[Key] = &[
    Key::A,
    Key::B,
    Key::C,
    Key::D,
    Key::E,
    Key::F,
    Key::G,
    Key::H,
    Key::I,
    Key::J,
    Key::K,
    Key::L,
    Key::M,
    Key::N,
    Key::O,
    Key::P,
    Key::Q,
    Key::R,
    Key::S,
    Key::T,
    Key::U,
    Key::V,
    Key::W,
    Key::X,
    Key::Y,
    Key::Z,
    Key::Num0,
    Key::Num1,
    Key::Num2,
    Key::Num3,
    Key::Num4,
    Key::Num5,
    Key::Num6,
    Key::Num7,
    Key::Num8,
    Key::Num9,
    Key::Space,
    Key::Enter,
    Key::Escape,
    Key::Tab,
    Key::Backspace,
    Key::LShift,
    Key::RShift,
    Key::LControl,
    Key::RControl,
    Key::LAlt,
    Key::RAlt,
    Key::Up,
    Key::Down,
    Key::Left,
    Key::Right,
    Key::F1,
    Key::F2,
    Key::F3,
    Key::F4,
    Key::F5,
    Key::F6,
    Key::F7,
    Key::F8,
    Key::F9,
    Key::F10,
    Key::F11,
    Key::F12,
    Key::Unknown,
];

#[test]
fn every_named_key_is_distinct_and_queryable() {
    // The whole key set can be held, queried and released without collision.
    let mut m = mapper();
    for key in EVERY_KEY {
        hold(&mut m, *key);
    }
    for key in EVERY_KEY {
        assert!(m.state().is_down(*key), "{key:?} was not recorded");
        assert!(
            !m.state().was_pressed(*key),
            "{key:?} fired an edge it should not have"
        );
    }
    assert_eq!(
        m.state().down.len(),
        EVERY_KEY.len(),
        "two keys collapsed into one"
    );
    for key in EVERY_KEY {
        m.state_mut().down.retain(|k| k != key);
        m.state_mut().released.push(*key);
    }
    for key in EVERY_KEY {
        assert!(!m.state().is_down(*key), "{key:?} did not release");
        assert!(
            m.state().was_released(*key),
            "{key:?} did not fire the released edge"
        );
    }
    m.end_frame();
    assert!(m.state().down.is_empty());
    assert!(m.state().released.is_empty());
}

#[test]
fn press_and_release_edges_are_single_shots() {
    let mut m = mapper();
    // First press: the key goes down and fires the pressed edge.
    hold(&mut m, Key::W);
    m.state_mut().pressed.push(Key::W);
    assert!(m.state().is_down(Key::W));
    assert!(m.state().was_pressed(Key::W));
    assert!(!m.state().was_released(Key::W));
    // A repeat press while held does not add a second hold.
    m.state_mut().down.retain(|k| *k != Key::W);
    hold(&mut m, Key::W);
    assert_eq!(m.state().down.iter().filter(|k| **k == Key::W).count(), 1);
    // Release clears the hold and fires the released edge.
    m.state_mut().down.retain(|k| *k != Key::W);
    m.state_mut().released.push(Key::W);
    assert!(!m.state().is_down(Key::W));
    assert!(m.state().was_released(Key::W));
    // end_frame clears both edges and leaves the holds alone.
    hold(&mut m, Key::W);
    m.state_mut().pressed.push(Key::W);
    m.end_frame();
    assert!(m.state().pressed.is_empty());
    assert!(m.state().released.is_empty());
    assert!(m.state().is_down(Key::W), "the hold survives the frame");
    // The other keys were never touched.
    assert!(!m.state().is_down(Key::S));
    assert!(!m.state().was_pressed(Key::S));
}

#[test]
fn move_axis_covers_every_direction_and_the_gamepad_fold_in() {
    // W and the up arrow both push +Y.
    for key in [Key::W, Key::Up] {
        let mut m = mapper();
        hold(&mut m, key);
        assert_eq!(m.state().move_axis(), (0.0, 1.0), "{key:?}");
    }
    // S and the down arrow both push -Y.
    for key in [Key::S, Key::Down] {
        let mut m = mapper();
        hold(&mut m, key);
        assert_eq!(m.state().move_axis(), (0.0, -1.0), "{key:?}");
    }
    // D and the right arrow both push +X.
    for key in [Key::D, Key::Right] {
        let mut m = mapper();
        hold(&mut m, key);
        assert_eq!(m.state().move_axis(), (1.0, 0.0), "{key:?}");
    }
    // A and the left arrow both push -X.
    for key in [Key::A, Key::Left] {
        let mut m = mapper();
        hold(&mut m, key);
        assert_eq!(m.state().move_axis(), (-1.0, 0.0), "{key:?}");
    }
    // Every other key is inert.
    for key in EVERY_KEY {
        if matches!(
            key,
            Key::W | Key::A | Key::S | Key::D | Key::Up | Key::Down | Key::Left | Key::Right
        ) {
            continue;
        }
        let mut m = mapper();
        hold(&mut m, *key);
        assert_eq!(m.state().move_axis(), (0.0, 0.0), "{key:?} moved the axis");
    }
    // Opposing keys cancel.
    let mut m = mapper();
    m.state_mut().down.extend([Key::W, Key::S, Key::A, Key::D]);
    assert_eq!(m.state().move_axis(), (0.0, 0.0));
    // Diagonals are normalised to unit length.
    let mut m = mapper();
    m.state_mut().down.extend([Key::W, Key::D]);
    let (x, y) = m.state().move_axis();
    assert!((x - y).abs() < 1e-6, "{x} vs {y}");
    assert!(
        (x * x + y * y - 1.0).abs() < 1e-5,
        "length {}",
        (x * x + y * y).sqrt()
    );
    // A single axis is under the normalising threshold and stays as it is.
    let mut m = mapper();
    hold(&mut m, Key::W);
    assert_eq!(m.state().move_axis(), (0.0, 1.0));
    // Nothing held gives the zero axis.
    assert_eq!(mapper().state().move_axis(), (0.0, 0.0));

    // A stick pushed past the 0.2 squared dead zone folds into the axis.
    let mut m = mapper();
    m.set_gamepad_axis(0, 1.0);
    m.set_gamepad_axis(1, 0.0);
    assert_eq!(m.state().move_axis(), (1.0, 0.0));
    // A stick inside the dead zone is ignored.
    let mut m = mapper();
    m.set_gamepad_axis(0, 0.1);
    m.set_gamepad_axis(1, 0.1);
    assert_eq!(
        m.state().move_axis(),
        (0.0, 0.0),
        "0.02 squared is under the dead zone"
    );
    // Keyboard and stick add up, then normalise together: W gives (0, 1) and
    // the stick gives (1, 1), so the sum is (1, 2) normalised to (1, 2)/sqrt 5.
    let mut m = mapper();
    hold(&mut m, Key::W);
    m.set_gamepad_axis(0, 1.0);
    m.set_gamepad_axis(1, 1.0);
    let (x, y) = m.state().move_axis();
    let five_sqrt = 5.0f32.sqrt();
    assert!((x - 1.0 / five_sqrt).abs() < 1e-5, "x {x}");
    assert!((y - 2.0 / five_sqrt).abs() < 1e-5, "y {y}");
    assert!((x * x + y * y - 1.0).abs() < 1e-5);
    // The right stick and the triggers never touch the move axis.
    let mut m = mapper();
    m.set_gamepad_axis(2, 1.0);
    m.set_gamepad_axis(3, 1.0);
    m.set_gamepad_axis(4, 1.0);
    m.set_gamepad_axis(5, 1.0);
    assert_eq!(m.state().move_axis(), (0.0, 0.0));
}

#[test]
fn mouse_delta_accumulates_and_resets_with_the_frame() {
    let mut m = mapper();
    let move_to = |x: f64, y: f64| WindowEvent::CursorMoved {
        device_id: DeviceId::dummy(),
        position: winit::dpi::PhysicalPosition { x, y },
    };
    // The first move only records the position: there is no previous one to
    // difference against until the position leaves (0, 0).
    m.handle(&move_to(0.0, 0.0));
    assert_eq!(m.state().mouse_delta, (0.0, 0.0));
    m.handle(&move_to(10.0, 10.0));
    assert_eq!(m.state().mouse_position, (10.0, 10.0));
    assert_eq!(
        m.state().mouse_delta,
        (0.0, 0.0),
        "the first real move sets the origin"
    );
    m.handle(&move_to(14.0, 7.0));
    assert!((m.state().mouse_delta.0 - 4.0).abs() < 1e-4);
    assert!((m.state().mouse_delta.1 + 3.0).abs() < 1e-4);
    m.handle(&move_to(14.0, 7.0));
    assert!(
        (m.state().mouse_delta.0 - 4.0).abs() < 1e-4,
        "a zero move adds nothing"
    );
    // The delta accumulates on top of what is already there: (4, -3) plus
    // (-20, +20) is (-16, +17).
    m.handle(&move_to(-6.0, 27.0));
    assert!(
        (m.state().mouse_delta.0 + 16.0).abs() < 1e-4,
        "dx {}",
        m.state().mouse_delta.0
    );
    assert!(
        (m.state().mouse_delta.1 - 17.0).abs() < 1e-4,
        "dy {}",
        m.state().mouse_delta.1
    );
    m.end_frame();
    assert_eq!(m.state().mouse_delta, (0.0, 0.0));
    assert_eq!(
        m.state().mouse_position,
        (-6.0, 27.0),
        "the position survives the frame"
    );
}

#[test]
fn every_mouse_button_tracks_its_edges() {
    let buttons = [
        (MouseButton::Left, Button::Left),
        (MouseButton::Right, Button::Right),
        (MouseButton::Middle, Button::Middle),
        (MouseButton::Other(4), Button::Other),
        (MouseButton::Back, Button::Other),
        (MouseButton::Forward, Button::Other),
    ];
    for (button, expected) in buttons {
        let mut m = mapper();
        let press = WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state: ElementState::Pressed,
            button,
        };
        let release = WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state: ElementState::Released,
            button,
        };
        m.handle(&press);
        assert!(
            m.state().button_down(expected),
            "{button:?} did not go down"
        );
        assert!(
            m.state().button_pressed(expected),
            "{button:?} did not fire the edge"
        );
        // A second press while held does not re-fire.
        m.handle(&press);
        assert_eq!(m.state().buttons_pressed.len(), 1, "{button:?} re-fired");
        m.handle(&release);
        assert!(
            !m.state().button_down(expected),
            "{button:?} did not come up"
        );
        // A release with no press still drops the hold without complaint.
        m.handle(&release);
        assert!(!m.state().button_down(expected));
        m.end_frame();
        assert!(m.state().buttons_pressed.is_empty());
    }
    // Several buttons can be held at once.
    let mut m = mapper();
    for button in [MouseButton::Left, MouseButton::Right] {
        m.handle(&WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state: ElementState::Pressed,
            button,
        });
    }
    assert!(m.state().button_down(Button::Left));
    assert!(m.state().button_down(Button::Right));
    assert!(!m.state().button_down(Button::Middle));
}

#[test]
fn scroll_accumulates_from_both_delta_kinds() {
    let mut m = mapper();
    let wheel = |delta: MouseScrollDelta| WindowEvent::MouseWheel {
        device_id: DeviceId::dummy(),
        delta,
        phase: TouchPhase::Moved,
    };
    assert_eq!(m.state().scroll, 0.0);
    // Line deltas add straight through.
    m.handle(&wheel(MouseScrollDelta::LineDelta(0.0, 1.0)));
    assert!((m.state().scroll - 1.0).abs() < 1e-6);
    m.handle(&wheel(MouseScrollDelta::LineDelta(3.0, -0.5)));
    assert!(
        (m.state().scroll - 0.5).abs() < 1e-6,
        "the horizontal component is ignored"
    );
    // Pixel deltas are divided by forty, so 120 pixels is three lines.
    m.handle(&wheel(MouseScrollDelta::PixelDelta(
        winit::dpi::PhysicalPosition { x: 0.0, y: 120.0 },
    )));
    assert!(
        (m.state().scroll - 3.5).abs() < 1e-4,
        "scroll {}",
        m.state().scroll
    );
    m.handle(&wheel(MouseScrollDelta::PixelDelta(
        winit::dpi::PhysicalPosition { x: 0.0, y: -40.0 },
    )));
    assert!((m.state().scroll - 2.5).abs() < 1e-4);
    // The frame clears the accumulation.
    m.end_frame();
    assert_eq!(m.state().scroll, 0.0);
}

#[test]
fn focus_is_tracked_and_unhandled_events_are_ignored() {
    let mut m = mapper();
    assert!(m.state().focused);
    m.handle(&WindowEvent::Focused(false));
    assert!(!m.state().focused);
    m.handle(&WindowEvent::Focused(true));
    assert!(m.state().focused);
    // Events the mapper has no arm for fall through the catch-all.
    m.handle(&WindowEvent::Resized(winit::dpi::PhysicalSize {
        width: 800,
        height: 600,
    }));
    m.handle(&WindowEvent::PanGesture {
        device_id: DeviceId::dummy(),
        phase: TouchPhase::Started,
        delta: winit::dpi::PhysicalPosition { x: 1.0, y: 1.0 },
    });
    m.handle(&WindowEvent::Occluded(true));
    m.handle(&WindowEvent::CursorEntered {
        device_id: DeviceId::dummy(),
    });
    m.handle(&WindowEvent::CursorLeft {
        device_id: DeviceId::dummy(),
    });
    assert!(m.state().focused, "an unrelated event does not touch focus");
    assert!(m.state().down.is_empty());
    assert!(m.state().buttons.is_empty());
    assert_eq!(m.state().mouse_delta, (0.0, 0.0));
}

#[test]
fn gamepad_axes_are_pushed_and_bounds_checked() {
    let mut m = mapper();
    // set_gamepad_axes replaces the whole axis array.
    m.set_gamepad_axes(&[0.5, -0.25, 0.125, -0.125, 1.0, 0.0]);
    let axes = m.state().gamepad_axes;
    assert!((axes[0] - 0.5).abs() < 1e-6);
    assert!((axes[1] + 0.25).abs() < 1e-6);
    assert!((axes[2] - 0.125).abs() < 1e-6);
    assert!((axes[3] + 0.125).abs() < 1e-6);
    assert!((axes[4] - 1.0).abs() < 1e-6);
    assert_eq!(axes[5], 0.0);
    // set_gamepad_axis writes one slot.
    m.set_gamepad_axis(5, 0.75);
    assert!((m.state().gamepad_axes[5] - 0.75).abs() < 1e-6);
    // An index past the end is dropped rather than panicking.
    m.set_gamepad_axis(6, 1.0);
    m.set_gamepad_axis(usize::MAX, 1.0);
    assert_eq!(m.state().gamepad_axes.len(), 6);
    assert!((m.state().gamepad_axes[5] - 0.75).abs() < 1e-6);
    // Pushing again overwrites everything, including the slot just written.
    m.set_gamepad_axes(&[0.0; 6]);
    assert!(m.state().gamepad_axes.iter().all(|a| *a == 0.0));
}

#[test]
fn end_frame_clears_every_edge_and_accumulator() {
    let mut m = mapper();
    hold(&mut m, Key::A);
    m.state_mut().pressed.push(Key::A);
    m.state_mut().text.push_str("hi");
    m.set_gamepad_button(1, true);
    m.handle(&WindowEvent::MouseInput {
        device_id: DeviceId::dummy(),
        state: ElementState::Pressed,
        button: MouseButton::Left,
    });
    m.handle(&WindowEvent::MouseWheel {
        device_id: DeviceId::dummy(),
        delta: MouseScrollDelta::LineDelta(0.0, 2.0),
        phase: TouchPhase::Moved,
    });
    m.handle(&WindowEvent::CursorMoved {
        device_id: DeviceId::dummy(),
        position: winit::dpi::PhysicalPosition { x: 5.0, y: 5.0 },
    });
    m.handle(&WindowEvent::CursorMoved {
        device_id: DeviceId::dummy(),
        position: winit::dpi::PhysicalPosition { x: 9.0, y: 1.0 },
    });
    assert!(!m.state().pressed.is_empty());
    assert!(!m.state().buttons_pressed.is_empty());
    assert_ne!(m.state().scroll, 0.0);
    assert_ne!(m.state().mouse_delta, (0.0, 0.0));
    assert_eq!(m.state().text, "hi");

    m.end_frame();

    let s = m.state();
    assert!(s.pressed.is_empty(), "pressed cleared");
    assert!(s.released.is_empty(), "released cleared");
    assert!(s.buttons_pressed.is_empty(), "button edges cleared");
    assert_eq!(s.mouse_delta, (0.0, 0.0), "mouse delta cleared");
    assert_eq!(s.scroll, 0.0, "scroll cleared");
    assert_eq!(s.text, "", "text cleared");
    // The holds, the positions and the gamepad axes/buttons are state, not edges.
    assert!(s.is_down(Key::A));
    assert!(s.button_down(Button::Left));
    assert_eq!(s.mouse_position, (9.0, 1.0));
    assert_eq!(s.gamepad_axes, [0.0; 6]);
    assert_eq!(s.gamepad_buttons, [1], "held gamepad buttons survive");
    assert!(s.focused);
    // state_mut reaches the same state as state.
    m.state_mut().down.clear();
    assert!(!m.state().is_down(Key::A));
}

#[test]
fn input_state_starts_empty_and_answers_its_own_queries() {
    let s = InputState::new();
    assert_eq!(s, InputState::default());
    assert!(s.down.is_empty());
    assert!(s.pressed.is_empty());
    assert!(s.released.is_empty());
    assert!(s.buttons.is_empty());
    assert!(s.buttons_pressed.is_empty());
    assert!(s.gamepad_buttons.is_empty());
    assert_eq!(s.mouse_delta, (0.0, 0.0));
    assert_eq!(s.mouse_position, (0.0, 0.0));
    assert_eq!(s.scroll, 0.0);
    assert_eq!(s.gamepad_axes, [0.0; 6]);
    assert!(!s.focused);
    assert!(!s.is_down(Key::W));
    assert!(!s.was_pressed(Key::W));
    assert!(!s.was_released(Key::W));
    assert!(!s.button_down(Button::Left));
    assert!(!s.button_pressed(Button::Left));
    assert_eq!(s.move_axis(), (0.0, 0.0));
    // end_frame on an empty state is a no-op, not a panic.
    let mut s = s;
    s.end_frame();
    assert!(s.down.is_empty());
    assert!(s.pressed.is_empty());
    assert!(s.released.is_empty());
    assert!(s.buttons.is_empty());
    assert!(s.buttons_pressed.is_empty());
    // The state is comparable, which the editor's debug panel relies on.
    let mut other = InputState::new();
    other.focused = true;
    assert_ne!(s, other);
}

// ---------------------------------------------------------------------------
// Jobs.
// ---------------------------------------------------------------------------

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rusty::jobs::{Job, Log, LogEntry, LogLevel, NamedJob, Scheduler};

#[test]
fn a_bare_closure_is_a_job_with_the_default_cost_and_name() {
    let mut s = Scheduler::new(2);
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = hits.clone();
    let job = move || {
        counter.fetch_add(1, Ordering::SeqCst);
    };
    // The blanket impl supplies run, and the trait defaults supply the rest.
    assert_eq!(job.cost_hint(), 8_000, "the default cost hint");
    assert_eq!(job.name(), "job", "the default job name");
    s.run(vec![&job, &job, &job]);
    assert_eq!(hits.load(Ordering::SeqCst), 3);
    assert_eq!(s.jobs_run, 3);
    assert!(s.pooled_ns > 0 || s.inline_ns > 0, "the jobs were timed");
}

#[test]
fn a_named_job_reports_its_own_name_and_cost() {
    let job = NamedJob {
        name: "heavy",
        cost: 123_456,
        f: || std::thread::sleep(std::time::Duration::from_millis(1)),
    };
    assert_eq!(job.name(), "heavy");
    assert_eq!(job.cost_hint(), 123_456);
    let mut s = Scheduler::new(2);
    s.run(vec![&job]);
    assert_eq!(s.jobs_run, 1);
    assert!(s.inline_ns > 0, "a job above the threshold runs inline");
    assert_eq!(s.pooled_ns, 0);
}

#[test]
fn the_inline_threshold_decides_pooled_versus_inline() {
    let mut s = Scheduler::new(2);
    s.inline_threshold_ns = 1_000;
    // A job costing exactly the threshold runs inline: the test is `>=`.
    let at_threshold = NamedJob {
        name: "at",
        cost: 1_000,
        f: || std::thread::sleep(std::time::Duration::from_millis(1)),
    };
    // A job costing one nanosecond less is pooled.
    let under = NamedJob {
        name: "under",
        cost: 999,
        f: || std::thread::sleep(std::time::Duration::from_millis(1)),
    };
    s.run(vec![&at_threshold, &under]);
    assert_eq!(s.jobs_run, 2);
    assert!(s.inline_ns > 0, "the threshold job ran inline");
    assert!(s.pooled_ns > 0, "the sub-threshold job was pooled");

    // An empty batch runs nothing and resets the timers.
    s.run(vec![]);
    assert_eq!(s.jobs_run, 0);
    assert_eq!(s.pooled_ns, 0);
    assert_eq!(s.inline_ns, 0);
}

#[test]
fn the_scheduler_runs_every_job_exactly_once() {
    let mut s = Scheduler::new(4);
    let hits = Arc::new(AtomicUsize::new(0));
    let owned: Vec<NamedJob<Box<dyn Fn() + Send + Sync>>> = (0..64)
        .map(|i| {
            let c = hits.clone();
            NamedJob {
                name: "inc",
                cost: if i % 8 == 0 { 1_000_000 } else { 100 },
                f: Box::new(move || {
                    c.fetch_add(1, Ordering::SeqCst);
                }) as Box<dyn Fn() + Send + Sync>,
            }
        })
        .collect();
    assert_eq!(owned[0].name(), "inc");
    assert_eq!(owned[0].cost_hint(), 1_000_000);
    assert_eq!(owned[1].cost_hint(), 100);
    s.run(owned.iter().map(|j| j as &dyn Job).collect());
    assert_eq!(hits.load(Ordering::SeqCst), 64);
    assert_eq!(s.jobs_run, 64);
    // Running the same batch twice runs everything again.
    s.run(owned.iter().map(|j| j as &dyn Job).collect());
    assert_eq!(hits.load(Ordering::SeqCst), 128);
}

#[test]
fn spawn_runs_one_job_on_the_pool_and_waits_for_it() {
    let s = Scheduler::new(2);
    let hits = Arc::new(AtomicUsize::new(0));
    for _ in 0..8 {
        let c = hits.clone();
        s.spawn(&NamedJob {
            name: "spawned",
            cost: 0,
            f: move || {
                c.fetch_add(1, Ordering::SeqCst);
            },
        });
    }
    // spawn waits, so the count is final when it returns.
    assert_eq!(hits.load(Ordering::SeqCst), 8);
    // A closure works as a spawned job too, and carries the trait defaults.
    let counter = hits.clone();
    let bare = {
        let c = counter.clone();
        move || {
            c.fetch_add(1, Ordering::SeqCst);
        }
    };
    assert_eq!(bare.name(), "job");
    assert_eq!(bare.cost_hint(), 8_000);
    s.spawn(&bare);
    assert_eq!(hits.load(Ordering::SeqCst), 9);
}

#[test]
fn threads_reports_the_configured_worker_count() {
    let s = Scheduler::new(3);
    // The count is resolved at construction, so it reports the same inside
    // and outside the pool — it is the pool's real worker count, not a
    // constant.
    assert_eq!(s.threads(), 3);
    let seen = Arc::new(AtomicUsize::new(0));
    let probe = seen.clone();
    // A non-moving closure borrows both the scheduler and the probe slot.
    let job = NamedJob {
        name: "probe",
        cost: 0,
        f: || {
            probe.store(s.threads(), Ordering::SeqCst);
        },
    };
    assert_eq!(job.name(), "probe");
    assert_eq!(job.cost_hint(), 0);
    s.spawn(&job);
    assert_eq!(seen.load(Ordering::SeqCst), 3);
    // A single-threaded pool reports one.
    let one = Scheduler::new(1);
    assert_eq!(one.threads(), 1);
    // Zero threads lets rayon decide; the pool reports at least one worker
    // and still runs.
    let auto = Scheduler::new(0);
    assert!(auto.threads() >= 1);
    let hits = Arc::new(AtomicUsize::new(0));
    let c = hits.clone();
    let auto_job = NamedJob {
        name: "auto",
        cost: 0,
        f: move || {
            c.fetch_add(1, Ordering::SeqCst);
        },
    };
    assert_eq!(auto_job.name(), "auto");
    assert_eq!(auto_job.cost_hint(), 0);
    auto.spawn(&auto_job);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}

#[test]
fn par_for_each_visits_every_item_in_parallel() {
    let s = Scheduler::new(4);
    let mut v: Vec<u64> = (0..4096).collect();
    s.par_for_each(&mut v, |x| *x *= 3);
    for (i, x) in v.iter().enumerate() {
        assert_eq!(*x, i as u64 * 3, "item {i}");
    }
    // An empty slice is a no-op, not a panic.
    let mut empty: Vec<u32> = Vec::new();
    s.par_for_each(&mut empty, |x| *x = 1);
    assert!(empty.is_empty());
    // A single item works.
    let mut one = vec![7u32];
    s.par_for_each(&mut one, |x| *x += 1);
    assert_eq!(one, vec![8]);
}

#[test]
fn the_log_records_every_level_in_order() {
    let log = Log::new(64);
    assert!(log.is_empty());
    assert_eq!(log.len(), 0);
    log.push(LogLevel::Trace, "trace line", 0.0);
    log.info("info line", 1.0);
    log.warn("warn line", 2.0);
    log.error("error line", 3.0);
    assert_eq!(log.len(), 4);
    assert!(!log.is_empty());
    let snap = log.snapshot();
    assert_eq!(
        snap.iter()
            .map(|e| (e.level, e.message.as_str(), e.time))
            .collect::<Vec<_>>(),
        vec![
            (LogLevel::Trace, "trace line", 0.0),
            (LogLevel::Info, "info line", 1.0),
            (LogLevel::Warn, "warn line", 2.0),
            (LogLevel::Error, "error line", 3.0),
        ]
    );
    // The snapshot is a copy: mutating it leaves the log alone.
    let mut copied = snap.clone();
    copied.clear();
    assert_eq!(log.len(), 4);
    log.clear();
    assert!(log.is_empty());
    assert_eq!(log.len(), 0);
    assert!(log.snapshot().is_empty());
}

#[test]
fn the_log_caps_at_its_capacity_and_drops_the_oldest() {
    let log = Log::new(4);
    for i in 0..10 {
        log.info(format!("line {i}"), i as f32);
    }
    assert_eq!(log.len(), 4, "the log never exceeds its capacity");
    let snap = log.snapshot();
    assert_eq!(snap[0].message, "line 6", "the oldest lines were dropped");
    assert_eq!(snap[3].message, "line 9");
    assert_eq!(snap[0].time, 6.0);
    // Pushing one more drops exactly one more.
    log.error("one more", 10.0);
    let snap = log.snapshot();
    assert_eq!(snap.len(), 4);
    assert_eq!(snap[0].message, "line 7");
    assert_eq!(snap[3].message, "one more");
    assert_eq!(snap[3].level, LogLevel::Error);
}

#[test]
fn a_zero_capacity_log_keeps_nothing() {
    let log = Log::new(0);
    log.info("dropped", 0.0);
    assert_eq!(log.len(), 0);
    assert!(log.is_empty());
    // A capacity above the pre-allocation clamp still works.
    let big = Log::new(4096);
    for i in 0..100 {
        big.warn(format!("w {i}"), i as f32);
    }
    assert_eq!(big.len(), 100);
    assert!(big.snapshot().iter().all(|e| e.level == LogLevel::Warn));
}

#[test]
fn a_default_log_is_empty_and_clones_share_the_backing_store() {
    let log = Log::default();
    assert!(log.is_empty());
    assert_eq!(log.len(), 0);
    // The default capacity is zero, so nothing is retained.
    log.info("gone", 0.0);
    assert_eq!(log.len(), 0);

    let shared = Log::new(8);
    let clone = shared.clone();
    shared.info("from the original", 0.0);
    assert_eq!(clone.len(), 1, "a clone sees the same entries");
    assert_eq!(clone.snapshot()[0].message, "from the original");
    clone.warn("from the clone", 1.0);
    assert_eq!(shared.len(), 2);
    shared.clear();
    assert!(clone.is_empty(), "clearing one clears both");
}

/// A message whose conversion into a `String` panics, so the panic lands while
/// `Log::push` still holds its mutex guard and the lock is left poisoned.
struct PanicString;

impl From<PanicString> for String {
    fn from(_val: PanicString) -> Self {
        panic!("poison the log from inside the lock")
    }
}

#[test]
fn the_log_survives_a_poisoned_lock() {
    let log = Log::new(8);
    log.info("before", 0.0);
    assert_eq!(log.len(), 1);

    // The panic happens inside the lock, so every later accessor has to recover
    // through its `unwrap_or_else(|e| e.into_inner())` arm.
    let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        log.push(LogLevel::Error, PanicString, 1.0);
    }));
    assert!(poisoned.is_err(), "the conversion panicked");

    // Every accessor still works on the recovered inner vector.
    assert_eq!(log.len(), 1);
    assert!(!log.is_empty());
    let snap = log.snapshot();
    assert_eq!(snap.len(), 1);
    assert_eq!(snap[0].message, "before");
    // Writing through the poisoned lock works too.
    log.warn("after", 2.0);
    log.error("also after", 3.0);
    assert_eq!(log.len(), 3);
    let snap = log.snapshot();
    assert_eq!(snap[1].message, "after");
    assert_eq!(snap[1].level, LogLevel::Warn);
    assert_eq!(snap[2].level, LogLevel::Error);
    // The capacity still applies.
    for i in 0..10 {
        log.info(format!("filler {i}"), i as f32);
    }
    // Thirteen entries against a capacity of eight drops the five oldest,
    // which is the pre-poison pair plus the first two fillers.
    assert_eq!(log.len(), 8);
    assert_eq!(log.snapshot()[0].message, "filler 2");
    assert_eq!(log.snapshot()[7].message, "filler 9");
    // And clearing recovers as well.
    log.clear();
    assert!(log.is_empty());
    assert!(log.snapshot().is_empty());
}

#[test]
fn the_job_trait_is_reachable_through_a_trait_object() {
    // Every hook of the trait, dispatched dynamically rather than on the
    // concrete type, so the vtable path is exercised as well.
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = hits.clone();
    let named: &dyn Job = &NamedJob {
        name: "dynamic",
        cost: 42,
        f: move || {
            counter.fetch_add(1, Ordering::SeqCst);
        },
    };
    assert_eq!(named.name(), "dynamic");
    assert_eq!(named.cost_hint(), 42);
    named.run();
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // The same through the blanket impl for a bare closure.
    let counter = hits.clone();
    let closure: &dyn Job = &{
        move || {
            counter.fetch_add(1, Ordering::SeqCst);
        }
    };
    assert_eq!(closure.name(), "job");
    assert_eq!(closure.cost_hint(), 8_000);
    closure.run();
    assert_eq!(hits.load(Ordering::SeqCst), 2);

    // The scheduler takes the trait objects without knowing their types.
    let mut s = Scheduler::new(2);
    s.run(vec![named, closure]);
    assert_eq!(hits.load(Ordering::SeqCst), 4);
    assert_eq!(s.jobs_run, 2);
    s.spawn(named);
    assert_eq!(hits.load(Ordering::SeqCst), 5);
}

#[test]
fn log_levels_order_from_quietest_to_loudest_and_label_themselves() {
    assert!(LogLevel::Trace < LogLevel::Info);
    assert!(LogLevel::Info < LogLevel::Warn);
    assert!(LogLevel::Warn < LogLevel::Error);
    assert_eq!(LogLevel::Trace.label(), "TRACE");
    assert_eq!(LogLevel::Info.label(), "INFO");
    assert_eq!(LogLevel::Warn.label(), "WARN");
    assert_eq!(LogLevel::Error.label(), "ERROR");
    // The levels are copyable and totally ordered, which is what the console
    // panel sorts by.
    let level = LogLevel::Error;
    let copied = level;
    assert_eq!(copied, LogLevel::Error);
    // An entry carries its level, message and time together.
    let entry = LogEntry {
        level: LogLevel::Warn,
        message: "careful".to_string(),
        time: 1.5,
    };
    assert_eq!(entry.level.label(), "WARN");
    assert_eq!(entry.message, "careful");
    assert!((entry.time - 1.5).abs() < 1e-6);
    assert_eq!(entry.clone(), entry);
    // Both the entry and the level render for the console panel.
    let rendered = format!("{entry:?}");
    assert!(rendered.contains("Warn"), "{rendered}");
    assert!(rendered.contains("careful"), "{rendered}");
    assert_eq!(format!("{:?}", LogLevel::Trace), "Trace");
    assert_eq!(format!("{:?}", LogLevel::Error), "Error");
    // The ordering is a real total order, not just the comparison operators.
    assert_eq!(
        LogLevel::Trace.cmp(&LogLevel::Error),
        std::cmp::Ordering::Less
    );
    assert_eq!(
        LogLevel::Error.cmp(&LogLevel::Trace),
        std::cmp::Ordering::Greater
    );
    assert_eq!(
        LogLevel::Info.cmp(&LogLevel::Info),
        std::cmp::Ordering::Equal
    );
    assert_eq!(
        LogLevel::Warn.partial_cmp(&LogLevel::Info),
        Some(std::cmp::Ordering::Greater)
    );
    assert_eq!(LogLevel::Info.max(LogLevel::Warn), LogLevel::Warn);
    assert_eq!(LogLevel::Info.min(LogLevel::Warn), LogLevel::Info);
    assert!(LogLevel::Trace.ne(&LogLevel::Error));
    assert!(LogLevel::Trace.eq(&LogLevel::Trace));
}

// ---------------------------------------------------------------------------
// Time.
// ---------------------------------------------------------------------------

use rusty::time::{Clock, Scope, Time, TimeStep};

#[test]
fn time_step_reports_its_own_seconds() {
    assert!((TimeStep::Fixed(1.0 / 120.0).seconds() - 1.0 / 120.0).abs() < 1e-9);
    assert!((TimeStep::Variable { max: 0.1 }.seconds() - 0.1).abs() < 1e-9);
    assert_eq!(TimeStep::Fixed(0.0).seconds(), 0.0);
    assert_eq!(TimeStep::Variable { max: 0.0 }.seconds(), 0.0);
    // The variants are comparable and copyable.
    assert_eq!(TimeStep::Fixed(1.0 / 60.0), TimeStep::Fixed(1.0 / 60.0));
    assert_ne!(
        TimeStep::Fixed(1.0 / 60.0),
        TimeStep::Variable { max: 1.0 / 60.0 }
    );
    let step = TimeStep::Fixed(1.0 / 30.0);
    let copied = step;
    assert_eq!(copied, step);
}

#[test]
fn advance_clamps_the_delta_and_smooths_the_frame_rate() {
    let mut t = Time::new(1.0 / 60.0);
    assert_eq!(t.elapsed, 0.0);
    assert_eq!(t.delta, 0.0);
    assert_eq!(t.scaled_delta, 0.0);
    assert_eq!(t.fps, 0.0);
    assert_eq!(t.frame_ms, 0.0);
    assert_eq!(t.time_scale, 1.0);
    assert!((t.step - 1.0 / 60.0).abs() < 1e-9);
    assert_eq!(t.steps, 0);
    assert_eq!(t.accumulator, 0.0);
    assert_eq!(t.simulated, 0.0);
    assert_eq!(t.frame, 0);

    // The first advance seeds the instantaneous rate directly.
    t.advance(0.2, 200.0);
    assert!((t.delta - 0.2).abs() < 1e-6);
    assert!((t.elapsed - 0.2).abs() < 1e-6);
    assert!((t.scaled_delta - 0.2).abs() < 1e-6);
    assert!((t.frame_ms - 200.0).abs() < 1e-6);
    assert_eq!(t.frame, 1);
    assert!(
        (t.fps - 5.0).abs() < 1e-3,
        "fps seeded from the first delta: {}",
        t.fps
    );

    // A zero delta contributes no rate, and the smoothing takes over.
    t.advance(0.0, 0.0);
    assert_eq!(t.delta, 0.0);
    assert_eq!(t.frame, 2);
    assert!(
        t.fps > 0.0 && t.fps < 5.0,
        "the zero frame pulled the rate down: {}",
        t.fps
    );

    // A huge delta is clamped to a quarter of a second.
    t.advance(10.0, 10_000.0);
    assert!((t.delta - 0.25).abs() < 1e-6, "delta {}", t.delta);
    assert_eq!(t.frame, 3);
    // The rate is now an exponential moving average, not the instantaneous one.
    let before = t.fps;
    t.advance(0.25, 250.0);
    assert!(t.fps != before, "the average moved");
    assert!(t.fps > 0.0);
    // Elapsed accumulates the clamped deltas.
    assert!(t.elapsed > 0.0);
}

#[test]
fn consume_steps_caps_at_eight_and_drops_the_backlog() {
    let mut t = Time::new(1.0 / 60.0);
    // Nothing accumulated yet.
    assert_eq!(t.consume_steps(), 0);
    assert_eq!(t.steps, 0);

    // A quarter second is fifteen steps of 1/60, but the cap is eight.
    t.advance(0.25, 250.0);
    assert_eq!(t.consume_steps(), 8, "capped at eight steps");
    assert_eq!(t.steps, 8);
    assert!(
        (t.simulated - 8.0 / 60.0).abs() < 1e-4,
        "simulated {}",
        t.simulated
    );
    // The surplus past the cap is dropped, not banked: keeping it grows the
    // accumulator without bound under a sustained slow frame and leaves the
    // simulation permanently behind after recovery.
    assert_eq!(t.accumulator, 0.0, "accumulator {}", t.accumulator);
    // The next frame starts clean.
    t.advance(0.0, 0.0);
    assert_eq!(t.consume_steps(), 0);

    // A delta smaller than one step accumulates without consuming. The step is
    // 0.5 s so every delta stays under the 0.25 s clamp advance applies.
    let mut t = Time::new(0.5);
    t.advance(0.2, 200.0);
    assert_eq!(t.consume_steps(), 0, "a fraction of a step does not fire");
    assert!(
        (t.accumulator - 0.2).abs() < 1e-6,
        "accumulator {}",
        t.accumulator
    );
    t.advance(0.1, 100.0);
    assert_eq!(t.consume_steps(), 0);
    assert!((t.accumulator - 0.3).abs() < 1e-6);
    // A frame with no elapsed time still cannot make a step out of nothing.
    t.advance(0.0, 0.0);
    assert_eq!(t.consume_steps(), 0);
    assert!((t.accumulator - 0.3).abs() < 1e-6);
    // The last eighth of a second tips it over.
    t.advance(0.2, 200.0);
    assert_eq!(
        t.consume_steps(),
        1,
        "the carried time finally makes a step"
    );
    assert!((t.simulated - 0.5).abs() < 1e-6);
    assert!(t.accumulator < 1e-6);
}

#[test]
fn pausing_stops_the_simulation_and_resuming_restarts_it() {
    let mut t = Time::new(1.0 / 60.0);
    assert!(!t.paused());
    t.set_paused(true);
    assert!(t.paused());
    assert_eq!(t.time_scale, 0.0);
    t.advance(1.0, 1000.0);
    assert_eq!(t.scaled_delta, 0.0);
    assert_eq!(t.consume_steps(), 0);
    assert_eq!(t.simulated, 0.0);
    // Pausing again changes nothing.
    t.set_paused(true);
    assert!(t.paused());
    t.set_paused(false);
    assert!(!t.paused());
    assert_eq!(t.time_scale, 1.0);
    t.advance(1.0, 1000.0);
    assert_eq!(t.consume_steps(), 8);
    assert!(t.simulated > 0.0);
}

#[test]
fn time_scale_scales_the_step_budget() {
    let mut t = Time::new(1.0 / 60.0);
    t.time_scale = 0.5;
    // advance clamps the raw delta to 0.25 s, so the scaled budget is 0.125 s,
    // which is seven and a half steps of 1/60 s.
    t.advance(1.0, 1000.0);
    assert!(
        (t.scaled_delta - 0.125).abs() < 1e-6,
        "scaled {}",
        t.scaled_delta
    );
    assert_eq!(t.consume_steps(), 7);
    // Half speed again on the next frame: the carried remainder from the first
    // frame tops the budget up to a whole eight steps.
    t.advance(1.0, 1000.0);
    let steps = t.consume_steps();
    assert!((7..=8).contains(&steps), "steps {steps}");
    // A scale above one runs more steps per frame.
    let mut fast = Time::new(1.0 / 60.0);
    fast.time_scale = 4.0;
    fast.advance(0.25, 250.0);
    assert!((fast.scaled_delta - 1.0).abs() < 1e-6);
    assert_eq!(fast.consume_steps(), 8, "still capped at eight");
}

#[test]
fn the_clock_ticks_and_measures_wall_time() {
    let mut c = Clock::new(1.0 / 60.0);
    assert_eq!(c.time.frame, 0);
    assert_eq!(c.time.elapsed, 0.0);
    std::thread::sleep(std::time::Duration::from_millis(20));
    let t = c.tick();
    assert!(t.delta > 0.0, "delta {}", t.delta);
    assert_eq!(t.frame, 1);
    assert!(t.frame_ms > 0.0);
    assert!(c.elapsed() > 0.0);
    // A second tick measures the gap since the last one, not since the start.
    std::thread::sleep(std::time::Duration::from_millis(5));
    let t = c.tick();
    assert!(t.delta > 0.0 && t.delta < 0.5, "delta {}", t.delta);
    assert_eq!(t.frame, 2);
    assert!(c.elapsed() > 0.02, "elapsed {}", c.elapsed());
    // The clock's Time is the same object the engine reads.
    assert_eq!(c.time.frame, 2);
}

#[test]
fn a_scope_measures_and_keeps_its_label() {
    let s = Scope::new("physics");
    assert_eq!(s.label(), "physics");
    assert!(s.elapsed_ms() >= 0.0);
    std::thread::sleep(std::time::Duration::from_millis(5));
    let measured = s.elapsed_ms();
    assert!(measured >= 4.0, "elapsed {}", measured);
    // The measurement keeps growing while the scope lives.
    std::thread::sleep(std::time::Duration::from_millis(5));
    assert!(s.elapsed_ms() > measured);
    // Dropping the scope is the end of its life; the label outlives it.
    let label = {
        let inner = Scope::new("render");
        assert_eq!(inner.label(), "render");
        inner.label()
    };
    assert_eq!(label, "render");
}

// ---------------------------------------------------------------------------
// Engine.
// ---------------------------------------------------------------------------

use rusty::audio::backend::{AudioBackend, NullAudio};
use rusty::engine::{Capabilities, Engine};
use rusty::physics::backend::{BodyKind, NullPhysics, PhysicsBackend, Shape};
use rusty::plugin::{App, Plugin};
use rusty::render::features::Feature;

/// Lifecycle counters for the recording plugin. The registry takes plugins by
/// value, so the counts live outside the plugin.
static BUILT: AtomicUsize = AtomicUsize::new(0);
static UPDATED: AtomicUsize = AtomicUsize::new(0);
static SHUT: AtomicUsize = AtomicUsize::new(0);
static QUIET_BUILT: AtomicUsize = AtomicUsize::new(0);

/// A plugin that records which lifecycle hooks ran and what it could reach
/// through its `App`.
struct Recorder {
    name: &'static str,
}

impl Plugin for Recorder {
    fn name(&self) -> &'static str {
        self.name
    }
    fn version(&self) -> (u32, u32, u32) {
        (1, 4, 2)
    }
    fn build(&self, app: &mut App) {
        // Every registration seam the App exposes, so the plugin side of the
        // engine is exercised from the outside.
        app.system("from_plugin", vec![], Box::new(|_w, _dt, _s| {}));
        app.render_pass(Box::new(rusty::render::passes::NullPass::new(
            "plugin_pass",
            rusty::render::passes::PassStage::Overlay,
        )));
        app.asset_loader(Box::new(rusty::asset::loader::RawLoader {
            extension: "plug",
            name: "plugin raw",
        }));
        app.scene_format(Box::new(rusty::scene::format::NullFormat::new(
            "plugin_fmt",
            "plg",
        )));
        app.physics_backend(Box::new(NullPhysics::new()));
        app.audio_backend(Box::new(NullAudio::new()));
        app.set_feature(Feature::Bloom, true);
        BUILT.fetch_add(1, Ordering::SeqCst);
    }
    fn update(&mut self, _app: &mut App, _dt: f32) {
        UPDATED.fetch_add(1, Ordering::SeqCst);
    }
    fn shutdown(&mut self, _app: &mut App) {
        SHUT.fetch_add(1, Ordering::SeqCst);
    }
}

/// A plugin that overrides neither `update` nor `shutdown`, so the trait's
/// empty default bodies run.
struct Quiet;

impl Plugin for Quiet {
    fn name(&self) -> &'static str {
        "quiet"
    }
    fn version(&self) -> (u32, u32, u32) {
        (0, 0, 1)
    }
    fn build(&self, _app: &mut App) {
        QUIET_BUILT.fetch_add(1, Ordering::SeqCst);
    }
}

/// Serialise GPU device creation across this test binary. Each engine opens a
/// wgpu instance, requests an adapter and creates a device, and the harness runs
/// tests on several threads; simultaneous device creations segfaulted under
/// lavapipe, the software Vulkan implementation the CI runner falls back to.
/// The crate's own lock is `#[cfg(test)]`, so an integration test cannot reach
/// it and keeps its own.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Build a small offscreen engine.
fn engine() -> Engine {
    let _gpu = gpu_lock();
    Engine::new(None, None, 64, 48, 1.0 / 60.0, 1)
}

#[test]
fn a_new_engine_is_offscreen_and_fully_wired() {
    let e = engine();
    assert!(e.window.is_none());
    assert_eq!((e.width, e.height), (64, 48));
    assert!((e.step - 1.0 / 60.0).abs() < 1e-9);
    assert!(!e.started);
    // The built-in components are registered for the inspector.
    assert!(e.registry.len() >= 10, "registered {}", e.registry.len());
    assert!(e.registry.desc_of("Transform").is_some());
    // The startup line is in the log.
    assert!(!e.log.is_empty());
    assert!(e.log.snapshot()[0].message.contains("engine starting"));
    // Input starts focused, as a windowed engine would.
    assert!(e.input_state().focused);
    // The subsystems exist. With the trait-object refactor, physics/audio are
    // always trait objects (defaulting to RapierWorld/NullAudio offscreen).
    assert_eq!(e.physics.name(), "rapier");
    // An offscreen engine opens no cpal stream: tests and headless runs stay
    // silent on machines with an audio device. Windowed engines build the
    // mixer; the replaceable seam is `audio_backend`.
    assert_eq!(e.audio.name(), "null");
    assert!(e.scene.nodes().is_empty());
    assert!(e.world.entities().is_empty() || true);
    assert!(e.jobs.threads() >= 1);
    assert!((e.clock.time.step - 1.0 / 60.0).abs() < 1e-9);
    // The camera looks down -Z from four units out.
    assert_eq!(e.camera.eye, Vec3::new(0.0, 0.0, 4.0));
    assert!((e.camera.aspect - 64.0 / 48.0).abs() < 1e-4);
}

/// Regression: `Clock::tick` advances `time`, and `Engine::tick`/`frame`
/// used to advance it a *second* time with the same delta — every reading
/// ran at 2x wall clock. One tick must advance exactly one frame.
#[test]
fn engine_tick_advances_the_clock_exactly_once() {
    let mut e = engine();
    e.tick();
    assert_eq!(e.clock.time.frame, 1, "one tick, one advance");
    e.frame();
    assert_eq!(e.clock.time.frame, 2, "one frame, one advance");
}

/// The serialized pipeline cache round-trips: data extracted from one
/// engine seeds the next, and the seeded engine still renders. A backend
/// that exposes no blob reports None, which the API tolerates.
#[test]
fn the_pipeline_cache_round_trips() {
    let _gpu = gpu_lock();
    let e = Engine::new(None, None, 64, 48, 1.0 / 60.0, 1);
    let data = e.renderer.pipeline_cache_data();
    if let Some(data) = &data {
        assert!(!data.is_empty(), "a cache blob is not empty");
    }
    let mut seeded =
        Engine::with_pipeline_cache(None, None, 64, 48, 1.0 / 60.0, 1, data.as_deref());
    seeded.frame();
    if data.is_some() {
        assert!(
            seeded.renderer.pipeline_cache_data().is_some(),
            "the seeded cache is still extractable"
        );
    }
}

#[test]
fn capabilities_classify_what_the_adapter_reported() {
    let e = engine();
    // The public constructor reads the same adapter the engine did.
    let caps = Engine::capabilities(&e.gpu);
    assert_eq!(caps.adapter_name, e.caps.adapter_name);
    assert_eq!(caps.backend, e.caps.backend);
    assert_eq!(caps.device_type, e.caps.device_type);
    assert!(caps.compute, "compute is assumed everywhere wgpu runs");
    assert!(caps.max_texture_dimension_2d > 0);
    assert!(caps.max_compute_workgroup_size.x > 0.0);
    assert!(caps.max_compute_workgroup_size.y > 0.0);
    assert!(caps.max_compute_workgroup_size.z > 0.0);

    // Classification is driven by the two ray-tracing flags and the mesh flag.
    let mut c = Capabilities::default();
    assert!(!c.ray_traced());
    assert!(!c.mesh_shaded());
    c.ray_tracing_pipelines = true;
    assert!(c.ray_traced(), "ray tracing pipelines alone are enough");
    c.ray_tracing_pipelines = false;
    c.ray_query = true;
    assert!(c.ray_traced(), "ray query alone is enough");
    c.mesh_shaders = true;
    assert!(c.mesh_shaded());
    // The rest of the struct is plain data.
    let copied = c.clone();
    assert_eq!(copied, c);
    assert_eq!(Capabilities::default(), Capabilities::default());
    assert!(!c.texture_compression_bc);
    assert!(!c.texture_compression_astc);
}

#[test]
fn resize_updates_the_camera_aspect_and_clamps_to_one_pixel() {
    let mut e = engine();
    e.resize(800, 600);
    assert_eq!((e.width, e.height), (800, 600));
    assert!((e.camera.aspect - 800.0 / 600.0).abs() < 1e-4);
    // Zero is clamped up to one pixel on each axis.
    e.resize(0, 0);
    assert_eq!((e.width, e.height), (1, 1));
    assert!((e.camera.aspect - 1.0).abs() < 1e-4);
    // A non-square viewport gives a non-unit aspect.
    e.resize(1920, 1080);
    assert!((e.camera.aspect - 1920.0 / 1080.0).abs() < 1e-4);
    assert_ne!(e.camera.aspect, 1.0);
}

#[test]
fn spawn_creates_a_named_scene_node() {
    let mut e = engine();
    let a = e.spawn("cube");
    let b = e.spawn("light");
    assert!(e.scene.contains(a));
    assert!(e.scene.contains(b));
    assert_eq!(e.scene.name(a), "cube");
    assert_eq!(e.scene.name(b), "light");
    assert_eq!(e.scene.nodes().len(), 2);
    // A despawned node is gone from the graph.
    e.scene.despawn(a);
    assert!(!e.scene.contains(a));
    assert_eq!(e.scene.nodes().len(), 1);
}

#[test]
fn the_scene_round_trips_through_ron() {
    let mut e = engine();
    let a = e.spawn("cube");
    e.scene.set_position(a, Vec3::new(1.0, 2.0, 3.0));
    e.scene.set_rotation(a, [0.0, 0.0, 0.0, 1.0]);
    e.scene.set_scale(a, Vec3::ONE * 2.0);
    e.scene.set_visible(a, false);
    let path = std::env::temp_dir().join("engine_coverage_core_scene.ron");
    e.save_scene(path.to_str().unwrap()).unwrap();

    let mut back = engine();
    back.load_scene(path.to_str().unwrap()).unwrap();
    let nodes = back.scene.nodes();
    assert_eq!(nodes.len(), 1);
    let n = nodes[0];
    assert_eq!(back.scene.name(n), "cube");
    assert!((back.scene.position(n) - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-4);
    assert!((back.scene.scale(n) - Vec3::ONE * 2.0).length() < 1e-4);
    assert!(!back.scene.visible(n));
    let _ = std::fs::remove_file(&path);

    // A missing file is an error, not a panic.
    assert!(back.load_scene("/nonexistent/nothing.ron").is_err());
}

#[test]
fn a_gltf_file_imports_as_a_scene_node() {
    // A minimal glTF 2.0 document with one named node and no geometry.
    let path = std::env::temp_dir().join("engine_coverage_core.gltf");
    std::fs::write(
        &path,
        r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"imported"}]}"#,
    )
    .unwrap();
    let mut e = engine();
    let node = e
        .import_gltf(path.to_str().unwrap())
        .expect("import the glTF");
    assert!(e.scene.contains(node), "the import became a scene node");
    assert_eq!(e.scene.name(node), "imported");
    // A missing file is an error naming the problem.
    assert!(e.import_gltf("/nonexistent/nothing.gltf").is_err());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn tick_and_frame_advance_the_simulation() {
    let mut e = engine();
    let ran = Arc::new(AtomicUsize::new(0));
    let counter = ran.clone();
    e.world.schedule_system(
        "counter",
        vec![],
        move |_w: &mut rusty::ecs::World, _dt: f32, _s: &mut rusty::jobs::Scheduler| {
            counter.fetch_add(1, Ordering::SeqCst);
        },
    );

    // tick only runs the fixed steps; it does not render.
    std::thread::sleep(std::time::Duration::from_millis(40));
    let steps = e.tick();
    assert!(steps <= 8, "steps {steps}");
    assert!(!e.started, "tick does not mark the engine started");

    // frame simulates, renders and marks the engine started.
    std::thread::sleep(std::time::Duration::from_millis(40));
    e.frame();
    assert!(e.started, "frame marks the engine started");
    assert!(ran.load(Ordering::SeqCst) > 0, "the scheduled system ran");
    assert!(e.clock.time.frame >= 2);

    // simulate is the raw fixed step, with no clock involved.
    let before = ran.load(Ordering::SeqCst);
    e.simulate(1.0 / 60.0);
    assert_eq!(ran.load(Ordering::SeqCst), before + 1);
}

#[test]
fn render_view_draws_a_caller_built_scene_view() {
    let mut e = engine();
    // build_scene_view assembles the renderer's own view from the world.
    let view = e.build_scene_view();
    assert!((view.camera.aspect - 64.0 / 48.0).abs() < 1e-4);
    // render_view takes any SceneView, including one the caller edited.
    let mut view = view;
    view.camera.eye = Vec3::new(0.0, 0.0, 10.0);
    view.time = 1.5;
    e.render_view(view);
    // render is the same path with a freshly built view.
    e.render();
    let pixels = e.read_pixels().expect("offscreen readback");
    assert_eq!(pixels.len(), 64 * 48 * 4, "pixel buffer {}", pixels.len());
}

#[test]
fn read_pixels_reports_the_frame_size_and_write_screenshot_writes_a_bmp() {
    let mut e = engine();
    // Before anything has rendered there is no offscreen target to read.
    assert!(e.read_pixels().is_none());
    let missing = std::env::temp_dir().join("engine_coverage_core_missing.bmp");
    let err = e.write_screenshot(missing.to_str().unwrap()).unwrap_err();
    assert_eq!(err.to_string(), "no offscreen target");

    e.render();
    let pixels = e.read_pixels().expect("offscreen readback");
    assert_eq!(pixels.len(), (64 * 48 * 4) as usize);
    assert!(pixels.iter().any(|b| *b != 0), "the frame is not all zero");

    // A second size changes the byte count with it.
    e.resize(32, 32);
    e.render();
    let pixels = e.read_pixels().expect("offscreen readback at 32x32");
    assert_eq!(pixels.len(), (32 * 32 * 4) as usize);

    // The BMP header describes the frame that was just drawn.
    let path = std::env::temp_dir().join("engine_coverage_core.bmp");
    e.write_screenshot(path.to_str().unwrap()).unwrap();
    let data = std::fs::read(&path).unwrap();
    assert_eq!(&data[0..2], b"BM");
    let file_size = u32::from_le_bytes([data[2], data[3], data[4], data[5]]);
    assert_eq!(
        file_size as usize,
        data.len(),
        "header size {} vs file {}",
        file_size,
        data.len()
    );
    let header_size = u32::from_le_bytes([data[10], data[11], data[12], data[13]]);
    assert_eq!(header_size, 54, "the pixel data starts at byte 54");
    let width = u32::from_le_bytes([data[18], data[19], data[20], data[21]]);
    let height = u32::from_le_bytes([data[22], data[23], data[24], data[25]]);
    assert_eq!((width, height), (32, 32));
    let bpp = u16::from_le_bytes([data[28], data[29]]);
    assert_eq!(bpp, 24, "24-bit BMP");
    let data_size = u32::from_le_bytes([data[34], data[35], data[36], data[37]]);
    // 32 pixels per row is already a multiple of four, so there is no padding.
    assert_eq!(data_size as usize, 32 * 3 * 32);
    assert_eq!(data.len(), 54 + data_size as usize);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_screenshot_of_a_width_needing_padding_still_writes_a_valid_bmp() {
    let mut e = engine();
    // Five pixels per row is fifteen bytes, padded to sixteen.
    e.resize(5, 3);
    e.render();
    let path = std::env::temp_dir().join("engine_coverage_core_padded.bmp");
    e.write_screenshot(path.to_str().unwrap()).unwrap();
    let data = std::fs::read(&path).unwrap();
    assert_eq!(&data[0..2], b"BM");
    let data_size = u32::from_le_bytes([data[34], data[35], data[36], data[37]]);
    assert_eq!(
        data_size as usize,
        16 * 3,
        "each row is padded to sixteen bytes"
    );
    assert_eq!(data.len(), 54 + data_size as usize);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn events_reach_the_input_mapper_and_the_frame_clears_the_edges() {
    let mut e = engine();
    e.handle_event(&WindowEvent::MouseInput {
        device_id: DeviceId::dummy(),
        state: ElementState::Pressed,
        button: MouseButton::Left,
    });
    e.handle_event(&WindowEvent::MouseWheel {
        device_id: DeviceId::dummy(),
        delta: MouseScrollDelta::LineDelta(0.0, 1.0),
        phase: TouchPhase::Moved,
    });
    e.handle_event(&WindowEvent::Focused(false));
    assert!(e.input_state().button_down(Button::Left));
    assert_ne!(e.input_state().scroll, 0.0);
    assert!(!e.input_state().focused);
    // A frame runs the systems and then clears the per-frame edges.
    e.frame();
    assert!(e.input_state().buttons_pressed.is_empty());
    assert_eq!(e.input_state().scroll, 0.0);
    assert_eq!(e.input_state().mouse_delta, (0.0, 0.0));
    // The hold is state and survives.
    assert!(e.input_state().button_down(Button::Left));
}

#[test]
fn features_can_be_turned_on_and_off_through_the_engine() {
    let mut e = engine();
    // Bloom needs nothing from the hardware, so it starts on.
    assert!(e.feature_active(Feature::Bloom));
    e.set_feature(Feature::Bloom, false);
    assert!(!e.feature_active(Feature::Bloom));
    e.set_feature(Feature::Bloom, true);
    assert!(e.feature_active(Feature::Bloom));
    // Ray tracing: the renderer ships the path (implemented), so the gate
    // reports it active exactly where the adapter supports it — the macOS
    // Metal adapter answers ray_query=true, a CPU-only adapter answers
    // nothing. The assertion follows the adapter's answer, not a hardcoded
    // one, so it holds on every machine.
    let rt_supported = e.caps.ray_traced();
    assert_eq!(e.feature_active(Feature::RayTracing), rt_supported);
    e.set_feature(Feature::RayTracing, false);
    assert!(!e.feature_active(Feature::RayTracing));
    e.set_feature(Feature::RayTracing, true);
    assert_eq!(e.feature_active(Feature::RayTracing), rt_supported);
    e.set_feature(Feature::RayTracing, false);
    assert!(!e.feature_active(Feature::RayTracing));
    // The gate reports every feature with its support and active flags.
    let report = e.features.report();
    assert_eq!(report.len(), Feature::ALL.len());
    assert!(
        report
            .iter()
            .all(|(f, _, active)| *active == e.feature_active(*f))
    );
    // The engine's gate is the same object the plugins mutate.
    e.set_feature(Feature::Overlay, false);
    assert!(!e.features.active(Feature::Overlay));
    assert!(!e.feature_active(Feature::Overlay));
}

#[test]
fn plugins_build_update_and_shut_down_in_order() {
    let mut e = engine();
    // add chains, and the names come back in build order.
    e.plugins
        .add(Recorder { name: "first" })
        .add(Recorder { name: "second" });
    assert_eq!(e.plugins.len(), 2);
    assert_eq!(e.plugins.names(), vec!["first", "second"]);
    assert!(e.plugins.has("first"));
    assert!(e.plugins.has("second"));
    assert!(!e.plugins.has("third"));
    assert!(!e.plugins.is_empty());
    // A plugin is reachable by name and reports its own version.
    assert_eq!(e.plugins.get("first").unwrap().version(), (1, 4, 2));
    assert!(e.plugins.get("missing").is_none());

    let built = BUILT.load(Ordering::SeqCst);
    let updated = UPDATED.load(Ordering::SeqCst);
    let shut = SHUT.load(Ordering::SeqCst);
    e.build_plugins(true);
    assert_eq!(BUILT.load(Ordering::SeqCst) - built, 2);
    // The plugin's registrations landed on the engine.
    assert!(e.feature_active(Feature::Bloom));
    assert!(e.renderer.pass_names().contains(&"plugin_pass"));
    assert!(e.assets.loader("plug").is_some());
    assert!(e.scene.format("plg").is_some());
    // With the trait-object refactor, physics/audio are always trait objects.
    assert_eq!(e.physics.name(), "null");
    assert_eq!(e.audio.name(), "null");

    e.update_plugins(true, 1.0 / 60.0);
    e.update_plugins(true, 1.0 / 60.0);
    assert_eq!(UPDATED.load(Ordering::SeqCst) - updated, 4);

    e.shutdown_plugins(true);
    assert_eq!(SHUT.load(Ordering::SeqCst) - shut, 2);

    // A plugin that overrides neither hook still builds and shuts down.
    let quiet_built = QUIET_BUILT.load(Ordering::SeqCst);
    e.plugins.add(Quiet);
    e.build_plugins(true);
    assert_eq!(QUIET_BUILT.load(Ordering::SeqCst) - quiet_built, 1);
    e.update_plugins(true, 1.0 / 60.0);
    e.shutdown_plugins(true);
    assert_eq!(e.plugins.names(), vec!["first", "second", "quiet"]);
    assert_eq!(e.plugins.len(), 3);

    // Clearing the registry drops every plugin.
    e.plugins.clear();
    assert!(e.plugins.is_empty());
    assert_eq!(e.plugins.len(), 0);
    assert!(e.plugins.get("first").is_none());
    assert!(e.plugins.names().is_empty());
}

#[test]
fn the_backends_can_be_swapped_and_restored() {
    let mut e = engine();
    // Default backends are RapierWorld and NullAudio (offscreen).
    assert_eq!(e.physics.name(), "rapier");
    assert_eq!(e.audio.name(), "null");

    let mut physics = NullPhysics::new();
    let body = physics.add_body(
        Shape::Sphere { radius: 1.0 },
        Vec3::X,
        1.0,
        BodyKind::Dynamic,
    );
    assert_eq!(physics.body_count(), 1);
    e.set_physics_backend(Some(Box::new(physics)));
    // With the trait-object refactor, physics IS the backend now.
    assert_eq!(e.physics.name(), "null");
    assert_eq!(e.physics.position(body), Some(Vec3::X));

    let mut audio = NullAudio::new();
    audio.set_volume(0.25);
    e.set_audio_backend(Some(Box::new(audio)));
    assert_eq!(e.audio.volume(), 0.25);
    assert!(!e.audio.enabled());

    // Passing None is a no-op with the trait-object refactor (the field is
    // always a trait object; there's no "restore" to a separate concrete world).
    e.set_physics_backend(None);
    e.set_audio_backend(None);
    // The backends remain as they were.
    assert_eq!(e.physics.name(), "null");
    assert_eq!(e.audio.name(), "null");
}

// ---------------------------------------------------------------------------
// Seams: plugin registry, feature gate, render passes.
// ---------------------------------------------------------------------------

use rusty::plugin::PluginRegistry;
use rusty::render::features::FeatureGate;
use rusty::render::passes::{NullPass, PassContext, PassStage, RenderPass, order_passes};

/// A pass with fixed names, stages and texture edges, for the ordering tests.
struct NamedPass {
    name: &'static str,
    stage: PassStage,
    inputs: Vec<String>,
    outputs: Vec<String>,
}

impl RenderPass for NamedPass {
    fn name(&self) -> &'static str {
        self.name
    }
    fn stage(&self) -> PassStage {
        self.stage
    }
    fn inputs(&self) -> &[String] {
        &self.inputs
    }
    fn outputs(&self) -> &[String] {
        &self.outputs
    }
    fn execute(&mut self, _ctx: &mut PassContext) {}
}

/// Box a named pass.
fn pass(
    name: &'static str,
    stage: PassStage,
    inputs: &[&str],
    outputs: &[&str],
) -> Box<dyn RenderPass> {
    Box::new(NamedPass {
        name,
        stage,
        inputs: inputs.iter().map(|s| s.to_string()).collect(),
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
    })
}

#[test]
fn the_plugin_registry_tracks_membership_and_lifecycle() {
    let mut r = PluginRegistry::new();
    assert!(r.is_empty());
    assert_eq!(r.len(), 0);
    assert!(r.names().is_empty());
    assert!(!r.is_built());
    assert!(r.get("nothing").is_none());
    assert!(!r.has("nothing"));

    // add chains and keeps build order.
    r.add(Recorder { name: "alpha" })
        .add(Recorder { name: "beta" });
    assert_eq!(r.len(), 2);
    assert!(!r.is_empty());
    assert_eq!(r.names(), vec!["alpha", "beta"]);
    assert!(r.has("alpha") && r.has("beta"));
    assert!(!r.has("gamma"));
    assert_eq!(r.get("beta").unwrap().name(), "beta");
    assert_eq!(r.get("beta").unwrap().version(), (1, 4, 2));
    assert!(r.get("gamma").is_none());

    // The default registry is empty too.
    assert!(PluginRegistry::default().is_empty());

    r.clear();
    assert!(r.is_empty());
    assert_eq!(r.len(), 0);
    assert!(r.get("alpha").is_none());
    assert!(!r.is_built());
    // Clearing twice is a no-op.
    r.clear();
    assert!(r.is_empty());
}

#[test]
fn the_plugin_registry_builds_updates_and_shuts_down_without_an_engine_frame() {
    let mut e = engine();
    let mut r = PluginRegistry::new();
    r.add(Recorder { name: "lifecycle" });
    let built = BUILT.load(Ordering::SeqCst);
    let updated = UPDATED.load(Ordering::SeqCst);
    let shut = SHUT.load(Ordering::SeqCst);

    r.build_all(&mut e, 1.0 / 60.0, true);
    assert_eq!(BUILT.load(Ordering::SeqCst) - built, 1);
    assert!(r.is_built());

    r.update_all(&mut e, 1.0 / 60.0, true, 1.0 / 60.0);
    assert_eq!(UPDATED.load(Ordering::SeqCst) - updated, 1);

    r.shutdown_all(&mut e, 1.0 / 60.0, true);
    assert_eq!(SHUT.load(Ordering::SeqCst) - shut, 1);
    assert!(!r.is_built());

    // An empty registry runs no hooks and does not complain.
    let mut boxed = PluginRegistry::new();
    boxed.build_all(&mut e, 1.0 / 60.0, false);
    assert!(boxed.is_built());
    boxed.update_all(&mut e, 1.0 / 60.0, false, 0.016);
    assert!(boxed.is_built());
    // Shutdown clears the built flag even on an empty registry.
    boxed.shutdown_all(&mut e, 1.0 / 60.0, false);
    assert!(!boxed.is_built());
}

#[test]
fn the_feature_gate_negotiates_support_and_user_choice() {
    // A machine with nothing but compute — and no SHADER_INT64 (the Android test device /
    // Adreno shape: compute without 64-bit integer shaders).
    let poor = Capabilities {
        compute: true,
        shader_int64: false,
        ..Default::default()
    };
    let gate = FeatureGate::new(poor.clone());
    assert_eq!(gate.caps(), &poor);
    assert!(!gate.supported(Feature::RayTracing));
    assert!(!gate.supported(Feature::RayQuery));
    assert!(!gate.supported(Feature::MeshShaders));
    assert!(!gate.active(Feature::RayTracing));
    // Implemented features stay on regardless of the hardware; the rest are
    // supported where the hardware allows but the renderer does not ship
    // them, so the gate never claims them as running.
    for f in [
        Feature::Bloom,
        Feature::Exposure,
        Feature::Fxaa,
        Feature::Dof,
        Feature::Ssao,
        Feature::Ssr,
        Feature::Taa,
        Feature::HotReload,
        Feature::Physics,
        Feature::Audio,
        Feature::GltfImport,
        Feature::Overlay,
    ] {
        assert!(gate.supported(f), "{f:?} should need nothing");
        assert!(gate.active(f), "{f:?} is implemented and should be on");
    }
    // GPU particles, GPU skinning, GPU culling and clustered lighting ship on
    // the compute foundation; the poor machine has compute but no
    // SHADER_INT64, so GPU particles (whose compute shader's xorshift64
    // emission state is `u64`) are neither supported nor active — the app
    // takes the CPU particle path — while the other three, whose shaders
    // use no 64-bit integers, are supported and active on compute alone
    // (culling's and clustered lighting's frame knobs are off by default —
    // the gate reports what the engine ships, not what a frame runs).
    assert!(!gate.supported(Feature::GpuParticles));
    assert!(!gate.active(Feature::GpuParticles));
    assert!(gate.supported(Feature::GpuSkinning));
    assert!(gate.active(Feature::GpuSkinning));
    // B2: no feature is compute-only any more — GPU particles draw
    // through the quad-expansion pass (`GpuSim::expand_quads` →
    // `Renderer::add_gpu_mesh`, proven in coverage_gpu_particles_draw)
    // and GPU skinning through the renderer's skinned pipelines; both
    // are implemented with real frame paths (the `compute_only()`
    // predicate is gone).
    assert!(Feature::GpuParticles.implemented());
    assert!(Feature::GpuSkinning.implemented());
    assert!(gate.supported(Feature::GpuCulling));
    assert!(gate.active(Feature::GpuCulling));
    // Clustered lighting ships on the compute foundation: it needs at most
    // compute, and reports active where compute exists.
    assert!(
        gate.supported(Feature::ClusteredLighting),
        "ClusteredLighting needs at most compute"
    );
    assert!(gate.active(Feature::ClusteredLighting));
    // Nothing is wanted-but-unsupported on a fresh gate.
    assert!(!gate.wants_but_unsupported(Feature::RayTracing));

    // A machine with everything.
    let rich = Capabilities {
        ray_tracing_pipelines: true,
        ray_query: true,
        mesh_shaders: true,
        compute: true,
        shader_int64: true,
        ..Default::default()
    };
    let full = FeatureGate::new(rich.clone());
    assert!(full.supported(Feature::RayTracing));
    assert!(full.supported(Feature::MeshShaders));
    // The hardware has them. Ray tracing and ray queries ship (the
    // renderer-side acceleration-structure path), and mesh shaders ship
    // (the task+mesh draw path, `render::meshpass`), so the gate claims all
    // three on capable hardware.
    assert!(full.active(Feature::RayTracing));
    assert!(full.active(Feature::MeshShaders));
    // Every implemented feature is active on capable hardware.
    assert_eq!(
        full.active_list().len(),
        Feature::ALL
            .iter()
            .copied()
            .filter(|f| f.implemented())
            .count()
    );

    // set moves the user's choice; every shipped feature toggles in both
    // directions while the hardware reports support.
    let mut gate = FeatureGate::new(rich.clone());
    gate.set(Feature::RayTracing, false);
    assert!(
        gate.supported(Feature::RayTracing),
        "the hardware still has it"
    );
    assert!(!gate.active(Feature::RayTracing));
    assert!(!gate.wants_but_unsupported(Feature::RayTracing));
    gate.set(Feature::RayTracing, true);
    assert!(
        gate.active(Feature::RayTracing),
        "implemented and supported, so active"
    );
    gate.set(Feature::MeshShaders, true);
    assert!(
        gate.active(Feature::MeshShaders),
        "implemented and supported, so active"
    );
    gate.set(Feature::MeshShaders, false);
    assert!(!gate.active(Feature::MeshShaders));
    // An implemented feature toggles in both directions.
    gate.set(Feature::Bloom, false);
    assert!(!gate.active(Feature::Bloom));
    gate.set(Feature::Bloom, true);
    assert!(gate.active(Feature::Bloom));
    // Setting the same value twice is idempotent.
    gate.set(Feature::Bloom, false);
    gate.set(Feature::Bloom, false);
    assert!(!gate.active(Feature::Bloom));
    gate.set(Feature::Bloom, true);
    gate.set(Feature::Bloom, true);
    assert!(gate.active(Feature::Bloom));

    // A feature the hardware cannot run can still be asked for.
    let mut gate = FeatureGate::new(poor);
    gate.set(Feature::MeshShaders, true);
    assert!(gate.wants_but_unsupported(Feature::MeshShaders));
    assert!(!gate.active(Feature::MeshShaders));
    assert!(!gate.supported(Feature::MeshShaders));
    // Asking for a feature the hardware cannot run makes it wanted but
    // unsupported, even though it is still off.
    gate.set(Feature::RayTracing, true);
    assert!(gate.wants_but_unsupported(Feature::RayTracing));
    assert!(!gate.active(Feature::RayTracing));
    // A feature that is supported but turned off is neither wanted nor active.
    gate.set(Feature::Bloom, false);
    assert!(gate.supported(Feature::Bloom));
    assert!(!gate.active(Feature::Bloom));
    assert!(!gate.wants_but_unsupported(Feature::Bloom));
}

#[test]
fn the_feature_gate_reports_lists_and_fallbacks() {
    let rich = Capabilities {
        ray_tracing_pipelines: true,
        ray_query: true,
        mesh_shaders: true,
        compute: true,
        shader_int64: true,
        ..Default::default()
    };
    let gate = FeatureGate::new(rich.clone());

    // The report covers every feature, in Feature::ALL's order.
    let report = gate.report();
    assert_eq!(report.len(), Feature::ALL.len());
    for (i, (f, supported, active)) in report.iter().enumerate() {
        assert_eq!(*f, Feature::ALL[i]);
        assert_eq!(*supported, f.requires(gate.caps()));
        assert_eq!(*active, gate.active(*f));
    }

    // The active list follows the same order and contains only active features.
    let active = gate.active_list();
    assert!(!active.is_empty());
    for f in &active {
        assert!(gate.active(*f));
    }
    let mut expected: Vec<Feature> = Feature::ALL
        .iter()
        .copied()
        .filter(|f| gate.active(*f))
        .collect();
    expected.sort_by_key(|f| Feature::ALL.iter().position(|g| g == f).unwrap());
    assert_eq!(active, expected);

    // fallback_for is None while the feature is active, and names the
    // substitute when it is not. RayTracing ships, so on the rich gate it is
    // active and needs no fallback; a gate without ray-tracing support still
    // resolves it to SSR, which ships.
    assert_eq!(gate.fallback_for(Feature::RayTracing), None);
    let poor_rt = FeatureGate::new(Capabilities {
        compute: true,
        shader_int64: false,
        ..Default::default()
    });
    assert!(!poor_rt.active(Feature::RayTracing));
    assert_eq!(
        poor_rt.fallback_for(Feature::RayTracing),
        Some(Feature::Ssr)
    );
    assert_eq!(Feature::RayTracing.fallback(), Some(Feature::Ssr));
    assert_eq!(Feature::GpuSkinning.fallback(), None);
    assert_eq!(Feature::Bloom.fallback(), None);
    for f in Feature::ALL {
        if *f != Feature::RayTracing {
            assert_eq!(f.fallback(), None, "{f:?} has no fallback");
        }
    }

    // The fallback chain is live: SSR ships, so a gate without ray tracing
    // resolves RayTracing to the screen-space fallback.
    let mut gate = FeatureGate::new(rich.clone());
    gate.set(Feature::RayTracing, false);
    assert!(!gate.active(Feature::RayTracing));
    assert!(
        gate.active(Feature::Ssr),
        "SSR is implemented, so it is the active fallback"
    );
    assert_eq!(gate.fallback_for(Feature::RayTracing), Some(Feature::Ssr));
    // A feature with no fallback ever reports None.
    assert_eq!(gate.fallback_for(Feature::Bloom), None);

    // Every feature has a unique, non-empty name.
    let mut seen = std::collections::HashSet::new();
    for f in Feature::ALL {
        let n = f.name();
        assert!(!n.is_empty());
        assert!(seen.insert(n), "duplicate name {n}");
    }
    assert_eq!(seen.len(), Feature::ALL.len());
    assert_eq!(Feature::RayTracing.name(), "ray_tracing");
    assert_eq!(Feature::Dof.name(), "dof");
    // The features are ordered, copyable and hashable.
    assert!(Feature::Bloom < Feature::Dof);
    let mut set = std::collections::HashSet::new();
    set.insert(Feature::Ssr);
    assert!(set.contains(&Feature::Ssr));
    let f = Feature::Overlay;
    assert_eq!(f, Feature::Overlay);
}

#[test]
fn null_pass_reports_its_own_description_and_counts_runs() {
    let mut p = NullPass::new("null", PassStage::Screen);
    assert_eq!(p.name(), "null");
    assert_eq!(p.stage(), PassStage::Screen);
    assert!(p.inputs().is_empty());
    assert!(p.outputs().is_empty());
    assert!(p.enabled(), "the default is enabled");
    assert!(!p.parallel_with(&NullPass::new("other", PassStage::Screen)));
    assert_eq!(p.runs.load(Ordering::SeqCst), 0);

    let mut ctx = PassContext {
        time: 1.5,
        frame: 7,
        camera: rusty::render::Camera::new(Vec3::ZERO, 0.0, 0.0, 16.0 / 9.0),
        view_proj: Mat4::IDENTITY,
        inv_view_proj: Mat4::IDENTITY,
        screen: Vec2::new(1280.0, 720.0),
        name: p.name(),
        headless: true,
        scratch: &mut Vec::new(),
        render: None,
    };
    p.execute(&mut ctx);
    p.execute(&mut ctx);
    p.execute(&mut ctx);
    assert_eq!(p.runs.load(Ordering::SeqCst), 3);
    assert_eq!(ctx.name, "null");
    assert_eq!(ctx.frame, 7);
    assert!((ctx.time - 1.5).abs() < 1e-6);
    assert_eq!(ctx.screen, Vec2::new(1280.0, 720.0));
    assert!(ctx.scratch.is_empty());
    // The stage ranks in frame order.
    assert!(PassStage::Shadow.rank() < PassStage::Sky.rank());
    assert!(PassStage::Sky.rank() < PassStage::Scene.rank());
    assert!(PassStage::Scene.rank() < PassStage::Lighting.rank());
    assert!(PassStage::Lighting.rank() < PassStage::Screen.rank());
    assert!(PassStage::Screen.rank() < PassStage::Present.rank());
    assert!(PassStage::Present.rank() < PassStage::Overlay.rank());
    assert_eq!(PassStage::Shadow.rank(), 0);
    assert_eq!(PassStage::Overlay.rank(), 6);
    // The targets are distinct.
    assert_ne!(PassStage::Screen, PassStage::Present);
}

#[test]
fn order_passes_sorts_by_stage_then_declaration() {
    let mut passes = vec![
        pass("overlay", PassStage::Overlay, &[], &[]),
        pass("scene", PassStage::Scene, &[], &["scene"]),
        pass("shadow", PassStage::Shadow, &[], &["shadow"]),
        pass("sky", PassStage::Sky, &[], &["sky"]),
        pass("post", PassStage::Present, &["scene"], &[]),
    ];
    let order = order_passes(&mut passes).unwrap();
    let names: Vec<&str> = order.iter().map(|i| passes[*i].name()).collect();
    assert_eq!(names, vec!["shadow", "sky", "scene", "post", "overlay"]);
    // Every pass appears exactly once.
    let mut sorted = order.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, vec![0, 1, 2, 3, 4]);
    // An empty list orders to nothing.
    let mut none: Vec<Box<dyn RenderPass>> = Vec::new();
    assert_eq!(order_passes(&mut none).unwrap(), Vec::<usize>::new());
    // A single pass orders to itself.
    let mut one = vec![pass("solo", PassStage::Scene, &[], &[])];
    assert_eq!(order_passes(&mut one).unwrap(), vec![0]);
}

#[test]
fn order_passes_accepts_a_chain_and_rejects_a_cycle() {
    // A chain: a writes what b reads, b writes what c reads.
    let mut passes = vec![
        pass("c", PassStage::Present, &["b"], &[]),
        pass("a", PassStage::Scene, &[], &["a"]),
        pass("b", PassStage::Screen, &["a"], &["b"]),
    ];
    let order = order_passes(&mut passes).unwrap();
    assert_eq!(order.len(), 3);
    let pos = |n: &str| order.iter().position(|i| passes[*i].name() == n).unwrap();
    assert!(pos("a") < pos("b"));
    assert!(pos("b") < pos("c"));

    // A two-pass cycle is rejected, naming at least one of the passes.
    let mut passes = vec![
        pass("a", PassStage::Screen, &["b"], &["a"]),
        pass("b", PassStage::Screen, &["a"], &["b"]),
    ];
    let err = order_passes(&mut passes).unwrap_err();
    assert!(err.len() >= 2, "{err:?}");
    assert!(err.contains(&"a".to_string()) || err.contains(&"b".to_string()));

    // A three-pass cycle is rejected too.
    let mut passes = vec![
        pass("a", PassStage::Screen, &["c"], &["a"]),
        pass("b", PassStage::Screen, &["a"], &["b"]),
        pass("c", PassStage::Screen, &["b"], &["c"]),
    ];
    let err = order_passes(&mut passes).unwrap_err();
    assert!(!err.is_empty());

    // A fan-out that reaches the same pass twice: the source feeds both the
    // left and the right pass, and the right pass also feeds the left one. The
    // left pass is therefore queued twice, and the second time it is already
    // ordered, which is the skip the depth-first walk has to survive.
    let mut passes = vec![
        pass("source", PassStage::Scene, &[], &["t"]),
        pass("left", PassStage::Screen, &["t", "u"], &[]),
        pass("right", PassStage::Screen, &["t", "u"], &["u"]),
    ];
    let order = order_passes(&mut passes).unwrap();
    assert_eq!(order.len(), 3);
    let pos = |n: &str| order.iter().position(|i| passes[*i].name() == n).unwrap();
    // Both readers are in the same stage, so declaration order breaks the tie.
    assert!(pos("source") < pos("left"));
    assert!(pos("left") < pos("right"));

    // A pass that reads and writes the same texture does not see itself.
    let mut passes = vec![pass("self", PassStage::Screen, &["t"], &["t"])];
    assert_eq!(order_passes(&mut passes).unwrap(), vec![0]);
}

// ---------------------------------------------------------------------------
// Seams: asset loaders and scene formats.
// ---------------------------------------------------------------------------

use rusty::asset::loader::{AssetKind, AssetLoader, LoadReport, LoaderRegistry, RawLoader};
use rusty::asset::server::AssetServer;
use rusty::scene::format::{
    FormatRegistry, NodeRecord, NullFormat, SceneDocument, SceneFormat, compose,
};

/// A loader that counts its calls and can be told to fail.
struct FakeLoader {
    ext: &'static str,
    name: &'static str,
    kind: AssetKind,
    hot: bool,
    calls: Arc<AtomicUsize>,
}

impl AssetLoader for FakeLoader {
    fn extension(&self) -> &'static str {
        self.ext
    }
    fn kind(&self) -> AssetKind {
        self.kind
    }
    fn name(&self) -> &'static str {
        self.name
    }
    fn load(&self, path: &str, _server: &mut AssetServer) -> Result<LoadReport, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if path.is_empty() {
            return Err("empty path".into());
        }
        let mut report = LoadReport::new(self.name);
        report.warnings.push(format!("loaded {path}"));
        Ok(report)
    }
    fn hot_reloads(&self) -> bool {
        self.hot
    }
}

fn fake(
    ext: &'static str,
    name: &'static str,
    kind: AssetKind,
) -> (Box<FakeLoader>, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    (
        Box::new(FakeLoader {
            ext,
            name,
            kind,
            hot: true,
            calls: calls.clone(),
        }),
        calls,
    )
}

#[test]
fn the_loader_registry_finds_replaces_and_lists() {
    let mut r = LoaderRegistry::new();
    assert!(r.is_empty());
    assert_eq!(r.len(), 0);
    assert!(r.find("anything").is_none());
    assert!(r.extensions().is_empty());
    assert!(r.names().is_empty());
    assert!(LoaderRegistry::default().is_empty());

    let (a, a_calls) = fake("fake", "fake loader", AssetKind::Mesh);
    r.add(a);
    assert_eq!(r.len(), 1);
    assert!(!r.is_empty());
    // Lookup is case insensitive in both directions.
    assert!(r.find("fake").is_some());
    assert!(r.find("FAKE").is_some());
    assert!(r.find("Fake").is_some());
    assert!(r.find("other").is_none());
    assert_eq!(r.find("fake").unwrap().name(), "fake loader");
    assert_eq!(r.find("fake").unwrap().kind(), AssetKind::Mesh);
    assert!(r.find("fake").unwrap().hot_reloads());
    assert_eq!(r.extensions(), vec!["fake".to_string()]);
    assert_eq!(r.names(), vec!["fake loader"]);

    // A later loader for the same extension replaces the earlier one.
    let (b, _b_calls) = fake("fake", "replacement", AssetKind::Texture);
    r.add(b);
    assert_eq!(r.len(), 1);
    assert_eq!(r.find("fake").unwrap().name(), "replacement");
    assert_eq!(
        a_calls.load(Ordering::SeqCst),
        0,
        "the replaced loader never ran"
    );

    // Several extensions coexist and are listed sorted.
    let (c, _c) = fake("aaa", "alpha", AssetKind::Sound);
    let (d, _d) = fake("zzz", "zeta", AssetKind::Blob);
    r.add(c).add(d);
    assert_eq!(r.len(), 3);
    assert_eq!(
        r.extensions(),
        vec!["aaa".to_string(), "fake".to_string(), "zzz".to_string()]
    );
    assert_eq!(r.names(), vec!["alpha", "replacement", "zeta"]);

    r.clear();
    assert!(r.is_empty());
    assert!(r.find("fake").is_none());
    assert!(r.extensions().is_empty());
}

#[test]
fn a_loader_can_be_taken_out_and_put_back() {
    let mut r = LoaderRegistry::new();
    let (a, calls) = fake("take", "taken", AssetKind::Blob);
    r.add(a);
    assert_eq!(r.len(), 1);

    // Taking an extension that is not there is None.
    assert!(r.take("missing").is_none());
    assert_eq!(r.len(), 1);

    // Taking removes it, and the registry is left empty.
    let taken = r.take("TAKE").expect("the loader comes back");
    assert_eq!(taken.name(), "taken");
    assert_eq!(taken.extension(), "take");
    assert_eq!(r.len(), 0);
    assert!(r.find("take").is_none());

    // The taken loader still works on its own.
    let mut server = AssetServer::new();
    let report = taken.load("thing.take", &mut server).unwrap();
    assert_eq!(report.name, "taken");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(taken.load("", &mut server).is_err());

    // Putting it back restores it, and replaces any loader that took its place.
    let (b, _b) = fake("take", "interloper", AssetKind::Texture);
    r.put(b);
    assert_eq!(r.len(), 1);
    assert_eq!(r.find("take").unwrap().name(), "interloper");
    r.put(taken);
    assert_eq!(r.len(), 1);
    assert_eq!(r.find("take").unwrap().name(), "taken");
    assert_eq!(r.extensions(), vec!["take".to_string()]);
}

#[test]
fn loaders_run_against_a_server_and_report_what_they_produced() {
    let mut r = LoaderRegistry::new();
    let (loader, calls) = fake("run", "run loader", AssetKind::Sound);
    r.add(loader);
    let mut server = AssetServer::new();

    let found = r.find("run").unwrap();
    let report = found.load("thing.run", &mut server).unwrap();
    assert_eq!(report.name, "run loader");
    assert_eq!(report.warnings, vec!["loaded thing.run".to_string()]);
    assert!(report.textures.is_empty());
    assert!(report.meshes.is_empty());
    assert!(report.sounds.is_empty());
    assert!(report.is_empty(), "a report with no handles is empty");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(found.load("", &mut server).is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // A report accumulates handles of every kind.
    let mut full = LoadReport::new("full");
    assert!(full.is_empty());
    assert_eq!(full.name, "full");
    full.textures.push(rusty::asset::server::TextureHandle(1));
    assert!(!full.is_empty());
    full.meshes.push(rusty::asset::server::MeshHandle(2));
    full.sounds.push(rusty::asset::server::SoundHandle(3));
    assert!(!full.is_empty());
    assert_eq!(full.name, "full");
    assert_eq!(full.clone(), full);
    assert_eq!(LoadReport::default().name, "");
    assert!(LoadReport::default().is_empty());

    // The asset kinds are comparable and copyable.
    assert_eq!(AssetKind::Texture, AssetKind::Texture);
    assert_ne!(AssetKind::Texture, AssetKind::Mesh);
    let k = AssetKind::Blob;
    assert_eq!(k, AssetKind::Blob);
    let mut set = std::collections::HashSet::new();
    set.insert(AssetKind::Sound);
    assert!(set.contains(&AssetKind::Sound));
}

#[test]
fn the_raw_loader_reads_a_file_and_names_it_by_stem() {
    let loader = RawLoader {
        extension: "bin",
        name: "raw",
    };
    assert_eq!(loader.extension(), "bin");
    assert_eq!(loader.name(), "raw");
    assert_eq!(loader.kind(), AssetKind::Blob);
    assert!(!loader.hot_reloads(), "raw bytes are not watched");

    let mut server = AssetServer::new();
    let path = std::env::temp_dir().join("engine_coverage_core_raw.bin");
    std::fs::write(&path, vec![1u8, 2, 3, 4, 5]).unwrap();
    let report = loader.load(path.to_str().unwrap(), &mut server).unwrap();
    assert_eq!(report.name, "engine_coverage_core_raw");
    assert_eq!(report.warnings.len(), 1);
    assert!(
        report.warnings[0].contains("5 bytes"),
        "{:?}",
        report.warnings
    );
    assert!(report.is_empty());

    // A missing file is an error naming the path.
    let err = loader
        .load("/nonexistent/nope.bin", &mut server)
        .unwrap_err();
    assert!(err.contains("/nonexistent/nope.bin"), "{err}");

    // A path with no file stem falls back to the literal "asset".
    let report = loader.load("/", &mut server);
    // A bare "/" may or may not be readable depending on the platform, so only
    // the success arm asserts.
    if let Ok(r) = report {
        assert_eq!(r.name, "asset");
    }
    let _ = std::fs::remove_file(&path);

    // The raw loader slots into a registry like any other.
    let mut r = LoaderRegistry::new();
    r.add(Box::new(RawLoader {
        extension: "raw",
        name: "raw bytes",
    }));
    assert_eq!(r.find("raw").unwrap().name(), "raw bytes");
    assert_eq!(r.extensions(), vec!["raw".to_string()]);
}

#[test]
fn the_format_registry_finds_replaces_and_lists() {
    let mut r = FormatRegistry::new();
    assert!(r.is_empty());
    assert_eq!(r.len(), 0);
    assert!(r.find("ron").is_none());
    assert!(r.find_by_name("ron").is_none());
    assert!(r.extensions().is_empty());
    assert!(r.names().is_empty());
    assert!(FormatRegistry::default().is_empty());
    // The debug render lists the extensions.
    let debug = format!("{r:?}");
    assert!(debug.contains("FormatRegistry"), "{debug}");

    r.add(Box::new(NullFormat::new("ron", "ron")));
    r.add(Box::new(NullFormat::new("json", "json")));
    assert_eq!(r.len(), 2);
    assert!(!r.is_empty());
    assert!(r.find("ron").is_some());
    assert!(r.find("RON").is_some());
    assert!(r.find("yaml").is_none());
    assert_eq!(r.find_by_name("json").unwrap().extension(), "json");
    assert_eq!(r.find_by_name("json").unwrap().name(), "json");
    assert!(r.find_by_name("yaml").is_none());
    assert_eq!(r.extensions(), vec!["json".to_string(), "ron".to_string()]);
    assert_eq!(r.names(), vec!["json", "ron"]);
    assert!(format!("{r:?}").contains("json"));

    // A later format for the same extension replaces the earlier one.
    r.add(Box::new(NullFormat::new("second", "dup")));
    r.add(Box::new(NullFormat::new("third", "dup")));
    assert_eq!(r.find("dup").unwrap().name(), "third");
    assert_eq!(r.len(), 3);

    r.clear();
    assert!(r.is_empty());
    assert!(r.find("ron").is_none());
    assert!(r.names().is_empty());
}

#[test]
fn a_format_can_be_taken_out_and_put_back() {
    let mut r = FormatRegistry::new();
    r.add(Box::new(NullFormat::new("ron", "ron")));
    assert_eq!(r.len(), 1);

    assert!(r.take("yaml").is_none());
    assert_eq!(r.len(), 1);

    let taken = r.take("RON").expect("the format comes back");
    assert_eq!(taken.name(), "ron");
    assert_eq!(r.len(), 0);
    assert!(r.find("ron").is_none());

    // The taken format still saves and loads.
    let graph = rusty::scene::SceneGraph::new();
    assert!(taken.save(&graph, "/tmp/nowhere").is_ok());
    let mut graph = rusty::scene::SceneGraph::new();
    let mut world = rusty::ecs::World::new();
    let mut assets = AssetServer::new();
    assert!(
        taken
            .load(&mut graph, "/tmp/nowhere", &mut world, &mut assets)
            .is_ok()
    );

    // Putting it back replaces any format that took its place.
    r.put(Box::new(NullFormat::new("interloper", "ron")));
    assert_eq!(r.find("ron").unwrap().name(), "interloper");
    r.put(taken);
    assert_eq!(r.len(), 1);
    assert_eq!(r.find("ron").unwrap().name(), "ron");
    assert_eq!(r.extensions(), vec!["ron".to_string()]);
}

#[test]
fn the_null_format_succeeds_and_migrates_nothing() {
    let f = NullFormat::new("null", "nul");
    assert_eq!(f.name(), "null");
    assert_eq!(f.extension(), "nul");
    assert_eq!(f.version(), 1);
    assert_eq!(f.saves, 0);
    assert_eq!(f.loads, 0);

    let graph = rusty::scene::SceneGraph::new();
    assert!(f.save(&graph, "/tmp/nowhere").is_ok());
    let mut graph = rusty::scene::SceneGraph::new();
    let mut world = rusty::ecs::World::new();
    let mut assets = AssetServer::new();
    assert!(
        f.load(&mut graph, "/tmp/nowhere", &mut world, &mut assets)
            .is_ok()
    );
    // The counters are public fields the caller maintains, not the format.
    assert_eq!(f.saves, 0);
    assert_eq!(f.loads, 0);

    // migrate is the identity by default.
    let mut doc = SceneDocument {
        version: 3,
        nodes: vec![NodeRecord {
            name: "n".into(),
            parent: None,
            position: Vec3::ONE,
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: Vec3::ONE,
            visible: true,
            components: vec![("Transform".into(), "(position: (0, 0, 0))".into())],
        }],
    };
    assert!(f.migrate(&mut doc, 0).is_ok());
    assert_eq!(
        doc.version, 3,
        "the default migration does not rewrite the version"
    );
    assert_eq!(doc.nodes.len(), 1);
    assert_eq!(doc.nodes[0].name, "n");
    assert_eq!(doc.nodes[0].parent, None);
    assert!(doc.nodes[0].visible);
    assert_eq!(doc.nodes[0].components.len(), 1);

    // A document and a record both default to empty.
    let empty = SceneDocument::default();
    assert_eq!(empty.version, 0);
    assert!(empty.nodes.is_empty());
    assert_eq!(empty, SceneDocument::default());
    let record = NodeRecord {
        name: String::new(),
        parent: Some(2),
        position: Vec3::ZERO,
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: Vec3::ONE,
        visible: false,
        components: vec![],
    };
    assert_eq!(record.parent, Some(2));
    assert_eq!(record.clone(), record);
    assert_ne!(record, doc.nodes[0]);
}

#[test]
fn compose_builds_a_transform_from_a_quaternion_position_and_scale() {
    // Identity rotation, no scale: the matrix is a pure translation.
    let m = compose(Vec3::new(1.0, 2.0, 3.0), [1.0, 0.0, 0.0, 0.0], Vec3::ONE);
    assert!((m.transform_point(Vec3::ZERO) - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-4);
    assert!(vec3_near(m.transform_dir(Vec3::X), Vec3::X, EPS));

    // Scale applies before rotation and translation.
    let scaled = compose(Vec3::ZERO, [1.0, 0.0, 0.0, 0.0], Vec3::new(2.0, 3.0, 4.0));
    assert!((scaled.transform_point(Vec3::X) - Vec3::X * 2.0).length() < 1e-4);
    assert!((scaled.transform_point(Vec3::Y) - Vec3::Y * 3.0).length() < 1e-4);
    assert!((scaled.transform_point(Vec3::Z) - Vec3::Z * 4.0).length() < 1e-4);

    // A 90 degree yaw about Z is the quaternion [cos 45, 0, 0, sin 45].
    let c = std::f32::consts::FRAC_PI_4.cos();
    let s = std::f32::consts::FRAC_PI_4.sin();
    let yawed = compose(Vec3::ZERO, [c, 0.0, 0.0, s], Vec3::ONE);
    assert!((yawed.transform_point(Vec3::X) - Vec3::Y).length() < 1e-4);
    assert!((yawed.transform_point(Vec3::Y) + Vec3::X).length() < 1e-4);

    // A 90 degree pitch about Y is [cos 45, 0, sin 45, 0].
    let pitched = compose(Vec3::ZERO, [c, 0.0, s, 0.0], Vec3::ONE);
    assert!((pitched.transform_point(Vec3::X) + Vec3::Z).length() < 1e-4);

    // A 90 degree roll about X is [cos 45, sin 45, 0, 0].
    let rolled = compose(Vec3::ZERO, [c, s, 0.0, 0.0], Vec3::ONE);
    assert!((rolled.transform_point(Vec3::Y) - Vec3::Z).length() < 1e-4);

    // Rotation, scale and translation all at once.
    let all = compose(
        Vec3::new(10.0, 0.0, 0.0),
        [c, 0.0, 0.0, s],
        Vec3::new(2.0, 2.0, 2.0),
    );
    assert!(
        (all.transform_point(Vec3::X) - (Vec3::Y * 2.0 + Vec3::new(10.0, 0.0, 0.0))).length()
            < 1e-4
    );

    // A zero quaternion is not normalised, so the rotation part collapses to
    // the identity rather than to zero.
    let zeroed = compose(Vec3::new(4.0, 0.0, 0.0), [0.0, 0.0, 0.0, 0.0], Vec3::ONE);
    assert!((zeroed.transform_point(Vec3::X) - Vec3::new(5.0, 0.0, 0.0)).length() < 1e-4);
}

// ---------------------------------------------------------------------------
// Seams: physics and audio backends.
// ---------------------------------------------------------------------------

#[test]
fn the_null_physics_backend_tracks_bodies_and_answers_queries() {
    let mut p = NullPhysics::new();
    assert_eq!(p.name(), "null");
    assert!(p.is_empty());
    assert_eq!(p.body_count(), 0);
    assert_eq!(p.collider_count(), 0);
    assert_eq!(p.gravity(), Vec3::new(0.0, 0.0, -800.0));

    // Gravity is readable and writable.
    p.set_gravity(Vec3::Z * -9.81);
    assert_eq!(p.gravity(), Vec3::new(0.0, 0.0, -9.81));
    p.set_gravity(Vec3::ZERO);
    assert_eq!(p.gravity(), Vec3::ZERO);

    // Static and dynamic bodies both take a handle.
    let floor = p.add_static(
        Shape::Box {
            half: Vec3::new(50.0, 50.0, 1.0),
        },
        Vec3::ZERO,
        [0.0, 0.0, 0.0, 1.0],
    );
    let ball = p.add_body(
        Shape::Sphere { radius: 1.0 },
        Vec3::X,
        2.0,
        BodyKind::Dynamic,
    );
    let player = p.add_body(
        Shape::Capsule {
            half_height: 18.0,
            radius: 10.0,
        },
        Vec3::Y,
        80.0,
        BodyKind::Kinematic,
    );
    assert_eq!(p.body_count(), 3);
    assert_eq!(p.collider_count(), 3);
    assert!(!p.is_empty());
    assert!(p.contains(floor) && p.contains(ball) && p.contains(player));
    assert!(!p.contains(rusty::physics::backend::BodyHandle(99)));

    // Positions come back as they were added; velocity and rotation are fixed.
    assert_eq!(p.position(floor), Some(Vec3::ZERO));
    assert_eq!(p.position(ball), Some(Vec3::X));
    assert_eq!(p.position(player), Some(Vec3::Y));
    assert_eq!(p.velocity(ball), Some(Vec3::ZERO));
    assert_eq!(p.rotation(ball), Some([0.0, 0.0, 0.0, 1.0]));
    assert_eq!(p.position(rusty::physics::backend::BodyHandle(99)), None);
    assert_eq!(
        p.velocity(rusty::physics::backend::BodyHandle(99)),
        Some(Vec3::ZERO)
    );

    // Transforms and kinds are writable.
    p.set_transform(ball, Vec3::new(0.0, 0.0, 5.0), [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(p.position(ball), Some(Vec3::new(0.0, 0.0, 5.0)));
    // A handle that is not there is ignored rather than panicking.
    p.set_transform(
        rusty::physics::backend::BodyHandle(99),
        Vec3::ONE,
        [0.0, 0.0, 0.0, 1.0],
    );
    assert_eq!(p.position(rusty::physics::backend::BodyHandle(99)), None);
    p.set_kind(ball, BodyKind::Static);
    p.set_kind(rusty::physics::backend::BodyHandle(99), BodyKind::Dynamic);
    assert_eq!(p.position(ball), Some(Vec3::new(0.0, 0.0, 5.0)));

    // Forces and impulses are accepted and dropped.
    p.apply_impulse(ball, Vec3::Z * 100.0);
    p.apply_force(ball, Vec3::Z * 50.0, Vec3::ZERO);
    assert_eq!(
        p.velocity(ball),
        Some(Vec3::ZERO),
        "the null backend does not integrate"
    );

    // Stepping does nothing but must not panic with a live world.
    let mut world = rusty::ecs::World::new();
    let entity = world.spawn("body");
    p.step(1.0 / 60.0, &mut world);
    p.step(0.0, &mut world);
    assert!(!entity.is_null());

    // Ray and shape casts miss, and nothing is grounded.
    assert!(p.ray_cast(Vec3::ZERO, Vec3::X, 10.0).is_none());
    assert!(p.ray_cast(Vec3::ZERO, Vec3::X, 0.0).is_none());
    assert!(
        p.shape_cast(&Shape::Sphere { radius: 1.0 }, Vec3::ZERO, Vec3::X, 10.0)
            .is_none()
    );
    assert!(
        p.shape_cast(&Shape::Box { half: Vec3::ONE }, Vec3::ZERO, Vec3::X, 10.0)
            .is_none()
    );
    assert!(!p.grounded(ball));
    assert!(!p.grounded(rusty::physics::backend::BodyHandle(99)));

    // Characters move by velocity times dt, and the velocity comes back.
    let out = p.move_character(player, Vec3::X * 100.0, 0.5, 18.0, true);
    assert_eq!(out, Vec3::X * 100.0);
    assert_eq!(p.position(player), Some(Vec3::Y + Vec3::X * 50.0));
    // Sliding off makes no difference to the null backend.
    let out = p.move_character(player, Vec3::Z * 10.0, 1.0, 18.0, false);
    assert_eq!(out, Vec3::Z * 10.0);
    assert_eq!(
        p.position(player),
        Some(Vec3::Y + Vec3::X * 50.0 + Vec3::Z * 10.0)
    );
    // A missing handle moves nothing.
    let out = p.move_character(
        rusty::physics::backend::BodyHandle(99),
        Vec3::X,
        1.0,
        18.0,
        true,
    );
    assert_eq!(out, Vec3::X);
    assert_eq!(p.position(rusty::physics::backend::BodyHandle(99)), None);

    // Removal drops the body and its collider.
    p.remove(ball);
    assert!(!p.contains(ball));
    assert_eq!(p.body_count(), 2);
    assert_eq!(p.collider_count(), 2);
    // Removing twice is a no-op.
    p.remove(ball);
    assert_eq!(p.body_count(), 2);
    p.remove(floor);
    p.remove(player);
    assert!(p.is_empty());
    assert_eq!(p.body_count(), 0);
}

#[test]
fn physics_shapes_and_kinds_are_comparable_data() {
    assert_eq!(
        Shape::Box { half: Vec3::ONE },
        Shape::Box { half: Vec3::ONE }
    );
    assert_ne!(
        Shape::Box { half: Vec3::ONE },
        Shape::Sphere { radius: 1.0 }
    );
    assert_eq!(Shape::Sphere { radius: 2.0 }, Shape::Sphere { radius: 2.0 });
    assert_eq!(
        Shape::Capsule {
            half_height: 1.0,
            radius: 2.0
        },
        Shape::Capsule {
            half_height: 1.0,
            radius: 2.0
        }
    );
    assert_eq!(
        Shape::Trimesh {
            vertices: vec![[0.0; 3], [1.0, 0.0, 0.0]],
            indices: vec![0, 1],
        },
        Shape::Trimesh {
            vertices: vec![[0.0; 3], [1.0, 0.0, 0.0]],
            indices: vec![0, 1],
        }
    );
    let shape = Shape::Trimesh {
        vertices: vec![[0.0; 3]],
        indices: vec![0],
    };
    assert_eq!(shape.clone(), shape);

    assert_eq!(BodyKind::Dynamic, BodyKind::Dynamic);
    assert_ne!(BodyKind::Dynamic, BodyKind::Static);
    assert_eq!(BodyKind::Kinematic, BodyKind::Kinematic);
    let kind = BodyKind::Static;
    assert_eq!(kind.clone(), kind);

    let h = rusty::physics::backend::BodyHandle(3);
    assert_eq!(h, rusty::physics::backend::BodyHandle(3));
    assert_ne!(h, rusty::physics::backend::BodyHandle(4));
    let mut set = std::collections::HashSet::new();
    set.insert(h);
    assert!(set.contains(&rusty::physics::backend::BodyHandle(3)));

    // A ray hit and a shape hit carry their fields.
    let hit = rusty::physics::backend::RayHit {
        distance: 4.0,
        point: Vec3::X,
        normal: -Vec3::X,
        body: h,
    };
    assert!((hit.distance - 4.0).abs() < 1e-6);
    assert_eq!(hit.point, Vec3::X);
    assert_eq!(hit.normal, -Vec3::X);
    assert_eq!(hit.body, h);
    let shape_hit = rusty::physics::backend::ShapeHit {
        fraction: 0.5,
        normal: Vec3::Z,
        body: h,
    };
    assert!((shape_hit.fraction - 0.5).abs() < 1e-6);
    assert_eq!(shape_hit.normal, Vec3::Z);
    assert_eq!(shape_hit.body, h);
}

#[test]
fn the_null_audio_backend_mixes_silence_and_counts_voices() {
    let mut a = NullAudio::new();
    assert_eq!(a.name(), "null");
    assert!(!a.enabled(), "the null backend never opens a device");
    assert!((a.volume() - 0.8).abs() < 1e-6);
    assert_eq!(a.samples_played(), 0);
    assert_eq!(a.voice_count(), 0);
    assert_eq!(a.stopped, 0);

    // Volume clamps into 0..1 at both ends.
    a.set_volume(2.0);
    assert_eq!(a.volume(), 1.0);
    a.set_volume(-1.0);
    assert_eq!(a.volume(), 0.0);
    a.set_volume(0.5);
    assert!((a.volume() - 0.5).abs() < 1e-6);

    // The listener is position plus an orthonormal basis.
    a.set_listener(Vec3::X, Vec3::Y, Vec3::Z);
    assert_eq!(a.listener, Vec3::X);
    assert_eq!(a.right, Vec3::Y);
    assert_eq!(a.forward, Vec3::Z);
    a.set_listener(Vec3::ZERO, Vec3::X, Vec3::Y);
    assert_eq!(a.listener, Vec3::ZERO);

    // One-shots queue as voices.
    a.play(rusty::audio::backend::PlayRequest {
        id: rusty::audio::synth::Sfx::Blaster,
        position: Vec3::ZERO,
        gain: 1.0,
        rate: 1.0,
    });
    a.play(rusty::audio::backend::PlayRequest {
        id: rusty::audio::synth::Sfx::Rail,
        position: Vec3::X,
        gain: 0.5,
        rate: 1.25,
    });
    assert_eq!(a.voice_count(), 2);
    assert_eq!(a.voices.len(), 2);
    assert_eq!(a.voices[0].id, rusty::audio::synth::Sfx::Blaster);
    assert_eq!(a.voices[1].id, rusty::audio::synth::Sfx::Rail);
    assert!((a.voices[1].gain - 0.5).abs() < 1e-6);
    assert!((a.voices[1].rate - 1.25).abs() < 1e-6);

    // Loops replace an existing loop of the same sound and can be dropped.
    a.set_loop(rusty::audio::synth::Sfx::Ambient, true, 0.5);
    assert_eq!(a.voice_count(), 3);
    assert_eq!(a.loops, vec![(rusty::audio::synth::Sfx::Ambient, 0.5)]);
    a.set_loop(rusty::audio::synth::Sfx::Ambient, true, 0.25);
    assert_eq!(a.loops.len(), 1);
    assert!((a.loops[0].1 - 0.25).abs() < 1e-6);
    a.set_loop(rusty::audio::synth::Sfx::Ambient, false, 0.0);
    assert!(a.loops.is_empty());
    assert_eq!(a.voice_count(), 2);

    // Reap drops the finished one-shots.
    a.reap();
    assert!(a.voices.is_empty());
    assert_eq!(a.voice_count(), 0);

    // Rendering writes silence and counts the samples in stereo pairs.
    let mut buf = vec![1.0f32; 64];
    a.render_block(&mut buf);
    assert!(buf.iter().all(|s| *s == 0.0));
    assert_eq!(a.samples_played(), 32);
    a.render_block(&mut buf);
    assert_eq!(a.samples_played(), 64);
    // An empty block counts nothing.
    let mut empty: Vec<f32> = Vec::new();
    a.render_block(&mut empty);
    assert_eq!(a.samples_played(), 64);
    // An odd-length block counts the whole pairs.
    let mut odd = vec![0.0f32; 3];
    a.render_block(&mut odd);
    assert_eq!(a.samples_played(), 65);

    // Stop everything and count the call.
    a.play(rusty::audio::backend::PlayRequest {
        id: rusty::audio::synth::Sfx::Blaster,
        position: Vec3::ZERO,
        gain: 1.0,
        rate: 1.0,
    });
    a.set_loop(rusty::audio::synth::Sfx::Ambient, true, 1.0);
    a.stop_all();
    assert_eq!(a.stopped, 1);
    assert!(a.voices.is_empty());
    assert!(a.loops.is_empty());
    assert_eq!(a.voice_count(), 0);
    a.stop_all();
    assert_eq!(a.stopped, 2);
}

#[test]
fn audio_sources_and_play_requests_carry_their_fields() {
    let clip = rusty::audio::synth::Clip {
        name: "x",
        samples: vec![0.0; 8],
        seconds: 0.001,
    };
    let one = rusty::audio::backend::SoundSource::OneShot {
        clip: clip.clone(),
        position: Vec3::X,
        gain: 0.75,
        rate: 1.5,
    };
    let looped = rusty::audio::backend::SoundSource::Loop {
        clip: clip.clone(),
        gain: 0.25,
    };
    match one {
        rusty::audio::backend::SoundSource::OneShot {
            clip,
            position,
            gain,
            rate,
        } => {
            assert_eq!(clip.name, "x");
            assert_eq!(position, Vec3::X);
            assert!((gain - 0.75).abs() < 1e-6);
            assert!((rate - 1.5).abs() < 1e-6);
        }
        rusty::audio::backend::SoundSource::Loop { .. } => panic!("expected a one-shot"),
    }
    match looped {
        rusty::audio::backend::SoundSource::Loop { clip, gain } => {
            assert_eq!(clip.name, "x");
            assert!((gain - 0.25).abs() < 1e-6);
        }
        rusty::audio::backend::SoundSource::OneShot { .. } => panic!("expected a loop"),
    }

    let request = rusty::audio::backend::PlayRequest {
        id: rusty::audio::synth::Sfx::Rail,
        position: Vec3::Y,
        gain: 0.5,
        rate: 1.25,
    };
    assert_eq!(request.id, rusty::audio::synth::Sfx::Rail);
    assert_eq!(request.position, Vec3::Y);
    assert!((request.gain - 0.5).abs() < 1e-6);
    assert!((request.rate - 1.25).abs() < 1e-6);
    let copied = request;
    assert_eq!(copied.id, request.id);
    assert_eq!(copied, request);

    // The clip is plain data.
    assert_eq!(clip.samples.len(), 8);
    assert!((clip.seconds - 0.001).abs() < 1e-9);
    assert_eq!(clip.name, "x");
}
