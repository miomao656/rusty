//! Integration coverage for the physics group: every public path in
//! `rusty::physics::{brush, rapier, backend}` that the in-crate unit tests and
//! the other coverage lanes leave alone.
//!
//! The tests use only the public API. They are grouped by the file they
//! exercise, one test per behaviour that file is contracted on: the brush
//! builders and the brush world's queries and sweeps, the rapier world's
//! handles and its ECS sync, and the `PhysicsBackend` seam driven through
//! `NullPhysics`.

use rusty::asset::texture::TexId;
use rusty::ecs::{Entity, RigidBody as RigidBodyComponent, Transform, World as EcsWorld};
use rusty::math::{Aabb, Plane, Ray, Vec3};
use rusty::physics::backend::{BodyHandle, BodyKind, NullPhysics, PhysicsBackend, Shape};
use rusty::physics::brush::{
    Brush, World, axis_penetration, box_brush, box_vs_brush, radius_hits, ray_brush,
    transform_brush, wedge, yaw_box,
};
use rusty::physics::rapier::RapierWorld;

const HALF: Vec3 = Vec3::new(16.0, 16.0, 28.0);

/// True when two bounds agree to within a rotation's floating point error.
fn assert_near(got: Aabb, want: Aabb) {
    assert!(
        (got.min - want.min).abs().max_component() < 1e-4
            && (got.max - want.max).abs().max_component() < 1e-4,
        "got {got:?}, want {want:?}"
    );
}

/// A floor whose top face is at z = 0, spanning +/-1000 in x and y.
fn floor(id: u32) -> Brush {
    box_brush(
        Vec3::new(-1000.0, -1000.0, -64.0),
        Vec3::new(1000.0, 1000.0, 0.0),
        TexId::ConcreteFloor,
        id,
    )
}

/// A world holding just [`floor`].
fn flat_world() -> World {
    World::new(vec![floor(0)])
}

// ---------------------------------------------------------------------------
// brush.rs: the builders.
// ---------------------------------------------------------------------------

#[test]
fn from_planes_rejects_an_empty_plane_set() {
    assert!(Brush::from_planes(Vec::new(), TexId::Rock, 4).is_none());
}

#[test]
fn from_planes_rejects_planes_that_never_meet_in_a_vertex() {
    // Three stacked half-spaces along -X: every triple of them is parallel, so
    // no triple intersects in a point and the hull comes out empty.
    let planes = vec![
        Plane::new(Vec3::X * -1.0, 0.0),
        Plane::new(Vec3::X, -5.0),
        Plane::new(Vec3::X, -10.0),
    ];
    assert!(Brush::from_planes(planes, TexId::Rock, 5).is_none());
}

#[test]
fn transform_brush_carries_material_flags_and_bounds() {
    // `wedge` and `yaw_box` both go through `transform_brush`; check the parts
    // they do not assert on: the carried material, uv scale and flags, and the
    // bounds recomputed from the rotated vertices.
    let mut src = box_brush(Vec3::ZERO, Vec3::ONE, TexId::Rust, 11);
    src.uv_scale = 3.5;
    src.clip_only = true;
    src.no_shadow = true;
    let moved = transform_brush(&src, |v| v, Vec3::new(10.0, 20.0, 30.0));
    assert_eq!(moved.material, TexId::Rust);
    assert_eq!(moved.uv_scale, 3.5);
    assert!(moved.clip_only && moved.no_shadow);
    assert_eq!(moved.id, 11);
    assert_eq!(
        moved.aabb,
        Aabb::new(Vec3::new(10.0, 20.0, 30.0), Vec3::new(11.0, 21.0, 31.0))
    );
    // A rotation that mirrors an axis mirrors the bounds with it.
    let flipped = transform_brush(&src, |v| Vec3::new(-v.x, v.y, v.z), Vec3::ZERO);
    assert_eq!(
        flipped.aabb,
        Aabb::new(Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 1.0))
    );
    assert!(flipped.contains(Vec3::new(-0.5, 0.5, 0.5)));
    assert!(!flipped.contains(Vec3::new(0.5, 0.5, 0.5)));
}

#[test]
fn yaw_box_and_wedge_place_their_solids_where_the_yaw_says() {
    // yaw_box rotates about the engine Z axis; a quarter turn swaps x and y.
    let box_a = yaw_box(
        Vec3::ZERO,
        Vec3::new(2.0, 4.0, 6.0),
        0.0,
        TexId::MetalPlate,
        1,
    );
    let box_b = yaw_box(
        Vec3::ZERO,
        Vec3::new(2.0, 4.0, 6.0),
        std::f32::consts::FRAC_PI_2,
        TexId::MetalPlate,
        1,
    );
    assert_near(
        box_a.aabb,
        Aabb::new(Vec3::new(-2.0, -4.0, -6.0), Vec3::new(2.0, 4.0, 6.0)),
    );
    assert_near(
        box_b.aabb,
        Aabb::new(Vec3::new(-4.0, -2.0, -6.0), Vec3::new(4.0, 2.0, 6.0)),
    );
    // A wedge yawed a quarter turn rises towards +Y instead of +X.
    let ramp = wedge(
        Vec3::ZERO,
        Vec3::new(8.0, 8.0, 8.0),
        std::f32::consts::FRAC_PI_2,
        Vec3::X,
        TexId::Rock,
        2,
    );
    assert!(ramp.contains(Vec3::new(0.0, 6.0, 2.0)), "{:?}", ramp.verts);
    assert!(!ramp.contains(Vec3::new(0.0, -6.0, 2.0)));
}

// ---------------------------------------------------------------------------
// brush.rs: point queries.
// ---------------------------------------------------------------------------

#[test]
fn point_brush_and_solid_at_report_what_is_at_a_point() {
    let mut world = flat_world();
    world.push(box_brush(
        Vec3::new(0.0, -100.0, 0.0),
        Vec3::new(32.0, 100.0, 64.0),
        TexId::ConcreteWall,
        1,
    ));

    // Inside the floor slab, and inside the wall standing on it.
    assert!(world.solid_at(Vec3::new(500.0, 500.0, -32.0)));
    assert_eq!(
        world.point_brush(Vec3::new(16.0, 0.0, 32.0)).map(|b| b.id),
        Some(1)
    );
    // Open air above the floor: the query still finds the floor's id, the
    // containment test is what rejects it.
    assert!(!world.solid_at(Vec3::new(500.0, 500.0, 400.0)));
    assert!(world.point_brush(Vec3::new(500.0, 500.0, 400.0)).is_none());

    // The grid outlives the brushes it indexes: once the brush list is emptied
    // the query still hands back ids, and every one of them misses.
    world.brushes.clear();
    assert!(world.point_brush(Vec3::new(16.0, 0.0, 32.0)).is_none());
    assert!(!world.solid_at(Vec3::new(16.0, 0.0, 32.0)));
}
// ---------------------------------------------------------------------------
// brush.rs: ray traces.
// ---------------------------------------------------------------------------

/// Two walls in the same grid cell, `near` at x 20..30 and `far` at x 80..90,
/// listed in the order `order` gives so the grid indexes them that way.
fn two_walls(order: [u32; 2]) -> World {
    let walls = [
        box_brush(
            Vec3::new(20.0, -50.0, 0.0),
            Vec3::new(30.0, 50.0, 100.0),
            TexId::ConcreteWall,
            1,
        ),
        box_brush(
            Vec3::new(80.0, -50.0, 0.0),
            Vec3::new(90.0, 50.0, 100.0),
            TexId::ConcreteWall,
            2,
        ),
    ];
    World::new(order.map(|id| walls[(id - 1) as usize].clone()).to_vec())
}

#[test]
fn trace_ray_keeps_the_nearest_of_several_brushes() {
    let ray = Ray::new(Vec3::new(-100.0, 0.0, 5.0), Vec3::X);
    // The far wall is indexed first, so the nearer hit arrives second and has
    // to displace it.
    let far_first = two_walls([2, 1]);
    let hit = far_first.trace_ray(&ray, 400.0).expect("a wall ahead");
    assert_eq!(hit.brush, 1, "the nearer wall should win: {hit:?}");
    assert!((hit.fraction - 120.0 / 400.0).abs() < 1e-4, "{hit:?}");
    assert!((hit.pos.x - 20.0).abs() < 1e-3, "{:?}", hit.pos);
    assert!(hit.normal.x < -0.9, "{:?}", hit.normal);

    // The near wall is indexed first, so the farther hit arrives second and is
    // compared against a hit that is already the best one.
    let near_first = two_walls([1, 2]);
    let hit = near_first.trace_ray(&ray, 400.0).expect("a wall ahead");
    assert_eq!(hit.brush, 1);
    assert!((hit.fraction - 120.0 / 400.0).abs() < 1e-4, "{hit:?}");
}

#[test]
fn trace_ray_discards_a_hit_beyond_max_t() {
    // A slab that straddles the cell boundary, so the query finds it even when
    // the ray's own bound stops in the next cell.
    let world = World::new(vec![box_brush(
        Vec3::new(-50.0, -50.0, 0.0),
        Vec3::new(300.0, 50.0, 100.0),
        TexId::ConcreteFloor,
        7,
    )]);
    let ray = Ray::new(Vec3::new(-100.0, 0.0, 5.0), Vec3::X);
    // The face is 50 units away; a 40 unit trace must not report it.
    assert!(world.trace_ray(&ray, 40.0).is_none());
    let hit = world
        .trace_ray(&ray, 200.0)
        .expect("the same face, in range");
    assert!((hit.pos.x - (-50.0)).abs() < 1e-3, "{:?}", hit.pos);
}

#[test]
fn trace_ray_gives_up_when_the_grid_names_a_missing_brush() {
    let mut world = flat_world();
    // The grid still indexes the floor, but the brush behind that id is gone.
    world.brushes.clear();
    let down = Ray::new(Vec3::ZERO, Vec3::Z * -1.0);
    assert!(world.trace_ray(&down, 500.0).is_none());
}

#[test]
fn line_of_sight_across_a_degenerate_span_is_clear() {
    let mut world = flat_world();
    world.push(box_brush(
        Vec3::new(-10.0, -100.0, 0.0),
        Vec3::new(10.0, 100.0, 200.0),
        TexId::ConcreteWall,
        1,
    ));
    // A zero length span, and one shorter than the epsilon the trace works at.
    assert!(world.line_of_sight(Vec3::new(5.0, 5.0, 5.0), Vec3::new(5.0, 5.0, 5.0)));
    assert!(world.line_of_sight(Vec3::ZERO, Vec3::X * 1e-4));
    // The same span through the wall is blocked, so the short-circuit is what
    // made the two calls above clear.
    assert!(!world.line_of_sight(Vec3::new(-100.0, 0.0, 50.0), Vec3::new(100.0, 0.0, 50.0)));
}

// ---------------------------------------------------------------------------
// brush.rs: the hull sweep.
// ---------------------------------------------------------------------------

#[test]
fn clip_move_with_no_delta_reports_where_the_hull_is_resting() {
    let world = flat_world();
    // Resting on the floor: the zero-delta path still answers the grounding
    // question, because a caller that has not moved yet still needs to know.
    let resting = world.clip_move(Vec3::new(0.0, 0.0, 28.0), HALF, Vec3::ZERO);
    assert_eq!(resting.pos, Vec3::new(0.0, 0.0, 28.0));
    assert_eq!(resting.normal, Vec3::ZERO);
    assert_eq!(resting.fraction, 1.0);
    assert_eq!(resting.brush, u32::MAX);
    assert!(resting.grounded);
    // The same call in mid air reports no ground.
    let flying = world.clip_move(Vec3::new(0.0, 0.0, 400.0), HALF, Vec3::ZERO);
    assert!(!flying.grounded);
    assert_eq!(flying.fraction, 1.0);
}

#[test]
fn clip_move_resolves_the_shallowest_of_two_overlapping_brushes() {
    // Two walls that share a grid cell and overlap the hull along X at the same
    // time, at different depths: the narrow one is pushed out of first.
    let world = World::new(vec![
        box_brush(
            Vec3::new(3.0, -100.0, -100.0),
            Vec3::new(10.0, 0.0, 100.0),
            TexId::ConcreteWall,
            1,
        ),
        box_brush(
            Vec3::new(0.0, 0.0, -100.0),
            Vec3::new(10.0, 100.0, 100.0),
            TexId::ConcreteWall,
            2,
        ),
    ]);
    let r = world.clip_move(Vec3::new(-8.0, 0.0, 0.0), HALF, Vec3::X * 8.0);
    assert!(
        r.normal.x < -0.9,
        "should be blocked from +X: {:?}",
        r.normal
    );
    assert_eq!(r.brush, 2, "the last wall it settled against: {r:?}");
    // Pushed back out of both: the hull's +X face is at or below x = 0.
    assert!(
        r.pos.x + HALF.x <= 1e-2,
        "hull front at {}",
        r.pos.x + HALF.x
    );
    assert!(r.pos.x < -13.0, "did not back out: {:?}", r.pos);
}

#[test]
fn clip_move_reports_no_contact_when_the_push_follows_the_motion() {
    // The hull centre is already past the wall's mid plane, so the shallowest
    // push is along the direction it was already moving: a contact that helps
    // rather than opposes, and therefore not reported.
    let world = World::new(vec![box_brush(
        Vec3::new(0.0, -100.0, -100.0),
        Vec3::new(10.0, 100.0, 100.0),
        TexId::ConcreteWall,
        1,
    )]);
    let r = world.clip_move(Vec3::new(8.0, 0.0, 0.0), HALF, Vec3::X * 8.0);
    assert_eq!(
        r.normal,
        Vec3::ZERO,
        "a following push is not a contact: {:?}",
        r.normal
    );
    assert_eq!(r.brush, u32::MAX);
    assert!(
        r.pos.x > 10.0,
        "should have been pushed out of the far side: {:?}",
        r.pos
    );
}

#[test]
fn clip_move_walks_past_a_grid_id_with_no_brush_behind_it() {
    let mut world = flat_world();
    // The floor is still indexed, but its brush is gone, so the sweep finds the
    // id, fails to resolve it, and falls straight through the floor.
    world.brushes.clear();
    let r = world.clip_move(Vec3::ZERO, HALF, Vec3::Z * -200.0);
    assert_eq!(r.brush, u32::MAX);
    assert!((r.pos.z + 200.0).abs() < 1e-3, "fell through: {:?}", r.pos);
    assert!(!r.grounded);
}

#[test]
fn step_slide_move_gives_up_when_it_cannot_even_stand_up() {
    let mut world = flat_world();
    // A ceiling whose underside is exactly at the hull's top face.
    world.push(box_brush(
        Vec3::new(-1000.0, -1000.0, 56.0),
        Vec3::new(1000.0, 1000.0, 200.0),
        TexId::ConcreteWall,
        1,
    ));
    let pos = Vec3::new(0.0, 0.0, 28.0);
    let delta = Vec3::X * 100.0;
    let direct = world.clip_move(pos, HALF, delta);
    let stepped = world.step_slide_move(pos, HALF, delta, 18.0);
    // Raising the hull by the step size moves it nowhere, so the plain move is
    // what comes back.
    assert_eq!(stepped.pos, direct.pos);
    assert_eq!(stepped.brush, direct.brush);
}

#[test]
fn step_slide_move_probes_the_ground_when_the_drop_lands_nothing() {
    // The floor stops at x = 0 and a block whose top is a 16-unit lip starts
    // there, so everything past x = 40 is a pit with nothing under it.
    let mut world = World::new(vec![box_brush(
        Vec3::new(-1000.0, -1000.0, -64.0),
        Vec3::new(0.0, 1000.0, 0.0),
        TexId::ConcreteFloor,
        0,
    )]);
    world.push(box_brush(
        Vec3::new(0.0, -100.0, -100.0),
        Vec3::new(40.0, 100.0, 16.0),
        TexId::ConcreteFloor,
        1,
    ));
    let r = world.step_slide_move(Vec3::new(-50.0, 0.0, 28.0), HALF, Vec3::X * 200.0, 18.0);
    // It stepped up onto the lip and carried on over the pit.
    assert!(r.pos.x > 100.0, "did not carry on: {:?}", r.pos);
    assert!(
        (r.pos.z - 28.0).abs() < 1e-2,
        "should have dropped back to floor height: {:?}",
        r.pos
    );
    // The drop found no contact at all, so grounding had to come from the
    // probe — and the probe finds nothing over the pit either.
    assert_eq!(r.brush, u32::MAX);
    assert!(!r.grounded);
}

// ---------------------------------------------------------------------------
// brush.rs: the grounding probe and the separating-axis test.
// ---------------------------------------------------------------------------

/// A brush whose bound sits at the origin while its solid is a hundred units
/// away on every axis: the broad phase reports contact, the narrow phase does
/// not. Only a hand-built brush can disagree with itself like that.
fn displaced_brush() -> Brush {
    // Offset on every axis by a different amount, so no edge axis of the solid
    // passes back through the origin either.
    let solid = box_brush(
        Vec3::new(100.0, 200.0, 300.0),
        Vec3::new(110.0, 210.0, 310.0),
        TexId::Rock,
        9,
    );
    Brush {
        aabb: Aabb::new(Vec3::ONE * -1.0, Vec3::ONE),
        ..solid
    }
}

#[test]
fn grounded_at_ignores_a_wall_beside_the_hull() {
    // A wall whose side runs past the hull: the shallowest axis is the wall's
    // face, so the push is sideways and the hull is not standing on anything.
    let world = World::new(vec![box_brush(
        Vec3::new(0.0, -500.0, 0.0),
        Vec3::new(200.0, 500.0, 100.0),
        TexId::ConcreteWall,
        1,
    )]);
    assert!(!world.grounded_at(Vec3::new(-10.0, 0.0, 50.0), HALF));
    // The same hull one unit further out is still not grounded, and one that is
    // over the floor is.
    assert!(!world.grounded_at(Vec3::new(-100.0, 0.0, 50.0), HALF));
    assert!(flat_world().grounded_at(Vec3::new(0.0, 0.0, 28.0), HALF));
}

#[test]
fn box_vs_brush_separates_on_the_axis_the_box_is_clear_of() {
    let b = floor(0);
    // A hull entirely above the floor: the Z axes all separate, so they drop
    // out of the candidate set and the shallowest overlapping axis wins.
    let (normal, depth) =
        box_vs_brush(Vec3::new(0.0, 0.0, 100.0), HALF, &b).expect("an overlap on X and Y");
    assert!((normal - Vec3::X).length() < 1e-4, "{normal:?}");
    assert!(2.0f32.mul_add(-HALF.x, depth).abs() < 1e-3, "depth {depth}");
    // A hull clear of a small brush on every axis, edge axes included, reports
    // no contact at all.
    let far = box_brush(
        Vec3::new(5000.0, 3000.0, 1000.0),
        Vec3::new(5010.0, 3010.0, 1010.0),
        TexId::Rock,
        3,
    );
    assert!(
        box_vs_brush(Vec3::ZERO, HALF, &far).is_none(),
        "{:?}",
        box_vs_brush(Vec3::ZERO, HALF, &far)
    );
}

#[test]
fn grounded_at_ignores_a_brush_whose_solid_does_not_reach_it() {
    let world = World::new(vec![displaced_brush()]);
    // The narrow phase finds no overlapping axis, so the hull is not grounded
    // even though the broad phase handed the brush over.
    assert!(box_vs_brush(Vec3::ZERO, HALF, &displaced_brush()).is_none());
    assert!(!world.grounded_at(Vec3::ZERO, HALF));
    assert!(!world.solid_at(Vec3::ZERO));
}

#[test]
fn ground_below_keeps_the_nearest_of_two_floors() {
    let deep = box_brush(
        Vec3::new(-1000.0, -1000.0, -200.0),
        Vec3::new(1000.0, 1000.0, -160.0),
        TexId::Rock,
        1,
    );
    let shallow = floor(0);
    let probe = Vec3::new(0.0, 0.0, 60.0);
    // The deep floor is indexed first, so the shallow one arrives second and
    // has to displace it.
    let deep_first = World::new(vec![deep.clone(), shallow.clone()]);
    let (d, n, id) = deep_first
        .ground_below(probe, HALF, 300.0)
        .expect("a floor below");
    assert_eq!(id, 0, "the nearer floor should win");
    assert!((d - 60.0).abs() < 1e-2, "d = {d}");
    assert!(n.z > 0.9, "{n:?}");
    // The shallow floor is indexed first, so the deep one is compared against a
    // hit that is already the best one and is discarded.
    let shallow_first = World::new(vec![shallow, deep]);
    let (d, _, id) = shallow_first
        .ground_below(probe, HALF, 300.0)
        .expect("a floor below");
    assert_eq!(id, 0);
    assert!((d - 60.0).abs() < 1e-2, "d = {d}");
    // A floor further away than the probe range is not reported at all.
    assert!(shallow_first.ground_below(probe, HALF, 10.0).is_none());
}

#[test]
fn ground_below_gives_up_when_the_grid_names_a_missing_brush() {
    let mut world = flat_world();
    world.brushes.clear();
    assert!(
        world
            .ground_below(Vec3::new(0.0, 0.0, 60.0), HALF, 300.0)
            .is_none()
    );
}

#[test]
fn radius_hits_skips_a_grid_id_with_no_brush_behind_it() {
    let mut world = flat_world();
    world.push(box_brush(
        Vec3::new(50.0, -50.0, 0.0),
        Vec3::new(80.0, 50.0, 100.0),
        TexId::ConcreteWall,
        1,
    ));
    assert_eq!(radius_hits(&world, Vec3::ZERO, 100.0).len(), 2);
    world.brushes.clear();
    assert_eq!(
        radius_hits(&world, Vec3::ZERO, 100.0),
        [] as [(u32, f32, rusty::Vec3); 0]
    );
}

#[test]
fn push_indexes_a_repeated_id_only_once() {
    let mut world = flat_world();
    let wall = box_brush(
        Vec3::new(0.0, -100.0, 0.0),
        Vec3::new(32.0, 100.0, 64.0),
        TexId::ConcreteWall,
        1,
    );
    world.push(wall.clone());
    // Pushing the same id again leaves the brush list longer but the grid
    // unchanged: the cell already names it.
    world.push(wall);
    assert_eq!(world.brushes.len(), 3);
    let cells = world.query(&Aabb::from_center_extents(
        Vec3::new(16.0, 0.0, 32.0),
        Vec3::ONE * 20.0,
    ));
    assert_eq!(cells.iter().filter(|&&id| id == 1).count(), 1, "{cells:?}");
    assert_eq!(world.brush(1).map(|b| b.id), Some(1));
}

// ---------------------------------------------------------------------------
// brush.rs: the raw ray/brush intersection.
// ---------------------------------------------------------------------------

#[test]
fn ray_brush_reports_the_entry_face_of_a_ray_that_leaves_through_two() {
    // A unit cube centred on the origin, and a diagonal ray that enters at the
    // shared -X/-Y edge and leaves at the shared +X/+Y edge: the second exit
    // face is not nearer than the first, so it does not replace it.
    let cube = box_brush(Vec3::ONE * -1.0, Vec3::ONE, TexId::MetalPlate, 1);
    let ray = Ray::new(Vec3::new(-2.0, -2.0, 0.0), Vec3::new(1.0, 1.0, 0.0));
    let (t, normal) = ray_brush(&ray, &cube).expect("the cube is in the way");
    // The ray direction is normalised, so a unit of t is one unit of distance:
    // the entry is one unit along X and one along Y, which is sqrt(2) away.
    assert!((t - std::f32::consts::SQRT_2).abs() < 1e-5, "t = {t}");
    assert!((normal + Vec3::X).length() < 1e-5, "normal {normal:?}");
    // A ray that starts inside the solid has no entry face left to report: it
    // comes back at the start distance with no normal, rather than at t = 0.
    let inside = Ray::new(Vec3::ZERO, Vec3::X);
    let (t, normal) = ray_brush(&inside, &cube).expect("an origin inside the solid");
    assert!((t - 1e-4).abs() < 1e-6, "t = {t}");
    assert_eq!(normal, Vec3::ZERO);
}

#[test]
fn axis_penetration_measures_one_axis_and_needs_all_three() {
    let wall = box_brush(
        Vec3::new(0.0, -100.0, -100.0),
        Vec3::new(10.0, 100.0, 100.0),
        TexId::ConcreteWall,
        1,
    );
    // A hull straddling the wall's mid plane: every axis overlaps, and the push
    // along X is out of the near face.
    let (sign, depth) =
        axis_penetration(Vec3::new(4.0, 0.0, 0.0), HALF, 0, &wall).expect("in contact");
    assert!(sign < 0.0, "sign {sign}");
    // The hull straddles the whole wall, so the overlap is the wall's thickness.
    assert!((depth - 10.0).abs() < 1e-3, "depth {depth}");
    // The same hull past the mid plane is pushed out of the far face instead.
    let (sign, _) =
        axis_penetration(Vec3::new(16.0, 0.0, 0.0), HALF, 0, &wall).expect("in contact");
    assert!(sign > 0.0, "sign {sign}");
    // A hull clear of the wall on Z has no contact at all, however deep it is
    // along X: a contact needs all three axes to overlap.
    assert!(axis_penetration(Vec3::new(4.0, 0.0, 400.0), HALF, 0, &wall).is_none());
}

#[test]
fn clip_move_treats_a_delta_at_the_epsilon_boundary_as_a_full_move() {
    // A delta whose length is exactly the epsilon the early return tests
    // against is not "no move": it is swept, and the fraction it reports is the
    // fallback rather than a division by the travel.
    let world = flat_world();
    let delta = Vec3::X * 1e-6;
    let d = delta.length();
    assert!(
        d == 1e-6 || d.is_nan(),
        "the body neither approached nor passed the floor"
    );
    let r = world.clip_move(Vec3::new(0.0, 0.0, 28.0), HALF, delta);
    assert_eq!(r.fraction, 1.0);
    assert!((r.pos.x - 1e-6).abs() < 1e-9, "{:?}", r.pos);
    assert_eq!(r.brush, u32::MAX);
}

#[test]
fn ground_below_ignores_geometry_the_downward_ray_misses() {
    let mut world = flat_world();
    // A ceiling over the probe: the broad phase hands it over because the grid
    // is two dimensional, and the downward ray never reaches it.
    world.push(box_brush(
        Vec3::new(-1000.0, -1000.0, 300.0),
        Vec3::new(1000.0, 1000.0, 400.0),
        TexId::ConcreteWall,
        1,
    ));
    let (d, n, id) = world
        .ground_below(Vec3::new(0.0, 0.0, 60.0), HALF, 300.0)
        .expect("the floor");
    assert_eq!(id, 0);
    assert!((d - 60.0).abs() < 1e-2, "d = {d}");
    assert!(n.z > 0.9, "{n:?}");
}

// ---------------------------------------------------------------------------
// rapier.rs: constructors, handles and the ECS sync.
// ---------------------------------------------------------------------------

/// A brush whose only plane carries no vertices, so triangulating it yields no
/// triangle at all.
fn triangle_less_brush() -> Brush {
    Brush {
        planes: vec![Plane::new(Vec3::X, 0.0)],
        verts: vec![Vec3::new(10.0, 0.0, 0.0)],
        aabb: Aabb::new(Vec3::new(10.0, -1.0, -1.0), Vec3::new(10.0, 1.0, 1.0)),
        material: TexId::Rock,
        uv_scale: 0.0,
        id: 1,
        clip_only: false,
        no_shadow: false,
    }
}

/// A slab from z = 0 to z = 8 whose plane list opens with a plane that has no
/// normal at all.
fn slab_with_a_normalless_plane() -> Brush {
    let min = Vec3::new(-4.0, -4.0, 0.0);
    let max = Vec3::new(4.0, 4.0, 8.0);
    Brush {
        planes: vec![
            Plane::new(Vec3::ZERO, 0.0),
            Plane::new(Vec3::X * -1.0, -min.x),
            Plane::new(Vec3::X, -max.x),
            Plane::new(Vec3::Y * -1.0, -min.y),
            Plane::new(Vec3::Y, -max.y),
            Plane::new(Vec3::Z * -1.0, -min.z),
            Plane::new(Vec3::Z, -max.z),
        ],
        verts: box_brush(min, max, TexId::Rock, 2).verts,
        aabb: Aabb::new(min, max),
        material: TexId::Rock,
        uv_scale: 0.0,
        id: 2,
        clip_only: false,
        no_shadow: false,
    }
}

/// An ECS entity carrying the two components the rapier sync queries.
fn body_entity(ecs: &mut EcsWorld, pos: Vec3, mass: f32, kinematic: bool) -> Entity {
    let entity = ecs.spawn("body");
    ecs.insert(
        entity,
        Transform {
            position: pos,
            rotation: [1.0, 0.0, 0.0, 0.0],
            scale: Vec3::ONE,
        },
    );
    ecs.insert(
        entity,
        RigidBodyComponent {
            mass,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 1.0,
            kinematic,
        },
    );
    entity
}

#[test]
fn add_brush_falls_back_to_an_empty_ball_for_a_brush_with_no_triangles() {
    let mut world = RapierWorld::new();
    let handle = world.add_brush(&triangle_less_brush());
    // The handle is live and holds a collider, but the empty ball it falls back
    // to sits at the origin and blocks nothing off to one side.
    assert_eq!(world.collider_count(), 1);
    assert!(
        world
            .ray_cast(Vec3::new(-50.0, 20.0, 0.0), Vec3::X, 100.0)
            .is_none()
    );
    world.remove(handle);
    assert!(world.is_empty());
}

#[test]
fn brush_trimesh_skips_a_plane_that_has_no_normal() {
    let mut world = RapierWorld::new();
    world.add_brush(&slab_with_a_normalless_plane());
    // The normalless plane contributes nothing; the six real faces still do.
    assert_eq!(world.collider_count(), 1);
    let (dist, point, normal) = world
        .ray_cast(Vec3::new(0.0, 0.0, 20.0), Vec3::Z * -1.0, 100.0)
        .expect("the slab top");
    assert!((dist - 12.0).abs() < 1e-2, "dist {dist}");
    assert!((point.z - 8.0).abs() < 1e-2, "point {point:?}");
    assert!(normal.z > 0.9, "normal {normal:?}");
}

#[test]
fn set_kinematic_switches_a_body_both_ways_and_ignores_handles_without_one() {
    let mut world = RapierWorld::new();
    let body = world.add_body(Vec3::new(0.0, 0.0, 50.0), Vec3::ONE, 2.0);
    let slab = world.add_box(Vec3::ZERO, Vec3::ONE, 0.0);
    let mut ecs = EcsWorld::new();

    world.set_kinematic(body, true);
    for _ in 0..60 {
        world.step(1.0 / 60.0, &mut ecs);
    }
    assert!(
        (world.position(body).unwrap().z - 50.0).abs() < 1e-3,
        "a kinematic body fell: {:?}",
        world.position(body)
    );

    // Back to dynamic, and woken so it starts falling at once.
    world.set_kinematic(body, false);
    world.step(1.0 / 60.0, &mut ecs);
    assert!(
        world.velocity(body).unwrap().z < 0.0,
        "{:?}",
        world.velocity(body)
    );

    // A collider-only handle and an out-of-range handle are both no-ops.
    world.set_kinematic(slab, true);
    world.set_kinematic(slab, false);
    world.set_kinematic(usize::MAX, true);
    assert!(world.position(slab).is_none());
    assert_eq!(world.body_count(), 1);
}

#[test]
fn readers_report_none_for_a_handle_that_holds_no_body() {
    let mut world = RapierWorld::new();
    let slab = world.add_box(Vec3::new(1.0, 2.0, 3.0), Vec3::ONE, 0.0);
    assert!(world.position(slab).is_none());
    assert!(world.velocity(slab).is_none());
    assert!(world.rotation(slab).is_none());
    // Writing a transform to a collider-only handle is a no-op too.
    world.set_transform(slab, Vec3::new(9.0, 9.0, 9.0), [1.0, 0.0, 0.0, 0.0]);
    world.set_transform(usize::MAX, Vec3::new(9.0, 9.0, 9.0), [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(world.collider_count(), 1);
    assert!(world.position(usize::MAX).is_none());
    assert!(world.velocity(usize::MAX).is_none());
    assert!(world.rotation(usize::MAX).is_none());
    assert!(!world.grounded(slab), "a static collider is never grounded");
    assert!(!world.grounded(usize::MAX));
}

#[test]
fn apply_force_pushes_a_body_and_a_point_offset_spins_it() {
    let mut world = RapierWorld::new();
    world.set_gravity(Vec3::ZERO);
    let pushed = world.add_sphere(Vec3::ZERO, 1.0, 2.0);
    world.apply_force(pushed, Vec3::X * 8.0, Vec3::ZERO);
    let mut ecs = EcsWorld::new();
    world.step(1.0 / 60.0, &mut ecs);
    let v = world.velocity(pushed).unwrap();
    // A force of 8 on a mass of 2 for one step of 1/60 s.
    assert!((v.x - 8.0 / 2.0 / 60.0).abs() < 1e-3, "velocity {v:?}");
    assert!(v.y.abs() < 1e-4 && v.z.abs() < 1e-4, "velocity {v:?}");

    // The same force applied a metre off the centre of mass also spins it.
    let spun = world.add_sphere(Vec3::ZERO, 1.0, 2.0);
    world.apply_force(spun, Vec3::Z * 4.0, Vec3::X * 2.0);
    world.step(1.0 / 60.0, &mut ecs);
    assert!(
        world.velocity(spun).unwrap().z > 0.0,
        "{:?}",
        world.velocity(spun)
    );
    let rot = world.rotation(spun).unwrap();
    assert!(
        (rot[0] - 1.0).abs() > 1e-4 || rot[3].abs() > 1e-4,
        "the body did not spin: {rot:?}"
    );
}

#[test]
fn apply_impulse_and_force_ignore_a_handle_with_no_body() {
    let mut world = RapierWorld::new();
    let slab = world.add_box(Vec3::ZERO, Vec3::ONE, 0.0);
    world.apply_impulse(slab, Vec3::X * 10.0);
    world.apply_force(slab, Vec3::X * 10.0, Vec3::ZERO);
    world.apply_impulse(usize::MAX, Vec3::X * 10.0);
    world.apply_force(usize::MAX, Vec3::X * 10.0, Vec3::ZERO);
    // Nothing moved and nothing was dropped.
    assert_eq!(world.collider_count(), 1);
    assert_eq!(world.body_count(), 0);
}

#[test]
fn remove_drops_a_body_unbinds_its_entity_and_survives_a_second_call() {
    let mut world = RapierWorld::new();
    let body = world.add_body(Vec3::new(0.0, 0.0, 50.0), Vec3::ONE, 2.0);
    let mut ecs = EcsWorld::new();
    let entity = body_entity(&mut ecs, Vec3::new(0.0, 0.0, 50.0), 2.0, false);
    world.bind(entity, body);

    world.remove(body);
    assert_eq!(world.body_count(), 0);
    assert_eq!(world.collider_count(), 0);
    assert!(world.position(body).is_none());
    // An unknown handle is a no-op.
    world.remove(usize::MAX);

    // The binding went with the body, so a step leaves the Transform alone.
    world.step(1.0 / 60.0, &mut ecs);
    let transform = *ecs
        .get::<Transform>(entity)
        .expect("the Transform survived");
    assert_eq!(transform.position, Vec3::new(0.0, 0.0, 50.0));

    // Removing the same handle again finds an empty entry and does nothing.
    world.remove(body);
    assert!(world.is_empty());
}

#[test]
fn step_ignores_a_delta_that_is_not_positive() {
    let mut world = RapierWorld::new();
    let body = world.add_body(Vec3::new(0.0, 0.0, 50.0), Vec3::ONE, 1.0);
    let mut ecs = EcsWorld::new();
    world.step(0.0, &mut ecs);
    world.step(-1.0 / 60.0, &mut ecs);
    assert_eq!(world.position(body).unwrap(), Vec3::new(0.0, 0.0, 50.0));
    assert_eq!(world.velocity(body).unwrap(), Vec3::ZERO);
}

#[test]
fn shape_cast_rejects_a_cast_with_no_length_or_no_direction() {
    let mut world = RapierWorld::new();
    world.add_box(Vec3::new(10.0, 0.0, 0.0), Vec3::new(1.0, 10.0, 10.0), 0.0);
    let shape = rapier3d::prelude::ColliderBuilder::ball(1.0).build();
    // A wall straight ahead, but neither of these two casts asks for it.
    assert!(
        world
            .shape_cast(&shape, Vec3::ZERO, Vec3::X * 100.0, 0.0)
            .is_none()
    );
    assert!(
        world
            .shape_cast(&shape, Vec3::ZERO, Vec3::X * 100.0, -5.0)
            .is_none()
    );
    assert!(
        world
            .shape_cast(&shape, Vec3::ZERO, Vec3::ZERO, 100.0)
            .is_none()
    );
    assert!(
        world
            .shape_cast(&shape, Vec3::ZERO, Vec3::X * 100.0, 100.0)
            .is_some()
    );
}

#[test]
fn move_character_rejects_handles_and_deltas_that_cannot_move() {
    let mut world = RapierWorld::new();
    let slab = world.add_box(Vec3::ZERO, Vec3::ONE, 0.0);
    // A collider-only handle has no body to move.
    assert_eq!(
        world.move_character(slab, Vec3::X * 100.0, 1.0 / 60.0, 18.0, true),
        Vec3::ZERO
    );
    // An out-of-range handle has no entry at all.
    assert_eq!(
        world.move_character(usize::MAX, Vec3::X * 100.0, 1.0 / 60.0, 18.0, true),
        Vec3::ZERO
    );
    let capsule = world.add_capsule(Vec3::new(0.0, 0.0, 28.0), 18.0, 10.0, 1.0);
    // A zero or negative delta time moves nothing.
    assert_eq!(
        world.move_character(capsule, Vec3::X * 100.0, 0.0, 18.0, true),
        Vec3::ZERO
    );
    assert_eq!(
        world.move_character(capsule, Vec3::X * 100.0, -1.0 / 60.0, 18.0, true),
        Vec3::ZERO
    );
    assert_eq!(world.position(capsule).unwrap(), Vec3::new(0.0, 0.0, 28.0));
}

/// A staircase of thin slabs climbing south: each slab's top face sits 8 ups
/// above the one before, one slab every 16 ups in -Y, slabs 4 ups thick.
/// Thin sloped geometry is where the character controller used to stall: the
/// capsule's bottom cap comes to rest exactly one controller-offset away from
/// a slab's top edge, every cast then reports a time-of-impact-0 hit with an
/// edge normal tilted ~55 degrees off vertical, the autostep slope check
/// rejects that contact as "too steep" under the 45-degree default climb
/// limit, and the slope handler zeroes the frame's motion — the capsule stops
/// dead partway up. See the CHANGELOG entry for the fix.
fn thin_south_staircase(world: &mut RapierWorld, steps: usize) {
    for i in 0..steps {
        let top = (i as f32 + 1.0) * 8.0;
        world.add_box(
            Vec3::new(0.0, -((i as f32 + 0.5) * 16.0), top - 2.0),
            Vec3::new(100.0, 8.0, 2.0),
            0.0,
        );
    }
}

#[test]
fn character_keeps_climbing_a_thin_slab_staircase() {
    let mut world = RapierWorld::new();
    world.add_box(
        Vec3::new(0.0, 0.0, -50.0),
        Vec3::new(2000.0, 2000.0, 50.0),
        0.0,
    );
    // Long enough that four seconds of running stay on the staircase: the raw
    // move_character API takes the vertical motion from the caller's feedback
    // (the PlayerController keeps it), so a capsule that runs off the crest
    // drifts down instead of falling.
    thin_south_staircase(&mut world, 100);
    // The player hull and the movement API `PlayerController` drives it with.
    let capsule = world.add_capsule(Vec3::new(0.0, 40.0, 28.0), 12.0, 16.0, 1.0);
    world.set_kinematic(capsule, true);
    for _ in 0..240 {
        world.move_character(capsule, Vec3::new(0.0, -320.0, 0.0), 1.0 / 60.0, 18.0, true);
    }
    let pos = world.position(capsule).unwrap();
    // Pre-fix the capsule halts around y = +14, one controller-offset from the
    // foot of the staircase; past that point it must keep climbing (a dozen
    // slabs up and still rising in four seconds of running).
    assert!(
        pos.y < -200.0,
        "the character stalled on the thin slabs at {:?}",
        pos
    );
    assert!(pos.x.abs() < 50.0, "wandered off the staircase: {:?}", pos);
    assert!(pos.z > 100.0, "never got up the slope: {:?}", pos);
}

#[test]
fn step_skips_entities_that_are_not_bound_and_bindings_without_a_body() {
    let mut world = RapierWorld::new();
    let body = world.add_body(Vec3::new(0.0, 0.0, 50.0), Vec3::ONE, 1.0);
    let slab = world.add_box(Vec3::ZERO, Vec3::ONE, 0.0);
    let mut ecs = EcsWorld::new();
    // An entity with both components that nothing bound: the sync walks past it.
    let unbound = body_entity(&mut ecs, Vec3::new(7.0, 8.0, 9.0), 3.0, false);
    // An entity bound to a collider-only handle: the sync walks past that too.
    let static_binding = body_entity(&mut ecs, Vec3::ZERO, 1.0, true);
    world.bind(static_binding, slab);
    world.bind(unbound, usize::MAX);
    let bound = body_entity(&mut ecs, Vec3::new(0.0, 0.0, 50.0), 1.0, false);
    world.bind(bound, body);

    world.step(1.0 / 60.0, &mut ecs);

    // The unbound entity was never driven, so its Transform is untouched.
    let untouched = *ecs
        .get::<Transform>(unbound)
        .expect("the Transform survived");
    assert_eq!(untouched.position, Vec3::new(7.0, 8.0, 9.0));
    // The static binding drives nothing, and the slab is still where it was.
    assert_eq!(world.collider_count(), 2);
    assert!(
        world.position(body).unwrap().z < 50.0,
        "the bound body should have fallen"
    );
}

#[test]
fn step_hands_the_ecs_mass_to_the_rapier_body() {
    let mut world = RapierWorld::new();
    world.set_gravity(Vec3::ZERO);
    // Built with a mass of 1, then driven by an entity that asks for 8.
    let body = world.add_body(Vec3::ZERO, Vec3::ONE, 1.0);
    let mut ecs = EcsWorld::new();
    let entity = body_entity(&mut ecs, Vec3::ZERO, 8.0, false);
    world.bind(entity, body);
    world.step(1.0 / 60.0, &mut ecs);

    // An impulse of 8 on the new mass of 8 is a velocity change of 1.
    world.apply_impulse(body, Vec3::X * 8.0);
    let v = world.velocity(body).unwrap();
    assert!((v.x - 1.0).abs() < 1e-3, "velocity {v:?}");
}

// ---------------------------------------------------------------------------
// backend.rs: the seam, driven through `dyn PhysicsBackend`.
// ---------------------------------------------------------------------------

#[test]
fn the_backend_seam_drives_a_null_world_end_to_end() {
    let mut backend: Box<dyn PhysicsBackend> = Box::new(NullPhysics::new());
    assert_eq!(backend.name(), "null");
    assert!(backend.is_empty());
    assert_eq!(backend.gravity(), Vec3::new(0.0, 0.0, -800.0));
    backend.set_gravity(Vec3::Z * -981.0);
    assert_eq!(backend.gravity(), Vec3::Z * -981.0);

    let ground = backend.add_static(
        Shape::Box {
            half: Vec3::new(500.0, 500.0, 5.0),
        },
        Vec3::new(0.0, 0.0, -5.0),
        [0.0, 0.0, 0.0, 1.0],
    );
    let crate_body = backend.add_body(
        Shape::Sphere { radius: 1.0 },
        Vec3::new(0.0, 0.0, 40.0),
        2.0,
        BodyKind::Dynamic,
    );
    let walker = backend.add_body(
        Shape::Capsule {
            half_height: 18.0,
            radius: 10.0,
        },
        Vec3::ZERO,
        1.0,
        BodyKind::Kinematic,
    );
    let mesh = backend.add_static(
        Shape::Trimesh {
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            indices: vec![0, 1, 2],
        },
        Vec3::ZERO,
        [1.0, 0.0, 0.0, 0.0],
    );
    assert_eq!(backend.body_count(), 4);
    assert_eq!(backend.collider_count(), 4);
    assert!(!backend.is_empty());
    for handle in [ground, crate_body, walker, mesh] {
        assert!(backend.contains(handle));
    }

    // The null backend never integrates, so a step changes nothing.
    let mut ecs = EcsWorld::new();
    backend.step(1.0 / 60.0, &mut ecs);
    assert_eq!(
        backend.position(crate_body),
        Some(Vec3::new(0.0, 0.0, 40.0))
    );
    assert_eq!(backend.velocity(crate_body), Some(Vec3::ZERO));
    assert_eq!(backend.rotation(crate_body), Some([0.0, 0.0, 0.0, 1.0]));

    backend.set_transform(crate_body, Vec3::X * 10.0, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(backend.position(crate_body), Some(Vec3::X * 10.0));
    backend.set_kind(crate_body, BodyKind::Kinematic);
    backend.apply_impulse(crate_body, Vec3::X);
    backend.apply_force(crate_body, Vec3::X, Vec3::ZERO);
    assert!(backend.ray_cast(Vec3::ZERO, Vec3::X, 10.0).is_none());
    assert!(
        backend
            .shape_cast(&Shape::Sphere { radius: 1.0 }, Vec3::ZERO, Vec3::X, 10.0)
            .is_none()
    );
    assert!(!backend.grounded(walker));

    // The null controller is pure kinematics: it integrates the velocity itself
    // and hands the requested velocity straight back.
    let moved = backend.move_character(walker, Vec3::X * 100.0, 0.5, 18.0, true);
    assert_eq!(moved, Vec3::X * 100.0);
    assert_eq!(backend.position(walker), Some(Vec3::X * 50.0));
    // A handle that is not there moves nothing, and still answers with the
    // velocity that was asked for.
    assert_eq!(
        backend.move_character(BodyHandle(99), Vec3::Y * 7.0, 1.0, 18.0, true),
        Vec3::Y * 7.0
    );
    backend.set_kind(BodyHandle(99), BodyKind::Static);
    backend.set_transform(BodyHandle(99), Vec3::ONE, [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(backend.position(BodyHandle(99)), None);

    backend.remove(walker);
    backend.remove(BodyHandle(99));
    assert!(!backend.contains(walker));
    assert_eq!(backend.body_count(), 3);
    // Shapes and kinds stay comparable across the seam.
    assert_eq!(
        Shape::Box { half: Vec3::ONE },
        Shape::Box { half: Vec3::ONE }
    );
    assert_ne!(Shape::Sphere { radius: 1.0 }, Shape::Sphere { radius: 2.0 });
    assert_ne!(BodyKind::Dynamic, BodyKind::Kinematic);
    assert_eq!(BodyHandle(3), BodyHandle(3));
}
