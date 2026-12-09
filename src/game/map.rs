//! The arena: one hand-authored Quake III-style deathmatch map built from the
//! convex brushes in [`crate::world`]. The contract lives in `docs/map-spec.md`.
//!
//! Layout (world units, ups; the play area is roughly 3000 x 3000):
//! - A single concrete floor slab with its top surface at z = 0.
//! - Four 256-tall outer walls plus a ceiling slab, sealing the space.
//! - A MetalPlate catwalk at z = 128 along the north wall, reached by a Rock
//!   ramp rising towards +Y.
//! - A yaw-rotated MetalPlate platform in the south-east at z = 96, reached
//!   by a second Rock ramp rising towards +X.
//! - A six-step staircase (16-ups steps) in the south-west climbing to a
//!   ConcreteFloor platform whose top is at z = 96.
//! - A sealed HexPanel quad room in the north-east with a single 96-ups
//!   entrance gap in its west wall.
//! - Ten Rust/Wood cover blocks scattered through the open floor.

use crate::game::entities::ItemKind;
use crate::game::weapons::AmmoId;
use crate::gfx::texture::TexId;
use crate::math::{Aabb, Vec3};
use crate::world::{Brush, World, box_brush, wedge, yaw_box};

/// One placed item: what it grants and where it sits in the arena.
pub struct ItemPlace {
    /// The pickup kind (health, armour, ammo, quad).
    pub kind: ItemKind,
    /// World position of the item, 24 ups above the surface it stands on.
    pub pos: Vec3,
}

/// The whole map: geometry, spawns and item placements.
pub struct MapDef {
    /// Display name of the arena.
    pub name: &'static str,
    /// Every convex brush, in build order, ids 0..n unique.
    pub brushes: Vec<Brush>,
    /// (position of the feet, yaw in radians) per spawn point.
    pub spawns: Vec<(Vec3, f32)>,
    /// All item placements scattered over the arena.
    pub items: Vec<ItemPlace>,
    /// World-space bounds of everything solid.
    pub bounds: Aabb,
    /// Directional sun direction, normalised, pointing *from* the sun.
    pub sun_dir: Vec3,
    /// Fog colour and density the renderer should use.
    pub fog_color: [f32; 3],
    /// Fog density, around 0.00035 per the map spec.
    pub fog_density: f32,
}

/// Build the arena. Deterministic: the same brushes and ids every call.
pub fn arena() -> MapDef {
    let mut b = MapBuilder::default();
    b.floor();
    b.outer_walls();
    b.ceiling();
    b.catwalk();
    b.catwalk_ramp();
    b.rotated_platform();
    b.platform_ramp();
    b.stair_platform();
    b.staircase();
    b.quad_room();
    b.covers();

    let brushes = b.brushes;
    let mut bounds = Aabb::empty();
    for br in &brushes {
        bounds.merge(&br.aabb);
    }

    MapDef {
        name: "qu3-arena",
        brushes,
        spawns: spawns(),
        items: items(),
        bounds,
        sun_dir: Vec3::new(-0.5, -0.4, -0.75).normalized(),
        fog_color: [0.42, 0.46, 0.52],
        fog_density: 0.00011,
    }
}

/// Convenience: the arena wrapped in a collision world.
pub fn arena_world() -> World {
    World::new(arena().brushes)
}

/// The seven spawn points: six on the floor around the edges plus one on the
/// catwalk, each with a yaw facing the middle of the map.
fn spawns() -> Vec<(Vec3, f32)> {
    // (x, y, surface z) per spawn; feet sit half an ups above the surface.
    let spots = [
        (-1300.0, -1350.0, 0.0),
        (1300.0, -1300.0, 0.0),
        (1200.0, 500.0, 0.0),
        (-1200.0, 700.0, 0.0),
        (0.0, -1300.0, 0.0),
        (600.0, 1350.0, 0.0),
        (0.0, 1232.0, 128.0),
    ];
    spots
        .iter()
        .map(|&(x, y, z)| {
            let pos = Vec3::new(x, y, z + 0.5);
            let to_middle = Vec3::new(-x, -y, 0.0);
            let yaw = to_middle.to_angles().0;
            (pos, yaw)
        })
        .collect()
}

/// The thirteen item placements: 4 health, 2 armour shards, 1 mega armor,
/// 1 quad and one of each of the five ammo types.
fn items() -> Vec<ItemPlace> {
    let place = |kind: ItemKind, x: f32, y: f32, z: f32| ItemPlace {
        kind,
        pos: Vec3::new(x, y, z),
    };
    vec![
        // Health: three on the open floor, one on the catwalk.
        place(ItemKind::Health, -800.0, 0.0, 24.0),
        place(ItemKind::Health, 0.0, -800.0, 24.0),
        place(ItemKind::Health, 700.0, 800.0, 24.0),
        place(ItemKind::Health, -300.0, 1232.0, 152.0),
        // Armour shards: one near the stair platform, one south of mid-map.
        place(ItemKind::ArmorShard, -1050.0, -700.0, 24.0),
        place(ItemKind::ArmorShard, 250.0, -1000.0, 24.0),
        // Mega armor on top of the south-west stair platform (top z = 96).
        place(ItemKind::ArmorMega, -1056.0, -1056.0, 120.0),
        // Quad damage inside the sealed quad room.
        place(ItemKind::Quad, 1152.0, 1152.0, 24.0),
        // One of each ammo type, spread around the map.
        place(ItemKind::Ammo(AmmoId::Slugs), -1300.0, 0.0, 24.0),
        place(ItemKind::Ammo(AmmoId::Shells), 150.0, -1350.0, 24.0),
        place(ItemKind::Ammo(AmmoId::Grenades), -1300.0, 1200.0, 24.0),
        place(ItemKind::Ammo(AmmoId::Rockets), 960.0, -960.0, 120.0),
        place(ItemKind::Ammo(AmmoId::Cells), 300.0, 1232.0, 152.0),
    ]
}

/// Accumulates brushes with sequential ids starting at 0.
#[derive(Default)]
struct MapBuilder {
    /// Brushes in build order; ids are assigned as `next_id` before each push.
    brushes: Vec<Brush>,
    /// The next brush id to hand out.
    next_id: u32,
}

impl MapBuilder {
    /// Take the next id and push the finished brush.
    fn push(&mut self, brush: Brush) {
        debug_assert_eq!(brush.id, self.next_id);
        self.brushes.push(brush);
        self.next_id += 1;
    }

    /// The floor slab: top surface exactly z = 0, 64 thick, spanning the whole
    /// 3072 x 3072 ups play area under everything else.
    fn floor(&mut self) {
        let b = box_brush(
            Vec3::new(-1536.0, -1536.0, -64.0),
            Vec3::new(1536.0, 1536.0, 0.0),
            TexId::ConcreteFloor,
            self.next_id,
        );
        self.push(b);
    }

    /// One wall segment: a solid box between two corners with the given
    /// material, used for the outer walls and the quad room.
    fn wall(&mut self, min: Vec3, max: Vec3, material: TexId) {
        let b = box_brush(min, max, material, self.next_id);
        self.push(b);
    }

    /// The four outer walls, 256 tall and 64 thick, enclosing the play space
    /// so a player cannot walk off the map.
    fn outer_walls(&mut self) {
        self.wall(
            Vec3::new(-1536.0, -1536.0, 0.0),
            Vec3::new(1536.0, -1472.0, 256.0),
            TexId::ConcreteWall,
        ); // south
        self.wall(
            Vec3::new(-1536.0, 1472.0, 0.0),
            Vec3::new(1536.0, 1536.0, 256.0),
            TexId::ConcreteWall,
        ); // north
        self.wall(
            Vec3::new(-1536.0, -1472.0, 0.0),
            Vec3::new(-1472.0, 1472.0, 256.0),
            TexId::ConcreteWall,
        ); // west
        self.wall(
            Vec3::new(1472.0, -1472.0, 0.0),
            Vec3::new(1536.0, 1472.0, 256.0),
            TexId::ConcreteWall,
        ); // east
    }

    /// The ceiling slab at z = 256..288 capping the whole arena so every
    /// upward sightline and ray hits solid geometry. It does not cast shadows:
    /// a ceiling that shadowed would put the entire arena in shadow.
    fn ceiling(&mut self) {
        self.wall(
            Vec3::new(-1536.0, -1536.0, 256.0),
            Vec3::new(1536.0, 1536.0, 288.0),
            TexId::ConcreteWall,
        );
        if let Some(last) = self.brushes.last_mut() {
            last.no_shadow = true;
        }
    }

    /// The raised catwalk: a MetalPlate deck at z = 96..128 running along the
    /// north wall from x = -640 to x = 640.
    fn catwalk(&mut self) {
        self.wall(
            Vec3::new(-640.0, 1152.0, 96.0),
            Vec3::new(640.0, 1312.0, 128.0),
            TexId::MetalPlate,
        );
    }

    /// The ramp under the catwalk: a Rock wedge rising 128 ups over 256 ups
    /// towards +Y, its high edge meeting the catwalk's south face at y = 1152.
    fn catwalk_ramp(&mut self) {
        let w = wedge(
            Vec3::new(0.0, 1024.0, 64.0),
            Vec3::new(112.0, 128.0, 64.0),
            0.0,
            Vec3::Y,
            TexId::Rock,
            self.next_id,
        );
        self.push(w);
    }

    /// The yaw-rotated platform: a MetalPlate deck at z = 64..96 in the
    /// south-east, rotated 0.6 radians around Z about its own centre.
    fn rotated_platform(&mut self) {
        let center = Vec3::new(960.0, -960.0, 80.0);
        let yaw: f32 = 0.6;
        // `yaw_box` rotates about the world Z axis, so pre-rotate the centre
        // by -yaw to make the finished deck land on `center`.
        let (s, c) = (-yaw).sin_cos();
        let pre = Vec3::new(
            center.x * c - center.y * s,
            center.x * s + center.y * c,
            center.z,
        );
        let p = yaw_box(pre, Vec3::new(224.0, 224.0, 16.0), yaw, TexId::MetalPlate, self.next_id);
        self.push(p);
    }

    /// The ramp onto the rotated platform: a Rock wedge rising 96 ups over 256
    /// ups towards +X, its high edge meeting the platform's west corner.
    fn platform_ramp(&mut self) {
        let w = wedge(
            Vec3::new(521.0, -960.0, 48.0),
            Vec3::new(128.0, 96.0, 48.0),
            0.0,
            Vec3::X,
            TexId::Rock,
            self.next_id,
        );
        self.push(w);
    }

    /// The south-west stair platform: a ConcreteFloor block from the floor up
    /// to a top surface at z = 96, spanning x,y = -1216..-896.
    fn stair_platform(&mut self) {
        self.wall(
            Vec3::new(-1216.0, -1216.0, 0.0),
            Vec3::new(-896.0, -896.0, 96.0),
            TexId::ConcreteFloor,
        );
    }

    /// The staircase: six steps of 16 ups each, 32 ups deep, climbing from the
    /// floor at x = -704 up to the stair platform's z = 96 top at x = -896.
    fn staircase(&mut self) {
        for i in 0..6u32 {
            let top = 96.0 - 16.0 * i as f32;
            self.wall(
                Vec3::new(-896.0 + 32.0 * i as f32, -1152.0, 0.0),
                Vec3::new(-864.0 + 32.0 * i as f32, -960.0, top),
                TexId::ConcreteFloor,
            );
        }
    }

    /// The sealed quad room in the north-east: HexPanel walls 256 tall around
    /// x,y = 896..1408, a ceiling at z = 256..288, and a single 96-ups
    /// entrance gap (y = 1184..1280) in the west wall.
    fn quad_room(&mut self) {
        self.wall(
            Vec3::new(896.0, 896.0, 0.0),
            Vec3::new(1408.0, 928.0, 256.0),
            TexId::HexPanel,
        ); // south
        self.wall(
            Vec3::new(896.0, 1376.0, 0.0),
            Vec3::new(1408.0, 1408.0, 256.0),
            TexId::HexPanel,
        ); // north
        self.wall(
            Vec3::new(1376.0, 928.0, 0.0),
            Vec3::new(1408.0, 1376.0, 256.0),
            TexId::HexPanel,
        ); // east
        self.wall(
            Vec3::new(896.0, 928.0, 0.0),
            Vec3::new(928.0, 1184.0, 256.0),
            TexId::HexPanel,
        ); // west, south of the door
        self.wall(
            Vec3::new(896.0, 1280.0, 0.0),
            Vec3::new(928.0, 1376.0, 256.0),
            TexId::HexPanel,
        ); // west, north of the door
        self.wall(
            Vec3::new(896.0, 896.0, 256.0),
            Vec3::new(1408.0, 1408.0, 288.0),
            TexId::HexPanel,
        ); // ceiling
    }

    /// One cover block: a Rust or Wood box standing on the floor at the given
    /// centre with the given half extents and height.
    fn cover(&mut self, cx: f32, cy: f32, hx: f32, hy: f32, h: f32, material: TexId) {
        self.wall(
            Vec3::new(cx - hx, cy - hy, 0.0),
            Vec3::new(cx + hx, cy + hy, h),
            material,
        );
    }

    /// The ten cover blocks scattered through the open floor, alternating
    /// Rust and Wood so neither material dominates.
    fn covers(&mut self) {
        self.cover(-400.0, -400.0, 48.0, 48.0, 80.0, TexId::Rust);
        self.cover(300.0, -600.0, 48.0, 48.0, 96.0, TexId::Wood);
        self.cover(-700.0, 300.0, 48.0, 48.0, 80.0, TexId::Rust);
        self.cover(500.0, 400.0, 48.0, 48.0, 96.0, TexId::Wood);
        self.cover(-200.0, 800.0, 64.0, 48.0, 80.0, TexId::Rust);
        self.cover(800.0, -200.0, 48.0, 48.0, 96.0, TexId::Wood);
        self.cover(-1000.0, -300.0, 48.0, 64.0, 80.0, TexId::Rust);
        self.cover(200.0, 1000.0, 48.0, 48.0, 96.0, TexId::Wood);
        self.cover(-300.0, -1000.0, 64.0, 48.0, 80.0, TexId::Rust);
        self.cover(1100.0, 300.0, 48.0, 48.0, 96.0, TexId::Wood);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Ray;

    /// Player hull half extents, used for the ground probes.
    const HULL_HALF: Vec3 = Vec3::new(16.0, 16.0, 28.0);

    #[test]
    fn arena_is_deterministic() {
        let a = arena();
        let b = arena();
        assert_eq!(a.brushes.len(), b.brushes.len());
        assert_eq!(a.name, b.name);
        for (x, y) in a.brushes.iter().zip(&b.brushes) {
            assert_eq!(x.id, y.id);
            assert_eq!(x.material, y.material);
            assert_eq!(x.verts.len(), y.verts.len());
            for (vx, vy) in x.verts.iter().zip(&y.verts) {
                assert_eq!(vx, vy);
            }
        }
        assert_eq!(a.spawns.len(), b.spawns.len());
        assert_eq!(a.items.len(), b.items.len());
        assert_eq!(a.bounds, b.bounds);
    }

    #[test]
    fn brush_ids_unique_and_well_formed() {
        let m = arena();
        let mut ids: Vec<u32> = m.brushes.iter().map(|b| b.id).collect();
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), n, "brush ids are not unique");
        assert_eq!(ids.first(), Some(&0), "brush ids must start at 0");
        for b in &m.brushes {
            assert!(b.planes.len() >= 4, "brush {} has {} planes", b.id, b.planes.len());
            assert!(b.verts.len() >= 4, "brush {} has {} verts", b.id, b.verts.len());
        }
    }

    #[test]
    fn bounds_contain_every_brush() {
        let m = arena();
        for b in &m.brushes {
            for corner in [
                b.aabb.min,
                b.aabb.max,
                Vec3::new(b.aabb.min.x, b.aabb.min.y, b.aabb.max.z),
                Vec3::new(b.aabb.max.x, b.aabb.min.y, b.aabb.min.z),
            ] {
                assert!(
                    m.bounds.contains(corner),
                    "brush {} corner {:?} outside bounds {:?}",
                    b.id,
                    corner,
                    m.bounds
                );
            }
        }
    }

    #[test]
    fn spawns_are_on_ground_and_inside_bounds() {
        let m = arena();
        let w = arena_world();
        assert!(m.spawns.len() >= 6, "only {} spawns", m.spawns.len());
        for &(pos, _yaw) in &m.spawns {
            assert!(m.bounds.contains(pos), "spawn {:?} outside bounds", pos);
            let (d, normal, _) = w
                .ground_below(pos, HULL_HALF, 4.0)
                .unwrap_or_else(|| panic!("no ground under spawn {:?}", pos));
            assert!(d <= 1.0, "spawn {:?} floats {} ups above the ground", pos, d);
            assert!(normal.z > 0.9, "ground under spawn {:?} is not walkable: {:?}", pos, normal);
        }
    }

    #[test]
    fn spawns_are_spread_apart() {
        let m = arena();
        for i in 0..m.spawns.len() {
            for j in (i + 1)..m.spawns.len() {
                let d = m.spawns[i].0.dist(m.spawns[j].0);
                assert!(d >= 200.0, "spawns {} and {} are only {:.1} ups apart", i, j, d);
            }
        }
    }

    #[test]
    fn items_have_ground_below() {
        let m = arena();
        assert!(m.items.len() >= 12, "only {} items", m.items.len());
        let w = arena_world();
        for it in &m.items {
            let (d, _, _) = w
                .ground_below(it.pos, HULL_HALF, 40.0)
                .unwrap_or_else(|| panic!("no surface within 40 ups below item {:?}", it.pos));
            assert!(d <= 40.0, "item {:?} is {} ups above its surface", it.pos, d);
        }
    }

    #[test]
    fn map_is_sealed_upwards() {
        let m = arena();
        let w = arena_world();
        // Deterministic pseudo-random points: a small LCG, no dependencies.
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        let span_x = m.bounds.max.x - m.bounds.min.x;
        let span_y = m.bounds.max.y - m.bounds.min.y;
        for _ in 0..200 {
            let p = Vec3::new(
                m.bounds.min.x + 136.0 + next() * (span_x - 272.0),
                m.bounds.min.y + 136.0 + next() * (span_y - 272.0),
                128.0,
            );
            let hit = w
                .trace_ray(&Ray::new(p, Vec3::Z), 400.0)
                .unwrap_or_else(|| panic!("upward ray from {:?} hits nothing within 400 ups", p));
            assert!(hit.fraction <= 1.0, "ray from {:?} missed", p);
        }
    }

    #[test]
    fn arena_world_finds_the_floor() {
        let w = arena_world();
        let b = w
            .point_brush(Vec3::new(0.0, 0.0, -32.0))
            .expect("no brush at the centre of the map");
        assert_eq!(b.id, 0, "the floor must be brush id 0");
        assert_eq!(b.material, TexId::ConcreteFloor);
    }

    #[test]
    fn materials_are_known_texids() {
        let m = arena();
        for b in &m.brushes {
            assert!(
                TexId::ALL.contains(&b.material),
                "brush {} uses unknown material {:?}",
                b.id,
                b.material
            );
        }
    }
}