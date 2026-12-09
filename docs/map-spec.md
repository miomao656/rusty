# Lane spec — `src/game/map.rs` (the arena)

You own **exactly one file**: `src/game/map.rs`. Do not touch any other file.
`src/game/mod.rs` already declares `pub mod map;`.

## What it is

One hand-authored Quake III-style deathmatch arena, built from the convex brushes
in `crate::world`. It must be playable: ramps and stairs connect every level,
there are cover blocks, a raised catwalk, a quad room, and spawn points that are
not all in each other's line of fire.

## Required public API (exact)

```rust
use crate::game::entities::ItemKind;
use crate::gfx::texture::TexId;
use crate::math::{Aabb, Vec3};
use crate::world::{Brush, box_brush, wedge, yaw_box};

/// One placed item.
pub struct ItemPlace {
    pub kind: ItemKind,
    pub pos: Vec3,
}

/// The whole map: geometry, spawns and item placements.
pub struct MapDef {
    pub name: &'static str,
    pub brushes: Vec<Brush>,
    /// (position of the feet, yaw in radians) per spawn point.
    pub spawns: Vec<(Vec3, f32)>,
    pub items: Vec<ItemPlace>,
    /// World-space bounds of everything solid.
    pub bounds: Aabb,
    /// Directional sun direction, normalised, pointing *from* the sun.
    pub sun_dir: Vec3,
    /// Fog colour and density the renderer should use.
    pub fog_color: [f32; 3],
    pub fog_density: f32,
}

/// Build the arena. Deterministic: the same brushes and ids every call.
pub fn arena() -> MapDef;

/// Convenience: the arena wrapped in a collision world.
pub fn arena_world() -> crate::world::World;
```

## Geometry rules

- World units are Quake ups. The playable area is roughly 3000 x 3000 ups.
- The floor is one big brush at z = 0 (top surface exactly z = 0), 64 thick.
- Outer walls are 256 tall and enclose the play space completely; a player must
  not be able to walk off the map.
- Use at least: 2 ramps (`wedge`), 1 stair case of 6 steps of 16 ups each,
  1 raised catwalk at z = 128 reachable by a ramp, 1 yaw-rotated platform,
  at least 8 cover blocks, and 1 enclosed quad room with a single entrance.
- Every surface a player can stand on must be reachable: no isolated islands,
  no gaps wider than 128 ups that cannot be jumped (a 270 ups jump clears about
  108 ups of horizontal gap at run speed, so keep gaps under 96 ups).
- Brush ids must be unique and start at 0.
- Materials: floors `TexId::ConcreteFloor`, walls `TexId::ConcreteWall`,
  catwalk and platforms `TexId::MetalPlate`, the quad room `TexId::HexPanel`,
  ramps `TexId::Rock`, cover blocks mixed between `TexId::Rust` and `TexId::Wood`.
- At least 6 spawn points, spread around the map, each with a yaw facing the
  middle. No two spawns within 200 ups of each other.
- At least 12 item placements: 3 health, 2 armour shards, 1 mega armor,
  1 quad, and ammo covering all five `AmmoId` types at least once.
  Items sit 24 ups above the floor they are on.
- `bounds` must contain every brush.
- `sun_dir` normalised, pointing from the sun towards the scene (so a sun in the
  +X+Z sky gives `sun_dir = Vec3::new(-0.5, -0.4, -0.75).normalized()`).
- `fog_color` a desaturated blue-grey, `fog_density` around 0.00035.

## Tests (all must pass; `cargo test --lib map`)

1. `arena()` is deterministic: two calls produce identical brush counts, ids and
   positions.
2. Every brush id is unique; every brush has at least 4 planes and 4 vertices.
3. `bounds` contains every brush's aabb.
4. At least 6 spawns, all inside `bounds`, all with z within 1 ups of a solid
   surface below them (use `arena_world().ground_below` with a 4 ups probe).
5. No two spawns are within 200 ups of each other.
6. At least 12 items, all with a solid surface within 40 ups below them.
7. The map is sealed: for a grid of points at z = 128 stepping 200 ups across the
   bounds, every point is either solid or has a solid brush within 400 ups above
   or below it — practically, assert that a ray cast straight up from 200 random
   points inside the bounds hits a brush within 400 ups (the ceiling or a wall).
8. `arena_world()` builds without panicking and `point_brush` finds the floor at
   the centre of the map.
9. Every material used is one of the ten `TexId` variants.

## Style

- `std` only plus the crate's own modules. No dependencies.
- Build the map from small helper functions (`floor()`, `wall()`, `cover()`,
  `staircase()`, `catwalk()`, `quad_room()`) so the layout is readable.
- Document every public item and every helper with a one-line comment saying what
  it is and where it sits.