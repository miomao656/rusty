//! Every tunable number in the game, in one place.
//!
//! Values follow Quake III Arena where the original is known, and are marked
//! `tuned` where they are a deliberate choice for this engine.

use crate::game::weapons::AmmoId;

/// Quake units per second the player runs at on the ground.
pub const MAX_SPEED: f32 = 320.0;
/// Acceleration along the wish direction while grounded.
pub const ACCEL: f32 = 10.0;
/// Acceleration along the wish direction while airborne (air strafing).
pub const AIR_ACCEL: f32 = 10.0;
/// Ground friction coefficient.
pub const FRICTION: f32 = 6.0;
/// Speed below which friction behaves as if the player were still moving.
pub const STOP_SPEED: f32 = 100.0;
/// Jump impulse in units per second.
pub const JUMP_VELOCITY: f32 = 270.0;
/// Gravity in units per second squared.
pub const GRAVITY: f32 = 800.0;
/// Height the player can step over without jumping.
pub const STEP_SIZE: f32 = 18.0;
/// Player hull half extents: 32 x 32 x 56 ups.
pub const HULL_HALF_XY: f32 = 16.0;
pub const HULL_HEIGHT: f32 = 56.0;
/// Eye height above the feet.
pub const EYE_HEIGHT: f32 = 48.0;
/// Crouched hull height and eye height.
pub const CROUCH_HEIGHT: f32 = 32.0;
pub const CROUCH_EYE_HEIGHT: f32 = 24.0;
/// Crouch transition time in seconds.
pub const CROUCH_TIME: f32 = 0.16;
/// Maximum pitch, radians.
pub const MAX_PITCH: f32 = 89.0 * std::f32::consts::PI / 180.0;
/// Mouse sensitivity scaling: radians per count.
pub const MOUSE_SCALE: f32 = 0.022;
/// Air control: the fraction of wish speed kept when changing direction in air.
pub const AIR_WISH_LIMIT: f32 = 30.0;

/// Health the player starts with and the maximum it can hold.
pub const START_HEALTH: i32 = 100;
pub const MAX_HEALTH: i32 = 250;
/// Armour starts at zero; the two pickup types grant 50 and 100.
pub const MAX_ARMOR: i32 = 200;
/// Fraction of incoming damage armour absorbs (Q3A absorbs two thirds).
pub const ARMOR_ABSORB: f32 = 2.0 / 3.0;
/// Quad damage multiplier.
pub const QUAD_SCALE: f32 = 3.0;
/// Quad damage duration in seconds.
pub const QUAD_TIME: f32 = 30.0;
/// Damage the player takes per unit of fall speed.
pub const FALL_DAMAGE_SCALE: f32 = 1.0 / 1000.0;
/// Fall speed above which damage starts, units per second.
pub const FALL_DAMAGE_MIN_SPEED: f32 = 550.0;

/// Server simulation rate, Hz. Quake III servers run 20..60; 60 keeps the
/// snapshot stream small enough to delta-compress while staying responsive.
pub const SERVER_FPS: u32 = 60;
/// Client command rate, Hz. Quake III sends commands at 1000/125 s intervals.
pub const CMD_FPS: u32 = 125;
/// How many commands of history the client keeps for prediction replay.
pub const CMD_BACKUP: usize = 32;
/// Position error above which the client snaps instead of blending, ups.
pub const SNAP_ERROR: f32 = 96.0;
/// Angle error above which the client snaps instead of blending, radians.
pub const SNAP_ANGLE: f32 = 0.35;

/// Bots per match.
pub const BOT_COUNT: usize = 3;
/// Frag limit that ends a match.
pub const FRAG_LIMIT: i32 = 30;
/// Respawn delay in seconds.
pub const RESPAWN_TIME: f32 = 3.0;
/// Bot reaction time range, seconds.
pub const BOT_REACTION_MIN: f32 = 0.08;
pub const BOT_REACTION_MAX: f32 = 0.22;
/// Bot aim error in radians at rest, and while moving.
pub const BOT_AIM_ERROR: f32 = 0.055;
pub const BOT_AIM_ERROR_MOVING: f32 = 0.11;
/// Bot skill: fraction of the ideal strafe jump it manages.
pub const BOT_STRAFE_SKILL: f32 = 0.7;

/// Explosion radius for rockets and grenades, ups.
pub const EXPLOSION_RADIUS: f32 = 160.0;
/// Rocket impulse at the centre of an explosion, ups per second.
pub const EXPLOSION_IMPULSE: f32 = 320.0;
/// Rocket speed, ups per second.
pub const ROCKET_SPEED: f32 = 1000.0;
/// Grenade speed, ups per second.
pub const GRENADE_SPEED: f32 = 900.0;
/// Grenade bounce restitution.
pub const GRENADE_BOUNCE: f32 = 0.55;
/// Grenade fuse, seconds.
pub const GRENADE_FUSE: f32 = 1.6;
/// Projectile lifetime before it despawns, seconds.
pub const PROJECTILE_LIFE: f32 = 8.0;
/// Self damage fraction from your own explosion.
pub const SELF_DAMAGE_SCALE: f32 = 0.35;

/// Item respawn times, seconds.
pub const HEALTH_RESPAWN: f32 = 20.0;
pub const ARMOR_RESPAWN: f32 = 25.0;
pub const AMMO_RESPAWN: f32 = 25.0;
pub const QUAD_RESPAWN: f32 = 60.0;
/// Pickup radius, ups.
pub const PICKUP_RADIUS: f32 = 30.0;

/// View bob amplitude and frequency while running.
pub const BOB_AMOUNT: f32 = 1.6;
pub const BOB_FREQUENCY: f32 = 7.0;
/// Muzzle flash light lifetime, seconds.
pub const MUZZLE_LIGHT_TIME: f32 = 0.06;
/// Explosion light lifetime, seconds.
pub const EXPLOSION_LIGHT_TIME: f32 = 0.35;

/// Ammo carried at spawn, per ammo type.
pub const START_AMMO: [i32; 5] = [100, 40, 30, 30, 20];
/// Maximum ammo per type.
pub const MAX_AMMO: [i32; 5] = [250, 120, 60, 80, 100];
/// Ammo granted by an ammo pickup, per type.
pub const AMMO_PICKUP: [i32; 5] = [50, 20, 10, 10, 15];

/// Re-export so the tuning table can name ammo types without a circular import.
pub type Ammo = AmmoId;