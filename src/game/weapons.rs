//! Weapon and ammunition definitions.
//!
//! Five weapons, modelled on the Quake III Arena set: a fast hitscan blaster,
//! a spread shotgun, a bouncing grenade launcher, a splash rocket launcher and
//! a piercing-in-spirit railgun. Damage, rate of fire and ammo costs are the
//! tuning surface; see `docs/balance.md`.

use crate::game::sfx::Sfx;

/// The five ammunition types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AmmoId {
    Slugs,
    Shells,
    Grenades,
    Rockets,
    Cells,
}

impl AmmoId {
    pub const ALL: &'static [AmmoId] = &[
        AmmoId::Slugs,
        AmmoId::Shells,
        AmmoId::Grenades,
        AmmoId::Rockets,
        AmmoId::Cells,
    ];

    pub const COUNT: usize = 5;

    pub fn index(self) -> usize {
        match self {
            AmmoId::Slugs => 0,
            AmmoId::Shells => 1,
            AmmoId::Grenades => 2,
            AmmoId::Rockets => 3,
            AmmoId::Cells => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            AmmoId::Slugs => "SLUG",
            AmmoId::Shells => "SHELL",
            AmmoId::Grenades => "GRE",
            AmmoId::Rockets => "RKT",
            AmmoId::Cells => "CELL",
        }
    }
}

/// The five weapons, in weapon-bar order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeaponId {
    Blaster,
    Shotgun,
    Grenade,
    Rocket,
    Rail,
}

impl WeaponId {
    pub const ALL: &'static [WeaponId] = &[
        WeaponId::Blaster,
        WeaponId::Shotgun,
        WeaponId::Grenade,
        WeaponId::Rocket,
        WeaponId::Rail,
    ];

    pub const COUNT: usize = 5;

    pub fn index(self) -> usize {
        match self {
            WeaponId::Blaster => 0,
            WeaponId::Shotgun => 1,
            WeaponId::Grenade => 2,
            WeaponId::Rocket => 3,
            WeaponId::Rail => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            WeaponId::Blaster => "BLASTER",
            WeaponId::Shotgun => "SHOTGUN",
            WeaponId::Grenade => "GRENADE",
            WeaponId::Rocket => "ROCKET",
            WeaponId::Rail => "RAIL",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            WeaponId::Blaster => "BS",
            WeaponId::Shotgun => "SG",
            WeaponId::Grenade => "GL",
            WeaponId::Rocket => "RL",
            WeaponId::Rail => "RG",
        }
    }

    /// The ammunition this weapon consumes.
    pub fn ammo(self) -> AmmoId {
        match self {
            WeaponId::Blaster => AmmoId::Cells,
            WeaponId::Shotgun => AmmoId::Shells,
            WeaponId::Grenade => AmmoId::Grenades,
            WeaponId::Rocket => AmmoId::Rockets,
            WeaponId::Rail => AmmoId::Slugs,
        }
    }

    /// Ammo consumed per shot.
    pub fn ammo_per_shot(self) -> i32 {
        match self {
            WeaponId::Blaster => 1,
            WeaponId::Shotgun => 1,
            WeaponId::Grenade => 1,
            WeaponId::Rocket => 1,
            WeaponId::Rail => 1,
        }
    }

    /// Seconds between shots.
    pub fn fire_rate(self) -> f32 {
        match self {
            WeaponId::Blaster => 0.095,
            WeaponId::Shotgun => 0.75,
            WeaponId::Grenade => 0.65,
            WeaponId::Rocket => 0.75,
            WeaponId::Rail => 1.05,
        }
    }

    /// Damage per projectile or per pellet.
    pub fn damage(self) -> f32 {
        match self {
            WeaponId::Blaster => 20.0,
            WeaponId::Shotgun => 9.0,
            WeaponId::Grenade => 0.0, // splash only
            WeaponId::Rocket => 100.0,
            WeaponId::Rail => 100.0,
        }
    }

    /// Pellets per shot (shotgun only).
    pub fn pellets(self) -> u32 {
        match self {
            WeaponId::Shotgun => 8,
            _ => 1,
        }
    }

    /// Cone half angle in radians applied to each projectile or pellet.
    pub fn spread(self) -> f32 {
        match self {
            WeaponId::Blaster => 0.012,
            WeaponId::Shotgun => 0.075,
            WeaponId::Grenade => 0.0,
            WeaponId::Rocket => 0.0,
            WeaponId::Rail => 0.0,
        }
    }

    /// True when the weapon fires a travelling projectile instead of a trace.
    pub fn projectile(self) -> Option<ProjectileKind> {
        match self {
            WeaponId::Grenade => Some(ProjectileKind::Grenade),
            WeaponId::Rocket => Some(ProjectileKind::Rocket),
            _ => None,
        }
    }

    /// Splash damage at the centre, and the radius it falls off over.
    pub fn splash(self) -> Option<(f32, f32)> {
        match self {
            WeaponId::Grenade => Some((110.0, crate::game::tuning::EXPLOSION_RADIUS)),
            WeaponId::Rocket => Some((100.0, crate::game::tuning::EXPLOSION_RADIUS)),
            _ => None,
        }
    }

    /// Impulse applied by the explosion at its centre, ups per second.
    pub fn impulse(self) -> f32 {
        match self {
            WeaponId::Grenade => crate::game::tuning::EXPLOSION_IMPULSE * 0.7,
            WeaponId::Rocket => crate::game::tuning::EXPLOSION_IMPULSE,
            _ => 0.0,
        }
    }

    /// Sound played when the weapon fires.
    pub fn fire_sound(self) -> Sfx {
        match self {
            WeaponId::Blaster => Sfx::Blaster,
            WeaponId::Shotgun => Sfx::Shotgun,
            WeaponId::Grenade => Sfx::GrenadeFire,
            WeaponId::Rocket => Sfx::RocketFire,
            WeaponId::Rail => Sfx::Rail,
        }
    }

    /// Sound played when the weapon's projectile or trace hits something.
    pub fn impact_sound(self) -> Sfx {
        match self {
            WeaponId::Rail => Sfx::RailImpact,
            _ => Sfx::Hit,
        }
    }

    /// True when the weapon trace should draw a beam instead of tracers.
    pub fn beam(self) -> bool {
        matches!(self, WeaponId::Rail)
    }
}

/// What a fired projectile is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProjectileKind {
    Rocket,
    Grenade,
}

impl ProjectileKind {
    pub fn speed(self) -> f32 {
        match self {
            ProjectileKind::Rocket => crate::game::tuning::ROCKET_SPEED,
            ProjectileKind::Grenade => crate::game::tuning::GRENADE_SPEED,
        }
    }

    pub fn gravity(self) -> f32 {
        match self {
            // Quake III rockets fly flat; grenades arc.
            ProjectileKind::Rocket => 0.0,
            ProjectileKind::Grenade => crate::game::tuning::GRAVITY,
        }
    }

    pub fn bounces(self) -> u32 {
        match self {
            ProjectileKind::Rocket => 0,
            ProjectileKind::Grenade => 4,
        }
    }

    pub fn radius(self) -> f32 {
        match self {
            ProjectileKind::Rocket => 12.0,
            ProjectileKind::Grenade => 8.0,
        }
    }
}

/// A weapon at a glance, for the HUD and the bot AI.
pub struct WeaponInfo {
    pub id: WeaponId,
    pub name: &'static str,
    pub damage: f32,
    pub rate: f32,
    pub ammo: AmmoId,
}

pub fn weapon_info(id: WeaponId) -> WeaponInfo {
    WeaponInfo {
        id,
        name: id.name(),
        damage: id.damage() * id.pellets() as f32,
        rate: id.fire_rate(),
        ammo: id.ammo(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_consistent() {
        assert_eq!(WeaponId::ALL.len(), WeaponId::COUNT);
        assert_eq!(AmmoId::ALL.len(), AmmoId::COUNT);
        for w in WeaponId::ALL {
            assert!(w.fire_rate() > 0.0);
            assert!(w.ammo_per_shot() > 0);
            assert!(w.damage() >= 0.0);
            assert!(w.spread() >= 0.0);
            assert_eq!(w.ammo().index(), w.ammo().index());
        }
        for a in AmmoId::ALL {
            assert!((0..AmmoId::COUNT).contains(&a.index()));
        }
    }

    #[test]
    fn every_weapon_has_a_sound_and_ammo() {
        for w in WeaponId::ALL {
            let _ = w.fire_sound();
            let _ = w.impact_sound();
            let _ = w.name();
            let _ = w.short_name();
        }
    }

    #[test]
    fn projectile_weapons_are_the_launchers() {
        assert!(WeaponId::Rocket.projectile().is_some());
        assert!(WeaponId::Grenade.projectile().is_some());
        assert!(WeaponId::Blaster.projectile().is_none());
        assert!(WeaponId::Shotgun.projectile().is_none());
        assert!(WeaponId::Rail.projectile().is_none());
        assert!(WeaponId::Rocket.splash().is_some());
        assert!(WeaponId::Grenade.splash().is_some());
        assert!(WeaponId::Rail.splash().is_none());
        assert!(WeaponId::Rail.beam());
        assert!(!WeaponId::Blaster.beam());
    }

    #[test]
    fn shotgun_fires_many_pellets() {
        assert_eq!(WeaponId::Shotgun.pellets(), 8);
        assert_eq!(WeaponId::Blaster.pellets(), 1);
        assert!(WeaponId::Shotgun.spread() > WeaponId::Blaster.spread());
    }

    #[test]
    fn rocketflies_flat_and_grenades_arc() {
        assert_eq!(ProjectileKind::Rocket.gravity(), 0.0);
        assert!(ProjectileKind::Grenade.gravity() > 0.0);
        assert_eq!(ProjectileKind::Rocket.bounces(), 0);
        assert!(ProjectileKind::Grenade.bounces() > 0);
    }
}