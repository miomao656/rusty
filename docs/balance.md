# Balance

Every number below lives in `src/game/tuning.rs` or `src/game/weapons.rs`.
Values marked *Q3A* follow Quake III Arena; values marked *tuned* are this
engine's own choice.

## Movement

| constant | value | note |
| --- | --- | --- |
| `MAX_SPEED` | 320 ups/s | *Q3A* |
| `ACCEL` | 10 | *Q3A* |
| `AIR_ACCEL` | 10 | *Q3A*; the air-strafe budget per frame |
| `FRICTION` | 6 | *Q3A* |
| `STOP_SPEED` | 100 ups/s | *Q3A* |
| `JUMP_VELOCITY` | 270 ups/s | *Q3A*; peak height 45.6 ups |
| `GRAVITY` | 800 ups/s² | *Q3A* |
| `STEP_SIZE` | 18 ups | *Q3A* |
| hull | 32 x 32 x 56 ups | *Q3A* |
| eye height | 48 ups standing, 24 crouched | *tuned* |
| crouch time | 0.16 s | *tuned* |

A jump clears about 108 ups of horizontal gap at run speed, so the map keeps
every gap under 96 ups.

## Weapons

| weapon | damage | rate | ammo | pellets | spread | splash |
| --- | --- | --- | --- | --- | --- | --- |
| Blaster | 20 | 0.095 s | cells | 1 | 0.012 rad | — |
| Shotgun | 9 x 8 | 0.75 s | shells | 8 | 0.075 rad | — |
| Grenade | 110 splash | 0.65 s | grenades | — | — | 160 ups |
| Rocket | 100 direct + 100 splash | 0.75 s | rockets | — | — | 160 ups |
| Rail | 100 | 1.05 s | slugs | — | — | — |

Rocket speed 1000 ups/s with no gravity (*Q3A*); grenade speed 900 ups/s with
full gravity, four bounces at 0.55 restitution, 1.6 s fuse (*tuned*).

## Damage

| rule | value | note |
| --- | --- | --- |
| armour absorb | 2/3 of incoming damage | *Q3A* |
| quad damage | x3 for 30 s | *Q3A* |
| self-damage from your own explosion | 35% | *tuned* |
| fall damage | above 550 ups/s, 1 point per 1000 ups/s of excess | *tuned* |
| health max | 250 | *Q3A* |
| armour max | 200 | *Q3A* |
| starting health | 100 | *Q3A* |

Explosion impulse is 320 ups/s at the centre with an upward bias of 0.55, which
is what makes a rocket jump lift the player roughly to catwalk height.

## Items

| item | grants | respawn |
| --- | --- | --- |
| Health | +25 | 20 s |
| Armor shard | +25 | 25 s |
| Mega armor | +100 | 25 s |
| Ammo (per type) | 50 / 20 / 10 / 10 / 15 | 25 s |
| Quad damage | 30 s of x3 | 60 s |

Pickup radius 30 ups. Ammo caps are 250 cells, 120 shells, 60 grenades, 80
rockets, 100 slugs; the starting loadout is 100 / 40 / 30 / 30 / 20.

## Match

| rule | value |
| --- | --- |
| fighters | 1 player + 3 bots |
| frag limit | 30 |
| time limit | 600 s |
| respawn delay | 3 s |
| server rate | 60 Hz |

## Bots

| rule | value |
| --- | --- |
| reaction after acquiring a target | 0.08..0.22 s |
| retarget interval | 0.4..0.9 s |
| strafe flip | 0.4..1.0 s |
| stand-off distance | 140..420 ups by weapon |
| aim error, standing | 0.055 rad |
| aim error, moving | 0.11 rad |
| air-strafe skill | 0.7 of a perfect strafe |
| hop interval | 0.8..2.0 s |
| retreat trigger | under 35 hp and target within 250 ups |
| health seek trigger | under 40 hp, item within 900 ups with line of sight |
| rocket jump trigger | target more than 600 ups above |

Weapon choice by distance: shotgun under 200 ups, rocket launcher from 200 to
700 ups, railgun beyond 700 ups when visible, falling back to the blaster when
out of ammo. Bots never read another actor's health — only traces and distances.

## Determinism

Every random draw comes from `GameState::rng`, seeded from `--seed`. The same
seed produces the same match, which is what makes the bot simulation tests
honest: they run the duel twice and assert identical positions.