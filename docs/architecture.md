# Architecture

## The frame

One rendered frame does this, in order:

1. **Sample input.** Keyboard state and accumulated mouse deltas become one
   `LocalInput`. Nothing else reads the keyboard.
2. **Advance the simulation** in fixed 1/60 s steps, up to eight per frame, so
   a slow render never changes the physics. Each step runs `Server::tick`.
3. **Assemble the scene.** Static world geometry is meshed once at startup and
   grouped by material. Dynamic geometry — actor hulls, projectiles, items,
   particle billboards, decals — is rebuilt every frame into one mesh.
4. **Render.** Four GPU passes, then the HUD.
5. **Pump audio.** Drain the sound queue into the mixer and let it mix.

### The four GPU passes

| pass | target | what it does |
| --- | --- | --- |
| shadow | 2048² depth | depth only, from the sun's orthographic view, front-face culling, alpha-tested so grates cast holes |
| sky | MSAA colour | fullscreen triangle, procedural gradient + sun disk + cloud band, no depth write |
| scene | MSAA colour, resolved to HDR | PBR-ish lighting, normal mapping, shadow attenuation, up to 16 point lights, exponential fog |
| post | swapchain | bright extract, horizontal blur, vertical blur, ACES tonemap, vignette, hurt desaturation |

The HUD is a fifth pass into the same swapchain target, in pixel space, with
alpha blending and no depth.

## The simulation

`Server::tick` is the whole game, in this order:

1. local input is applied (weapon slot, wheel)
2. every bot's brain is ticked on a clone, then written back — this is what
   lets `tick_brain` read the state immutably while the actor is mutated
3. `combat::tick_actors` moves every actor through `player::move_actor`
4. `combat::try_fire` for every actor holding attack
5. `combat::tick_projectiles` moves rockets and grenades, bounces them,
   detonates them
6. `combat::pick_up_items` for every actor
7. the respawn queue is counted down and dead actors are placed
8. `GameState::tick_effects` ages lights, particles, decals, items and messages
9. the win condition is checked

Everything the renderer, the HUD and the audio layer read comes out of
`GameState`. Nothing of theirs feeds back into it, which is what makes the
bench mode honest: it runs the real simulation with no window and no input.

## Collision

The world is a list of **convex polyhedra** — outward-facing planes plus hull
vertices — exactly like a Quake III brush. The player hull is an axis-aligned
box, 32 x 32 x 56 ups, shrinking to 32 x 32 x 32 when crouched.

`World::clip_move` sweeps that box in **axis-separated** steps: X, then Y, then
Z, each resolved against every brush it now overlaps. Axis separation is what
lets a hull straddle a lip and still be pushed *up* onto it during the drop
phase of a step move; a single minimum-penetration axis would instead push it
back off. A contact only exists when the box overlaps the brush on all three
axes, which stops a wide floor from pushing a hull along its own long axis.

`World::step_slide_move` is Quake III's `PM_StepSlideMove`: try the move, then
try raising the hull by 18 ups, moving, and dropping again, and keep whichever
travelled further.

Substeps are half the hull's thinnest extent, so a 2000-unit rocket-jump step
cannot tunnel through a 20-unit wall.

## Movement

`player::move_actor` runs the Quake III chain:

```
crouch blend -> look -> wish direction -> friction (grounded only)
             -> gravity -> accelerate or air_accelerate -> jump
             -> step_slide_move -> cancel velocity along the contact normal
             -> ground check -> footsteps and bob -> timers
```

Ground acceleration is `ACCEL * STOP_SPEED * wishspeed * dt`, capped at
`MAX_SPEED`, which is effectively "reach wish speed immediately along the wish
direction". Air acceleration is `AIR_ACCEL * wishspeed * dt`, also capped — that
smaller budget per frame is exactly what makes air strafing feel like Quake
instead of like ice.

## Netcode-shaped state

The simulation is written as if a server owned it and a client predicted it:
all state lives in `GameState`, all mutation goes through a small set of
functions, and the local player's input arrives as a discrete command rather
than as direct writes. That is the seam a real client/server split would plug
into; today the "server" and the "client" are the same process.

## Generated assets

Nothing is downloaded and nothing is committed as a binary asset.

- **Textures** — ten seamless materials built from periodic value noise, fbm,
  ridged noise and worley, each with an implied height field from which a
  tangent-space normal map is derived by central differences with wraparound.
- **Font** — 95 hand-authored 8x16 glyph bitmaps packed into a 128x128 atlas.
- **Sound** — twenty-four clips synthesised at 48 kHz from oscillators, noise,
  one-pole filters, envelopes, pitch sweeps and a comb delay.
- **Mips** — `wgpu` requires every mip level in the upload, so
  `build_mip_chain` box-averages the chain on the CPU once at startup.

## Uniform blocks

Every uniform struct is mirrored in WGSL and the layouts are checked by a test
that asserts the Rust sizes. Two traps cost real time and are now covered:

- a `vec3<u32>` field after a `u32` field forces a 16-byte realignment, which
  silently grew the camera block from 272 to 288 bytes;
- the post block's fields must be declared in the WGSL order, or `exposure`
  reads whatever sits at the `resolution` offset and the frame comes out black.

## Bench mode

`--offscreen` builds the GPU with no surface, renders into an offscreen target,
and writes a BMP. It prints frame counts, average and worst tick time, shots
fired, and a per-actor scoreboard line. That output is the evidence that the
engine runs; the windowed path is the same code with a swapchain in front.