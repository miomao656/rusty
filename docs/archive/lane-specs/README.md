# Archived lane specs

These eight files are **work orders**, not documentation. Each was written for
one merge lane during the rework that turned the quake3rs FPS prototype into the
`rusty` engine and editor workspace, and each opens with the same contract:
"You own exactly one file. Do not touch any other file."

They are kept because the reasoning in them is still load-bearing — why a
texture is seamless, why the mixer never blocks the game thread, what the arena
layout was for — but their paths and their prescriptive "required public API"
blocks are stale. Read them as history.

For what the code does **now**, with current paths and verified signatures, see
[`../../subsystems.md`](../../subsystems.md) and [`../../architecture.md`](../../architecture.md).

| File | Subject | Status |
| --- | --- | --- |
| `texture-spec.md` | procedural textures | subject live, at `crates/rusty/src/asset/texture.rs` |
| `font-spec.md` | bitmap font | subject live, at `crates/rusty/src/asset/font.rs` |
| `sfx-spec.md` | procedural sound effects | subject live, at `crates/rusty/src/audio/synth.rs` |
| `audio-spec.md` | cpal mixer | subject live, at `crates/rusty/src/audio/mixer.rs` |
| `bots-spec.md` | combat AI | deleted with the FPS layer |
| `map-spec.md` | the arena | deleted with the FPS layer |
| `balance.md` | tuning tables | deleted with the FPS layer |
| `plan.md` | the rework plan | superseded by [`../../adr/README.md`](../../adr/README.md) |