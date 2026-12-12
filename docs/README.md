# Documentation

Start at [`../README.md`](../README.md) for what the project is and how to run
it. This page is the map of everything else.

## Read these

| Document | What it answers |
| --- | --- |
| [`architecture.md`](architecture.md) | How the engine is put together: the frame, the device split, the seams, the render graph. |
| [`adr/README.md`](adr/README.md) | Ten decision records — what was chosen, what the alternative was, and why. |
| [`subsystems.md`](subsystems.md) | The generated-content subsystems: textures, bitmap font, sound effects, mixer. Verified signatures and the invariants the tests hold. |
| [`editor-spec.md`](editor-spec.md) | The editor: dock layout, panels, the reflected inspector, the viewport. |
| [`demo-spec.md`](demo-spec.md) | What the demo proves, preset by preset, and the numbers it prints. |
| [`examples-spec.md`](examples-spec.md) | The four small examples and what each one isolates. |

## Contributing and history

| Document | What it answers |
| --- | --- |
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | How to build, test and land a change. |
| [`../CHANGELOG.md`](../CHANGELOG.md) | What changed, keep-a-changelog format. |

## Reviews

| Document | What it answers |
| --- | --- |
| [`review-2026-12-11-deep.md`](review-2026-12-11-deep.md) | The current state: every finding from the first review re-verified at HEAD, new findings, the ecosystem survey, and the prioritised fix list. |
| [`review-2026-12-11.md`](review-2026-12-11.md) | The first review, kept as history — superseded by the deep review for status. |

## Deferred work

| Document | What it answers |
| --- | --- |
| [`deferred-work.md`](deferred-work.md) | Everything the deep review raised that is not finished: the remaining GPU lanes with their prerequisites and blockers, the seam-story refactor, the upstream-blocked items, the decisions on record, and the recommended order. |

## Verifying

`./verify.sh` is the single command that proves the workspace works: fmt,
clippy with `-D warnings`, build, the full test suite, both coverage gates at
95%, a release build, every headless binary, and a BMP sanity check on each
screenshot it produces. `./verify.sh --fast` skips the two coverage gates (the
release build and the headless binaries still run).

The two coverage gates are:

```sh
cargo llvm-cov -p rusty  --lib --tests --fail-under-lines 95 --summary-only
cargo llvm-cov -p editor --all-targets --fail-under-lines 95 --summary-only
```

`--all-targets` is mandatory for the editor: `--lib` alone never runs its
integration tests, which are what cover the library target.

## Archive

[`archive/lane-specs/`](archive/lane-specs/README.md) holds eight work orders
written for the merge lanes during the rework. They are history, not reference —
their paths are stale and their "required public API" blocks are prescriptive
rather than descriptive. `subsystems.md` and `architecture.md` supersede them.