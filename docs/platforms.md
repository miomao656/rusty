# Platforms and releases

Which platforms rusty is verified on, which get release archives, and how a
release is cut (plan §A12/§B11). This is the record of the matrix decision;
the machinery is `.github/workflows/release.yml` + `tools/package_release.sh`.

## Platform matrix

| Platform | Verified how | Release artifact |
|---|---|---|
| **Linux x86_64** | CI (`.github/workflows/ci.yml`, `ubuntu-latest`): fmt / clippy / build, the full test suite and both 95% coverage gates under `xvfb-run`, plus headless evidence screenshots — all on lavapipe (software Vulkan), the same setup `verify.sh` uses locally | `rusty-<version>-linux-x86_64.tar.gz` from the release workflow (with offscreen smoke runs before packaging) |
| **macOS arm64** | The test machine: full `./verify.sh` (21 gates, incl. coverage and headless runs) locally on Apple Silicon/Metal | `rusty-<version>-macos-arm64.tar.gz` from the release workflow (build-only job: compiles + packages; no GPU smoke on the headless runner) |
| **Android arm64** | `walk` APK via `sh tools/make_android_apk.sh`, installed and run on the Android test device (device-tested; `docs/recipes.md` Recipe 3); `demo` APK via `sh tools/make_android_apk.sh --app demo` — installed and run on the Android test device: logcat `demo: caps … compute=true int64=false`, `particles=gpu embers=288..680 dust=600 anim=banner … skinning=gpu`, `shadows=ortho(2048x2048,on)`, physics/cull/light-grid/post active, 11 s of evidence + courtyard screenshot, no panic. GPU particles require only compute (PRNG-32: xorshift32 emission RNG, no shader uses 64-bit integers; `SHADER_INT64` is informational only — the int64-less Adreno 640 runs the GPU embers). Measured tradeoff on that device: ~37 ms/frame with GPU embers vs ~16 ms/frame with the P-INT64 CPU-ember fallback — correct but slower at this load; follow-up closed 2026-12-16 by the cheaper-dispatch route (`GpuSim::submit_batch`: one command buffer + one submit per frame for all ember columns; the Android test device was not re-measured) | Not in the tag release — the APKs are built separately, on demand |
| **Windows** | **Not supported / not verified.** Excluded from CI and from the release matrix until a runner can prove the build. No claim is made. | None |

The rule behind the table: a platform is in the matrix only where a runner or
device actually proves it. Linux carries the CI gates because lavapipe makes
the headless evidence real there; macOS is proven daily on the test machine; adding
Windows means first standing up a runner that can build and smoke-run the
workspace, then recording it here.

## How releases work

- **Trigger:** push a `v*` tag, or run the *release* workflow manually
  (`workflow_dispatch`, which builds the same artifacts without a tag —
  the rehearsal path).
- **Jobs:** `linux` on `ubuntu-latest` (apt deps + null-ALSA + `vulkaninfo`
  check copied from ci.yml's headless job, toolchain 1.100.1 pinned, release
  build, offscreen smoke runs of `cube` and `demo --preset wide`, then
  packaging) and `macos` on `macos-15` (toolchain, release build, packaging;
  build-only, no GPU smoke; `macos-14` was retired by GitHub on 2026-11-02
  and its jobs are cancelled before a runner starts).
- **Artifacts:** `rusty-linux-x86_64` and `rusty-macos-arm64`, each holding
  `rusty-<version>-<os-tag>.tar.gz`, retained **14 days**. The archive is
  produced by `tools/package_release.sh` and contains, under one top-level
  `rusty-<version>-<os-tag>/` directory: the eight release binaries
  (`cube particles animation raytracing demo walk plugin_demo editor`), the
  `assets/` tree (logo, vendored models + textures **with their `CREDITS.md`
  files**), `scenes/` **when present** (it is runtime output — `--save-scene`
  writes it and a fresh checkout has no such directory), `README.md`,
  `CHANGELOG.md`, `LICENSE-APACHE` and `LICENSE-MIT`.
- **Locally:** `cargo build --workspace --release` then
  `sh tools/package_release.sh <os-tag> [out-dir]` (`VERSION=` overrides the
  version read from `Cargo.toml` `[workspace.package]`). The script fails
  loudly if any binary is missing and prints the archive contents.

**First-run record:** the release workflow first ran on GitHub via
`workflow_dispatch` on 2026-12-15 and surfaced one packaging bug — the script
required a `scenes/` directory that a git checkout never has (it is runtime
output, and git does not track empty directories). `scenes/` is now optional
(included when present) and the Linux packaging path was re-run to green; the
macOS job was cancelled by the service before a runner started on the first
run — `macos-14` had been retired on 2026-11-02 — so the workflow now uses
`macos-15`. The rehearsal run on a branch (`workflow_dispatch`,
`49618392829`) is **green on both jobs**: Linux build + cube/demo smoke +
package + artifact upload, and macOS arm64 build + package + artifact upload
— the release pipeline has now executed end to end on GitHub.
It mirrors ci.yml's proven install steps (identical pinned action SHAs) and
the locally verified packaging script, and the packaged layout is smoke-run
locally — but watch the first tag run; treat a green manual
`workflow_dispatch` rehearsal as the real proof.

**First tag release (v0.1.0, 2026-12-16).** Tag `v0.1.0` on `848bb82` was
pushed to GitHub; the release workflow run
[`49821078639`](https://github.com/example/rusty/actions/runs/49821078639)
went **green on both jobs** — Linux x86_64 build + cube/demo smoke + package
+ upload (10m02s), macOS arm64 on `macos-15` build + package + upload
(10m09s). Artifacts were downloaded and the **macOS archive smoke-run
locally** on the test machine from an extracted archive in another cwd: `cube
--offscreen --frames 20` exit 0 (`rotation=143.2deg`) and `demo --offscreen
--frames 30 --preset landscape` exit 0 (models `trees/96 rocks/36 grass/504
bushes/16 tree_verts/1581 water=on`), both BMPs 960x600; the Linux archive
cannot run on macOS and its smoke is the workflow's own job (green). The
release was published manually as
[GitHub Release `v0.1.0`](https://github.com/example/rusty/releases/tag/v0.1.0)
with both archives attached:
`rusty-0.1.0-linux-x86_64.tar.gz` (69,664,102 B, sha256 `8f4e15e8…`)
and `rusty-0.1.0-macos-arm64.tar.gz` (49,358,659 B, sha256 `3c23aa61…`).
Main CI run `49821074705` on `848bb82` was in progress at write time
(fmt/clippy/build and headless evidence green; tests job running).

## What is NOT automated

- **No crates.io publish** and **no automatic GitHub Release creation.** The
  workflow holds `contents: read` and uploads artifacts only. Publishing —
  creating the release and attaching the archives — stays a manual,
  user-approved action.
- **No Windows job** (see the matrix above).

## How to cut a release

1. Land the changes on `main` with `./verify.sh` green (21/21) at that tree.
2. (Recommended first time) Run the *release* workflow manually via
   `workflow_dispatch` and check both artifacts appear.
3. Bump `[workspace.package] version` in `Cargo.toml` if this is a new
   version, commit, and tag: `git tag v<version> && git push origin v<version>`.
4. Watch the release workflow go green on both jobs; download the artifacts,
   sanity-run `cube`/`demo` from the extracted archive.
5. Create the GitHub Release **manually** from the tag and attach the two
   archives. (Publishing is deliberately not part of the workflow.)

## Assets and licences in the archive

`assets/models/` and `assets/textures/` are vendored CC0/CC-BY packs; each
ships its own `CREDITS.md`, which travels inside the archive untouched
(`LICENSE-MIT` / `LICENSE-APACHE` cover the engine itself, dual-licensed at
your option).

The demo's `landscape` preset resolves those packs at **runtime**
(`models::asset_root` in `examples/demo`), checked in this order:

1. the `RUSTY_ASSET_DIR` environment variable, when set and naming an
   existing directory (an override for unpacked layouts; a missing
   directory falls through, it is not fatal);
2. an `assets/` directory beside the executable — the packaged layout,
   so an extracted release archive runs `landscape` from any working
   directory;
3. an `assets/` directory in the current working directory;
4. the compile-time source-tree root (`CARGO_MANIFEST_DIR/../../assets`),
   the repo layout the demo was built from.

When nothing exists the resolver degrades to that compile-time path and
the loaders fail as before, naming the missing file (exit 2). The `wide`
preset used for the release smoke runs is fully procedural and needs no
vendored files; `landscape` is now equally smoke-runnable from the
extracted archive.
