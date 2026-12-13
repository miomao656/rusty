#!/usr/bin/env bash
# verify.sh — the single command that proves the workspace works.
#
# Runs every gate the CI runs, in the same order, and prints a pass/fail line
# per gate plus the evidence each one produces. Exit zero means everything
# passed.
#
# Usage:
#   ./verify.sh            full run, including coverage
#   ./verify.sh --fast     skip coverage and the headless screenshots

set -uo pipefail

export PATH="$HOME/.cargo/bin:$PATH"

# Prefer the pinned rustup toolchain when rustup manages it (the macOS/arm64
# test machine); elsewhere fall back to whatever cargo is on PATH.
TOOLCHAIN_DIR="$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/bin"
if [ -d "$TOOLCHAIN_DIR" ]; then
    export PATH="$TOOLCHAIN_DIR:$PATH"
fi

FAST=0
if [ "${1:-}" = "--fast" ]; then FAST=1; fi

PASS=0
FAIL=0
ART=art
mkdir -p "$ART"

step() {
    local name="$1"
    shift
    printf '\n=== %s ===\n' "$name"
    if "$@"; then
        printf 'PASS  %s\n' "$name"
        PASS=$((PASS + 1))
    else
        printf 'FAIL  %s\n' "$name"
        FAIL=$((FAIL + 1))
    fi
}

capture() {
    local name="$1"
    shift
    local log="$ART/$name.log"
    "$@" > "$log" 2>&1
    local rc=$?
    tail -20 "$log"
    return $rc
}

# --- 1. formatting -----------------------------------------------------------
step "rustfmt" cargo fmt --all -- --check

# --- 2. lints ----------------------------------------------------------------
step "clippy" cargo clippy --workspace --all-targets -- -D warnings

# --- 3. build ----------------------------------------------------------------
step "build" cargo build --workspace --all-targets

# --- 4. tests ----------------------------------------------------------------
step "tests" capture tests env RUST_TEST_THREADS=1 cargo test --workspace

# --- 5. coverage -------------------------------------------------------------
# Two gates, matching CI. The engine is measured with `--lib --tests`; the
# editor needs `--all-targets`, because its integration tests are what cover the
# library target and `--lib` alone would never run them.
if [ "$FAST" -eq 0 ]; then
    # A previous run — especially one that crashed — can leave stale
    # instrumented state or profraws in the coverage target dir, and the
    # next run merges them with the new build and reports phantom misses
    # (two false failures in one session; the tool's own `clean` leaves
    # the instrumented build behind). The directory is a derived build
    # cache: cargo-llvm-cov rebuilds it from scratch.
    step "coverage-clean" rm -rf target/llvm-cov-target
    step "coverage-rusty" capture coverage-rusty \
        env RUST_TEST_THREADS=1 cargo llvm-cov -p rusty --lib --tests --fail-under-lines 95 --summary-only
    step "coverage-editor" capture coverage-editor \
        env RUST_TEST_THREADS=1 cargo llvm-cov -p editor --all-targets --fail-under-lines 95 --summary-only
fi

# --- 6. headless evidence ----------------------------------------------------
# The screenshots run the release binaries, so build them first.
step "build-release" cargo build --workspace --release --all-targets
step "cube" capture cube \
    ./target/release/cube --offscreen --frames 200 --screenshot "$ART/cube.bmp"
step "particles" capture particles \
    ./target/release/particles --offscreen --frames 200 --screenshot "$ART/particles.bmp"
step "animation" capture animation \
    ./target/release/animation --offscreen --frames 200 --screenshot "$ART/animation.bmp"
step "raytracing" capture raytracing \
    ./target/release/raytracing --offscreen --frames 200 --screenshot "$ART/raytracing.bmp"
step "plugin_demo" capture plugin_demo \
    ./target/release/plugin_demo --offscreen --frames 60 --screenshot "$ART/plugin_demo.bmp"

for preset in wide pool colonnade overlay landscape; do
    step "demo-$preset" capture "demo-$preset" \
        ./target/release/demo --offscreen --frames 240 --preset "$preset" \
        --screenshot "$ART/demo-$preset.bmp"
done

step "demo-nopost" capture demo-nopost \
    ./target/release/demo --offscreen --frames 240 --no-post \
    --screenshot "$ART/demo-nopost.bmp"

step "editor" capture editor \
    ./target/release/editor --offscreen --frames 200 --screenshot "$ART/editor.bmp"

step "walk" capture walk \
    ./target/release/walk --offscreen --frames 300 --screenshot "$ART/walk.bmp"

# --- 7. screenshot sanity ----------------------------------------------------
printf '\n=== screenshots ===\n'
for f in "$ART"/*.bmp; do
    [ -e "$f" ] || continue
    size=$(stat -f%z "$f" 2>/dev/null || stat -c%s "$f")
    head=$(xxd -l 2 -p "$f" 2>/dev/null)
    if [ "$size" -gt 54 ] && [ "$head" = "424d" ]; then
        printf 'OK   %-28s %9d bytes\n' "$(basename "$f")" "$size"
    else
        printf 'BAD  %-28s %9d bytes header=%s\n' "$(basename "$f")" "$size" "$head"
        FAIL=$((FAIL + 1))
    fi
done

# --- summary -----------------------------------------------------------------
printf '\n=== summary ===\n'
printf 'passed %d, failed %d\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
