#!/bin/sh
# make_android_apk.sh — package an example into an installable APK.
#
# Packages examples/walk (the default) or examples/demo (--app demo).
# Both examples build as the `libmain` cdylib (see their Cargo.toml [lib])
# and enter through their own `android_main`; each has its manifest under
# examples/<app>/android/AndroidManifest.xml.
#
# Prerequisites (all present on the build machine as of 2026-12-12):
#   - rustup target aarch64-linux-android (installed into the PINNED
#     1.100.1 toolchain — do NOT prepend the stable toolchain's bin; use
#     the rustup shim cargo)
#   - cargo-ndk 4.1.2
#   - NDK 28.2.13676358 (ANDROID_NDK_HOME below)
#   - build-tools 37.0.0 (aapt2, zipalign, apksigner)
#   - platforms/android-36/android.jar
#   - $HOME/.android/debug.keystore (standard debug credentials)
#
# The ndk build needs -L native into the API-26 sysroot: cargo-ndk's
# default API-21 sysroot predates AAudio, which cpal/ndk-sys link.
#
# Usage: sh tools/make_android_apk.sh [--app walk|demo] [out.apk]
#   (run from the repo root). Defaults: --app walk, out /tmp/<app>.apk.
#   The historical one-arg form
#     sh tools/make_android_apk.sh /tmp/x.apk
#   still means walk + that output path.
set -eu

usage() {
    echo "usage: sh tools/make_android_apk.sh [--app walk|demo] [out.apk]"
    echo "  --app APP   example to package (default: walk)"
    echo "  out.apk     output path (default: /tmp/<app>.apk)"
    echo "example: sh tools/make_android_apk.sh --app demo /tmp/demo-proof.apk"
}

APP=walk
case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
    --app)
        if [ $# -lt 2 ]; then
            echo "make_android_apk.sh: --app needs a value (walk|demo)" >&2
            usage >&2
            exit 2
        fi
        APP="$2"
        shift 2
        ;;
esac
case "$APP" in
    walk|demo) ;;
    *)
        echo "make_android_apk.sh: unknown --app '$APP' (want walk|demo)" >&2
        usage >&2
        exit 2
        ;;
esac
if [ $# -gt 1 ]; then
    echo "make_android_apk.sh: too many arguments" >&2
    usage >&2
    exit 2
fi

SDK="$HOME/Library/Android/sdk"
NDK="$SDK/ndk/28.2.13676358"
BT="$SDK/build-tools/37.0.0"
JAR="$SDK/platforms/android-36/android.jar"
STAGE="${TMPDIR:-/tmp}/$APP-apk"
OUT="${1:-/tmp/$APP.apk}"

export ANDROID_NDK_HOME="$NDK"
export ANDROID_HOME="$SDK"
export RUSTFLAGS="-L native=$NDK/toolchains/llvm/prebuilt/darwin-x86_64/sysroot/usr/lib/aarch64-linux-android/26"

echo "== build libmain.so (examples/$APP) =="
cargo ndk -t arm64-v8a build --release -p "$APP"

echo "== stage =="
rm -rf "$STAGE"
mkdir -p "$STAGE/lib/arm64-v8a"
cp target/aarch64-linux-android/release/libmain.so "$STAGE/lib/arm64-v8a/"

echo "== aapt2 link =="
"$BT/aapt2" link \
    -o "$STAGE/$APP-unsigned.apk" \
    -I "$JAR" \
    --manifest "examples/$APP/android/AndroidManifest.xml" \
    --min-sdk-version 26 \
    --target-sdk-version 36 \
    --version-code 1 \
    --version-name 0.1.0

echo "== add native lib =="
(cd "$STAGE" && zip -q "$APP-unsigned.apk" lib/arm64-v8a/libmain.so)

echo "== zipalign + sign =="
"$BT/zipalign" -f 4 "$STAGE/$APP-unsigned.apk" "$STAGE/$APP-aligned.apk"
"$BT/apksigner" sign \
    --ks "$HOME/.android/debug.keystore" \
    --ks-pass pass:android \
    --ks-key-alias androiddebugkey \
    --key-pass pass:android \
    --out "$OUT" \
    "$STAGE/$APP-aligned.apk"

echo "== done: $OUT =="
ls -la "$OUT"
