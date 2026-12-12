#!/bin/sh
# make_android_apk.sh — package examples/walk into an installable APK.
#
# Prerequisites (all present on the build machine as of 2026-12-12):
#   - rustup target aarch64-linux-android (installed into the PINNED
#     1.100.1 toolchain — do NOT prepend the stable toolchain's bin)
#   - cargo-ndk 4.1.2
#   - NDK 28.2.13676358 (ANDROID_NDK_HOME below)
#   - build-tools 37.0.0 (aapt2, zipalign, apksigner)
#   - platforms/android-36/android.jar
#   - $HOME/.android/debug.keystore (standard debug credentials)
#
# The ndk build needs -L native into the API-26 sysroot: cargo-ndk's
# default API-21 sysroot predates AAudio, which cpal/ndk-sys link.
#
# Usage: sh tools/make_android_apk.sh   (run from the repo root)
set -eu

SDK="$HOME/Library/Android/sdk"
NDK="$SDK/ndk/28.2.13676358"
BT="$SDK/build-tools/37.0.0"
JAR="$SDK/platforms/android-36/android.jar"
STAGE="${TMPDIR:-/tmp}/walk-apk"
OUT="${1:-/tmp/walk.apk}"

export ANDROID_NDK_HOME="$NDK"
export ANDROID_HOME="$SDK"
export RUSTFLAGS="-L native=$NDK/toolchains/llvm/prebuilt/darwin-x86_64/sysroot/usr/lib/aarch64-linux-android/26"

echo "== build libmain.so =="
cargo ndk -t arm64-v8a build --release -p walk

echo "== stage =="
rm -rf "$STAGE"
mkdir -p "$STAGE/lib/arm64-v8a"
cp target/aarch64-linux-android/release/libmain.so "$STAGE/lib/arm64-v8a/"

echo "== aapt2 link =="
"$BT/aapt2" link \
    -o "$STAGE/walk-unsigned.apk" \
    -I "$JAR" \
    --manifest examples/walk/android/AndroidManifest.xml \
    --min-sdk-version 26 \
    --target-sdk-version 36 \
    --version-code 1 \
    --version-name 0.1.0

echo "== add native lib =="
(cd "$STAGE" && zip -q walk-unsigned.apk lib/arm64-v8a/libmain.so)

echo "== zipalign + sign =="
"$BT/zipalign" -f 4 "$STAGE/walk-unsigned.apk" "$STAGE/walk-aligned.apk"
"$BT/apksigner" sign \
    --ks "$HOME/.android/debug.keystore" \
    --ks-pass pass:android \
    --ks-key-alias androiddebugkey \
    --key-pass pass:android \
    --out "$OUT" \
    "$STAGE/walk-aligned.apk"

echo "== done: $OUT =="
ls -la "$OUT"