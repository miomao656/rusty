#!/bin/sh
# package_release.sh — stage the release binaries + runtime data into a
# versioned tarball: dist/rusty-<version>-<os-tag>.tar.gz with a single
# top-level directory rusty-<version>-<os-tag>/ inside.
#
# Usage: sh tools/package_release.sh <os-tag> [out-dir]
#   <os-tag>   platform tag, e.g. linux-x86_64 or macos-arm64
#   [out-dir]  archive destination directory (default: dist)
# Version: $VERSION if set, else [workspace.package] version from Cargo.toml.
# Idempotent: re-running overwrites the archive; the staging tree lives in a
# temp dir and is removed on exit. Run from the repo root after
# `cargo build --workspace --release`.
set -eu

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "usage: sh tools/package_release.sh <os-tag> [out-dir]" >&2
    exit 2
fi

OS_TAG="$1"
OUT_DIR="${2:-dist}"

case "$OS_TAG" in
    */*|"" )
        echo "package_release.sh: os-tag must be a non-empty name without '/': $OS_TAG" >&2
        exit 2
        ;;
esac

# The script lives in tools/; anchor every relative path at the repo root so
# the archive contents do not depend on the caller's working directory.
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

if [ -z "${VERSION:-}" ]; then
    VERSION=$(awk '
        /^\[workspace\.package\]/{ in_pkg=1; next }
        /^\[/{ in_pkg=0 }
        in_pkg && /^version[[:space:]]*=/ {
            line=$0
            sub(/^[^"]*"/, "", line)
            sub(/".*$/, "", line)
            print line
            exit
        }
    ' Cargo.toml)
fi
if [ -z "$VERSION" ]; then
    echo "package_release.sh: could not read [workspace.package] version from Cargo.toml (set VERSION= to override)" >&2
    exit 1
fi

# The eight binaries `cargo build --workspace --release` produces. editor is
# the crate binary; the other seven are the examples.
BINARIES="cube particles animation raytracing demo walk plugin_demo editor"

MISSING=""
for bin in $BINARIES; do
    if [ ! -x "target/release/$bin" ]; then
        MISSING="$MISSING $bin"
    fi
done
if [ -n "$MISSING" ]; then
    echo "package_release.sh: missing release binaries:$MISSING" >&2
    echo "build them first: cargo build --workspace --release" >&2
    exit 1
fi

for f in README.md CHANGELOG.md LICENSE-APACHE LICENSE-MIT; do
    if [ ! -f "$f" ]; then
        echo "package_release.sh: missing $f at repo root" >&2
        exit 1
    fi
done
for d in assets scenes; do
    if [ ! -d "$d" ]; then
        echo "package_release.sh: missing $d/ at repo root" >&2
        exit 1
    fi
done

PKG="rusty-$VERSION-$OS_TAG"
STAGE_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/rusty-package.XXXXXX")
trap 'rm -rf "$STAGE_ROOT"' EXIT
STAGE="$STAGE_ROOT/$PKG"
mkdir -p "$STAGE"

for bin in $BINARIES; do
    cp "target/release/$bin" "$STAGE/$bin"
done
cp -R assets scenes "$STAGE/"
cp README.md CHANGELOG.md LICENSE-APACHE LICENSE-MIT "$STAGE/"

mkdir -p "$OUT_DIR"
ARCHIVE="$OUT_DIR/$PKG.tar.gz"
tar czf "$ARCHIVE" -C "$STAGE_ROOT" "$PKG"

echo "package_release.sh: wrote $ARCHIVE"
ls -lh "$ARCHIVE"
echo "--- contents ---"
tar -tzf "$ARCHIVE"
