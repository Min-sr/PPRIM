#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_CODE_DIR="$(dirname "$SCRIPT_DIR")"
JAVA_DIR="$SOURCE_CODE_DIR/Source/java"
BUILD_DIR="${TMPDIR:-/tmp}/pprim_javase25_bin"

mkdir -p "$BUILD_DIR"

echo "[1/2] Bien dich ma nguon Java SE 25 vao thu muc tam: $BUILD_DIR"
javac -encoding UTF-8 -d "$BUILD_DIR" "$JAVA_DIR"/src/*.java

echo "[2/2] Chay CliApplication voi tham so: $*"
cd "$JAVA_DIR"
java -Xmx4g -cp "$BUILD_DIR" CliApplication "$@"
