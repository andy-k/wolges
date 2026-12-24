#!/usr/bin/env bash
set -eo pipefail
exe=
if [ "$RUNNER_OS" = Windows ]; then exe=.exe; fi
name="$STEM-$MATRIX_TARGET"
mkdir "$name"
for b in buildlex read leave shell; do cp -npv "target/release/$b$exe" "$name/"; done
cp -npv LICENSE.txt README.md "$name/"
if [ "$RUNNER_OS" = Windows ]; then 7z a -mx=9 "$name.zip" "$name"; else tar -cf - "$name" | gzip -9 >"$name.tar.gz"; fi
echo "PACKED=$name" >>"$GITHUB_ENV"
