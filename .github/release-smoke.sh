#!/usr/bin/env bash
set -eo pipefail
exe=
if [ "$RUNNER_OS" = Windows ]; then exe=.exe; fi
bin="$PWD/target/release"
cd "$(mktemp -d)"
printf 'QI\nQUA\nZA\nZAS\n' >words.txt
"$bin/buildlex$exe" --tiles english kwg words.txt words.kwg
"$bin/read$exe" --tiles english kwg words.kwg words.out
tr -d '\r' <words.out | cmp words.txt -
"$bin/leave$exe" --threads 1 compare words.kwg - - 1 --seed 1 --quiet | grep '^2 games'
"$bin/leave$exe" compare words.kwg - - 1 --seed 1 --quiet | grep '^2 games'
stem="$STEM"
for b in buildlex read leave shell; do
  "$bin/$b$exe" --version | tr -d '\r' | grep -x -F "wolges ${stem#wolges-} $MATRIX_TARGET"
done
