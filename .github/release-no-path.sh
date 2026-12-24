#!/usr/bin/env bash
set -eo pipefail
exe=
home="$HOME"
if [ "$RUNNER_OS" = Windows ]; then exe=.exe; home="$(cygpath -w "$HOME")"; fi
bad=0
for b in buildlex read leave shell; do
  n="$(grep -a -c -F -e "$home" -e "$GITHUB_WORKSPACE" "target/release/$b$exe" || true)"
  echo "$b: $n"
  [ "$n" = 0 ] || bad=1
done
exit "$bad"
