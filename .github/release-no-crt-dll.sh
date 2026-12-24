#!/usr/bin/env bash
set -eo pipefail
rustup component add llvm-tools
sysroot="$(cygpath -u "$(rustc --print sysroot)")"
host="$(rustc -vV | sed -n 's/^host: //p')"
bad=0
for b in buildlex read leave shell; do
  dlls="$("$sysroot/lib/rustlib/$host/bin/llvm-objdump.exe" -p "target/release/$b.exe" | grep 'DLL Name:')"
  printf '%s:\n%s\n' "$b" "$dlls"
  n="$(grep -c -i -e vcruntime -e msvcp <<<"$dlls" || true)"
  [ "$n" = 0 ] || bad=1
done
exit "$bad"
