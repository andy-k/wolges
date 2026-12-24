#!/usr/bin/env bash
set -eo pipefail
exe=
if [ "$RUNNER_OS" = Windows ]; then exe=.exe; fi
bin="$PWD/target/release"
mkdir smoke
out="$PWD/smoke/$MATRIX_TARGET.sha256"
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
# a hundred thousand random words, the same list on every runner (an
# integer generator whose products fit awk's numbers exactly), as a
# gaddawg, a reordered one, and a dawg of alphagrams: four words cannot
# reach a tie in a sort, these can
awk 'BEGIN {
  x = 2026
  while (n < 100000) {
    x = (x * 48271) % 2147483647
    len = 2 + x % 11
    w = ""
    for (i = 0; i < len; i++) {
      x = (x * 48271) % 2147483647
      w = w substr("ABCDEFGHIJKLMNOPQRSTUVWXYZ", x % 26 + 1, 1)
    }
    if (!(w in seen)) { seen[w] = 1; n++ }
  }
  for (w in seen) print w
}' | LC_ALL=C sort >big.txt
[ "$(wc -l <big.txt | tr -d ' ')" = 100000 ]
"$bin/buildlex$exe" --tiles english kwg big.txt big.kwg
"$bin/buildlex$exe" --tiles english kwg big.txt big-reordered.kwg --reordered
"$bin/buildlex$exe" --tiles english kwg big.txt big.kad --words alphagrams
"$bin/read$exe" --tiles english kwg big.kwg big.out
tr -d '\r' <big.out | cmp big.txt -
graphs=(words.kwg big.kwg big-reordered.kwg big.kad)
{ sha256sum "${graphs[@]}" 2>/dev/null || shasum -a 256 "${graphs[@]}"; } | cut -d ' ' -f 1 >"$out"
cat "$out"
