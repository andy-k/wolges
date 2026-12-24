#!/usr/bin/env bash
# ./build-pgo.sh [--krt FILE] [--krt-build] CSW24.kwg CSW24.klv2
#
# A profile-guided build of leave for this machine, by hand only (CI and the
# release stay plain): an instrumented build, a training run on both arms (1000
# pairs each; the super board, 300 pairs; one thread), a pair between simmer
# players, a pair of players that solve each endgame, 1000 pairs picking
# pre-empty, and, given --krt, a rack table made from that klv (leave racks KLV
# KRT), one on the tables arm
# reading it (1000 pairs), and, given --krt-build, one on the tables arm making
# the rack table from that klv (1000 pairs), the profiles merged with rustup's llvm-profdata
# (rustup component add llvm-tools), then the final build. It writes only
# under target/, over the profiles an earlier run left in target/pgo-raw.

set -euo pipefail

krt=""
krt_build=""
args=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --krt)
      krt="${2:?--krt needs a rack table}"
      shift 2
      ;;
    --krt-build)
      krt_build=1
      shift
      ;;
    *)
      args+=("$1")
      shift
      ;;
  esac
done
if [ "${#args[@]}" -ne 2 ]; then
  echo "usage: ./build-pgo.sh [--krt FILE] [--krt-build] KWG KLV" >&2
  exit 2
fi
kwg="${args[0]}"
klv="${args[1]}"

host="$(rustc -vV | sed -n 's/^host: //p')"
profdata="$(rustc --print sysroot)/lib/rustlib/${host}/bin/llvm-profdata"
if [ ! -x "$profdata" ]; then
  echo "no llvm-profdata at ${profdata}: rustup component add llvm-tools" >&2
  exit 2
fi
raw="${PWD}/target/pgo-raw"
mkdir -p "$raw"
# the profiles of an earlier run, which the merge below would take in too
rm -f "$raw"/*.profraw "$raw/merged.profdata"

# RUSTFLAGS takes the place of .cargo/config.toml's rustflags, so
# target-cpu=native is written in beside the profile flags.
RUSTFLAGS="-C target-cpu=native -Cprofile-generate=${raw}" \
  cargo build --release --target-dir target/pgo-gen --bin leave
target/pgo-gen/release/leave --threads 1 compare "$kwg" "$klv" "$klv" 1000 --seed 1
target/pgo-gen/release/leave --threads 1 --preset super-english compare "$kwg" "$klv" "$klv" 300 --seed 1
target/pgo-gen/release/leave --threads 1 compare --lean "$kwg" "$klv" "$klv" 1000 --seed 1
target/pgo-gen/release/leave --threads 1 compare --p1-picker simmer --p2-picker simmer --p1-preempty-final "$kwg" "$klv" "$klv" 1 --seed 1
target/pgo-gen/release/leave --threads 1 compare --p1-endgame solve --p2-endgame solve "$kwg" "$klv" "$klv" 1 --seed 1
target/pgo-gen/release/leave --threads 1 compare --p1-preempty --p2-preempty "$kwg" "$klv" "$klv" 1000 --seed 1
if [ -n "$krt" ]; then
  target/pgo-gen/release/leave --threads 1 compare --krt "$krt" "$kwg" "$klv" "$klv" 1000 --seed 1
fi
if [ -n "$krt_build" ]; then
  target/pgo-gen/release/leave --threads 1 compare --krt-build "$kwg" "$klv" "$klv" 1000 --seed 1
fi
"$profdata" merge -o "${raw}/merged.profdata" "$raw"
RUSTFLAGS="-C target-cpu=native -Cprofile-use=${raw}/merged.profdata" \
  cargo build --release --target-dir target/pgo --bin leave
echo "built target/pgo/release/leave"
