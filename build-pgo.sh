#!/usr/bin/env bash
# ./build-pgo.sh [--krt FILE] [--krt-build] [--batch FILE] CSW24.kwg CSW24.klv2
#
# A profile-guided build of leave and endgame for this machine, by hand only
# (CI and the release stay plain): an instrumented build of both, a training
# run of leave on both arms (1000 pairs each; the super board, 300 pairs; one
# thread), a pair between simmer players, a pair of players that solve each
# endgame, 1000 pairs picking pre-empty, and, given --krt, a rack table made
# from that klv (leave racks KLV KRT), one on the tables arm reading it (1000
# pairs), and, given --krt-build, one on the tables arm making the rack table
# from that klv (1000 pairs); a training run of endgame on one pre-endgame,
# and, given --batch, on each position of that file (endgame --batch); each
# binary's profiles merged with rustup's llvm-profdata (rustup component add
# llvm-tools), then the final build of each. It writes only under target/, over
# the profiles an earlier run left in target/pgo-raw.

set -euo pipefail

krt=""
krt_build=""
batch=""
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
    --batch)
      batch="${2:?--batch needs a file of positions}"
      shift 2
      ;;
    *)
      args+=("$1")
      shift
      ;;
  esac
done
if [ "${#args[@]}" -ne 2 ]; then
  echo "usage: ./build-pgo.sh [--krt FILE] [--krt-build] [--batch FILE] KWG KLV" >&2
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
rm -f "$raw"/*.profraw "$raw"/*.profdata

# RUSTFLAGS takes the place of .cargo/config.toml's rustflags, so
# target-cpu=native is written in beside the profile flags.
RUSTFLAGS="-C target-cpu=native -Cprofile-generate=${raw}" \
  cargo build --release --target-dir target/pgo-gen --bin leave --bin endgame
export LLVM_PROFILE_FILE="${raw}/leave-%m_%p.profraw"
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
export LLVM_PROFILE_FILE="${raw}/endgame-%m_%p.profraw"
target/pgo-gen/release/endgame --threads 1 --kwg "$kwg" --fen "12G2/1T9MI2/1A9OE2/1R9T3/1D8JIVY1/1I3C3DAE3/1V3L2WAIRUA1/Pe1MOUFLON2HEN/U1BO1N1AX6/D1EN1K1U7/GRIOT2D3B3/E1NA2QAT2L2Z/2GO3bOISERIE/5FIL3W2T/2CHEATERS4A" --rack PSN
if [ -n "$batch" ]; then
  target/pgo-gen/release/endgame --threads 1 --kwg "$kwg" --batch "$batch"
fi
unset LLVM_PROFILE_FILE
"$profdata" merge -o "${raw}/leave.profdata" "$raw"/leave-*.profraw
"$profdata" merge -o "${raw}/endgame.profdata" "$raw"/endgame-*.profraw
RUSTFLAGS="-C target-cpu=native -Cprofile-use=${raw}/leave.profdata" \
  cargo build --release --target-dir target/pgo --bin leave
RUSTFLAGS="-C target-cpu=native -Cprofile-use=${raw}/endgame.profdata" \
  cargo build --release --target-dir target/pgo-endgame --bin endgame
echo "built target/pgo/release/leave and target/pgo-endgame/release/endgame"
