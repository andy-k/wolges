#!/usr/bin/env bash
set -eo pipefail
reg="${CARGO_HOME:-$HOME/.cargo}/registry/src"
std="$(rustc --print sysroot)/lib/rustlib/src/rust"
if [ "$RUNNER_OS" = Windows ]; then reg="$(cygpath -w "$reg")"; std="$(cygpath -w "$std")"; fi
hash="$(rustc -vV | sed -n 's/^commit-hash: //p')"
# rustc's remap does not reach the C a crate compiles (aws-lc's file
# names, which its asserts and errors hold): MSVC trims them itself
if [ "$RUNNER_OS" = Windows ]; then export CFLAGS="/d1trimfile:$reg\\"; fi
export RUSTFLAGS="-C target-cpu=$MATRIX_CPU $MATRIX_CRT --remap-path-prefix=$reg=/cargo --remap-path-prefix=$std=/rustc/$hash --remap-path-prefix=$GITHUB_WORKSPACE=/wolges"
cargo build --release --verbose --features shell --bin buildlex --bin read --bin leave --bin shell
