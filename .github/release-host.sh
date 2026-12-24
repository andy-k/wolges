#!/usr/bin/env bash
set -eo pipefail
host="$(rustc -vV | sed -n 's/^host: //p')"
echo "$host"
[ "$host" = "$MATRIX_TARGET" ]
