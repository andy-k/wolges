#!/usr/bin/env bash
set -e
printf 'stem=wolges-%s-%s\n' \
  "$(TZ=UTC0 git log -1 --format=%cd --date=format-local:%Y%m%dT%H%M%SZ)" \
  "$(git rev-parse --short HEAD)" >>"$GITHUB_OUTPUT"
