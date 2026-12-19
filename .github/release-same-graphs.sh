#!/usr/bin/env bash
set -e
head smoke/*
[ "$(ls smoke | wc -l)" = "$(ls dist | wc -l)" ]
[ "$(sha256sum smoke/* | cut -d ' ' -f 1 | sort -u | wc -l)" = 1 ]
