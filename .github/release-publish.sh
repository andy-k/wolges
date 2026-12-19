#!/usr/bin/env bash
set -e
(cd dist && sha256sum -- *) >SHA256SUMS
mv SHA256SUMS dist/
cat dist/SHA256SUMS
tag="main-$GITHUB_SHA"
if gh release view "$tag" --repo "$GITHUB_REPOSITORY" >/dev/null 2>&1; then
  gh release upload "$tag" dist/* --repo "$GITHUB_REPOSITORY" --clobber
else
  gh release create "$tag" dist/* --repo "$GITHUB_REPOSITORY" --target "$GITHUB_SHA" --title "main at $GITHUB_SHA" --notes "$NOTES" --latest
fi
