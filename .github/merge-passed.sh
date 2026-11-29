#!/usr/bin/env bash
# a commit has passed when this workflow has a successful run for a push of
# it, or when it is a merge of two parents, its tree is the second one's, and
# both parents have passed, down the first parents as far as that goes; the
# build is skipped when this commit is such a merge, and in any other case, or
# one this cannot tell, it runs
set -uo pipefail

declare -A seen
workflow=

# the two parents of a merge whose tree is its second parent's
merge() {
  local info tree a b more btree
  info="$(git log -1 --format='%T %P' "$1")" || return 1
  read -r tree a b more <<<"$info"
  [ -n "$b" ] || { printf '%s is not a merge\n' "$1" >&2; return 1; }
  [ -z "$more" ] || { printf '%s has more than two parents\n' "$1" >&2; return 1; }
  btree="$(git log -1 --format=%T "$b")" || return 1
  [ -n "$tree" ] && [ "$tree" = "$btree" ] ||
    { printf 'the tree of %s is not its second parent'"'"'s\n' "$1" >&2; return 1; }
  printf '%s %s\n' "$a" "$b"
}

# the successful push runs of this workflow for a commit
runs() {
  SHA="$1" WORKFLOW="$workflow" gh api --paginate \
    "repos/$GITHUB_REPOSITORY/actions/runs?head_sha=$1&status=success&event=push" \
    --jq '.workflow_runs[] | select(.workflow_id == (env.WORKFLOW | tonumber)
      and .head_sha == env.SHA and .event == "push"
      and .status == "completed" and .conclusion == "success") | .html_url'
}

passed() {
  local c="$1" verdict=no r ab a b x
  local -a chain=()
  while :; do
    case "${seen[$c]-}" in
      yes) verdict=yes; break ;;
      no) break ;;
    esac
    r="$(runs "$c")" || { printf 'the runs of %s cannot be read\n' "$c"; break; }
    if [ -n "$r" ]; then
      printf '%s passed: %s\n' "$c" "$r"
      seen["$c"]=yes
      verdict=yes
      break
    fi
    ab="$(merge "$c")" || { seen["$c"]=no; break; }
    read -r a b <<<"$ab"
    printf '%s has no successful push run, and it is a merge holding its second parent'"'"'s tree\n' "$c"
    chain+=("$c")
    passed "$b" || break
    c="$a"
  done
  for x in "${chain[@]}"; do seen["$x"]="$verdict"; done
  [ "$verdict" = yes ]
}

decide() {
  local ab a b
  ab="$(merge "$GITHUB_SHA")" || return 1
  read -r a b <<<"$ab"
  workflow="$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID" --jq .workflow_id)" || return 1
  case "$workflow" in '' | *[!0-9]*) printf 'no workflow id: %s\n' "$workflow"; return 1 ;; esac
  passed "$b" && passed "$a"
}

if decide; then
  printf 'the build is skipped\n'
  printf 'passed=true\n' >>"$GITHUB_OUTPUT"
else
  printf 'the build runs\n'
fi
