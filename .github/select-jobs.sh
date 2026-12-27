#!/usr/bin/env bash
# Print the CI job flags for the checked-out commit; when the diff base is unknown, select every job.
# The first parent of GitHub's merge commit is the target branch at merge time.
# An older event base SHA can include unrelated changes from that branch (issue 203).
# Tests: tests/python/repo/test_ci_scope.py.
set -euo pipefail
here="$(dirname "$0")"
all_jobs() { printf 'docs=true\ntest=true\npackage=true\n'; }

if [[ "${EVENT:-}" == pull_request ]]; then
  git rev-parse -q --verify 'HEAD^2^{commit}' >/dev/null || { all_jobs; exit 0; }
  base='HEAD^1'
elif [[ -n "${BASE:-}" ]] && git cat-file -e "${BASE}^{commit}" 2>/dev/null; then
  base="$BASE"
else
  all_jobs
  exit 0
fi
git diff --no-renames --name-only -z "$base" HEAD | bash "$here/check-scope.sh"
