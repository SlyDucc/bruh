#!/usr/bin/env bash
# Classify a NUL-delimited git diff. Unknown paths require every check.
set -euo pipefail
docs=false
test=false
package=false
while IFS= read -r -d '' path; do
  case "$path" in
    README.md|AGENTS.md|CONTRIBUTING.md|docs/*.md) docs=true ;;
    # Issue and pull request templates: no job reads them.
    .github/ISSUE_TEMPLATE/*|.github/pull_request_template.md) ;;
    # Repository and documentation tests: the lint job runs them when the CPU suite is skipped.
    tests/python/repo/*) ;;
    tests/*) test=true ;;
    src/*|experiments/*|scripts/*) test=true; package=true ;;
    *) docs=true; test=true; package=true ;;
  esac
done
echo "docs=$docs"
echo "test=$test"
echo "package=$package"
