#!/usr/bin/env bash
# Pack the committed code (HEAD) into a tarball for a remote GPU box. Uncommitted changes are not included.
# Usage: scripts/remote/pack.sh [path ...]   e.g. scripts/remote/pack.sh runs/es-grow-recruit-v1-dense-s0
# Each path (a run folder or a file) is added as-is, so a run can continue on the box. Output: dist/repo-<commit>.tar.gz
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
commit="$(git rev-parse --short HEAD)"
out="dist/repo-$commit.tar.gz"
mkdir -p dist
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "warning: uncommitted changes to tracked files are not packed (only HEAD $commit is)" >&2
fi
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
git archive --format=tar --prefix=repo/ HEAD > "$tmp/code.tar"
for run in "$@"; do
    [[ -e "$run" ]] || { echo "missing path: $run" >&2; exit 1; }
    tar --append -f "$tmp/code.tar" --transform 's,^,repo/,' "$run"
done
gzip -c "$tmp/code.tar" > "$out"
echo "wrote $out ($(du -h "$out" | cut -f1))"
