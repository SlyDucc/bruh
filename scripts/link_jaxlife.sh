#!/usr/bin/env bash
# Put vendor/jaxlife/src on the venv import path with a .pth file, so `import world.world` works.
# Usage: scripts/link_jaxlife.sh [python]   (default: .venv/bin/python)
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
py="${1:-$root/.venv/bin/python}"
src="$root/vendor/jaxlife/src"
[[ -d "$src" ]] || { echo "missing $src: clone JaxLife into vendor/jaxlife first" >&2; exit 1; }
site="$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$src" > "$site/jaxlife.pth"
echo "wrote $site/jaxlife.pth"
