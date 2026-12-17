"""Fail when the repository tracks experiment output, oversized files, or binaries outside test fixtures.

    python scripts/check_tracked_files.py             # check every file that git tracks
    python scripts/check_tracked_files.py PATH ...    # check only the named files (for a pre-commit hook)

Run outputs, checkpoints and measurement dumps belong in ignored folders (`runs/`, `experiments/results/`).
Small binary fixtures that tests load may live under `tests/`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 256 * 1024
SIZE_EXEMPT = frozenset({"uv.lock"})
OUTPUT_DIRS = ("runs/", "experiments/results/")
BINARY_DIRS = ("tests/",)
BINARY_SUFFIXES = frozenset(
    {".npz", ".npy", ".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".h5", ".hdf5", ".parquet", ".safetensors", ".msgpack"}
    | {".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".zst"}
    | {".so", ".dylib", ".dll", ".exe", ".bin", ".o", ".a", ".whl"}
    | {".mp4", ".webm", ".gif", ".avi", ".mov"}
)
SNIFF_BYTES = 8192


def is_binary(path: Path) -> bool:
    """Return True when the file has a binary suffix or a NUL byte in its first block."""
    if path.suffix.lower() in BINARY_SUFFIXES:
        return True
    with path.open("rb") as stream:
        return b"\0" in stream.read(SNIFF_BYTES)


def problems_for(name: str, root: Path | None = None) -> list[str]:
    """Return the rule violations for one repository-relative path under `root` (default: the repository)."""
    if name.startswith(OUTPUT_DIRS):
        return [f"{name}: run output; keep it in an ignored folder"]
    path = (root or ROOT) / name
    if not path.is_file() or path.is_symlink():
        return []
    found = []
    size = path.stat().st_size
    if size > MAX_BYTES and name not in SIZE_EXEMPT:
        found.append(f"{name}: {size:,} bytes is over the {MAX_BYTES:,} byte limit")
    if not name.startswith(BINARY_DIRS) and is_binary(path):
        found.append(f"{name}: binary file outside {', '.join(BINARY_DIRS)}")
    return found


def tracked_files(root: Path | None = None) -> list[str]:
    """Return every path that git tracks in the working tree."""
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root or ROOT, check=True, capture_output=True).stdout
    return [name for name in out.decode().split("\0") if name]


def main(argv: list[str] | None = None) -> int:
    """Check the named files, or every tracked file, and print each violation."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="repository-relative paths; default: all tracked files")
    args = parser.parse_args(argv)
    names = [Path(p).as_posix() for p in args.paths] or tracked_files()
    found = [line for name in names for line in problems_for(name)]
    for line in found:
        print(line, file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
