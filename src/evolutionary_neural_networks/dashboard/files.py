"""Small file helpers for the dashboard: run and experiment names, JSON files, and JSON-lines logs."""

from __future__ import annotations

import json
import os
import pathlib
import re

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


def check_name(name) -> str:
    if not isinstance(name, str) or not NAME.match(name):
        raise ValueError("names use letters, digits, '.', '_' and '-' (at most 80, not starting with a symbol)")
    return name


def read_json(path: pathlib.Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def write_json(path: pathlib.Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def jsonl(path: pathlib.Path, tail_bytes: int | None = None) -> list[dict]:
    """Rows of a JSON-lines file (only the last tail_bytes if given; a cut first line is skipped)."""
    try:
        with open(path, "rb") as f:
            if tail_bytes is not None:
                size = f.seek(0, os.SEEK_END)
                f.seek(max(0, size - tail_bytes))
                if size > tail_bytes:
                    f.readline()
            data = f.read()
    except OSError:
        return []
    rows = []
    for line in data.decode(errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # a line the trainer is still writing
    return rows


class JsonlTail:
    """Reads a growing metrics.jsonl incrementally: all event rows and the newest data row."""

    def __init__(self):
        self.offset = 0
        self.buf = b""
        self.events: list[dict] = []
        self.last_line = b""

    def update(self, path: pathlib.Path) -> None:
        try:
            size = path.stat().st_size
        except OSError:
            return
        if size < self.offset:  # the file was replaced: start again
            self.__init__()
        if size == self.offset:
            return
        with open(path, "rb") as f:
            f.seek(self.offset)
            data = f.read(size - self.offset)
        self.offset += len(data)
        lines = (self.buf + data).split(b"\n")
        self.buf = lines.pop()  # a line the trainer is still writing
        for line in lines:
            if b'"event"' in line:
                try:
                    self.events.append(json.loads(line))
                except ValueError:
                    continue
            elif line.strip():
                self.last_line = line

    def last(self) -> dict | None:
        try:
            return json.loads(self.last_line) if self.last_line else None
        except ValueError:
            return None


def rewind(rows: list[dict]) -> list[dict]:
    """Rows in step order. A run continued from an older snapshot logs some steps again; the newer rows win."""
    out: list[dict] = []
    for r in rows:
        while out and out[-1]["step"] >= r["step"]:
            out.pop()
        out.append(r)
    return out


def snapshot_step(path: pathlib.Path) -> int:
    try:
        return int(path.stem.removeprefix("step"))
    except ValueError:
        return -1


def snapshots(d: pathlib.Path) -> list[pathlib.Path]:
    """The snapshot files of run directory d, oldest step first."""
    return sorted((d / "snapshots").glob("step*.pkl"), key=snapshot_step) if (d / "snapshots").is_dir() else []


def tail_text(path: pathlib.Path, lines: int) -> str:
    """The last `lines` lines of a log file (read from its last 64 KiB), or "" if it cannot be read."""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - 64 * 1024))
            text = f.read().decode(errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])
