"""Experiments: saved option sets in experiments/*.json. An experiment is {"name", "description", "options"}."""

from __future__ import annotations

import pathlib

from evolutionary_neural_networks.dashboard import options as opts
from evolutionary_neural_networks.dashboard.files import check_name, read_json, write_json


class Experiments:
    def __init__(self, root: pathlib.Path):
        self.root = root

    def _path(self, name: str) -> pathlib.Path:
        return self.root / f"{check_name(name)}.json"

    def list(self) -> list[dict]:
        if not self.root.is_dir():
            return []
        out = []
        for path in sorted(self.root.glob("*.json")):
            data = read_json(path)
            if isinstance(data, dict) and data.get("name") == path.stem:
                out.append(data)
        return out

    def get(self, name: str) -> dict:
        data = read_json(self._path(name))
        if not isinstance(data, dict):
            raise KeyError(name)
        return data

    def save(self, name: str, description: str, options: dict, project: pathlib.Path, old_name: str | None = None):
        """Saves an experiment; with old_name, saves it under a new name and removes the old file. Returns it.

        Refuses to replace a different experiment with the same name.
        """
        path = self._path(name)
        data = {"name": name, "description": str(description or ""), "options": opts.clean(options, project)}
        if old_name != name and path.exists():
            raise ValueError(f"an experiment named {name!r} already exists")
        self.root.mkdir(parents=True, exist_ok=True)
        write_json(path, data)
        if old_name and old_name != name:
            self._path(old_name).unlink(missing_ok=True)
        return data

    def delete(self, name: str) -> None:
        self._path(name).unlink(missing_ok=True)
