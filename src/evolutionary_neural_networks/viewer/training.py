"""Combine a local training queue with one switchable viewer simulation."""

import threading
from zipfile import BadZipFile

from evolutionary_neural_networks.viewer.metrics import read_rows
from evolutionary_neural_networks.viewer.replay import Replay
from evolutionary_neural_networks.viewer.runs import Runs, integer


class TrainingViewer:
    """Keep the training children independent of the world playback thread."""

    def __init__(self, sim):
        self.sim = sim
        self.runs = Runs()
        self.loading = threading.Lock()
        self.switch = threading.Lock()
        self.revision = 0
        self.unlimited = True

    def __getattr__(self, name):
        # The server offers the sandbox endpoints only while the current world has their methods.
        return getattr(self.sim, name)

    def start(self):
        self.sim.start()

    def stop(self, timeout=None):
        self.sim.stop(timeout)

    def info(self):
        with self.switch:
            return {
                **self.sim.info(),
                "training": True,
                "revision": self.revision,
                "replay": getattr(self.sim, "details", None),
            }

    def status(self):
        return self.sim.status()

    def state(self, version):
        return self.sim.state(version)

    def history(self, since):
        return self.sim.history(since)

    def control(self, cmd):
        action = cmd.get("action")
        try:
            if action == "runs":
                items = self.runs.catalog().values()
                return {
                    "runs": [{k: v for k, v in row.items() if k != "options"} for row in items],
                    "revision": self.revision,
                    "unlimited": self.unlimited,
                }
            if action == "unlimited":
                enabled = cmd.get("enabled")
                if not isinstance(enabled, bool):
                    raise ValueError("enabled must be a boolean")
                with self.switch:
                    self.unlimited = enabled
                    if isinstance(self.sim, Replay):
                        self.sim.unlimited = enabled
                return {"unlimited": enabled}
            if action == "train":
                return self.runs.launch(cmd)
            if action == "stop_training":
                return self.runs.cancel(cmd.get("id"))
            if action == "replay":
                return self._replay(cmd)
            if action == "metrics":
                return self._metrics(cmd)
        except (OSError, BadZipFile, EOFError, KeyError, TypeError) as exc:
            raise ValueError(f"Training data unavailable: {exc}") from exc
        return self.sim.control(cmd)

    def _metrics(self, cmd):
        name = cmd.get("id")
        # Only a folder that `discover` found is read, never a path from the page.
        if not isinstance(name, str) or name not in self.runs.catalog():
            raise ValueError("No run with that name")
        return read_rows(name, integer(cmd.get("offset", 0), "offset", 0, 2**53))

    def _replay(self, cmd):
        if not self.loading.acquire(blocking=False):
            raise ValueError("Another world is loading")
        try:
            name = cmd.get("id")
            item = self.runs.catalog().get(name) if isinstance(name, str) else None
            if not item or item.get("checkpoint") is None:
                raise ValueError("No checkpoint available for that run")
            sim = Replay(item, cmd.get("generation", item["checkpoint"]), cmd.get("index", 0))
            self.sim.stop()
            with self.switch:
                sim.unlimited = self.unlimited
                self.sim = sim
                self.revision += 1
                sim.start()
            return sim.status()
        finally:
            self.loading.release()
