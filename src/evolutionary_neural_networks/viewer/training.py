"""Combine a local training queue with one switchable viewer simulation."""

import threading
from zipfile import BadZipFile

from evolutionary_neural_networks.viewer import joint
from evolutionary_neural_networks.viewer.metrics import read_rows
from evolutionary_neural_networks.viewer.replay import RecordedForaging, Replay
from evolutionary_neural_networks.viewer.runs import Runs, choices, integer


def _load_world(item, cmd, follow):
    index = cmd.get("index", 0)
    if item and item.get("recording"):
        return RecordedForaging(item, index)
    if item and item.get("joint"):
        return joint.load(item, index)
    if not item or item.get("checkpoint") is None:
        raise ValueError("No checkpoint available for that run")
    # The run can save a better genome after the last poll, so follow the generation in the file.
    return Replay(item, None if follow else cmd.get("generation"), index)


class TrainingViewer:
    """Keep the training children independent of the world playback thread."""

    def __init__(self, sim):
        self.sim = sim
        self.home = sim  # The editor or demo world. It waits, paused, while a training world is shown.
        self.runs = Runs()
        self.loading = threading.Lock()
        self.switch = threading.Lock()
        self.revision = 0
        self.unlimited = True
        self.listed = frozenset()  # Run folders of the last `runs` answer.

    def __getattr__(self, name):
        # The server offers the sandbox endpoints only while the current world has their methods.
        if name == "sim":  # Not set yet: without this, the lookup of `self.sim` calls this method without end.
            raise AttributeError(name)
        return getattr(self.sim, name)

    def start(self):
        self.sim.start()

    def stop(self, timeout=None):
        if self.sim is not self.home:
            self.sim.stop(timeout)
        self.home.stop(timeout)

    def info(self):
        with self.switch:
            return {
                **self.sim.info(),
                "training": True,
                "stages": choices(),
                "revision": self.revision,
                "replay": getattr(self.sim, "details", None),
            }

    def status(self):
        # The page merges each answer into the last one, so a world without an episode must say so.
        return {"episode_steps": None, **self.sim.status()}

    def state(self, version):
        return self.sim.state(version)

    def history(self, since):
        return self.sim.history(since)

    def control(self, cmd):
        action = cmd.get("action")
        try:
            if action == "runs":
                catalog = self.runs.catalog()
                self.listed = frozenset(catalog)
                return {
                    "runs": [{k: v for k, v in row.items() if k != "options"} for row in catalog.values()],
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
            if action == "leave_replay":
                return self._leave_replay()
            if action == "metrics":
                return self._metrics(cmd)
        except (OSError, BadZipFile, EOFError, KeyError, TypeError) as exc:
            raise ValueError(f"Training data unavailable: {exc}") from exc
        return self.sim.control(cmd)

    def _metrics(self, cmd):
        name = cmd.get("id")
        # Only a folder that the last `runs` answer listed is read, never a path from the page.
        # The page polls `runs` first, so this check does not scan the run folders a second time.
        if name not in self.listed:
            raise ValueError("No run with that name")
        return read_rows(name, integer(cmd.get("offset", 0), "offset", 0, 2**53))

    def _replay(self, cmd):
        if not self.loading.acquire(blocking=False):
            raise ValueError("Another world is loading")
        try:
            name = cmd.get("id")
            item = self.runs.catalog().get(name) if isinstance(name, str) else None
            follow = cmd.get("follow") is True
            sim = _load_world(item, cmd, follow)
            if follow and self.sim.status()["paused"]:  # Paused during the load: the person now studies the old world.
                return self.status()
            if self.sim is self.home:
                self.home.control({"action": "pause"})
            else:
                self.sim.stop(timeout=5)
            before = self.sim.status() if follow else None
            with self.switch:
                if item and not item.get("joint") and not item.get("recording"):
                    sim.unlimited = self.unlimited
                if before is not None:  # The page follows a run, so the new world plays on like the old one.
                    sim.control(
                        {"action": "set", "max_tps": before["max_tps"], "steps_per_tick": before["steps_per_tick"]}
                    )
                    sim.control({"action": "pause" if before["paused"] else "resume"})
                self.sim = sim
                self.revision += 1
                sim.start()
            return sim.status()
        finally:
            self.loading.release()

    def _leave_replay(self):
        if not self.loading.acquire(blocking=False):
            raise ValueError("Another world is loading")
        try:
            if self.sim is not self.home:
                self.sim.stop(timeout=5)
                with self.switch:
                    self.sim = self.home
                    self.revision += 1
            return self.status()
        finally:
            self.loading.release()
