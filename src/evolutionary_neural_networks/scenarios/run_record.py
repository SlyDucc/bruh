"""Announce a stage run on disk at its start, so that the viewer can list it and see if it still runs."""

import hashlib
import json
import os
import platform
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows has no advisory file locks.
    fcntl = None

RECORD = "run.json"
_CHECKOUT = Path(__file__).resolve().parents[3]


def _index() -> Path | None:
    """Return the file that lists the run folders of this checkout, or None without a checkout.

    It is not below runs/: a remote batch copies the runs/ folder of its computer over the local one.
    """
    if "ENN_RUN_INDEX" in os.environ:
        return Path(os.environ["ENN_RUN_INDEX"])
    return _CHECKOUT / ".cache/run-index.txt" if (_CHECKOUT / "experiments/evolve").is_dir() else None


def _computer() -> str:
    """Identify this computer without its name, because people share run folders."""
    return hashlib.sha256(platform.node().encode()).hexdigest()[:12]


def _claim(stream) -> bool:
    """Lock a new record. A viewer check holds the lock for an instant, so one refusal does not prove a second run."""
    for _ in range(20):
        if _lock(stream):
            return True
        time.sleep(0.05)
    return False


def _lock(stream) -> bool:
    """Take the lock of an open record. The system drops it when the process ends, also after a crash."""
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def announce(directory: Path, record: dict):
    """Write the run record and return its open file. The run stays marked as active while that file is open."""
    path = directory / RECORD
    if path.is_symlink():
        raise FileExistsError(f"Run file is a symbolic link: {path}. Choose a different --out-dir.")
    directory.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+")
    if fcntl is not None and not _claim(stream):
        stream.close()
        raise FileExistsError(f"Another run uses this folder: {directory}. Choose a different --out-dir.")
    stream.truncate(0)
    stream.write(json.dumps({**record, "computer": _computer()}) + "\n")
    stream.flush()
    _register(directory)
    return stream


def _register(directory: Path) -> None:
    index = _index()
    if index is None:
        return
    try:
        index.parent.mkdir(parents=True, exist_ok=True)
        with index.open("a") as stream:
            stream.write(f"{directory.resolve()}\n")
    except OSError as err:  # The index only helps the viewer, so a read-only checkout must not stop training.
        print(f"The viewer index is not writable ({err}); the viewer finds this run only below its own runs/.")


def registered() -> list[Path]:
    """Return each announced run folder once, in the order of the first announcement."""
    index = _index()
    if index is None or not index.is_file():
        return []
    return [Path(line) for line in dict.fromkeys(index.read_text().splitlines()) if line]


def is_active(directory: Path) -> bool | None:
    """Return whether the process that announced this run is alive, or None for a copy from another computer."""
    path = directory / RECORD
    if fcntl is None or not path.is_file():
        return None
    with path.open() as stream:
        if not _lock(stream):
            return True
        return False if json.load(stream).get("computer") == _computer() else None
