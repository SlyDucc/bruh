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
_CHECKOUT = Path(__file__).resolve().parents[4]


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
        if _lock(stream, shared=False) is not False:
            return True
        time.sleep(0.05)
    return False


def _lock(stream, *, shared: bool) -> bool | None:
    """Take the lock of an open record, or return None when the computer or the file system has no locks.

    The system drops the lock when the process ends, also after a crash.
    """
    if fcntl is None:
        return None
    try:
        fcntl.flock(stream, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError:
        return None
    return True


def announce(directory: Path, record: dict):
    """Write the run record and return its open file. The run stays marked as active while that file is open."""
    path = directory / RECORD
    if path.is_symlink():
        raise FileExistsError(f"Run file is a symbolic link: {path}. Choose a different --out-dir.")
    directory.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+")
    if not _claim(stream):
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
        with index.open("a", errors="surrogateescape") as stream:
            stream.write(f"{directory.resolve()}\n")
    except OSError as err:  # The index only helps the viewer, so a read-only checkout must not stop training.
        print(f"The viewer index is not writable ({err}); the viewer finds this run only below its own runs/.")


def registered() -> list[Path]:
    """Return each announced run folder once, in the order of the first announcement."""
    index = _index()
    if index is None or not index.is_file():
        return []
    return [Path(line) for line in dict.fromkeys(index.read_text(errors="surrogateescape").splitlines()) if line]


def read(directory: Path) -> dict:
    """Return the run record of a folder, or an empty one when it is missing or damaged."""
    try:
        record = json.loads((directory / RECORD).read_text())
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def is_active(directory: Path) -> bool | None:
    """Return whether the process that announced this run is alive, or None when that is unknown.

    It is unknown for a copy from another computer, a damaged record, and a file system without locks.
    """
    path = directory / RECORD
    if fcntl is None or not path.is_file():
        return None
    with path.open() as stream:
        free = _lock(stream, shared=True)  # A network mount accepts only a shared lock on a file opened to read.
        if not free:
            return None if free is None else True
        return False if read(directory).get("computer") == _computer() else None
