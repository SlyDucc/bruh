"""Process helpers for the dashboard: what is running (Linux /proc) and how to start a detached process."""

from __future__ import annotations

import os
import pathlib
import subprocess

_BOOT_TIME = None


def process_start(pid: int) -> float | None:
    """Unix time when process pid started (Linux /proc), or None."""
    global _BOOT_TIME
    try:
        if _BOOT_TIME is None:
            line = next(x for x in pathlib.Path("/proc/stat").read_text().splitlines() if x.startswith("btime "))
            _BOOT_TIME = float(line.split()[1])
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
        ticks = int(stat.rsplit(")", 1)[1].split()[19])  # field 22: start time in clock ticks after boot
        return _BOOT_TIME + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, StopIteration, IndexError):
        return None


def process_alive(pid, not_after: float | None, module: str) -> bool:
    """True if pid is a running `python -m <module>` process that started no later than `not_after` (Unix time).

    The time check rejects a reused pid: a new process with an old run's pid started after that run
    recorded the pid.
    """
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0 or not_after is None:
        return False
    try:
        cmd = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    if module.encode() not in cmd:
        return False
    started = process_start(pid)
    return started is not None and started <= not_after + 1.0


def live_outs(module: str, flag: str = "--out") -> set[pathlib.Path]:
    """The directories (resolved) that running `-m <module>` processes write to, from their `flag` (Linux /proc)."""
    out = set()
    for proc in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            cmd = [a.decode(errors="replace") for a in (proc / "cmdline").read_bytes().split(b"\0")]
            if module not in cmd:
                continue
            arg = next((cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a == flag), None)
            arg = arg or next((a.removeprefix(f"{flag}=") for a in cmd if a.startswith(f"{flag}=")), None)
            if arg:
                out.add(((proc / "cwd").resolve() / arg).resolve())
        except OSError:
            continue
    return out


def spawn_detached(argv: list[str], cwd: pathlib.Path, env: dict, log_path: pathlib.Path) -> subprocess.Popen:
    """Starts argv in its own session, with its output appended to log_path."""
    log = open(log_path, "ab")  # noqa: SIM115 - handed to the child process
    try:
        return subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # keeps running if the dashboard stops; Ctrl+C there does not reach it
        )
    finally:
        log.close()
