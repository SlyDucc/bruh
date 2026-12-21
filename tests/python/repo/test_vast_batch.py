"""The vast.ai batch script against a stub `vastai`: stop signals end the rentals, and costs reach the ledger."""

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OFFERS = json.dumps([{"id": i, "dph_total": 0.2, "geolocation": "Test"} for i in (1, 2, 3)])
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _executable(path: Path, text: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + text)
    path.chmod(0o755)


@pytest.fixture
def box(tmp_path):
    """Return `(start, calls, ledger)` for a copy of the script whose boxes never leave the loading state."""
    remote, stubs, calls = tmp_path / "repo/scripts/remote", tmp_path / "bin", tmp_path / "calls"
    remote.mkdir(parents=True)
    stubs.mkdir()
    calls.touch()
    shutil.copy(REPO / "scripts/remote/vast_batch.sh", remote)
    (tmp_path / "x.tar.gz").touch()
    (tmp_path / "batch.txt").write_text("echo hi\n")
    _executable(remote / "pack.sh", f'echo "wrote {tmp_path}/x.tar.gz (1K)"\n')
    _executable(stubs / "sleep", "exec python3 -c 'import time; time.sleep(0.05)'\n")
    _executable(
        stubs / "vastai",
        f"""echo "$1 $2" >> {calls}
case "$1" in
    search) echo '{OFFERS}' ;;
    create) python3 -c "import time; time.sleep(${{CREATE_S:-0}})"; echo '{{"new_contract": 77}}' ;;
    show) echo '{{"actual_status": "loading"}}' ;;
esac
""",
    )

    def start(**env):
        path = f"{stubs}:{os.environ['PATH']}"
        command = ["bash", str(remote / "vast_batch.sh"), str(tmp_path / "batch.txt")]
        return subprocess.Popen(
            command, env={**os.environ, "PATH": path, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )

    return start, calls, tmp_path / "repo/runs/vast-ledger.md"


def _wait_for(calls: Path, name: str) -> None:
    deadline = time.monotonic() + 30
    while name not in calls.read_text():
        assert time.monotonic() < deadline, f"no {name} call"
        time.sleep(0.02)


@pytest.mark.parametrize(("sig", "code"), [(signal.SIGTERM, 143), (signal.SIGINT, 130)])
@pytest.mark.parametrize(("create_s", "seen"), [("0", "show instance"), ("0.5", "create instance")])
def test_stop_signal_destroys_the_box_and_rents_no_other(box, sig, code, create_s, seen):
    start, calls, ledger = box
    process = start(CREATE_S=create_s)
    _wait_for(calls, seen)
    process.send_signal(sig)
    output = process.communicate(timeout=30)[0].decode()
    assert process.returncode == code, output
    made = calls.read_text().splitlines()
    assert made.count("create instance") == made.count("destroy instance") == 1, output
    assert ledger.read_text().count("| 77 (Test") == 1


def test_failed_starts_try_three_offers_and_all_reach_the_ledger(box):
    start, calls, ledger = box
    process = start()
    output = process.communicate(timeout=60)[0].decode()
    assert process.returncode == 1, output
    made = calls.read_text().splitlines()
    assert made.count("create instance") == made.count("destroy instance") == 3
    assert ledger.read_text().count("| 77 (Test") == 3


def test_budget_counts_the_ledger_rows(box):
    start, calls, ledger = box
    ledger.parent.mkdir()
    ledger.write_text(
        "| Date | Box | Hours | Cost | Batch |\n| --- | --- | --- | --- | --- |\n| d | b | 20 | $4.90 | x |\n"
    )
    process = start()
    output = process.communicate(timeout=30)[0].decode()
    assert process.returncode == 3, output
    assert "create instance" not in calls.read_text()
