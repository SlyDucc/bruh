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
# The file `box` holds the label while box 77 is rented. CREATE and DESTROY choose a failure.
VASTAI = """[[ "$1" != --retry ]] || {{ echo "retry $2" >> {calls}; shift 2; }}
echo "$1 $2" >> {calls}
case "$1 $2" in
    "search offers") echo "criteria $3" >> {calls}; echo '{offers}' ;;
    "create instance")
        echo "image ${{*:4}}" >> {calls}
        [[ -z "${{CREATE_S:-}}" ]] || python3 -c "import time; time.sleep($CREATE_S)"
        while [[ "$1" != --label ]]; do shift; done
        echo "label $2" >> {calls}
        [[ -n "${{CREATE:-}}" && "$CREATE" != rented ]] || echo "$2" > {box}
        [[ "${{CREATE:-}}" != refused ]] || {{ echo "Failed with error 400: no such ask" >&2; exit 1; }}
        [[ -z "${{CREATE:-}}" ]] || {{ echo "server error"; exit 1; }}
        echo '{{"new_contract": 77}}' ;;
    "show instance")
        state="${{STATUS:-loading}}"
        if [[ "$state" == running && $(grep -c '^show instance$' {calls}) -le 2 ]]; then state=loading; fi
        echo '{{"actual_status": "'"$state"'", "ssh_host": "box", "ssh_port": 22}}' ;;
    "show instances")
        [[ -f {box} ]] && echo "[{{\\"id\\": 77, \\"label\\": \\"$(cat {box})\\"}}]" || echo "[]" ;;
    "destroy instance")
        [[ -z "${{DESTROY_S:-}}" ]] || python3 -c "import time; time.sleep($DESTROY_S)"
        [[ -z "${{DESTROY:-}}" ]] || {{ echo "server error"; exit 0; }}
        mv {box} {box}.gone && echo "destroying instance 77." ;;
esac
"""
# The remote tools act on the folder `home`, not on a box. `ssh` and `tmux` start a new shell for their last argument.
SHELL = 'exec bash -c "${!#}"\n'
REMOTE = {
    "cmake": "",
    "g++": "",
    "nvcc": "",
    "ssh": 'export HOME={home}; cd; [[ "${!#}" == "tar "* ]] || ' + SHELL,
    "tmux": SHELL,
    "scp": "",
    "rsync": 'cp -r {home}/repo/runs/. "${!#}"\n',
}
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
    # Run every status poll without waiting. Signal tests inject delays in create or destroy.
    (stubs / "sleep").symlink_to(shutil.which("true"))
    _executable(stubs / "vastai", VASTAI.format(calls=calls, box=tmp_path / "box", offers=OFFERS))

    def start(stdout=subprocess.PIPE, **env):
        """Start the script in its own process group, as an interactive shell does."""
        path = f"{stubs}:{os.environ['PATH']}"
        command = ["bash", str(remote / "vast_batch.sh"), str(tmp_path / "batch.txt")]
        return subprocess.Popen(
            command,
            env={**os.environ, "PATH": path, **env},
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    return start, calls, tmp_path / "repo/runs/vast-ledger.md"


def _wait_for(calls: Path, name: str) -> None:
    deadline = time.monotonic() + 30
    while name not in calls.read_text():
        assert time.monotonic() < deadline, f"no {name} call"
        time.sleep(0.02)


@pytest.mark.parametrize(
    ("sig", "code"), [(signal.SIGTERM, 143), (signal.SIGINT, 130), (signal.SIGHUP, 129), (signal.SIGQUIT, 131)]
)
@pytest.mark.parametrize(("create_s", "seen"), [("0", "show instance"), ("0.5", "create instance")])
def test_stop_signal_destroys_the_box_and_rents_no_other(box, sig, code, create_s, seen):
    start, calls, ledger = box
    process = start(CREATE_S=create_s)
    _wait_for(calls, seen)
    os.killpg(process.pid, sig)
    output = process.communicate(timeout=30)[0].decode()
    assert process.returncode == code, output
    made = calls.read_text().splitlines()
    assert made.count("create instance") == made.count("destroy instance") == 1, output
    assert ledger.read_text().count("| 77 (Test") == 1


def test_a_second_ctrl_c_during_the_cleanup_changes_nothing(box):
    start, calls, ledger = box
    process = start(DESTROY_S="0.5")
    _wait_for(calls, "show instance")
    os.killpg(process.pid, signal.SIGINT)
    _wait_for(calls, "destroy instance")
    for _ in range(8):
        os.killpg(process.pid, signal.SIGINT)
        time.sleep(0.1)
    output = process.communicate(timeout=30)[0].decode()
    assert process.returncode == 130, output
    assert calls.read_text().count("create instance") == 1
    assert ledger.read_text().count("| 77 (Test") == 1


def test_ctrl_c_held_down_from_the_rental_on_leaks_nothing(box, tmp_path):
    """A signal can also arrive between the start of the cleanup subshell and its trap."""
    start, calls, ledger = box
    with open(tmp_path / "output", "w") as output:
        process = start(stdout=output, CREATE_S="0.1")
    _wait_for(calls, "create instance")
    while process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        time.sleep(0.002)
    made = calls.read_text().splitlines()
    assert made.count("create instance") == made.count("destroy instance") == 1, (tmp_path / "output").read_text()
    assert ledger.read_text().count("| 77 (Test") == 1


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGHUP])
def test_a_closed_output_does_not_stop_the_cleanup(box, sig):
    """`| tee log` ends on Ctrl+C before the script does, and a closed terminal rejects each message."""
    start, calls, ledger = box
    process = start()
    _wait_for(calls, "show instance")
    process.stdout.close()
    os.killpg(process.pid, sig)
    process.wait(timeout=30)
    assert calls.read_text().count("destroy instance") == 1
    assert ledger.read_text().count("| 77 (Test") == 1


def test_a_box_from_a_failed_create_is_found_by_its_label(box):
    start, calls, _ = box
    process = start(CREATE="rented")
    _wait_for(calls, "show instance\n")
    os.killpg(process.pid, signal.SIGTERM)
    output = process.communicate(timeout=30)[0].decode()
    assert calls.read_text().count("destroy instance") == 1, output


@pytest.mark.parametrize(("create", "message"), [("refused", "no box was rented"), ("unclear", "CHECK BY HAND")])
def test_a_failed_create_stops_and_says_if_a_box_can_exist(box, create, message):
    start, calls, _ = box
    process = start(CREATE=create)
    output = process.communicate(timeout=60)[0].decode()
    assert process.returncode == 1 and message in output, output
    made = calls.read_text().splitlines()
    assert made.count("create instance") == made.count("retry 1") == 1
    label = next(line for line in made if line.startswith("label ")).removeprefix("label ")
    last = output.strip().splitlines()[-1]
    assert message in last and (label in last) == (create == "unclear")


def test_a_failed_destroy_retries_and_rents_no_other_box(box):
    start, calls, ledger = box
    process = start(DESTROY="fails")
    output = process.communicate(timeout=60)[0].decode()
    assert process.returncode == 1 and "DESTROY FAILED: make sure that 77 is gone" in output, output
    made = calls.read_text().splitlines()
    assert (made.count("create instance"), made.count("destroy instance")) == (1, 5)
    assert ledger.read_text().count("| 77 (Test") == 1


def test_failed_starts_try_three_offers_and_all_reach_the_ledger(box):
    start, calls, ledger = box
    process = start()
    output = process.communicate(timeout=60)[0].decode()
    assert process.returncode == 1, output
    made = calls.read_text().splitlines()
    assert made.count("create instance") == made.count("destroy instance") == 3
    assert made.count("show instance") == 3 * 32
    assert len({line for line in made if line.startswith("label ")}) == 3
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


def test_commands_reach_the_box_unchanged(box, tmp_path):
    """A batch line passes through three shells, and only the last one may expand it."""
    start, calls, ledger = box
    home, stubs = tmp_path / "home", tmp_path / "bin"
    (home / "repo").mkdir(parents=True)
    for name, text in REMOTE.items():
        _executable(stubs / name, text.replace("{home}", str(home)))
    lines = [
        'for s in 1 2; do echo "seed $s costs \\$5 it\'s `echo ok`"; done',
        "echo $PYTORCH_ALLOC_CONF; exit 3",
    ]
    (tmp_path / "batch.txt").write_text("# two runs\n" + "\n".join(lines) + "\n")
    process = start(STATUS="running")
    output = process.communicate(timeout=60)[0].decode()
    assert process.returncode == 0, output
    assert calls.read_text().splitlines().count("show instance") == 3
    criteria = next(line for line in calls.read_text().splitlines() if line.startswith("criteria "))
    assert "gpu_name=RTX_5080" in criteria and "cuda_vers>=12.9" in criteria
    request = next(line for line in calls.read_text().splitlines() if line.startswith("image "))
    assert "nvidia/cuda:12.9.1-devel-ubuntu24.04" in request and "build-essential cmake" in request
    logs = [(ledger.parent / f"batch-j{i}.log").read_text().splitlines() for i in range(2)]
    assert logs[0] == ["seed 1 costs $5 it's ok", "seed 2 costs $5 it's ok", "EXIT 0"]
    assert logs[1] == ["per_process_memory_fraction:0.45", "EXIT 3"]


def test_remote_setup_checks_the_cuda_installation(tmp_path):
    remote = tmp_path / "scripts/remote"
    remote.mkdir(parents=True)
    setup = shutil.copy(REPO / "scripts/remote/setup.sh", remote)
    stubs = tmp_path / ".venv/bin"
    stubs.mkdir(parents=True)
    _executable(stubs / "nvcc", "")
    _executable(stubs / "uv", 'echo "uv $*" >> calls')
    _executable(stubs / "python", 'echo "python $*" >> calls')
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "CUDACXX": "nvcc"}
    subprocess.run(["bash", str(setup)], env=env, check=True)
    install, check = (tmp_path / "calls").read_text().splitlines()
    assert install.startswith("uv sync --locked ")
    assert "--extra cuda" in install and "--extra dev" in install
    assert "-Ccmake.define.SIM_ENABLE_CUDA=ON" in install
    assert check == "python scripts/check_sim_install.py --device cuda"
