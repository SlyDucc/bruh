"""Contract tests for the tracked-file checker: no run output, no oversized files, binaries only in tests."""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location("check_tracked_files", REPO / "scripts" / "check_tracked_files.py")
CHECK = importlib.util.module_from_spec(_SPEC)
sys.modules["check_tracked_files"] = CHECK
_SPEC.loader.exec_module(CHECK)


def test_repository_tracks_no_forbidden_files() -> None:
    """Every tracked file passes the size, binary and output-folder rules."""
    problems = [line for name in CHECK.tracked_files() for line in CHECK.problems_for(name)]
    assert problems == [], "\n" + "\n".join(problems)


def test_rules_flag_each_violation(tmp_path: Path) -> None:
    """The checker flags run output, oversized files and binaries outside tests, and allows test fixtures."""
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src/big.json").write_text("x" * (CHECK.MAX_BYTES + 1))
    (tmp_path / "src/blob.dat").write_bytes(b"a\0b")
    (tmp_path / "src/genome.npz").write_bytes(b"PK")
    (tmp_path / "src/ok.py").write_text("print(1)\n")
    (tmp_path / "tests/golden.npz").write_bytes(b"PK\0")
    flagged = {
        name: CHECK.problems_for(name, tmp_path)
        for name in ("src/big.json", "src/blob.dat", "src/genome.npz", "src/ok.py", "tests/golden.npz")
    }
    assert all(flagged[name] for name in ("src/big.json", "src/blob.dat", "src/genome.npz"))
    assert flagged["src/ok.py"] == flagged["tests/golden.npz"] == []
    assert CHECK.problems_for("experiments/results/run/summary.json", tmp_path)
    assert CHECK.problems_for("runs/stage1/history.jsonl", tmp_path)


def test_cli_exit_status(tmp_path: Path, monkeypatch) -> None:
    """The command exits 1 for a violation and 0 for a clean path."""
    monkeypatch.setattr(CHECK, "ROOT", tmp_path)
    (tmp_path / "README.md").write_text("ok\n")
    (tmp_path / "blob.dat").write_bytes(b"a\0b")
    assert CHECK.main(["runs/x.json"]) == 1
    assert CHECK.main(["blob.dat"]) == 1
    assert CHECK.main(["README.md"]) == 0
