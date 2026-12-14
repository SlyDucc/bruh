"""Persist one stage run and record its original command and environment."""

import json
from pathlib import Path

from evolutionary_neural_networks.brains.genome_io import save_genome
from evolutionary_neural_networks.brains.io import BrainConfig
from evolutionary_neural_networks.scenarios.run_manifest import capture_run_environment, complete_run_manifest


def _reserve_history(out_dir: Path) -> Path:
    """Claim a fresh run before any checkpoint can replace existing results."""
    history = out_dir / "history.jsonl"
    for path in (history, out_dir / "best_genome.npz", out_dir / "summary.json"):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Run file already exists: {path}. Choose a different --out-dir.")
    # Two concurrent runs can both pass the checks. Only one can create history.
    history.touch(exist_ok=False)
    return history


class FileResultWriter:
    """Capture provenance before setup and claim the directory before the first generation."""

    def __init__(self, args, argv=None):
        self.args = args
        self.directory = None if args.no_write else Path(args.out_dir)
        self.environment = capture_run_environment(argv) if self.directory is not None else {}
        self.history: Path | None = None

    def reserve(self) -> None:
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.history = _reserve_history(self.directory)

    def append_row(self, row: dict) -> None:
        if self.history is not None:
            with self.history.open("a") as fh:
                fh.write(json.dumps(row) + "\n")

    def save_checkpoint(self, genome: dict, config: BrainConfig, metadata: dict) -> None:
        if self.directory is not None:
            save_genome(self.directory / "best_genome.npz", genome, config, metadata)

    def write_summary(self, summary: dict, config: BrainConfig) -> None:
        if self.directory is not None:
            manifest = complete_run_manifest(self.environment, self.args, config)
            data = {**summary, "manifest": manifest}
            (self.directory / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
