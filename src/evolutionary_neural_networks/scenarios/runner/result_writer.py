"""Persist one stage run and record its original command and environment."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evolutionary_neural_networks.brains.genome_io import save_genome
from evolutionary_neural_networks.brains.io import BrainConfig
from evolutionary_neural_networks.scenarios.runner import run_record
from evolutionary_neural_networks.scenarios.runner.run_manifest import (
    capture_run_environment,
    complete_run_manifest,
    plain_arguments,
)


def _refuse_used(out_dir: Path) -> None:
    for name in ("history.jsonl", "best_genome.npz", "last_genome.npz", "population.npz", "summary.json"):
        path = out_dir / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Run file already exists: {path}. Choose a different --out-dir.")


def _reserve_history(out_dir: Path) -> Path:
    """Claim a fresh run before any checkpoint can replace existing results."""
    _refuse_used(out_dir)
    history = out_dir / "history.jsonl"
    # Two concurrent runs can both pass the checks. Only one can create history.
    history.touch(exist_ok=False)
    return history


class FileResultWriter:
    """Capture provenance before setup and claim the directory before the first generation."""

    def __init__(self, args, stage: str, argv=None):
        self.args = args
        self.stage = stage
        self.directory = None if args.no_write else Path(args.out_dir)
        self.environment = capture_run_environment(argv) if self.directory is not None else {}
        self.history: Path | None = None
        self._record = None  # Open while the run is active (see `run_record`).

    def announce(self) -> None:
        """Show the run to the viewer before setup, which can take minutes."""
        if self.directory is not None:
            _refuse_used(self.directory)
            record = {"stage": self.stage, "arguments": plain_arguments(self.args)}
            self._record = run_record.announce(self.directory, record)

    def reserve(self) -> None:
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.history = _reserve_history(self.directory)

    def append_row(self, row: dict) -> None:
        if self.history is not None:
            with self.history.open("a") as fh:
                fh.write(json.dumps(row) + "\n")

    def save_checkpoint(self, genome: dict, config: BrainConfig, metadata: dict) -> None:
        self._save("best_genome.npz", genome, config, metadata)

    def save_final(self, champion, genomes, config, metadata, state) -> None:
        """Publish the last evaluated champion and the population that produced it."""
        self._save("last_genome.npz", champion, config, metadata)
        self._save("population.npz", genomes, config, state)

    def _save(self, name, genome, config, metadata):
        if self.directory is not None:
            if hasattr(self.args, "grid"):
                arguments = complete_run_manifest(self.environment, self.args, config)["config"]["arguments"]
                metadata = {
                    **metadata,
                    "stage": self.stage,
                    "arguments": arguments,
                    "replay": self.environment["replay"],
                }
            # A reader or stop request can arrive while NumPy writes the new archive.
            with TemporaryDirectory(dir=self.directory) as tmp:
                path = save_genome(Path(tmp) / "checkpoint.npz", genome, config, metadata)
                path.replace(self.directory / name)

    def write_summary(self, summary: dict, config: BrainConfig) -> None:
        if self.directory is not None:
            manifest = complete_run_manifest(self.environment, self.args, config)
            data = {**summary, "manifest": manifest}
            (self.directory / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
