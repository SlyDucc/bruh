"""Evolve genomes by direct selection in an arena benchmark (es/search.py).

    python -m evolutionary_neural_networks.es --genomes runs/best-mem-mut01-s2-1M/genomes.npz --generations 300
    python -m evolutionary_neural_networks.es --snapshot runs/X/snapshots/step01000000.pkl
    python -m evolutionary_neural_networks.es                       # fresh Hebbian genomes in the food world

Each generation scores every genome alone in the arena on --seeds new training seeds, keeps the --elites best,
and fills the population with their mutated children. Every --bench-every generations, the --bench-top best
genomes get validation scores on held-out validation seeds, and the elites go to <out>/genomes.npz (read it with
snapshot.load_genomes, or start a new search from it). At the end of the search, the final --bench-top genomes
are scored once on the benchmark seeds 0..bench_seeds-1. <out>/log.jsonl has one row for each generation.
"""

from __future__ import annotations

import sys

from evolutionary_neural_networks.es.cli import first_generation as first_generation
from evolutionary_neural_networks.es.cli import initial_population as initial_population
from evolutionary_neural_networks.es.cli import parse_args as parse_args
from evolutionary_neural_networks.es.cli import resume_state as resume_state
from evolutionary_neural_networks.es.cli import source_config as source_config
from evolutionary_neural_networks.es.cli import source_params as source_params
from evolutionary_neural_networks.es.run_mixed import _run_mixed as _run_mixed
from evolutionary_neural_networks.es.run_single import _finite as _finite
from evolutionary_neural_networks.es.run_single import _fmt as _fmt
from evolutionary_neural_networks.es.run_single import _ref_food as _ref_food
from evolutionary_neural_networks.es.run_single import _skill as _skill
from evolutionary_neural_networks.es.runner import main as main

if __name__ == "__main__":
    sys.exit(main())
