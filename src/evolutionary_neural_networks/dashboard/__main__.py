"""Experiment dashboard: edit experiments, start and stop training runs, and watch their curves.

    python -m evolutionary_neural_networks.dashboard            # http://localhost:8090

Run it from the project root. Experiments are saved in experiments/, runs in runs/. Runs are separate
processes: they keep running when the dashboard stops, and a new dashboard finds them again.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from evolutionary_neural_networks.dashboard.experiments import Experiments
from evolutionary_neural_networks.dashboard.replays import ReplayJobs
from evolutionary_neural_networks.dashboard.runs import Runs
from evolutionary_neural_networks.dashboard.server import DashboardServer
from evolutionary_neural_networks.dashboard.viewer_proc import ViewerProcess


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1", help="loopback address to bind (127.0.0.1, localhost or ::1)")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--viewer-port", type=int, default=8091, help="port of the world viewer the dashboard starts")
    p.add_argument("--project", default=".", help="project root (default: the current directory)")
    args = p.parse_args(argv)

    project = pathlib.Path(args.project).resolve()
    if not (project / "pyproject.toml").exists():
        print(f"{project} is not the project root (no pyproject.toml); use --project", file=sys.stderr)
        return 2
    runs = Runs(project / "runs", project)
    experiments = Experiments(project / "experiments")
    try:
        viewer = ViewerProcess(project, project / "runs", args.viewer_port)
        server = DashboardServer(
            (args.host, args.port), project, runs, experiments, viewer, replays=ReplayJobs(project, project / "runs")
        )
    except ValueError as e:
        print(f"{e}. To use it from another computer, forward the port: ssh -L 8090:localhost:8090 <host>",
              file=sys.stderr)  # fmt: skip
        return 2
    print(f"Dashboard on http://{args.host}:{server.server_address[1]}  (experiments/, runs/ in {project})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        viewer.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
