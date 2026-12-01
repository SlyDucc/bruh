# Knowledge bundle log

This file records chronological updates to the `docs/` Open Knowledge Format (`OKF` v0.2) bundle.

## 2026-11-30

- Created the repository from the general project template.
- Added the `MADR` template `0000`, ADR `0001` (documentation and STE linting), and ADR `0002` (source layout and code style).
- Configured Vale linting with ASD-STE100 rules (`.vale/styles/STE/`), Google style rules (`.vale/styles/Google/`), and the `Project` vocabulary.
- Added the reference list [Hebbian networks with global signaling: papers](reference/hebbian-global-signaling-papers.md).
- Added neuroplasticity and neurogenesis papers to the same reference list.
- Added draft ADR `0003`: first ideas and open options for Hebbian agents that grow, pay energy for their size, and live in a JaxLife world that gets harder.
- Added papers on energy cost of network size, environments that get harder, growing networks, Hebbian rules, and JAX tools to the reference list.
- Added the JaxLife web viewer (`evolutionary_neural_networks.viewer`) and [How to run the JaxLife viewer](how-to/run-the-jaxlife-viewer.md).
- Added JaxLife patch `0002`: children now copy the genome of the agent that reproduced, and each parameter array gets its own mutation noise. Added map zoom and pan to the viewer.
- Added papers on connection growth (NEAT, SET, Deep Rewiring, RigL) and credit assignment without backpropagation (GHL, feedback alignment, DFA, e-prop) to the reference list. Added the masked-connection idea, the current leaning for the first experiment, and GHL-based options to draft ADR `0003`.
