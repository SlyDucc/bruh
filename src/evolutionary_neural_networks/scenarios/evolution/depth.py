"""Propose one inherited layer for a qualified parent and mutate depth before ordinary gene noise."""

from dataclasses import dataclass

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing.config import add_residual_layers, layer_capacity, set_layer_count


def _trim(genomes: dict, depth: int) -> dict:
    """Keep the storage needed by the deepest surviving genome."""
    if depth == layer_capacity(genomes):
        return genomes
    if not depth:
        return {k: v for k, v in genomes.items() if k not in ("layer_count", "layer_gate", "layer_w")}
    count = depth - int("input_w" in genomes)
    return {
        **genomes,
        "layer_gate": genomes["layer_gate"][:, :count].clone(),
        "layer_w": genomes["layer_w"][:, :count].clone(),
    }


@dataclass(frozen=True)
class DepthTrial:
    """Identify the proposed child in the new population and its parent in the old one."""

    child: int
    parent: int
    capacity: int

    def control(self, genomes: dict) -> dict:
        """Replay the mutated population at the same shape with only the proposed layer removed."""
        count = genomes["layer_count"].clone()
        count[self.child] -= 1
        return set_layer_count(genomes, count)

    def discard(self, control: dict) -> dict:
        """Release storage reserved solely for a rejected proposal."""
        return _trim(control, self.capacity)


@dataclass
class DepthMutation:
    """Use the original population's eligibility mask to select at most one child for a trial."""

    p_add: float
    p_del: float
    eligible: list[bool] | None = None
    trial: DepthTrial | None = None

    def _candidate(self, draw, parent_indices) -> int | None:
        if self.eligible is None or not self.p_add:
            return None
        parents = parent_indices.tolist()
        draws = draw.tolist()
        choices = (i for i, p in enumerate(parents) if self.eligible[p] and draws[i] < self.p_add)
        return min(choices, key=draws.__getitem__, default=None)

    def __call__(self, key, elites, parents, parent_indices):
        self.trial = None
        if "node_mask" not in parents:
            return elites, parents
        capacity = layer_capacity(parents)
        if capacity > int("input_w" in elites) and "layer_count" in elites:
            capacity = int(elites["layer_count"].max())
            elites, parents = _trim(elites, capacity), _trim(parents, capacity)
        can_delete = capacity > 1 and self.p_del > 0
        if not can_delete and self.eligible is None:
            return elites, parents
        add, remove = rng.uniform(key, (2, len(parent_indices)))
        child = self._candidate(add, parent_indices)
        if child is None and not can_delete:
            return elites, parents

        needed = capacity
        if child is not None:
            self.trial = DepthTrial(len(elites["node_mask"]) + child, int(parent_indices[child]), capacity)
            if "layer_count" not in parents or int(parents["layer_count"][child]) == capacity:
                needed += 1
        elites = add_residual_layers(elites, needed, reserve=True)
        parents = add_residual_layers(parents, needed, reserve=True)
        count = parents["layer_count"]
        depth = count - ((remove < self.p_del) & (count > 1)).long()
        if child is not None:
            depth[child] = count[child] + 1
        return elites, set_layer_count(parents, depth)
