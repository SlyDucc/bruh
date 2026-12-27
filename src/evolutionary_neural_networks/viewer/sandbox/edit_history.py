"""Undo and redo sandbox edits without a rewind of the simulation that ran after them."""

from collections import deque
from dataclasses import dataclass, field

import torch

from evolutionary_neural_networks.sim_adapter.cells import Cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.flow import refresh_flow

_FIELDS = ("material", "temp", "charge", "burn", "age", "dig_progress")


@dataclass(frozen=True)
class _Patch:
    """The cells that one edit changed, with their values before and after it."""

    index: tuple[torch.Tensor, ...]
    before: dict[str, torch.Tensor]
    after: dict[str, torch.Tensor]

    @classmethod
    def between(cls, before: Cells, after: Cells) -> "_Patch":
        pairs = {
            name: (getattr(before, name), getattr(after, name))
            for name in _FIELDS
            if getattr(before, name) is not getattr(after, name)  # An edit shares the fields that it does not touch.
        }
        if "material" in pairs and before.moisture is not None:
            # An edit leaves the moisture, but the next tick fits it to the new material and so can remove it.
            pairs["moisture"] = (before.moisture, after.moisture)
        changed = torch.zeros_like(before.material, dtype=torch.bool)
        for old, new in pairs.values():
            changed |= old != new
        index = changed.nonzero(as_tuple=True)
        return cls(
            index,
            {name: old[index] for name, (old, _) in pairs.items()},
            {name: new[index] for name, (_, new) in pairs.items()},
        )

    def write(self, cells: Cells, values: dict[str, torch.Tensor], chem: Chemistry) -> Cells:
        arrays = {}
        for name, value in values.items():
            array = getattr(cells, name).clone()
            if name == "moisture":  # A cell that keeps its material also keeps what the ticks did to its moisture.
                value = torch.where(self.before["material"] != self.after["material"], value, array[self.index])
            array[self.index] = value
            arrays[name] = array
        result = cells.replace(**arrays)
        return refresh_flow(result, chem, (result.material != cells.material) | (result.temp != cells.temp))


@dataclass
class _Entry:
    """One undo step. `before` and `after` give an exact restore while no simulation ran between or after its edits."""

    before: Cells | None
    after: Cells | None
    stroke: str | None
    patches: list[_Patch] = field(default_factory=list)

    def add(self, before: Cells, after: Cells) -> None:
        self.patches.append(_Patch.between(before, after))
        if self.after is before:
            self.after = after
        else:
            self.before = self.after = None

    def undo(self, cells: Cells, chem: Chemistry) -> Cells:
        if self.before is not None and cells is self.after:
            return self.before
        for patch in reversed(self.patches):
            cells = patch.write(cells, patch.before, chem)
        return cells

    def redo(self, cells: Cells, chem: Chemistry) -> Cells:
        if self.after is not None and cells is self.before:
            return self.after
        for patch in self.patches:
            cells = patch.write(cells, patch.after, chem)
        return cells


class EditHistory:
    """Keep the last edits. The edits of one pointer stroke are one step."""

    def __init__(self, limit: int = 32):
        self._done: deque[_Entry] = deque(maxlen=limit)
        self._undone: deque[_Entry] = deque(maxlen=limit)

    @property
    def undo_depth(self) -> int:
        return len(self._done)

    @property
    def redo_depth(self) -> int:
        return len(self._undone)

    def clear(self) -> None:
        self._done.clear()
        self._undone.clear()

    def record(self, before: Cells, after: Cells, stroke: str | None = None) -> None:
        self._undone.clear()
        if stroke is None or not self._done or self._done[-1].stroke != stroke:
            self._done.append(_Entry(before, before, stroke))
        self._done[-1].add(before, after)

    def undo(self, cells: Cells, chem: Chemistry) -> Cells:
        if not self._done:
            raise ValueError("nothing to undo")
        entry = self._done.pop()
        self._undone.append(entry)
        return entry.undo(cells, chem)

    def redo(self, cells: Cells, chem: Chemistry) -> Cells:
        if not self._undone:
            raise ValueError("nothing to redo")
        entry = self._undone.pop()
        self._done.append(entry)
        return entry.redo(cells, chem)
