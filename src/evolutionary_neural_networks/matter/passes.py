"""Keep the old `matter.passes.<name>` import paths working (ADR 0030)."""

import sys
from types import ModuleType

from sim import fluids
from sim.biology import life
from sim.chemistry import fire, react
from sim.fluids import pressure
from sim.physics import charge, heat, moisture, move, support
from sim.signals import fields


def _public_names(name: str, package: ModuleType) -> ModuleType:
    """Return a plain module with the public names of a package.

    An alias to the package itself lets Python load a second copy of its
    submodules under the old path. A plain module makes that import fail.
    """
    module = ModuleType(f"{__name__}.{name}", package.__doc__)
    vars(module).update({"__all__": package.__all__} | {public: getattr(package, public) for public in package.__all__})
    return module


_OLD_PATHS = {
    "charge": charge,
    "fields": fields,
    "fire": fire,
    "fluid": _public_names("fluid", fluids),
    "heat": heat,
    "life": _public_names("life", life),
    "moisture": moisture,
    "move": _public_names("move", move),
    "pressure": pressure,
    "react": react,
    "support": support,
}
globals().update(_OLD_PATHS)
sys.modules.update({f"{__name__}.{name}": module for name, module in _OLD_PATHS.items()})
