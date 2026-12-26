"""Record the installed sim API or compare it with an earlier snapshot."""

import argparse
import dataclasses
import importlib
import inspect
import json
import re
from pathlib import Path

import sim
from sim import step


def snapshot():
    package = sim.__name__
    root = Path(sim.__file__).parent
    result = {}
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        name = ".".join((package, *parts)).removesuffix(".__init__")
        module = importlib.import_module(name)
        public = {}
        for key, value in inspect.getmembers(module):
            if key.startswith("_") or not (inspect.isfunction(value) or inspect.isclass(value)):
                continue
            if not value.__module__.startswith(package):
                continue
            try:
                signature = inspect.signature(value)
            except ValueError:
                # Exception types with a built-in initializer have no Python signature.
                public[key] = {"type": value.__qualname__}
                continue
            # The default pass tuple includes process-specific function addresses.
            entry: dict[str, object] = {"signature": re.sub(r" at 0x[0-9a-f]+", "", str(signature))}
            if inspect.isclass(value) and dataclasses.is_dataclass(value):
                entry["fields"] = [[f.name, str(f.type), f.kw_only] for f in dataclasses.fields(value)]
            public[key] = entry
        if hasattr(module, "__all__"):
            public["__all__"] = sorted(module.__all__)
        result[name] = public
    result[step.__name__].update(
        DEFAULT_PASSES=[fn.__name__ for fn in step.DEFAULT_PASSES],
        DEFAULT_PASS_RATES=list(step.DEFAULT_PASS_RATES),
        CUDA_PASSES=list(step.CUDA_PASSES),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--against", type=Path, help="JSON from the reference package")
    args = parser.parse_args()
    current = snapshot()
    if args.against is None:
        print(json.dumps(current, sort_keys=True, indent=2))
        return
    reference = json.loads(args.against.read_text())
    changed = []
    for name, public in reference.items():
        if name not in current:
            changed.append(name)
            continue
        for key, expected in public.items():
            if current[name].get(key) != expected:
                changed.append(f"{name}.{key}")
    if changed:
        raise SystemExit("Changed or missing API entries\n" + "\n".join(changed))
    count = sum(isinstance(item, dict) for module in reference.values() for item in module.values())
    print(f"Matched {count} public functions and types across {len(reference)} modules")


if __name__ == "__main__":
    main()
