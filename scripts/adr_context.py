"""List the decisions that apply to planned repository paths or a working tree diff."""

import argparse
import os
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADR = ROOT / "docs/adr"


def metadata(file: Path) -> tuple[str, str]:
    """Read the two single-line OKF fields from the header, never the Markdown body."""
    lines = file.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        raise ValueError(f"{file}: missing frontmatter")
    fields = {}
    for line in lines[1:]:
        if line == "---":
            break
        key, _, value = line.partition(":")
        if key in {"status", "title"}:
            fields[key] = value.strip().strip("\"'")
    if not fields.get("title") or fields.get("status") not in {
        "accepted",
        "proposed",
        "rejected",
        "superseded",
    }:
        raise ValueError(f"{file}: missing title or invalid ADR status")
    return fields["status"], fields["title"]


def catalog():
    """Join scopes to numbered ADRs and flag missing or ambiguous entries."""
    scopes = tomllib.loads((ADR / "scopes.toml").read_text(encoding="utf-8"))
    routes = {}
    for group in ("paths", "conventions", "background"):
        for number, paths in scopes[group].items():
            if number in routes or not isinstance(paths, list):
                raise ValueError(f"Check scopes.toml entry for {number}")
            routes[number] = group, paths
    records = {}
    for file in sorted(ADR.glob("[0-9][0-9][0-9][0-9]-*.md")):
        number = file.name[:4]
        if number == "0000":
            continue
        if number in records:
            raise ValueError(f"Duplicate ADR number {number}")
        status, title = metadata(file)
        if status in {"accepted", "proposed"} and number not in routes:
            raise ValueError(f"Add ADR {number} to scopes.toml")
        group, paths = routes.pop(number, ("paths", []))
        records[number] = (file, title, status, group, paths)
    if routes:
        raise ValueError(f"Unknown ADRs in scopes.toml: {sorted(routes)}")
    return records


def changed_paths(base: str) -> list[str]:
    """Include both sides of renames and new files that Git does not ignore."""

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    revision = git("rev-parse", "--verify", "--end-of-options", base + "^{commit}").strip().decode()
    ancestor = git("merge-base", revision, "HEAD").strip().decode()
    changes = git("diff", "--no-renames", "--name-only", "-z", ancestor, "--")
    new = git("ls-files", "--others", "--exclude-standard", "-z")
    return [os.fsdecode(name) for name in (changes + new).split(b"\0") if name]


def render(paths: list[Path]) -> str:
    """Show each matching decision once, keeping proposals and background separate."""
    sections = {
        "Governing decisions": [],
        "Repository conventions": [],
        "Proposals (advisory)": [],
        "Background": [],
    }
    for file, title, status, group, scopes in catalog().values():
        if not any(path.is_relative_to(scope) for path in paths for scope in scopes):
            continue
        if status == "accepted":
            section = "Repository conventions" if group == "conventions" else "Governing decisions"
        elif status == "proposed":
            section = "Proposals (advisory)"
        elif status == "rejected" and group == "background":
            section = "Background"
        else:
            continue
        sections[section].append(f"  {title} [{status}]  {file.relative_to(ROOT)}")
    blocks = ["\n".join([name, *items]) for name, items in sections.items() if items]
    return "\n\n".join(blocks) or "No matching ADRs."


def main() -> None:
    """Accept repository-relative paths, including paths that do not yet exist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="repository-relative file or directory")
    parser.add_argument("--diff", metavar="BASE", help="include changes since the merge base with BASE")
    args = parser.parse_args()
    if not args.paths and not args.diff:
        parser.error("supply paths or --diff BASE")
    try:
        names = args.paths + (changed_paths(args.diff) if args.diff else [])
        paths = [Path(name) for name in names]
        if any(path.is_absolute() or ".." in path.parts or not path.parts for path in paths):
            parser.error("use repository-relative paths without '..'")
        print(render(paths))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
