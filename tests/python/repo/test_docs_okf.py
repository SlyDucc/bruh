"""Contract tests for OKF frontmatter, section directories, and relative link integrity."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DOCS = REPO / "docs"
SECTION_DIRS = ("tutorials", "how-to", "reference", "explanation", "adr", "reports", "audit", "templates")
ALLOWED_TYPES = {"ADR", "Template", "Tutorial", "How-To", "Reference", "Explanation"}
RESERVED_NAMES = {"index.md", "log.md"}
ADR_TEMPLATE = DOCS / "adr" / "0000-adr-template.md"
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def _is_reserved(path: Path) -> bool:
    """Return True for index and log files that carry no section frontmatter contract."""
    return path.name in RESERVED_NAMES


def _parse_frontmatter(path: Path) -> dict:
    """Return the top-level YAML frontmatter mapping of a Markdown file, or an empty dict."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    fields = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return fields
        if line[:1] in (" ", "\t") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip().strip("\"'")
    return {}


def _frontmatter_checked_files() -> list:
    """List every non-reserved Markdown file under docs/ that must carry valid frontmatter."""
    files = []
    for path in sorted(DOCS.rglob("*.md")):
        if _is_reserved(path):
            continue
        if path == ADR_TEMPLATE and _parse_frontmatter(path).get("type") == "Template":
            continue
        files.append(path)
    return files


def _link_targets(path: Path) -> list:
    """Return the raw Markdown link targets written in a file."""
    return LINK_RE.findall(path.read_text(encoding="utf-8"))


def _resolved_local_links(path: Path) -> set:
    """Return the repo-relative paths that the local Markdown and directory links in a file resolve to."""
    resolved = set()
    for raw in _link_targets(path):
        target = raw.split("#", 1)[0].strip()
        if not target or "://" in target or target.startswith(("/", "mailto:")):
            continue
        if not target.endswith((".md", "/")):
            continue
        resolved.add((path.parent / target).resolve())
    return resolved


def test_all_non_reserved_docs_have_valid_okf_frontmatter() -> None:
    """Every non-reserved docs file starts with frontmatter carrying a type, title, and description."""
    problems = []
    for path in _frontmatter_checked_files():
        fields = _parse_frontmatter(path)
        rel = path.relative_to(REPO)
        if fields.get("type") not in ALLOWED_TYPES:
            problems.append(f"{rel}: type missing or not one of {sorted(ALLOWED_TYPES)}")
        for key in ("title", "description"):
            if not fields.get(key):
                problems.append(f"{rel}: {key} missing or empty")
    assert problems == [], "\n" + "\n".join(problems)


def test_root_docs_index_links_all_sections_and_log() -> None:
    """The hub links directly to section directories and to the useful guides."""
    linked = _resolved_local_links(DOCS / "index.md")
    expected = [DOCS / section for section in SECTION_DIRS if section != "templates"]
    expected.extend((DOCS / "templates/index.md", DOCS / "adr/index.md", DOCS / "log.md"))
    missing = [str(path.relative_to(REPO)) for path in expected if path.resolve() not in linked]
    assert missing == []


def test_no_redundant_section_indexes() -> None:
    """Only the ADR lifecycle and template selection guides need section indexes."""
    redundant = [
        section
        for section in SECTION_DIRS
        if section not in ("adr", "templates") and (DOCS / section / "index.md").exists()
    ]
    assert redundant == []


def test_all_relative_markdown_links_resolve() -> None:
    """Relative Markdown and directory links resolve to existing targets."""
    problems = []
    sources = [REPO / "README.md", REPO / "CONTRIBUTING.md", *sorted(DOCS.rglob("*.md"))]
    for source in sources:
        for raw in _link_targets(source):
            target = raw.split("#", 1)[0].strip()
            if not target or "://" in target or target.startswith(("/", "mailto:")):
                continue
            if not target.endswith((".md", "/")):
                continue
            destination = (source.parent / target).resolve()
            if not (destination.is_dir() if target.endswith("/") else destination.is_file()):
                problems.append(f"{source.relative_to(REPO)}: broken link {raw}")
    assert problems == [], "\n" + "\n".join(problems)


_LIVING_SECTIONS = ("tutorials", "how-to", "reference", "explanation")
_RESOURCE_RE = re.compile(r"^\s+resource:\s*(\S+)", re.MULTILINE)


def _frontmatter_block(path: Path) -> str:
    """Return the raw YAML frontmatter text between leading `---` markers, or empty string."""
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return ""
    parts = text.split("\n---\n", 1)
    return parts[0][4:] if len(parts) == 2 else ""


def test_living_docs_do_not_cite_superseded_adrs_as_sources() -> None:
    """Active living docs never list a superseded ADR in frontmatter `sources`."""
    superseded = {
        path.resolve() for path in (DOCS / "adr").glob("*.md") if _parse_frontmatter(path).get("status") == "superseded"
    }
    problems = []
    for section in _LIVING_SECTIONS:
        for path in sorted((DOCS / section).rglob("*.md")):
            if _is_reserved(path) or _parse_frontmatter(path).get("status") == "deprecated":
                continue
            for raw in _RESOURCE_RE.findall(_frontmatter_block(path)):
                res = raw.strip("\"'")
                if "://" in res:
                    continue
                if (path.parent / res).resolve() in superseded or (REPO / res).resolve() in superseded:
                    problems.append(f"{path.relative_to(REPO)}: cites superseded ADR {res}")
    assert problems == [], "\n" + "\n".join(problems)
