"""Contract tests for OKF frontmatter, section directories, and relative link integrity."""

import re
from datetime import datetime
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
        if not (target.endswith((".md", "/")) or not Path(target).suffix):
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


def test_all_relative_markdown_links_resolve() -> None:
    """Relative Markdown and directory links resolve to existing targets."""
    problems = []
    sources = [REPO / "README.md", REPO / "CONTRIBUTING.md", *sorted(DOCS.rglob("*.md"))]
    for source in sources:
        for raw in _link_targets(source):
            target = raw.split("#", 1)[0].strip()
            if not target or "://" in target or target.startswith(("/", "mailto:")):
                continue
            if not (target.endswith((".md", "/")) or not Path(target).suffix):
                continue
            destination = (source.parent / target).resolve()
            if not (destination.is_file() if target.endswith(".md") else destination.exists()):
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


# --- Hardening added by the 2026-12-15 documentation audit ---
# The link-resolution test above strips `#anchors`, so broken in-page and
# cross-file anchors pass silently. These checks close that gap and enforce the
# OKF `status` and date fields that the existing tests leave to convention.

STATUS_ENUM = {"active", "draft", "accepted", "proposed", "rejected", "superseded", "deprecated"}
_RFC3339 = "%Y-%m-%dT%H:%M:%SZ"
_ISO_DATE = "%Y-%m-%d"
_FM_STRIP = re.compile(r"^---\n.*?\n---\n", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def _slugify(text: str) -> str:
    """Approximate the GitHub heading-anchor slug algorithm."""
    return re.sub(r"[^\w\s-]", "", text.strip().lower()).replace(" ", "-")


def _heading_slugs(path: Path) -> set:
    """Return the GitHub-style heading slugs present in a Markdown file."""
    text = _FM_STRIP.sub("", path.read_text(encoding="utf-8"), count=1)
    slugs = set()
    for line in text.splitlines():
        hm = HEADING_RE.match(line)
        if hm:
            slugs.add(_slugify(hm.group(2)))
    return slugs


def test_frontmatter_status_values_valid() -> None:
    """Every non-reserved doc that sets `status` uses an allowed OKF lifecycle value."""
    problems = []
    for path in _frontmatter_checked_files():
        status = _parse_frontmatter(path).get("status")
        if status and status not in STATUS_ENUM:
            problems.append(f"{path.relative_to(REPO)}: status '{status}' not in {sorted(STATUS_ENUM)}")
    assert problems == [], "\n" + "\n".join(problems)


def test_frontmatter_dates_well_formed() -> None:
    """`generated.at` and `stale_after` use RFC 3339 or YYYY-MM-DD dates."""
    problems = []
    for path in _frontmatter_checked_files():
        block = _frontmatter_block(path)
        stale = _parse_frontmatter(path).get("stale_after")
        if stale:
            try:
                datetime.strptime(stale, _ISO_DATE)
            except ValueError:
                problems.append(f"{path.relative_to(REPO)}: stale_after '{stale}' not YYYY-MM-DD")
        match = re.search(r"^\s+at:\s*\"?([^\"\n]+)\"?", block, re.MULTILINE)
        if match:
            at = match.group(1).strip().strip('"')
            try:
                datetime.strptime(at, _RFC3339)
            except ValueError:
                try:
                    datetime.strptime(at, _ISO_DATE)
                except ValueError:
                    problems.append(f"{path.relative_to(REPO)}: generated.at '{at}' not RFC 3339")
    assert problems == [], "\n" + "\n".join(problems)


def test_markdown_anchor_targets_exist() -> None:
    """Every `#anchor` in a Markdown link points to a real heading in the target doc."""
    sources = [REPO / "README.md", REPO / "CONTRIBUTING.md", REPO / "AGENTS.md", *sorted(DOCS.rglob("*.md"))]
    slugs = {p.resolve(): _heading_slugs(p) for p in sources if p.exists()}
    problems = []
    for source in sources:
        if not source.exists():
            continue
        for raw in _link_targets(source):
            if "#" not in raw:
                continue
            path_part, _, anchor = raw.partition("#")
            if not anchor or "://" in raw or raw.startswith(("mailto:", "/")):
                continue
            if path_part and not (path_part.endswith((".md", "/")) or not Path(path_part).suffix):
                continue
            target = source if not path_part else (source.parent / path_part).resolve()
            if target.is_dir():
                target = (target / "index.md").resolve()
            if not target.exists():
                continue  # the link-resolution test covers missing targets
            if _slugify(anchor) not in slugs.get(target, set()):
                problems.append(
                    f"{source.relative_to(REPO)}: anchor '#{anchor}' not found in {target.relative_to(REPO)}"
                )
    assert problems == [], "\n" + "\n".join(problems)
