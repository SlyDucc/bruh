"""Tests that the route table in the HTTP APIs reference lists exactly the routes the viewer server handles.

The code side reads `viewer/server.py` with `ast`, not a regex or a running server. In `do_GET` and `do_POST`,
the handler picks a route by comparing a `.path` attribute (`url.path`, or `urlparse(self.path).path`) with
string constants using `==`, `!=`, or `in`. The test collects those constants per method. A syntax tree ignores
comments, docstrings, and line layout, so only a real comparison in a handler counts as a route. The doc side
reads the backticked paths in the `### Routes` table. A row with no backticked path is the static file row.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SERVER = ROOT / "src" / "evolutionary_neural_networks" / "viewer" / "server.py"
DOC = (ROOT / "docs" / "reference" / "http-apis.md").read_text(encoding="utf-8")
HANDLERS = {"do_GET": "GET", "do_POST": "POST"}


def _is_path(node: ast.expr) -> bool:
    """Return True for an attribute access named `path`, such as `url.path`."""
    return isinstance(node, ast.Attribute) and node.attr == "path"


def _constants(node: ast.expr) -> list[str]:
    """Return the string constants in a constant or a tuple of constants."""
    nodes = node.elts if isinstance(node, ast.Tuple) else [node]
    return [n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def _code_routes() -> set[tuple[str, str]]:
    """Return (method, path) for every path the handlers compare `.path` with."""
    routes = set()
    for node in ast.walk(ast.parse(SERVER.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.FunctionDef) or node.name not in HANDLERS:
            continue
        for compare in (n for n in ast.walk(node) if isinstance(n, ast.Compare)):
            if _is_path(compare.left) and isinstance(compare.ops[0], (ast.Eq, ast.NotEq, ast.In)):
                routes.update((HANDLERS[node.name], path) for path in _constants(compare.comparators[0]))
    return routes


def _doc_routes() -> set[tuple[str, str]]:
    """Return (method, path) for every backticked path in the `### Routes` table."""
    start = DOC.index("\n### Routes\n")
    section = DOC[start + 1 :].split("\n\n", 2)[1]
    routes = set()
    for line in section.splitlines()[2:]:
        method, path = [cell.strip() for cell in line.strip().strip("|").split("|")[:2]]
        routes.update((method, found) for found in re.findall(r"`(/[^`]*)`", path))
    return routes


def test_code_routes_are_found() -> None:
    """The AST scan finds the handler routes, so an empty scan cannot pass the comparison."""
    assert ("GET", "/api/state") in _code_routes() and ("POST", "/api/control") in _code_routes()


def test_http_doc_lists_exactly_the_server_routes() -> None:
    """Every route in `viewer/server.py` has a doc row and every doc row has a route in the code."""
    code, doc = _code_routes(), _doc_routes()
    undocumented = sorted(code - doc)
    assert not undocumented, f"http-apis.md omits routes in server.py: {undocumented}"
    unknown = sorted(doc - code)
    assert not unknown, f"http-apis.md lists routes that server.py does not handle: {unknown}"
