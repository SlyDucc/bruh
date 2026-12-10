"""The world editor frontend (ADR 0008 section 6, slice 1): module presence and the branch contract.

The editor is browser JavaScript with no test runner in this repo, so these checks pin the
contract the backend slice must keep matching: the edit-kind names, the three branch routes,
textContent-only DOM writes, and no manual agent steering control.
"""

import re

from evolutionary_neural_networks.dashboard import server as server_module

EDITOR = server_module.STATIC_DIR / "replay" / "editor"
KINDS = {"food", "erase", "agent_move", "agent_delete", "agent_energy", "agent_add", "ablation"}


def test_editor_modules_exist() -> None:
    for name in ("edits.js", "editor.js", "mount.js", "index.js"):
        assert (EDITOR / name).is_file(), name
    edits = (EDITOR / "edits.js").read_text()
    for kind in KINDS:
        assert f'"{kind}"' in edits, kind
    # If bench/edits.py is present (backend slice merged), every slice-1 frontend kind must be a
    # backend kind. Step 7 extends the backend with more kinds (poison, water, patch, predator, rules),
    # whose frontend lives in edits2.js, so equality no longer holds; the slice-1 kinds must still match.
    backend = server_module.STATIC_DIR.parents[0] / "bench" / "edits.py"
    if backend.is_file():
        from evolutionary_neural_networks.bench.edits import KINDS as BACKEND_KINDS

        assert KINDS <= BACKEND_KINDS


def test_editor_uses_branch_routes_and_text_content() -> None:
    editor = (EDITOR / "editor.js").read_text()
    mount = (EDITOR / "mount.js").read_text()
    for route in ("/replays/", "/branch", "/branches/", "/control", "/state"):
        assert route in editor, route
    assert '"apply_edits"' in editor
    assert "enn:branch-ready" in editor
    assert "branches/${encodeURIComponent(id)}/data" in mount
    # No innerHTML writes anywhere in the editor: data reaches the DOM through textContent only.
    for source in (editor, mount, (EDITOR / "edits.js").read_text()):
        assert not re.search(r"\.innerHTML\s*=", source)
    assert "textContent" in editor
    # No manual steering: the editor never sends agent actions, only world edits.
    assert not re.search(r"kind:\s*\"(steer|action|move_agent)\"", editor)


def test_editor_css_uses_tokens() -> None:
    css = (server_module.STATIC_DIR / "css" / "dashboard.css").read_text()
    editor_css = css[css.index("/* World editor") :]
    assert ".editor-mapwrap" in editor_css and ".editor-preview" in editor_css
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", editor_css)
    assert not re.search(r"font(?:-size)?:[^;]*\d+px", editor_css)
    assert "box-shadow" not in editor_css
