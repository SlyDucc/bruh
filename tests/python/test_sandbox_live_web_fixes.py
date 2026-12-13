"""Line-cap checks for the PR 73 live-sandbox web modules.

The node contract tests that lived here were deleted in T0 (mails 344 and 346): they always skip on machines
without node and gave no protection here. The non-node line-cap test below remains.
"""

from pathlib import Path

import pytest

import evolutionary_neural_networks

pytestmark = pytest.mark.xdist_group("world")

WEB = Path(evolutionary_neural_networks.__file__).parent / "web"


def test_owned_modules_exist_and_carry_headers() -> None:
    """Owned modules exist and carry header comments; caps live in check_code_size.py."""
    names = (
        "matter/playbar.js",
        "matter/playbar_controller.js",
        "matter/sandbox_edits.js",
        "matter/sandbox_live.js",
        "matter/sandbox_live_preview.js",
        "matter/sandbox_ui.js",
    )
    for name in names:
        assert (WEB / name).is_file(), name
    for name in ("matter/playbar_controller.js", "matter/sandbox_live_preview.js"):
        first = next(line for line in (WEB / name).read_text().splitlines() if line.strip())
        assert first.lstrip().startswith("//"), name
