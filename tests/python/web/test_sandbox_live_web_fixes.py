"""File and header checks for the PR 73 live-sandbox web modules.

The node contract tests that lived here were deleted: they always skip on machines
without node and gave no protection here. The non-node file and header test below remains.
"""

from pathlib import Path

import evolutionary_neural_networks

WEB = Path(evolutionary_neural_networks.__file__).parent / "web"


def test_owned_modules_exist_and_carry_headers() -> None:
    """Owned modules exist and carry header comments."""
    names = (
        "matter/playbar.js",
        "matter/playbar_controller.js",
        "matter/sandbox/edits.js",
        "matter/sandbox/live.js",
        "matter/sandbox/live_preview.js",
        "matter/sandbox/ui.js",
    )
    for name in names:
        assert (WEB / name).is_file(), name
    for name in ("matter/playbar_controller.js", "matter/sandbox/live_preview.js"):
        first = next(line for line in (WEB / name).read_text().splitlines() if line.strip())
        assert first.lstrip().startswith("//"), name
