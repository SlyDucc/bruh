"""Line-cap checks for the PR 73 live-sandbox web modules.

The node contract tests that lived here were deleted in T0 (mails 344 and 346): they always skip on machines
without node and gave no protection here. The non-node line-cap test below remains.
"""

from pathlib import Path

import evolutionary_neural_networks

WEB = Path(evolutionary_neural_networks.__file__).parent / "web"


def test_owned_modules_stay_under_line_caps() -> None:
    caps = {
        "matter/playbar.js": 220,
        "matter/playbar_controller.js": 400,
        "matter/sandbox_edits.js": 100,
        "matter/sandbox_live.js": 200,
        "matter/sandbox_live_preview.js": 400,
        "matter/sandbox_ui.js": 380,
    }
    for name, cap in caps.items():
        path = WEB / name
        assert path.is_file(), name
        assert len(path.read_text().splitlines()) < cap, name
    for name in ("matter/playbar_controller.js", "matter/sandbox_live_preview.js"):
        first = next(line for line in (WEB / name).read_text().splitlines() if line.strip())
        assert first.lstrip().startswith("//"), name
