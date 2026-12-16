"""Read the new per-generation history rows of one evolution run for the viewer charts."""

import json
import math
from pathlib import Path

# One poll reads at most this much. A longer history arrives over the next polls.
MAX_BYTES = 4 << 20


def _numbers(line):
    """Parse one history line and keep its finite numbers: the page parses strict JSON, which has no NaN.

    A line that is not a JSON object gives no row, so one damaged line does not stop the charts.
    """
    try:
        row = json.loads(line)
    except ValueError:
        return None
    if not isinstance(row, dict):
        return None
    return {k: v for k, v in row.items() if type(v) in (int, float) and math.isfinite(v)}


def read_rows(directory, offset=0):
    """Return the complete history rows from byte `offset`, with the range read.

    A stage script appends one line per generation, so a page that sends back `next`
    gets only new rows. `start` is 0 when the page must drop the rows it holds: on
    the first read, and when the file is now shorter than `offset`.
    """
    path = Path(directory) / "history.jsonl"
    if path.is_symlink() or not path.is_file():
        return {"rows": [], "start": 0, "next": 0}
    start = offset if offset <= path.stat().st_size else 0
    with path.open("rb") as stream:
        stream.seek(start)
        data = stream.read(MAX_BYTES)
    # A writer can be in the middle of the last line, so stop at the last newline.
    end = data.rfind(b"\n") + 1
    rows = [_numbers(line) for line in data[:end].splitlines()]
    return {"rows": [row for row in rows if row is not None], "start": start, "next": start + end}
