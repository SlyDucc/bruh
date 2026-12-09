"""GPU memory and load, from nvidia-smi."""

from __future__ import annotations

import shutil
import subprocess

GPU_FIELDS = "name,memory.used,memory.total,utilization.gpu"


def gpu_status() -> dict | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        name, used, total, util = (x.strip() for x in out.splitlines()[0].split(","))
        return {"name": name, "memory_used_mb": int(used), "memory_total_mb": int(total), "utilization": int(util)}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
