from __future__ import annotations

from pathlib import Path


def ensure_run_dir(root: str | Path, run_id: str) -> Path:
    if not run_id or run_id in {".", ".."} or "/" in run_id:
        raise ValueError("run_id must be a simple non-empty name")
    path = Path(root) / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path

