from __future__ import annotations

import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path


def package_versions() -> dict[str, str]:
    result = {}
    for package in ("numpy", "pandas", "scikit-learn", "scipy", "PyYAML", "joblib", "torch", "lightgbm", "catboost"):
        try:
            result[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            result[package] = "not-installed"
    return result


class RunRecorder:
    def __init__(self, output_dir: str | Path, *, stage: str, seed: int):
        self.path = Path(output_dir)
        self.path.mkdir(parents=True, exist_ok=True)
        self.stage = stage
        self.seed = seed
        self.started = time.time()
        self.write_json("status.json", {"status": "running", "stage": stage})
        self.write_json(
            "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "packages": package_versions(),
            },
        )
        self.write_json("run_manifest.json", {"stage": stage, "seed": seed, "synthetic_only": True})

    def write_json(self, name: str, payload) -> None:
        (self.path / name).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def complete(self, **extra) -> None:
        self.write_json(
            "status.json",
            {"status": "complete", "stage": self.stage, "elapsed_seconds": time.time() - self.started, **extra},
        )

    def fail(self, message: str) -> None:
        self.write_json(
            "status.json",
            {"status": "failed", "stage": self.stage, "elapsed_seconds": time.time() - self.started, "error": message},
        )

