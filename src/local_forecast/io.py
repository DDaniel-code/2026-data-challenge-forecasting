from __future__ import annotations

from pathlib import Path

import pandas as pd


SUPPORTED_SUFFIXES = {".csv", ".parquet"}


def load_panel(data_path: str | Path) -> pd.DataFrame:
    """Load only an explicitly provided file; never discovers or scans directories."""
    path = Path(data_path).expanduser()
    if not path.is_absolute():
        raise ValueError("--data-path must be an explicit absolute file path")
    if not path.is_file():
        raise FileNotFoundError(f"panel file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"unsupported panel format {suffix!r}; use CSV or Parquet")
    if suffix == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def write_table(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        frame.to_parquet(path, index=False)
    elif path.suffix.lower() == ".csv":
        frame.to_csv(path, index=False)
    else:
        raise ValueError("output table must end in .csv or .parquet")

