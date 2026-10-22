#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from local_forecast.io import write_table
from local_forecast.synthetic import generate_synthetic_panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a non-confidential synthetic panel")
    parser.add_argument("--output", default="data/synthetic/panel.csv")
    parser.add_argument("--entities", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = Path(args.output)
    if "private" in output.parts:
        raise ValueError("synthetic generator refuses private output paths")
    frame = generate_synthetic_panel(n_entities=args.entities, seed=args.seed)
    write_table(frame, output)
    print(f"stage=generate_synthetic status=success entities={args.entities} rows={len(frame)}")


if __name__ == "__main__":
    main()

