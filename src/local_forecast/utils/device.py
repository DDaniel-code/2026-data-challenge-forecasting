from __future__ import annotations

import os


def select_device():
    try:
        import torch
    except ImportError:
        return "cpu"
    if os.environ.get("LOCAL_FORECAST_FORCE_CPU") == "1":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name() -> str:
    return str(select_device())
