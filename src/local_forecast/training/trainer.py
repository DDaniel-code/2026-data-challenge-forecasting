from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from ..features.history_lags import history_lag_channels
from ..features.reconstructed_target import reconstructed_history_channels
from ..ordering import canonicalize_panel
from ..utils.device import select_device
from ..utils.seed import set_global_seed


def make_neural_inputs(frame, schema, *, history_length: int = 72, forecast_length: int = 144):
    """Build target-free encoder and decoder inputs for training or inference."""
    history_rows, future_rows = [], []
    ordered = canonicalize_panel(frame, schema)
    for _, group in ordered.groupby(schema.entity_col, sort=False):
        history_frame = group.iloc[:history_length]
        history_matrix = history_frame[list(schema.observed_history_cols)].to_numpy(float)
        if schema.history_lag_derivations:
            lag_channels, _ = history_lag_channels(history_frame, schema)
            history_matrix = np.column_stack([history_matrix, lag_channels])
        if schema.history_target_reconstruction.enabled:
            reconstructed, _ = reconstructed_history_channels(history_frame, schema)
            history_matrix = np.column_stack([history_matrix, reconstructed])
        history_rows.append(history_matrix)
        future_rows.append(
            group[list(schema.known_future_cols)]
            .iloc[history_length : history_length + forecast_length]
            .to_numpy(float)
        )
    return np.stack(history_rows), np.stack(future_rows)


def make_neural_arrays(frame, schema, *, history_length: int = 72, forecast_length: int = 144):
    """Return training arrays; decoder inputs contain known covariates only."""
    history_rows, future_rows = make_neural_inputs(
        frame,
        schema,
        history_length=history_length,
        forecast_length=forecast_length,
    )
    targets = []
    ordered = canonicalize_panel(frame, schema)
    for _, group in ordered.groupby(schema.entity_col, sort=False):
        targets.append(
            group[schema.target_col].iloc[history_length : history_length + forecast_length].to_numpy(float)
        )
    return history_rows, future_rows, np.stack(targets)


def train_torch_trajectory(
    model,
    train_arrays,
    valid_arrays,
    *,
    epochs: int = 40,
    patience: int = 6,
    learning_rate: float = 1e-3,
    gradient_clip: float = 1.0,
    batch_size: int = 16,
    dataloader_workers: int = 0,
    seed: int = 42,
    checkpoint_path: str | Path | None = None,
):
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is optional; install with pip install -e '.[deep]'") from exc
    set_global_seed(seed)
    if not 1 <= int(batch_size) <= 32:
        raise ValueError("batch_size must be within 1..32")
    if not 0 <= int(dataloader_workers) <= 1:
        raise ValueError("dataloader_workers must be 0 or 1")
    device = select_device()
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.MSELoss()
    train_xh, train_xf, train_y = [torch.as_tensor(x, dtype=torch.float32) for x in train_arrays]
    valid_xh, valid_xf, valid_y = [torch.as_tensor(x, dtype=torch.float32) for x in valid_arrays]
    best_loss, best_state, stale = float("inf"), None, 0
    dataset = torch.utils.data.TensorDataset(train_xh, train_xf, train_y)
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=int(dataloader_workers),
        generator=generator,
    )
    for _ in range(int(epochs)):
        model.train()
        for batch_history, batch_future, batch_target in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_history.to(device), batch_future.to(device))
            loss = loss_fn(prediction, batch_target.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            valid_prediction = model(valid_xh.to(device), valid_xf.to(device))
            valid_loss = float(loss_fn(valid_prediction, valid_y.to(device)).cpu())
        if valid_loss < best_loss - 1e-8:
            best_loss = valid_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("neural training produced no checkpoint")
    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, path)
    return model, {"best_validation_mse": best_loss, "device": str(device)}
