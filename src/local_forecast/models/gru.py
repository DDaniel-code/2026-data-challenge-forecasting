from __future__ import annotations


def build_gru(history_features: int, future_features: int, hidden_dim: int = 48, dropout: float = 0.15):
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError("PyTorch is optional; install with pip install -e '.[deep]'") from exc

    class SmallGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.GRU(history_features, hidden_dim, batch_first=True)
            self.decoder = nn.Sequential(
                nn.Linear(hidden_dim + future_features, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, history, future):
            _, state = self.encoder(history)
            repeated = state[-1][:, None, :].expand(-1, future.shape[1], -1)
            return self.decoder(torch.cat([repeated, future], dim=-1)).squeeze(-1)

    return SmallGRU()

