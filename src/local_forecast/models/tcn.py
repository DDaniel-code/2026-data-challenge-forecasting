from __future__ import annotations


def build_tcn(history_features: int, future_features: int, hidden_dim: int = 48, dropout: float = 0.15):
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError("PyTorch is optional; install with pip install -e '.[deep]'") from exc

    class SmallTCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv1d(history_features, hidden_dim, 3, padding=2, dilation=1),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Conv1d(hidden_dim, hidden_dim, 3, padding=4, dilation=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.decoder = nn.Sequential(
                nn.Linear(hidden_dim + future_features, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, history, future):
            state = self.encoder(history.transpose(1, 2)).squeeze(-1)
            repeated = state[:, None, :].expand(-1, future.shape[1], -1)
            return self.decoder(torch.cat([repeated, future], dim=-1)).squeeze(-1)

    return SmallTCN()

