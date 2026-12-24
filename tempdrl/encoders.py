from __future__ import annotations

import torch
from torch import nn


class TemporalEncoder(nn.Module):
    def __init__(self, input_features: int = 7, window_size: int = 32,
                 embedding_dim: int = 64, heads: int = 8, layers: int = 2,
                 positional: bool = True, pooling: str = "last",
                 dropout: float = 0.1):
        super().__init__()
        if pooling not in {"last", "query", "mean"}:
            raise ValueError("pooling must be last, query, or mean")
        self.positional = positional
        self.pooling = pooling
        self.window_size = window_size
        self.input_projection = nn.Linear(input_features, embedding_dim)
        if positional:
            position = torch.arange(window_size).unsqueeze(1).float()
            angle = position / (10000 ** (torch.arange(0, embedding_dim, 2).float()
                                          / embedding_dim))
            pe = torch.zeros(window_size, embedding_dim)
            pe[:, 0::2] = torch.sin(angle)
            pe[:, 1::2] = torch.cos(angle[:, :pe[:, 1::2].shape[1]])
            self.register_buffer("position_encoding", pe)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=heads, dim_feedforward=embedding_dim * 4,
            dropout=dropout, batch_first=True, activation="relu", norm_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.query = nn.Parameter(torch.zeros(1, 1, embedding_dim)) if pooling == "query" else None
        self.query_attention = nn.MultiheadAttention(
            embedding_dim, heads, batch_first=True
        ) if pooling == "query" else None
        self.output_dim = embedding_dim

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(windows)
        if self.positional:
            x = x + self.position_encoding[:x.shape[1]]
        x = self.transformer(x)
        if self.pooling == "last":
            return x[:, -1]
        if self.pooling == "mean":
            return x.mean(dim=1)
        query = self.query.expand(x.shape[0], -1, -1)
        pooled, _ = self.query_attention(query, x, x)
        return pooled.squeeze(1)


class FlattenMLP(nn.Module):
    def __init__(self, input_features: int, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_features, 256), nn.ReLU(),
            nn.Linear(256, output_dim), nn.ReLU(),
        )
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

