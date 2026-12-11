"""Dual-branch 1D CNN architecture for Kepler phase-folded light curves."""

from __future__ import annotations

import torch
import torch.nn as nn


class DualBranchExoplanetCNN(nn.Module):
    """Lightweight dual-branch 1D CNN consuming global (2001) and local (201) views."""

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()

        self.global_branch = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=5, stride=5),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=5, stride=5),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.global_avg = nn.AdaptiveAvgPool1d(8)
        self.global_max = nn.AdaptiveMaxPool1d(8)

        self.local_branch = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=3),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=3),
        )
        self.local_avg = nn.AdaptiveAvgPool1d(4)
        self.local_max = nn.AdaptiveMaxPool1d(4)

        merged_dim = (64 * 8 * 2) + (64 * 4 * 2)  # 1024 + 512 = 1536
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(merged_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, global_view: torch.Tensor, local_view: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits of shape (batch_size,)."""
        global_map = self.global_branch(global_view)
        global_feat = torch.cat(
            [self.global_avg(global_map), self.global_max(global_map)], dim=-1
        ).flatten(1)

        local_map = self.local_branch(local_view)
        local_feat = torch.cat([self.local_avg(local_map), self.local_max(local_map)], dim=-1).flatten(1)

        merged = torch.cat([global_feat, local_feat], dim=1)
        return self.head(merged).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
