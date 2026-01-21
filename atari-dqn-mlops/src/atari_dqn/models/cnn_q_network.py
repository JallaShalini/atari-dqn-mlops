from __future__ import annotations

import torch
import torch.nn as nn


class CNNQNetwork(nn.Module):
    """
    DQN Paper Style CNN:

    Input:  (B, 4, 84, 84)
    Output: (B, n_actions)  -> raw Q-values

    Layers:
    Conv2d(4 -> 32, kernel=8, stride=4) + ReLU
    Conv2d(32 -> 64, kernel=4, stride=2) + ReLU
    Conv2d(64 -> 64, kernel=3, stride=1) + ReLU
    Flatten
    Linear -> 512 + ReLU
    Linear -> n_actions
    """

    def __init__(self, n_actions: int):
        super().__init__()
        self.n_actions = n_actions

        # CNN feature extractor (DQN paper style)
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels=4, out_channels=32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        # Compute the flattened size automatically using a dummy input
        with torch.no_grad():
            dummy = torch.zeros(1, 4, 84, 84)
            dummy_out = self.feature_extractor(dummy)
            self.flatten_dim = dummy_out.view(1, -1).shape[1]

        # Fully connected Q-value head
        self.q_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_dim, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
        x shape: (B, 4, 84, 84)
        returns: (B, n_actions)
        """
        features = self.feature_extractor(x)
        q_values = self.q_head(features)
        return q_values
