from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from atari_dqn.agents.dqn_agent import DQNAgent, DQNAgentConfig


def load_dqn_model(checkpoint_path: str | Path, use_minimal_actions: bool = False) -> Optional[torch.nn.Module]:
    """
    Safe model loading for FastAPI inference.
    Always loads on CPU.
    Uses correct number of actions (3 if minimal actions, else 6).
    """

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        print(f"Model checkpoint not found: {checkpoint_path}")
        return None

    device = "cpu"

    # Dummy config (values don't matter for inference)
    dummy_cfg = DQNAgentConfig(
        gamma=0.99,
        lr=1e-4,
        batch_size=32,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay_steps=100000,
        gradient_clip_norm=10.0,
    )

    # Fix action size mismatch
    n_actions = 3 if use_minimal_actions else 6

    agent = DQNAgent(n_actions=n_actions, device=device, cfg=dummy_cfg)

    ckpt = torch.load(checkpoint_path, map_location=device)

    agent.q_net.load_state_dict(ckpt["q_net_state_dict"])
    agent.q_net.eval()

    print(f"Loaded model from: {checkpoint_path} | n_actions={n_actions}")
    return agent.q_net
