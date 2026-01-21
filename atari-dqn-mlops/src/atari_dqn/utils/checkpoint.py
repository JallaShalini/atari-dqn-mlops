# src/atari_dqn/utils/checkpoint.py

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(
    checkpoint_path: str | Path,
    step: int,
    epsilon: float,
    best_avg_reward: float,
    q_net: torch.nn.Module,
    target_net: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> None:
    """
    Save full training checkpoint:
    - step
    - epsilon
    - best_avg_reward
    - main model weights
    - target model weights
    - optimizer state
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "step": step,
        "epsilon": float(epsilon),
        "best_avg_reward": float(best_avg_reward),
        "q_net_state_dict": q_net.state_dict(),
        "target_net_state_dict": target_net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }

    torch.save(payload, checkpoint_path)


def load_checkpoint(
    checkpoint_path: str | Path,
    q_net: torch.nn.Module,
    target_net: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Loads checkpoint and restores:
    - q_net weights
    - target_net weights
    - optimizer state (optional)
    Returns metadata: step, epsilon, best_avg_reward
    """
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)

    q_net.load_state_dict(ckpt["q_net_state_dict"])
    target_net.load_state_dict(ckpt["target_net_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    return {
        "step": int(ckpt.get("step", 0)),
        "epsilon": float(ckpt.get("epsilon", 1.0)),
        "best_avg_reward": float(ckpt.get("best_avg_reward", -999999.0)),
    }


def checkpoint_exists(checkpoint_path: str | Path) -> bool:
    return Path(checkpoint_path).exists()
