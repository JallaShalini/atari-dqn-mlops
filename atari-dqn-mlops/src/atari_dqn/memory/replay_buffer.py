from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Tuple

import numpy as np
import torch


@dataclass
class ReplayBufferConfig:
    capacity: int = 100000
    device: str = "cpu"


class ExperienceReplayBuffer:
    """
    Stores (state, action, reward, next_state, done)
    state shape: (4, 84, 84) float32 in [0,1]
    """

    def __init__(self, capacity: int = 100000, device: str = "cpu"):
        self.capacity = int(capacity)
        self.device = device

        self.buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self.buffer)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        # store float32 (DON'T convert to uint8)
        self.buffer.append(
            (
                state.astype(np.float32),
                int(action),
                float(reward),
                next_state.astype(np.float32),
                float(done),
            )
        )

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_np = np.stack(states, axis=0).astype(np.float32)       # (B,4,84,84)
        next_states_np = np.stack(next_states, axis=0).astype(np.float32)

        actions_np = np.array(actions, dtype=np.int64)
        rewards_np = np.array(rewards, dtype=np.float32)
        dones_np = np.array(dones, dtype=np.float32)

        states_t = torch.tensor(states_np, dtype=torch.float32, device=self.device)
        next_states_t = torch.tensor(next_states_np, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions_np, dtype=torch.int64, device=self.device)
        rewards_t = torch.tensor(rewards_np, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones_np, dtype=torch.float32, device=self.device)

        return states_t, actions_t, rewards_t, next_states_t, dones_t
