from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from atari_dqn.models.cnn_q_network import CNNQNetwork


@dataclass
class DQNAgentConfig:
    gamma: float = 0.99
    lr: float = 1e-4
    batch_size: int = 32

    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 1_000_000

    gradient_clip_norm: float = 10.0


class DQNAgent:
    """
    Main brain of DQN:
    - main Q network
    - target Q network
    - epsilon greedy policy
    - TD targets
    - Huber loss + Adam optimizer
    """

    def __init__(self, n_actions: int, device: str, cfg: DQNAgentConfig):
        self.n_actions = n_actions
        self.device = device
        self.cfg = cfg

        # Main network
        self.q_net = CNNQNetwork(n_actions).to(self.device)

        # Target network
        self.target_net = CNNQNetwork(n_actions).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.cfg.lr)

        # Loss function (Huber)
        self.loss_fn = nn.SmoothL1Loss()

    def get_epsilon(self, step: int) -> float:
        """
        Linear epsilon decay.
        """
        frac = min(step / self.cfg.epsilon_decay_steps, 1.0)
        epsilon = self.cfg.epsilon_start + frac * (
            self.cfg.epsilon_end - self.cfg.epsilon_start
        )
        return float(epsilon)

    @torch.no_grad()
    def select_action(self, state: np.ndarray, step: int) -> Tuple[int, float]:
        """
        Epsilon greedy policy.
        """
        epsilon = self.get_epsilon(step)

        if np.random.rand() < epsilon:
            return int(np.random.randint(0, self.n_actions)), epsilon

        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_values = self.q_net(state_t)
        action = int(torch.argmax(q_values, dim=1).item())
        return action, epsilon

    @torch.no_grad()
    def compute_td_target(
        self,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
    ) -> torch.Tensor:
        """
        TD target = r + gamma * max(Q_target(next_state)) * (1-done)
        """
        next_q = self.target_net(next_states)
        max_next_q = torch.max(next_q, dim=1)[0]
        targets = rewards + self.cfg.gamma * max_next_q * (1.0 - dones)
        return targets

    def train_step(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
    ) -> Tuple[float, float]:
        """
        One training step:
        compute Q(s,a)
        compute TD target
        compute huber loss
        backward + optimizer step

        returns: (loss, avg_q)
        """
        # Q(s, ·)
        q_values = self.q_net(states)

        # Q(s,a)
        q_sa = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # TD target
        targets = self.compute_td_target(rewards, next_states, dones)

        # Loss
        loss = self.loss_fn(q_sa, targets)

        # Backprop
        self.optimizer.zero_grad()
        loss.backward()

        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.gradient_clip_norm)

        self.optimizer.step()

        avg_q = float(q_sa.mean().item())
        return float(loss.item()), avg_q

    def update_target(self) -> None:
        """
        Copy main network weights to target network.
        """
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

    def save(self, path: str) -> None:
        """
        Save weights-only file (best for evaluation).
        """
        torch.save(self.q_net.state_dict(), path)

    def load(self, path: str) -> None:
        """
        Load model from either:
        weights-only file: best_model.pt
        full checkpoint file: last_checkpoint.pt (contains model_state_dict)
        """
        checkpoint = torch.load(path, map_location=self.device)

        # If it's a full checkpoint dict, extract the model weights
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            # Otherwise assume it's weights-only
            state_dict = checkpoint

        self.q_net.load_state_dict(state_dict)
        self.q_net.eval()
        self.update_target()
