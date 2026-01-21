from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from atari_dqn.envs.atari_env_wrapper import make_atari_env
from atari_dqn.agents.dqn_agent import DQNAgent, DQNAgentConfig


@torch.no_grad()
def greedy_action(agent: DQNAgent, state: np.ndarray) -> int:
    """
    Greedy action selection (epsilon = 0).
    """
    state_t = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)  # (1,4,84,84)
    q_values = agent.q_net(state_t)  # (1,n_actions)
    return int(torch.argmax(q_values, dim=1).item())


def evaluate_agent(cfg: Dict[str, Any], model_path: str, episodes: int = 100) -> Tuple[float, List[float]]:
    """
    Run evaluation for exactly N episodes (default 100)
    Greedy policy only (no exploration)
    Returns avg_reward, list_of_episode_rewards
    """

    device = "cuda" if torch.cuda.is_available() else "cpu"

    env = make_atari_env(
        env_id=cfg["env"]["env_id"],
        env_cfg=cfg["env"],
        seed=cfg["env"]["seed"],
    )

    n_actions = env.action_space.n

    agent_cfg = DQNAgentConfig(
        gamma=cfg["dqn"]["gamma"],
        lr=cfg["dqn"]["lr"],
        batch_size=cfg["dqn"]["batch_size"],
        epsilon_start=0.0,
        epsilon_end=0.0,
        epsilon_decay_steps=1,
        gradient_clip_norm=cfg["dqn"]["gradient_clip_norm"],
    )

    agent = DQNAgent(n_actions=n_actions, device=device, cfg=agent_cfg)
    agent.load(model_path)

    # Ensure eval mode (faster + correct)
    agent.q_net.eval()
    agent.target_net.eval()

    rewards: List[float] = []

    for ep in range(1, episodes + 1):
        state, _ = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action = greedy_action(agent, state)
            next_state, reward, terminated, truncated, _ = env.step(action)

            total_reward += float(reward)
            state = next_state
            done = terminated or truncated

        rewards.append(total_reward)

        if ep % 10 == 0:
            print(f"Eval progress: {ep}/{episodes} episodes done...")

    env.close()

    avg_reward = float(np.mean(rewards))
    return avg_reward, rewards
