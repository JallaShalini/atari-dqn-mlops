from __future__ import annotations
import time
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter


class TensorBoardLogger:
    def __init__(self, log_dir: str = "artifacts/logs/tensorboard"):
        timestamp = time.strftime("run_%Y%m%d-%H%M%S")
        self.log_path = Path(log_dir) / timestamp
        self.log_path.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(log_dir=str(self.log_path))

    # Step-level logs
    def log_loss(self, loss: float, step: int) -> None:
        self.writer.add_scalar("train/loss_step", loss, step)

    def log_avg_q(self, avg_q: float, step: int) -> None:
        self.writer.add_scalar("train/avg_q_step", avg_q, step)

    def log_epsilon(self, epsilon: float, step: int) -> None:
        self.writer.add_scalar("train/epsilon", epsilon, step)

    # Episode-level logs
    def log_episode_reward(self, reward: float, episode: int) -> None:
        self.writer.add_scalar("train/episode_reward", reward, episode)

    def log_episode_length(self, length: int, episode: int) -> None:
        self.writer.add_scalar("train/episode_length", length, episode)

    def log_total_steps(self, total_steps: int, episode: int) -> None:
        self.writer.add_scalar("train/total_steps", total_steps, episode)

    def log_episode_time(self, sec: float, episode: int) -> None:
        self.writer.add_scalar("train/episode_duration_sec", sec, episode)

    # Missing methods (Fix)
    def log_episode_avg_loss(self, avg_loss: float, episode: int) -> None:
        self.writer.add_scalar("train/episode_avg_loss", avg_loss, episode)

    def log_episode_avg_q(self, avg_q: float, episode: int) -> None:
        self.writer.add_scalar("train/episode_avg_q", avg_q, episode)

    def close(self) -> None:
        self.writer.close()
