from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Tuple

import cv2
import gymnasium as gym
import gymnasium_atari
import numpy as np


@dataclass
class AtariWrapperConfig:
    frame_skip: int = 4
    stack_frames: int = 4
    resize: int = 84
    noop_max: int = 30
    use_minimal_actions: bool = False


def preprocess_frame(frame: np.ndarray, resize: int = 84) -> np.ndarray:
    """
    Convert RGB -> Grayscale -> Resize.
    Output: uint8 frame (84,84) in [0..255]
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (resize, resize), interpolation=cv2.INTER_AREA)
    return resized.astype(np.uint8)


class AtariEnvWrapper:
    """
    Custom Atari wrapper:
    - Frame skipping
    - Max pool over last 2 frames
    - Grayscale + resize (84x84)
    - Frame stacking (4 frames)
    """

    def __init__(self, env: gym.Env, cfg: AtariWrapperConfig, seed: int = 42):
        self.env = env
        self.cfg = cfg
        self.seed = seed

        self.frames: Deque[np.ndarray] = deque(maxlen=self.cfg.stack_frames)
        self.last_two_raw_frames: Deque[np.ndarray] = deque(maxlen=2)

        # Minimal action mapping (Pong: NOOP=0, UP=2, DOWN=3)
        self.use_minimal_actions = bool(getattr(cfg, "use_minimal_actions", False))
        if self.use_minimal_actions:
            self.action_map = [0, 2, 3]
            self.action_space = gym.spaces.Discrete(len(self.action_map))
        else:
            self.action_map = None
            self.action_space = env.action_space

    def _noop_reset(self) -> None:
        """
        Random NOOP actions after reset for better exploration
        """
        if self.cfg.noop_max <= 0:
            return

        noops = np.random.randint(1, self.cfg.noop_max + 1)
        for _ in range(noops):
            obs, _, terminated, truncated, _ = self.env.step(0)
            self.last_two_raw_frames.append(obs)

            if terminated or truncated:
                self.env.reset(seed=self.seed)
                self.last_two_raw_frames.clear()

    def reset(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(seed=self.seed)

        self.frames.clear()
        self.last_two_raw_frames.clear()

        self.last_two_raw_frames.append(obs)

        self._noop_reset()

        current_frame = self.last_two_raw_frames[-1]
        processed = preprocess_frame(current_frame, self.cfg.resize)

        # Fill stack with same frame initially
        for _ in range(self.cfg.stack_frames):
            self.frames.append(processed)

        stacked_obs = np.stack(list(self.frames), axis=0)  # (4,84,84)
        return stacked_obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Take step with frame skipping + maxpooling + stacking
        """
        # Apply minimal action map
        if self.action_map is not None:
            action = self.action_map[action]

        total_reward = 0.0
        terminated = False
        truncated = False
        info: Dict[str, Any] = {}

        for _ in range(self.cfg.frame_skip):
            obs, reward, term, trunc, info = self.env.step(action)
            total_reward += float(reward)

            terminated = term
            truncated = trunc

            self.last_two_raw_frames.append(obs)

            if terminated or truncated:
                break

        # Maxpool last 2 frames
        if len(self.last_two_raw_frames) == 1:
            max_frame = self.last_two_raw_frames[0]
        else:
            max_frame = np.maximum(
                self.last_two_raw_frames[-1],
                self.last_two_raw_frames[-2],
            )

        processed = preprocess_frame(max_frame, self.cfg.resize)

        self.frames.append(processed)
        stacked_obs = np.stack(list(self.frames), axis=0)  # (4,84,84)

        return stacked_obs, total_reward, terminated, truncated, info

    def render(self) -> np.ndarray:
        """
        PHASE-11 SUPPORT:
        Return RGB frame from underlying env.
        This enables env.render() in scripts/play.py
        """
        return self.env.render()

    def close(self) -> None:
        self.env.close()


def make_atari_env(env_id: str, env_cfg: dict, seed: int) -> AtariEnvWrapper:
    """
    Create raw Atari environment and wrap it with preprocessing.
    IMPORTANT: render_mode="rgb_array" enables video recording.
    """
    raw_env = gym.make(
        env_id,
        frameskip=1,
        render_mode="rgb_array",   # REQUIRED FOR PLAY/VIDEO
    )

    cfg = AtariWrapperConfig(
        frame_skip=int(env_cfg.get("frame_skip", 4)),
        stack_frames=int(env_cfg.get("stack_frames", 4)),
        resize=int(env_cfg.get("resize", 84)),
        noop_max=int(env_cfg.get("noop_max", 30)),
        use_minimal_actions=bool(env_cfg.get("use_minimal_actions", False)),
    )

    return AtariEnvWrapper(env=raw_env, cfg=cfg, seed=seed)
