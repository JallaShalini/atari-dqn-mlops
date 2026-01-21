from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from atari_dqn.envs.atari_env_wrapper import make_atari_env
from atari_dqn.memory.replay_buffer import ExperienceReplayBuffer
from atari_dqn.agents.dqn_agent import DQNAgent, DQNAgentConfig
from atari_dqn.tracking.tensorboard_logger import TensorBoardLogger
from atari_dqn.utils.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    checkpoint_exists,
)


def clip_reward(reward: float) -> float:
    """Reward clipping: [-1, 1]"""
    return float(max(-1.0, min(1.0, reward)))


def train_dqn(cfg: Dict[str, Any]) -> None:
    """
    Production-grade DQN Training Loop (for Atari)

    Phase-9: TensorBoard Logging
    Phase-10: Checkpoint Save + Resume + Best Model Save
    """

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nTraining started on device: {device}\n")

    # Create folders safely
    log_dir = Path(cfg["logging"]["log_dir"])
    ckpt_dir = Path(cfg["logging"]["checkpoint_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Phase-9 TensorBoard Logger
    logger = TensorBoardLogger(log_dir=str(log_dir))

    # Create Atari env wrapper
    env = make_atari_env(
        env_id=cfg["env"]["env_id"],
        env_cfg=cfg["env"],
        seed=cfg["env"]["seed"],
    )

    n_actions = env.action_space.n

    # Replay buffer
    replay_buffer = ExperienceReplayBuffer(
        capacity=cfg["dqn"]["replay_size"],
        device=device,
    )

    # Build agent config from YAML
    agent_cfg = DQNAgentConfig(
        gamma=cfg["dqn"]["gamma"],
        lr=cfg["dqn"]["lr"],
        batch_size=cfg["dqn"]["batch_size"],
        epsilon_start=cfg["dqn"]["epsilon_start"],
        epsilon_end=cfg["dqn"]["epsilon_end"],
        epsilon_decay_steps=cfg["dqn"]["epsilon_decay_steps"],
        gradient_clip_norm=cfg["dqn"]["gradient_clip_norm"],
    )

    # DQN Agent (main + target network)
    agent = DQNAgent(n_actions=n_actions, device=device, cfg=agent_cfg)

    # Training hyperparameters
    max_steps = int(cfg["dqn"]["max_steps"])
    train_freq = int(cfg["dqn"]["train_freq"])
    target_update_steps = int(cfg["dqn"]["target_update_steps"])
    start_learning_after = int(cfg["dqn"]["start_learning_after_steps"])
    save_every_steps = int(cfg["logging"]["save_every_steps"])

    # Early stopping
    early_stop_cfg = cfg.get("early_stopping", {})
    early_stop_enabled = bool(early_stop_cfg.get("enabled", False))
    window = int(early_stop_cfg.get("window", 50))
    patience = int(early_stop_cfg.get("patience", 5))
    min_improvement = float(early_stop_cfg.get("min_improvement", 1.0))

    recent_rewards = []
    best_avg_reward = -999999.0
    best_episode_reward = -999999.0
    no_improve_count = 0

    global_step = 0
    episode = 0

    # ==========================
    # PHASE-10: RESUME LOGIC
    # ==========================
    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"

    if checkpoint_exists(last_ckpt_path):
        print(f"\nResuming training from checkpoint: {last_ckpt_path}\n")

        meta = load_checkpoint(
            checkpoint_path=last_ckpt_path,
            q_net=agent.q_net,
            target_net=agent.target_net,
            optimizer=agent.optimizer,
            device=device,
        )

        global_step = int(meta.get("step", 0))
        best_avg_reward = float(meta.get("best_avg_reward", best_avg_reward))
        resumed_epsilon = float(meta.get("epsilon", agent_cfg.epsilon_start))

        print(
            f"Loaded checkpoint | step={global_step} | "
            f"epsilon={resumed_epsilon:.4f} | best_avg_reward={best_avg_reward:.2f}"
        )
    else:
        print("\nNo checkpoint found. Training from scratch...\n")

    # ==========================
    # MAIN TRAINING LOOP
    # ==========================
    while global_step < max_steps:
        episode += 1
        start_time = time.time()

        state, _ = env.reset()
        done = False

        episode_reward = 0.0
        steps_in_episode = 0

        losses = []
        q_values = []

        while not done and global_step < max_steps:
            global_step += 1
            steps_in_episode += 1

            # Choose action using epsilon-greedy policy
            action, epsilon = agent.select_action(state, step=global_step)

            # Step in environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Reward clipping
            if cfg["dqn"]["reward_clip"]:
                reward = clip_reward(reward)

            # Store transition
            replay_buffer.add(state, action, reward, next_state, done)
            state = next_state

            episode_reward += reward

            # Train step only after warmup + every train_freq steps
            if len(replay_buffer) >= start_learning_after and global_step % train_freq == 0:
                states, actions, rewards, next_states, dones = replay_buffer.sample(cfg["dqn"]["batch_size"])

                loss, avg_q = agent.train_step(states, actions, rewards, next_states, dones)
                losses.append(float(loss))
                q_values.append(float(avg_q))

                # Phase-9 Step Metrics Logging
                logger.log_loss(float(loss), global_step)
                logger.log_avg_q(float(avg_q), global_step)
                logger.log_epsilon(float(epsilon), global_step)

            # Update target network periodically
            if global_step % target_update_steps == 0:
                agent.update_target()
                print(f"Target network updated at step {global_step}")

            # ==========================
            # PHASE-10: SAVE LAST CHECKPOINT
            # ==========================
            if global_step % save_every_steps == 0:
                ckpt_path = ckpt_dir / "last_checkpoint.pt"

                save_checkpoint(
                    checkpoint_path=ckpt_path,
                    step=global_step,
                    epsilon=epsilon,
                    best_avg_reward=best_avg_reward,
                    q_net=agent.q_net,
                    target_net=agent.target_net,
                    optimizer=agent.optimizer,
                )

                print(f"Checkpoint saved at step {global_step} -> {ckpt_path}")

        # ==========================
        # Episode finished logging
        # ==========================
        episode_time = time.time() - start_time
        avg_loss = float(np.mean(losses)) if losses else 0.0
        avg_q_episode = float(np.mean(q_values)) if q_values else 0.0

        # Phase-9 Episode Metrics Logging
        logger.log_episode_reward(episode_reward, episode)
        logger.log_episode_length(steps_in_episode, episode)
        logger.log_total_steps(global_step, episode)
        logger.log_episode_time(episode_time, episode)
        logger.log_episode_avg_loss(avg_loss, episode)
        logger.log_episode_avg_q(avg_q_episode, episode)

        print(
            f"Episode {episode} | Step {global_step} | "
            f"Reward: {episode_reward:.2f} | AvgLoss: {avg_loss:.4f} | "
            f"AvgQ: {avg_q_episode:.3f} | Epsilon: {epsilon:.3f} | Time: {episode_time:.2f}s"
        )

        # ==========================
        # PHASE-10: ALWAYS SAVE BEST MODEL BY EPISODE REWARD
        # (This makes sure best_model.pt is created even if early stopping is OFF)
        # ==========================
        if episode_reward > best_episode_reward:
            best_episode_reward = episode_reward
            best_path = ckpt_dir / "best_model.pt"

            save_checkpoint(
                checkpoint_path=best_path,
                step=global_step,
                epsilon=epsilon,
                best_avg_reward=best_avg_reward,
                q_net=agent.q_net,
                target_net=agent.target_net,
                optimizer=agent.optimizer,
            )

            print(f"Best model updated! Reward={episode_reward:.2f} -> {best_path}")

        # ==========================
        # Early stopping tracking
        # ==========================
        recent_rewards.append(episode_reward)
        if len(recent_rewards) > window:
            recent_rewards.pop(0)

        if early_stop_enabled and len(recent_rewards) == window:
            avg_recent_reward = float(np.mean(recent_rewards))

            if avg_recent_reward > best_avg_reward + min_improvement:
                best_avg_reward = avg_recent_reward
                no_improve_count = 0

                # Save best model by avg reward (full checkpoint)
                best_path = ckpt_dir / "best_model.pt"

                save_checkpoint(
                    checkpoint_path=best_path,
                    step=global_step,
                    epsilon=epsilon,
                    best_avg_reward=best_avg_reward,
                    q_net=agent.q_net,
                    target_net=agent.target_net,
                    optimizer=agent.optimizer,
                )

                print(f"🏆 Best model saved! AvgReward={best_avg_reward:.2f} -> {best_path}")

            else:
                no_improve_count += 1

            if no_improve_count >= patience:
                print(f"\nEarly stopping triggered. AvgReward={avg_recent_reward:.2f}\n")
                break

    # Cleanup
    env.close()
    logger.close()

    print("\nTraining complete!\n")
