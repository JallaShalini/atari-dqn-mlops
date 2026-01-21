from __future__ import annotations

from pathlib import Path
import argparse
import torch

from atari_dqn.envs.atari_env_wrapper import make_atari_env
from atari_dqn.agents.dqn_agent import DQNAgent, DQNAgentConfig
from atari_dqn.utils.checkpoint import load_checkpoint, checkpoint_exists
from atari_dqn.utils.video import save_frames_as_mp4


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pong.yaml")
    parser.add_argument("--episodes", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()

    # Hard paths for Phase-11 requirement
    best_model_path = Path("artifacts/checkpoints/best_model.pt")
    video_output_path = Path("artifacts/videos/pong_demo.mp4")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nPlay mode started on device: {device}\n")

    # Check best model exists
    if not checkpoint_exists(best_model_path):
        raise FileNotFoundError(
            f"best_model.pt not found at: {best_model_path}\n"
            f"Run training first to generate best_model.pt"
        )

    # Load config YAML manually like your train.py does
    from atari_dqn.utils.config import load_config
    cfg = load_config(args.config)

    # Create env
    env = make_atari_env(
        env_id=cfg["env"]["env_id"],
        env_cfg=cfg["env"],
        seed=cfg["env"]["seed"],
    )

    n_actions = env.action_space.n

    # Build agent config (same as training)
    agent_cfg = DQNAgentConfig(
        gamma=cfg["dqn"]["gamma"],
        lr=cfg["dqn"]["lr"],
        batch_size=cfg["dqn"]["batch_size"],
        epsilon_start=0.0,   # important: no exploration in play mode
        epsilon_end=0.0,
        epsilon_decay_steps=1,
        gradient_clip_norm=cfg["dqn"]["gradient_clip_norm"],
    )

    # Create agent
    agent = DQNAgent(n_actions=n_actions, device=device, cfg=agent_cfg)

    # Load best checkpoint into agent networks
    _ = load_checkpoint(
        checkpoint_path=best_model_path,
        q_net=agent.q_net,
        target_net=agent.target_net,
        optimizer=agent.optimizer,
        device=device,
    )

    agent.q_net.eval()
    agent.target_net.eval()

    print(f"Loaded best model: {best_model_path}\n")

    # Run episodes and capture frames
    frames = []
    total_reward = 0.0

    for ep in range(args.episodes):
        state, _ = env.reset()
        done = False
        ep_reward = 0.0

        while not done:
            # Collect RGB frame from env
            frame = env.render()  # returns RGB array if wrapper supports it
            if frame is not None:
                frames.append(frame)

            # No random action → greedy action
            with torch.no_grad():
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                q_values = agent.q_net(state_tensor)
                action = int(torch.argmax(q_values, dim=1).item())

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            ep_reward += reward
            state = next_state

        total_reward += ep_reward
        print(f"Episode {ep+1} finished | Reward: {ep_reward:.2f}")

    env.close()

    # Save MP4
    save_frames_as_mp4(frames, video_output_path, fps=30)

    print(f"\nVideo saved successfully at: {video_output_path}")
    print(f"Total Reward (all episodes): {total_reward:.2f}\n")


if __name__ == "__main__":
    main()
