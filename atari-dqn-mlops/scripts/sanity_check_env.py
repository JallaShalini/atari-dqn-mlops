from __future__ import annotations

from atari_dqn.envs.atari_env_wrapper import make_atari_env


def main() -> None:
    env = make_atari_env(
        env_id="ALE/Pong-v5",
        env_cfg={"frame_skip": 4, "stack_frames": 4, "resize": 84, "noop_max": 10},
        seed=42,
    )

    obs, _ = env.reset()
    print("Reset obs shape:", obs.shape)

    for i in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        print(f"Step {i} -> shape={obs.shape}, reward={reward}, done={terminated or truncated}")

    env.close()
    print("Environment wrapper working perfectly!")


if __name__ == "__main__":
    main()
