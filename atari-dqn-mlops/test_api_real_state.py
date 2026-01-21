import requests
import numpy as np

from atari_dqn.envs.atari_env_wrapper import make_atari_env
from atari_dqn.utils.config import build_arg_parser, load_config_from_args


def main():
    # Load config exactly like training script
    parser = build_arg_parser()

    # simulate CLI argument: --config configs/pong.yaml
    args = parser.parse_args(["--config", "configs/pong.yaml"])
    cfg = load_config_from_args(args)

    # Create env (same as training)
    env = make_atari_env(
        env_id=cfg["env"]["env_id"],
        env_cfg=cfg["env"],
        seed=cfg["env"]["seed"],
    )

    # FastAPI endpoint
    url = "http://127.0.0.1:8000/predict"

    # Reset env
    state, _ = env.reset()
    print("Reset state shape:", np.array(state).shape)

    # Call API with reset state
    res = requests.post(url, json={"state": state.tolist()})
    print("\n--- API Response (Reset State) ---")
    print("Status:", res.status_code)
    print("Response:", res.json())

    # Now step through env and test multiple real states
    print("\n--- Testing multiple real states ---")

    for step in range(10):
        # take random action in env to generate different state
        random_action = env.action_space.sample()
        next_state, reward, terminated, truncated, _ = env.step(random_action)

        res = requests.post(url, json={"state": next_state.tolist()})

        print(
            f"Step {step+1:02d} | reward={reward:.2f} | "
            f"API status={res.status_code} | action={res.json().get('action')}"
        )

        if terminated or truncated:
            print("Episode finished early (terminated/truncated). Resetting env...")
            next_state, _ = env.reset()

    env.close()
    print("\nTest completed successfully!\n")


if __name__ == "__main__":
    main()
