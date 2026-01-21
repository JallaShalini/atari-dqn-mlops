from __future__ import annotations

import json
from pathlib import Path

from atari_dqn.utils.config import build_arg_parser, load_config_from_args
from atari_dqn.pipelines.eval_loop import evaluate_agent


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    cfg = load_config_from_args(args)

    # directories
    ckpt_dir = Path(cfg["logging"]["checkpoint_dir"])
    results_dir = Path(cfg["logging"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    # Prefer best_model.pt, fallback to last_checkpoint.pt
    best_model_path = ckpt_dir / "best_model.pt"
    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"

    if best_model_path.exists():
        model_path = best_model_path
    elif last_ckpt_path.exists():
        model_path = last_ckpt_path
    else:
        raise FileNotFoundError(
            f"No checkpoint found!\n"
            f"Expected one of:\n"
            f"- {best_model_path}\n"
            f"- {last_ckpt_path}\n"
            f"Run training first."
        )

    # evaluate exactly 100 episodes
    avg_reward, rewards = evaluate_agent(cfg, model_path=str(model_path), episodes=100)

    # required parsable output format
    print(f"average_reward: {avg_reward:.2f}")

    # save TXT
    txt_path = results_dir / "eval_pong.txt"
    with txt_path.open("w", encoding="utf-8") as f:
        f.write(f"average_reward: {avg_reward:.2f}\n")

    # save JSON
    json_path = results_dir / "eval_pong.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "average_reward": avg_reward,
                "episode_rewards": rewards,
                "episodes": 100,
                "model_path": str(model_path),
                "env_id": cfg["env"]["env_id"],
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
