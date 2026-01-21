from __future__ import annotations

from pathlib import Path
import pprint

from atari_dqn.utils.config import build_arg_parser, load_config_from_args


def _make_dirs(cfg: dict) -> None:
    Path(cfg["logging"]["log_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["logging"]["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["logging"]["results_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["logging"]["video_dir"]).mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    cfg = load_config_from_args(args)
    _make_dirs(cfg)

    print("\nLoaded Training Config:\n")
    pprint.pprint(cfg)

    # Phase-10 Resume message (Instructor wants this)
    last_ckpt = Path(cfg["logging"]["checkpoint_dir"]) / "last_checkpoint.pt"

    if last_ckpt.exists():
        print(f"\nFound checkpoint: {last_ckpt}")
        print("Training will resume from last step...\n")
    else:
        print("\nNo checkpoint found. Training will start from scratch...\n")

    from atari_dqn.pipelines.train_loop import train_dqn
    train_dqn(cfg)


if __name__ == "__main__":
    main()
