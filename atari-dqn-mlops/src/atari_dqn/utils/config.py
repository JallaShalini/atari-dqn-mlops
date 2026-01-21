from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merges `override` into `base`.
    Example:
        base = {"dqn": {"lr": 1e-4, "gamma": 0.99}}
        override = {"dqn": {"lr": 5e-5}}
        result = {"dqn": {"lr": 5e-5, "gamma": 0.99}}
    """
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """
    Loads a YAML config file into dict.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(config_path: str | Path, default_path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    """
    Loads default config first, then merges the selected config file (pong.yaml/breakout.yaml).
    """
    default_cfg = load_yaml(default_path)
    user_cfg = load_yaml(config_path)

    final_cfg = _deep_update(default_cfg, user_cfg)
    return final_cfg


def apply_cli_overrides(cfg: Dict[str, Any], overrides: list[str]) -> Dict[str, Any]:
    """
    Applies CLI overrides like:
        --set dqn.lr=0.00005
        --set env.seed=123

    `overrides` should be list of strings like ["dqn.lr=0.00005", "env.seed=123"]
    """
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Use key=value format.")

        key, value = item.split("=", 1)
        key_parts = key.strip().split(".")

        # Convert value type intelligently
        parsed_val: Any = value.strip()
        if parsed_val.lower() in ["true", "false"]:
            parsed_val = parsed_val.lower() == "true"
        else:
            # int/float conversion
            try:
                if "." in parsed_val:
                    parsed_val = float(parsed_val)
                else:
                    parsed_val = int(parsed_val)
            except ValueError:
                # keep string
                pass

        # Walk nested dict
        d = cfg
        for kp in key_parts[:-1]:
            if kp not in d or not isinstance(d[kp], dict):
                d[kp] = {}
            d = d[kp]

        d[key_parts[-1]] = parsed_val

    return cfg


def build_arg_parser() -> argparse.ArgumentParser:
    """
    This parser will be reused by train/evaluate/play scripts.
    """
    parser = argparse.ArgumentParser(description="Atari DQN Config Loader")

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to a YAML config file (e.g., configs/pong.yaml)",
    )

    parser.add_argument(
        "--default-config",
        type=str,
        default="configs/default.yaml",
        help="Path to default config YAML (default: configs/default.yaml)",
    )

    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override config values. Example: --set dqn.lr=0.00005 --set env.seed=123",
    )

    return parser


def load_config_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Convenience function to load merged config + apply overrides.
    """
    cfg = load_config(args.config, args.default_config)
    cfg = apply_cli_overrides(cfg, args.set)
    return cfg
