"""Hyrax-style config loading: a shared base config layered with a per-transient-class override."""

import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG_PATH = REPO_ROOT / "config" / "base.toml"


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(class_config_path: str | Path) -> dict:
    """Load base.toml layered with a class config.

    A relative path is tried against the current working directory first (so
    "../config/snia.toml" keeps working from notebooks/), then against the repo
    root (so "config/snia.toml" works from anywhere).
    """
    class_config_path = Path(class_config_path)
    if not class_config_path.is_absolute() and not class_config_path.exists():
        class_config_path = REPO_ROOT / class_config_path

    with open(BASE_CONFIG_PATH, "rb") as f:
        config = tomllib.load(f)

    with open(class_config_path, "rb") as f:
        class_config = tomllib.load(f)
    config = _deep_merge(config, class_config)

    return config
