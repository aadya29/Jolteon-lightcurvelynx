"""Hyrax-style config loading: a shared base config layered with a per-transient-class override.

A class config may name a parent class config with a top-level ``extends`` key (a path relative
to the config's own directory), e.g. ``extends = "snia.toml"`` in ``lensed_snia.toml``. Configs
are merged base -> parent(s) -> class, so a child only lists what it changes.
"""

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


def _load_class_config(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    """Load a class config, recursively merging in the config it ``extends``."""
    path = path.resolve()
    if path in seen:
        chain = " -> ".join(str(p.name) for p in (*seen, path))
        raise ValueError(f"Circular 'extends' in config files: {chain}")

    with open(path, "rb") as f:
        config = tomllib.load(f)

    parent = config.pop("extends", None)
    if parent is None:
        return config
    parent_config = _load_class_config(path.parent / parent, (*seen, path))
    return _deep_merge(parent_config, config)


def load_config(class_config_path: str | Path) -> dict:
    """Load base.toml layered with a class config (and any config it extends).

    A relative path is tried against the current working directory first (so
    "../config/snia.toml" keeps working from notebooks/), then against the repo
    root (so "config/snia.toml" works from anywhere).
    """
    class_config_path = Path(class_config_path)
    if not class_config_path.is_absolute() and not class_config_path.exists():
        class_config_path = REPO_ROOT / class_config_path

    with open(BASE_CONFIG_PATH, "rb") as f:
        config = tomllib.load(f)

    return _deep_merge(config, _load_class_config(class_config_path))
