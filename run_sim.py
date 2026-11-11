#!/usr/bin/env python
"""Run a simulation for one transient class: python run_sim.py snia

The class name is the stem of a config file in config/ (e.g. snia -> config/snia.toml).
"""

import argparse

from jolteon_lightcurvelynx.config import REPO_ROOT, load_config
from jolteon_lightcurvelynx.simulate import run_simulation

CONFIG_DIR = REPO_ROOT / "config"


def available_classes() -> list[str]:
    return sorted(p.stem for p in CONFIG_DIR.glob("*.toml") if p.stem != "base")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "transient_class",
        choices=available_classes(),
        help="transient class to simulate (a config/<class>.toml)",
    )
    args = parser.parse_args()

    config = load_config(CONFIG_DIR / f"{args.transient_class}.toml")
    run_simulation(config)


if __name__ == "__main__":
    main()
