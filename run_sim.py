#!/usr/bin/env python
"""Run a simulation for one transient class: python run_sim.py snia

The class name is the stem of a config file in config/ (e.g. snia -> config/snia.toml).
"""


try:  # these scripts need the jolteon conda env (lightcurvelynx, caustics, sncosmo, ...)
    import lightcurvelynx  # noqa: F401
except ModuleNotFoundError:
    import sys as _sys

    _sys.exit(f"{__file__}: run this in the jolteon env (conda activate jolteon); this Python is {_sys.executable}")
import argparse

from jolteon_lightcurvelynx.config import REPO_ROOT, load_config
from jolteon_lightcurvelynx.runlog import start_log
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

    log = start_log(f"run_sim_{args.transient_class}")  # follow: tail -f logs/run_sim_<class>_latest.log
    config = load_config(CONFIG_DIR / f"{args.transient_class}.toml")
    run_simulation(config, log=log)


if __name__ == "__main__":
    main()
