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

import numpy as np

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
    parser.add_argument("--n-samples", type=int, help="override [output] n_samples (lens systems for lensed classes)")
    parser.add_argument("--seed", type=int, help="seed the run (default: a fresh random state); use one per shard")
    parser.add_argument("--out", help="override [output] results_dir")
    args = parser.parse_args()

    name = f"run_sim_{args.transient_class}" + (f"_seed{args.seed}" if args.seed is not None else "")
    log = start_log(name)  # follow: tail -f logs/<name>_latest.log
    config = load_config(CONFIG_DIR / f"{args.transient_class}.toml")
    if args.n_samples is not None:
        config["output"]["n_samples"] = args.n_samples
    if args.out:
        config["output"]["results_dir"] = args.out
    rng = None if args.seed is None else np.random.default_rng(args.seed)
    run_simulation(config, rng=rng, log=log)


if __name__ == "__main__":
    main()
