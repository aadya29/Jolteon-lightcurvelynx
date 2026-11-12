#!/usr/bin/env python
"""Run the SN Ia simulation: python run_snia.py"""


try:  # these scripts need the jolteon conda env (lightcurvelynx, caustics, sncosmo, ...)
    import lightcurvelynx  # noqa: F401
except ModuleNotFoundError:
    import sys as _sys

    _sys.exit(f"{__file__}: run this in the jolteon env (conda activate jolteon); this Python is {_sys.executable}")
from jolteon_lightcurvelynx.config import load_config
from jolteon_lightcurvelynx.runlog import start_log
from jolteon_lightcurvelynx.simulate import run_simulation

if __name__ == "__main__":
    log = start_log("run_sim_snia")
    config = load_config("config/snia.toml")
    run_simulation(config, log=log)
