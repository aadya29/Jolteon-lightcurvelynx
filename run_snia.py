#!/usr/bin/env python
"""Run the SN Ia simulation: python run_snia.py"""

from jolteon_lightcurvelynx.config import load_config
from jolteon_lightcurvelynx.simulate import run_simulation

if __name__ == "__main__":
    config = load_config("config/snia.toml")
    run_simulation(config)
