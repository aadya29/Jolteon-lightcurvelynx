#!/usr/bin/env python
"""Render postage stamps for simulated transients: python run_images.py lensed_snia --n 20

Reads results/<class>/lightcurves.pkl (from run_sim.py) and writes one compressed .npz per
object (or per lens system) to results/<class>/images/. See src/jolteon_lightcurvelynx/imaging.py.
"""


try:  # these scripts need the jolteon conda env (lightcurvelynx, caustics, sncosmo, ...)
    import lightcurvelynx  # noqa: F401
except ModuleNotFoundError:
    import sys as _sys

    _sys.exit(f"{__file__}: run this in the jolteon env (conda activate jolteon); this Python is {_sys.executable}")
import argparse
import time

import pandas as pd

from jolteon_lightcurvelynx.config import REPO_ROOT, load_config
from jolteon_lightcurvelynx.imaging import object_groups, render_and_save, results_dir
from jolteon_lightcurvelynx.runlog import Progress, start_log

CONFIG_DIR = REPO_ROOT / "config"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("transient_class", help="a config/<class>.toml whose simulation has been run")
    parser.add_argument("--n", type=int, default=10, help="render the first N objects/systems (default 10; 0 = all)")
    parser.add_argument("--ids", type=int, nargs="*", help="render only these object ids / lens system ids")
    args = parser.parse_args()

    log = start_log(f"run_images_{args.transient_class}")  # follow: tail -f logs/run_images_<class>_latest.log
    config = load_config(CONFIG_DIR / f"{args.transient_class}.toml")
    res = results_dir(config)
    lcs = pd.read_pickle(res / "lightcurves.pkl")
    groups = object_groups(lcs)
    if args.ids:
        id_col = "lensed_system_id" if "lensed_system_id" in lcs.columns else "id"
        wanted = set(args.ids)
        groups = [g for g in groups if int(lcs[id_col].iloc[g[0]]) in wanted]
    elif args.n:
        groups = groups[: args.n]

    out_dir = res / "images"
    log.info(f"rendering {len(groups)} {args.transient_class} systems/objects from {res / 'lightcurves.pkl'} -> {out_dir}")
    t = time.time()
    written = 0
    progress = Progress(log, len(groups), "stamp sets", every=max(1, len(groups) // 50))
    for rows in groups:
        if render_and_save(config, lcs, rows, out_dir) is not None:
            written += 1
        progress.step(note=f"{written} written")
    log.info(f"Rendered {written} / {len(groups)} {args.transient_class} stamp sets -> {out_dir} ({time.time() - t:.1f}s)")


if __name__ == "__main__":
    main()
