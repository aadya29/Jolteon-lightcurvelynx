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
from pathlib import Path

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
    parser.add_argument("--mode", choices=["all", "peak", "alert"], default="all",
                        help="all: every visit, one .npz per system (default). peak (lensed): every system's metadata "
                             "-> metadata.parquet; for systems passing --min-snr, science/template/difference of the "
                             "brightest image's near-peak visit per band -> peak_stamps.npz. alert: every system's "
                             "metadata -> alert_metadata.parquet; for systems detected at >= --min-snr in a difference "
                             "image, the first detection's visit + each other band's next visit -> alert_stamps.npz")
    parser.add_argument("--results-dir", help="override [output] results_dir (where lightcurves.pkl is)")
    parser.add_argument("--half-window", type=float, default=5.0, help="peak mode: +- rest-frame days around t0")
    parser.add_argument("--min-snr", type=float, default=5.0, help="peak: S/N a near-peak visit must reach; alert: detection threshold")
    parser.add_argument("--other-band-days", type=float, default=5.0, help="alert mode: other bands' visits up to this many days after the trigger")
    parser.add_argument("--id-offset", type=int, default=0, help="peak mode: added to system ids (unique across shards)")
    parser.add_argument("--galaxy-profile", choices=["sersic", "bulge_disk", "clumpy", "real", "mix", "mix_real", "mix3", "lens_sersic_host_real"],
                        help="override [imaging.profile] kind; peak/alert outputs get a _<profile> suffix "
                             "(e.g. alert_metadata_real.parquet) so they sit beside the Sersic ones")
    parser.add_argument("--compact-supersample", type=int,
                        help="override [imaging] compact_supersample (sampling of galaxies smaller than 2 sub-pixels)")
    args = parser.parse_args()

    tag = f"_{Path(args.results_dir).name}" if args.results_dir else ""  # one log per shard when run in parallel
    log = start_log(f"run_images_{args.transient_class}{tag}")  # follow: tail -f logs/run_images_<class>_latest.log
    config = load_config(CONFIG_DIR / f"{args.transient_class}.toml")
    if args.results_dir:
        config["output"]["results_dir"] = args.results_dir
    if args.galaxy_profile:
        config["imaging"].setdefault("profile", {})["kind"] = args.galaxy_profile
    if args.compact_supersample:
        config["imaging"]["compact_supersample"] = args.compact_supersample
    res = results_dir(config)
    lcs = pd.read_pickle(res / "lightcurves.pkl")
    groups = object_groups(lcs)
    if args.mode in ("peak", "alert"):
        return run_peak(config, lcs, groups, res, args, log)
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


def run_peak(config, lcs, groups, res, args, log):
    """Peak mode: metadata.parquet + peak_stamps.npz; alert mode: alert_metadata.parquet + alert_stamps.npz.
    One metadata row per system drawn; stamps for passing (peak) or detected (alert) systems only."""
    import numpy as np

    from jolteon_lightcurvelynx.imaging import PEAK_STAMP_KEYS, alert_stamps, peak_stamps

    if args.mode == "alert":
        select = lambda rows: alert_stamps(config, lcs, rows, args.min_snr, args.other_band_days)  # noqa: E731
        meta_name, stamp_name = "alert_metadata.parquet", "alert_stamps.npz"
    else:
        select = lambda rows: peak_stamps(config, lcs, rows, args.half_window, args.min_snr)  # noqa: E731
        meta_name, stamp_name = "metadata.parquet", "peak_stamps.npz"
    if args.galaxy_profile:
        meta_name, stamp_name = (f"{Path(f).stem}_{args.galaxy_profile}{Path(f).suffix}" for f in (meta_name, stamp_name))

    what = (f"first difference-image detection >= {args.min_snr} sigma, other bands within {args.other_band_days} d after"
            if args.mode == "alert" else f"+-{args.half_window} rest-frame days, S/N >= {args.min_snr}")
    log.info(f"{args.mode} mode: {len(groups)} systems, {what}, "
             f"id offset {args.id_offset} -> {res}")
    t = time.time()
    rows_meta, stamps = [], []
    progress = Progress(log, len(groups), "systems", every=max(1, len(groups) // 20))
    for rows in groups:
        meta, arrays = select(rows)
        meta["global_system_id"] = int(meta["object_id"]) + args.id_offset
        rows_meta.append(meta)
        if arrays is not None:
            arrays["global_system_id"] = np.full(len(arrays["mjd"]), meta["global_system_id"])
            stamps.append(arrays)
        progress.step(note=f"{len(stamps)} pass")
    table = pd.DataFrame(rows_meta)
    table.insert(0, "global_system_id", table.pop("global_system_id"))
    if stamps:
        merged = {k: np.concatenate([s[k] for s in stamps]) for k in stamps[0]}
        for k in PEAK_STAMP_KEYS:
            merged[k] = merged[k].astype(np.float32)
        with open(res / f".{stamp_name}.tmp", "wb") as f:  # temp + rename: re-imaging never leaves a half-written
            np.savez(f, **merged)                          # file, nor new stamps beside old metadata for long
    table.to_parquet(res / f".{meta_name}.tmp")
    if stamps:
        (res / f".{stamp_name}.tmp").replace(res / stamp_name)
    elif (res / stamp_name).exists():
        (res / stamp_name).unlink()  # re-imaged shard with no detections: drop the old stamps
    (res / f".{meta_name}.tmp").replace(res / meta_name)  # last: its presence marks the shard done
    log.info(f"{len(stamps)} / {len(groups)} systems pass ({sum(len(s['mjd']) for s in stamps)} stamps) "
             f"-> {res / meta_name}, {res / stamp_name} ({time.time() - t:.1f}s)")


if __name__ == "__main__":
    main()
