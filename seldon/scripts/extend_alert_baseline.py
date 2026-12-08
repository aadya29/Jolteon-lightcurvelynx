"""Add a pre-detection baseline of real OpSim visits to alerted systems (no re-simulation of the SN).

An SN has zero flux before explosion, so the pre-existing alert triggers and light curves are unchanged.
For each alerted system, every OpSim visit covering (ra, dec) in [first simulated MJD - BASELINE, first
simulated MJD) is added with flux_perfect = 0 and flux/fluxerr drawn by the same noise model as the
simulation (zero source flux, so the error is sky + read noise). Rubin alerts carry ~12 months of
forced photometry, hence the default of 365 observed days; analysis can truncate it.

Writes <shard>/baseline_extension.pkl (a new file; nothing existing is touched): dict
{object_id: DataFrame[mjd, filter, flux, fluxerr, flux_perfect, obs_idx]}. Lensed systems get one
baseline per system (the visits and noise are shared by all images).

    python seldon/scripts/extend_alert_baseline.py --pop lensed_snia_slsim_peak --shards 0 1 [--baseline 365]
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from jolteon_lightcurvelynx.config import load_config
from jolteon_lightcurvelynx.models.base import build_survey_info

CONFIGS = {
    "snia_bayesn_volumetric_peak": "config/snia_bayesn_volumetric.toml",
    "lensed_snia_slsim_peak": "config/lensed_snia_slsim.toml",
    "sn_cc_v19_volumetric_peak": "config/sn_cc_v19_volumetric.toml",
    "lensed_cc_slsim_peak": "config/lensed_cc_slsim.toml",
}
CC_POPS = {"sn_cc_v19_volumetric_peak", "lensed_cc_slsim_peak"}
SAVE_COLS = ["seeing", "zp", "sky_bg_e", "exptime", "nexposure", "psf_footprint", "maglim", "rotation"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--shards", type=int, nargs="+", required=True)
    ap.add_argument("--baseline", type=float, default=365.0, help="observed days before the first simulated visit")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    survey = build_survey_info(load_config(root / CONFIGS[args.pop]))
    obs, noise = survey.obstable, survey.noise_model
    times = obs["time"].to_numpy(float)
    filters = obs["filter"].to_numpy(str)
    lensed = args.pop.startswith("lensed")

    for shard in args.shards:
        lc_dir = root / "simulations" / "results" / args.pop / f"shard_{shard:04d}"
        meta_dir = root / "simulations" / "results" / "cc_alerts" / args.pop / f"shard_{shard:04d}" if args.pop in CC_POPS else lc_dir
        frame = pickle.load(open(lc_dir / "lightcurves.pkl", "rb"))
        meta = pd.read_parquet(meta_dir / "alert_metadata.parquet")
        meta = meta[meta["trigger_mjd"].notna()]
        by_sys = frame.groupby("lensed_system_id").indices if lensed else {int(i): [n] for n, i in enumerate(frame["id"])}
        out = {}
        for _, m in meta.iterrows():
            sid = int(m["object_id"])
            if sid not in by_sys:
                continue
            idx = by_sys[sid]
            firsts = [lc["mjd"].min() for lc in (frame["lightcurve"].iloc[j] for j in idx) if lc is not None and len(lc)]
            if not firsts:
                continue
            t1 = float(min(firsts))
            ra, dec = float(frame["ra"].iloc[idx[0]]), float(frame["dec"].iloc[idx[0]])
            hit = np.asarray(
                obs.range_search(np.array([ra]), np.array([dec]), t_min=np.array([t1 - args.baseline]),
                                 t_max=np.array([t1 - 1e-6]))[0], dtype=int)
            if len(hit) == 0:
                out[sid] = None
                continue
            zero = np.zeros(len(hit))
            rng = np.random.default_rng([shard, sid])
            flux, err = noise.apply_noise(zero, obs_table=obs, indices=hit, rng=rng)
            df = pd.DataFrame({"mjd": times[hit], "filter": filters[hit], "flux": flux, "fluxerr": err,
                               "flux_perfect": zero, "obs_idx": hit})
            for c in SAVE_COLS:
                df[c] = obs.get_value_per_row(c, indices=hit, default=None)
            out[sid] = df.sort_values("mjd").reset_index(drop=True)
        pickle.dump(out, open(lc_dir / "baseline_extension.pkl", "wb"))
        n = [len(v) for v in out.values() if v is not None]
        print(f"shard {shard}: {len(out)} alerted systems, median {np.median(n) if n else 0:.0f} baseline points", flush=True)


if __name__ == "__main__":
    main()
