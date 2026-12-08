#!/usr/bin/env python
"""Combine SLSim lens-table strata into one SN-rate-weighted lensed SN Ia population.

Run in either env (pandas only), after simulations/scripts/make_slsim_lens_table.py:

    python simulations/scripts/combine_lens_tables.py data/lens_population/slsim_gg_lenses_zA.csv \
        data/lens_population/slsim_gg_lenses_zB.csv --out data/lens_population/slsim_lensed_snia_rates.csv

Each input is one generator run (a z_s range over a total sky area). Rows of the same z_s range
from several runs are one stratum, whose area is the sum of its runs' areas, so a stratum can be
extended later with more runs. Added columns:

    stratum_area_deg2  total sky area of the row's stratum
    rate_per_deg2_yr   w_rate / stratum_area  (SN Ia hosted by the lensed source, per deg^2 per year,
                       on SLSim's rate-constant scale; only ratios are meaningful)
    prob               rate_per_deg2_yr / sum  -> the probability of drawing a row when resampling

This is the lens-weighted, SN-rate-weighted population of *all* lensed SNe Ia with 0.5" or wider
images. Detectability (magnification bias against a survey depth) is not applied here; see
simulations/scripts/add_detectability_weights.py for the optional step that does.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# Run log (stdlib-only module; also importable from the slsim env, where the package isn't installed).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jolteon_lightcurvelynx.runlog import start_log  # noqa: E402


def weighted_quantiles(values, weights, qs):
    order = np.argsort(values)
    cum = np.cumsum(weights[order]) / weights.sum()
    return np.interp(qs, cum, values[order])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tables", type=Path, nargs="+", help="strata CSVs from make_slsim_lens_table.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    log = start_log(f"combine_{args.out.stem}")

    parts = []
    for path in args.tables:
        part = pd.read_csv(path)
        part["run"] = path.stem
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)

    # Strata must not overlap in z_s, or lenses would be counted twice.
    ranges = sorted({(lo, hi) for lo, hi in zip(table.z_s_min, table.z_s_max)})
    for (lo1, hi1), (lo2, hi2) in zip(ranges[:-1], ranges[1:]):
        if lo2 < hi1 - 1e-9:
            raise SystemExit(f"z_s strata overlap: [{lo1}, {hi1}] and [{lo2}, {hi2}]")

    # Runs of one stratum add their areas.
    run_areas = table.groupby(["z_s_min", "z_s_max", "run"])["run_area_deg2"].first().reset_index()
    stratum_area = run_areas.groupby(["z_s_min", "z_s_max"])["run_area_deg2"].sum()
    table["stratum_area_deg2"] = [stratum_area[(lo, hi)] for lo, hi in zip(table.z_s_min, table.z_s_max)]
    table["rate_per_deg2_yr"] = table["w_rate"] / table["stratum_area_deg2"]
    table["prob"] = table["rate_per_deg2_yr"] / table["rate_per_deg2_yr"].sum()

    metas = {p.name: json.loads(p.with_suffix(".meta.json").read_text()) for p in args.tables if p.with_suffix(".meta.json").exists()}
    cosmologies = {json.dumps(m["cosmology"], sort_keys=True) for m in metas.values()}
    cuts = {json.dumps(m["cuts"].get("min_image_separation")) for m in metas.values()}
    if len(cosmologies) > 1 or len(cuts) > 1:
        raise SystemExit(f"runs disagree on cosmology or minimum image separation: {cosmologies} {cuts}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    if metas:
        combined = {"runs": metas, "strata_area_deg2": {f"{lo}-{hi}": float(a) for (lo, hi), a in stratum_area.items()},
                    "n_lenses": int(len(table)),
                    "weights": "rate_per_deg2_yr = w_rate / stratum_area_deg2 (SN Ia rate hosted by the lensed source; relative scale); "
                               "prob = normalised rate_per_deg2_yr. No detectability weighting."}
        args.out.with_suffix(".meta.json").write_text(json.dumps(combined, indent=2))

    p = table["prob"].to_numpy()
    ess = 1.0 / np.sum(p**2)
    log.info(f"{len(table)} lenses from {len(args.tables)} runs; effective sample size {ess:.0f} ({100 * ess / len(table):.0f}%)")
    log.info(f"total SN Ia rate hosted by lensed sources (relative scale): {table.rate_per_deg2_yr.sum():.3e} per deg^2 per yr")
    log.info("stratum (z_s range): area deg^2 | rows | share of probability | stratum ESS")
    for (lo, hi), area in stratum_area.items():
        sel = (table.z_s_min == lo) & (table.z_s_max == hi)
        ps = p[sel.to_numpy()]
        log.info(f"  {lo:.1f}-{hi:.1f}: {area:7.2f} | {sel.sum():5d} | {ps.sum():6.3f} | {ps.sum() ** 2 / np.sum(ps**2):6.0f}")
    log.info("weighted 16/50/84 percentiles:")
    for col in ("z_l", "z_s", "sigma_v", "theta_E", "convergence"):
        q = weighted_quantiles(table[col].to_numpy(), p, [0.16, 0.5, 0.84])
        log.info(f"  {col:12s} {q[0]:8.3f} {q[1]:8.3f} {q[2]:8.3f}")
    quad_share = p[(table.n_images >= 3).to_numpy()].sum()
    log.info(f"image multiplicity (probability share): doubles {1 - quad_share:.3f}, 3+ images {quad_share:.3f}")


if __name__ == "__main__":
    main()
