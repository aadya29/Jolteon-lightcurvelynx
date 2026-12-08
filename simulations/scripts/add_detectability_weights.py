#!/usr/bin/env python
"""Add detectability (magnification-bias) weights to an SLSim lens table.

Run in the ``jolteon`` env, after simulations/scripts/make_slsim_lens_table.py:

    python simulations/scripts/add_detectability_weights.py data/lens_population/slsim_gg_lenses.csv

SLSim draws each lens with a source position uniform in the multiple-imaging region, so one row is
one (lens, position) draw and its image magnifications already carry the magnification bias. The
target population is lensed SNe Ia that are *detected*, so each row gets

    p_det  = P(brightest image is above the survey depth in at least one LSST band)
    weight = w_rate * p_det

with ``w_rate`` the SN Ia rate hosted by the source galaxy (from the generator).

p_det is a population average, not a threshold on a fiducial SN. For each z on a grid, a Monte Carlo
sample of SNe from the pipeline's own population (config/snia_bayesn.toml: theta ~ N(0,1),
delta_M ~ N(0, SIGMA0), host A_V ~ Exp(TAUA), R_V truncated normal; Fitzpatrick 1999 host dust, evaluated at each band's effective rest wavelength) gets
its peak apparent magnitude in each LSST band from the G26x model. A band is used only where the
model covers it entirely (the same rule the simulation uses). A row's p_det is the fraction of those
SNe with ``m_peak - 2.5 log10(mu_max) < depth`` in some band, where mu_max is the largest image
magnification in the row. Milky Way dust and the lens/host light are ignored here.

Depth per band is the mean single-visit 5-sigma depth of the OpSim baseline (--opsim), a point-source
limit; change it with --depth-offset (mag, positive = deeper) to explore other detection thresholds.
"""


try:  # these scripts need the jolteon conda env (lightcurvelynx, caustics, sncosmo, ...)
    import lightcurvelynx  # noqa: F401
except ModuleNotFoundError:
    import sys as _sys

    _sys.exit(f"{__file__}: run this in the jolteon env (conda activate jolteon); this Python is {_sys.executable}")
import argparse
import json
import sys
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import extinction
import scipy.stats
import sncosmo
from astropy.cosmology import FlatLambdaCDM

from jolteon_lightcurvelynx.bayesncosmo import BAYESNSource
from jolteon_lightcurvelynx.config import REPO_ROOT, load_config

# Run log (stdlib-only module; also importable from the slsim env, where the package isn't installed).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jolteon_lightcurvelynx.runlog import start_log  # noqa: E402


BANDS = ["g", "r", "i", "z", "y"]
Z_GRID = np.arange(0.05, 2.35, 0.05)


def opsim_depths(db_path: Path) -> dict:
    """Mean single-visit 5-sigma depth per band from the OpSim baseline."""
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT band, AVG(fiveSigmaDepth) FROM observations GROUP BY band").fetchall()
    return {band: float(depth) for band, depth in rows}


def peak_magnitude_grid(config: dict, n_mc: int, seed: int) -> np.ndarray:
    """Peak AB magnitude [z, SN, band] of SNe drawn from the simulation's population (NaN if the
    band is not fully inside the G26x wavelength range at that z)."""
    model_cfg = config["model"]
    cosmo = FlatLambdaCDM(H0=model_cfg["H0"], Om0=model_cfg["omega_m"])
    source = BAYESNSource(str(REPO_ROOT / model_cfg["bayesn_model"]), use_epsilon=False)
    g = source.global_params | {k: model_cfg[k] for k in ("SIGMA0", "TAUA", "MUR", "SIGMAR") if k in model_cfg}
    rv_lo, rv_hi = model_cfg["rv_min"], model_cfg["rv_max"]
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, 1.0, n_mc)
    delta_m = rng.normal(0.0, g["SIGMA0"], n_mc)
    a_v = rng.exponential(g["TAUA"], n_mc)
    r_v = scipy.stats.truncnorm.rvs(
        (rv_lo - g["MUR"]) / g["SIGMAR"], (rv_hi - g["MUR"]) / g["SIGMAR"],
        loc=g["MUR"], scale=g["SIGMAR"], size=n_mc, random_state=rng,
    )

    model = sncosmo.Model(source=source)  # dust-free; host dust is added per SN below
    w_eff = np.array([sncosmo.get_bandpass(f"lsst{b}").wave_eff for b in BANDS])
    out = np.full((len(Z_GRID), n_mc, len(BANDS)), np.nan)
    for iz, z in enumerate(Z_GRID):
        mu = float(cosmo.distmod(z).value)
        times = (1.0 + z) * np.arange(-8.0, 26.0, 3.0)  # observer-frame days around peak (t0 = 0)
        for k in range(n_mc):
            model.set(z=z, t0=0.0, amplitude=10.0 ** (-0.4 * (mu + delta_m[k])), theta=theta[k])
            for ib, band in enumerate(BANDS):
                try:
                    out[iz, k, ib] = np.min(model.bandmag(f"lsst{band}", "ab", times))
                except ValueError:  # band outside the model's wavelength range
                    pass
        # Host dust (Fitzpatrick 1999, per-SN A_V and R_V) at each band's effective rest wavelength.
        for k in range(n_mc):
            out[iz, k, :] += extinction.fitzpatrick99(w_eff / (1.0 + z), a_v[k], r_v[k])
    return out


def detection_probability(z_s, mu_max, peak_mags, depths) -> np.ndarray:
    """Fraction of the SN population whose brightest image beats the depth in some band."""
    depth = np.array([depths[b] for b in BANDS])
    p_det = np.zeros(len(z_s))
    for i, (z, mu) in enumerate(zip(z_s, mu_max)):
        # linear interpolation in z of each SN's peak magnitude in each band
        j = np.clip(np.searchsorted(Z_GRID, z) - 1, 0, len(Z_GRID) - 2)
        f = np.clip((z - Z_GRID[j]) / (Z_GRID[j + 1] - Z_GRID[j]), 0.0, 1.0)
        m = (1 - f) * peak_mags[j] + f * peak_mags[j + 1]  # [SN, band]
        lensed = m - 2.5 * np.log10(mu)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            detected = np.nanmin(lensed - depth[None, :], axis=1) < 0.0  # NaN bands ignored
        p_det[i] = np.mean(detected)
    return p_det


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tables", type=Path, nargs="+", help="CSV(s) from make_slsim_lens_table.py (strata)")
    parser.add_argument("--opsim", type=Path, default=REPO_ROOT / "data/opsim/baseline_v5.3.7_10yrs.db")
    parser.add_argument("--depth-offset", type=float, default=0.0, help="added to every band depth (mag)")
    parser.add_argument("--n-mc", type=int, default=150, help="SNe per redshift grid point")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", default="config/snia_bayesn.toml")
    parser.add_argument("--out", type=Path, default=None, help="default (one table only): <table stem>_weighted.csv")
    args = parser.parse_args()
    log = start_log("detectability_weights")

    parts = []
    for path in args.tables:
        part = pd.read_csv(path)
        part["source_file"] = path.name
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    if args.out is None and len(args.tables) > 1:
        parser.error("--out is required when combining several tables")
    config = load_config(args.config)
    depths = {b: d + args.depth_offset for b, d in opsim_depths(args.opsim).items()}
    log.info(f"depths used (mag): { {b: round(depths[b], 2) for b in BANDS} }")

    peak_mags = peak_magnitude_grid(config, args.n_mc, args.seed)
    mu_cols = [f"mu_{j}" for j in range(5)]
    mu_max = table[mu_cols].abs().max(axis=1).to_numpy()
    table["mu_max"] = mu_max
    table["p_det"] = detection_probability(table["z_s"].to_numpy(), mu_max, peak_mags, depths)
    table["weight"] = table["w_rate"] * table["p_det"]
    # Per-deg^2 rate of detectable lensed SNe each row stands for (rows of a stratum share its run area),
    # and the probability of picking it when resampling the population.
    table["rate_per_deg2_yr"] = table["weight"] / table["run_area_deg2"]
    table["prob"] = table["rate_per_deg2_yr"] / table["rate_per_deg2_yr"].sum()

    out = args.out or args.tables[0].with_name(args.tables[0].stem + "_weighted.csv")
    table.to_csv(out, index=False)
    metas = {p.name: json.loads(p.with_suffix(".meta.json").read_text()) for p in args.tables if p.with_suffix(".meta.json").exists()}
    if metas:
        meta = {"runs": metas}
        meta["detectability"] = {
            "depths_mag": {b: round(depths[b], 3) for b in BANDS}, "opsim": str(args.opsim.name),
            "n_mc_per_z": args.n_mc, "population_config": args.config, "depth_offset": args.depth_offset,
            "p_det": "fraction of G26x SN population (theta, delta_M, host A_V, R_V) whose brightest image "
                     "beats the single-visit 5-sigma depth in at least one fully-covered LSST band",
        }
        out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))

    w = table["prob"].to_numpy()
    ess = w.sum() ** 2 / (w**2).sum() if w.sum() > 0 else 0.0
    log.info(f"detectable lensed SN Ia rate (SLSim rate constant, relative scale): {table.rate_per_deg2_yr.sum():.3e} per deg^2 per yr")
    log.info(f"{len(table)} lenses; p_det > 0.01 for {(table.p_det > 0.01).sum()}, > 0.5 for {(table.p_det > 0.5).sum()}; "
          f"effective sample size {ess:.1f} ({100 * ess / len(table):.0f}%) -> {out}")


if __name__ == "__main__":
    main()
