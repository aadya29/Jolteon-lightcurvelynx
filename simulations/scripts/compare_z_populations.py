#!/usr/bin/env python
"""Compare an SLSim lens table with a target redshift sample, before and after reweighting.

    python simulations/scripts/compare_z_populations.py                     # uses config/lensed_snia_slsim.toml
    python simulations/scripts/compare_z_populations.py --table <combined CSV> --target <z_lens,z_source CSV>

Plots weighted z_l, z_s, theta_E (SLSim: the SIE parameter) and the (z_l, z_s) plane for the target,
the SLSim table as generated (SN-rate weights) and the SLSim table reweighted to the target's joint
distribution of [lens.slsim] target_columns, and
logs effective sample sizes. Writes <out>.png (default simulations/results/lens_population/z_comparison.png).
"""


try:  # these scripts need the jolteon conda env (lightcurvelynx, caustics, sncosmo, ...)
    import lightcurvelynx  # noqa: F401
except ModuleNotFoundError:
    import sys as _sys

    _sys.exit(f"{__file__}: run this in the jolteon env (conda activate jolteon); this Python is {_sys.executable}")
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jolteon_lightcurvelynx.config import REPO_ROOT, load_config  # noqa: E402
from jolteon_lightcurvelynx.lens_population import reweight_to_target  # noqa: E402
from jolteon_lightcurvelynx.runlog import start_log  # noqa: E402


def wquant(x, w, qs=(0.05, 0.16, 0.5, 0.84, 0.95)):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return np.interp(qs, c, x[o])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/lensed_snia_slsim.toml")
    parser.add_argument("--table", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "simulations" / "results" / "lens_population" / "z_comparison.png")
    args = parser.parse_args()
    log = start_log("compare_z_populations")

    cfg = load_config(args.config)["lens"]["slsim"]
    table_path = Path(args.table or cfg["table"])
    table_path = table_path if table_path.is_absolute() else REPO_ROOT / table_path
    target_path = args.target or cfg.get("target") or cfg["z_target"]
    columns = tuple(cfg.get("target_columns", ("z_lens", "z_source", "theta_E")))
    table = pd.read_csv(table_path)
    target = pd.read_csv(target_path if Path(target_path).is_absolute() else REPO_ROOT / target_path)
    rew, diag = reweight_to_target(table, target_path, columns)
    log.info(f"table {table_path.name}: {len(table)} rows; target {Path(target_path).name}: {len(target)} rows; matching {', '.join(columns)}")
    log.info(f"effective sample size: {diag['ess_before']:.0f} as generated -> {diag['ess']:.0f} reweighted "
             f"({diag['rows_inside']} rows inside the target's redshift range; largest single-row share {diag['max_row_share']:.3f})")

    sets = [("target", target["z_lens"].to_numpy(), target["z_source"].to_numpy(), target["theta_E"].to_numpy() if "theta_E" in target else None,
             np.ones(len(target)), "k"),
            ("SLSim (SN-rate)", table["z_l"].to_numpy(), table["z_s"].to_numpy(), table["mass_theta_E"].to_numpy(), table["prob"].to_numpy(), "tab:blue"),
            ("SLSim reweighted", rew["z_l"].to_numpy(), rew["z_s"].to_numpy(), rew["mass_theta_E"].to_numpy(), rew["prob"].to_numpy(), "tab:orange")]
    for name, zl, zs, te, w, _ in sets:
        line = f"{name:17s} z_l {np.round(wquant(zl, w), 2)}  z_s {np.round(wquant(zs, w), 2)}"
        if te is not None:
            line += f"  theta_E {np.round(wquant(te, w), 2)}"
        log.info(line + "  (5/16/50/84/95%)")

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, (label, idx, rng) in zip(axes[:3], [("z_l", 1, (0, 2.5)), ("z_s", 2, (0, 2.3)), ("theta_E (arcsec)", 3, (0, 2.5))]):
        for name, *vals, w, color in sets:
            x = vals[idx - 1]
            if x is None:
                continue
            ax.hist(x, bins=40, range=rng, weights=w / w.sum(), histtype="step", lw=1.6, color=color, label=name)
        ax.set_xlabel(label)
        ax.set_ylabel("fraction")
        ax.legend(fontsize=8)
    ax = axes[3]
    ax.scatter(target["z_source"], target["z_lens"], s=2, color="k", alpha=0.15, label="target")
    sizes = 2000 * rew["prob"].to_numpy()
    ax.scatter(rew["z_s"], rew["z_l"], s=np.clip(sizes, 0, 80), color="tab:orange", alpha=0.6, label="SLSim reweighted (size ~ weight)")
    ax.plot([0, 2.3], [0, 2.3], ":", color="gray")
    ax.set_xlabel("z_s")
    ax.set_ylabel("z_l")
    ax.legend(fontsize=8)
    fig.suptitle(f"{table_path.name} vs {Path(target_path).name}: ESS {diag['ess_before']:.0f} -> {diag['ess']:.0f}", fontsize=10)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=80)
    log.info(f"figure -> {args.out}")


if __name__ == "__main__":
    main()
