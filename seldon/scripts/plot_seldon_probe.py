"""Plots for the SELDON lensed-vs-unlensed probe (auc_vs_k.csv from seldon_lensed_probe.py).

    python seldon/scripts/plot_seldon_probe.py --out seldon/results/plots
Figure 1: AUC vs k, rows = SELDON min_points (32 as trained, 16, 8), columns = all alerts / redshift-matched.
Figure 2: fraction of alerts SELDON can encode vs k, one line per min_points.
Colours: blue / orange / aqua (slots 1-3 of the reference categorical palette, validated for all pairs),
with distinct markers and line styles so identity does not rest on colour alone.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RUNS = [(32, "seldon/results/probe_b365"), (16, "seldon/results/probe_b365_minpts16"),
        (8, "seldon/results/probe_b365_minpts8")]
SETS = [("auc_seldon", "SELDON features", "#257de0", "o", "-"),
        ("auc_baseline", "Light-curve summaries", "#f47230", "s", "--"),
        ("auc_both", "Both", "#00b894", "^", "-.")]
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="seldon/results/plots")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
runs = [(mp, pd.read_csv(f"{d}/auc_vs_k.csv")) for mp, d in RUNS if Path(f"{d}/auc_vs_k.csv").exists()]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": SUB, "ytick.color": SUB})

def style(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 5, 10, 20]); ax.set_xticklabels([1, 2, 3, 5, 10, 20])
    ax.minorticks_off()

fig, axes = plt.subplots(len(runs), 2, figsize=(9, 3.1 * len(runs)), sharex=True, sharey=True, squeeze=False)
for i, (mp, df) in enumerate(runs):
    for j, sample in enumerate(["all", "zmatched"]):
        ax, d = axes[i, j], df[df["sample"] == sample]
        for col, label, c, m, ls in SETS:
            ax.plot(d["k"], d[col], color=c, marker=m, ls=ls, lw=2, ms=6, mfc=c, mec="white", mew=1, label=label)
        ax.axhline(0.5, color=SUB, lw=1, ls=":"); style(ax)
        ax.set_title(f"min_points = {mp}" + (" (as trained)" if mp == 32 else " (stress test)")
                     + (" - all alerts" if sample == "all" else " - redshift-matched"), fontsize=10, loc="left")
        if j == 0: ax.set_ylabel("AUC, lensed vs unlensed")
        if i == len(runs) - 1: ax.set_xlabel("detections since trigger, k")
axes[0, 0].legend(frameon=False, loc="lower right"); axes[0, 0].set_ylim(0.45, 0.95)
fig.tight_layout(); fig.savefig(out / "auc_vs_k.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 3.6))
for (mp, df), (c, m, ls) in zip(runs, [("#257de0", "o", "-"), ("#f47230", "s", "--"), ("#00b894", "^", "-.")]):
    d = df[df["sample"] == "all"]
    ax.plot(d["k"], d["frac_encodable"], color=c, marker=m, ls=ls, lw=2, ms=6, mec="white", label=f"min_points = {mp}")
style(ax); ax.set_ylim(0, 1.02); ax.set_xlabel("detections since trigger, k"); ax.set_ylabel("fraction SELDON can encode")
ax.legend(frameon=False, loc="lower right"); fig.tight_layout(); fig.savefig(out / "encodable_vs_k.png", dpi=160)
print("wrote", sorted(p.name for p in out.glob("*.png")), "for min_points", [mp for mp, _ in runs])
