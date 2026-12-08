#!/bin/bash
# Regenerate the SLSim lens table with u-band magnitudes (same SLSim commit 1cfe300b, seeds 1000-1299,
# z_s 0.1-1.5, 300 x 0.1 deg^2), combine it as before, and compare with the tracked tables.
# Writes only to data/lens_population/check_u/; the tracked tables are replaced by hand after checking.
#SBATCH --job-name=slsim_u
#SBATCH --partition=caps
#SBATCH --account=caps
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/ncsa/caps/aadyaa2/Jolteon-lightcurvelynx/logs/slsim_u_%j.log
set -e
cd /projects/ncsa/caps/aadyaa2/Jolteon-lightcurvelynx
export OMP_NUM_THREADS=1
D=data/lens_population/check_u
/projects/ncsa/caps/aadyaa2/conda/envs/slsim/bin/python scripts/make_slsim_lens_table.py --n-real 300 --area 0.1 --workers 16 \
    --z-s-max 1.5 --seed0 1000 --out $D/slsim_gg_lenses_zA.csv
/projects/ncsa/caps/aadyaa2/conda/envs/jolteon/bin/python scripts/combine_lens_tables.py $D/slsim_gg_lenses_zA.csv \
    --out $D/slsim_lensed_snia_rates.csv
/projects/ncsa/caps/aadyaa2/conda/envs/jolteon/bin/python - <<'PY'
import numpy as np, pandas as pd
keys = ["realization", "lens_index"]
for name in ("slsim_gg_lenses_zA.csv", "slsim_lensed_snia_rates.csv"):
    old = pd.read_csv(f"data/lens_population/{name}")
    new = pd.read_csv(f"data/lens_population/check_u/{name}")
    m = old.merge(new, on=keys, suffixes=("_old", ""), how="outer", indicator=True)
    print(f"{name}: rows old/new {len(old)}/{len(new)}, unmatched {int((m['_merge'] != 'both').sum())}")
    worst = 0.0
    for c in old.columns:
        if c in keys or old[c].dtype.kind not in "fi" or c == "run_area_deg2":
            continue
        a, b = m[c + "_old"].to_numpy(float), m[c].to_numpy(float)
        both = np.isfinite(a) | np.isfinite(b)
        r = float(np.nanmax(np.abs(a[both] - b[both]) / np.maximum(np.abs(a[both]), 1e-12))) if both.any() else 0.0
        worst = max(worst, r)
        if r > 1e-4:
            print(f"  DIFFERS: {c} {r:.2e}")
    print(f"  max relative diff over existing columns: {worst:.1e}; u finite lens/host: "
          f"{bool(np.isfinite(new.lens_mag_u).all())}/{bool(np.isfinite(new.host_mag_u).all())}")
    print("  lens u-g:", new.eval("lens_mag_u - lens_mag_g").describe()[["min", "50%", "max"]].round(2).to_dict(),
          "| host u-g:", new.eval("host_mag_u - host_mag_g").describe()[["min", "50%", "max"]].round(2).to_dict())
PY
echo REGEN_DONE
