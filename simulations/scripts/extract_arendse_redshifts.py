#!/usr/bin/env python
"""Extract (z_lens, z_source, theta_E) from N. Arendse's lensed SN Ia catalogue into a small CSV.

    python simulations/scripts/extract_arendse_redshifts.py <clone of github.com/Nikki1510/lensed_supernova_simulator_tool>

Used with the author's permission. Her catalogue (lensed_SN_catalog/Baselinev3_0_{doubles,quads}.pkl,
5,000 each) holds lensed SNe Ia drawn from the Wojtak et al. (2019) joint (z_lens, z_SN, theta_E)
sample, lensed by a PEMD, simulated on LSST Baseline v3.0, and kept only if they pass her
peak-detectability check and at least one detection method: it is a *detected* population.

The pickles come from an external repository, so they are read with an unpickler that only
accepts the pandas/numpy classes a DataFrame pickle needs and refuses anything else.
"""


try:  # these scripts need the jolteon conda env (lightcurvelynx, caustics, sncosmo, ...)
    import lightcurvelynx  # noqa: F401
except ModuleNotFoundError:
    import sys as _sys

    _sys.exit(f"{__file__}: run this in the jolteon env (conda activate jolteon); this Python is {_sys.executable}")
import argparse
import json
import pickle
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from pandas.compat import pickle_compat

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jolteon_lightcurvelynx.runlog import start_log  # noqa: E402

ALLOWED = {
    ("pandas.core.frame", "DataFrame"), ("pandas.core.internals.managers", "BlockManager"),
    ("pandas.core.indexes.base", "_new_Index"), ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.range", "RangeIndex"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"), ("builtins", "slice"),
}
COLUMNS = ["z_lens", "z_source", "theta_E", "mult_method_peak", "mag_method_peak", "mult_method", "mag_method"]


class AllowListUnpickler(pickle_compat.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name} from an external pickle")
        return super().find_class(module, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo", type=Path, help="clone of Nikki1510/lensed_supernova_simulator_tool")
    parser.add_argument("--out", type=Path, default=Path("data/lens_population/arendse_lensed_snia_zl_zs.csv"))
    args = parser.parse_args()
    log = start_log("extract_arendse_redshifts")

    parts = []
    for kind, n_images in (("doubles", 2), ("quads", 4)):
        path = args.repo / "lensed_SN_catalog" / f"Baselinev3_0_{kind}.pkl"
        with open(path, "rb") as fh:
            frame = AllowListUnpickler(fh).load()
        cols = [c for c in COLUMNS if c in frame.columns]
        part = frame[cols].copy()
        part.insert(0, "n_images", n_images)
        parts.append(part)
        log.info(f"{kind}: {len(frame)} rows; kept columns {cols}")
    table = pd.concat(parts, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    commit = subprocess.run(["git", "-C", str(args.repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {
        "created": date.today().isoformat(),
        "source": "https://github.com/Nikki1510/lensed_supernova_simulator_tool",
        "source_commit": commit,
        "files": ["lensed_SN_catalog/Baselinev3_0_doubles.pkl", "lensed_SN_catalog/Baselinev3_0_quads.pkl"],
        "permission": "used with the author's (N. Arendse) permission, as stated by the project owner on 2026-11-12; "
                      "the repository itself carries no licence",
        "population": "lensed SNe Ia from the Wojtak et al. (2019) joint (z_lens, z_SN, theta_E) sample (z_SN < 1.5, theta_E > 0.05\"), "
                      "PEMD lenses, LSST Baseline v3.0; DETECTED systems only (peak-detectability check plus at least one of "
                      "the multiplicity/magnification methods). 5,000 doubles and 5,000 quads by construction, so the "
                      "double/quad ratio is not physical.",
        "n_rows": int(len(table)),
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    for kind, sub in table.groupby("n_images"):
        q = sub[["z_lens", "z_source", "theta_E"]].quantile([0.05, 0.16, 0.5, 0.84, 0.95]).round(3)
        log.info(f"{'doubles' if kind == 2 else 'quads'} percentiles (5/16/50/84/95):\n{q.T.to_string()}")
    log.info(f"wrote {len(table)} rows -> {args.out}")


if __name__ == "__main__":
    main()
