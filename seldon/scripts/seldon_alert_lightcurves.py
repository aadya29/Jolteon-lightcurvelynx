"""Turn Jolteon alert-mode light curves into SELDON/Hyrax input, truncated as an alert stream sees them.

Only systems that triggered an alert (alert_metadata `trigger_mjd` set) are kept. A broker holds, at the
k-th >= 5 sigma detection from the trigger on (k = 1 is the trigger), all forced photometry up to that
MJD. For each k the script writes parquet in SELDON's ELAsTiCC schema (list columns MJD, FLUXCAL,
FLUXCALERR, BAND, PHOTFLAG, scalar SNID) plus labels (lensed, family, subtype, z, n_images). FLUXCAL
uses zero point 27.5 (nJy / 10**((31.4 - 27.5) / 2.5)).

Lensed systems are stored per image; an alert stream sees them as one blended object. The blend sums
`flux_perfect` over images at each visit (matched on obs_idx) and adds the noise draw (flux -
flux_perfect) of the first image, because the visit's noise is set by sky and is shared (fluxerr agrees
across images to ~1%). Summing the images' own noise draws would overstate it.

Also writes a Lasair-schema JSONL replay (diaSourcesList / diaForcedSourcesList) at --replay-k.

Usage (one job = one list of shards of one population):
    python seldon/scripts/seldon_alert_lightcurves.py --pop lensed_snia_slsim_peak --shards 0 1 2 \
        --out seldon/results/alerts --ks 1 2 3 4 5 6 8 10 15 20
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ZP_FACTOR = 10 ** ((31.4 - 27.5) / 2.5)  # nJy -> ELAsTiCC FLUXCAL
SNR_DET = 5.0
ROOT = Path(__file__).resolve().parents[2] / "simulations" / "results"
CC_POPS = {"sn_cc_v19_volumetric_peak", "lensed_cc_slsim_peak"}


def shard_paths(pop, shard):
    """lightcurves.pkl lives under results/<pop>; the CC alert metadata was copied to simulations/results/cc_alerts."""
    lc_dir = ROOT / pop / f"shard_{shard:04d}"
    meta_dir = ROOT / "cc_alerts" / pop / f"shard_{shard:04d}" if pop in CC_POPS else lc_dir
    return lc_dir / "lightcurves.pkl", meta_dir / "alert_metadata.parquet"


def blend(images):
    """One blended light curve from a list of per-image light curves (see module docstring)."""
    images = [im for im in images if im is not None and len(im)]
    if not images:
        return None
    base = images[0].set_index("obs_idx")
    perfect = sum(im.set_index("obs_idx")["flux_perfect"].reindex(base.index).fillna(0.0) for im in images)
    out = base[["mjd", "filter", "fluxerr"]].copy()
    out["flux"] = perfect + (base["flux"] - base["flux_perfect"])
    return out.reset_index(drop=True)


def truncated(lc, trigger_mjd, k):
    """Light curve as held at the k-th >= 5 sigma detection from the trigger on, or None."""
    det = lc[(lc["flux"] / lc["fluxerr"] >= SNR_DET) & (lc["mjd"] >= trigger_mjd - 1e-6)]
    mjds = np.sort(det["mjd"].to_numpy())
    if len(mjds) < k:
        return None
    return lc[lc["mjd"] <= mjds[k - 1]].sort_values("mjd")


def future_points(lc, trigger_mjd, k, extra=5, cap=40):
    """Points after the k-th detection, up to the (k+extra)-th detection (or the end): what a forecast is scored on."""
    det = lc[(lc["flux"] / lc["fluxerr"] >= SNR_DET) & (lc["mjd"] >= trigger_mjd - 1e-6)]
    mjds = np.sort(det["mjd"].to_numpy())
    if len(mjds) < k:
        return lc.iloc[0:0]
    end = mjds[k - 1 + extra] if len(mjds) > k - 1 + extra else np.inf
    return lc[(lc["mjd"] > mjds[k - 1]) & (lc["mjd"] <= end)].sort_values("mjd").head(cap)


def to_elasticc_row(snid, lc):
    flux = lc["flux"].to_numpy(float)
    err = lc["fluxerr"].to_numpy(float)
    return {
        "SNID": int(snid),
        "MJD": lc["mjd"].to_numpy(float),
        "FLUXCAL": flux / ZP_FACTOR,
        "FLUXCALERR": err / ZP_FACTOR,
        "BAND": lc["filter"].astype(str).to_numpy(),
        "PHOTFLAG": np.where(flux / err > SNR_DET, 4096, 0).astype(np.int64),
    }


def to_lasair_alert(snid, ra, dec, lc):
    forced = [
        {"psfFlux": float(f), "psfFluxErr": float(e), "midpointMjdTai": float(m), "band": str(b)}
        for m, b, f, e in zip(lc["mjd"], lc["filter"], lc["flux"], lc["fluxerr"], strict=True)
    ]
    sources = [s for s in forced if s["psfFlux"] / s["psfFluxErr"] >= SNR_DET]
    return {
        "diaObjectId": int(snid),
        "ra": float(ra),
        "decl": float(dec),
        "alert": {"diaSourcesList": sources, "diaForcedSourcesList": forced},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True, choices=["snia_bayesn_volumetric_peak", "lensed_snia_slsim_peak"]
                    + sorted(CC_POPS))
    ap.add_argument("--shards", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8, 10, 15, 20])
    ap.add_argument("--replay-k", type=int, default=5)
    ap.add_argument("--future", action="store_true",
                    help="also store the points after the k-th detection (up to the (k+5)-th) as F_* list columns, "
                         "for forecast-residual features")
    ap.add_argument("--baseline-days", type=float, default=0.0,
                    help="observed days of pre-detection forced photometry to prepend, from "
                         "baseline_extension.pkl (extend_alert_baseline.py, up to 365); 0 = none")
    args = ap.parse_args()

    lensed = args.pop.startswith("lensed")
    family = "cc" if args.pop in CC_POPS else "ia"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = {k: [] for k in args.ks}
    labels = {k: [] for k in args.ks}
    replay = []
    for shard in args.shards:
        lc_path, meta_path = shard_paths(args.pop, shard)
        frame = pickle.load(open(lc_path, "rb"))
        meta = pd.read_parquet(meta_path)
        meta = meta[meta["trigger_mjd"].notna()]
        ext = {}
        if args.baseline_days > 0:
            ext = pickle.load(open(lc_path.parent / "baseline_extension.pkl", "rb"))
        subtype_col = "source.cc_subtype" if "source.cc_subtype" in meta.columns else None
        if lensed:
            by_sys = frame.groupby("lensed_system_id").indices
            key = "object_id"  # system id within the shard
        else:
            by_sys = {int(i): [n] for n, i in enumerate(frame["id"].to_numpy())}
            key = "object_id"
        for _, m in meta.iterrows():
            sid = int(m[key])
            if sid not in by_sys:
                continue
            idx = by_sys[sid]
            lc = blend([frame["lightcurve"].iloc[j] for j in idx])
            if lc is None:
                continue
            base = ext.get(sid)
            if base is not None:
                base = base[base["mjd"] >= lc["mjd"].min() - args.baseline_days]
                lc = pd.concat([base[["mjd", "filter", "flux", "fluxerr"]], lc], ignore_index=True)
            lc = lc[np.isfinite(lc["flux"]) & (lc["fluxerr"] > 0)]
            snid = int(m["global_system_id"]) if "global_system_id" in m else shard * 10**5 + sid
            z = float(frame["z"].iloc[idx[0]])
            lab = {
                "SNID": snid, "lensed": lensed, "family": family, "z": z,
                "n_images": int(m["n_images"]) if lensed else 1,
                "subtype": str(m[subtype_col]) if subtype_col else "Ia",
                "pop": args.pop, "trigger_snr": float(m["trigger_snr"]),
            }
            for k in args.ks:
                t = truncated(lc, float(m["trigger_mjd"]), k)
                if t is not None:
                    row = to_elasticc_row(snid, t)
                    if args.future:
                        fut = to_elasticc_row(snid, future_points(lc, float(m["trigger_mjd"]), k))
                        row.update({f"F_{key}": val for key, val in fut.items() if key != "SNID"})
                    rows[k].append(row)
                    labels[k].append(lab)
            t = truncated(lc, float(m["trigger_mjd"]), args.replay_k)
            if t is not None:
                replay.append(to_lasair_alert(snid, frame["ra"].iloc[idx[0]], frame["dec"].iloc[idx[0]], t))
        print(f"shard {shard}: {len(meta)} alerted systems", flush=True)

    tag = f"{args.pop}{'_b%d' % args.baseline_days if args.baseline_days else ''}_s{args.shards[0]:04d}-{args.shards[-1]:04d}"
    for k in args.ks:
        df = pd.concat([pd.DataFrame(rows[k]), pd.DataFrame(labels[k]).drop(columns="SNID")], axis=1)
        df.to_parquet(out / f"{tag}_k{k:02d}.parquet")
        print(f"k={k}: {len(df)} systems", flush=True)
    with open(out / f"{tag}_replay_k{args.replay_k:02d}.jsonl", "w") as fh:
        for a in replay:
            fh.write(json.dumps(a) + "\n")


if __name__ == "__main__":
    main()
