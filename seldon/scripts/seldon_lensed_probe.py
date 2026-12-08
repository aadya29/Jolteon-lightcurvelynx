"""Run SELDON on truncated alert light curves and probe lensed vs unlensed, as a function of k.

Input: seldon/results/alerts/*_kKK.parquet (see --pattern) from seldon_alert_lightcurves.py (all populations).
For each k: SELDON features (latent z_mean, decoder redshift, predicted class, ELBO) -> features_kKK.parquet;
then a cross-validated gradient-boosted probe (AUC lensed vs unlensed) with three feature sets:
  seldon    SELDON features only
  baseline  light-curve summaries (points, detections, bands, peak S/N, rise/width), no SELDON
  both
and three samples:
  all       every encodable alert
  zmatched  unlensed subsampled to the lensed redshift histogram (bins of 0.1) inside each family,
            so redshift alone cannot separate the classes
Also records the fraction of alerts SELDON can encode at each k (it needs >= min_points points).

    python seldon/scripts/seldon_lensed_probe.py --alerts seldon/results/alerts --out seldon/results/probe
"""

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

LESSONS = Path(os.environ.get("SELDON_MODEL_DIR", "seldon_model"))  # hparams.yaml + the .ckpt from hyrax_lessons


def load_model(config_path, weights_path, device):
    import torch
    from hyrax_seldon import _seldon
    from hyrax_seldon.settings import SeldonSettings

    settings = SeldonSettings.from_config({"model": {"HyraxSeldon": {"seldon_config": str(config_path), "compile": False}}})
    model = _seldon.build_model(settings.model_params, compile=False)
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict({k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()})
    return settings, model.to(device).eval()


def seldon_features(settings, model, lcs, device, batch=128):
    """Per-light-curve SELDON features; rows SELDON cannot encode get NaN and encodable=False."""
    import torch
    from hyrax_seldon import _seldon

    cols = ["MJD", "FLUXCAL", "FLUXCALERR", "BAND", "PHOTFLAG"]
    n = len(lcs)
    feats = {"encodable": np.zeros(n, bool), "class_idx": np.full(n, -1), "elbo": np.full(n, np.nan),
             "dec_z": np.full(n, np.nan)}
    zdim = None
    zmean = None
    ok = [i for i in range(n) if len(lcs["MJD"].iloc[i]) >= settings.min_points]
    for s in range(0, len(ok), batch):
        idx = ok[s:s + batch]
        sub = lcs.iloc[idx][cols].reset_index(drop=True)
        try:
            prepared = _seldon.preprocess(settings.data_module, sub)
        except ValueError:  # some row too short after SELDON's own point selection: do it row by row
            keep, parts = [], []
            for j in range(len(idx)):
                try:
                    parts.append(_seldon.preprocess(settings.data_module, sub.iloc[[j]].reset_index(drop=True)))
                    keep.append(j)
                except ValueError:
                    pass
            if not keep:
                continue
            idx = [idx[j] for j in keep]
            prepared = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        t = lambda k: torch.as_tensor(prepared[k]).to(device)  # noqa: E731
        with torch.no_grad():
            out = model(t("x_input"), t("time_full"), t("band_idx"), t("band_idx_full"), mask=t("pad_mask_part"))
        zm = out["z_mean"].cpu().numpy()
        if zmean is None:
            zdim = zm.shape[1]
            zmean = np.full((n, zdim), np.nan)
        zmean[idx] = zm
        feats["encodable"][idx] = True
        feats["class_idx"][idx] = out["class_idx"].cpu().numpy()
        feats["elbo"][idx] = out["elbo"].detach().cpu().numpy().reshape(len(idx), -1).mean(1)
        red = out["parameters"].get("redshift") if isinstance(out["parameters"], dict) else None
        if red is not None:
            feats["dec_z"][idx] = red.detach().cpu().numpy().reshape(len(idx), -1).mean(1)
    df = pd.DataFrame(feats)
    if zmean is not None:
        for d in range(zmean.shape[1]):
            df[f"z{d}"] = zmean[:, d]
    return df


def baseline_features(lcs):
    rows = []
    for m, f, e, b, p in zip(lcs["MJD"], lcs["FLUXCAL"], lcs["FLUXCALERR"], lcs["BAND"], lcs["PHOTFLAG"], strict=True):
        snr = f / e
        det = p == 4096
        ipk = int(np.argmax(snr))
        rows.append({
            "b_npts": len(m), "b_ndet": int(det.sum()), "b_nbands": len(set(b[det])) if det.any() else 0,
            "b_peaksnr": float(snr.max()), "b_span": float(m.max() - m.min()),
            "b_detspan": float(m[det].max() - m[det].min()) if det.any() else 0.0,
            "b_t_since_peak": float(m.max() - m[ipk]),
        })
    return pd.DataFrame(rows)


def z_matched(df, rng):
    """Subsample the larger class in each (family, z-bin) to the smaller one."""
    keep = []
    zb = np.floor(df["z"] / 0.1).astype(int)
    for (_, _), g in df.groupby([df["family"], zb]):
        a, u = g.index[g["lensed"]], g.index[~g["lensed"]]
        m = min(len(a), len(u))
        if m:
            keep += list(rng.choice(a, m, replace=False)) + list(rng.choice(u, m, replace=False))
    return df.loc[sorted(keep)]


def cv_auc(X, y, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    if y.sum() < 10 or (~y).sum() < 10:
        return np.nan
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alerts", default="seldon/results/alerts")
    ap.add_argument("--out", default="seldon/results/probe")
    ap.add_argument("--config", default=str(LESSONS / "hparams.yaml"))
    ap.add_argument("--weights", default=str(next(LESSONS.glob("*.ckpt"), LESSONS / "model.ckpt")))
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8, 10, 15, 20])
    ap.add_argument("--pattern", default="*", help="glob prefix of alert files, e.g. '*_b365_s*' (baseline) or '*_s*'")
    ap.add_argument("--min-points", type=int, default=None,
                    help="override SELDON's min_points (trained with 32): a stress test below 32")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.min_points is not None:
        import yaml
        cfg = yaml.safe_load(open(args.config))
        cfg["dataset"]["config"]["min_points"] = args.min_points
        patched = out / f"hparams_minpoints{args.min_points}.yaml"
        yaml.safe_dump(cfg, open(patched, "w"))
        args.config = str(patched)
    settings, model = load_model(args.config, args.weights, device)
    rng = np.random.default_rng(0)
    summary = []
    for k in args.ks:
        fpath = out / f"features_k{k:02d}.parquet"
        if args.skip_existing and fpath.exists():
            df = pd.read_parquet(fpath)
        else:
            files = sorted(glob.glob(f"{args.alerts}/{args.pattern}_k{k:02d}.parquet"))
            lcs = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
            lab = lcs[["SNID", "lensed", "family", "subtype", "z", "n_images", "pop", "trigger_snr"]]
            df = pd.concat([lab, baseline_features(lcs), seldon_features(settings, model, lcs, device)], axis=1)
            df.to_parquet(fpath)
        enc = df[df["encodable"]].reset_index(drop=True)
        zc = [c for c in enc.columns if c.startswith("z") and c[1:].isdigit()]
        sets = {"seldon": zc + ["dec_z", "elbo", "class_idx"],
                "baseline": [c for c in enc.columns if c.startswith("b_")]}
        sets["both"] = sets["seldon"] + sets["baseline"]
        for sample, d in [("all", enc), ("zmatched", z_matched(enc, rng).reset_index(drop=True))]:
            row = {"k": k, "sample": sample, "n_alerts": len(df), "frac_encodable": df["encodable"].mean(),
                   "n_lensed": int(d["lensed"].sum()), "n_unlensed": int((~d["lensed"]).sum())}
            for name, cols in sets.items():
                row[f"auc_{name}"] = cv_auc(d[cols].to_numpy(float), d["lensed"].to_numpy(bool)) if len(d) else np.nan
            summary.append(row)
            print(row, flush=True)
    s = pd.DataFrame(summary)
    s.to_csv(out / "auc_vs_k.csv", index=False)
    (out / "auc_vs_k.md").write_text(s.to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()
