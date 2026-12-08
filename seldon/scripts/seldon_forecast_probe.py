"""Forecast-residual features from SELDON, and the lensed-vs-unlensed probe with them.

For an alert truncated at the k-th detection, SELDON encodes only those points and its decoder predicts the
light curve at every time. This scores that forecast on the points that really followed (F_* columns written
by seldon_alert_lightcurves.py --future: the points after the k-th detection, up to the (k+5)-th). A second
image arriving, or any departure from a single-SN curve, should leave excess flux over the forecast.

Mechanics: the truncated + future points are preprocessed together (the time zero is the first point and the
time scale a global constant, so this equals preprocessing the truncated curve alone); the encoder is then
given only the first n points (mask), the decoder is evaluated at all of them, and the residuals
(flux - forecast) / sqrt(flux_err^2 + predicted_err^2) are summarised over the future points.

    python seldon/scripts/seldon_forecast_probe.py --alerts seldon/results/alerts_fc --pattern '*_b365_s*' \
        --out seldon/results/forecast_probe [--min-points 32]
Outputs features_k??.parquet and auc_vs_k.{csv,md}; feature sets: latent, forecast, baseline, latent+forecast, all.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seldon_lensed_probe import LESSONS, baseline_features, cv_auc, load_model, z_matched  # noqa: E402

FUT = ["MJD", "FLUXCAL", "FLUXCALERR", "BAND", "PHOTFLAG"]


def forecast_features(settings, model, lcs, device, batch=64):
    import torch
    from hyrax_seldon import _seldon

    dm = settings.data_module
    t_max, t_off = float(dm.flux_stats["t_max"]), float(settings.run_config["dataset"]["config"].get("t_offset", 0.0))
    n = len(lcs)
    cols = {c: np.full(n, np.nan) for c in ["f_nfut", "f_chi_mean", "f_chi_max", "f_chi_rms", "f_excess_frac",
                                             "f_flux_mean", "f_in_chi_rms", "z_dec", "elbo"]}
    zmean, ok_rows = None, np.zeros(n, bool)
    cand = [i for i in range(n) if len(lcs["MJD"].iloc[i]) >= settings.min_points and len(lcs["F_MJD"].iloc[i]) > 0]
    for s in range(0, len(cand), batch):
        idx = cand[s:s + batch]
        ext = pd.DataFrame({c: [np.concatenate([lcs[c].iloc[i], lcs[f"F_{c}"].iloc[i]]) for i in idx] for c in FUT})
        ntr_mjd = np.array([lcs["MJD"].iloc[i].max() - lcs["MJD"].iloc[i].min() for i in idx])
        try:
            prep = _seldon.preprocess(dm, ext)
        except ValueError:
            continue
        T = lambda k: torch.as_tensor(prep[k]).to(device)  # noqa: E731
        P = prep["x_input"].shape[1]
        tfull = prep["time_full"][:, :, 0]
        ntr = ((tfull <= (ntr_mjd / t_max + t_off + 1e-6)[:, None]) & prep["pad_mask_full"]).sum(1)
        length = prep["pad_mask_full"].sum(1)
        x = T("x_input_full")[:, :P]
        part = torch.as_tensor(np.arange(P)[None, :] < ntr[:, None]).to(device)
        with torch.no_grad():
            out = model(x, T("time_full"), T("band_idx_full")[:, :P], T("band_idx_full"), mask=part)
        rec = out["reconstructed"].reshape(len(idx), -1).cpu().numpy()
        pe = out["error"].reshape(len(idx), -1).cpu().numpy() if "error" in out else np.zeros_like(rec)
        obs, oerr = prep["flux_full"][:, :, 0], prep["flux_err_full"][:, :, 0]
        chi = (obs - rec) / np.sqrt(oerr ** 2 + pe ** 2 + 1e-12)
        for r, i in enumerate(idx):
            fut = slice(int(ntr[r]), int(length[r]))
            c, ins = chi[r, fut], chi[r, : int(ntr[r])]
            if len(c) == 0:
                continue
            ok_rows[i] = True
            cols["f_nfut"][i] = len(c); cols["f_chi_mean"][i] = c.mean(); cols["f_chi_max"][i] = c.max()
            cols["f_chi_rms"][i] = np.sqrt((c ** 2).mean()); cols["f_excess_frac"][i] = (c > 3).mean()
            cols["f_flux_mean"][i] = (obs[r, fut] - rec[r, fut]).mean(); cols["f_in_chi_rms"][i] = np.sqrt((ins ** 2).mean())
        zm = out["z_mean"].cpu().numpy()
        if zmean is None:
            zmean = np.full((n, zm.shape[1]), np.nan)
        zmean[idx] = zm
        red = out["parameters"].get("redshift") if isinstance(out["parameters"], dict) else None
        if red is not None:
            cols["z_dec"][idx] = red.detach().cpu().numpy().reshape(len(idx), -1).mean(1)
        cols["elbo"][idx] = out["elbo"].detach().cpu().numpy().reshape(len(idx), -1).mean(1)
    df = pd.DataFrame(cols); df["encodable"] = ok_rows
    if zmean is not None:
        for d in range(zmean.shape[1]):
            df[f"z{d}"] = zmean[:, d]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alerts", default="seldon/results/alerts_fc")
    ap.add_argument("--pattern", default="*_b365_s*")
    ap.add_argument("--out", default="seldon/results/forecast_probe")
    ap.add_argument("--config", default=str(LESSONS / "hparams.yaml"))
    ap.add_argument("--weights", default=str(LESSONS / "epoch=1086-val_loss=1.18.ckpt"))
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8, 10, 15, 20])
    ap.add_argument("--min-points", type=int, default=None)
    ap.add_argument("--max-rows", type=int, default=None, help="random subsample per k (smoke tests)")
    a = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.min_points is not None:
        import yaml
        cfg = yaml.safe_load(open(a.config)); cfg["dataset"]["config"]["min_points"] = a.min_points
        a.config = str(out / f"hparams_minpoints{a.min_points}.yaml"); yaml.safe_dump(cfg, open(a.config, "w"))
    settings, model = load_model(a.config, a.weights, device)
    rng, summary = np.random.default_rng(0), []
    for k in a.ks:
        lcs = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.alerts}/{a.pattern}_k{k:02d}.parquet"))], ignore_index=True)
        if a.max_rows:
            lcs = lcs.sample(min(a.max_rows, len(lcs)), random_state=0).reset_index(drop=True)
        lab = lcs[["SNID", "lensed", "family", "subtype", "z", "n_images", "pop", "trigger_snr"]]
        df = pd.concat([lab, baseline_features(lcs), forecast_features(settings, model, lcs, device)], axis=1)
        df.to_parquet(out / f"features_k{k:02d}.parquet")
        enc = df[df["encodable"]].reset_index(drop=True)
        latent = [c for c in enc.columns if c.startswith("z") and c[1:].isdigit()] + ["z_dec", "elbo"]
        fc = [c for c in enc.columns if c.startswith("f_")]
        base = [c for c in enc.columns if c.startswith("b_")]
        sets = {"latent": latent, "forecast": fc, "baseline": base, "latent+forecast": latent + fc, "all": latent + fc + base}
        for sample, d in [("all", enc), ("zmatched", z_matched(enc, rng).reset_index(drop=True))]:
            row = {"k": k, "sample": sample, "n_alerts": len(df), "frac_encodable": df["encodable"].mean(),
                   "n_lensed": int(d["lensed"].sum()), "n_unlensed": int((~d["lensed"]).sum())}
            for name, c in sets.items():
                row[f"auc_{name}"] = cv_auc(d[c].to_numpy(float), d["lensed"].to_numpy(bool)) if len(d) else np.nan
            summary.append(row); print(row, flush=True)
    s = pd.DataFrame(summary); s.to_csv(out / "auc_vs_k.csv", index=False)
    (out / "auc_vs_k.md").write_text(s.to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()
