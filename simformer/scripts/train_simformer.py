#!/usr/bin/env python
"""Simformer proof of concept: infer N, image positions, magnifications and delays of lensed SNe Ia.

    python simformer/scripts/train_simformer.py prepare  --shards simulations/results/lensed_snia_slsim_peak --out simformer/results/poc/data.npz
    python simformer/scripts/train_simformer.py train    --data simformer/results/poc/data.npz --out simformer/results/poc --minutes 90
    python simformer/scripts/train_simformer.py evaluate --data simformer/results/poc/data.npz --out simformer/results/poc

Model and data layout: src/jolteon_lightcurvelynx/simformer.py. The last ``--n-test`` systems of the
cache (by global_system_id order, i.e. the last shards) are held out and never trained on.
"""

try:
    import torch  # noqa: F401
except ModuleNotFoundError:
    import sys as _sys

    _sys.exit(f"{__file__}: run this in the jolteon env; this Python is {_sys.executable}")
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jolteon_lightcurvelynx import simformer as sf  # noqa: E402
from jolteon_lightcurvelynx.runlog import start_log  # noqa: E402


def load(path, device):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def split(n, n_test, n_val):
    idx = np.arange(n)
    return idx[: n - n_test - n_val], idx[n - n_test - n_val: n - n_test], idx[n - n_test:]


def to_dev(d, idx, device):
    return (torch.as_tensor(d["X"][idx], device=device), torch.as_tensor(d["scalars"][idx], device=device),
            torch.as_tensor(d["theta"][idx], device=device), torch.as_tensor(d["n_images"][idx], device=device).long())


def n_group(n_images):
    """N -> balancing group: 0 = N = 1 (unlensed), 1 = N = 2, 2 = N >= 3 (as CLASS_NAMES)."""
    return np.minimum(np.asarray(n_images) - 1, 2)


def n_prob(logits, targs):
    """P(N | x) under the simulated prior. A --balance model learned P(N | x) with every group equally likely
    (N = 3 and 4 keep their relative frequency inside N >= 3), so its logits are shifted by log(group fraction)."""
    if targs.get("balance"):
        frac = np.asarray(targs["n_group_frac"])[n_group(np.arange(1, sf.N_CLASSES + 1))]
        logits = logits.float() + torch.log(torch.as_tensor(frac, device=logits.device, dtype=torch.float32))
    return torch.softmax(logits.float(), -1).cpu().numpy()


def cmd_prepare(args, log):
    dirs = [d for root in args.shards for d in sf.shard_dirs(root, args.selection, args.profile)[: args.max_shards or None]]  # cap per root
    log.info(f"preparing {len(dirs)} shards -> {args.out}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    d = sf.prepare(dirs, args.out, workers=args.workers, selection=args.selection, log=lambda m: None,
                   profile=args.profile)
    log.info(f"{len(d['theta'])} systems ({int(d['lensed'].sum())} lensed); N counts "
             f"{dict(zip(*np.unique(d['n_images'], return_counts=True)))}")


def cmd_train(args, log):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    d = load(args.data, dev)
    if args.no_template:
        d["X"][:, 1::2] = 0  # difference channels only: template channels (odd) zeroed
    if args.mu_param == "relative":
        d["theta"] = sf.relative_mu(d["theta"], d["n_images"])  # log10 |mu_k / mu_0|; |mu_0| not inferred
    tr, va, _ = split(len(d["theta"]), args.n_test, args.n_val)
    log.info(f"device {dev}; train {len(tr)}, val {len(va)}, test {args.n_test}; magnifications {args.mu_param}")
    Xtr, Str, Ttr, Ntr = to_dev(d, tr, dev)
    Xva, Sva, Tva, Nva = to_dev(d, va, dev)

    args.n_scalars = int(d["scalars"].shape[1])  # 18 (peak selection) or 30 (alert selection)
    args.selection = str(d["selection"]) if "selection" in d else "peak"
    model = sf.Simformer(d=args.width, depth=args.depth, encoder=args.encoder, attention=args.attention,
                         n_scalars=args.n_scalars, mu_param=args.mu_param, linear_flux=args.linear_flux).to(dev)
    log.info(f"variant {args.tag}: encoder {args.encoder}, attention {args.attention}, linear flux {args.linear_flux}")
    pres = model.present(Ntr).cpu().numpy()
    th = d["theta"][tr]
    # inactive tokens (never present): mean 0, std 1, so their (unused) values stay finite
    model.theta_mean.copy_(torch.tensor([th[pres[:, j], j].mean() if pres[:, j].any() else 0.0 for j in range(sf.N_THETA)]))
    model.theta_std.copy_(torch.tensor([th[pres[:, j], j].std() if pres[:, j].any() else 1.0 for j in range(sf.N_THETA)]))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=args.compile and dev.type == "cuda")
    loss_fn = torch.compile(model.loss) if args.compile else model.loss
    ema = copy.deepcopy(model).requires_grad_(False).eval() if args.ema else None  # weight average: evaluated and saved as "model"
    log.info(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
    grp = torch.as_tensor(n_group(Ntr.cpu().numpy()), device=dev)
    args.n_group_frac = [float((grp == g).float().mean()) for g in range(3)]  # simulated prior, for n_prob
    if args.balance:
        # Batches with N = 1, N = 2 and N >= 3 equally likely: draw a group, then a system within it.
        order = torch.argsort(grp, stable=True)
        sizes = torch.bincount(grp, minlength=3)
        starts = torch.cumsum(sizes, 0) - sizes
        log.info(f"balanced batches; train group sizes {sizes.tolist()} (N = 1, 2, >= 3)")

    t0, step, hist = time.time(), 0, []
    ck_path = Path(args.out) / "model.pt"
    if ck_path.exists() and not args.restart:
        # Resume after pre-emption (scavenger GPUs): weights, optimizer (if saved), step and elapsed time.
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        ca = ck.get("args", {})
        if (ca.get("encoder"), ca.get("no_template"), ca.get("balance", False), ca.get("mu_param", "absolute"),
                ca.get("linear_flux", False)) == (args.encoder, args.no_template, args.balance, args.mu_param, args.linear_flux):
            model.load_state_dict(ck.get("model_raw", ck["model"]))
            if ema is not None:
                ema.load_state_dict(ck["model"])
            if "opt" in ck:
                opt.load_state_dict(ck["opt"])
            hist = ck.get("history", [])
            step = int(ck.get("step", hist[-1]["step"] if hist else 0))
            t0 -= 60 * (hist[-1]["min"] if hist else 0.0)
            log.info(f"resuming from {ck_path} at step {step}" + ("" if "opt" in ck else " (no optimizer state saved)"))
    budget = args.minutes * 60
    while True:
        # Schedule over the step budget when one is given (same data seen by every variant), else over wall time;
        # --minutes still stops a step-budget run early as a safety cap.
        frac_time = min((time.time() - t0) / budget, 1.0)
        frac = max(min(step / args.max_steps, 1.0), frac_time if frac_time >= 1.0 else 0.0) if args.max_steps else frac_time
        # cosine over the whole budget, or wsd: flat, then a cosine decay over the last WSD_DECAY of it
        c = frac if args.schedule == "cosine" else max(frac - (1 - WSD_DECAY), 0.0) / WSD_DECAY
        lr = args.lr * min(1.0, step / 1000) * 0.5 * (1 + np.cos(np.pi * c))
        for g in opt.param_groups:
            g["lr"] = lr
        if args.balance:
            g = torch.randint(0, 3, (args.batch,), device=dev)
            idx = order[starts[g] + (torch.rand(args.batch, device=dev) * sizes[g]).long()]
        else:
            idx = torch.randint(0, len(tr), (args.batch,), device=dev)
        X, T = sf.augment(Xtr[idx].float(), Ttr[idx], int(torch.randint(4, (1,))), bool(torch.randint(2, (1,))))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            l_s, l_n = loss_fn(X, Str[idx], T, Ntr[idx])
        loss = l_s + args.n_weight * l_n
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - args.ema)
        step += 1
        if step % args.log_every == 0 or frac >= 1.0 or step == args.max_steps:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                vs, vn = [], []
                for s in range(0, len(va), 2048):
                    a, b = (ema if ema is not None else model).loss(Xva[s: s + 2048].float(), Sva[s: s + 2048], Tva[s: s + 2048], Nva[s: s + 2048])
                    vs.append(float(a)), vn.append(float(b))
            model.train()
            rec = {"step": step, "min": (time.time() - t0) / 60, "lr": lr, "train_score": float(l_s), "train_n": float(l_n),
                   "val_score": float(np.mean(vs)), "val_n": float(np.mean(vn))}
            hist.append(rec)
            log.info("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()))
            tmp = ck_path.with_suffix(".tmp")
            torch.save({"model": (ema if ema is not None else model).state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(args),
                        "history": hist, **({"model_raw": model.state_dict()} if ema is not None else {})}, tmp)
            tmp.replace(ck_path)  # atomic: a pre-emption mid-save cannot corrupt the checkpoint
        if frac >= 1.0 or step == args.max_steps:
            break
    log.info(f"trained {step} steps in {(time.time() - t0) / 60:.1f} min -> {Path(args.out) / 'model.pt'}")


def posterior_vs_truth(samp, truth, pres, n_img, med, lo, hi, names, summary, out, plt):
    """Posterior against truth for every theta token (lensed test systems, true N given).

    recovery.png: rows x, y, log10|mu|, log10 dt; columns image slot 0-3 (arrival order). Posterior median with
    16-84% bars against truth, coloured by N; each panel lists the bias (median of median - truth), the robust
    scatter (1.4826 MAD) and the fraction with |z| < 1, z = (median - truth) / half the 68% width.
    zscores.png: z per quantity (all present slots) against N(0, 1). Stats go to summary["recovery"]."""
    kind, slot = sf.token_kind(), sf.token_slot()
    mu_lab = "log10 |mu_k / mu_0|" if summary.get("mu_param") == "relative" else "log10 |mu|"
    quantities = ("x (\")", "y (\")", mu_lab, "log10 dt (d)")
    z = (med - truth) / np.clip((hi - lo) / 2, 1e-6, None)
    summary["recovery"] = {}
    fig, ax = plt.subplots(4, 4, figsize=(14, 13), layout="constrained")
    for q in range(4):
        for s in range(4):
            a = ax[q, s]
            js = np.flatnonzero((kind == q) & (slot == s))
            if not len(js):
                a.set_axis_off()
                a.text(0.5, 0.5, "no delay for image 0\n(reference)" if q == 3 else "", ha="center", va="center",
                       transform=a.transAxes)
                continue
            j = js[0]
            m = pres[:, j]
            if not m.any():
                a.set_axis_off()
                continue
            for nn, c in ((2, "C0"), (3, "C2"), (4, "C1")):
                mm = m & (n_img == nn)
                if mm.any():
                    a.errorbar(truth[mm, j], med[mm, j], yerr=[med[mm, j] - lo[mm, j], hi[mm, j] - med[mm, j]], fmt=".",
                               ms=3, alpha=0.45, elinewidth=0.4, color=c, label=f"N={nn}")
            lim = [np.nanmin(truth[m, j]), np.nanmax(truth[m, j])]
            pad = 0.05 * (lim[1] - lim[0] + 1e-9)
            a.plot([lim[0] - pad, lim[1] + pad], [lim[0] - pad, lim[1] + pad], "k:", lw=1)
            r = med[m, j] - truth[m, j]
            st = {"n": int(m.sum()), "bias": float(np.median(r)), "scatter": float(1.4826 * np.median(np.abs(r - np.median(r)))),
                  "frac_abs_z_lt_1": float(np.mean(np.abs(z[m, j]) < 1)), "median_68_width": float(np.median(hi[m, j] - lo[m, j]))}
            summary["recovery"][names[j]] = st
            a.text(0.03, 0.97, f"n {st['n']}\nbias {st['bias']:+.3f}\nscatter {st['scatter']:.3f}\n|z|<1: {st['frac_abs_z_lt_1']:.2f}",
                   transform=a.transAxes, va="top", fontsize=8, family="monospace")
            a.set(title=f"image {s}: {quantities[q]}", xlabel="truth", ylabel="posterior median (16-84%)")
            if q == 0 and s == 0:
                a.legend(fontsize=7, loc="lower right")
    fig.suptitle(f"posterior vs truth ({len(truth)} lensed test systems, true N given; images in arrival order)")
    fig.savefig(out / "recovery.png", dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), layout="constrained")
    grid = np.linspace(-4, 4, 200)
    for q in range(4):
        zz = z[pres & (kind == q)[None]]
        zz = zz[np.isfinite(zz)]
        ax[q].hist(np.clip(zz, -4, 4), bins=40, range=(-4, 4), density=True, color="0.6")
        ax[q].plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), "k-", lw=1, label="N(0, 1)")
        ax[q].set(title=f"{quantities[q]}: mean {np.mean(zz):+.2f}, sd {np.std(zz):.2f}", xlabel="(median - truth) / sigma_68")
    ax[0].legend(fontsize=8)
    fig.savefig(out / "zscores.png", dpi=100)
    plt.close(fig)


def cmd_evaluate(args, log):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(Path(args.out) / "model.pt", map_location=dev, weights_only=False)
    targs = ck["args"]
    model = sf.Simformer(d=targs["width"], depth=targs["depth"], encoder=targs.get("encoder", "cnn"), mu_param=targs.get("mu_param", "absolute"),
                         linear_flux=targs.get("linear_flux", False),
                         attention=targs.get("attention", "dense"), n_scalars=targs.get("n_scalars", 18)).to(dev).eval()
    model.load_state_dict(ck["model"])
    d = load(args.data, dev)
    if targs.get("no_template"):
        d["X"][:, 1::2] = 0  # as in training: template channels removed
    mu_param = targs.get("mu_param", "absolute")
    if mu_param == "relative":
        d["theta"] = sf.relative_mu(d["theta"], d["n_images"])  # as in training
    _, _, te = split(len(d["theta"]), targs["n_test"], targs["n_val"])
    X, S, T, N = to_dev(d, te, dev)
    X = X.float()
    out = Path(args.eval_dir or args.out)  # --eval-dir: e.g. a model tested on another galaxy profile's data
    out.mkdir(parents=True, exist_ok=True)
    summary = {"n_test": len(te), "data": str(args.data), "mu_param": mu_param}
    names = sf.theta_names()

    # --- training curve ---
    h = ck["history"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for k, lab in (("train_score", "train"), ("val_score", "val")):
        ax[0].plot([r["step"] for r in h], [r[k] for r in h], label=lab)
    for k, lab in (("train_n", "train"), ("val_n", "val")):
        ax[1].plot([r["step"] for r in h], [r[k] for r in h], label=lab)
    ax[0].set(xlabel="step", ylabel="denoising loss", yscale="log", title="score (theta | x, N)")
    ax[1].set(xlabel="step", ylabel="cross-entropy", title="number of images N")
    for a in ax:
        a.legend()
    fig.savefig(out / "training.png", dpi=110)
    plt.close(fig)

    # --- N classifier ---
    with torch.no_grad():
        logits = torch.cat([model.n_logits(model.encode(X[s: s + 4096], S[s: s + 4096])) for s in range(0, len(te), 4096)])
    prob = n_prob(logits, targs)
    n_true, n_pred = N.cpu().numpy(), prob.argmax(1) + 1
    if targs.get("balance"):  # also the uncorrected (equal-group prior) classifier
        raw = torch.softmax(logits.float(), -1).cpu().numpy().argmax(1) + 1
        summary["n_accuracy_balanced_prior"] = float((n_true == raw).mean())
        summary["n_recall_balanced_prior"] = {f"N{k}": float((raw[n_true == k] == k).mean()) for k in (1, 2, 4)}
    cm = np.zeros((sf.N_CLASSES, sf.N_CLASSES), int)
    for a, b in zip(n_true, n_pred):
        cm[a - 1, b - 1] += 1
    th = d["theta"][te]
    sep = np.array([_max_sep(t, n) for t, n in zip(th, n_true)])
    per = d["scalars"].shape[1] // len(sf.BANDS)  # scalars per band: present, seeing, log sigma[, is_trigger, days]
    seeing = np.array([np.nanmin(np.where(s[0::per] > 0, s[1::per], np.nan)) for s in d["scalars"][te]])
    res = sep / seeing
    summary["n_accuracy"] = float((n_true == n_pred).mean())
    summary["n_confusion_rows_true_cols_pred_N1to4"] = cm.tolist()
    bins = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    show = [k for k in range(sf.N_CLASSES) if cm[k].sum() > 20]  # N with enough test systems (N = 3 is rare)
    im = ax[0].imshow(cm[np.ix_(show, show)] / cm[show].sum(1, keepdims=True).clip(1), vmin=0, vmax=1, cmap="Blues")
    for i, a in enumerate(show):
        for j, b in enumerate(show):
            ax[0].text(j, i, f"{cm[a, b]}", ha="center", va="center")
    lab_n = [str(k + 1) for k in show]
    ax[0].set(xticks=range(len(show)), yticks=range(len(show)), xticklabels=lab_n, yticklabels=lab_n, xlabel="predicted N",
              ylabel="true N", title=f"N classifier (test, accuracy {summary['n_accuracy']:.3f})")
    fig.colorbar(im, ax=ax[0], label="fraction of row")
    is_lensed = d["lensed"][te].astype(bool)
    if (~is_lensed).any() and is_lensed.any():
        from sklearn.metrics import roc_auc_score, roc_curve

        p_lensed = 1.0 - prob[:, 0]
        summary["lensed_vs_unlensed_auc"] = float(roc_auc_score(is_lensed, p_lensed))
        fpr, tpr, _ = roc_curve(is_lensed, p_lensed)
        summary["tpr_at_fpr_1e-3"] = float(np.interp(1e-3, fpr, tpr))
        summary["tpr_at_fpr_1e-2"] = float(np.interp(1e-2, fpr, tpr))
    if "cc" in d and 0 < d["cc"][te].sum() < len(te):  # Ia + CC cache: the same numbers per SN type
        from sklearn.metrics import roc_auc_score, roc_curve

        summary["by_type"] = {}
        for name, m in (("Ia", ~d["cc"][te].astype(bool)), ("CC", d["cc"][te].astype(bool))):
            t = {"n": int(m.sum()), "n_accuracy": float((n_true[m] == n_pred[m]).mean()),
                 "n_recall": {f"N{k}": float((n_pred[m & (n_true == k)] == k).mean()) for k in (1, 2, 4) if (m & (n_true == k)).any()}}
            if 0 < is_lensed[m].sum() < m.sum():
                fpr, tpr, _ = roc_curve(is_lensed[m], 1.0 - prob[m, 0])
                t.update(lensed_vs_unlensed_auc=float(roc_auc_score(is_lensed[m], 1.0 - prob[m, 0])),
                         **{"tpr_at_fpr_1e-3": float(np.interp(1e-3, fpr, tpr))})
            summary["by_type"][name] = t
    quad = n_true == 4
    for sel, lab in ((n_true == 2, "true doubles: P(N=2)"), (quad, "true quads: P(N=4)")):
        p = prob[sel, 1] if lab.startswith("true doubles") else prob[sel, 3]
        b = np.digitize(res[sel], bins) - 1
        c = [(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)]
        m = [np.mean(p[b == i]) if np.sum(b == i) > 5 else np.nan for i in range(len(bins) - 1)]
        ax[1].plot(c, m, "o-", label=lab)
    ax[1].set(xlabel="largest image separation / best seeing", ylabel="mean probability of true N", ylim=(0, 1.02),
              title="N classifier vs resolution")
    ax[1].axvline(1, color="gray", ls=":")
    ax[1].legend()
    fig.savefig(out / "n_classifier.png", dpi=110)
    plt.close(fig)

    # --- posteriors given true N ---
    rng = np.random.default_rng(0)
    k = min(args.n_posterior, len(te))
    lensed_idx = np.flatnonzero(d["lensed"][te]) if "lensed" in d else np.arange(len(te))
    k = min(k, len(lensed_idx))
    sub = np.sort(rng.choice(lensed_idx, k, replace=False))  # unlensed: |mu| = 1 exactly, coverage degenerate
    t = time.time()
    samp = model.sample(X[sub], S[sub], N[sub], args.n_samples, steps=args.steps).cpu().numpy()
    log.info(f"sampled {k} x {args.n_samples} in {time.time() - t:.0f}s")
    truth = th[sub]
    pres = model.present(N[sub]).cpu().numpy()

    # coverage: fraction of truths inside central credible intervals
    levels = np.linspace(0.05, 0.95, 19)
    rank = (samp < truth[:, None, :]).mean(1)  # (k, N_THETA)
    groups = {"positions x, y": [0, 1], "log10 |mu|": [2], "log10 dt": [3]}
    kind = sf.token_kind()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    summary["coverage"] = {}
    for g, kinds in groups.items():
        r = rank[pres & np.isin(kind, kinds)[None]]
        cov = [np.mean(np.abs(r - 0.5) <= lv / 2) for lv in levels]
        summary["coverage"][g] = {f"{lv:.2f}": float(c) for lv, c in zip(levels, cov)}
        ax[0].plot(levels, cov, "o-", ms=3, label=g)
    ax[0].plot([0, 1], [0, 1], "k:")
    ax[0].set(xlabel="credible level", ylabel="empirical coverage", title=f"calibration ({k} test systems, true N)")
    ax[0].legend()
    # posterior median vs truth for the first delay and the first magnification
    med = np.nanmedian(samp, 1)
    lo, hi = np.nanpercentile(samp, 16, 1), np.nanpercentile(samp, 84, 1)
    jmu, labmu = (6, "log10 |mu1 / mu0| (2nd to arrive)") if mu_param == "relative" else (2, "log10 |mu| (first image)")
    for j, lab, c in ((3 + 3, "log10 dt (image 2nd to arrive)", "C0"), (jmu, labmu, "C1")):
        ax[1].errorbar(truth[:, j], med[:, j], yerr=[med[:, j] - lo[:, j], hi[:, j] - med[:, j]], fmt=".", ms=3, alpha=0.4,
                       color=c, label=lab, elinewidth=0.5)
    lim = [np.nanmin(truth[:, [2, 6]]) - 0.2, np.nanmax(truth[:, [2, 6]]) + 0.2]
    ax[1].plot(lim, lim, "k:")
    ax[1].set(xlabel="truth", ylabel="posterior median (16-84%)", title="recovery")
    ax[1].legend(fontsize=8)
    fig.savefig(out / "calibration.png", dpi=110)
    plt.close(fig)
    width = (hi - lo)
    summary["median_68_width"] = {names[j]: float(np.nanmedian(width[pres[:, j], j])) if pres[:, j].any() else float("nan")
                                  for j in range(sf.N_THETA)}
    summary["prior_68_width"] = {names[j]: float(np.nan) if not pres[:, j].any() else float(np.subtract(*np.nanpercentile(th[:, j][model.present(N).cpu().numpy()[:, j]], [84, 16])))
                                 for j in range(sf.N_THETA)}
    posterior_vs_truth(samp, truth, pres, N[sub].cpu().numpy(), med, lo, hi, names, summary, out, plt)
    np.savez_compressed(out / "posterior_samples.npz", samples=samp.astype(np.float32), truth=truth, present=pres,
                        n_images=N[sub].cpu().numpy(), test_index=te[sub], theta_names=np.array(names),
                        **({"global_system_id": d["global_system_id"][te[sub]]} if "global_system_id" in d else {}),
                        **({"extra": d["extra"][te[sub]], "extra_names": d["extra_names"]} if "extra" in d else {}))

    # --- all-in-one: delays given x alone vs given x and the true positions + magnifications ---
    dbl = sub[n_true[sub] == 2][: min(200, k)]
    cond = torch.zeros(len(dbl), sf.N_THETA, dtype=torch.bool, device=dev)
    cond[:, [0, 1, 2, 3, 4, 5]] = True  # both images' x, y, log mu; infer log dt1
    Tc = torch.as_tensor(th[dbl], device=dev)
    s_free = model.sample(X[dbl], S[dbl], N[dbl], args.n_samples, steps=args.steps).cpu().numpy()[:, :, 6]
    s_cond = model.sample(X[dbl], S[dbl], N[dbl], args.n_samples, steps=args.steps, theta_cond=Tc, cond=cond).cpu().numpy()[:, :, 6]
    w_free = np.subtract(*np.percentile(s_free, [84, 16], 1))
    w_cond = np.subtract(*np.percentile(s_cond, [84, 16], 1))
    r_free = (s_free < th[dbl, 6][:, None]).mean(1)
    r_cond = (s_cond < th[dbl, 6][:, None]).mean(1)
    summary["all_in_one_doubles"] = {"n": len(dbl), "median_68_width_log10dt_given_x": float(np.median(w_free)),
                                     "median_68_width_log10dt_given_x_and_lens_images": float(np.median(w_cond)),
                                     "coverage68_given_x": float(np.mean(np.abs(r_free - 0.5) <= 0.34)),
                                     "coverage68_given_x_and_lens_images": float(np.mean(np.abs(r_cond - 0.5) <= 0.34))}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    ax[0].hist(w_free, 30, histtype="step", label="p(dt | stamps)")
    ax[0].hist(w_cond, 30, histtype="step", label="p(dt | stamps, true positions & |mu|)")
    ax[0].set(xlabel="68% width of log10 dt posterior", ylabel="test doubles", title="one network, two conditionals")
    ax[0].legend(fontsize=8)
    md_f, md_c = np.median(s_free, 1), np.median(s_cond, 1)
    ax[1].scatter(th[dbl, 6], md_f, s=6, label="given stamps")
    ax[1].scatter(th[dbl, 6], md_c, s=6, label="given stamps + positions & |mu|")
    l2 = [th[dbl, 6].min() - 0.2, th[dbl, 6].max() + 0.2]
    ax[1].plot(l2, l2, "k:")
    ax[1].set(xlabel="true log10 dt (days)", ylabel="posterior median", title="doubles: delay recovery")
    ax[1].legend(fontsize=8)
    fig.savefig(out / "all_in_one.png", dpi=110)
    plt.close(fig)

    # --- example posteriors on the stamps: most resolved, median, least resolved test systems ---
    order = np.argsort(res[sub])[::-1]
    picks = [order[0], order[len(order) // 10], order[len(order) // 2]]
    fig, ax = plt.subplots(len(picks), 3, figsize=(11, 3.6 * len(picks)), layout="constrained")
    half = sf.CROP / 2 * sf.PIXEL_SCALE
    for row, i in enumerate(picks):
        g = sub[i]
        scal = d["scalars"][te][g]
        peak = d["X"][te][g, 0::2].reshape(len(sf.BANDS), -1).max(1).astype(float)
        b = int(np.argmax(np.where(scal[0::per] > 0, peak, -np.inf)))  # band where the SN is brightest
        ax[row, 0].imshow(d["X"][te][g, 2 * b].astype(float), origin="lower", cmap="magma", extent=[half, -half, -half, half])
        n = n_true[g]
        for kk in range(n):
            base = 0 if kk == 0 else 3 + 4 * (kk - 1)
            ax[row, 0].scatter(samp[i, :, base], samp[i, :, base + 1], s=1, alpha=0.15, color=f"C{kk}")
            ax[row, 0].scatter(truth[i, base], truth[i, base + 1], marker="x", s=80, color="w", lw=2)
        ax[row, 0].set(xlim=(half, -half), ylim=(-half, half), xlabel="x (arcsec, east left)",
                       title=f"{sf.BANDS[b]}-band difference, N={n} (P={prob[g, n - 1]:.2f})\nsep/seeing {res[g]:.2f}")
        for kk in range(n):
            base = 0 if kk == 0 else 3 + 4 * (kk - 1)
            if not pres[i, base + 2]:
                continue  # relative magnifications: no |mu_0|
            ax[row, 1].hist(samp[i, :, base + 2], 40, histtype="step", color=f"C{kk}", density=True)
            ax[row, 1].axvline(truth[i, base + 2], color=f"C{kk}", ls="--")
            if kk:
                ax[row, 2].hist(samp[i, :, base + 3], 40, histtype="step", color=f"C{kk}", density=True)
                ax[row, 2].axvline(truth[i, base + 3], color=f"C{kk}", ls="--")
        ax[row, 1].set(xlabel=("log10 |mu_k / mu_0|" if mu_param == "relative" else "log10 |mu|") + " per image (dashed = truth)")
        ax[row, 2].set(xlabel="log10 dt (days) relative to first image")
    fig.savefig(out / "examples.png", dpi=100)
    plt.close(fig)

    summary["embedding"] = embedding_analysis(model, X, S, d, te, n_true, res, out, plt)
    if "lensed" in d and 0 < d["lensed"][te].sum() < len(te):
        summary["classification_outcomes"] = classification_outcomes(prob, d, te, n_true, res, out, plt,
                                                                     emb=np.load(out / "embedding.npz")["umap"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log.info(json.dumps(summary, indent=1)[:3000])


def embedding_analysis(model, X, S, d, te, n_true, res, out, plt):
    """Pooled stamp-encoder features of the test set (what the N head sees), projected with PCA and
    UMAP and coloured by class, N, z_s, resolution and S/N. Also: how linearly separable lensed vs
    unlensed and N are in the raw features (5-fold logistic regression accuracy)."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler

    with torch.no_grad():
        feats = torch.cat([model.encode(X[s: s + 4096], S[s: s + 4096]).mean(1).float()
                           for s in range(0, len(te), 4096)]).cpu().numpy()
    f = StandardScaler().fit_transform(feats)
    pca = PCA(50).fit(f)
    out_sum = {"pca_var_explained_2": float(pca.explained_variance_ratio_[:2].sum()),
               "pca_components_for_90pct": int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9) + 1)}
    lensed = d["lensed"][te].astype(bool) if "lensed" in d else np.ones(len(te), bool)
    lr = LogisticRegression(max_iter=2000)
    if (~lensed).any():
        out_sum["linear_probe_lensed_acc"] = float(cross_val_score(lr, f, lensed, cv=5).mean())
    out_sum["linear_probe_N_acc"] = float(cross_val_score(lr, f, n_true, cv=5).mean())
    try:
        import umap

        emb = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(f)
        method = "UMAP"
    except Exception:  # noqa: BLE001
        emb, method = pca.transform(f)[:, :2], "PCA"
    p2 = pca.transform(f)[:, :2]
    z = d["extra"][te][:, 0]
    snr = d["extra"][te][:, 3]
    colourings = [("lensed (1) / unlensed (0)", lensed.astype(float), "coolwarm", None),
                  ("N images", n_true.astype(float), "viridis", None),
                  ("z_s", z, "plasma", None),
                  ("log10 sep / seeing (lensed)", np.where(lensed, np.log10(np.clip(res, 1e-2, None)), np.nan), "magma", None),
                  ("log10 peak S/N", np.log10(snr), "cividis", None)]
    fig, ax = plt.subplots(2, len(colourings), figsize=(4.2 * len(colourings), 8), layout="constrained")
    for c, (name, val, cmap, _) in enumerate(colourings):
        for r, (xy, lab) in enumerate(((emb, method), (p2, "PCA"))):
            ok = np.isfinite(val)
            sc = ax[r, c].scatter(xy[ok, 0], xy[ok, 1], c=val[ok], s=2, cmap=cmap, alpha=0.6, rasterized=True)
            ax[r, c].set(title=f"{lab}: {name}", xticks=[], yticks=[])
            fig.colorbar(sc, ax=ax[r, c], shrink=0.8)
    fig.savefig(out / "embedding.png", dpi=90)
    plt.close(fig)
    np.savez(out / "embedding.npz", features=feats, umap=emb, pca2=p2, lensed=lensed, n_images=n_true, z=z, res=res, snr=snr)
    return out_sum


WSD_DECAY = 0.2  # --schedule wsd: fraction of the step budget spent decaying
OUTCOMES = ("TP", "FP", "FN", "TN")
CLASS_NAMES = ("N=1 (unlensed)", "N=2", "N>=3")
CLASS_COLOURS = ("#1b9e77", "#d95f02", "#7570b3")  # one colour per class (colour-blind safe)


def image_classes(n_images):
    """N -> class index: 0 = N = 1 (unlensed), 1 = N = 2, 2 = N >= 3 (quads and the rare triples)."""
    return np.clip(np.asarray(n_images) - 1, 0, 2)


def classification_outcomes(prob, d, te, n_true, res, out, plt, emb=None, n_examples=2):
    """Per-class TP / FP / FN / TN for the three image classes, one class versus the rest.

    Classes: N = 1 (unlensed), N = 2, N >= 3 (P(N = 3) + P(N = 4)); predicted class = the most probable.
    For class c: TP = true c and predicted c; FN = true c, predicted another; FP = predicted c, true another;
    TN = neither. Writes ``outcomes_examples.png`` (one row per class, ``n_examples`` systems per outcome:
    difference and template stamps of the trigger band, or the band where the SN is brightest; errors most
    confident first, the rest at random), ``outcomes_properties.png`` (3x3 confusion matrix; z_s,
    separation / seeing and detection S/N for each class's TP (solid) and FN (dashed); the embedding by
    true class with misclassified systems ringed in the predicted class's colour) and ``outcomes.npz``.
    Returns per-class counts, precision and recall, and the confusion matrix.
    """
    p3 = np.stack([prob[:, 0], prob[:, 1], prob[:, 2:].sum(1)], axis=1)
    true_c, pred_c = image_classes(n_true), p3.argmax(1)
    cm = np.zeros((3, 3), int)
    for a, b in zip(true_c, pred_c):
        cm[a, b] += 1
    summary = {"classes": list(CLASS_NAMES), "confusion_rows_true_cols_pred": cm.tolist(),
               "accuracy": float(np.trace(cm) / cm.sum())}
    outcome = {}
    for c, name in enumerate(CLASS_NAMES):
        t, p = true_c == c, pred_c == c
        outcome[c] = {"TP": t & p, "FP": ~t & p, "FN": t & ~p, "TN": ~t & ~p}
        k = {o: int(m.sum()) for o, m in outcome[c].items()}
        summary[name] = {**k, "precision": k["TP"] / max(k["TP"] + k["FP"], 1), "recall": k["TP"] / max(k["TP"] + k["FN"], 1)}
    np.savez(out / "outcomes.npz", true_class=true_c, pred_class=pred_c, p_class=p3, global_system_id=d["global_system_id"][te],
             lensed=d["lensed"][te], class_names=np.array(CLASS_NAMES))

    extra = dict(zip([str(x) for x in d["extra_names"]], d["extra"][te].T))
    z, snr = extra["z_s"], extra.get("trigger_snr", extra.get("peak_snr_max"))
    snr_name = "trigger S/N" if "trigger_snr" in extra else "peak S/N"
    per = d["scalars"].shape[1] // len(sf.BANDS)
    half = sf.CROP / 2 * sf.PIXEL_SCALE
    ext = [half, -half, -half, half]
    rng = np.random.default_rng(1)

    # --- example cutouts: rows = classes, column groups = outcomes ---
    ncol = 2 * n_examples * len(OUTCOMES)
    fig, ax = plt.subplots(3, ncol, figsize=(1.75 * ncol, 2.9 * 3), squeeze=False, layout="constrained")
    for c, name in enumerate(CLASS_NAMES):
        for go, o in enumerate(OUTCOMES):
            idx = np.flatnonzero(outcome[c][o])
            if o == "FP":    # most confident: highest P(class c) among the wrongly called
                idx = idx[np.argsort(-p3[idx, c])]
            elif o == "FN":  # most confident: lowest P(class c) among the missed
                idx = idx[np.argsort(p3[idx, c])]
            else:
                idx = rng.permutation(idx)
            for e in range(n_examples):
                a_d, a_t = ax[c, 2 * (go * n_examples + e)], ax[c, 2 * (go * n_examples + e) + 1]
                for a in (a_d, a_t):
                    a.set_xticks([]), a.set_yticks([])
                    for sp in a.spines.values():
                        sp.set_edgecolor(CLASS_COLOURS[c]), sp.set_linewidth(2)
                if e == 0:
                    a_d.text(0.0, 1.32, f"{o} ({int(outcome[c][o].sum())})", transform=a_d.transAxes, fontsize=11,
                             fontweight="bold", color=CLASS_COLOURS[c])
                if e >= len(idx):
                    a_d.set_axis_off(), a_t.set_axis_off()
                    continue
                i = idx[e]
                g = te[i]
                s = d["scalars"][g]
                if per >= 5:  # alert selection: the band that triggered
                    b = int(np.argmax(s[3::per]))
                else:         # peak selection: the band where the SN is brightest
                    b = int(np.argmax(np.where(s[0::per] > 0, d["X"][g, 0::2].reshape(len(sf.BANDS), -1).max(1).astype(float), -np.inf)))
                a_d.imshow(d["X"][g, 2 * b].astype(float), origin="lower", cmap="magma", extent=ext)
                a_t.imshow(d["X"][g, 2 * b + 1].astype(float), origin="lower", cmap="viridis", extent=ext)
                k = int(n_true[i])
                for kk in range(k):  # true image positions
                    base = 0 if kk == 0 else 3 + 4 * (kk - 1)
                    a_d.scatter(d["theta"][g, base], d["theta"][g, base + 1], marker="+", s=45, c="cyan", lw=1)
                a_d.set(xlim=(half, -half), ylim=(-half, half))
                tc, pc = CLASS_NAMES[true_c[i]].split(" ")[0], CLASS_NAMES[pred_c[i]].split(" ")[0]
                a_d.set_title(f"{sf.BANDS[b]} diff\ntrue {tc}, pred {pc}", fontsize=7.5)
                a_t.set_title(f"P({CLASS_NAMES[c].split(' ')[0]})={p3[i, c]:.2f}\nz {z[i]:.2f}, S/N {snr[i]:.0f}"
                              + (f", s/s {res[i]:.2f}" if k > 1 else ""), fontsize=7.5)
        ax[c, 0].set_ylabel(CLASS_NAMES[c], fontsize=12, fontweight="bold", color=CLASS_COLOURS[c])
    fig.suptitle(f"Per-class outcomes on {len(te)} test systems (one class vs the rest; predicted class = most probable). "
                 "Frame colour = the row's class; cyan + = true SN image positions; s/s = image separation / seeing; "
                 "errors most confident first.", fontsize=9)
    fig.savefig(out / "outcomes_examples.png", dpi=95)
    plt.close(fig)

    # --- confusion, what drives the misses, embedding ---
    ncols = 4 + (emb is not None)
    fig, ax = plt.subplots(1, ncols, figsize=(4.3 * ncols, 4.0), layout="constrained")
    frac = cm / cm.sum(1, keepdims=True).clip(1)
    ax[0].imshow(frac, vmin=0, vmax=1, cmap="Greys")
    for a in range(3):
        for b in range(3):
            ax[0].text(b, a, f"{cm[a, b]}\n{frac[a, b]:.3f}", ha="center", va="center", fontsize=8,
                       color="w" if frac[a, b] > 0.5 else "k")
    short = [n.split(" ")[0] for n in CLASS_NAMES]
    ax[0].set(xticks=range(3), yticks=range(3), xticklabels=short, yticklabels=short, xlabel="predicted", ylabel="true",
              title=f"confusion (accuracy {summary['accuracy']:.4f})")
    for t, lab in zip(ax[0].get_yticklabels(), range(3)):
        t.set_color(CLASS_COLOURS[lab])
    for t, lab in zip(ax[0].get_xticklabels(), range(3)):
        t.set_color(CLASS_COLOURS[lab])
    panels = [("z_s", z, False), ("image separation / seeing (lensed)", np.where(n_true > 1, res, np.nan), True),
              (snr_name, snr, True)]
    for col, (name, val, logx) in enumerate(panels, start=1):
        ok = np.isfinite(val) & ((val > 0) if logx else True)
        v = np.where(ok, np.log10(np.where(ok, val, 1.0)) if logx else val, np.nan)
        bins = np.linspace(np.nanmin(v), np.nanmax(v), 35)
        for c in range(3):
            for o, ls in (("TP", "-"), ("FN", "--")):
                sel = outcome[c][o] & ok
                if sel.sum() > 0:
                    ax[col].hist(v[sel], bins, histtype="step", density=True, lw=1.6, ls=ls, color=CLASS_COLOURS[c],
                                 label=f"{short[c]} {o} ({int(sel.sum())})")
        ax[col].set(xlabel=("log10 " if logx else "") + name, ylabel="density", title="solid = TP, dashed = FN")
        ax[col].legend(fontsize=6.5)
    if emb is not None:
        a = ax[-1]
        for c in range(3):
            sel = true_c == c
            a.scatter(emb[sel, 0], emb[sel, 1], s=2, c=CLASS_COLOURS[c], alpha=0.35, rasterized=True, label=f"true {short[c]}")
        wrong = true_c != pred_c
        a.scatter(emb[wrong, 0], emb[wrong, 1], s=22, facecolors=[CLASS_COLOURS[c] for c in true_c[wrong]],
                  edgecolors=[CLASS_COLOURS[c] for c in pred_c[wrong]], linewidths=1.6, label="misclassified (fill true, ring predicted)")
        a.set(title="encoder embedding (UMAP)", xticks=[], yticks=[])
        a.legend(markerscale=2, fontsize=6.5)
    fig.savefig(out / "outcomes_properties.png", dpi=110)
    plt.close(fig)
    return summary


def cmd_classification(args, log):
    """Lensed-vs-unlensed outcome analysis (classification_outcomes) for a trained variant, without
    re-running the posterior sampling of ``evaluate``. Uses the variant's embedding.npz if present."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(Path(args.out) / "model.pt", map_location=dev, weights_only=False)
    targs = ck["args"]
    model = sf.Simformer(d=targs["width"], depth=targs["depth"], encoder=targs.get("encoder", "cnn"), mu_param=targs.get("mu_param", "absolute"),
                         linear_flux=targs.get("linear_flux", False),
                         attention=targs.get("attention", "dense"), n_scalars=targs.get("n_scalars", 18)).to(dev).eval()
    model.load_state_dict(ck["model"])
    d = load(args.data, dev)
    if targs.get("no_template"):
        d["X"][:, 1::2] = 0
    _, _, te = split(len(d["theta"]), targs["n_test"], targs["n_val"])
    X, S, _, N = to_dev(d, te, dev)
    with torch.no_grad():
        logits = torch.cat([model.n_logits(model.encode(X[s: s + 2048].float(), S[s: s + 2048])) for s in range(0, len(te), 2048)])
    prob = n_prob(logits, targs)
    n_true = N.cpu().numpy()
    th = d["theta"][te]
    per = d["scalars"].shape[1] // len(sf.BANDS)
    seeing = np.array([np.nanmin(np.where(s[0::per] > 0, s[1::per], np.nan)) for s in d["scalars"][te]])
    res = np.array([_max_sep(t, n) for t, n in zip(th, n_true)]) / seeing
    emb_file = Path(args.out) / "embedding.npz"
    emb = np.load(emb_file)["umap"] if emb_file.exists() else None
    s = classification_outcomes(prob, d, te, n_true, res, Path(args.out), plt, emb=emb, n_examples=args.n_examples)
    p = Path(args.out) / "summary.json"
    if p.exists():
        full = json.loads(p.read_text())
        full["classification_outcomes"] = s
        p.write_text(json.dumps(full, indent=1))
    log.info(json.dumps(s, indent=1))


def cmd_compare(args, log):
    """Table of the variants' summaries (results/<out>/<tag>/summary.json) -> compare.md and log."""
    rows = []
    for tag in args.tags:
        p = Path(args.out) / tag / "summary.json"
        if not p.exists():
            log.info(f"{tag}: no summary.json yet")
            continue
        s = json.loads(p.read_text())
        mp = p.parent / "model.pt" if (p.parent / "model.pt").exists() else p.parent.parent / "model.pt"  # tag/on_<data>
        ck = torch.load(mp, map_location="cpu", weights_only=False)
        h = ck["history"][-1]
        cov = {g: np.mean([abs(float(v) - float(lv)) for lv, v in c.items()]) for g, c in s["coverage"].items()}
        w = s["median_68_width"]
        rows.append([tag, f"{h['step']}", f"{h['val_score']:.3f}", f"{s['n_accuracy']:.4f}",
                     f"{s.get('lensed_vs_unlensed_auc', float('nan')):.4f}", f"{s.get('tpr_at_fpr_1e-3', float('nan')):.3f}",
                     f"{max(cov.values()):.3f}", f"{np.mean([w['x0'], w['y0']]):.3f}", s.get("mu_param", "absolute")[:3],
                     f"{w['logmu0']:.3f}", f"{w['logmu1']:.3f}", f"{w['logdt1']:.3f}",
                     f"{s['embedding'].get('linear_probe_lensed_acc', float('nan')):.3f}", f"{s['embedding']['linear_probe_N_acc']:.3f}"])
    head = ["variant", "steps", "val loss", "N acc", "lensed AUC", "TPR@FPR=1e-3", "max |coverage err|", "68% x0,y0 (\")",
            "mu", "68% logmu0", "68% logmu1 (rel: mu1/mu0)", "68% logdt1", "probe lensed", "probe N"]
    md = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows)
    (Path(args.out) / args.name).write_text(md + "\n")
    log.info("\n" + md)


def _max_sep(t, n):
    xs = [t[0]] + [t[3 + 4 * (k - 1)] for k in range(1, n)]
    ys = [t[1]] + [t[4 + 4 * (k - 1)] for k in range(1, n)]
    xs, ys = np.array(xs), np.array(ys)
    return float(np.max(np.hypot(xs[:, None] - xs[None], ys[:, None] - ys[None])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--out", default="simformer/results/poc/data.npz")
    a.add_argument("--max-shards", type=int, default=0)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--profile", default="", help="galaxy-profile suffix of the shard files (run_images.py --galaxy-profile)")
    a.add_argument("--selection", choices=sf.SELECTIONS, default="peak",
                   help="peak: metadata.parquet + peak_stamps.npz; alert: alert_metadata.parquet + alert_stamps.npz")
    a.add_argument("--shards", nargs="+", default=["simulations/results/lensed_snia_slsim_peak"])
    for name in ("train", "evaluate"):
        a = sub.add_parser(name)
        a.add_argument("--data", default="simformer/results/poc/data.npz")
        a.add_argument("--out", default="simformer/results/poc")
        a.add_argument("--tag", default="", help="variant name: outputs go to <out>/<tag>")
        if name == "train":
            a.add_argument("--minutes", type=float, default=90)
            a.add_argument("--max-steps", type=int, default=0)
            a.add_argument("--batch", type=int, default=512)
            a.add_argument("--lr", type=float, default=3e-4)
            a.add_argument("--width", type=int, default=256)
            a.add_argument("--depth", type=int, default=6)
            a.add_argument("--n-weight", type=float, default=0.5)
            a.add_argument("--n-test", type=int, default=5000)
            a.add_argument("--n-val", type=int, default=5000)
            a.add_argument("--log-every", type=int, default=500)
            a.add_argument("--restart", action="store_true", help="ignore an existing <out>/model.pt (default: resume from it)")
            a.add_argument("--seed", type=int, default=0)
            a.add_argument("--encoder", choices=sf.ENCODERS, default="cnn")
            a.add_argument("--attention", choices=sf.ATTENTIONS, default="dense")
            a.add_argument("--balance", action="store_true",
                           help="equal N = 1 / N = 2 / N >= 3 batches; evaluation shifts P(N | x) back to the simulated prior")
            a.add_argument("--mu-param", choices=sf.MU_PARAMS, default="absolute",
                           help="relative: infer log10 |mu_k / mu_0| (k >= 1, image 0 first to arrive) instead of each log10 |mu_k|")
            a.add_argument("--compile", action="store_true", help="torch.compile the training loss, fused AdamW")
            a.add_argument("--ema", type=float, default=0.0, help="weight-average decay (e.g. 0.999); 0 = off")
            a.add_argument("--schedule", choices=("cosine", "wsd"), default="cosine",
                           help="wsd: constant lr, cosine decay over the last WSD_DECAY of the steps")
            a.add_argument("--linear-flux", action="store_true",
                           help="add a linear difference-flux channel per band (sinh of the stored asinh stamps) to the encoder input")
            a.add_argument("--no-template", action="store_true",
                           help="zero the template channels (difference stamps only), e.g. to test for galaxy-light shortcuts")
        else:
            a.add_argument("--n-posterior", type=int, default=500)
            a.add_argument("--eval-dir", help="write the evaluation here instead of --out (the model is read from --out)")
            a.add_argument("--n-samples", type=int, default=500)
            a.add_argument("--steps", type=int, default=256)
    a = sub.add_parser("classification", help="per-class (N = 1, 2, >= 3) TP/FP/FN/TN figures for a trained variant")
    a.add_argument("--data", default="simformer/results/poc/data.npz")
    a.add_argument("--out", default="simformer/results/poc")
    a.add_argument("--tag", default="")
    a.add_argument("--n-examples", type=int, default=2, help="examples per class and outcome")
    a = sub.add_parser("compare")
    a.add_argument("--out", default="simformer/results/poc")
    a.add_argument("--tags", nargs="+", required=True)
    a.add_argument("--name", default="compare.md", help="table file name in --out")
    args = p.parse_args()
    if args.cmd in ("train", "evaluate", "classification"):
        if args.tag:
            args.out = str(Path(args.out) / args.tag)
        Path(args.out).mkdir(parents=True, exist_ok=True)
    log = start_log(f"simformer_{args.cmd}" + (f"_{args.tag}" if getattr(args, "tag", "") else ""))
    {"prepare": cmd_prepare, "train": cmd_train, "evaluate": cmd_evaluate, "classification": cmd_classification,
     "compare": cmd_compare}[args.cmd](args, log)


if __name__ == "__main__":
    main()
