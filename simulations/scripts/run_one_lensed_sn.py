#!/usr/bin/env python
"""End-to-end test: simulate a lensed SN Ia, render every visit's postage stamp, and plot them.

    python simulations/scripts/run_one_lensed_sn.py --seed 0                    # the first system drawn, bright or not
    python simulations/scripts/run_one_lensed_sn.py --min-snr 10 --min-images 2 # search for a bright one
    python simulations/scripts/run_one_lensed_sn.py --min-snr 5 --min-images 2 --min-separation 1.0   # a resolved one
    python simulations/scripts/run_one_lensed_sn.py --table <SLSim population CSV> ...

Most systems drawn by SN rate are too faint to see (no detectability weighting), so with --min-snr
the script draws candidate systems in batches of --batch and keeps the brightest: ranked by the
number of SN images detected (an image counts if its light curve reaches S/N >= --detect-snr at some
epoch), then by peak light-curve S/N. It stops once a system has peak S/N >= --min-snr and at least
--min-images detected images, or after --max-systems. Only that system is rendered.

Outputs in --out: lightcurves.pkl (the chosen system), images/system_*.npz, summary.png, and
stamps.png: one row per epoch with science | template (noisy coadd) | difference, labelled with
MJD, band, seeing and the SN's matched-filter S/N in that epoch.

Chain: a lens system drawn from the SLSim population table (by SN-rate probability) -> caustics
solves the images for a source inside the multiple-imaging region -> BayeSN G26x light curves via
lightcurvelynx on the OpSim baseline (sky position and t0 drawn over the survey; host and Milky Way
dust) -> postage stamps per visit with caustics ray-tracing of the host and the SLSim lens/host light.

Writes lightcurves.pkl, images/system_*.npz and summary.png to --out (default
simulations/results/lensed_snia_slsim_e2e/seed<N>). Also checks that the lens rebuilt for the images reproduces
the simulated image positions, magnifications and delays.
"""


try:  # these scripts need the jolteon conda env (lightcurvelynx, caustics, sncosmo, ...)
    import lightcurvelynx  # noqa: F401
except ModuleNotFoundError:
    import sys as _sys

    _sys.exit(f"{__file__}: run this in the jolteon env (conda activate jolteon); this Python is {_sys.executable}")
import argparse
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from jolteon_lightcurvelynx.config import REPO_ROOT, load_config  # noqa: E402
from jolteon_lightcurvelynx.imaging import _arr, load_stamps, object_groups, rebuild_lens, render_and_save  # noqa: E402
from jolteon_lightcurvelynx.simulate import run_simulation  # noqa: E402

# Run log (stdlib-only module; also importable from the slsim env, where the package isn't installed).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jolteon_lightcurvelynx.runlog import start_log  # noqa: E402


BAND_COLORS = {"u": "tab:blue", "g": "tab:green", "r": "tab:red", "i": "tab:brown", "z": "tab:purple", "y": "tab:gray"}
IMAGE_MARKERS = ["o", "s", "^", "D", "v"]  # per SN image (image_id)
IMAGE_LINESTYLES = ["-", "--", ":", "-.", (0, (1, 3))]
ROW = "slsim_row."


def check_imaging_lens(config, lcs, p):
    """Max back-trace error (arcsec), |mu| relative error and delay error (days) of the imaging lens."""
    import caustics

    be = caustics.backend
    lens = rebuild_lens(config, lcs["params"].iloc[0])
    x, y = _arr(p["lensed.image_x"].to_numpy()), _arr(p["lensed.image_y"].to_numpy())
    bx, by = (be.to_numpy(v) for v in lens.raytrace(x, y))
    err = np.hypot(bx - p["lensed.source_x"].to_numpy(), by - p["lensed.source_y"].to_numpy())
    mu = np.abs(be.to_numpy(lens.magnification(x, y)))
    dt = be.to_numpy(lens.time_delay(x, y))
    dt = dt - dt.min()
    return (float(err.max()), float(np.max(np.abs(mu / p["lensed.macro_magnification"].to_numpy() - 1))),
            float(np.max(np.abs(dt - p["lensed.time_delay"].to_numpy()))))


SUMMARY_FONTS = {"font.size": 13, "axes.titlesize": 13, "axes.labelsize": 13, "xtick.labelsize": 11,
                 "ytick.labelsize": 11, "legend.fontsize": 10, "legend.title_fontsize": 10}


def plot_summary(lcs, p, a, meta, out):
    from matplotlib.lines import Line2D

    with plt.rc_context(SUMMARY_FONTS):
        fig = plt.figure(figsize=(23, 13.5), layout="constrained")
        gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1.3, 1.05], height_ratios=[1.2, 1])

        # --- light curves: colour = passband, marker (and line style) = image ---
        ax = fig.add_subplot(gs[0, :2])
        bands_seen = []
        for i in range(len(lcs)):
            lc, q = lcs["lightcurve"].iloc[i], p.iloc[i]
            k = int(q["lensed.image_id"])
            if lc is not None:
                for b in sorted(set(lc["filter"])):
                    s = lc[lc["filter"] == b]
                    color = BAND_COLORS.get(b, "k")
                    ax.errorbar(s["mjd"], s["flux"], yerr=s["fluxerr"], fmt=IMAGE_MARKERS[k % len(IMAGE_MARKERS)], ms=6,
                                color=color, mec="k", mew=0.5, alpha=0.75, elinewidth=0.9)
                    ax.plot(s["mjd"], s["flux_perfect"], color=color, ls=IMAGE_LINESTYLES[k % len(IMAGE_LINESTYLES)], lw=1.2)
                    if b not in bands_seen:
                        bands_seen.append(b)
            ax.axvline(q["lensed.t0"], color="k", ls=IMAGE_LINESTYLES[k % len(IMAGE_LINESTYLES)], lw=1.2)
        ax.set_xlabel("MJD")
        ax.set_ylabel("flux (nJy)")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.55 * (hi - lo))  # headroom so the keys sit above the light curves
        order = [b for b in BAND_COLORS if b in bands_seen]
        band_key = ax.legend([Line2D([], [], color=BAND_COLORS[b], marker="o", ls="-", mec="k", mew=0.5) for b in order], order,
                             title="passband", loc="upper right")
        ax.add_artist(band_key)
        image_ids = [int(x) for x in p["lensed.image_id"]]
        ax.legend([Line2D([], [], color="k", marker=IMAGE_MARKERS[k % len(IMAGE_MARKERS)],
                          ls=IMAGE_LINESTYLES[k % len(IMAGE_LINESTYLES)], mfc="white") for k in image_ids],
                  [f"image {k}: |mu|={p['lensed.macro_magnification'].iloc[j]:.2f}, dt={p['lensed.time_delay'].iloc[j]:.1f} d"
                   for j, k in enumerate(image_ids)],
                  title="image (marker; line = noise-free, vertical = t0)", loc="upper left")
        ax.set_title(f"Light curves (BayeSN G26x, OpSim): z_s={p[ROW + 'z_s'].iloc[0]:.2f}, z_l={p[ROW + 'z_l'].iloc[0]:.2f}, "
                     f"max delay {p['lensed.time_delay'].max():.1f} d\ncolour = passband, marker = image")

        # --- lens plane: legend below the panel so it never covers the images ---
        ax = fig.add_subplot(gs[0, 2])
        theta_e = p[ROW + "mass_theta_E"].iloc[0]
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(theta_e * np.cos(th), theta_e * np.sin(th), ":", color="gray", lw=1.5, label="theta_E")
        ax.plot(0, 0, "k+", ms=16, mew=2, label="lens")
        ax.plot(p["lensed.source_x"].iloc[0], p["lensed.source_y"].iloc[0], "kx", ms=12, mew=2, label="SN (source plane)")
        for i in range(len(p)):
            ax.scatter(p["lensed.image_x"].iloc[i], p["lensed.image_y"].iloc[i], s=160 * p["lensed.macro_magnification"].iloc[i],
                       edgecolor="k", zorder=3,
                       label=f"image {int(p['lensed.image_id'].iloc[i])}: |mu|={p['lensed.macro_magnification'].iloc[i]:.2f}")
        lim = 1.5 * max(theta_e, np.abs(p[["lensed.image_x", "lensed.image_y"]].to_numpy()).max())
        ax.set_xlim(lim, -lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("x (arcsec, east left)")
        ax.set_ylabel("y (arcsec)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, markerscale=0.5, frameon=False)
        ax.set_title("caustics lens solution (marker area ~ |mu|)")

        # --- parameters ---
        ax = fig.add_subplot(gs[0, 3])
        ax.axis("off")
        epochs = ", ".join(f"img {i}: {0 if lcs['lightcurve'].iloc[i] is None else len(lcs['lightcurve'].iloc[i])}"
                           for i in range(len(lcs)))
        lines = [
            f"SLSim row {int(p[ROW + 'row_id'].iloc[0])}",
            f"z_s = {p[ROW + 'z_s'].iloc[0]:.3f}   z_l = {p[ROW + 'z_l'].iloc[0]:.3f}",
            f"sigma_v = {p[ROW + 'sigma_v'].iloc[0]:.0f} km/s",
            f"theta_E = {theta_e:.3f}\"   q_mass = {p[ROW + 'lens_q'].iloc[0]:.2f}",
            f"shear = ({p[ROW + 'shear_gamma1'].iloc[0]:+.3f}, {p[ROW + 'shear_gamma2'].iloc[0]:+.3f})",
            f"kappa_ext = {p[ROW + 'convergence'].iloc[0]:+.4f}",
            f"lens: i = {p[ROW + 'lens_mag_i'].iloc[0]:.2f}, Re = {p[ROW + 'lens_re'].iloc[0]:.2f}\", n = {p[ROW + 'lens_n'].iloc[0]:.0f}",
            f"host: i = {p[ROW + 'host_mag_i'].iloc[0]:.2f}, log M* = {np.log10(p[ROW + 'host_M_star'].iloc[0]):.2f}",
            f"host magnification = {meta['host_magnification']:.2f}",
            "",
            f"BayeSN: theta = {p['source.theta'].iloc[0]:+.2f}",
            f"        A_V = {p['source.av'].iloc[0]:.2f}, R_V = {p['source.rv'].iloc[0]:.2f}",
            f"sky: RA {lcs['ra'].iloc[0]:.3f}, Dec {lcs['dec'].iloc[0]:.3f}",
            f"MW E(B-V) = {p['mw_dust.ebv'].iloc[0]:.3f}",
            f"epochs: {epochs}",
        ]
        ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=11.5, transform=ax.transAxes)

        # --- stamps at the brightest epoch ---
        e = int(np.argmax(a["sn_flux"].sum(1)))
        h = a["science"].shape[1] / 2 * meta["pixel_scale"]
        extent = [h, -h, -h, h]

        def show(k, img, title, stretch):
            ax = fig.add_subplot(gs[1, k])
            v = np.percentile(img, 99.8)
            ax.imshow(np.arcsinh(img / (0.05 * v)) if stretch else img, origin="lower", extent=extent, cmap="magma")
            ax.set_title(title)
            ax.set_xlabel("arcsec (east left)")
            return ax

        show(0, a["scene_model"][e], f"galaxies only (lens + lensed host)\n{a['filter'][e]} band, asinh", True)
        show(1, a["science"][e], f"science, MJD {a['mjd'][e]:.1f}\nseeing {a['seeing'][e]:.2f}\", asinh", True)
        template = a["template"] if "template" in a else a["scene_model"]
        ax = show(2, a["science"][e] - template[e], "difference\n(science - noisy template)", False)
        ax.scatter(a["sn_x"], a["sn_y"], s=200, facecolors="none", edgecolors="cyan", lw=1.5)
        show(3, a["sn_model"][e], f"noise-free SN images\n(total {a['sn_flux'][e].sum():.0f} nJy)", False)
        fig.suptitle("SLSim population -> caustics lens -> BayeSN + lightcurvelynx + OpSim -> caustics images", fontsize=16)
        fig.savefig(out, dpi=70)
        plt.close(fig)


def matched_filter_snr(a):
    """Optimal (matched-filter) S/N of the noise-free SN images in each stamp."""
    return np.sqrt(np.sum(a["sn_model"].astype(float) ** 2 / a["variance"], axis=(1, 2)))


def epoch_sheet(a, meta, out, title, max_epochs=80):
    """One row per epoch (time order): science | template | difference.

    The template is the galaxy-only image (lens + lensed host) with that epoch's PSF plus the band's
    coadd noise (``[imaging] template_coadd`` visits; one noise field per band), so the difference has
    both science and template noise. Science and template share one asinh scale; all differences
    share one linear scale. With more than ``max_epochs`` visits, the ones nearest the SN
    peak are shown.
    """
    order = np.argsort(a["mjd"])
    if len(order) > max_epochs:
        peak = a["mjd"][int(np.argmax(a["sn_flux"].sum(1)))]
        order = order[np.argsort(np.abs(a["mjd"][order] - peak))[:max_epochs]]
        order = order[np.argsort(a["mjd"][order])]
    snr = matched_filter_snr(a)
    h = a["science"].shape[1] / 2 * meta["pixel_scale"]
    extent = [h, -h, -h, h]

    soft = 0.05 * float(np.percentile(a["scene_model"], 99.8))
    asinh = lambda x: np.arcsinh(x / soft)  # noqa: E731
    sci_norm = dict(vmin=float(asinh(np.percentile(a["science"][order], 5))),
                    vmax=float(asinh(np.percentile(a["science"][order], 99.9))))
    template = a["template"] if "template" in a else a["scene_model"]  # older stamp files had no template
    diff = a["science"] - template
    t_sigma = a["template_sigma"] if "template_sigma" in a else np.zeros(len(a["mjd"]))
    noise = float(np.sqrt(np.median(a["variance"]) + np.median(t_sigma**2)))
    dmax = max(float(a["sn_model"][order].max()), 3.0 * noise)
    diff_norm = dict(vmin=-0.3 * dmax, vmax=dmax)

    fig, axes = plt.subplots(len(order), 3, figsize=(6.6, 2.05 * len(order) + 1.0), squeeze=False)
    for row, e in enumerate(order):
        panels = [(asinh(a["science"][e]), sci_norm), (asinh(template[e]), sci_norm), (diff[e], diff_norm)]
        for col, (img, norm) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(img, origin="lower", extent=extent, cmap="magma", **norm)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(["science", f"template (coadd x{meta.get('template', {}).get('coadd', 0):.0f}, this PSF)",
                              "difference"][col], fontsize=9)
        lit = a["sn_flux"][e] > 0
        axes[row, 2].scatter(a["sn_x"][lit], a["sn_y"][lit], s=70, facecolors="none", edgecolors="cyan", lw=0.8)
        axes[row, 0].set_ylabel(f"{a['mjd'][e]:.1f}  {a['filter'][e]}\nseeing {a['seeing'][e]:.2f}\"\nSN S/N {snr[e]:.1f}",
                                fontsize=7.5, rotation=0, ha="right", va="center", color="k" if snr[e] < 5 else "tab:red")
    header_in = 0.85  # inches kept free above the first row for the title
    fig.suptitle(f"{title} | {len(order)} of {len(a['mjd'])} epochs\nscience & template: common asinh scale; difference: common "
                 f"linear scale\ncyan = SN images with flux; red label = SN S/N >= 5", fontsize=7.5, y=1 - 0.08 / fig.get_figheight())
    fig.tight_layout(rect=(0, 0, 1, 1 - header_in / fig.get_figheight()))
    fig.savefig(out, dpi=80)
    plt.close(fig)


def system_brightness(lcs, rows, detect_snr):
    """(number of images detected, peak light-curve S/N over all images, largest separation in arcsec
    between two detected images) for one system."""
    peaks, xs, ys = [], [], []
    for r in rows:
        lc = lcs["lightcurve"].iloc[r]
        peaks.append(0.0 if lc is None or len(lc) == 0 else float(np.nanmax(lc["flux"] / lc["fluxerr"])))
        xs.append(float(lcs["params"].iloc[r]["lensed.image_x"]))
        ys.append(float(lcs["params"].iloc[r]["lensed.image_y"]))
    det = np.array(peaks) >= detect_snr
    x, y = np.array(xs)[det], np.array(ys)[det]
    sep = float(np.max(np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :]))) if det.sum() >= 2 else 0.0
    return int(det.sum()), float(max(peaks)), sep


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--table", default=None, help="SLSim population CSV (default: the config's [lens.slsim] table)")
    parser.add_argument("--config", default="config/lensed_snia_slsim.toml")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--min-snr", type=float, default=0.0, help="search until a system's peak S/N reaches this (0: take the first)")
    parser.add_argument("--min-images", type=int, default=1, help="... and this many images are detected")
    parser.add_argument("--detect-snr", type=float, default=5.0, help="light-curve S/N for an image to count as detected")
    parser.add_argument("--min-separation", type=float, default=0.0,
                        help="also require two detected images at least this far apart (arcsec), i.e. resolved")
    parser.add_argument("--batch", type=int, default=20, help="systems simulated per batch while searching")
    parser.add_argument("--max-systems", type=int, default=300)
    args = parser.parse_args()
    run_kind = "resolved_" if args.min_separation > 0 else "bright_" if args.min_snr > 0 else ""
    log = start_log(f"e2e_{run_kind}seed{args.seed}")  # follow: tail -f logs/e2e_<kind>seed<N>_latest.log

    config = load_config(args.config)
    if args.table:
        config["lens"]["slsim"]["table"] = args.table
    searching = args.min_snr > 0 or args.min_separation > 0
    kind = "resolved" if args.min_separation > 0 else "bright" if searching else ""
    out = args.out or REPO_ROOT / "simulations" / "results" / "lensed_snia_slsim_e2e" / f"{kind + '_' if kind else ''}seed{args.seed}"
    config["output"]["results_dir"] = str(out)
    config["output"]["n_samples"] = args.batch if searching else 1

    best, tried, t = None, 0, time.time()
    for b in range(max(1, int(np.ceil(args.max_systems / config["output"]["n_samples"])))):
        try:
            lcs = run_simulation(config, rng=np.random.default_rng([args.seed, b]), log=log)
        except RuntimeError as err:  # a caustics per-system failure stops its batch; try the next one
            log.info(f"batch {b}: skipped ({str(err)[:120]})")
            continue
        for rows in object_groups(lcs):
            tried += 1
            n_det, peak, sep = system_brightness(lcs, rows, args.detect_snr)
            ok = peak >= args.min_snr and n_det >= args.min_images and sep >= args.min_separation
            score = (ok, sep >= args.min_separation, n_det, peak)  # qualifying systems first, then resolved, then brightness
            if best is None or score > best[0]:
                best = (score, lcs.iloc[rows].copy(), sep)
        done = best[0][0]
        log.info(f"after {tried} systems ({time.time() - t:.0f}s): best has {best[0][2]} detected images, peak S/N "
                 f"{best[0][3]:.1f}, detected-image separation {best[2]:.2f}\"" + (" -> criteria met" if done else ""))
        if not searching or done:
            break
    (met, _, n_det, peak), lcs, sep = best
    if searching and not met:
        log.info(f"no system met the criteria in {tried}; using the best found")
    log.info(f"searched {tried} systems; chosen has {n_det} detected images, peak S/N {peak:.1f}, "
             f"largest separation between detected images {sep:.2f}\"")
    lcs.to_pickle(out / "lightcurves.pkl")  # just the chosen system
    p = pd.DataFrame(list(lcs["params"]))
    log.info(f"chosen: row {int(p[ROW + 'row_id'].iloc[0])}, z_s={p[ROW + 'z_s'].iloc[0]:.3f}, z_l={p[ROW + 'z_l'].iloc[0]:.3f}, "
          f"theta_E={p[ROW + 'mass_theta_E'].iloc[0]:.3f}\", {len(lcs)} images")
    for i in range(len(lcs)):
        lc, q = lcs["lightcurve"].iloc[i], p.iloc[i]
        n = 0 if lc is None else len(lc)
        snr = 0.0 if lc is None or n == 0 else float(np.nanmax(lc["flux"] / lc["fluxerr"]))
        log.info(f"  image {int(q['lensed.image_id'])}: |mu|={q['lensed.macro_magnification']:.3f}, delay {q['lensed.time_delay']:.2f} d, "
              f"{n} epochs, max S/N {snr:.1f}")

    err, dmu, ddt = check_imaging_lens(config, lcs, p)
    log.info(f"imaging lens vs simulation: back-trace {err:.1e}\", |mu| {dmu:.1e}, delay {ddt:.1e} d")

    for stale in (out / "images").glob("system_*.npz"):  # stamps from an earlier run in this folder
        stale.unlink()
    path = render_and_save(config, lcs, list(range(len(lcs))), out / "images")
    if path is None:
        log.info("no epochs observed, so no stamps")
        return
    a, meta = load_stamps(path)
    tot = a["sn_flux"].sum(1)
    ok = tot > 0
    captured = np.min(a["sn_model"].sum((1, 2))[ok] / tot[ok]) if ok.any() else float("nan")
    log.info(f"stamps: {a['science'].shape[0]} visits, galaxy light from {meta['galaxies']['host'].get('source', 'placeholder')}, "
          f"SN flux captured {captured:.4f}, stamps with SN S/N >= 5: {(matched_filter_snr(a) >= 5).sum()}")
    plot_summary(lcs, p, a, meta, out / "summary.png")
    title = f"row {int(p[ROW + 'row_id'].iloc[0])}, z_s={p[ROW + 'z_s'].iloc[0]:.2f}, {len(lcs)} images"
    epoch_sheet(a, meta, out / "stamps.png", title)
    log.info("written: " + ", ".join(str(out / f) for f in ("summary.png", "stamps.png")))


if __name__ == "__main__":
    main()
