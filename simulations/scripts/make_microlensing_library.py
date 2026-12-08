"""Precompute the microlensing library read by ``jolteon_lightcurvelynx.effects.MicrolensingLibrary``.

Runs in the separate ``microlensing`` env on an NVIDIA GPU (compute capability >= 8.0), with
jacob-hjortlund/microlensing (Weisenbach 2025, MNRAS 541, 281; AGPL-3.0) and cupy. It is a standalone
tool: it does not import this package, and the simulation only reads the ``.npz`` it writes.

For every cell of the (kappa, gamma, kappa_star/kappa) grid in ``config/microlensing_library.toml``:
  1. an IPM magnification map (microlens masses from the configured mass function; lengths in
     theta_*, the Einstein radius of a 1 M_sun microlens),
  2. the map cross-correlated with Gaussian sources of half-light radius r (FFT on the GPU),
  3. ``num_tracks`` random source positions, each giving a track mu(r), stored as mu / <mu>_map with
     <mu>_map the map's own mean. Tracks then average to 1, so the caustics macro-magnification stays
     exact on average: a finite map's mean differs from the theoretical 1 / |(1 - kappa)^2 - gamma^2| by
     up to ~15% (smoke test, 2026-11-17), which dividing by the theoretical value would turn into a bias.
     The ratio is kept per cell as ``map_mean_over_macro``.

Usage (see simulations/scripts/submit_microlensing_library.sh):
    python simulations/scripts/make_microlensing_library.py --list                 # number of cells
    python simulations/scripts/make_microlensing_library.py --task 3 --ntasks 40   # cells 3, 43, 83, ... -> cells/
    python simulations/scripts/make_microlensing_library.py --combine              # cells/ -> library .npz
"""

import argparse
import itertools
import time
import tomllib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def load(config_path):
    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)["library"]
    out = Path(cfg["output"])
    cfg["output"] = out if out.is_absolute() else REPO_ROOT / out
    return cfg


def grid_cells(cfg):
    """All (kappa, gamma, stellar_fraction) cells, from the kappa x (kappa - gamma) x stellar_fraction
    lists, whose map is not too close to a critical curve."""
    cells = []
    for kappa, offset, frac in itertools.product(cfg["kappa"], cfg["kappa_minus_gamma"], cfg["stellar_fraction"]):
        gamma = kappa - offset
        det = (1.0 - kappa) ** 2 - gamma**2
        if gamma < 0:
            continue
        if abs(det) < cfg["det_min"] or (det > 0 and kappa > 1.0):  # near-critical, or a maximum
            continue
        cells.append((round(kappa, 6), round(gamma, 6), round(frac, 6)))
    return cells


def radii(cfg):
    """Half-light radii (theta_*), log-spaced."""
    return np.geomspace(cfg["radius_min"], cfg["radius_max"], cfg["num_radii"])


def make_cell(cfg, index, kappa, gamma, frac):
    import cupy as cp
    from cupyx.scipy.ndimage import map_coordinates
    from cupyx.scipy.signal import fftconvolve
    from microlensing.IPM.ipm import IPM

    half, npix = float(cfg["half_length"]), int(cfg["num_pixels"])
    t = time.time()
    ipm = IPM(
        # IPM keeps kappa_tot at lower precision and rejects kappa_star > kappa_tot as read back (frac = 1 failed,
        # 2026-11-19): stay a part in 1e6 below.
        kappa_tot=kappa, shear=gamma, kappa_star=frac * kappa * (1.0 - 1e-6), theta_star=1.0,
        mass_function=cfg["mass_function"], m_solar=1.0, m_lower=cfg["m_lower"], m_upper=cfg["m_upper"],
        half_length_y1=half, half_length_y2=half, num_pixels_y1=npix, num_pixels_y2=npix,
        random_seed=int(cfg["seed"]) + index + 1,  # 0 is reserved for star files
        verbose=0,
    )
    ipm.run()
    t_map = time.time() - t
    mu_macro = 1.0 / abs((1.0 - kappa) ** 2 - gamma**2)
    pix = 2.0 * half / npix
    sigmas_px = radii(cfg) / 1.1774100 / pix  # half-light radius = 1.17741 sigma

    # Positions: uniform where the largest source (to 0.999 of its flux, 3.7169 sigma) fits.
    border = 3.7169222 * sigmas_px[-1] * pix
    if border >= half:
        raise ValueError(f"radius_max too large for half_length={half}: the source would not fit.")
    rng = np.random.default_rng(int(cfg["seed"]) * 100003 + index)
    pos = rng.uniform(-half + border, half - border, size=(int(cfg["num_tracks"]), 2))  # (y1, y2)
    coords = cp.asarray(((pos[:, 1] + half) / pix - 0.5, (pos[:, 0] + half) / pix - 0.5))  # (row, col)

    mag = cp.asarray(ipm.magnifications, dtype=cp.float32)
    mu_map = float(cp.asnumpy(mag.mean()))  # normalisation: tracks average to 1
    curves = np.empty((len(pos), len(sigmas_px)), dtype=np.float32)
    for k, s in enumerate(sigmas_px):
        if s < 0.5:  # narrower than a pixel: point source at pixel resolution
            smooth = mag
        else:
            h = int(np.ceil(3.7169222 * s))
            y, x = cp.ogrid[-h:h + 1, -h:h + 1]
            kernel = cp.exp(-(x**2 + y**2) / (2.0 * s**2)).astype(cp.float32)
            kernel[x**2 + y**2 > (3.7169222 * s) ** 2] = 0.0
            smooth = fftconvolve(mag, kernel / kernel.sum(), mode="same")  # symmetric: correlation
        curves[:, k] = cp.asnumpy(map_coordinates(smooth, coords, order=1)) / mu_map
    return {
        "curves": curves, "positions": pos.astype(np.float32),
        "kappa": kappa, "gamma": gamma, "stellar_fraction": frac,
        "map_mean_over_macro": mu_map / mu_macro,
        "num_stars": int(ipm.num_stars), "t_map": t_map, "t_total": time.time() - t,
    }


def run_tasks(cfg, task, ntasks):
    cells = grid_cells(cfg)
    outdir = cfg["output"].parent / "cells"
    outdir.mkdir(parents=True, exist_ok=True)
    for index in range(task, len(cells), ntasks):
        path = outdir / f"cell_{index:05d}.npz"
        if path.exists():
            continue
        result = make_cell(cfg, index, *cells[index])
        np.savez(path.with_suffix(".tmp.npz"), **result)
        path.with_suffix(".tmp.npz").rename(path)
        print(f"cell {index}/{len(cells)} kappa={cells[index][0]} gamma={cells[index][1]} "
              f"frac={cells[index][2]}: {result['num_stars']} stars, map {result['t_map']:.0f}s, "
              f"total {result['t_total']:.0f}s, <mu>_map/mu_macro={result['map_mean_over_macro']:.3f}", flush=True)


def combine(cfg):
    cells = grid_cells(cfg)
    outdir = cfg["output"].parent / "cells"
    found = [i for i in range(len(cells)) if (outdir / f"cell_{i:05d}.npz").exists()]
    if len(found) < len(cells):
        print(f"WARNING: {len(cells) - len(found)} of {len(cells)} cells missing; combining the {len(found)} present.")
    parts = [np.load(outdir / f"cell_{i:05d}.npz") for i in found]
    lib = {
        "kappa": np.array([p["kappa"] for p in parts]),
        "gamma": np.array([p["gamma"] for p in parts]),
        "stellar_fraction": np.array([p["stellar_fraction"] for p in parts]),
        "map_mean_over_macro": np.array([p["map_mean_over_macro"] for p in parts]),
        "radii": radii(cfg),
        "curves": np.stack([p["curves"] for p in parts]),
    }
    for key in ("mass_function", "m_lower", "m_upper", "half_length", "num_pixels", "seed"):
        lib[f"meta_{key}"] = np.array(cfg[key])
    np.savez(cfg["output"], **lib)
    print(f"wrote {cfg['output']}: {lib['curves'].shape} (cells, tracks, radii); "
          f"<mu>_map/mu_macro {lib['map_mean_over_macro'].min():.3f}-{lib['map_mean_over_macro'].max():.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config" / "microlensing_library.toml")
    parser.add_argument("--list", action="store_true", help="print the grid cells and exit")
    parser.add_argument("--task", type=int, help="this task's index (e.g. $SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--ntasks", type=int, default=1)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    cfg = load(args.config)
    if args.list:
        cells = grid_cells(cfg)
        print(f"{len(cells)} cells")
        for i, c in enumerate(cells):
            print(i, *c)
    elif args.combine:
        combine(cfg)
    else:
        run_tasks(cfg, args.task or 0, args.ntasks)


if __name__ == "__main__":
    main()
