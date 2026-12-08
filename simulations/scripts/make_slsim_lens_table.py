#!/usr/bin/env python
"""Generate a table of SLSim galaxy-galaxy lens systems with SN Ia host-rate weights.

Run this in the ``slsim`` conda env (NOT ``jolteon``): SLSim is used only to generate the
population; the simulation pipeline never imports it.

    /Users/amazi/anaconda3/envs/slsim/bin/python simulations/scripts/make_slsim_lens_table.py \
        --n-real 8 --area 0.1 --out data/lens_population/slsim_gg_lenses.csv

What it does, per realization (a fresh SkyPy galaxy catalogue of ``--area`` deg^2):

1. Deflectors: SLSim ``GalaxyDeflectors`` (SkyPy red + blue galaxies, velocity dispersion from SDSS
   abundance matching / M*-sigma, mass ellipticity from light ellipticity + scatter).
2. Sources: **all** SkyPy galaxies (red + blue, no magnitude cut) with ``z_min < z_s < z_max``,
   because a faint host can still produce a detectable SN.
3. ``LensPop.draw_population`` with ``min_image_separation``: SLSim's own cross-section weighting
   (a Poisson number of sources per deflector in a test area ~ theta_E,inf^2, kept if lenstronomy
   finds multiple images separated by at least that much).
4. For each lens, the SN Ia rate hosted by its source galaxy, following SLSim's conventions:
   volumetric rate of Oguri & Marshall (2010) divided by (1 + z) for the observer frame, and a host
   chosen among galaxies within z +/- 0.05 with weight M*^0.74 (Sullivan et al. 2006):

       w_rate = dN/dz(z_s) * 2*delta * M*_host^0.74 / sum_{|z - z_s| < delta} M*^0.74

   Only ratios of w_rate matter; its absolute scale carries SLSim's h-dependent rate constant.

Because detectable lensed SNe sit at z_s ~ 0.5-1.4, run this in strata (e.g. --z-s-max 1.5 with
many realizations, then --z-s-min 1.5 with few): every row carries ``run_area_deg2`` and its z_s
range, and add_detectability_weights.py divides by the area so strata combine correctly.

The lens-plane quantities (images, magnifications, delays) are lenstronomy's, at the host centre
(SLSim's convention when a source has no point source); they are kept for cross-checks and for the
detectability weighting, which is applied in a later stage with caustics.
"""

import argparse
import json
import subprocess
import sys
import time
import warnings
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

# Run log (stdlib-only module; this script runs in the slsim env, where the package isn't installed).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jolteon_lightcurvelynx.runlog import Progress, start_log  # noqa: E402

BANDS = ["u", "g", "r", "i", "z", "y"]  # u: see _add_u_magnitudes
MAX_IMAGES = 5
HOST_WINDOW = 0.05  # SLSim's SN-host redshift window half-width (supernovae_host_match.py)
SN_HOST_MASS_EXPONENT = 0.74  # Sullivan et al. 2006


def _add_u_magnitudes(table, cosmology):
    """Add ``mag_u`` to a SkyPy galaxy table, computed exactly as SkyPy computes its g r i z y.

    The pipeline runs with g r i z y only, because SkyPy's kcorrect templates cannot give u above
    z ~ 4.09 and the catalogue reaches z ~ 4.8. SLSim's ExtendedKCorrectTemplates (zero flux below
    600 A rest-frame) are SkyPy's templates wherever those cover a band; calling them on the whole
    table (same coefficients, redshifts, stellar masses and redshift-grid interpolation) reproduces
    the catalogue's g to 1e-10 mag. No random numbers are drawn, so the lenses are unchanged.
    """
    from slsim.Pipelines.skypy_pipeline import kcorrect

    mags = kcorrect.apparent_magnitudes(
        np.asarray(table["coeff"]), np.asarray(table["z"]), ["lsst2016-u", "lsst2016-g"], cosmology,
        stellar_mass=np.asarray(table["stellar_mass"]),
    )
    if not np.allclose(mags[:, 1], np.asarray(table["mag_g"]), rtol=0.0, atol=1e-6):
        raise RuntimeError("Recomputed g does not match the SkyPy catalogue; u would be inconsistent.")
    table["mag_u"] = mags[:, 0]


def _pad(values, n=MAX_IMAGES):
    values = list(np.asarray(values, dtype=float).ravel())[:n]
    return values + [np.nan] * (n - len(values))


def run_realization(args):
    """One SkyPy realization -> list of row dicts (one per lens)."""
    real_id, cfg = args
    warnings.filterwarnings("ignore")

    from astropy.cosmology import FlatLambdaCDM
    from astropy.table import vstack
    from astropy.units import Quantity

    import slsim.Pipelines as pipelines
    from slsim.Deflectors.DeflectorPopulation.galaxy_deflectors import GalaxyDeflectors
    from slsim.Lenses.LensPopulation.lens_pop import LensPop
    from slsim.Sources.Events.Supernovae.supernovae_pop import SNIaRate
    from slsim.Sources.SourcePopulation.galaxies import Galaxies, convert_catalog_to_source
    from slsim.Sources.source import Source

    seed = cfg["seed0"] + real_id
    np.random.seed(seed)
    cosmo = FlatLambdaCDM(H0=cfg["H0"], Om0=cfg["Om0"])
    sky_area = Quantity(cfg["area"], "deg2")

    pipe = pipelines.SkyPyPipeline(skypy_config=None, sky_area=sky_area, filters=None)
    red, blue = pipe.red_galaxies, pipe.blue_galaxies
    for table in (red, blue):
        _add_u_magnitudes(table, pipe._pipeline["cosmology"])
    red["galaxy_type"], blue["galaxy_type"] = "red", "blue"  # GalaxyDeflectors would add these in place
    all_galaxies = vstack([red, blue])

    deflectors = GalaxyDeflectors(
        red_galaxy_list=red,
        blue_galaxy_list=blue,
        kwargs_cut={"band": "g", "band_max": 28, "z_min": 0.01, "z_max": 2.5},
        kwargs_mass2light={},
        cosmo=cosmo,
        sky_area=sky_area,
    )

    class HostTrackingGalaxies(Galaxies):
        """Galaxies whose drawn Source remembers its catalogue row (SLSim drops the stellar mass)."""

        def draw_source(self, z_max=None, z_min=None, galaxy_index=None):
            galaxy = self.draw_object(z_max=z_max, z_min=z_min, galaxy_index=galaxy_index)
            if galaxy is None:
                return None
            kwargs_source = convert_catalog_to_source(
                galaxy=galaxy,
                extended_source_type=self._extended_source_type,
                catalog_type=self._catalog_type,
                size_model=self._size_model,
                cosmo=self._cosmo,
                include_all_keywords=False,
            )
            source = Source(cosmo=self._cosmo, **kwargs_source, **self._extended_source_kwargs)
            source.host_info = {
                "stellar_mass": float(galaxy["stellar_mass"]),
                "galaxy_type": str(galaxy["galaxy_type"]),
            }
            return source

    sources = HostTrackingGalaxies(
        galaxy_list=all_galaxies,
        kwargs_cut={"z_min": cfg["z_s_min"], "z_max": cfg["z_s_max"]},
        cosmo=cosmo,
        sky_area=sky_area,
        catalog_type="skypy",
        extended_source_type="single_sersic",
    )
    pop = LensPop(
        deflector_population=deflectors, source_population=sources, cosmo=cosmo, sky_area=sky_area, use_jax=False
    )
    lenses = pop.draw_population(
        {"min_image_separation": cfg["min_sep"], "max_image_separation": cfg["max_sep"]}, multi_source=False
    )

    # SN Ia host-rate ingredients, from the full catalogue of this realization.
    z_all = np.asarray(all_galaxies["z"], dtype=float)
    order = np.argsort(z_all)
    z_sorted = z_all[order]
    mass_weights = np.cumsum(np.asarray(all_galaxies["stellar_mass"], dtype=float)[order] ** SN_HOST_MASS_EXPONENT)
    mass_weights = np.concatenate([[0.0], mass_weights])
    sn_rate = SNIaRate(cosmo=cosmo, z_max=cfg["z_s_max"] + 0.5)
    area_sr = cfg["area"] * (np.pi / 180.0) ** 2

    def dn_dz(z):
        """Observer-frame SN Ia per unit redshift (per year) over the realization area."""
        rate = float(np.atleast_1d(sn_rate.calculate_SNIa_rate(np.array([z])))[0])  # expects an array
        return rate / (1.0 + z) * float(cosmo.differential_comoving_volume(z).value) * area_sr

    from slsim.Lenses.lens import Lens

    rows, n_dropped = [], 0
    for k, lens in enumerate(lenses):
        z_l = float(lens.deflector_redshift)
        z_s = float(lens.source_redshift_list[0])
        # SLSim's draw_population draws the line-of-sight shear/convergence once per deflector, with
        # the redshift of the *first tested* source, and reuses it for the accepted one; when that
        # first source lies in front of the lens it is exactly zero. Redraw it for the accepted
        # source and re-check the validity cuts with the corrected lens.
        los = pop.los_pop.draw_los(source_redshift=z_s, deflector_redshift=z_l)
        lens = Lens(deflector_class=lens.deflector, source_class=lens._source[0], cosmo=cosmo, los_class=los, use_jax=False)
        if not lens.validity_test(min_image_separation=cfg["min_sep"], max_image_separation=cfg["max_sep"]):
            n_dropped += 1
            continue
        host = lens._source[0].host_info
        lo = np.searchsorted(z_sorted, z_s - HOST_WINDOW, "left")
        hi = np.searchsorted(z_sorted, z_s + HOST_WINDOW, "right")
        window_sum = mass_weights[hi] - mass_weights[lo]
        w_rate = dn_dz(z_s) * (2 * HOST_WINDOW) * host["stellar_mass"] ** SN_HOST_MASS_EXPONENT / window_sum

        e1_light, e2_light, e1_mass, e2_mass = lens.deflector_ellipticity()
        kappa_ext, gamma1_ext, gamma2_ext = lens.los_linear_distortions
        lens_x, lens_y = np.asarray(lens.deflector_position, dtype=float).ravel()[:2]
        src_x, src_y = np.asarray(lens._source[0].extended_source_position, dtype=float).ravel()[:2]

        # The lenstronomy mass model SLSim actually solved (its own conventions: e1/e2 differ in sign
        # from deflector_ellipticity(); theta_E is the SIE parameter, not einstein_radius[0]).
        lens_model, lens_kwargs = lens.deflector_mass_model_lenstronomy(source_index=0)
        mass = dict(zip(lens_model.lens_model_list, lens_kwargs))
        profile = next(name for name in ("SIE", "EPL", "SIS") if name in mass)
        main = mass[profile]

        x_img, y_img = lens.point_source_image_positions()[0]
        mags = np.asarray(lens.point_source_magnification()[0], dtype=float)
        delays = np.asarray(lens.point_source_arrival_times()[0], dtype=float)
        delays = delays - np.nanmin(delays)

        row = {
            "realization": real_id,
            "lens_index": k,
            "area_deg2": cfg["area"],
            "z_l": z_l,
            "z_s": z_s,
            "sigma_v": float(lens.deflector_velocity_dispersion()),
            "theta_E": float(lens.einstein_radius[0]),
            "theta_E_inf": float(lens.einstein_radius_infinity),
            "lens_M_star": float(lens.deflector_stellar_mass()),
            "e1_light": float(e1_light),
            "e2_light": float(e2_light),
            "e1_mass": float(e1_mass),
            "e2_mass": float(e2_mass),
            "kappa_ext": float(kappa_ext),
            "gamma1_ext": float(gamma1_ext),
            "gamma2_ext": float(gamma2_ext),
            "source_x": float(src_x - lens_x),
            "source_y": float(src_y - lens_y),
            "host_M_star": host["stellar_mass"],
            "host_type": host["galaxy_type"],
            "w_rate": float(w_rate),
            "n_images": int(len(x_img)),
            "mass_profile": profile,
            "mass_theta_E": float(main["theta_E"]),
            "mass_gamma": float(main.get("gamma", 2.0)),
            "mass_e1": float(main.get("e1", 0.0)),
            "mass_e2": float(main.get("e2", 0.0)),
            "mass_x": float(main["center_x"]),
            "mass_y": float(main["center_y"]),
            "shear_gamma1": float(mass.get("SHEAR", {}).get("gamma1", 0.0)),
            "shear_gamma2": float(mass.get("SHEAR", {}).get("gamma2", 0.0)),
            "convergence": float(mass.get("CONVERGENCE", {}).get("kappa", 0.0)),
        }
        for j, (xi, yi, mu, dt) in enumerate(zip(_pad(x_img), _pad(y_img), _pad(mags), _pad(delays))):
            row.update({f"image_x_{j}": xi - lens_x, f"image_y_{j}": yi - lens_y, f"mu_{j}": mu, f"delay_{j}": dt})
        for band in BANDS:
            _, lens_light = lens.deflector_light_model_lenstronomy(band=band)
            _, host_light = lens.source_light_model_lenstronomy(band=band)
            lens_k, host_k = lens_light[0], host_light["kwargs_source"][0]
            row[f"lens_mag_{band}"] = float(lens_k["magnitude"])
            row[f"host_mag_{band}"] = float(host_k["magnitude"])
            if band == BANDS[0]:
                row["lens_re"], row["lens_n"] = float(lens_k["R_sersic"]), float(lens_k["n_sersic"])
                row["host_re"], row["host_n"] = float(host_k["R_sersic"]), float(host_k["n_sersic"])
                row["host_e1"], row["host_e2"] = float(host_k["e1"]), float(host_k["e2"])
        row["los_dropped_in_realization"] = None  # filled below
        rows.append(row)
    for row in rows:
        row["los_dropped_in_realization"] = n_dropped
    return real_id, rows


def run_host_realization(args):
    """One SkyPy realization -> SN Ia host candidates (``--hosts`` mode; unlensed SN hosts).

    The same SkyPy red + blue galaxies (with u) and the same SLSim ``Galaxies`` -> ``Source`` conversion
    as the lensed hosts (``single_sersic``; magnitude, R_sersic, n_sersic, e1, e2 per band from
    ``Source.kwargs_extended_light``), so unlensed and lensed hosts follow one galaxy model. Galaxies
    with z_s_min < z < z_s_max are resampled ``n_keep`` times with replacement, with probability
    proportional to M*^0.74 (Sullivan et al. 2006, as for the lensed hosts): within any redshift
    window the catalogue is then distributed as SN Ia hosts, so a host is drawn uniformly from it.
    """
    real_id, cfg = args
    warnings.filterwarnings("ignore")

    from astropy.cosmology import FlatLambdaCDM
    from astropy.table import vstack
    from astropy.units import Quantity

    import slsim.Pipelines as pipelines
    from slsim.Sources.SourcePopulation.galaxies import Galaxies

    seed = cfg["seed0"] + real_id
    np.random.seed(seed)
    cosmo = FlatLambdaCDM(H0=cfg["H0"], Om0=cfg["Om0"])
    sky_area = Quantity(cfg["area"], "deg2")
    pipe = pipelines.SkyPyPipeline(skypy_config=None, sky_area=sky_area, filters=None)
    red, blue = pipe.red_galaxies, pipe.blue_galaxies
    for table in (red, blue):
        _add_u_magnitudes(table, pipe._pipeline["cosmology"])
    red["galaxy_type"], blue["galaxy_type"] = "red", "blue"
    all_galaxies = vstack([red, blue])
    galaxies = Galaxies(galaxy_list=all_galaxies, cosmo=cosmo, sky_area=sky_area, catalog_type="skypy",
                        extended_source_type="single_sersic")

    z = np.asarray(all_galaxies["z"], dtype=float)
    m_star = np.asarray(all_galaxies["stellar_mass"], dtype=float)
    pool = np.flatnonzero((z > cfg["z_s_min"]) & (z < cfg["z_s_max"]))
    w = m_star[pool] ** SN_HOST_MASS_EXPONENT
    picks = np.random.default_rng(seed).choice(pool, size=cfg["n_keep"], replace=True, p=w / w.sum())
    rows, cache = [], {}
    for i in picks:
        if i not in cache:
            source = galaxies.draw_source(galaxy_index=int(i))
            row = {"realization": real_id, "galaxy_index": int(i), "z": float(z[i]), "host_M_star": float(m_star[i]),
                   "host_type": str(all_galaxies["galaxy_type"][i])}
            for band in BANDS:
                k = source.kwargs_extended_light(band=band)[1][0]
                row[f"host_mag_{band}"] = float(k["magnitude"])
                if band == BANDS[0]:
                    row["host_re"], row["host_n"] = float(k["R_sersic"]), float(k["n_sersic"])
                    row["host_e1"], row["host_e2"] = float(k["e1"]), float(k["e2"])
            cache[i] = row
        rows.append(cache[i])
    return real_id, rows


def _git_commit(path):
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip() or None
    except OSError:
        return None


def write_hosts(args, jobs):
    """``--hosts`` mode: SN Ia host catalogue for unlensed SNe."""
    log = start_log(f"slsim_hosts_{args.out.stem}")
    log.info(f"{len(jobs)} realizations x {args.area} deg^2, {args.hosts} M*^0.74-weighted hosts each, "
             f"{args.z_s_min} < z < {args.z_s_max}, seeds {args.seed0 + args.first}+ -> {args.out}")
    frames = []
    progress = Progress(log, len(jobs), "realizations", every=1)
    with get_context("spawn").Pool(args.workers) as pool:
        for real_id, rows in pool.imap_unordered(run_host_realization, jobs):
            frames.append(pd.DataFrame(rows))
            progress.step(note=f"realization {real_id}: {len(set(r['galaxy_index'] for r in rows))} distinct galaxies")
    table = pd.concat(frames, ignore_index=True).sort_values(["realization", "z"]).reset_index(drop=True)
    table.to_csv(args.out, index=False)
    import slsim

    meta = {"created": date.today().isoformat(), "n_rows": int(len(table)),
            "n_distinct": int(table.drop_duplicates(["realization", "galaxy_index"]).shape[0]),
            "n_realizations": len(jobs), "area_per_realization_deg2": args.area, "seeds": [args.seed0 + i for i, _ in jobs],
            "z_range": [args.z_s_min, args.z_s_max], "cosmology": {"H0": args.H0, "Om0": args.Om0},
            "weights": "rows resampled with replacement with p ∝ M*^0.74 (Sullivan et al. 2006); draw a host uniformly "
                       "among rows in a redshift window", "slsim_commit": _git_commit(Path(slsim.__file__).parents[1])}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    log.info(f"{meta['n_rows']} rows ({meta['n_distinct']} distinct galaxies) -> {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-real", type=int, default=8, help="number of independent SkyPy realizations")
    parser.add_argument("--area", type=float, default=0.1, help="sky area per realization (deg^2)")
    parser.add_argument("--seed0", type=int, default=1000, help="realization i uses seed seed0 + i")
    parser.add_argument("--first", type=int, default=0, help="first realization index (to extend an earlier run)")
    parser.add_argument("--min-sep", type=float, default=0.5, help="minimum image separation (arcsec)")
    parser.add_argument("--max-sep", type=float, default=10.0)
    parser.add_argument("--z-s-min", type=float, default=0.1)
    parser.add_argument("--z-s-max", type=float, default=2.2, help="highest source redshift (SN K-correction limit)")
    parser.add_argument("--H0", type=float, default=70.0)
    parser.add_argument("--Om0", type=float, default=0.315)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("data/lens_population/slsim_gg_lenses.csv"))
    parser.add_argument("--hosts", type=int, default=0, metavar="N_KEEP",
                        help="instead of lenses, write N_KEEP SN Ia host candidates per realization (M*^0.74-weighted "
                             "SkyPy galaxies with z_s_min < z < z_s_max) for unlensed SNe; see run_host_realization")
    args = parser.parse_args()

    cfg = {k: getattr(args, k) for k in ("area", "seed0", "min_sep", "max_sep", "H0", "Om0")}
    cfg.update(z_s_min=args.z_s_min, z_s_max=args.z_s_max, n_keep=args.hosts)
    jobs = [(i, cfg) for i in range(args.first, args.first + args.n_real)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.hosts:
        return write_hosts(args, jobs)

    log = start_log(f"slsim_table_{args.out.stem}")  # follow: tail -f logs/slsim_table_<out stem>_latest.log
    log.info(f"{len(jobs)} realizations x {args.area} deg^2, z_s {args.z_s_min}-{args.z_s_max}, seeds {args.seed0 + args.first}+, "
             f"min separation {args.min_sep}\", {args.workers} workers -> {args.out}")
    t0 = time.time()
    frames, n_lenses = [], 0
    progress = Progress(log, len(jobs), "realizations", every=max(1, len(jobs) // 60))
    with get_context("spawn").Pool(args.workers) as pool:
        for real_id, rows in pool.imap_unordered(run_realization, jobs):
            frames.append(pd.DataFrame(rows))
            n_lenses += len(rows)
            progress.step(note=f"last: realization {real_id} with {len(rows)} lenses; {n_lenses} lenses so far")
    table = pd.concat(frames, ignore_index=True).sort_values(["realization", "lens_index"]).reset_index(drop=True)
    # Each row's share of the population depends on how much sky its run covered, so runs with
    # different source-redshift ranges (strata) can be combined correctly later.
    table["run_area_deg2"] = args.area * len(jobs)
    table["z_s_min"], table["z_s_max"] = args.z_s_min, args.z_s_max
    table.to_csv(args.out, index=False)

    import slsim

    meta = {
        "created": date.today().isoformat(),
        "n_lenses": int(len(table)),
        "n_realizations": len(jobs),
        "area_per_realization_deg2": args.area,
        "total_area_deg2": args.area * len(jobs),
        "seeds": [args.seed0 + i for i, _ in jobs],
        "cosmology": {"H0": args.H0, "Om0": args.Om0},
        "cuts": {"min_image_separation": args.min_sep, "max_image_separation": args.max_sep,
                 "z_s": [args.z_s_min, args.z_s_max], "deflector": "g<28, 0.01<z<2.5",
                 "sources": "all SkyPy galaxies (red+blue), no magnitude cut"},
        "slsim_commit": _git_commit(Path(slsim.__file__).parents[1]),
        "weights": "w_rate = SN Ia rate hosted by the source galaxy (Oguri & Marshall 2010 rate, 1/(1+z), host M*^0.74 within z+/-0.05); relative scale only",
        "lens_plane": "lenstronomy images/magnifications/delays at the host centre (SLSim convention)",
        "seconds": round(time.time() - t0),
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    ess = (table["w_rate"].sum() ** 2) / (table["w_rate"] ** 2).sum()
    log.info(f"{len(table)} lenses over {meta['total_area_deg2']:.2f} deg^2 -> {args.out}; "
             f"effective sample size under w_rate: {ess:.0f} ({100 * ess / len(table):.0f}%)")


if __name__ == "__main__":
    main()
