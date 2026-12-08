"""Image simulation: postage stamps of each simulated transient at every visit it was observed.

For each object (or lens system) and each visit, the stamp is

    science = PSF * (host galaxy [lensed] + lens galaxy) + PSF * (SN image fluxes) + noise

- **Same physics as the light curves.** SN fluxes are the light curve's noise-free
  ``flux_perfect`` (so magnification, delays, host and Milky Way dust match exactly), placed at
  the image positions saved by the simulation. Lensed host light is ray-traced through a caustics
  lens rebuilt from the saved lens parameters, which reproduces the saved image positions,
  magnifications and delays.
- **Same observing conditions.** Each visit's seeing (round PSF with FWHM = ``seeing``; Moffat or
  Gaussian, ``[imaging] psf``), zero point (nJy per electron), sky (electrons per pixel), exposure
  time and exposure count come from the epoch columns saved by ``run_simulation``
  (``OBSTABLE_SAVE_COLS``). Pixel noise uses the same terms as lightcurvelynx's
  ``poisson_bandflux_std``: source + sky + read noise + dark current, Gaussian-approximated. With
  the Gaussian PSF an isolated SN has the light curve's S/N; the Moffat's wings give a larger
  noise footprint, so a PSF fit on the stamps is somewhat noisier than the light curve says.
- **Template and difference image.** The template is a noisy coadd of the galaxies with a fixed
  PSF per band (a low quantile of the band's seeing). Per visit, a pixel-basis kernel fitted to
  map the template PSF onto the visit's PSF gives ``difference = science - template * kernel``;
  visits sharper than the template cannot be matched exactly and leave residuals.
- **Placeholders.** Galaxy light (``[imaging.host]``, ``[imaging.lens_galaxy]``): Sersic profiles
  with sizes in kpc, absolute r magnitudes, fixed observed colours and no k-correction. Replace
  with an SED-based model before using galaxy fluxes quantitatively.

Stamps are ``stamp_pixels`` square at the survey pixel scale, north up and east left
(``image[j, i]`` with j increasing north, i increasing west; display with ``origin="lower"``),
centred on the lens (lensed) or on the SN (unlensed; the host is offset from it). The OpSim rotator angle is ignored.
Images are in nJy per pixel, sky-subtracted.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage
import scipy.signal
import scipy.special
from astropy.cosmology import FlatLambdaCDM

from jolteon_lightcurvelynx.config import REPO_ROOT

AB_ZP_NJY = 31.4  # m_AB = 31.4 - 2.5 log10(flux / nJy)
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


# --------------------------------------------------------------------------------------------
# Survey constants and geometry
# --------------------------------------------------------------------------------------------
def survey_constants(config: dict) -> dict:
    """Read noise (e-/pixel/exposure), dark current (e-/pixel/s), pixel scale (arcsec), default
    exposure count, for the configured survey (the obs-table class defaults; no database load)."""
    from lightcurvelynx.obstable.lsst_obstable import LSSTObsTable
    from lightcurvelynx.obstable.opsim import OpSim

    cls = OpSim if config["survey"].get("source", "fake") == "opsim" else LSSTObsTable
    values = cls._default_survey_values
    return {k: float(values[k]) for k in ("read_noise", "dark_current", "pixel_scale", "nexposure")}


def pixel_centres(n: int, pixel_scale: float, oversample: int = 1):
    """(x_east, y_north) in arcsec of the (sub)pixel centres of an n x n stamp, shape (m, m) with
    m = n * oversample, laid out north up / east left (see module docstring)."""
    m = n * oversample
    c = (np.arange(m) - (m - 1) / 2.0) * (pixel_scale / oversample)
    return np.broadcast_to(-c[np.newaxis, :], (m, m)), np.broadcast_to(c[:, np.newaxis], (m, m))


def psf_settings(img_cfg: dict) -> dict:
    """``[imaging] psf`` ("moffat" or "gaussian") and ``moffat_beta``."""
    return {"model": img_cfg.get("psf", "gaussian"), "beta": float(img_cfg.get("moffat_beta", 4.765))}


def psf_profile(r2, fwhm: float, psf: dict):
    """Round PSF surface density (per arcsec^2, unit total flux) at squared radius r2 (arcsec^2).

    Moffat: (beta - 1) / (pi alpha^2) (1 + r^2 / alpha^2)^-beta with alpha = FWHM / (2 sqrt(2^(1/beta) - 1)).
    """
    if psf["model"] == "gaussian":
        sigma = fwhm * FWHM_TO_SIGMA
        return np.exp(-r2 / (2.0 * sigma**2)) / (2.0 * np.pi * sigma**2)
    if psf["model"] == "moffat":
        beta = psf["beta"]
        alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
        return (beta - 1.0) / (np.pi * alpha**2) * (1.0 + r2 / alpha**2) ** (-beta)
    raise ValueError(f"Unknown PSF model {psf['model']!r}; use 'moffat' or 'gaussian'.")


def psf_noise_area(fwhm, psf: dict):
    """Noise-equivalent area 1 / integral(P^2) (arcsec^2) of the round PSF: the footprint that sets a PSF
    fit's background noise. Gaussian 4 pi sigma^2; Moffat pi alpha^2 (2 beta - 1) / (beta - 1)^2."""
    fwhm = np.asarray(fwhm, dtype=float)
    if psf["model"] == "gaussian":
        return 4.0 * np.pi * (fwhm * FWHM_TO_SIGMA) ** 2
    beta = psf["beta"]
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    return np.pi * alpha**2 * (2.0 * beta - 1.0) / (beta - 1.0) ** 2


def point_sources(n: int, pixel_scale: float, xs, ys, fluxes, fwhm: float, psf: dict | None = None,
                  oversample: int = 5) -> np.ndarray:
    """Point sources (nJy per pixel). Gaussian PSF (default): integrated exactly over each pixel.
    Other PSFs: sampled at ``oversample`` x ``oversample`` sub-pixel centres and summed per pixel."""
    if psf is not None and psf["model"] != "gaussian":
        xf, yf = pixel_centres(n, pixel_scale, oversample)
        fine_area = (pixel_scale / oversample) ** 2
        fine = np.zeros(xf.shape)
        for x0, y0, f in zip(np.atleast_1d(xs), np.atleast_1d(ys), np.atleast_1d(fluxes)):
            if np.isfinite(f) and f != 0.0:
                fine += f * psf_profile((xf - x0) ** 2 + (yf - y0) ** 2, fwhm, psf) * fine_area
        return fine.reshape(n, oversample, n, oversample).sum(axis=(1, 3))
    sigma = fwhm * FWHM_TO_SIGMA
    c = (np.arange(n) - (n - 1) / 2.0) * pixel_scale
    x_cent, y_cent = -c, c  # column i -> x_east, row j -> y_north
    image = np.zeros((n, n))
    for x0, y0, f in zip(np.atleast_1d(xs), np.atleast_1d(ys), np.atleast_1d(fluxes)):
        if not np.isfinite(f) or f == 0.0:
            continue
        cdf = lambda edges, mu: 0.5 * (1.0 + scipy.special.erf((edges - mu) / (np.sqrt(2.0) * sigma)))  # noqa: E731
        fx = np.abs(cdf(x_cent + pixel_scale / 2, x0) - cdf(x_cent - pixel_scale / 2, x0))
        fy = np.abs(cdf(y_cent + pixel_scale / 2, y0) - cdf(y_cent - pixel_scale / 2, y0))
        image += f * np.outer(fy, fx)
    return image


def convolve_and_bin(fine: np.ndarray, fwhm: float, pixel_scale: float, oversample: int,
                     psf: dict | None = None) -> np.ndarray:
    """Convolve a fine-grid flux image with the PSF and sum it into survey pixels.

    Gaussian (default): ``gaussian_filter``. Other PSFs: FFT convolution with the profile sampled on
    the fine grid out to the stamp size (light scattered beyond that is lost, as for point sources).
    """
    n = fine.shape[0] // oversample
    if psf is None or psf["model"] == "gaussian":
        sigma_fine = fwhm * FWHM_TO_SIGMA / (pixel_scale / oversample)
        blurred = scipy.ndimage.gaussian_filter(fine, sigma_fine, mode="constant", truncate=5.0)
    else:
        h = fine.shape[0]  # kernel half-width in fine pixels: the whole stamp
        c = np.arange(-h, h + 1) * (pixel_scale / oversample)
        kernel = psf_profile(c[np.newaxis, :] ** 2 + c[:, np.newaxis] ** 2, fwhm, psf) * (pixel_scale / oversample) ** 2
        blurred = scipy.signal.fftconvolve(fine, kernel, mode="same")
    return blurred.reshape(n, oversample, n, oversample).sum(axis=(1, 3))


# --------------------------------------------------------------------------------------------
# Template PSF matching
# --------------------------------------------------------------------------------------------
def fit_matching_kernel(psf_template: np.ndarray, psf_science: np.ndarray, half: int, regularization: float) -> np.ndarray:
    """Pixel-basis kernel K, (2 half + 1)^2, minimising |psf_template * K - psf_science|^2 (ridge-regularised).

    Both PSFs are pixelised, unit-flux, centred stamps. ``*`` is ``scipy.signal.convolve2d(.., mode="same")``,
    i.e. (T * K)[y, x] = sum K[dy + half, dx + half] T[y - dy, x - dx]. When the science PSF is sharper than
    the template's, no kernel can match it and the fit leaves residuals, as in real difference imaging.
    """
    cols = [np.roll(psf_template, (dy, dx), axis=(0, 1)).ravel()
            for dy in range(-half, half + 1) for dx in range(-half, half + 1)]
    a = np.stack(cols, axis=1)
    ata = a.T @ a
    ridge = regularization * np.trace(ata) / ata.shape[0]
    k = np.linalg.solve(ata + ridge * np.eye(ata.shape[0]), a.T @ psf_science.ravel())
    return k.reshape(2 * half + 1, 2 * half + 1)


# --------------------------------------------------------------------------------------------
# Galaxies (caustics Sersic, so lens light shares the SIE's angle convention)
# --------------------------------------------------------------------------------------------
def sersic_ie_for_total_flux(total_flux, n, re, q):
    """Ie such that a caustics Sersic (Re along the major axis, axis ratio q) has this total flux.

    caustics' Sersic integrates to q * 2 pi n Re^2 Ie e^b b^(-2n) Gamma(2n).
    """
    b = scipy.special.gammaincinv(2.0 * n, 0.5)
    return total_flux / (q * 2.0 * np.pi * n * re**2 * np.exp(b) * b ** (-2.0 * n) * scipy.special.gamma(2.0 * n))


def _arr(value):
    import caustics

    return caustics.backend.as_array(np.asarray(value, dtype=float), dtype=caustics.backend.float64)


def sersic_unit_flux(x, y, *, x0, y0, q, phi, n, re):
    """Surface brightness (per arcsec^2) of a caustics Sersic normalised to total flux 1."""
    import caustics

    sersic = caustics.Sersic(
        name="galaxy", x0=_arr(x0), y0=_arr(y0), q=_arr(q), phi=_arr(phi), n=_arr(n), Re=_arr(re),
        Ie=_arr(sersic_ie_for_total_flux(1.0, n, re, q)),
    )
    return caustics.backend.to_numpy(sersic.brightness(_arr(x), _arr(y)))


def offset_in_galaxy(rng, *, re, q, phi, n_effective=1.0):
    """Draw an (x, y) offset (arcsec) from the centre of a Sersic galaxy (index ``n_effective``), following
    its light: radius from the Sersic surface density, then stretched/rotated like a caustics Sersic
    with axis ratio q and position angle phi.

    For a Sersic profile, P(r) ∝ r exp(-b (r/Re)^(1/n)), so u = b (r/Re)^(1/n) ~ Gamma(2n) and
    r = Re (u/b)^n (for n = 1, the exponential disk r ~ Gamma(2, Re/b))."""
    b = scipy.special.gammaincinv(2.0 * n_effective, 0.5)  # 1.678 for n = 1
    r = re * (rng.gamma(2.0 * n_effective, 1.0) / b) ** n_effective
    theta = rng.uniform(0.0, 2.0 * np.pi)
    xp, yp = r * np.cos(theta) / np.sqrt(q), r * np.sin(theta) * np.sqrt(q)  # q x'^2 + y'^2 / q = r^2
    return xp * np.cos(phi) - yp * np.sin(phi), xp * np.sin(phi) + yp * np.cos(phi)


@dataclass
class Galaxy:
    """A galaxy and its observed flux per band (nJy, after Milky Way dust).

    Centre, axis ratio, angle, Sersic index and Re are the population's (SLSim row or catalogue); ``shape``
    sets the light profile drawn with them (``draw_shape``): the single Sersic by default."""

    x0: float
    y0: float
    q: float
    phi: float
    n: float
    re: float  # arcsec, major axis
    flux: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    shape: dict = field(default_factory=lambda: {"kind": "sersic"})


# --------------------------------------------------------------------------------------------
# Light profiles beyond the single Sersic (``[imaging.profile]``), for robustness tests. All are
# achromatic (one unit-flux map per galaxy, scaled by the band fluxes) and keep the galaxy's centre,
# total flux, Re and position angle.
#   bulge_disk: n = 4 bulge (Re_b = frac * Re, rounder) + n = 1 disk (Re, q), bulge-to-total B/T.
#   clumpy:     the Sersic plus Gaussian clumps placed following its light, carrying a fraction f.
#   real:       an HST/COSMOS F814W galaxy (GalSim 23.5 training sample), early types (Sersic fit
#               n >= n_split) for lenses and late types for hosts, scaled to Re and rotated to phi.
#   mix:        each galaxy draws one of the above with the ``mix`` weights (mix_real: the ``mix_real`` weights).
#   roles:      a named lens / host pair (``[imaging.profile.roles]``), e.g. lens_sersic_host_real.
# --------------------------------------------------------------------------------------------
PROFILE_KINDS = ("sersic", "bulge_disk", "clumpy", "real")


def draw_shape(rng, gal: Galaxy, role: str, prof_cfg: dict, kpc_per_arcsec: float, fine_pixel: float) -> dict:
    """The light profile of a galaxy (role "host" or "lens") for ``[imaging.profile]``. Structure finer than the
    render grid (``fine_pixel``, arcsec) is smoothed to half a sub-pixel, so point sampling keeps its flux."""
    kind = prof_cfg.get("kind", "sersic")
    if kind in prof_cfg.get("roles", {}):  # a fixed kind per role, e.g. lens_sersic_host_real
        kind = prof_cfg["roles"][kind][role]
    if kind.startswith("mix"):  # "mix", or another weight table such as "mix_real"
        w = prof_cfg[kind]
        names = [k for k in PROFILE_KINDS if w.get(k, 0) > 0]
        p = np.array([w[k] for k in names], float)
        kind = names[int(rng.choice(len(names), p=p / p.sum()))]
    if kind == "sersic":
        return {"kind": "sersic"}
    if kind == "bulge_disk":
        c = prof_cfg["bulge_disk"]
        return {"kind": kind, "bt": float(rng.uniform(*c[f"{role}_bt"])),
                "re_bulge": float(gal.re * rng.uniform(*c["bulge_re_frac"])),
                "q_bulge": float(max(gal.q, rng.uniform(*c["bulge_q"])))}
    if kind == "clumpy":
        c = prof_cfg["clumpy"]
        k = max(1, int(rng.poisson(c["n_mean"])))
        # Clumps sit in the star-forming disk: placed following an exponential (n = 1) profile with the galaxy's Re.
        xy = np.array([offset_in_galaxy(rng, re=gal.re, q=gal.q, phi=gal.phi, n_effective=1.0) for _ in range(k)])
        return {"kind": kind, "f": float(rng.uniform(*c[f"{role}_f"])), "cx": xy[:, 0], "cy": xy[:, 1],
                "sigma": np.hypot(rng.uniform(*c["sigma_kpc"], size=k) / kpc_per_arcsec, 0.5 * fine_pixel),
                "w": rng.dirichlet(np.ones(k))}
    if kind == "real":
        cat = cosmos_catalogue(prof_cfg["real"])
        early = cat["n"] >= float(prof_cfg["real"].get("n_split", 2.5))
        pool = np.flatnonzero(early if role == "lens" else ~early)
        i = int(rng.choice(pool))
        scale = float(gal.re / cat["re"][i])
        return {"kind": kind, "index": i, "scale": scale, "rot": float(gal.phi - cat["phi"][i]), "flip": bool(rng.integers(2)),
                "smooth": 0.5 * fine_pixel / (cat["pix"] * scale)}  # in COSMOS pixels
    raise ValueError(f"unknown [imaging.profile] kind {kind!r}")


def galaxy_unit_flux(x, y, gal: Galaxy):
    """Surface brightness (per arcsec^2) of ``gal`` at (x, y), normalised to total flux 1."""
    s = gal.shape
    sersic = lambda n, re, q: sersic_unit_flux(x, y, x0=gal.x0, y0=gal.y0, q=q, phi=gal.phi, n=n, re=re)  # noqa: E731
    if s["kind"] == "sersic":
        return sersic(gal.n, gal.re, gal.q)
    if s["kind"] == "bulge_disk":
        return (1.0 - s["bt"]) * sersic(1.0, gal.re, gal.q) + s["bt"] * sersic(4.0, s["re_bulge"], s["q_bulge"])
    if s["kind"] == "clumpy":
        out = (1.0 - s["f"]) * sersic(gal.n, gal.re, gal.q)
        for cx, cy, sig, w in zip(s["cx"], s["cy"], s["sigma"], s["w"]):
            r2 = (x - gal.x0 - cx) ** 2 + (y - gal.y0 - cy) ** 2
            out = out + s["f"] * w * np.exp(-0.5 * r2 / sig**2) / (2.0 * np.pi * sig**2)
        return out
    if s["kind"] == "real":
        u, v = _real_frame(x - gal.x0, y - gal.y0, s)
        img, pix = cosmos_image(s["index"])
        if s["smooth"] > 0.3:
            img = scipy.ndimage.gaussian_filter(img, s["smooth"], mode="constant")
        c = (np.array(img.shape) - 1) / 2.0
        val = scipy.ndimage.map_coordinates(img, [v / pix + c[0], u / pix + c[1]], order=1, cval=0.0)
        return val / (pix * s["scale"]) ** 2  # img sums to 1 per (pix * scale)^2 sky pixel
    raise ValueError(s["kind"])


def _real_frame(dx, dy, s):
    """Sky offsets (arcsec) -> unscaled COSMOS image offsets (arcsec): undo the rotation, flip and scaling."""
    c, sn = np.cos(-s["rot"]), np.sin(-s["rot"])
    u, v = (dx * c - dy * sn) / s["scale"], (dx * sn + dy * c) / s["scale"]
    return (-u if s["flip"] else u), v


def offset_from_light(rng, gal: Galaxy):
    """An SN offset (x, y; arcsec) from the galaxy centre, following ``gal``'s light profile."""
    s = gal.shape
    if s["kind"] == "bulge_disk":
        if rng.uniform() < s["bt"]:
            return offset_in_galaxy(rng, re=s["re_bulge"], q=s["q_bulge"], phi=gal.phi, n_effective=4.0)
        return offset_in_galaxy(rng, re=gal.re, q=gal.q, phi=gal.phi, n_effective=1.0)
    if s["kind"] == "clumpy" and rng.uniform() < s["f"]:
        k = int(rng.choice(len(s["w"]), p=s["w"]))
        return tuple(float(v) for v in (s["cx"][k], s["cy"][k]) + rng.normal(0.0, s["sigma"][k], 2))
    if s["kind"] == "real":
        img, pix = cosmos_image(s["index"])
        k = int(rng.choice(img.size, p=img.ravel()))
        j, i = np.unravel_index(k, img.shape)
        c = (np.array(img.shape) - 1) / 2.0
        u, v = (i - c[1] + rng.uniform(-0.5, 0.5)) * pix, (j - c[0] + rng.uniform(-0.5, 0.5)) * pix
        u = -u if s["flip"] else u
        cr, sr = np.cos(s["rot"]), np.sin(s["rot"])
        return float(s["scale"] * (u * cr - v * sr)), float(s["scale"] * (u * sr + v * cr))
    return offset_in_galaxy(rng, re=gal.re, q=gal.q, phi=gal.phi, n_effective=gal.n)


_COSMOS: dict = {}


def cosmos_catalogue(real_cfg: dict) -> dict:
    """The COSMOS sample's usable galaxies (Sersic fit converged): fit n, major-axis Re (arcsec), angle, and
    their images from the pack made by ``build_cosmos_pack`` (memory-mapped)."""
    if "cat" in _COSMOS:
        return _COSMOS["cat"]
    from astropy.io import fits

    root, tag = _cosmos_root(real_cfg), real_cfg.get("sample", "23.5")
    fit = fits.getdata(root / f"real_galaxy_catalog_{tag}_fits.fits")
    sp = np.asarray(fit["sersicfit"], float)  # [I_hlr, hlr (pixels, major axis), n, q, boxiness, x0, y0, phi]
    status = np.asarray(fit["fit_status"])[:, 4]  # SERSICFIT status: 0 or 5 = failed
    pack = root / f"pack_{tag}"
    if not (pack / "offsets.npy").exists():
        raise FileNotFoundError(f"{pack}: run build_cosmos_pack first (python -m jolteon_lightcurvelynx.imaging cosmos-pack)")
    offsets, shapes = np.load(pack / "offsets.npy"), np.load(pack / "shapes.npy")
    ok = (status > 0) & (status < 5) & (sp[:, 1] > 0) & (shapes[:, 0] > 0)
    idx = np.flatnonzero(ok)
    pix = float(real_cfg.get("pixel_scale", 0.03))
    _COSMOS["cat"] = {"n": sp[idx, 2], "re": sp[idx, 1] * pix, "phi": sp[idx, 7], "pix": pix, "row": idx,
                      "flat": np.load(pack / "images.npy", mmap_mode="r"), "offsets": offsets, "shapes": shapes}
    return _COSMOS["cat"]


def cosmos_image(i: int):
    """Usable galaxy ``i``'s image (galaxy only, sum 1; see ``_clean_cosmos``) and the pixel scale."""
    cat = _COSMOS["cat"]
    r = cat["row"][i]
    h, w = cat["shapes"][r]
    return np.asarray(cat["flat"][cat["offsets"][r]: cat["offsets"][r] + h * w], float).reshape(h, w), cat["pix"]


def _cosmos_root(real_cfg: dict) -> Path:
    root = Path(real_cfg["dir"])
    return root if root.is_absolute() else REPO_ROOT / root


def _clean_cosmos(img: np.ndarray, noise_var: float) -> np.ndarray:
    """Only the galaxy, normalised to sum 1 (zeros if none): the connected region around the stamp centre where
    the image smoothed by 1.5 pixels exceeds the noise sigma (~5 sigma of the smoothed noise), grown by 2 pixels.
    Neighbours and noise elsewhere are set to 0."""
    sm = scipy.ndimage.gaussian_filter(img, 1.5)
    lab, _ = scipy.ndimage.label(sm > np.sqrt(noise_var))
    c = np.array(img.shape) // 2
    core = lab[c[0] - 3: c[0] + 4, c[1] - 3: c[1] + 4]
    if not (core > 0).any():
        return np.zeros_like(img)
    mask = scipy.ndimage.binary_dilation(lab == np.bincount(core[core > 0]).argmax(), iterations=2)
    img = np.where(mask, np.clip(img, 0.0, None), 0.0)
    return img / img.sum() if img.sum() > 0 else img


def _clean_cosmos_file(args):
    path, hdus, noise_var = args
    from astropy.io import fits

    with fits.open(path, memmap=True) as f:
        return [_clean_cosmos(np.asarray(f[int(h)].data, float), v).astype(np.float32) for h, v in zip(hdus, noise_var)]


def build_cosmos_pack(real_cfg: dict, workers: int = 8) -> None:
    """One-off: every COSMOS image, cleaned (``_clean_cosmos``), into ``<dir>/pack_<sample>/``: images.npy (all
    pixels, flat float32), offsets.npy and shapes.npy (per catalogue row; shape (0, 0) = no galaxy at the centre).
    Reading HDU k of the 1000-HDU image files directly parses every header before it (~0.3 s per galaxy)."""
    from concurrent.futures import ProcessPoolExecutor

    from astropy.io import fits

    root, tag = _cosmos_root(real_cfg), real_cfg.get("sample", "23.5")
    cat = fits.getdata(root / f"real_galaxy_catalog_{tag}.fits")
    files = np.char.strip(np.asarray(cat["GAL_FILENAME"]).astype(str))
    hdus, noise = np.asarray(cat["GAL_HDU"]), np.asarray(cat["NOISE_VARIANCE"], float)
    jobs = [(root / f, hdus[files == f], noise[files == f]) for f in np.unique(files)]
    rows = [np.flatnonzero(files == f) for f in np.unique(files)]
    images = [None] * len(files)
    with ProcessPoolExecutor(workers) as pool:
        for r, imgs in zip(rows, pool.map(_clean_cosmos_file, jobs)):
            for k, im in zip(r, imgs):
                images[k] = im if im.sum() > 0 else np.zeros((0, 0), np.float32)
    shapes = np.array([im.shape for im in images], np.int64)
    offsets = np.concatenate([[0], np.cumsum(shapes[:, 0] * shapes[:, 1])[:-1]])
    out = root / f"pack_{tag}"
    out.mkdir(exist_ok=True)
    np.save(out / "images.npy", np.concatenate([im.ravel() for im in images]))
    np.save(out / "shapes.npy", shapes)
    np.save(out / "offsets.npy", offsets)  # written last: marks the pack complete


def draw_galaxy(rng, gal_cfg: dict, z: float, cosmo, bands, *, q=None, phi=None, x0=0.0, y0=0.0) -> Galaxy:
    """Placeholder galaxy photometry/size from ``[imaging.host]`` / ``[imaging.lens_galaxy]``."""
    re_kpc = rng.uniform(gal_cfg["re_kpc_low"], gal_cfg["re_kpc_high"])
    kpc_per_arcsec = cosmo.angular_diameter_distance(z).to_value("kpc") * np.pi / (180.0 * 3600.0)
    q = rng.uniform(gal_cfg["q_low"], gal_cfg["q_high"]) if q is None else q
    phi = rng.uniform(0.0, np.pi) if phi is None else phi
    abs_mag_r = rng.normal(gal_cfg["abs_mag_r_mean"], gal_cfg["abs_mag_r_std"])
    m_r = abs_mag_r + cosmo.distmod(z).value  # no k-correction (placeholder)
    colours = gal_cfg["colour_minus_r"]
    flux = {b: 10.0 ** (-0.4 * (m_r + colours[b] - AB_ZP_NJY)) for b in bands}
    return Galaxy(
        x0=float(x0), y0=float(y0), q=float(q), phi=float(phi), n=float(gal_cfg["sersic_n"]),
        re=float(re_kpc / kpc_per_arcsec), flux=flux,
        meta={"z": float(z), "re_kpc": float(re_kpc), "abs_mag_r": float(abs_mag_r), "m_r": float(m_r)},
    )


def mw_transmission(config: dict, ebv: float, bands) -> dict:
    """Milky Way dust transmission per band at the band's mean wavelength (for galaxy light; the
    SN fluxes already include it)."""
    mw_cfg = config.get("mw_dust", {})
    if not mw_cfg.get("enabled", False) or not np.isfinite(ebv):
        return {b: 1.0 for b in bands}
    import extinction

    from jolteon_lightcurvelynx.models.base import build_passbands

    pbs = {pb.filter_name: pb for pb in build_passbands(config).passbands.values()}
    r_v = mw_cfg.get("r_v", 3.1)
    law = getattr(extinction, mw_cfg.get("law", "fitzpatrick99"))
    out = {}
    for b in bands:
        table = pbs[b].transmission_table  # columns: wavelength (A), transmission
        w_eff = np.sum(table[:, 0] * table[:, 1]) / np.sum(table[:, 1])
        out[b] = float(10.0 ** (-0.4 * law(np.array([w_eff]), r_v * ebv, r_v)[0]))
    return out


# --------------------------------------------------------------------------------------------
# Lens rebuilt from saved parameters
# --------------------------------------------------------------------------------------------
def rebuild_lens(config: dict, params: dict):
    """The caustics lens of a saved system, all parameters static (float64).

    SIE + external shear, plus a convergence sheet when the system had one (SLSim population). Shear
    and sheet centres are read back if they were sampled (SLSim), else they sit at the lens centre.
    """
    import caustics

    p = "lens_system."
    cosmo = caustics.FlatLambdaCDM(name="cosmo", h0=_arr(config["model"]["H0"] / 100.0), Om0=_arr(config["model"]["omega_m"]))
    sie = caustics.SIE(
        cosmology=cosmo, name="sie", x0=_arr(0.0), y0=_arr(0.0), s=0.0,
        q=_arr(params[p + "sie_q"]), phi=_arr(params[p + "sie_phi"]), Rein=_arr(params[p + "sie_Rein"]),
    )
    shear = caustics.ExternalShear(
        cosmology=cosmo, name="shear", x0=_arr(params.get(p + "shear_x0", 0.0)), y0=_arr(params.get(p + "shear_y0", 0.0)),
        gamma_1=_arr(params[p + "shear_gamma_1"]), gamma_2=_arr(params[p + "shear_gamma_2"]),
    )
    parts = [sie, shear]
    if p + "ms_kappa" in params:
        parts.append(caustics.MassSheet(
            cosmology=cosmo, name="ms", x0=_arr(params[p + "ms_x0"]), y0=_arr(params[p + "ms_y0"]), kappa=_arr(params[p + "ms_kappa"]),
        ))
    lens = caustics.SinglePlane(
        cosmology=cosmo, lenses=parts, name="lens",
        z_l=_arr(params[p + "lens_z_l"]), z_s=_arr(params["source.redshift"]),
    )
    return lens.to(dtype=caustics.backend.float64)


def slsim_galaxies(params: dict, bands, transmission: dict):
    """Host and lens galaxies from the SLSim row a system was drawn from, or None if it has none.

    Sizes, Sersic indices, shapes and u g r i z y magnitudes are the row's (caustics conventions, see
    lens_population.py). Tables made before u was added (2026-11-17) have no u; u then falls back to g.
    """
    r = "slsim_row."
    if r + "lens_mag_i" not in params:
        return None

    def flux(prefix):
        out = {}
        for b in bands:
            key = f"{r}{prefix}_mag_{b}" if f"{r}{prefix}_mag_{b}" in params else f"{r}{prefix}_mag_g"
            out[b] = 10.0 ** (-0.4 * (float(params[key]) - AB_ZP_NJY)) * transmission[b]
        return out

    host = Galaxy(
        x0=0.0, y0=0.0, q=float(params[r + "host_q"]), phi=float(params[r + "host_phi"]), n=float(params[r + "host_n"]),
        re=float(params[r + "host_re_major"]), flux=flux("host"),
        meta={"source": "slsim", "row_id": int(params[r + "row_id"]), "z": float(params[r + "z_s"]),
              "log10_M_star": float(np.log10(params[r + "host_M_star"]))},
    )
    lens_galaxy = Galaxy(
        x0=0.0, y0=0.0, q=float(params[r + "light_q"]), phi=float(params[r + "light_phi"]), n=float(params[r + "lens_n"]),
        re=float(params[r + "light_re"]), flux=flux("lens"),
        meta={"source": "slsim", "z": float(params[r + "z_l"]), "sigma_v": float(params[r + "sigma_v"])},
    )
    return host, lens_galaxy


_HOST_CATALOGUES: dict = {}


def catalogue_host(host_cfg: dict, rng, z: float, cosmo, bands, transmission: dict) -> Galaxy:
    """An unlensed SN's host from the SN Ia host catalogue (``[imaging.host] catalogue``; made by
    ``simulations/scripts/make_slsim_lens_table.py --hosts``: SkyPy galaxies resampled ∝ M*^0.74, the lensed hosts'
    galaxy model and SN-host weighting).

    A row is drawn uniformly among those with |z_row - z| < ``z_window`` (default 0.05), or among the
    ``min_candidates`` (default 20) nearest in z if the window holds fewer. The galaxy is moved to the
    SN's redshift: magnitudes shifted by the distance-modulus difference and size scaled by the
    angular-diameter-distance ratio (no k-correction; |dz| <= 0.05 except at the lowest redshifts).
    Shape conventions as the lensed hosts (lens_population: q, phi from e1, e2; Re = R_sersic / sqrt(q)).
    """
    import pandas as pd

    from jolteon_lightcurvelynx.lens_population import _q_phi

    path = Path(host_cfg["catalogue"])
    path = path if path.is_absolute() else REPO_ROOT / path
    if path not in _HOST_CATALOGUES:
        _HOST_CATALOGUES[path] = pd.read_csv(path).sort_values("z").reset_index(drop=True)
    tab = _HOST_CATALOGUES[path]
    zs = tab["z"].to_numpy()
    window, n_min = float(host_cfg.get("z_window", 0.05)), int(host_cfg.get("min_candidates", 20))
    # Optional (CC SNe): only some galaxy types (e.g. ["blue"], star-forming) and an extra mass weight
    # M*^reweight_mass_power on top of the catalogue's M*^0.74 (0.26 -> ∝ M*, ~ SFR on the main sequence).
    types = host_cfg.get("types")
    ok = np.isin(tab["host_type"].to_numpy(), types) if types else np.ones(len(tab), bool)
    idx = np.flatnonzero((np.abs(zs - z) < window) & ok)
    if len(idx) < n_min:
        cand = np.flatnonzero(ok)
        idx = cand[np.argsort(np.abs(zs[cand] - z))[:n_min]]
    power = float(host_cfg.get("reweight_mass_power", 0.0))
    if power:
        w = tab["host_M_star"].to_numpy()[idx] ** power
        row = tab.iloc[int(rng.choice(idx, p=w / w.sum()))]
    else:
        row = tab.iloc[int(rng.choice(idx))]
    z_h = float(row["z"])
    dm = float(cosmo.distmod(z).value - cosmo.distmod(z_h).value)
    size_scale = float(cosmo.angular_diameter_distance(z_h).value / cosmo.angular_diameter_distance(z).value)
    q, phi = _q_phi(float(row["host_e1"]), float(row["host_e2"]))
    flux = {b: 10.0 ** (-0.4 * (float(row[f"host_mag_{b}"]) + dm - AB_ZP_NJY)) * transmission[b] for b in bands}
    return Galaxy(
        x0=0.0, y0=0.0, q=float(q), phi=float(phi), n=float(row["host_n"]),
        re=float(row["host_re"]) / np.sqrt(q) * size_scale, flux=flux,
        meta={"source": "skypy_catalogue", "realization": int(row["realization"]), "galaxy_index": int(row["galaxy_index"]),
              "z": z, "z_catalogue": z_h, "dm_shift": dm, "log10_M_star": float(np.log10(row["host_M_star"])),
              "type": str(row["host_type"])},
    )


# --------------------------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------------------------
@dataclass
class Scene:
    """Everything needed to render one object's stamps."""

    key: str
    sn_x: np.ndarray  # per SN image, arcsec east of stamp centre
    sn_y: np.ndarray
    epochs: pd.DataFrame  # one row per visit: mjd, filter, conditions, flux_0..flux_{k-1}
    host_unit: np.ndarray  # fine-grid host light per unit intrinsic flux (lensed if a lens)
    lens_unit: np.ndarray | None  # fine-grid lens light per unit flux, or None
    host: Galaxy
    lens_galaxy: Galaxy | None
    meta: dict


def _epoch_table(rows: list[tuple[int, pd.DataFrame]]) -> pd.DataFrame:
    """Merge the light curves of a system's images into one row per visit.

    Each image's light curve has its own time window, so a visit missing from an image's light
    curve gets SN flux 0 there (the SN is outside its modelled phase range in that image).
    """
    cond_cols = ["seeing", "zp", "sky_bg_e", "exptime", "nexposure", "maglim", "rotation"]
    merged = None
    for k, lc in rows:
        part = lc[["mjd", "filter", *[c for c in cond_cols if c in lc.columns], "flux_perfect"]].copy()
        part = part[np.isfinite(part["flux_perfect"].astype(float))]
        part = part.rename(columns={"flux_perfect": f"flux_{k}"})
        if merged is None:
            merged = part
        else:
            merged = merged.merge(part, on=["mjd", "filter", *[c for c in cond_cols if c in part.columns]], how="outer")
    merged = merged.sort_values("mjd").reset_index(drop=True)
    flux_cols = [c for c in merged.columns if c.startswith("flux_")]
    merged[flux_cols] = merged[flux_cols].fillna(0.0)
    return merged


def build_scene(config: dict, lcs: pd.DataFrame, rows: list[int]) -> Scene:
    """Build the scene for one unlensed object (one row) or one lens system (its image rows)."""
    import caustics

    img_cfg = config["imaging"]
    n, os_ = img_cfg["stamp_pixels"], img_cfg["oversample"]
    pixel_scale = survey_constants(config)["pixel_scale"]
    params = [lcs["params"].iloc[r] for r in rows]
    p0 = params[0]
    lensed = "lensed.system_id" in p0
    key = f"system_{int(p0['lensed.system_id']):06d}" if lensed else f"object_{int(lcs['id'].iloc[rows[0]]):06d}"
    rng = np.random.default_rng([int(img_cfg["seed"]), int(key.split("_")[1])])

    cosmo = FlatLambdaCDM(H0=config["model"]["H0"], Om0=config["model"]["omega_m"])
    z_s = float(p0["source.redshift"])
    lc_frames = [(k, lcs["lightcurve"].iloc[r]) for k, r in enumerate(rows) if lcs["lightcurve"].iloc[r] is not None]
    epochs = _epoch_table(lc_frames)
    for k in range(len(rows)):  # an image with no epochs at all still gets a (zero) flux column
        if f"flux_{k}" not in epochs.columns:
            epochs[f"flux_{k}"] = 0.0
    bands = sorted(set(epochs["filter"]))
    transmission = mw_transmission(config, float(p0.get("mw_dust.ebv", np.nan)), bands)

    # Galaxy light: the SLSim row's when the system came from the SLSim population, else placeholders.
    # Hosts: the SN Ia host catalogue when ``[imaging.host] catalogue`` is set (both classes; for a lensed
    # system at z_s: the lens selection does not depend on the source galaxy, only on its redshift),
    # else the SLSim row's host (lensed), else placeholders. The lens galaxy is always the SLSim row's.
    from_slsim = slsim_galaxies(p0, bands, transmission)
    slsim_lens_galaxy = from_slsim[1] if from_slsim is not None else None
    if img_cfg["host"].get("catalogue"):
        host = catalogue_host(img_cfg["host"], rng, z_s, cosmo, bands, transmission)
    elif from_slsim is not None:
        host = from_slsim[0]
    else:
        host = draw_galaxy(rng, img_cfg["host"], z_s, cosmo, bands)
        host.flux = {b: f * transmission[b] for b, f in host.flux.items()}
    # Light profiles (``[imaging.profile]``; default: the single Sersic, with the draws as before). Shapes use
    # their own generator so the sersic kind reproduces earlier runs exactly.
    prof_cfg = img_cfg.get("profile", {"kind": "sersic"})
    shape_rng = np.random.default_rng([int(img_cfg["seed"]), int(key.split("_")[1]), 7])
    kpc_per_arcsec = lambda z: cosmo.angular_diameter_distance(z).to_value("kpc") * np.pi / 648000.0  # noqa: E731
    fine_pixel = pixel_scale / os_
    host.shape = draw_shape(shape_rng, host, "host", prof_cfg, kpc_per_arcsec(z_s), fine_pixel)
    if host.shape["kind"] == "sersic":
        dx, dy = offset_in_galaxy(rng, re=host.re, q=host.q, phi=host.phi, n_effective=host.n)
    else:
        dx, dy = offset_from_light(rng, host)
    xf, yf = pixel_centres(n, pixel_scale, os_)
    lens = rebuild_lens(config, p0) if lensed else None

    def unit_map(gal: Galaxy, through_lens: bool):
        """Fine-grid light per unit flux. Galaxies with a Sersic component smaller than two sub-pixels are
        point-sampled ``[imaging] compact_supersample`` times finer per side and summed back: one sample per
        sub-pixel puts anywhere from ~0.5x to ~3x the flux of an Re ~ 0.04" n = 4 Sersic on the grid."""
        k = int(img_cfg.get("compact_supersample", 1))
        if k <= 1 or min(gal.re, gal.shape.get("re_bulge", np.inf)) >= 2.0 * fine_pixel:
            x, y, k = (bx, by, 1) if through_lens else (xf, yf, 1)
        else:
            x, y = pixel_centres(n, pixel_scale, os_ * k)
            if through_lens:
                x, y = (caustics.backend.to_numpy(v) for v in lens.raytrace(_arr(x), _arr(y)))
        m = n * os_
        return (galaxy_unit_flux(x, y, gal) * (fine_pixel / k) ** 2).reshape(m, k, m, k).sum(axis=(1, 3))

    if lensed:
        # SN at the saved source position; host centre offset from it in the source plane.
        host.x0, host.y0 = float(p0["lensed.source_x"]) - dx, float(p0["lensed.source_y"]) - dy
        bx, by = lens.raytrace(_arr(xf), _arr(yf))
        bx, by = caustics.backend.to_numpy(bx), caustics.backend.to_numpy(by)
        host_unit = unit_map(host, through_lens=True)
        if from_slsim is not None:
            lens_galaxy = slsim_lens_galaxy  # the row's own light profile (SLSim relates it to the mass)
        else:
            # Placeholder lens light traces the SIE mass (same centre, axis ratio and angle).
            lens_galaxy = draw_galaxy(
                rng, img_cfg["lens_galaxy"], float(p0["lens_system.lens_z_l"]), cosmo, bands,
                q=float(p0["lens_system.sie_q"]), phi=float(p0["lens_system.sie_phi"]),
            )
            lens_galaxy.flux = {b: f * transmission[b] for b, f in lens_galaxy.flux.items()}
        lens_galaxy.shape = draw_shape(shape_rng, lens_galaxy, "lens", prof_cfg,
                                       kpc_per_arcsec(float(p0["lens_system.lens_z_l"])), fine_pixel)
        lens_unit = unit_map(lens_galaxy, through_lens=False)
        order = np.argsort([int(p["lensed.image_id"]) for p in params])
        sn_x = np.array([float(params[i]["lensed.image_x"]) for i in order])
        sn_y = np.array([float(params[i]["lensed.image_y"]) for i in order])
        meta = {
            "system_id": int(p0["lensed.system_id"]), "z_s": z_s, "z_l": float(p0["lens_system.lens_z_l"]),
            "rein": float(p0["lens_system.sie_Rein"]), "source_x": float(p0["lensed.source_x"]),
            "source_y": float(p0["lensed.source_y"]),
            "macro_magnification": [float(params[i]["lensed.macro_magnification"]) for i in order],
            "time_delay": [float(params[i]["lensed.time_delay"]) for i in order],
            "host_magnification": float(host_unit.sum()),
        }
        # Epoch columns flux_k must follow image_id order.
        epochs = epochs.rename(columns={f"flux_{k}": f"_f{k}" for k in range(len(rows))})
        epochs = epochs.rename(columns={f"_f{int(order[j])}": f"flux_{j}" for j in range(len(order))})
    else:
        # Centred on the SN (as transient cutouts are), with the host offset from it: at low z a
        # host spans several arcsec and an SN centred on the host could fall off the stamp.
        host.x0, host.y0 = -float(dx), -float(dy)
        host_unit = unit_map(host, through_lens=False)
        lens_unit, lens_galaxy = None, None
        sn_x, sn_y = np.array([0.0]), np.array([0.0])
        meta = {"object_id": int(lcs["id"].iloc[rows[0]]), "z": z_s}

    meta.update({"mw_ebv": float(p0.get("mw_dust.ebv", np.nan)), "sn_offset_from_host": [float(dx), float(dy)],
                 "host_profile": host.shape["kind"], "lens_profile": lens_galaxy.shape["kind"] if lens_galaxy else ""})
    return Scene(key, sn_x, sn_y, epochs, host_unit, lens_unit, host, lens_galaxy, meta)


def brightest_epochs(scene: Scene, image: int | None = None, mjd_range=None) -> list[int]:
    """Per band, the position (in ``scene.epochs``) of the visit where the SN is brightest: summed over
    its images, or only image ``image`` (its ``flux_<image>`` column, i.e. image_id order); only visits
    with ``mjd_range[0] <= mjd <= mjd_range[1]`` if given. Bands sorted u g r i z y; bands with no such
    visit, or whose visits all have zero SN flux, are skipped."""
    cols = [f"flux_{image}"] if image is not None else [c for c in scene.epochs.columns if c.startswith("flux_")]
    flux = scene.epochs[cols].to_numpy(float).sum(axis=1)
    mjd = scene.epochs["mjd"].to_numpy(float)
    keep = np.ones(len(mjd), bool) if mjd_range is None else (mjd >= mjd_range[0]) & (mjd <= mjd_range[1])
    order = {b: i for i, b in enumerate("ugrizy")}
    picks = []
    for band in sorted(set(scene.epochs["filter"]), key=lambda b: order.get(b, 99)):
        idx = np.flatnonzero((scene.epochs["filter"].to_numpy() == band) & keep)
        if len(idx) and np.max(flux[idx]) > 0:
            picks.append(int(idx[np.argmax(flux[idx])]))
    return picks


PEAK_STAMP_KEYS = ("science", "template", "difference")
MAX_IMAGES = 5  # per-stamp SN image fluxes are padded to this many (SIE + shear: at most 4, plus a rare central one)


def _scalar_params(params: dict) -> dict:
    """A params dict as parquet-friendly values: numpy scalars to Python, arrays to lists."""
    out = {}
    for k, v in params.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, np.generic):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def _brightest_image(lcs: pd.DataFrame, rows: list[int]):
    """The system's brightest image (largest |macro magnification|; unlensed: the SN itself, N = 1,
    |mu| = 1) and the metadata row shared by the peak and alert modes: every parameter of that image
    (``lensed_images.all_*`` lists cover all images), sky position, N, the image's t0.

    Returns (params, lensed, k, p, lc, image_id, t0, z, meta), k = position of the image in ``rows``."""
    params = [lcs["params"].iloc[r] for r in rows]
    lensed = "lensed.system_id" in params[0]
    if lensed:
        k = int(np.argmax([abs(float(q["lensed.macro_magnification"])) for q in params]))
        p, lc = params[k], lcs["lightcurve"].iloc[rows[k]]
        image_id, t0, z = int(p["lensed.image_id"]), float(p["lensed.t0"]), float(p["source.redshift"])
    else:
        k, p, lc = 0, params[0], lcs["lightcurve"].iloc[rows[0]]
        image_id, t0, z = 0, float(lcs["t0"].iloc[rows[0]]), float(lcs["z"].iloc[rows[0]])
    object_id = int(p["lensed.system_id"]) if lensed else int(lcs["id"].iloc[rows[0]])
    meta = {"object_id": object_id, "lensed": lensed,
            "ra": float(lcs["ra"].iloc[rows[k]]), "dec": float(lcs["dec"].iloc[rows[k]]), "n_images": len(rows),
            "brightest_image_id": image_id, "brightest_t0": t0,
            "brightest_n_epochs": 0 if lc is None else len(lc), **_scalar_params(p)}
    return params, lensed, k, p, lc, image_id, t0, z, meta


def peak_stamps(config: dict, lcs: pd.DataFrame, rows: list[int], half_window_rest: float, min_snr: float):
    """Metadata, and near-peak stamps, for the brightest image (largest |macro magnification|) of a system.

    Per band, the visit where that image is brightest within ``half_window_rest`` rest-frame days of its
    t0 (``lensed.t0``; observer window ``half_window_rest * (1 + z_s)``). S/N of a visit is the image's
    light-curve ``flux / fluxerr`` (noisy, as a detection would see it); ``snr_true`` uses
    ``flux_perfect``. The system passes if any band's S/N >= ``min_snr``; only then are the stamps
    (science, template, difference; every selected band, including those below the cut) rendered.

    Returns (metadata row, arrays or None). The metadata row holds every parameter of the brightest
    image (the ``lensed_images.all_*`` lists cover all images), the per-band picks and ``passes``.
    """
    params, lensed, k, p, lc, image_id, t0, z, meta = _brightest_image(lcs, rows)
    half = half_window_rest * (1.0 + z)
    meta["half_window_obs_days"] = half

    picks = []  # (band, mjd, snr, snr_true) per band, from the image's own light curve
    if lc is not None and len(lc):
        near = lc[np.abs(lc["mjd"].to_numpy(float) - t0) <= half]
        for band, s in near.groupby("filter"):
            if np.max(s["flux_perfect"]) > 0:
                r = s.iloc[int(np.argmax(s["flux_perfect"].to_numpy(float)))]
                picks.append((band, float(r["mjd"]), float(r["flux"] / r["fluxerr"]), float(r["flux_perfect"] / r["fluxerr"])))
    for band, mjd, snr, snr_true in picks:
        meta.update({f"peak_mjd_{band}": mjd, f"peak_phase_{band}": (mjd - t0) / (1.0 + z),
                     f"peak_snr_{band}": snr, f"peak_snr_true_{band}": snr_true})
    meta["peak_bands"] = "".join(b for b in "ugrizy" if any(q[0] == b for q in picks))
    meta["peak_snr_max"] = max((q[2] for q in picks), default=np.nan)
    meta["passes"] = bool(picks) and meta["peak_snr_max"] >= min_snr
    if not meta["passes"]:
        return meta, None

    scene = build_scene(config, lcs, rows)
    # scene flux columns follow image_id order
    j = sorted(int(q["lensed.image_id"]) for q in params).index(image_id) if lensed else 0
    sel = brightest_epochs(scene, image=j, mjd_range=(t0 - half, t0 + half))
    a = render_scene(config, scene, epochs=sel)
    snr = {(b, m): (s, st) for b, m, s, st in picks}
    n = len(sel)
    sn_flux = np.full((n, MAX_IMAGES), np.nan, np.float32)
    sn_flux[:, : a["sn_flux"].shape[1]] = a["sn_flux"][:, :MAX_IMAGES]
    out = {key: a[key] for key in PEAK_STAMP_KEYS}
    out.update({
        "filter": a["filter"], "mjd": a["mjd"], "rest_phase": (a["mjd"] - t0) / (1.0 + z),
        "seeing": a["seeing"], "zp": a["zp"], "sky_bg_e": a["sky_bg_e"],
        "template_fwhm": a["template_fwhm"], "template_sigma": a["template_sigma"],
        "snr": np.array([snr.get((b, m), (np.nan, np.nan))[0] for b, m in zip(a["filter"], a["mjd"])]),
        "snr_true": np.array([snr.get((b, m), (np.nan, np.nan))[1] for b, m in zip(a["filter"], a["mjd"])]),
        "sn_flux": sn_flux, "brightest_slot": np.full(n, j, int),
        "brightest_x": np.full(n, scene.sn_x[j]), "brightest_y": np.full(n, scene.sn_y[j]),
    })
    return meta, out


def render_scene(config: dict, scene: Scene, epochs=None) -> dict:
    """Render visits of a scene: all, or the positions ``epochs`` in ``scene.epochs``. Returns arrays
    (E, n, n) in nJy/pixel plus per-visit info. The template (PSF, noise) always comes from all of a
    band's visits, and each visit's noise is seeded by the visit, so a visit renders identically
    whichever subset it is rendered in."""
    img_cfg = config["imaging"]
    n, os_ = img_cfg["stamp_pixels"], img_cfg["oversample"]
    const = survey_constants(config)
    pixel_scale = const["pixel_scale"]
    flux_cols = sorted((c for c in scene.epochs.columns if c.startswith("flux_")), key=lambda c: int(c.split("_")[1]))

    # Template: a coadd of `template_coadd` SN-free visits per band. Its noise is ONE realization per
    # band (the same template is subtracted from every epoch in that band), with variance equal to the
    # band's median single-visit background variance (sky + read + dark) divided by the coadd depth.
    # It has its own random stream, so the science images do not change with this setting.
    coadd = float(img_cfg.get("template_coadd", 20))
    t_rng = np.random.default_rng([int(img_cfg["seed"]), int(scene.key.split("_")[1]), 2])
    template_sigma = {}
    for band, eps in scene.epochs.groupby("filter"):
        nexp = eps["nexposure"].astype(float).fillna(const["nexposure"]) if "nexposure" in eps else const["nexposure"]
        bkg_var = (eps["sky_bg_e"].astype(float) + const["read_noise"] ** 2 * nexp
                   + const["dark_current"] * eps["exptime"].astype(float)) * eps["zp"].astype(float) ** 2
        template_sigma[band] = float(np.sqrt(np.median(bkg_var) / coadd))
    template_noise = {band: t_rng.normal(0.0, s, (n, n)) for band, s in sorted(template_sigma.items())}

    # The template has its own PSF per band: FWHM = the `template_seeing_quantile` quantile of the band's
    # seeing (a coadd of the better-seeing visits). Each epoch's difference image subtracts the template
    # convolved with a kernel fitted to map the template PSF onto that epoch's PSF.
    psf = psf_settings(img_cfg)
    half = int(img_cfg.get("kernel_half_pixels", 7))
    reg = float(img_cfg.get("kernel_regularization", 1e-6))
    template_fwhm = {band: float(np.quantile(eps["seeing"].astype(float), float(img_cfg.get("template_seeing_quantile", 0.2))))
                     for band, eps in scene.epochs.groupby("filter")}

    def galaxies_fine(band):
        fine = scene.host_unit * scene.host.flux[band]
        if scene.lens_unit is not None:
            fine = fine + scene.lens_unit * scene.lens_galaxy.flux[band]
        return fine

    template_model = {band: convolve_and_bin(galaxies_fine(band), fwhm, pixel_scale, os_, psf)
                      for band, fwhm in template_fwhm.items()}
    template_psf = {band: point_sources(n, pixel_scale, [0.0], [0.0], [1.0], fwhm, psf, os_)
                    for band, fwhm in template_fwhm.items()}

    out = {k: [] for k in ("science", "variance", "scene_model", "sn_model", "template", "template_model",
                           "kernel", "difference", "difference_variance")}
    selected = scene.epochs if epochs is None else scene.epochs.iloc[list(epochs)]
    positions = range(len(scene.epochs)) if epochs is None else list(epochs)
    for pos, (_, ep) in zip(positions, selected.iterrows()):
        rng = np.random.default_rng([int(img_cfg["seed"]), int(scene.key.split("_")[1]), 1, int(pos)])
        band, fwhm = ep["filter"], float(ep["seeing"])
        scene_model = convolve_and_bin(galaxies_fine(band), fwhm, pixel_scale, os_, psf)
        sn_model = point_sources(n, pixel_scale, scene.sn_x, scene.sn_y, ep[flux_cols].to_numpy(float), fwhm, psf, os_)
        model = scene_model + sn_model

        zp = float(ep["zp"])
        nexp = float(ep["nexposure"]) if pd.notna(ep.get("nexposure")) else const["nexposure"]
        var_e = (np.clip(model, 0.0, None) / zp + float(ep["sky_bg_e"]) + const["read_noise"] ** 2 * nexp
                 + const["dark_current"] * float(ep["exptime"]))
        variance = var_e * zp**2
        science = model + rng.normal(0.0, np.sqrt(variance))
        template = template_model[band] + template_noise[band]
        kernel = fit_matching_kernel(template_psf[band], point_sources(n, pixel_scale, [0.0], [0.0], [1.0], fwhm, psf, os_),
                                     half, reg)
        out["science"].append(science)
        out["variance"].append(variance)
        out["scene_model"].append(scene_model)
        out["sn_model"].append(sn_model)
        out["template"].append(template)
        out["template_model"].append(template_model[band])
        out["kernel"].append(kernel)
        out["difference"].append(science - scipy.signal.convolve2d(template, kernel, mode="same"))
        # Template noise is white, so convolving it scales its variance by sum(K^2) (and correlates it).
        out["difference_variance"].append(variance + template_sigma[band] ** 2 * np.sum(kernel**2))

    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}
    arrays["sn_flux"] = selected[flux_cols].to_numpy(np.float32)
    for col in ("mjd", "seeing", "zp", "sky_bg_e"):
        arrays[col] = selected[col].to_numpy(float)
    arrays["filter"] = selected["filter"].to_numpy(str)
    arrays["epoch_index"] = np.asarray(list(positions), dtype=int)
    arrays["template_sigma"] = np.array([template_sigma[b] for b in arrays["filter"]])
    arrays["template_fwhm"] = np.array([template_fwhm[b] for b in arrays["filter"]])
    arrays["sn_x"], arrays["sn_y"] = scene.sn_x, scene.sn_y
    return arrays


ALERT_EDGE = 8  # pixels: detections are searched for at least this far from the stamp edge (kernel edge effects)
ALERT_CHUNK = 4  # candidate visits rendered per call while searching for the first detection


def detection_map(difference: np.ndarray, difference_variance: np.ndarray, fwhm: float, pixel_scale: float,
                  psf: dict, oversample: int) -> np.ndarray:
    """PSF matched-filter S/N map of a difference image (as difference-image detection does):
    (D * P) / sqrt(V * P^2), with P the visit's unit-flux pixelised PSF (symmetric, so correlation =
    convolution) and V the per-pixel difference variance (template-noise correlations ignored)."""
    n = difference.shape[0]
    h = min(n // 2 - 1, int(np.ceil(3.0 * fwhm / pixel_scale)))
    P = point_sources(2 * h + 1, pixel_scale, [0.0], [0.0], [1.0], fwhm, psf, oversample)
    P = P / P.sum()
    num = scipy.signal.fftconvolve(difference, P, mode="same")
    den = np.sqrt(np.clip(scipy.signal.fftconvolve(difference_variance, P**2, mode="same"), 1e-30, None))
    return num / den


def _visit_snr_estimate(epochs: pd.DataFrame, const: dict, psf: dict, pixel_scale: float) -> np.ndarray:
    """Noise-free S/N of the summed SN flux in each visit against background noise over the PSF's
    noise-equivalent area: the S/N of a perfectly blended detection, an upper bound for resolved
    images. Used only to skip visits that cannot plausibly reach the detection threshold."""
    flux = epochs[[c for c in epochs.columns if c.startswith("flux_")]].to_numpy(float).sum(axis=1)
    nexp = epochs["nexposure"].astype(float).fillna(const["nexposure"]) if "nexposure" in epochs else const["nexposure"]
    var_pix = (epochs["sky_bg_e"].astype(float) + const["read_noise"] ** 2 * nexp
               + const["dark_current"] * epochs["exptime"].astype(float)) * epochs["zp"].astype(float) ** 2
    npix = psf_noise_area(epochs["seeing"].astype(float).to_numpy(), psf) / pixel_scale**2
    return flux / np.sqrt(np.asarray(var_pix, float) * npix)


def alert_stamps(config: dict, lcs: pd.DataFrame, rows: list[int], nsigma: float = 5.0, other_band_days: float = 5.0,
                 prefilter_snr: float = 3.0, match_radius_fwhm: float = 1.0):
    """Rubin-alert-like selection: the first visit whose difference image has a >= ``nsigma`` detection of
    the SN, and stamps of that visit plus each other band's nearest visit after it.

    - **Detection.** Visits are rendered in time order (each with its own noise, as in the full render),
      and the difference image's PSF matched-filter S/N map (``detection_map``) is searched at least
      ``ALERT_EDGE`` pixels from the stamp edge. A visit triggers if the map has a pixel >= ``nsigma``
      within ``match_radius_fwhm`` x FWHM of an SN image with flux in that visit (blended images give
      one detection, as in Rubin). Detections elsewhere (subtraction residuals of the galaxies) are not
      the SN and do not trigger; the largest one in the triggering visit is recorded (``max_snr_elsewhere``).
    - **Speed.** Visits whose blended noise-free S/N estimate (``_visit_snr_estimate``) is below
      ``prefilter_snr`` are not rendered: reaching 5 sigma from there needs a > 2 sigma noise excursion
      over the whole PSF. The simulated light curves start at -10 rest-frame days, so detection does too.
    - **Kept.** The triggering visit and, in each other band, the first visit within ``other_band_days``
      (observer frame) after it. Each stamp records the matched-filter S/N at the detection position.

    Returns (metadata row, arrays or None); ``passes`` = detected.
    """
    params, lensed, k, p, lc, image_id, t0, z, meta = _brightest_image(lcs, rows)
    meta.update(passes=False, trigger_mjd=np.nan, trigger_band="", trigger_snr=np.nan, trigger_rest_phase=np.nan,
                n_rendered_visits=0, max_snr_elsewhere=np.nan, trigger_x=np.nan, trigger_y=np.nan, alert_bands="")
    frames = [(jj, lcs["lightcurve"].iloc[r]) for jj, r in enumerate(rows)
              if lcs["lightcurve"].iloc[r] is not None and len(lcs["lightcurve"].iloc[r])]
    if not frames:
        return meta, None
    img_cfg = config["imaging"]
    const, psf = survey_constants(config), psf_settings(img_cfg)
    pixel_scale, n, os_ = const["pixel_scale"], img_cfg["stamp_pixels"], img_cfg["oversample"]
    if not np.any(_visit_snr_estimate(_epoch_table(frames), const, psf, pixel_scale) >= prefilter_snr):
        return meta, None

    scene = build_scene(config, lcs, rows)
    meta.update(host_profile=scene.meta["host_profile"], lens_profile=scene.meta["lens_profile"])
    est = _visit_snr_estimate(scene.epochs, const, psf, pixel_scale)  # same visits, in the scene's (mjd) order
    candidates = [int(i) for i in np.flatnonzero(est >= prefilter_snr)]
    j = sorted(int(q["lensed.image_id"]) for q in params).index(image_id) if lensed else 0
    c = (n - 1) / 2.0
    xs, ys = -(np.arange(n) - c) * pixel_scale, (np.arange(n) - c) * pixel_scale  # sky offsets of columns / rows
    inner = np.zeros((n, n), bool)
    inner[ALERT_EDGE:-ALERT_EDGE, ALERT_EDGE:-ALERT_EDGE] = True

    trigger = None
    for s in range(0, len(candidates), ALERT_CHUNK):  # time order, a few visits per render, stop at the first detection
        chunk = candidates[s: s + ALERT_CHUNK]
        a = render_scene(config, scene, epochs=chunk)
        meta["n_rendered_visits"] += len(chunk)
        for e, pos in enumerate(chunk):
            fwhm = float(a["seeing"][e])
            snr = detection_map(a["difference"][e], a["difference_variance"][e], fwhm, pixel_scale, psf, os_)
            lit = a["sn_flux"][e] > 0
            near = np.zeros((n, n), bool)
            for x0, y0 in zip(scene.sn_x[lit], scene.sn_y[lit]):
                near |= np.hypot(xs[None, :] - x0, ys[:, None] - y0) <= match_radius_fwhm * fwhm
            near &= inner
            if near.any() and snr[near].max() >= nsigma:
                jj, ii = np.unravel_index(np.argmax(np.where(near, snr, -np.inf)), snr.shape)
                far = inner & ~near
                trigger = (pos, float(a["mjd"][e]), str(a["filter"][e]), float(snr[jj, ii]), int(jj), int(ii),
                           float(snr[far].max()) if far.any() else np.nan)
                break
        if trigger is not None:
            break
    if trigger is None:
        return meta, None

    pos, t_trig, band_trig, det_snr, jj, ii, elsewhere = trigger
    keep = [pos]
    ep_band, ep_mjd = scene.epochs["filter"].to_numpy(), scene.epochs["mjd"].to_numpy(float)
    for band in "ugrizy":
        if band != band_trig:
            later = np.flatnonzero((ep_band == band) & (ep_mjd >= t_trig) & (ep_mjd <= t_trig + other_band_days))
            if len(later):
                keep.append(int(later[0]))
    b = render_scene(config, scene, epochs=keep)  # the trigger re-renders identically (per-visit seeding)
    det_snr_each = [float(detection_map(b["difference"][m], b["difference_variance"][m], float(b["seeing"][m]),
                                        pixel_scale, psf, os_)[jj, ii]) for m in range(len(keep))]
    meta.update(passes=True, trigger_mjd=t_trig, trigger_band=band_trig, trigger_snr=det_snr,
                trigger_rest_phase=(t_trig - t0) / (1.0 + z), max_snr_elsewhere=elsewhere,
                trigger_x=float(xs[ii]), trigger_y=float(ys[jj]),
                alert_bands="".join(bb for bb in "ugrizy" if bb in set(b["filter"])))
    m = len(keep)
    sn_flux = np.full((m, MAX_IMAGES), np.nan, np.float32)
    sn_flux[:, : b["sn_flux"].shape[1]] = b["sn_flux"][:, :MAX_IMAGES]
    out = {key: b[key] for key in PEAK_STAMP_KEYS}
    out.update({
        "filter": b["filter"], "mjd": b["mjd"], "rest_phase": (b["mjd"] - t0) / (1.0 + z),
        "days_after_trigger": b["mjd"] - t_trig, "is_trigger": np.arange(m) == 0,
        "seeing": b["seeing"], "zp": b["zp"], "sky_bg_e": b["sky_bg_e"],
        "template_fwhm": b["template_fwhm"], "template_sigma": b["template_sigma"],
        "det_snr": np.array(det_snr_each), "det_x": np.full(m, xs[ii]), "det_y": np.full(m, ys[jj]),
        "sn_flux": sn_flux, "brightest_slot": np.full(m, j, int),
        "brightest_x": np.full(m, scene.sn_x[j]), "brightest_y": np.full(m, scene.sn_y[j]),
    })
    return meta, out


def scene_metadata(config: dict, scene: Scene) -> dict:
    galaxies = {"host": scene.host} | ({"lens_galaxy": scene.lens_galaxy} if scene.lens_galaxy else {})
    return {
        **scene.meta,
        "pixel_scale": survey_constants(config)["pixel_scale"],
        "stamp_pixels": config["imaging"]["stamp_pixels"],
        "orientation": "north up (rows), east left (columns); display with origin='lower'",
        "units": "nJy per pixel, sky-subtracted",
        "psf": psf_settings(config["imaging"]) | {"fwhm": "per-visit seeing"},
        "template": {"coadd": float(config["imaging"].get("template_coadd", 20)),
                     "noise": "one realization per band; variance = median single-visit background variance / coadd",
                     "psf": "fixed per band, FWHM = template_fwhm (quantile "
                            f"{float(config['imaging'].get('template_seeing_quantile', 0.2))} of the band's seeing)"},
        "difference": {"definition": "science - convolve2d(template, kernel, 'same'); kernel fitted per visit to map "
                                     "the template PSF onto the visit's PSF (pixel basis, ridge-regularised)",
                       "edge_pixels": int(config["imaging"].get("kernel_half_pixels", 7)),
                       "edge_note": "pixels within edge_pixels of the stamp border miss template flux from outside it",
                       "variance": "science variance + template_sigma^2 sum(kernel^2); template noise is correlated"},
        "galaxies": {
            name: {"x0": g.x0, "y0": g.y0, "q": g.q, "phi": g.phi, "n": g.n, "re_arcsec": g.re, "flux_nJy": g.flux, **g.meta}
            for name, g in galaxies.items()
        },
    }


def object_groups(lcs: pd.DataFrame) -> list[list[int]]:
    """Row groups to render: one per lens system (all its images), or one per unlensed object."""
    if "lensed_system_id" in lcs.columns:
        ids = lcs["lensed_system_id"].to_numpy()
        return [list(np.flatnonzero(ids == s)) for s in pd.unique(ids)]
    return [[i] for i in range(len(lcs))]


def render_and_save(config: dict, lcs: pd.DataFrame, rows: list[int], out_dir: Path) -> Path | None:
    """Render one object/system and write ``<out_dir>/<key>.npz``; None if it has no epochs."""
    observed = [lcs["lightcurve"].iloc[r] for r in rows
                if lcs["lightcurve"].iloc[r] is not None and len(lcs["lightcurve"].iloc[r]) > 0]
    if not observed:
        return None
    # An image can have no epochs while another image of its system does (e.g. a late image after the survey).
    if "seeing" not in observed[0].columns:
        raise ValueError("Light curves lack per-visit conditions; re-run the simulation (run_sim.py) to save them.")
    scene = build_scene(config, lcs, rows)
    if scene.epochs.empty:
        return None
    arrays = render_scene(config, scene)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{scene.key}.npz"
    np.savez_compressed(path, **arrays, meta=json.dumps(scene_metadata(config, scene)))
    return path


def load_stamps(path: str | Path) -> tuple[dict, dict]:
    """Read a stamp file written by ``render_and_save``: (arrays, metadata)."""
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files if k != "meta"}
        meta = json.loads(str(f["meta"]))
    return arrays, meta


def results_dir(config: dict) -> Path:
    d = Path(config["output"]["results_dir"])
    return d if d.is_absolute() else REPO_ROOT / d


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["cosmos-pack"]:
        from jolteon_lightcurvelynx.config import load_config

        build_cosmos_pack(load_config(REPO_ROOT / "config" / "base.toml")["imaging"]["profile"]["real"], workers=16)
