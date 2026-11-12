"""Image simulation: postage stamps of each simulated transient at every visit it was observed.

For each object (or lens system) and each visit, the stamp is

    science = PSF * (host galaxy [lensed] + lens galaxy) + PSF * (SN image fluxes) + noise

- **Same physics as the light curves.** SN fluxes are the light curve's noise-free
  ``flux_perfect`` (so magnification, delays, host and Milky Way dust match exactly), placed at
  the image positions saved by the simulation. Lensed host light is ray-traced through a caustics
  lens rebuilt from the saved lens parameters, which reproduces the saved image positions,
  magnifications and delays.
- **Same observing conditions.** Each visit's seeing (Gaussian PSF with FWHM = ``seeing``), zero
  point (nJy per electron), sky (electrons per pixel), exposure time and exposure count come from
  the epoch columns saved by ``run_simulation`` (``OBSTABLE_SAVE_COLS``). Pixel noise uses the
  same terms as lightcurvelynx's ``poisson_bandflux_std``: source + sky + read noise + dark
  current, Gaussian-approximated. An isolated SN therefore has the light curve's S/N.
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


def point_sources(n: int, pixel_scale: float, xs, ys, fluxes, fwhm: float) -> np.ndarray:
    """Gaussian-PSF point sources integrated exactly over each pixel (nJy per pixel)."""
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


def convolve_and_bin(fine: np.ndarray, fwhm: float, pixel_scale: float, oversample: int) -> np.ndarray:
    """Convolve a fine-grid flux image with a Gaussian PSF and sum it into survey pixels."""
    sigma_fine = fwhm * FWHM_TO_SIGMA / (pixel_scale / oversample)
    blurred = scipy.ndimage.gaussian_filter(fine, sigma_fine, mode="constant", truncate=5.0)
    n = fine.shape[0] // oversample
    return blurred.reshape(n, oversample, n, oversample).sum(axis=(1, 3))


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
    """Draw an (x, y) offset (arcsec) from the centre of an exponential-disk galaxy, following its
    light: radius from the disk's surface density, then stretched/rotated like a caustics Sersic
    with axis ratio q and position angle phi."""
    b = scipy.special.gammaincinv(2.0 * n_effective, 0.5)  # 1.678 for n = 1
    r = rng.gamma(2.0, re / b)  # exponential disk: P(r) ∝ r exp(-r / h), h = Re / b
    theta = rng.uniform(0.0, 2.0 * np.pi)
    xp, yp = r * np.cos(theta) / np.sqrt(q), r * np.sin(theta) * np.sqrt(q)  # q x'^2 + y'^2 / q = r^2
    return xp * np.cos(phi) - yp * np.sin(phi), xp * np.sin(phi) + yp * np.cos(phi)


@dataclass
class Galaxy:
    """A Sersic galaxy and its observed flux per band (nJy, after Milky Way dust)."""

    x0: float
    y0: float
    q: float
    phi: float
    n: float
    re: float  # arcsec, major axis
    flux: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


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

    Sizes, Sersic indices, shapes and g r i z y magnitudes are the row's (caustics conventions, see
    lens_population.py). The SLSim table has no u band; u falls back to the g magnitude.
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
    from_slsim = slsim_galaxies(p0, bands, transmission)
    if from_slsim is not None:
        host, slsim_lens_galaxy = from_slsim
    else:
        host = draw_galaxy(rng, img_cfg["host"], z_s, cosmo, bands)
        host.flux = {b: f * transmission[b] for b, f in host.flux.items()}
    dx, dy = offset_in_galaxy(rng, re=host.re, q=host.q, phi=host.phi)
    xf, yf = pixel_centres(n, pixel_scale, os_)
    fine_area = (pixel_scale / os_) ** 2

    if lensed:
        # SN at the saved source position; host centre offset from it in the source plane.
        host.x0, host.y0 = float(p0["lensed.source_x"]) - dx, float(p0["lensed.source_y"]) - dy
        lens = rebuild_lens(config, p0)
        import caustics

        bx, by = lens.raytrace(_arr(xf), _arr(yf))
        bx, by = caustics.backend.to_numpy(bx), caustics.backend.to_numpy(by)
        host_unit = sersic_unit_flux(bx, by, x0=host.x0, y0=host.y0, q=host.q, phi=host.phi, n=host.n, re=host.re) * fine_area
        if from_slsim is not None:
            lens_galaxy = slsim_lens_galaxy  # the row's own light profile (SLSim relates it to the mass)
        else:
            # Placeholder lens light traces the SIE mass (same centre, axis ratio and angle).
            lens_galaxy = draw_galaxy(
                rng, img_cfg["lens_galaxy"], float(p0["lens_system.lens_z_l"]), cosmo, bands,
                q=float(p0["lens_system.sie_q"]), phi=float(p0["lens_system.sie_phi"]),
            )
            lens_galaxy.flux = {b: f * transmission[b] for b, f in lens_galaxy.flux.items()}
        lens_unit = sersic_unit_flux(xf, yf, x0=0.0, y0=0.0, q=lens_galaxy.q, phi=lens_galaxy.phi, n=lens_galaxy.n,
                                     re=lens_galaxy.re) * fine_area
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
        host_unit = sersic_unit_flux(xf, yf, x0=host.x0, y0=host.y0, q=host.q, phi=host.phi, n=host.n, re=host.re) * fine_area
        lens_unit, lens_galaxy = None, None
        sn_x, sn_y = np.array([0.0]), np.array([0.0])
        meta = {"object_id": int(lcs["id"].iloc[rows[0]]), "z": z_s}

    meta.update({"mw_ebv": float(p0.get("mw_dust.ebv", np.nan)), "sn_offset_from_host": [float(dx), float(dy)]})
    return Scene(key, sn_x, sn_y, epochs, host_unit, lens_unit, host, lens_galaxy, meta)


def render_scene(config: dict, scene: Scene) -> dict:
    """Render every visit of a scene. Returns arrays (E, n, n) in nJy/pixel plus per-visit info."""
    img_cfg = config["imaging"]
    n, os_ = img_cfg["stamp_pixels"], img_cfg["oversample"]
    const = survey_constants(config)
    pixel_scale = const["pixel_scale"]
    rng = np.random.default_rng([int(img_cfg["seed"]), int(scene.key.split("_")[1]), 1])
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

    out = {k: [] for k in ("science", "variance", "scene_model", "sn_model", "template")}
    for _, ep in scene.epochs.iterrows():
        band, fwhm = ep["filter"], float(ep["seeing"])
        galaxy_fine = scene.host_unit * scene.host.flux[band]
        if scene.lens_unit is not None:
            galaxy_fine = galaxy_fine + scene.lens_unit * scene.lens_galaxy.flux[band]
        scene_model = convolve_and_bin(galaxy_fine, fwhm, pixel_scale, os_)
        sn_model = point_sources(n, pixel_scale, scene.sn_x, scene.sn_y, ep[flux_cols].to_numpy(float), fwhm)
        model = scene_model + sn_model

        zp = float(ep["zp"])
        nexp = float(ep["nexposure"]) if pd.notna(ep.get("nexposure")) else const["nexposure"]
        var_e = (np.clip(model, 0.0, None) / zp + float(ep["sky_bg_e"]) + const["read_noise"] ** 2 * nexp
                 + const["dark_current"] * float(ep["exptime"]))
        variance = var_e * zp**2
        out["science"].append(model + rng.normal(0.0, np.sqrt(variance)))
        out["variance"].append(variance)
        out["scene_model"].append(scene_model)
        out["sn_model"].append(sn_model)
        out["template"].append(scene_model + template_noise[band])

    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}
    arrays["sn_flux"] = scene.epochs[flux_cols].to_numpy(np.float32)
    for col in ("mjd", "seeing", "zp", "sky_bg_e"):
        arrays[col] = scene.epochs[col].to_numpy(float)
    arrays["filter"] = scene.epochs["filter"].to_numpy(str)
    arrays["template_sigma"] = np.array([template_sigma[b] for b in arrays["filter"]])
    arrays["sn_x"], arrays["sn_y"] = scene.sn_x, scene.sn_y
    return arrays


def scene_metadata(config: dict, scene: Scene) -> dict:
    galaxies = {"host": scene.host} | ({"lens_galaxy": scene.lens_galaxy} if scene.lens_galaxy else {})
    return {
        **scene.meta,
        "pixel_scale": survey_constants(config)["pixel_scale"],
        "stamp_pixels": config["imaging"]["stamp_pixels"],
        "orientation": "north up (rows), east left (columns); display with origin='lower'",
        "units": "nJy per pixel, sky-subtracted",
        "template": {"coadd": float(config["imaging"].get("template_coadd", 20)),
                     "noise": "one realization per band; variance = median single-visit background variance / coadd; "
                              "galaxies-only model with each epoch's PSF (ideal PSF matching)"},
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
    if all(lcs["lightcurve"].iloc[r] is None or len(lcs["lightcurve"].iloc[r]) == 0 for r in rows):
        return None
    if "seeing" not in lcs["lightcurve"].iloc[rows[0]].columns:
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
