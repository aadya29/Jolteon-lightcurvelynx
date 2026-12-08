"""Propagation effects: host-galaxy dust with a per-object R_V, Milky Way dust from the SFD map, and
chromatic microlensing by stars in the lens galaxy (from a precomputed library of microlensing curves)."""

import functools
from pathlib import Path

import numpy as np
from lightcurvelynx.effects.effect_model import EffectModel

# Pinned by lightcurvelynx's SFDMap (astro_utils/dustmap.py) for the same archive.
_SFD_URL = "https://github.com/kbarbary/sfddata/archive/master.tar.gz"
_SFD_SHA256 = "95e8645dcdcbd4ad48398d44307741f550bdde95e8f438b2a3be0021723a4d7e"
_SFD_FILES = ("SFD_dust_4096_ngp.fits", "SFD_dust_4096_sgp.fits")


class HostDustF99(EffectModel):
    """Rest-frame host-galaxy dust with a Fitzpatrick (1999) law and a per-object R_V.

    lightcurvelynx's ``ExtinctionEffect`` fixes R_V when it is constructed. BayeSN models
    (e.g. G26x) instead have a population distribution of R_V, so here both ``av`` and ``rv``
    are effect parameters, sampled per object like any other node parameter.

    Parameters
    ----------
    av : parameter
        Host V-band extinction A_V (mag), >= 0.
    rv : parameter
        Host total-to-selective extinction ratio R_V.
    **kwargs : dict, optional
        Passed to ``EffectModel`` (e.g. ``effect_name``).
    """

    def __init__(self, av, rv, **kwargs):
        super().__init__(rest_frame=True, **kwargs)
        self.add_effect_parameter("av", av)
        self.add_effect_parameter("rv", rv)

    def apply(self, flux_density, times=None, wavelengths=None, av=None, rv=None, **kwargs):
        """Dim a T x N rest-frame flux density (nJy) at N wavelengths (Angstroms) by host dust."""
        import extinction

        if av is None or rv is None:
            raise ValueError("HostDustF99 needs both av and rv.")
        if av == 0.0:
            return flux_density.copy()
        ext_mag = extinction.fitzpatrick99(np.asarray(wavelengths, dtype=float), float(av), float(rv), unit="aa")
        return flux_density * 10.0 ** (-0.4 * ext_mag)[np.newaxis, :]


def _sfd_map_dir(map_dir: Path) -> Path:
    """Return ``map_dir`` holding the SFD dust FITS files, downloading them there if missing.

    Done here rather than by lightcurvelynx's SFDMap, whose auto-download extracts into a
    ``sfddata-master`` subdirectory but then looks for the files in the parent, so it would
    re-download on every run.
    """
    if all((map_dir / f).exists() for f in _SFD_FILES):
        return map_dir
    import pooch

    pooch.retrieve(
        url=_SFD_URL,
        known_hash=_SFD_SHA256,
        path=map_dir.parent,
        fname="sfddata-master.tar.gz",
        processor=pooch.Untar(extract_dir="."),
    )
    (map_dir.parent / "sfddata-master.tar.gz").unlink(missing_ok=True)
    if not all((map_dir / f).exists() for f in _SFD_FILES):
        raise FileNotFoundError(f"SFD dust maps not found in {map_dir} after download.")
    return map_dir


def add_mw_dust(model, config: dict):
    """Add Milky Way extinction from the SFD map at the model's (ra, dec), per ``[mw_dust]``.

    E(B-V) comes from Schlegel, Finkbeiner & Davis (1998) via sfdmap2, which by default
    rescales it by 0.86 (Schlafly & Finkbeiner 2011). The law (``extinction`` package name,
    e.g. ``fitzpatrick99``) and R_V come from the config. The effect is applied in the observer
    frame, after redshifting. E(B-V) is recorded per object as ``<sfd_label>.ebv``.

    Returns the model unchanged if ``[mw_dust] enabled`` is false or the table is absent.
    """
    mw_cfg = config.get("mw_dust", {})
    if not mw_cfg.get("enabled", False):
        return model

    from jolteon_lightcurvelynx.config import REPO_ROOT
    from lightcurvelynx.astro_utils.dustmap import SFDMap
    from lightcurvelynx.effects.extinction import ExtinctionEffect

    map_dir = Path(mw_cfg["map_dir"])
    if not map_dir.is_absolute():
        map_dir = REPO_ROOT / map_dir
    sfd = SFDMap(data_dir=_sfd_map_dir(map_dir), ra=model.ra, dec=model.dec, node_label="mw_dust")
    model.add_effect(
        ExtinctionEffect(
            mw_cfg.get("law", "fitzpatrick99"),
            ebv=sfd.ebv,
            r_v=mw_cfg.get("r_v", 3.1),
            frame="observer",
            backend="extinction",
            ebv_param_name="mw_ebv",
        )
    )
    return model


# --------------------------------------------------------------------------------------------
# Microlensing by stars in the lens galaxy
# --------------------------------------------------------------------------------------------
# Library: simulations/scripts/make_microlensing_library.py (GPU, jacob-hjortlund/microlensing; AGPL, kept as a
# separate tool). For each cell of a (kappa, gamma, kappa_star/kappa) grid it holds microlensing
# tracks mu(r) / <mu>_map at random source positions of one magnification map, versus the half-light
# radius r of a Gaussian source in units of theta_* (the Einstein radius of a 1 M_sun microlens; the
# mass function is fixed inside the maps). Here, per SN image:
#   cell   nearest grid cell to the image's (kappa, gamma, kappa_star/kappa), same image type
#   track  one random track (source position) of that cell
#   r      v_phot * (rest phase + t_rise) * (lambda_rest / lambda_ref)^radius_power / theta_*,src
# and the image's macro-magnified SED (caustics) is multiplied by mu(r(t, lambda)).


class MicrolensingLibrary:
    """Precomputed microlensing tracks: ``curves[cell, track, radius]`` = mu / <mu>_map.

    Parameters
    ----------
    path : str or Path
        ``.npz`` written by ``simulations/scripts/make_microlensing_library.py --combine``.
    """

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as lib:
            self.kappa = lib["kappa"]  # (C,) per cell
            self.gamma = lib["gamma"]
            self.stellar_fraction = lib["stellar_fraction"]
            self.radii = lib["radii"]  # (R,) half-light radius / theta_*(1 M_sun), increasing
            self.curves = lib["curves"]  # (C, K, R) float32
            self.meta = {k[5:]: lib[k].item() for k in lib.files if k.startswith("meta_")}
        self.path = Path(path)
        self.num_tracks = self.curves.shape[1]
        self._log_radii = np.log(self.radii)
        self._type = image_type(self.kappa, self.gamma)

    def cell_for(self, kappa, gamma, kappa_star):
        """Nearest cell (in kappa, gamma, kappa_star/kappa) of the same image type; -1 if none
        (maxima, kappa_star = 0, or an image type the library has no cells for)."""
        kappa, gamma, kappa_star = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (kappa, gamma, kappa_star))
        frac = np.divide(kappa_star, kappa, out=np.zeros_like(kappa), where=kappa > 0)
        kind = image_type(kappa, gamma)
        # The library's axes: kappa, kappa - gamma, kappa_star / kappa.
        d2 = ((kappa[:, None] - self.kappa) ** 2
              + ((kappa - gamma)[:, None] - (self.kappa - self.gamma)) ** 2
              + (frac[:, None] - self.stellar_fraction) ** 2)
        d2[kind[:, None] != self._type[None, :]] = np.inf
        cell = np.argmin(d2, axis=1)
        cell[~np.isfinite(d2[np.arange(len(cell)), cell]) | (kappa_star <= 0) | (kind == 2)] = -1
        return cell

    def mu(self, cell, track, radius):
        """mu / <mu>_map at half-light radii ``radius`` (theta_* units, any shape) on one track.
        Radii below the library's smallest use its first value (the source is point-like there);
        above its largest, the last value."""
        if cell < 0:
            return np.ones_like(radius, dtype=float)
        log_r = np.log(np.clip(radius, self.radii[0], self.radii[-1]))
        return np.interp(log_r, self._log_radii, self.curves[cell, track].astype(float))


def image_type(kappa, gamma):
    """0 = minimum, 1 = saddle, 2 = maximum, from the sign of det A = (1-kappa)^2 - gamma^2."""
    kappa, gamma = np.asarray(kappa, dtype=float), np.asarray(gamma, dtype=float)
    det = (1.0 - kappa) ** 2 - gamma**2
    return np.where(det < 0, 1, np.where(kappa < 1.0, 0, 2))


def microlensing_inputs(image_x, image_y, all_image_x, all_image_y, convergences, shear_1, shear_2,
                        z_l, z_s, m_star, light_q, light_phi, light_n, light_re, *, H0, omega_m,
                        library, v_phot_kms):
    """Per image: kappa, gamma, kappa_star (lens_population.image_lensing_quantities), the library
    cell, and the photosphere's expansion rate in units of theta_*,src (1 M_sun) per rest-frame day."""
    from jolteon_lightcurvelynx.lens_population import image_lensing_quantities, theta_star_src_km

    kappa, gamma, kappa_star = image_lensing_quantities(
        image_x, image_y, all_image_x, all_image_y, convergences, shear_1, shear_2,
        z_l, z_s, m_star, light_q, light_phi, light_n, light_re, H0, omega_m,
    )
    cell = library.cell_for(kappa, gamma, kappa_star)
    rate = v_phot_kms * 86400.0 / theta_star_src_km(z_l, z_s, H0, omega_m)
    if np.ndim(image_x) == 0:
        return kappa, gamma, kappa_star, int(cell[0]), float(np.atleast_1d(rate)[0])
    return kappa, gamma, kappa_star, cell, np.broadcast_to(rate, np.shape(kappa)).astype(float)


class ChromaticMicrolensing(EffectModel):
    """Chromatic microlensing of one lensed SN image, read from a ``MicrolensingLibrary``.

    Added as an observer-frame effect on ``ResolvedStrongLensModel``, so its parameters are sampled per
    image and it sees the image's own ``t0`` (peak, delay included) and ``redshift``; it converts to
    rest-frame phase and wavelength itself. The photosphere is a Gaussian with half-light radius

        r(t, lambda) = ml_rate * max(phase + t_rise, 0) * (lambda_rest / lambda_ref) ** radius_power

    in theta_*,src units (``ml_rate``: v_phot per rest day over theta_*,src), and the flux is
    multiplied by mu(r) / <mu>_map of track ``ml_track`` in cell ``ml_cell`` (-1: no microlensing).

    Parameters
    ----------
    library : MicrolensingLibrary
    ml_cell, ml_track, ml_rate : parameter
    t_rise : float
        Rest-frame days from explosion to ``t0`` (r = 0 at explosion).
    lambda_ref, radius_power : float
        Chromatic photosphere: radius scales as (lambda_rest / lambda_ref) ** radius_power.
    """

    def __init__(self, library, ml_cell, ml_track, ml_rate, *, t_rise=18.0, lambda_ref=5000.0,
                 radius_power=0.0, **kwargs):
        super().__init__(rest_frame=False, **kwargs)
        self.library = library
        self.t_rise = float(t_rise)
        self.lambda_ref = float(lambda_ref)
        self.radius_power = float(radius_power)
        self.add_effect_parameter("ml_cell", ml_cell)
        self.add_effect_parameter("ml_track", ml_track)
        self.add_effect_parameter("ml_rate", ml_rate)

    def radius(self, phase, rest_wavelengths, ml_rate):
        """T x N half-light radii (theta_*,src) at rest-frame phases and wavelengths."""
        age = np.maximum(np.asarray(phase, dtype=float) + self.t_rise, 0.0)
        scale = (np.asarray(rest_wavelengths, dtype=float) / self.lambda_ref) ** self.radius_power
        return ml_rate * age[:, None] * scale[None, :]

    def apply(self, flux_density, times=None, wavelengths=None, ml_cell=None, ml_track=None, ml_rate=None,
              t0=None, redshift=None, **kwargs):
        """Multiply a T x N observer-frame flux density by mu(phase, lambda) of this image."""
        if ml_cell is None or ml_track is None or ml_rate is None or t0 is None or redshift is None:
            raise ValueError("ChromaticMicrolensing needs ml_cell, ml_track, ml_rate, t0 and redshift.")
        if int(ml_cell) < 0:
            return flux_density
        phase = (np.asarray(times, dtype=float) - t0) / (1.0 + redshift)
        r = self.radius(phase, np.asarray(wavelengths, dtype=float) / (1.0 + redshift), ml_rate)
        return flux_density * self.library.mu(int(ml_cell), int(ml_track), r)


def add_microlensing(model, config: dict, system, rows, label: str = "microlensing"):
    """Add ``ChromaticMicrolensing`` to a ``ResolvedStrongLensModel`` built from the SLSim table, per
    ``[microlensing]``. Add it LAST (it links to per-image values; see ResolvedStrongLensModel).

    Per image it records ``<label>.kappa``, ``gamma``, ``kappa_star``, ``cell`` and ``rate``, and the
    wrapper records ``ml_track``. Returns the model unchanged if ``[microlensing] enabled`` is false.
    """
    ml_cfg = config.get("microlensing", {})
    if not ml_cfg.get("enabled", False):
        return model

    from jolteon_lightcurvelynx.config import REPO_ROOT
    from lightcurvelynx.base_models import FunctionNode
    from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc

    path = Path(ml_cfg["library"])
    library = MicrolensingLibrary(path if path.is_absolute() else REPO_ROOT / path)
    # Constants are bound here: FunctionNode would broadcast them to per-sample arrays.
    inputs = FunctionNode(
        functools.partial(microlensing_inputs, H0=float(config["model"]["H0"]),
                          omega_m=float(config["model"]["omega_m"]), library=library,
                          v_phot_kms=float(ml_cfg.get("v_phot_kms", 1.0e4))),
        outputs=["kappa", "gamma", "kappa_star", "cell", "rate"],
        image_x=model.image_x, image_y=model.image_y,
        all_image_x=system.image_x, all_image_y=system.image_y,
        convergences=system.convergences, shear_1=system.shear_1, shear_2=system.shear_2,
        z_l=rows.z_l, z_s=rows.z_s, m_star=rows.lens_M_star,
        light_q=rows.light_q, light_phi=rows.light_phi, light_n=rows.lens_n, light_re=rows.light_re,
        node_label=label,
    )
    model.add_effect(
        ChromaticMicrolensing(
            library,
            ml_cell=inputs.cell,
            ml_track=NumpyRandomFunc("integers", low=0, high=library.num_tracks),
            ml_rate=inputs.rate,
            t_rise=ml_cfg.get("t_rise", 18.0),
            lambda_ref=ml_cfg.get("lambda_ref", 5000.0),
            radius_power=ml_cfg.get("radius_power", 0.0),
        )
    )
    return model
