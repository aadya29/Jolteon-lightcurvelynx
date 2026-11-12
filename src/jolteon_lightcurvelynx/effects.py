"""Dust effects: host-galaxy dust with a per-object R_V, and Milky Way dust from the SFD map."""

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
