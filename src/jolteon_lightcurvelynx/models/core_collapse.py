"""Core-collapse SN model builder (generic sncosmo TimeSeriesSource, e.g. Nugent templates).

Unlike SN Ia, there is no analytic distance-modulus-to-amplitude relation for
arbitrary sncosmo sources (X0FromDistMod's formula is specific to SALT2's own
flux normalization). AmplitudeFromRedshift instead calls sncosmo's own
`Model.set_source_peakabsmag`, which already knows each source's flux
normalization, once per sample to derive the correct `amplitude` value.
"""

import numpy as np
import sncosmo
from astropy.cosmology import FlatLambdaCDM
from lightcurvelynx.base_models import FunctionNode
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel
from lightcurvelynx.utils.extrapolate import LinearDecay

from jolteon_lightcurvelynx.effects import add_mw_dust
from jolteon_lightcurvelynx.models.base import build_sky_and_time


class AmplitudeFromRedshift(FunctionNode):
    def __init__(self, redshift, m_abs, source_name, band="bessellb", magsys="ab", H0=73.0, Omega_m=0.3, **kwargs):
        self._band = band
        self._magsys = magsys
        self._cosmo = FlatLambdaCDM(H0=H0, Om0=Omega_m)
        self._model = sncosmo.Model(source=source_name)

        super().__init__(
            func=self._amplitude_from_redshift,
            redshift=redshift,
            m_abs=m_abs,
            **kwargs,
        )

    def _amplitude_from_redshift(self, redshift, m_abs):
        scalar_input = np.isscalar(redshift) and np.isscalar(m_abs)
        z_arr = np.atleast_1d(redshift).astype(float)
        m_arr = np.atleast_1d(m_abs).astype(float)
        if m_arr.size == 1 and z_arr.size > 1:
            m_arr = np.full_like(z_arr, m_arr[0])

        amplitude = np.empty_like(z_arr)
        for i in range(z_arr.size):
            self._model.set(z=z_arr[i])
            self._model.set_source_peakabsmag(m_arr[i], self._band, self._magsys, cosmo=self._cosmo)
            amplitude[i] = self._model.get("amplitude")

        return amplitude[0] if scalar_input else amplitude


def build_model(config: dict) -> SncosmoWrapperModel:
    model_cfg = config["model"]

    redshift_sampler = NumpyRandomFunc("uniform", low=model_cfg["redshift_low"], high=model_cfg["redshift_high"])
    m_abs_func = NumpyRandomFunc("normal", loc=model_cfg["m_abs_mean"], scale=model_cfg["m_abs_std"])

    amplitude_func = AmplitudeFromRedshift(
        redshift=redshift_sampler,
        m_abs=m_abs_func,
        source_name=model_cfg["source"],
        band=model_cfg["band"],
        magsys=model_cfg["magsys"],
        H0=model_cfg["H0"],
        Omega_m=model_cfg["omega_m"],
    )

    time_extrapolation = LinearDecay(model_cfg["time_extrapolation_days"])

    model = SncosmoWrapperModel(
        model_cfg["source"],
        # ra, dec, t0 follow the configured survey (fixed pointing, or OpSim footprint + time span).
        **build_sky_and_time(config),
        amplitude=amplitude_func,
        redshift=redshift_sampler,
        node_label="source",
        time_extrapolation=time_extrapolation,
    )
    return add_mw_dust(model, config)
