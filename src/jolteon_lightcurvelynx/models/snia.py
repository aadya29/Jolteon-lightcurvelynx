"""SN Ia model builder using ZTF SN Ia DR2 population parameters.

Priors follow Ginolin et al. 2024 (arXiv:2405.20965, arXiv:2406.02072): a
bimodal stretch (x1) distribution, a color (c) distribution modeled as a
Gaussian core convolved with a one-sided exponential dust tail, and the
Tripp-relation standardization (alpha, beta, M_B) via lightcurvelynx's
snia_utils. See config/snia.toml for the parameter values and citations.

With ``source = "bayesn"`` the SED is instead a BayeSN model (``bayesn_model`` = path to its
YAML, e.g. G26x) with BayeSN's own population; see ``config/snia_bayesn.toml``.
"""

from pathlib import Path

import numpy as np
import scipy.stats
from lightcurvelynx.astro_utils.snia_utils import DistModFromRedshift, X0FromDistMod
from lightcurvelynx.base_models import FunctionNode
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.math_nodes.random_choice import RandomChoiceNode
from lightcurvelynx.math_nodes.scipy_random import NumericalInversePolynomialFunc
from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel
from lightcurvelynx.utils.extrapolate import ConstantPadding, LinearDecay

from jolteon_lightcurvelynx.bayesncosmo import BAYESNSource
from jolteon_lightcurvelynx.config import REPO_ROOT
from jolteon_lightcurvelynx.effects import HostDustF99, add_mw_dust
from jolteon_lightcurvelynx.models.base import build_sky_and_time


def _build_x1_sampler(model_cfg: dict) -> RandomChoiceNode:
    low = NumpyRandomFunc("normal", loc=model_cfg["x1_low_mean"], scale=model_cfg["x1_low_std"])
    high = NumpyRandomFunc("normal", loc=model_cfg["x1_high_mean"], scale=model_cfg["x1_high_std"])
    low_weight = model_cfg["x1_low_weight"]
    return RandomChoiceNode(values=[low, high], weights=[low_weight, 1.0 - low_weight])


def _build_c_sampler(model_cfg: dict) -> NumericalInversePolynomialFunc:
    sigma_c = model_cfg["c_sigma"]
    tau = model_cfg["c_tau"]
    # scipy's exponnorm(K, loc, scale) is a Normal(loc, scale) convolved with an
    # Exponential of mean K*scale, so K = tau / sigma_c to match the paper's tau.
    k = tau / sigma_c
    dist = scipy.stats.exponnorm(k, loc=model_cfg["c_mean"], scale=sigma_c)
    return NumericalInversePolynomialFunc(dist=dist, domain=(-0.5, 0.5))


def _amplitude_from_distmod(distmod, delta_m):
    """BayeSN amplitude, 10**(-0.4 * (mu + delta_M)); the source already includes M0."""
    return 10.0 ** (-0.4 * (np.asarray(distmod) + np.asarray(delta_m)))


def _build_bayesn_model(config: dict, redshift_sampler, distmod_func, sky: dict) -> SncosmoWrapperModel:
    """SN Ia from a BayeSN model (e.g. G26x) through the sncosmo ``BAYESNSource``.

    Population (per object), with the globals read from the model YAML unless overridden in
    ``[model]``: theta ~ N(0, 1); delta_M ~ N(0, SIGMA0); host A_V ~ Exponential(TAUA); host
    R_V ~ N(MUR, SIGMAR) truncated to [rv_min, rv_max] (or fixed at RV for global-R_V models).
    The residual scatter (epsilon) is not sampled.
    """
    model_cfg = config["model"]
    model_path = Path(model_cfg["bayesn_model"])
    if not model_path.is_absolute():
        model_path = REPO_ROOT / model_path
    source = BAYESNSource(str(model_path), use_epsilon=False, name=model_path.parent.name)
    g = source.global_params | {k: model_cfg[k] for k in ("SIGMA0", "TAUA", "MUR", "SIGMAR", "RV") if k in model_cfg}

    if "MUR" in g:
        rv_min, rv_max = model_cfg["rv_min"], model_cfg["rv_max"]
        rv_dist = scipy.stats.truncnorm(
            (rv_min - g["MUR"]) / g["SIGMAR"], (rv_max - g["MUR"]) / g["SIGMAR"], loc=g["MUR"], scale=g["SIGMAR"]
        )
        rv = NumericalInversePolynomialFunc(dist=rv_dist, domain=(rv_min, rv_max))
    else:
        rv = g["RV"]

    model = SncosmoWrapperModel(
        source,
        **sky,
        amplitude=FunctionNode(
            _amplitude_from_distmod,
            distmod=distmod_func,
            delta_m=NumpyRandomFunc("normal", loc=0.0, scale=g["SIGMA0"]),
        ),
        theta=NumpyRandomFunc("normal", loc=0.0, scale=1.0),
        redshift=redshift_sampler,
        node_label="source",
        time_extrapolation=LinearDecay(model_cfg["time_extrapolation_days"]),
        # BayeSN drops any band not fully inside the model's rest-frame coverage at the object's
        # redshift (bayesn_td/model.py). Out-of-range wavelengths evaluate to NaN, so a band
        # integral touching them is NaN, and run_simulation drops those epochs.
        wave_extrapolation=ConstantPadding(np.nan) if model_cfg.get("out_of_range", "drop") == "drop" else None,
    )
    model.add_effect(HostDustF99(av=NumpyRandomFunc("exponential", scale=g["TAUA"]), rv=rv))
    return add_mw_dust(model, config)


def volumetric_rate_weights(z, model_cfg: dict):
    """Relative number of SNe Ia per unit redshift exploding in the survey time span:
    R(z) dV_c/dz / (1 + z), with R(z) ∝ (1 + z)^rate_power_low up to z = rate_z_break and
    ∝ (1 + z)^rate_power_high beyond (continuous; defaults 1.5 and -0.5, as in PLAsTiCC, from
    Dilday et al. 2010 and Hounsell et al. 2018)."""
    from astropy.cosmology import FlatLambdaCDM

    zb = float(model_cfg.get("rate_z_break", 1.0))
    p_lo, p_hi = float(model_cfg.get("rate_power_low", 1.5)), float(model_cfg.get("rate_power_high", -0.5))
    rate = np.where(z <= zb, (1 + z) ** p_lo, (1 + zb) ** p_lo * ((1 + z) / (1 + zb)) ** p_hi)
    cosmo = FlatLambdaCDM(H0=model_cfg["H0"], Om0=model_cfg["omega_m"])
    return rate * cosmo.differential_comoving_volume(z).value / (1 + z)


def volumetric_redshift_sampler(model_cfg: dict):
    """Redshifts from ``volumetric_rate_weights`` on [redshift_low, redshift_high]: a 20,000-point grid
    (spacing < 1e-4), effectively continuous for light curves and distances."""
    from lightcurvelynx.math_nodes.given_sampler import GivenValueSampler

    z = np.linspace(model_cfg["redshift_low"], model_cfg["redshift_high"], 20000)
    return GivenValueSampler(z, weights=volumetric_rate_weights(z, model_cfg))


def build_model(config: dict, redshift=None) -> SncosmoWrapperModel:
    """SN Ia source. ``redshift`` overrides the uniform [redshift_low, redshift_high] prior (e.g. the
    source redshift of a lens system drawn from the SLSim population)."""
    model_cfg = config["model"]

    if redshift is not None:
        redshift_sampler = redshift
    elif model_cfg.get("redshift_dist", "uniform") == "volumetric":
        redshift_sampler = volumetric_redshift_sampler(model_cfg)
    else:
        redshift_sampler = NumpyRandomFunc("uniform", low=model_cfg["redshift_low"], high=model_cfg["redshift_high"])
    distmod_func = DistModFromRedshift(redshift_sampler, H0=model_cfg["H0"], Omega_m=model_cfg["omega_m"])
    # ra, dec, t0 follow the configured survey (fixed pointing, or OpSim footprint + time span).
    sky = build_sky_and_time(config)

    if model_cfg["source"] == "bayesn":
        return _build_bayesn_model(config, redshift_sampler, distmod_func, sky)

    x1_func = _build_x1_sampler(model_cfg)
    c_func = _build_c_sampler(model_cfg)
    m_abs_func = NumpyRandomFunc("normal", loc=model_cfg["m_abs_mean"], scale=model_cfg["m_abs_std"])

    x0_func = X0FromDistMod(
        distmod=distmod_func,
        x1=x1_func,
        c=c_func,
        alpha=model_cfg["alpha"],
        beta=model_cfg["beta"],
        m_abs=m_abs_func,
    )

    time_extrapolation = LinearDecay(model_cfg["time_extrapolation_days"])

    model = SncosmoWrapperModel(
        model_cfg["source"],
        **sky,
        x0=x0_func,
        x1=x1_func,
        c=c_func,
        redshift=redshift_sampler,
        node_label="source",
        time_extrapolation=time_extrapolation,
    )
    return add_mw_dust(model, config)
