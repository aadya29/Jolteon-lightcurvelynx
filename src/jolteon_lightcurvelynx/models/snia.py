"""SN Ia model builder using ZTF SN Ia DR2 population parameters.

Priors follow Ginolin et al. 2024 (arXiv:2405.20965, arXiv:2406.02072): a
bimodal stretch (x1) distribution, a color (c) distribution modeled as a
Gaussian core convolved with a one-sided exponential dust tail, and the
Tripp-relation standardization (alpha, beta, M_B) via lightcurvelynx's
snia_utils. See config/snia.toml for the parameter values and citations.
"""

import scipy.stats
from lightcurvelynx.astro_utils.snia_utils import DistModFromRedshift, X0FromDistMod
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.math_nodes.random_choice import RandomChoiceNode
from lightcurvelynx.math_nodes.scipy_random import NumericalInversePolynomialFunc
from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel
from lightcurvelynx.utils.extrapolate import LinearDecay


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


def build_model(config: dict) -> SncosmoWrapperModel:
    model_cfg = config["model"]
    survey_cfg = config["survey"]

    redshift_sampler = NumpyRandomFunc("uniform", low=model_cfg["redshift_low"], high=model_cfg["redshift_high"])
    distmod_func = DistModFromRedshift(redshift_sampler, H0=model_cfg["H0"], Omega_m=model_cfg["omega_m"])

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

    start_mjd = survey_cfg["start_mjd"]
    t0_func = NumpyRandomFunc("uniform", low=start_mjd, high=start_mjd + survey_cfg["num_days"])
    time_extrapolation = LinearDecay(model_cfg["time_extrapolation_days"])

    return SncosmoWrapperModel(
        model_cfg["source"],
        t0=t0_func,
        x0=x0_func,
        x1=x1_func,
        c=c_func,
        ra=survey_cfg["ra"],
        dec=survey_cfg["dec"],
        redshift=redshift_sampler,
        node_label="source",
        time_extrapolation=time_extrapolation,
    )
