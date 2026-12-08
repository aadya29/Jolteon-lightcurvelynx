"""Strongly lensed transient builders: an SIE + external shear lens in front of a source model.

The chain is

    lens priors -> CausticsStrongLensSystem -> ResolvedStrongLensModel(source) -> simulate_lightcurves

``CausticsStrongLensSystem`` (caustics) builds the lens mesh for each system, draws a source
position inside the caustics, raytraces it, and returns per-image offsets, magnifications and
time delays. ``ResolvedStrongLensModel`` turns each system into one row (light curve) per
image, each evaluated at ``t - time_delay`` and scaled by its magnification. The source model is
the unlensed builder for the class (e.g. ``snia.build_model``), so lensed and unlensed runs share
one source population.

Lens priors and mesh settings come from the ``[lens]`` table of the class config (see
``config/lensed_snia.toml``).
"""

import numpy as np
from lightcurvelynx.base_models import FunctionNode
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.caustics_lens_system import CausticsStrongLensSystem
from lightcurvelynx.models.strong_lens_model import ResolvedStrongLensModel

from jolteon_lightcurvelynx.models import core_collapse, snia

# Node labels; output parameter columns are "<label>.<param>".
SYSTEM_LABEL = "lens_system"
LENSED_LABEL = "lensed"

# Per-image columns to copy into the top level of the output, for grouping images by system.
PARAM_COLS = [f"{LENSED_LABEL}.system_id", f"{LENSED_LABEL}.image_id"]


def _lens_redshift(z_s, fraction):
    """Lens redshift as a fraction of the source redshift, so that z_l < z_s."""
    return np.asarray(fraction) * np.asarray(z_s)


def _scaled(value, factor):
    """``factor * value``; used to tie the mesh fov to the sampled Einstein radius."""
    return factor * np.asarray(value)


def build_lens(config: dict):
    """Build the caustics lens: SinglePlane([SIE, ExternalShear]) in the config's cosmology.

    Only the cosmology and the fixed geometry (lens centred on the origin, no SIE core) are set
    here; the sampled parameters are left unset and mapped in ``build_lens_system``.
    """
    import caustics

    model_cfg = config["model"]
    cosmo = caustics.FlatLambdaCDM(name="cosmo", h0=model_cfg["H0"] / 100.0, Om0=model_cfg["omega_m"])
    sie = caustics.SIE(cosmology=cosmo, name="sie", x0=0.0, y0=0.0, s=0.0)
    shear = caustics.ExternalShear(cosmology=cosmo, name="shear", x0=0.0, y0=0.0)
    return caustics.SinglePlane(cosmology=cosmo, lenses=[sie, shear], name="lens")


def build_lens_system(config: dict, source) -> CausticsStrongLensSystem:
    """Build the per-system lens sampler for ``source`` from the config's ``[lens]`` table."""
    lens_cfg = config["lens"]

    z_l = FunctionNode(
        _lens_redshift,
        z_s=source.redshift,
        fraction=NumpyRandomFunc(
            "uniform", low=lens_cfg["z_l_fraction_low"], high=lens_cfg["z_l_fraction_high"]
        ),
    )
    rein = NumpyRandomFunc("uniform", low=lens_cfg["rein_low"], high=lens_cfg["rein_high"])
    lens_parameters = {
        "lens.z_l": z_l,
        "sie.Rein": rein,
        "sie.q": NumpyRandomFunc("uniform", low=lens_cfg["q_low"], high=lens_cfg["q_high"]),
        "sie.phi": NumpyRandomFunc("uniform", low=lens_cfg["phi_low"], high=lens_cfg["phi_high"]),
        "shear.gamma_1": NumpyRandomFunc("normal", loc=0.0, scale=lens_cfg["shear_std"]),
        "shear.gamma_2": NumpyRandomFunc("normal", loc=0.0, scale=lens_cfg["shear_std"]),
    }

    from jolteon_lightcurvelynx.lens_population import DroppingCausticsStrongLensSystem

    system_class = DroppingCausticsStrongLensSystem if lens_cfg.get("on_failure", "drop") == "drop" else CausticsStrongLensSystem
    return system_class(
        build_lens(config),
        lens_parameters=lens_parameters,
        z_s=source.redshift,
        fov=FunctionNode(_scaled, value=rein, factor=lens_cfg["fov_per_rein"]),
        init_res=lens_cfg["init_res"],
        min_img_sep=lens_cfg["min_img_sep"],
        max_images=lens_cfg["max_images"],
        node_label=SYSTEM_LABEL,
    )


def lens_source(config: dict, source) -> ResolvedStrongLensModel:
    """Wrap ``source`` (a single physical model with ``t0`` and ``redshift``) in a strong lens."""
    system = build_lens_system(config, source)
    model = ResolvedStrongLensModel(source, **system.resolved_inputs(), node_label=LENSED_LABEL)
    model.lens_system = system  # run_simulation reads its dropped-system record
    return model


def build_lensed_snia(config: dict) -> ResolvedStrongLensModel:
    """Strongly lensed SN Ia: the snia.toml population behind an SIE + shear lens."""
    return lens_source(config, snia.build_model(config))


def build_lensed_snia_slsim(config: dict) -> ResolvedStrongLensModel:
    """Strongly lensed SN Ia with the lens system drawn from the SLSim population table.

    One table row per system (weighted by the SN Ia rate of the lensed host) sets the SN redshift,
    the SIE + shear + convergence-sheet lens and, for images, the lens and host light; caustics
    solves the lens equation for a source position drawn inside the multiple-imaging region.
    """
    return _lensed_slsim(config, snia.build_model)


def build_lensed_cc_slsim(config: dict) -> ResolvedStrongLensModel:
    """Strongly lensed core-collapse SN (``core_collapse.build_model``, e.g. the V19 population) with the
    lens system drawn from the SLSim table (``[lens.slsim] source_rate = "cc"`` reweights rows to the CC rate)."""
    return _lensed_slsim(config, core_collapse.build_model)


def _lensed_slsim(config: dict, build_source) -> ResolvedStrongLensModel:
    from jolteon_lightcurvelynx.effects import add_microlensing
    from jolteon_lightcurvelynx.lens_population import build_row_sampler, build_slsim_lens_system

    rows = build_row_sampler(config)
    source = build_source(config, redshift=rows.z_s)
    # Optional: draw the source only where the SN could be detected (mu_tot >= mu_req); each system's
    # f_mu (lens_system.f_mu) is then its weight (see DroppingCausticsStrongLensSystem).
    mu_req = None
    if config["lens"].get("mu_threshold", {}).get("enabled", False):
        mu_req = core_collapse.mu_required_node(config, source)
    system = build_slsim_lens_system(config, rows, source, node_label=SYSTEM_LABEL, mu_req=mu_req)
    model = ResolvedStrongLensModel(source, **system.resolved_inputs(), node_label=LENSED_LABEL)
    model.lens_system = system  # run_simulation reads its dropped-system record
    # Last: it links to per-image values (see ResolvedStrongLensModel's sampling notes).
    return add_microlensing(model, config, system, rows)
