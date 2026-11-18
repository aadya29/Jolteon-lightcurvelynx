"""Lens population drawn from an SLSim table (scripts/make_slsim_lens_table.py + combine_lens_tables.py).

Each simulated system is one table row, drawn with probability ``prob`` (the SN Ia rate hosted by the
lensed source, per unit area; no detectability weighting). The row supplies the source redshift, the
lens mass (SIE + external shear + line-of-sight convergence sheet) and the lens and host light; the
lens equation is solved by caustics (``CausticsStrongLensSystem``), which draws the source position
uniformly inside the multiple-imaging region.

SLSim (lenstronomy) to caustics, validated on 75 lenses (images back-trace to the saved source to
~1e-15", magnifications to 1e-5, delays to 3e-4 d; see DESIGN_NOTES.md):

    SIE           Rein = theta_E,  q = (1 - e) / (1 + e),  phi = atan2(e2, e1) / 2,  e = hypot(e1, e2)
    ExternalShear gamma_1, gamma_2 unchanged, centred at (-mass_x, -mass_y)
    MassSheet     kappa = convergence, centred at (-mass_x, -mass_y)

Light (lenstronomy SERSIC_ELLIPSE to caustics Sersic): SLSim's own e1 has the opposite sign to
lenstronomy's; lenstronomy's R_sersic is the geometric-mean radius, so caustics Re = R_sersic / sqrt(q).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from lightcurvelynx.base_models import FunctionNode
from lightcurvelynx.math_nodes.given_sampler import GivenValueSampler, TableSampler
from lightcurvelynx.models.caustics_lens_system import CausticsStrongLensSystem

from jolteon_lightcurvelynx.config import REPO_ROOT

ROW_LABEL = "slsim_row"
STRING_COLUMNS = ("mass_profile", "host_type", "run", "source_file")


def _q_phi(e1, e2):
    e = np.hypot(e1, e2)
    return (1.0 - e) / (1.0 + e), 0.5 * np.arctan2(e2, e1)


def _resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


# Target-sample column -> SLSim table column, and the space each is matched in.
TARGET_MATCH = {"z_lens": ("z_l", "linear"), "z_source": ("z_s", "linear"), "theta_E": ("mass_theta_E", "log")}


def reweight_to_target(table: pd.DataFrame, target_csv, columns=("z_lens", "z_source", "theta_E")) -> tuple[pd.DataFrame, dict]:
    """Reweight rows so the population's joint distribution of ``columns`` follows a target sample.

    New ``prob`` is proportional to ``prob x p_target(x) / p_table(x)``, x = the matched columns, with
    both densities from Gaussian KDEs (the table's weighted by ``prob``; theta_E in log10). Everything
    conditional on x stays the table's: e.g. matching (z_l, z_s, theta_E) keeps SLSim's sigma_v, mass
    shape, shear and light for a lens of that theta_E at those redshifts. theta_E is matched to SLSim's
    SIE parameter (``mass_theta_E``, the lenstronomy convention also used by the target). Rows outside
    the target's range in any matched column get zero weight. The original column is kept as
    ``prob_rate``.
    """
    from scipy.stats import gaussian_kde

    target = pd.read_csv(_resolve(target_csv))
    tx, sx, inside = [], [], np.ones(len(table), dtype=bool)
    for col in columns:
        tcol, space = TARGET_MATCH[col]
        tv, sv = target[col].to_numpy(float), table[tcol].to_numpy(float)
        inside &= (sv >= tv.min()) & (sv <= tv.max())
        if space == "log":
            tv, sv = np.log10(tv), np.log10(np.clip(sv, 1e-6, None))
        tx.append(tv)
        sx.append(sv)
    tx, sx = np.vstack(tx), np.vstack(sx)
    p_target = gaussian_kde(tx)(sx)
    p_table = gaussian_kde(sx, weights=table["prob"])(sx)
    w = table["prob"].to_numpy() * np.where(inside, p_target / p_table, 0.0)
    out = table.copy()
    out["prob_rate"] = table["prob"]
    out["prob"] = w / w.sum()
    diag = {"target": str(target_csv), "columns": list(columns), "n_target": int(len(target)),
            "rows_inside": int(inside.sum()), "ess": float(1.0 / np.sum(out["prob"] ** 2)),
            "ess_before": float(1.0 / np.sum(table["prob"] ** 2)), "max_row_share": float(out["prob"].max())}
    return out, diag


def reweight_to_redshifts(table: pd.DataFrame, target_csv) -> tuple[pd.DataFrame, dict]:
    """Reweight to the target's joint (z_l, z_s) only (see ``reweight_to_target``)."""
    return reweight_to_target(table, target_csv, columns=("z_lens", "z_source"))


def load_slsim_table(config: dict) -> pd.DataFrame:
    """Read the population table, optionally reweight its redshifts, add the caustics-ready columns.

    ``[lens.slsim] target`` (optional): a CSV whose joint distribution of ``target_columns`` (default
    z_lens, z_source, theta_E) the drawn systems should follow (see ``reweight_to_target``).
    """
    slsim_cfg = config["lens"]["slsim"]
    table = pd.read_csv(_resolve(slsim_cfg["table"]))
    table = table.drop(columns=[c for c in STRING_COLUMNS if c in table.columns])
    target = slsim_cfg.get("target") or slsim_cfg.get("z_target")
    if target:
        columns = tuple(slsim_cfg.get("target_columns", ("z_lens", "z_source", "theta_E")))
        table, diag = reweight_to_target(table, target, columns)
        if diag["ess"] < 50:
            import warnings

            warnings.warn(f"SLSim table reweighted to {diag['target']} has an effective sample size of only "
                          f"{diag['ess']:.0f}; generate more lenses in the target's redshift range.", stacklevel=2)
    table.insert(0, "row_id", np.arange(len(table)))

    table["lens_q"], table["lens_phi"] = _q_phi(table["mass_e1"], table["mass_e2"])
    table["sheet_x0"], table["sheet_y0"] = -table["mass_x"], -table["mass_y"]

    # Lens light: SLSim-convention e1 -> lenstronomy (sign flip on e1).
    table["light_q"], table["light_phi"] = _q_phi(-table["e1_light"], table["e2_light"])
    table["light_re"] = table["lens_re"] / np.sqrt(table["light_q"])
    # Host light: stored from lenstronomy kwargs already.
    table["host_q"], table["host_phi"] = _q_phi(table["host_e1"], table["host_e2"])
    table["host_re_major"] = table["host_re"] / np.sqrt(table["host_q"])
    return table


class WeightedTableSampler(TableSampler):
    """``TableSampler`` whose random rows follow given weights (rows drawn with replacement)."""

    def __init__(self, data, weights, **kwargs):
        super().__init__(data, in_order=False, **kwargs)
        self.set_parameter(
            # a writable copy: GivenValueSampler normalises the weights in place
            "selected_table_index", GivenValueSampler(np.arange(len(self)), weights=np.array(weights, dtype=float))
        )


class DroppingCausticsStrongLensSystem(CausticsStrongLensSystem):
    """``CausticsStrongLensSystem`` that drops a system caustics cannot solve instead of stopping the batch.

    The parent raises ``RuntimeError`` for any per-system failure (mesh not closing, no strong-lensing
    region, source outside the fov image, too many/few images; see its docstring) and so stops every
    other system of the batch. Here such a system gets zero images, so ``ResolvedStrongLensModel`` drops
    it, and the failure is recorded in ``failures`` (system index and caustics' message, which names the
    system's parameters) so a run can check whether dropping biases the population. ``ValueError`` (input
    errors, z_l >= z_s) still raises.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.failures = []

    def _solve_system(self, lens, values, rng, device, system_index):
        try:
            return super()._solve_system(lens, values, rng, device, system_index)
        except RuntimeError as err:
            import warnings

            self.failures.append({"system_index": int(system_index), "message": str(err)})
            warnings.warn(f"Dropping lens system {system_index}: {str(err)[:300]}", stacklevel=2)
            empty = np.full(self._max_images, np.nan)
            row = {name: empty.copy() for name in ("image_x", "image_y", "time_delays", "convergences",
                                                    "shear_1", "shear_2")}
            row["macro_magnifications"] = np.zeros(self._max_images)
            row.update(source_x=np.nan, source_y=np.nan, num_images=0, area=np.nan, bb_area=np.nan,
                       mc_area=np.nan, n_draws=0)
            return row


def _fov(theta_e, factor, minimum):
    """Starting mesh size (arcsec): factor x theta_E, at least ``minimum``."""
    return np.maximum(factor * np.asarray(theta_e), minimum)


def build_caustics_lens(config: dict):
    """SIE + ExternalShear + MassSheet in the config's cosmology; every parameter is mapped per system."""
    import caustics

    model_cfg = config["model"]
    cosmo = caustics.FlatLambdaCDM(name="cosmo", h0=model_cfg["H0"] / 100.0, Om0=model_cfg["omega_m"])
    sie = caustics.SIE(cosmology=cosmo, name="sie", x0=0.0, y0=0.0, s=0.0)
    shear = caustics.ExternalShear(cosmology=cosmo, name="shear")
    sheet = caustics.MassSheet(cosmology=cosmo, name="ms")
    return caustics.SinglePlane(cosmology=cosmo, lenses=[sie, shear, sheet], name="lens")


def build_row_sampler(config: dict) -> WeightedTableSampler:
    table = load_slsim_table(config)
    return WeightedTableSampler(table, weights=table["prob"], node_label=ROW_LABEL)


def sigma_crit_msun_arcsec2(z_l, z_s, H0, omega_m):
    """Critical surface density Sigma_crit = c^2 D_s / (4 pi G D_l D_ls), in M_sun per arcsec^2 at the lens."""
    import astropy.units as u
    from astropy import constants
    from astropy.cosmology import FlatLambdaCDM

    cosmo = FlatLambdaCDM(H0=H0, Om0=omega_m)
    d_l = cosmo.angular_diameter_distance(z_l)
    d_s = cosmo.angular_diameter_distance(z_s)
    d_ls = cosmo.angular_diameter_distance(z_l, z_s)
    sigma = constants.c**2 / (4.0 * np.pi * constants.G) * d_s / (d_l * d_ls)
    per_arcsec2 = sigma * (d_l * (1.0 * u.arcsec).to(u.rad).value) ** 2
    return per_arcsec2.to(u.M_sun).value


def theta_star_src_km(z_l, z_s, H0, omega_m, m_msun=1.0):
    """Einstein radius of an ``m_msun`` point lens projected to the source plane, in km:
    sqrt(4 G m / c^2 * D_s D_ls / D_l) (the microlensing package's ``theta_star_physical``)."""
    import astropy.units as u
    from astropy import constants
    from astropy.cosmology import FlatLambdaCDM

    cosmo = FlatLambdaCDM(H0=H0, Om0=omega_m)
    d_l = cosmo.angular_diameter_distance(z_l)
    d_s = cosmo.angular_diameter_distance(z_s)
    d_ls = cosmo.angular_diameter_distance(z_l, z_s)
    r = np.sqrt(4.0 * constants.G * m_msun * u.M_sun / constants.c**2 * d_s * d_ls / d_l)
    return r.to(u.km).value


def image_lensing_quantities(image_x, image_y, all_image_x, all_image_y, convergences, shear_1, shear_2,
                             z_l, z_s, m_star, light_q, light_phi, light_n, light_re, H0, omega_m):
    """Per-image (kappa_tot, gamma, kappa_star) for microlensing.

    kappa_tot and gamma = hypot(shear_1, shear_2) are caustics' values at the image (the system's
    fixed-width arrays, matched to this image by position, since images are re-sorted by arrival time).
    kappa_star is the lens's stellar mass (``lens_M_star``) spread with the lens-light Sersic profile
    (same caustics convention as the images' lens light), over Sigma_crit; capped at kappa_tot.
    Works on one image (scalars) or a vector of image rows.
    """
    from jolteon_lightcurvelynx.imaging import sersic_unit_flux

    x, y = np.atleast_1d(image_x).astype(float), np.atleast_1d(image_y).astype(float)
    all_x, all_y = np.atleast_2d(all_image_x).astype(float), np.atleast_2d(all_image_y).astype(float)
    dist = np.nan_to_num(np.hypot(all_x - x[:, None], all_y - y[:, None]), nan=np.inf)
    col = np.argmin(dist, axis=1)
    rows = np.arange(len(x))

    def pick(values):
        return np.atleast_2d(values).astype(float)[rows, col]

    kappa = pick(convergences)
    gamma = np.hypot(pick(shear_1), pick(shear_2))

    params = [np.broadcast_to(np.asarray(v, dtype=float), x.shape)
              for v in (z_l, z_s, m_star, light_q, light_phi, light_n, light_re)]
    kappa_star = np.empty_like(x)
    for i in range(len(x)):
        zl, zs, ms, q, phi, n, re = (p[i] for p in params)
        surface = ms * float(sersic_unit_flux(x[i], y[i], x0=0.0, y0=0.0, q=q, phi=phi, n=n, re=re))
        kappa_star[i] = surface / sigma_crit_msun_arcsec2(zl, zs, H0, omega_m)
    kappa_star = np.clip(kappa_star, 0.0, np.maximum(kappa, 0.0))

    if np.ndim(image_x) == 0:
        return kappa[0], gamma[0], kappa_star[0]
    return kappa, gamma, kappa_star


def build_slsim_lens_system(config: dict, rows: WeightedTableSampler, source, node_label: str):
    """CausticsStrongLensSystem for the row drawn by ``rows``; the source must sit at ``rows.z_s``."""
    lens_cfg = config["lens"]
    lens_parameters = {
        "lens.z_l": rows.z_l,
        "sie.Rein": rows.mass_theta_E,
        "sie.q": rows.lens_q,
        "sie.phi": rows.lens_phi,
        "shear.x0": rows.sheet_x0,
        "shear.y0": rows.sheet_y0,
        "shear.gamma_1": rows.shear_gamma1,
        "shear.gamma_2": rows.shear_gamma2,
        "ms.x0": rows.sheet_x0,
        "ms.y0": rows.sheet_y0,
        "ms.kappa": rows.convergence,
    }
    system_class = DroppingCausticsStrongLensSystem if lens_cfg.get("on_failure", "drop") == "drop" else CausticsStrongLensSystem
    return system_class(
        build_caustics_lens(config),
        lens_parameters=lens_parameters,
        z_s=source.redshift,
        fov=FunctionNode(_fov, theta_e=rows.mass_theta_E, factor=lens_cfg["fov_per_rein"], minimum=lens_cfg["fov_min"]),
        init_res=lens_cfg["init_res"],
        min_img_sep=lens_cfg["min_img_sep"],
        max_images=lens_cfg["max_images"],
        node_label=node_label,
    )
