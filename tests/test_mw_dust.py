"""Milky Way dust: SFD E(B-V) at each object's position, applied in the observer frame."""

import numpy as np
import pandas as pd
import pytest
from lightcurvelynx.simulate import simulate_lightcurves

from jolteon_lightcurvelynx.config import REPO_ROOT, load_config
from jolteon_lightcurvelynx.models import MODEL_BUILDERS, SIMULATE_KWARGS
from jolteon_lightcurvelynx.models.base import build_survey_info

SMALL_OPSIM = REPO_ROOT / "lightcurvelynx" / "tests" / "lightcurvelynx" / "data" / "opsim_shorten.db"
SFD_DIR = REPO_ROOT / "data" / "dustmaps" / "sfddata-master"


def _simulate(name, dust, n=30):
    if not SMALL_OPSIM.exists() or not (SFD_DIR / "SFD_dust_4096_ngp.fits").exists():
        pytest.skip("needs the submodule's test OpSim and the SFD maps in data/dustmaps")
    config = load_config(f"config/{name}.toml")
    config["survey"]["opsim"] = {"path": str(SMALL_OPSIM)}
    config["mw_dust"]["enabled"] = dust
    model = MODEL_BUILDERS[config["model"]["class"]](config)
    return simulate_lightcurves(
        model,
        n,
        build_survey_info(config),
        rest_time_window_offset=tuple(config["model"]["rest_time_window_offset"]),
        rng=np.random.default_rng(11),
        progress_bar=False,
        **SIMULATE_KWARGS.get(config["model"]["class"], {}),
    )


def test_mw_dust_enabled_by_default():
    config = load_config("config/snia.toml")
    assert config["mw_dust"]["enabled"] is True
    assert (config["mw_dust"]["law"], config["mw_dust"]["r_v"]) == ("fitzpatrick99", 3.1)


def test_mw_dust_dims_r_band_by_sfd_ebv_and_leaves_sampling_unchanged():
    on, off = _simulate("snia_bayesn", True), _simulate("snia_bayesn", False)
    p_on, p_off = pd.DataFrame(list(on["params"])), pd.DataFrame(list(off["params"]))
    for col in p_off.columns:  # adding the dust node must not shift any other sampled value
        if p_off[col].dtype != object:
            np.testing.assert_allclose(p_on[col].astype(float), p_off[col].astype(float), equal_nan=True)

    ebv = p_on["mw_dust.ebv"].to_numpy()
    assert np.all((ebv > 0) & (ebv < 1))
    ratios = []
    for i in range(len(on)):
        a, b = on["lightcurve"].iloc[i], off["lightcurve"].iloc[i]
        if a is None:
            continue
        r = (a["filter"] == "r").to_numpy() & (b["flux_perfect"].to_numpy() > 0)
        if r.any():
            a_r = -2.5 * np.log10(np.median(a["flux_perfect"].to_numpy()[r] / b["flux_perfect"].to_numpy()[r]))
            ratios.append(a_r / ebv[i])
    # Fitzpatrick (1999), R_V = 3.1 gives A/E(B-V) ~ 2.6 at LSST r.
    assert len(ratios) > 5
    assert np.median(ratios) == pytest.approx(2.6, abs=0.15)


def test_lensed_images_share_their_systems_mw_ebv():
    pytest.importorskip("caustics.lenses.func.adaptive")
    lcs = _simulate("lensed_snia", True, n=6)
    p = pd.DataFrame(list(lcs["params"]))
    assert p.groupby("lensed.system_id")["mw_dust.ebv"].nunique().max() == 1
