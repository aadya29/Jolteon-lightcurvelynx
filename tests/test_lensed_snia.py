import numpy as np
import pytest
from lightcurvelynx.simulate import simulate_lightcurves

from jolteon_lightcurvelynx.bayesncosmo import BAYESNSource
from jolteon_lightcurvelynx.config import REPO_ROOT, load_config
from jolteon_lightcurvelynx.effects import HostDustF99
from jolteon_lightcurvelynx.models import MODEL_BUILDERS, SIMULATE_KWARGS
from jolteon_lightcurvelynx.models.base import build_survey_info
from jolteon_lightcurvelynx.simulate import drop_out_of_range_epochs

G26X = REPO_ROOT / "data" / "bayesn" / "BAYESN.G26x" / "BAYESN.YAML"


def test_extends_chain_merges_in_order():
    config = load_config("config/lensed_snia.toml")
    assert "extends" not in config
    assert config["model"]["class"] == "lensed_snia"  # lensed_snia.toml
    assert config["model"]["source"] == "bayesn"  # snia_bayesn.toml
    assert config["model"]["alpha"] == 0.16  # snia.toml
    assert config["survey"]["name"] == "LSST"  # base.toml
    assert config["survey"]["filters"][-1] == "y"
    # Each class writes to its own results directory.
    dirs = {load_config(f"config/{c}.toml")["output"]["results_dir"] for c in ("snia", "snia_bayesn", "lensed_snia")}
    assert len(dirs) == 3


def test_g26x_source_ranges_and_globals():
    source = BAYESNSource(str(G26X))
    assert (source.minwave(), source.maxwave()) == (2800.0, 18500.0)
    assert (source.minphase(), source.maxphase()) == (-10.0, 85.0)
    assert set(source.global_params) >= {"M0", "SIGMA0", "TAUA", "MUR", "SIGMAR"}
    flux = source.flux(np.array([0.0, 20.0]), np.array([4000.0, 6000.0]))
    assert np.all(np.isfinite(flux)) and np.all(flux > 0)


def test_host_dust_dims_blue_more_than_red():
    flux = np.ones((1, 2))
    dimmed = HostDustF99(av=0.5, rv=2.5).apply(flux, wavelengths=np.array([3000.0, 9000.0]), av=0.5, rv=2.5)
    assert dimmed[0, 0] < dimmed[0, 1] < 1.0
    assert np.all(flux == 1.0)  # input untouched


@pytest.mark.parametrize("name", ["snia_bayesn", "lensed_snia"])
def test_bayesn_runs_drop_bands_outside_coverage(name):
    pytest.importorskip("caustics.lenses.func.adaptive")
    config = load_config(f"config/{name}.toml")
    config["survey"]["source"] = "fake"  # no OpSim download in tests; see test_opsim.py
    np.random.seed(0)
    model = MODEL_BUILDERS[config["model"]["class"]](config)
    lcs = simulate_lightcurves(
        model,
        4,
        build_survey_info(config),
        rest_time_window_offset=tuple(config["model"]["rest_time_window_offset"]),
        rng=np.random.default_rng(3),
        progress_bar=False,
        **SIMULATE_KWARGS.get(config["model"]["class"], {}),
    )
    kept = drop_out_of_range_epochs(lcs)
    assert not np.isnan(kept["lightcurve.flux_perfect"].to_numpy(dtype=float)).any()
    # A band is kept only if it lies fully inside 2800 A at the object's redshift (LSST g: z <~ 0.402).
    for z, lc in zip(kept["z"], kept["lightcurve"]):
        if lc is not None and z > 0.41:
            assert "g" not in set(lc["filter"])
    if name == "lensed_snia":
        assert len(lcs) >= 2 * 4 - 4  # at least one row per system, usually 2 or 4
        for params in lcs["params"]:
            assert params["lensed.t0"] - params["source.t0"] == pytest.approx(params["lensed.time_delay"])
