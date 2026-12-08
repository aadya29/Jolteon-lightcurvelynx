"""OpSim survey path, using the small OpSim database bundled with the lightcurvelynx submodule."""

import numpy as np
import pytest
from lightcurvelynx.obstable.opsim import OpSim
from lightcurvelynx.simulate import simulate_lightcurves

from jolteon_lightcurvelynx.config import REPO_ROOT, load_config
from jolteon_lightcurvelynx.models import MODEL_BUILDERS, SIMULATE_KWARGS
from jolteon_lightcurvelynx.models.base import build_obs_table, build_survey_info, survey_time_range
from jolteon_lightcurvelynx.simulate import drop_out_of_range_epochs

SMALL_OPSIM = REPO_ROOT / "lightcurvelynx" / "tests" / "lightcurvelynx" / "data" / "opsim_shorten.db"


@pytest.fixture
def opsim_config():
    if not SMALL_OPSIM.exists():
        pytest.skip("lightcurvelynx submodule test data not present")

    def _load(name):
        config = load_config(f"config/{name}.toml")
        assert config["survey"]["source"] == "opsim"  # the default in base.toml
        config["survey"]["opsim"] = {"path": str(SMALL_OPSIM)}
        return config

    return _load


def test_base_config_points_at_baseline():
    config = load_config("config/snia.toml")
    assert config["survey"]["opsim"]["path"].startswith("data/opsim/")
    assert config["survey"]["opsim"]["url"].endswith(config["survey"]["opsim"]["path"].split("/")[-1])


def test_opsim_table_is_loaded_once_and_spans_its_visits(opsim_config):
    config = opsim_config("snia_bayesn")
    table = build_obs_table(config)
    assert isinstance(table, OpSim)
    assert build_obs_table(config) is table  # cached: model builders and survey share one copy
    times = np.asarray(table["time"], dtype=float)
    assert survey_time_range(config) == (times.min(), times.max())


@pytest.mark.parametrize("name", ["snia", "snia_bayesn", "sn_cc"])
def test_objects_land_in_footprint_and_survey_span(opsim_config, name):
    config = opsim_config(name)
    model = MODEL_BUILDERS[config["model"]["class"]](config)
    lcs = simulate_lightcurves(
        model,
        20,
        build_survey_info(config),
        rest_time_window_offset=tuple(config["model"]["rest_time_window_offset"]),
        rng=np.random.default_rng(4),
        progress_bar=False,
        **SIMULATE_KWARGS.get(config["model"]["class"], {}),
    )
    lcs = drop_out_of_range_epochs(lcs)
    table = build_obs_table(config)
    ra, dec = lcs["ra"].to_numpy(), lcs["dec"].to_numpy()
    assert np.all(table.is_observed(ra, dec, radius=table.radius))
    assert len(np.unique(ra)) == len(ra)  # positions are sampled, not one fixed pointing
    lo, hi = survey_time_range(config)
    assert np.all((lcs["t0"] >= lo) & (lcs["t0"] <= hi))
