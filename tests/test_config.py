from jolteon_lightcurvelynx.config import load_config


def test_snia_config_loads():
    config = load_config("config/snia.toml")
    assert config["config_version"] == 1
    assert config["survey"]["name"] == "LSST"
    assert config["model"]["class"] == "snia"
    assert config["model"]["source"] == "salt2-h17"
    assert config["output"]["results_dir"] == "results/snia"


def test_core_collapse_config_overrides_base():
    config = load_config("config/sn_cc.toml")
    assert config["model"]["class"] == "core_collapse"
    assert config["survey"]["name"] == "LSST"
    assert config["output"]["results_dir"] == "results/sn_cc"
