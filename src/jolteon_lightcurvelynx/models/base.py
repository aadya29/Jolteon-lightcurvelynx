"""Build the lightcurvelynx survey (obs table + passbands), shared across transient classes."""

import numpy as np
import pandas as pd
from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.obstable.lsst_obstable import LSSTObsTable
from lightcurvelynx.survey_info import SurveyInfo


def build_obs_table(config: dict) -> LSSTObsTable:
    survey_cfg = config["survey"]
    filters = survey_cfg["filters"]
    num_days = survey_cfg["num_days"]

    times = np.arange(num_days) + survey_cfg["start_mjd"]
    fake_data = {
        "expMidptMJD": times,
        "ra": np.full(num_days, survey_cfg["ra"]),
        "dec": np.full(num_days, survey_cfg["dec"]),
        "band": [filters[i % len(filters)] for i in range(num_days)],
        "exptime": np.full(num_days, 30.0),
        "pixelScale": np.full(num_days, 0.2),
        "seeing": np.random.uniform(low=0.84, high=0.88, size=num_days),
        "skyBg": np.random.uniform(low=1420.0, high=1430.0, size=num_days),
        "zeroPoint": np.random.normal(loc=30.0, scale=0.5, size=num_days),
    }
    return LSSTObsTable(pd.DataFrame(fake_data))


def build_passbands(config: dict) -> PassbandGroup:
    pb_cfg = config["passbands"]
    return PassbandGroup.from_preset(preset=pb_cfg["preset"], table_dir=pb_cfg["table_dir"])


def build_survey_info(config: dict) -> SurveyInfo:
    return SurveyInfo(
        obstable=build_obs_table(config),
        passbands=build_passbands(config),
        survey_name=config["survey"]["name"],
    )
