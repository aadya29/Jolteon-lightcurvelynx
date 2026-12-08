"""Build the lightcurvelynx survey (obs table + passbands), shared across transient classes.

``[survey] source`` picks the visit table:

- ``"fake"``: a toy table at one fixed pointing (``ra``/``dec``), one visit per day for
  ``num_days`` days from ``start_mjd``, cycling through ``filters``.
- ``"opsim"``: a Rubin OpSim cadence database (``[survey.opsim]``), with real visit times,
  pointings, bands and observing conditions. Objects are then placed uniformly over the
  survey footprint and their ``t0`` drawn across the database's time span.

``build_sky_and_time`` returns the matching ``ra``/``dec``/``t0`` setters for model builders, so
every transient class follows whichever survey is configured.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.math_nodes.ra_dec_sampler import ObsTableUniformRADECSampler
from lightcurvelynx.obstable.lsst_obstable import LSSTObsTable
from lightcurvelynx.obstable.opsim import OpSim
from lightcurvelynx.survey_info import SurveyInfo
from lightcurvelynx.utils.data_download import download_data_file_if_needed

from jolteon_lightcurvelynx.config import REPO_ROOT

# Columns OpSim's reader uses (its colmap, plus airmass for zero points), plus a few for analysis.
# Reading only these keeps a 10-year baseline (~2M visits) to a few hundred MB in memory.
OPSIM_COLUMNS = [
    "observationStartMJD", "fieldRA", "fieldDec", "band", "filter", "visitExposureTime",
    "numExposures", "rotSkyPos", "airmass", "seeingFwhmEff", "skyBrightness", "fiveSigmaDepth",
    "night", "science_program",
]


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _survey_source(config: dict) -> str:
    source = config["survey"].get("source", "fake")
    if source not in ("fake", "opsim"):
        raise ValueError(f"[survey] source must be 'fake' or 'opsim', got {source!r}")
    return source


@lru_cache(maxsize=2)
def _load_opsim(path: str, url: str | None, years: float | None) -> OpSim:
    """Load (downloading if missing) an OpSim database; cached so model builders and
    build_survey_info share one copy per process."""
    db = Path(path)
    if not db.exists():
        if url is None:
            raise FileNotFoundError(f"OpSim database {db} not found and no [survey.opsim] url to fetch it from.")
        db.parent.mkdir(parents=True, exist_ok=True)
        if not download_data_file_if_needed(db, url):
            raise RuntimeError(f"Failed to download OpSim database from {url}.")

    query = f"SELECT {', '.join(OPSIM_COLUMNS)} FROM observations"
    if years is not None:
        # 'night' counts from 0 at the start of the survey.
        query += f" WHERE night < {int(np.ceil(365.25 * years))}"
    return OpSim.from_db(str(db), sql_query=query)


def _build_opsim_table(config: dict) -> OpSim:
    opsim_cfg = config["survey"]["opsim"]
    return _load_opsim(str(_resolve(opsim_cfg["path"])), opsim_cfg.get("url"), opsim_cfg.get("years"))


def _build_fake_table(config: dict) -> LSSTObsTable:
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


def build_obs_table(config: dict):
    """The visit table for the configured ``[survey] source`` (see module docstring).

    With a Moffat image PSF (``[imaging] psf = "moffat"``), ``psf_footprint`` (which sets the light-curve
    noise) is the Moffat's noise-equivalent area instead of lightcurvelynx's Gaussian one, so light
    curves and stamps have the same S/N (~15% larger background errors for beta = 4.765).
    """
    table = _build_opsim_table(config) if _survey_source(config) == "opsim" else _build_fake_table(config)
    from jolteon_lightcurvelynx.imaging import psf_noise_area, psf_settings

    psf = psf_settings(config.get("imaging", {}))
    if psf["model"] != "gaussian":
        seeing, pixel_scale = np.asarray(table["seeing"], float), np.asarray(table["pixel_scale"], float)
        table.add_column("psf_footprint", psf_noise_area(seeing, psf) / pixel_scale**2, overwrite=True)
    return table


def survey_time_range(config: dict) -> tuple[float, float]:
    """First and last visit MJD of the configured survey."""
    if _survey_source(config) == "opsim":
        times = np.asarray(_build_opsim_table(config)["time"], dtype=float)
        return float(times.min()), float(times.max())
    start = config["survey"]["start_mjd"]
    return start, start + config["survey"]["num_days"] - 1


def build_sky_and_time(config: dict) -> dict:
    """``ra``, ``dec`` and ``t0`` setters for a transient, matching the configured survey.

    - fake: the fixed pointing, and t0 ~ U(start_mjd, start_mjd + num_days).
    - opsim: (ra, dec) uniform on the sphere within the survey footprint (rejection sampled
      against the visit pointings, so it is an areal rate, not visit-weighted), and
      t0 ~ U(first visit, last visit).
    """
    t_first, t_last = survey_time_range(config)
    if _survey_source(config) == "fake":
        return {
            "ra": config["survey"]["ra"],
            "dec": config["survey"]["dec"],
            # Matches the previous builders exactly: U(start_mjd, start_mjd + num_days).
            "t0": NumpyRandomFunc("uniform", low=t_first, high=t_first + config["survey"]["num_days"]),
        }

    sky = ObsTableUniformRADECSampler(_build_opsim_table(config), node_label="sky_position")
    return {"ra": sky.ra, "dec": sky.dec, "t0": NumpyRandomFunc("uniform", low=t_first, high=t_last)}


def build_passbands(config: dict) -> PassbandGroup:
    pb_cfg = config["passbands"]
    # A relative table_dir is relative to the repo root (not the cwd), so notebooks/ and
    # scripts share data/passbands instead of each downloading their own copy.
    table_dir = _resolve(pb_cfg["table_dir"])
    return PassbandGroup.from_preset(preset=pb_cfg["preset"], table_dir=str(table_dir))


def build_survey_info(config: dict) -> SurveyInfo:
    return SurveyInfo(
        obstable=build_obs_table(config),
        passbands=build_passbands(config),
        survey_name=config["survey"]["name"],
    )
