"""Simulation entry point: load a class config, build lightcurvelynx components, run, save results."""

import argparse
from pathlib import Path

import numpy as np
from lightcurvelynx.simulate import simulate_lightcurves

from jolteon_lightcurvelynx.config import REPO_ROOT, load_config
from jolteon_lightcurvelynx.models import MODEL_BUILDERS, SIMULATE_KWARGS
from jolteon_lightcurvelynx.models.base import build_survey_info


# Per-visit observing conditions stored with every epoch, so images (imaging.py) can be
# rendered later with the same PSF, zero point and sky as the light-curve noise. Columns a
# survey lacks (e.g. maglim/rotation for source = "fake") are stored as None.
OBSTABLE_SAVE_COLS = ["seeing", "zp", "sky_bg_e", "exptime", "nexposure", "psf_footprint", "maglim", "rotation"]


def drop_out_of_range_epochs(lightcurves):
    """Drop epochs whose noise-free flux is NaN and update ``nobs``.

    Models built with out_of_range = "drop" (e.g. BayeSN) give NaN for any band that is not
    fully inside the model's rest-frame wavelength coverage at the object's redshift, so this
    removes those bands per object, as bayesn-td does. A no-op for models that never give NaN.
    """
    if not np.isnan(lightcurves["lightcurve.flux_perfect"].to_numpy(dtype=float)).any():
        return lightcurves
    kept = lightcurves.query("~lightcurve.flux_perfect.isna()")
    if "nobs" in kept.columns:
        # An object left with no epochs keeps its row, with lightcurve None and nobs 0.
        kept["nobs"] = [0 if lc is None else len(lc) for lc in kept["lightcurve"]]
    return kept


def run_simulation(config: dict, rng=None, log=None):
    """Build the configured model and survey, simulate, drop out-of-range epochs, save the pickle.

    ``rng`` (a numpy Generator) makes a run reproducible; by default a fresh one is used. ``log`` (a
    logger from runlog.start_log) receives the steps and the simulation's progress bar.
    """
    import contextlib

    from jolteon_lightcurvelynx.runlog import tqdm_progress_to_log

    say = log.info if log is not None else print
    say(f"class {config['model']['class']} | survey {config['survey'].get('source', 'fake')} | "
        f"n_samples {config['output']['n_samples']} | output {config['output']['results_dir']}")
    survey_info = build_survey_info(config)
    say("survey and passbands ready")

    model_class = config["model"]["class"]
    build_model = MODEL_BUILDERS[model_class]
    model = build_model(config)
    say("model built; simulating")

    # For lensed classes n_samples counts lens systems; the output has one row per image.
    output_cfg = config["output"]
    progress = tqdm_progress_to_log(log) if log is not None else contextlib.nullcontext()
    with progress:
        lightcurves = simulate_lightcurves(
            model,
            output_cfg["n_samples"],
            survey_info,
            rest_time_window_offset=tuple(config["model"]["rest_time_window_offset"]),
            obstable_save_cols=OBSTABLE_SAVE_COLS,
            rng=rng,
            **SIMULATE_KWARGS.get(model_class, {}),
        )
    lightcurves = drop_out_of_range_epochs(lightcurves)
    failures = getattr(getattr(model, "lens_system", None), "failures", None)
    if failures is not None:
        say(f"lens systems dropped (caustics could not solve them): {len(failures)} of {output_cfg['n_samples']}")

    results_dir = Path(output_cfg["results_dir"])
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "lightcurves.pkl"
    lightcurves.to_pickle(out_path)
    if failures:
        import json

        (results_dir / "lens_failures.json").write_text(json.dumps(failures, indent=1))
        say(f"dropped systems and caustics' messages -> {results_dir / 'lens_failures.json'}")
    say(f"Simulated {len(lightcurves)} {model_class} light curves -> {out_path}")
    return lightcurves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="class config .toml, e.g. config/snia.toml"
    )
    args = parser.parse_args()

    from jolteon_lightcurvelynx.runlog import start_log

    log = start_log(f"run_sim_{Path(args.config).stem}")
    config = load_config(args.config)
    run_simulation(config, log=log)


if __name__ == "__main__":
    main()
