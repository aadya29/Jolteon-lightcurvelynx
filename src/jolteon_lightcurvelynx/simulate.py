"""Simulation entry point: load a class config, build lightcurvelynx components, run, save results."""

import argparse
from pathlib import Path

from lightcurvelynx.simulate import simulate_lightcurves

from jolteon_lightcurvelynx.config import REPO_ROOT, load_config
from jolteon_lightcurvelynx.models import MODEL_BUILDERS
from jolteon_lightcurvelynx.models.base import build_survey_info


def run_simulation(config: dict):
    survey_info = build_survey_info(config)

    model_class = config["model"]["class"]
    build_model = MODEL_BUILDERS[model_class]
    model = build_model(config)

    output_cfg = config["output"]
    lightcurves = simulate_lightcurves(
        model,
        output_cfg["n_samples"],
        survey_info,
        rest_time_window_offset=tuple(config["model"]["rest_time_window_offset"]),
    )

    results_dir = Path(output_cfg["results_dir"])
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "lightcurves.pkl"
    lightcurves.to_pickle(out_path)
    print(f"Simulated {len(lightcurves)} {model_class} light curves -> {out_path}")
    return lightcurves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="class config .toml, e.g. config/snia.toml"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    run_simulation(config)


if __name__ == "__main__":
    main()
