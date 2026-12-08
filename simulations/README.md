# Simulations

Lensed and unlensed SN light curves and images. Design and every check: [simulations/DESIGN_NOTES.md](DESIGN_NOTES.md);
populations and cadence choices for the SBI data: `simformer/NOTES.md` on the `lensed-sn-pipeline` branch, section 2;
setup: [CLUSTER_SETUP.md](../CLUSTER_SETUP.md).

| Path | What |
|---|---|
| `run_sim.py`, `run_images.py`, `run_snia.py` | light curves; per-visit and peak stamps |
| `config/*.toml` | one population each: unlensed Ia / CC, lensed Ia / CC (SLSim), with `_micro` microlensing variants |
| `src/jolteon_lightcurvelynx/` | config, lens population, lensed models, imaging, effects |
| `simulations/scripts/submit_peak_stamps.sh` | sharded Slurm arrays (`ENV_DIR` selects the conda env) |
| `simulations/scripts/make_slsim_lens_table.py`, `combine_lens_tables.py`, `add_detectability_weights.py`, `extract_arendse_redshifts.py` | lens population tables |
| `simulations/scripts/make_microlensing_library.py`, `submit_microlensing_library.sh` | GPU magnification-map library |
| `simulations/scripts/run_one_lensed_sn.py`, `compare_z_populations.py` | single-system run and population checks |
| `tests/` | `python -m pytest tests` |

Outputs go to `results/<population>/shard_NNNN/` (`lightcurves.pkl`, `alert_metadata.parquet`, stamps); the
production populations (`*_peak`, `*_micro_peak`, `cc_alerts`; some are symlinks to scratch) are kept in
`results/` or `simulations/results/` (the layout is in transition). Other outputs are in `simulations/results/`:

| Folder | Holds |
|---|---|
| `pilots/` | early pilots and smoke runs (CC pilots, host and alert tests, OpSim timing) |
| `diagnostics/` | population plots, cutout inspection, artifact comparison |
| `job_lists/` | Slurm job ids of the re-imaging and training chains |
| `maintenance/` | one-off fix and verification scripts and their outputs (supersample, clumpy re-render, relative-mu smoke test) |

