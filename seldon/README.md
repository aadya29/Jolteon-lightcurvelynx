# Filtering the alert stream with SELDON

First stage of the Jolteon pipeline: use [SELDON](https://github.com/lincc-frameworks/hyrax_lessons) (via
`hyrax_seldon` / `hyrax_alerts`) to keep supernovae from an alert stream, and probe whether it can also
separate lensed from unlensed ones. All code is in [seldon/scripts/](../seldon/scripts/).

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Add a realistic pre-detection baseline (real OpSim visits, flux 0, simulated noise) | `extend_alert_baseline.py` | `<shard>/baseline_extension.pkl` |
| 2. Truncate each alerted system at its k-th >=5 sigma detection; write SELDON's ELAsTiCC schema, plus a Lasair-schema JSONL replay (`--future` also stores the points after k) | `seldon_alert_lightcurves.py` | `seldon/results/alerts/*_kKK.parquet` |
| 3. Slurm driver for 1+2 over all four populations | `submit_seldon_alerts.sh` | |
| 4. SELDON latents + light-curve summaries, cross-validated lensed-vs-unlensed AUC against k | `seldon_lensed_probe.py` | `auc_vs_k.{csv,md}`, `features_kKK.parquet` |
| 5. Same with forecast-residual features (encode n points, decode all, score the points that followed) | `seldon_forecast_probe.py` | as 4 |
| 6. Figures | `plot_seldon_probe.py` | `auc_vs_k.png`, `encodable_vs_k.png` |
| Lasair Kafka topic recorder (for checking real alert contents) | `record_lasair_topic.py` | JSONL |

Populations: unlensed Ia (BayeSN), unlensed CC (V19), lensed Ia and lensed CC (SLSim). Lensed systems are
stored per image and blended into one object for the stream (`blend()` in `seldon_alert_lightcurves.py`).
Environment: `environment.yml` at the repo root. Install `hyrax_seldon` from its repo (done there) and point `SELDON_MODEL_DIR` at a directory with
the checkpoint and `hparams.yaml` from `hyrax_lessons`.

```bash
PYTHON=$(which python) seldon/scripts/submit_seldon_alerts.sh
SELDON_MODEL_DIR=/path/to/seldon_model python seldon/scripts/seldon_lensed_probe.py \
    --alerts seldon/results/alerts --pattern '*_b365_s*' --out seldon/results/probe
```

## Results (365-day baseline, as-trained `min_points=32`)

Lensed vs unlensed, 5-fold cross-validated AUC, gradient-boosted probe. "zmatched" subsamples unlensed to
the lensed redshift histogram inside each family. Full tables: [auc_vs_k_minpts32.md](seldon/auc_vs_k_minpts32.md).

| k detections | encodable | SELDON features (zmatched) | light-curve summaries | both |
|---:|---:|---:|---:|---:|
| 1 | 0.80 | 0.68 | 0.72 | 0.74 |
| 5 | 0.87 | 0.78 | 0.74 | 0.80 |
| 10 | 0.93 | 0.81 | 0.75 | 0.84 |
| 20 | 0.98 | 0.87 | 0.79 | 0.87 |

![AUC vs k](seldon/auc_vs_k.png)

- SELDON's latent overtakes plain light-curve summaries at k of about 3 (zmatched) to 5 (all alerts).
- Lowering `min_points` from 32 to 16 or 8 barely changes the AUC; it mainly recovers alerts that were too
  short (encodable at k=1: 0.80, 0.93, 0.97).

## Caveats

- The 365-day baseline is optimistic. Real Lasair forced photometry spans about 134 days (median 30 points,
  41% reach 32), so a 135-day rebuild is still to do.
- Single checkpoint, single task. The gap between the "all" and "zmatched" AUC is not yet explained (family mix is a guess).
- `seldon_forecast_probe.py` has not been run on the full set; its assumption that `x_input_full` has the
  encoder's column layout is untested.
- SELDON has no non-SN class, so it ranks SN types but cannot reject AGN or variable stars. Contaminant
  populations are not yet simulated.
- `hyrax_seldon`'s pre-filter hard-codes 32 forced sources; a configurable `min_points` filter is not yet written.

Outputs are in `seldon/results/` (`alerts/`, `alerts_fc/`, `probe_*/`, `plots/`, `lasair_recordings/`).
