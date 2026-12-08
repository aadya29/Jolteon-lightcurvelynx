# Simformer SBI

Simulation-based inference on peak-epoch postage stamps: the number of SN images N, and per image the
position, magnification and time delay, with calibrated posteriors; the same model separates lensed from
unlensed. Design, decisions and every result are in [simformer/NOTES.md](../LENSED_SN_SBI_NOTES.md);
this page is the map.

## Code

| Path | What |
|---|---|
| `src/jolteon_lightcurvelynx/simformer.py` | data preparation, encoders (cnn / vit / resnet), attention masks, model, sampler |
| `simformer/scripts/train_simformer.py` | `prepare`, `train`, `evaluate`, `compare` subcommands |
| `simformer/scripts/submit_simformer_study.sh` | Slurm chain: prepare, one GPU job per variant, compare |
| `simulations/scripts/submit_peak_stamps.sh` | the simulations that feed it (see [SIMULATIONS.md](SIMULATIONS.md)) |

```bash
python simformer/scripts/train_simformer.py prepare --shards simulations/results/lensed_snia_slsim_peak simulations/results/snia_bayesn_volumetric_peak \
    --out simformer/results/study/data.npz
python simformer/scripts/train_simformer.py train    --data simformer/results/study/data.npz --out simformer/results/study --tag dense_resnet --encoder resnet --attention dense
python simformer/scripts/train_simformer.py evaluate --data simformer/results/study/data.npz --out simformer/results/study --tag dense_resnet
```

## Results layout (git-ignored, in `simformer/results/`)

| Folder | Study (notes section) |
|---|---|
| `poc/` | proof of concept (6) |
| `study/` | encoder x attention architecture study (11) |
| `alert/` | alert-selection retrain, class balance (12, 14) |
| `profiles/` | galaxy light profiles, cross-evaluations (14, 15) |
| `alert_cc/` | Ia + core-collapse, relative magnifications, faster training (15 to 20) |

Each run folder holds `<variant>/` (model, training curves, evaluation plots) and `compare*.md` tables.
SELDON outputs are in `seldon/results/`, raw simulations in `results/<population>_peak/`.
