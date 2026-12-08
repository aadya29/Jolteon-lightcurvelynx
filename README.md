# Jolteon-lightcurvelynx

Simulations of lensed and unlensed supernovae for LSST, and two analysis stages built on them:
simulation-based inference of lensed-SN properties from postage stamps (Simformer), and filtering an alert
stream for supernovae, including a lensed-vs-unlensed probe (SELDON).

| Stage | What it does | Code | Docs |
|---|---|---|---|
| **Simulations** | Lensed and unlensed SN Ia and core-collapse light curves and per-visit images: [lightcurvelynx](https://github.com/lincc-frameworks/lightcurvelynx) (caustics-lens branch of Jacob Hjortlund's fork, a git submodule), BayeSN G26x SEDs, [caustics](https://github.com/Ciela-Institute/caustics) lens equations, [SLSim](https://github.com/LSST-strong-lensing/slsim) lens populations, Rubin OpSim baseline cadence, Milky Way dust, microlensing | `simulations/scripts/`, `run_sim.py`, `run_images.py`, `src/` | [simulations/README.md](simulations/README.md), [design notes](simulations/DESIGN_NOTES.md) |
| **Simformer SBI** | Infers the number of images and, per image, position, magnification and time delay, with calibrated posteriors | `simformer/scripts/`, `src/jolteon_lightcurvelynx/simformer.py` | [simformer/README.md](simformer/README.md), [notes](simformer/NOTES.md) |
| **SELDON alert filter** | Truncated alert light curves with a realistic baseline; how many points SELDON needs to flag SNe and separate lensed from unlensed | `seldon/scripts/` | [seldon/README.md](seldon/README.md) |

```
config/        one TOML per simulated population          data/      passbands, BayeSN model, lens tables
src/           jolteon_lightcurvelynx package             tests/     pytest
simulations/   scripts/ results/ design notes             simformer/ scripts/ results/ notes
seldon/        scripts/ results/ docs/                    results/   default output of run_sim.py; production simulation folders link into simulations/results/
```

## Install

See [CLUSTER_SETUP.md](CLUSTER_SETUP.md) for the full walkthrough (data downloads, GPU microlensing env).

```bash
git clone --recurse-submodules <repo-url> && cd Jolteon-lightcurvelynx
conda env create -f environment.yml && conda activate jolteon   # exact versions: requirements-lock.txt
pip install -e ./lightcurvelynx && pip install -e ".[dev]"
cp .env.example .env                                            # paths read by the Slurm scripts
```

## Quick start

```bash
python -m pytest tests
python simulations/scripts/run_one_lensed_sn.py --min-snr 5 --min-images 2 --min-separation 1.0 --batch 10
```

Large outputs (`results/`, `*/results/`, `logs/`, OpSim and dust data) are git-ignored. What's next: [TODO.md](TODO.md).

## Licence

MIT, see [LICENSE](LICENSE). Third-party components keep their own licences: BayeSN G26x model files (MIT, from
bayesn-td), lightcurvelynx, caustics, SLSim, hyrax_seldon, and the microlensing code, which is AGPL-3.0 and
therefore kept in its own environment (see CLUSTER_SETUP.md).
