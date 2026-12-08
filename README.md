# Jolteon-lightcurvelynx

Simulations of lensed and unlensed supernovae for LSST: light curves and per-visit images for SN Ia and
core-collapse populations, built on [lightcurvelynx](https://github.com/lincc-frameworks/lightcurvelynx)
(caustics-lens branch of Jacob Hjortlund's fork, a git submodule), BayeSN G26x SEDs,
[caustics](https://github.com/Ciela-Institute/caustics) lens equations, [SLSim](https://github.com/LSST-strong-lensing/slsim)
lens populations, the Rubin OpSim baseline cadence, Milky Way dust, and microlensing.

Simulation-based inference (Simformer) and the SELDON alert filter built on these simulations live on the
`lensed-sn-pipeline` branch.

- Simulation scripts, outputs and design notes: [simulations/README.md](simulations/README.md), [simulations/DESIGN_NOTES.md](simulations/DESIGN_NOTES.md)
- Setup (laptop or cluster): [CLUSTER_SETUP.md](CLUSTER_SETUP.md)
- Work list: [TODO.md](TODO.md)

```
config/   one TOML per simulated population    data/    passbands, BayeSN model, lens tables
src/      jolteon_lightcurvelynx package       tests/   pytest
simulations/   scripts/ results/ design notes  results/ default output of run_sim.py (git-ignored)
```

## Install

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

## Licence

MIT, see [LICENSE](LICENSE). Third-party components keep their own licences: BayeSN G26x model files (MIT, from
bayesn-td), lightcurvelynx, caustics, SLSim, and the microlensing code, which is AGPL-3.0 and kept in its own
environment (see CLUSTER_SETUP.md).
