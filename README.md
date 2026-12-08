# Jolteon-lightcurvelynx

Simulations of lensed and unlensed supernovae for LSST: light curves with
[lightcurvelynx](https://github.com/lincc-frameworks/lightcurvelynx) (the caustics-lens branch of
Jacob Hjortlund's fork, as a git submodule), SN Ia SEDs from BayeSN G26x, lens equations solved with
[caustics](https://github.com/Ciela-Institute/caustics), lens populations from
[SLSim](https://github.com/LSST-strong-lensing/slsim), the Rubin OpSim baseline cadence, Milky Way
dust, and postage-stamp images per visit.

- **Setting up and running** (laptop or cluster): [CLUSTER_SETUP.md](CLUSTER_SETUP.md)
- **What was built and why, and every test and check**: [simulations/DESIGN_NOTES.md](simulations/DESIGN_NOTES.md)
- **Simulations**: [simulations/README.md](simulations/README.md) (`simulations/scripts/`)
- **Simformer SBI**: [simformer/README.md](simformer/README.md) (`simformer/scripts/`, `simformer/results/`)
- **Filtering alerts with SELDON** (lensed vs unlensed probe): [seldon/README.md](seldon/README.md) (`seldon/scripts/`, `seldon/results/`)
- **What's next**: [TODO.md](TODO.md)

Environment: `environment.yml` (conda) and `requirements-lock.txt` (exact versions); `.env.example` lists the
paths the Slurm scripts read. Quick start (in the `jolteon` conda env):

```bash
python -m pytest tests
python simulations/scripts/run_one_lensed_sn.py --min-snr 5 --min-images 2 --min-separation 1.0 --batch 10
tail -f logs/e2e_resolved_seed0_latest.log
```
