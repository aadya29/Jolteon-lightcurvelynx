# Jolteon-lightcurvelynx

Simulations of lensed and unlensed supernovae for LSST: light curves with
[lightcurvelynx](https://github.com/lincc-frameworks/lightcurvelynx) (the caustics-lens branch of
Jacob Hjortlund's fork, as a git submodule), SN Ia SEDs from BayeSN G26x, lens equations solved with
[caustics](https://github.com/Ciela-Institute/caustics), lens populations from
[SLSim](https://github.com/LSST-strong-lensing/slsim), the Rubin OpSim baseline cadence, Milky Way
dust, and postage-stamp images per visit.

- **Setting up and running** (laptop or cluster): [CLUSTER_SETUP.md](CLUSTER_SETUP.md)
- **What was built and why, and every test and check**: [DESIGN_NOTES.md](DESIGN_NOTES.md)
- **What's next**: [TODO.md](TODO.md)

Quick start (in the `jolteon` conda env):

```bash
python -m pytest tests
python scripts/run_one_lensed_sn.py --min-snr 5 --min-images 2 --min-separation 1.0 --batch 10
tail -f logs/e2e_resolved_seed0_latest.log
```
