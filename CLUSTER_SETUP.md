# Setting up and running on a cluster (or any Linux/macOS machine)

Everything except microlensing runs on CPUs. The microlensing magnification maps need an NVIDIA GPU
(section 6). Background on every choice is in [simulations/DESIGN_NOTES.md](simulations/DESIGN_NOTES.md); the work list is
[TODO.md](TODO.md).

| What | Needs | Conda env |
|---|---|---|
| Simulations, images, tests, analysis (`run_sim.py`, `run_images.py`, `simulations/scripts/run_one_lensed_sn.py`, ...) | CPU | `jolteon` |
| Regenerating the SLSim lens table (`simulations/scripts/make_slsim_lens_table.py`) | CPU, many cores | `slsim` |
| Microlensing magnification maps (`jacob-hjortlund/microlensing`) | NVIDIA GPU, CUDA | `microlensing` (separate; AGPL-3.0) |

## 1. Clone (with the submodule)

```bash
git clone --recurse-submodules -b lensed-sn-pipeline https://github.com/aadya29/Jolteon-lightcurvelynx.git
cd Jolteon-lightcurvelynx
git -C lightcurvelynx log -1 --oneline   # expect e73aa8c2 (feat/caustics_strong_lens_system of jacob-hjortlund/lightcurvelynx)
```

The repository is private, so the cluster needs GitHub credentials (an SSH key or a personal access
token). If you cloned without `--recurse-submodules`: `git submodule update --init`.

## 2. The `jolteon` environment

```bash
module load anaconda3        # or however conda is provided on the cluster
conda create -y -n jolteon python=3.12 pip
conda activate jolteon

pip install -e ./lightcurvelynx      # FIRST: the fork's caustics-lens branch, not the PyPI release
pip install -e ".[dev]"              # this package + caustics (adaptive-mesh branch, from git), hyrax,
                                     # sncosmo, extinction, sfdmap2, pooch, ... ; dev = pytest, ipykernel, nbconvert
python -m ipykernel install --user --name jolteon --display-name "Python (jolteon)"   # for notebooks
```

`caustics` is pulled from `git+https://github.com/jacob-hjortlund/caustics.git@feat/adaptive_refactor`
(no release has its adaptive-mesh API yet); it brings torch. It runs on the CPU by default.

## 3. Data

| Data | In git? | How it arrives |
|---|---|---|
| LSST passbands (`data/passbands/LSST`) | yes | |
| BayeSN G26x model (`data/bayesn/BAYESN.G26x`) | yes | from bayesn-td (MIT), see its `SOURCE.md` |
| SLSim lens table and N. Arendse's (z_l, z_s, theta_E) (`data/lens_population/`) | yes | |
| OpSim baseline v5.3.7, 10 yr (`data/opsim/`, 736 MB) | no | downloaded on first use, or now (below) |
| SFD dust maps (`data/dustmaps/`, 160 MB) | no | downloaded on first use |

Downloading the OpSim database ahead of time (recommended: the SLAC server ran at ~0.2-0.3 MB/s here):

```bash
mkdir -p data/opsim
curl -L -C - --retry 5 -o data/opsim/baseline_v5.3.7_10yrs.db \
  https://s3df.slac.stanford.edu/data/rubin/sim-data/sims_featureScheduler_runs5.3/baseline/baseline_v5.3.7_10yrs.db
ls -l data/opsim/baseline_v5.3.7_10yrs.db   # expect 736378880 bytes
```

Do the downloads (and the first `pytest`/simulation run, which fetches the SFD maps and the sncosmo
Hsiao template) on a login node with internet access; compute nodes often have none.

**Caches.** sncosmo/astropy cache downloads under `~/.astropy`; if the home quota is small, point
them at scratch space before running, e.g. `export XDG_CACHE_HOME=$SCRATCH/.cache` and
`export ASTROPY_CACHE_DIR=$SCRATCH/.astropy/cache`, and make sure compute nodes see the same path.

## 4. Check the install

```bash
conda activate jolteon
python -m pytest tests                 # 22 tests, a few minutes; uses the submodule's small test OpSim
python simulations/scripts/run_one_lensed_sn.py --seed 0        # one SLSim lensed SN end to end on the full OpSim
tail -f logs/e2e_seed0_latest.log
```

Expected: `DONE` at the end of the log; outputs in `simulations/results/lensed_snia_slsim_e2e/seed0/`
(`summary.png`, `stamps.png`, `images/*.npz`). The scripts stop with a clear message if started outside
the `jolteon` env.

## 5. Running things

Every script writes `logs/<name>_<YYYYmmdd-HHMMSS>.log` and points `logs/<name>_latest.log` at it:
command, PID, git commits, progress with ETA, and `DONE` / `FAILED` / `STOPPED`. Follow with `tail -f`.

| Task | Command | Log |
|---|---|---|
| Find a resolved, detected lensed SN | `python simulations/scripts/run_one_lensed_sn.py --min-snr 5 --min-images 2 --min-separation 1.0 --batch 10 --seed N` | `logs/e2e_resolved_seedN_latest.log` |
| Find a bright one | `python simulations/scripts/run_one_lensed_sn.py --min-snr 10 --min-images 2 --seed N` | `logs/e2e_bright_seedN_latest.log` |
| A population (`n_samples` in the config) | `python run_sim.py lensed_snia_slsim` (also `snia`, `snia_bayesn`, `sn_cc`, `lensed_snia`) | `logs/run_sim_<class>_latest.log` |
| Stamps for a population | `python run_images.py lensed_snia_slsim --n 50` | `logs/run_images_<class>_latest.log` |
| Compare the lens table with the target redshifts | `python simulations/scripts/compare_z_populations.py` | `logs/compare_z_populations_latest.log` |

Results go to `results/` (git-ignored). Settings live in `config/*.toml`: `base.toml` (survey, Milky
Way dust, imaging, template coadd depth), `snia_bayesn.toml` (SN population),
`lensed_snia_slsim.toml` (lens table and redshift/theta_E target).

**Threads.** Each Python process should use one thread for numpy/torch when you run many in
parallel: `export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

**Batch-job template** (SLURM syntax as an example; adapt partition, account and time to the cluster):

```bash
#!/bin/bash
#SBATCH --job-name=lensed-sn
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%j.out
module load anaconda3
conda activate jolteon
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $SLURM_SUBMIT_DIR
python simulations/scripts/run_one_lensed_sn.py --min-snr 5 --min-images 2 --min-separation 1.0 --batch 10 --seed $SLURM_ARRAY_TASK_ID
```

Submit an array of seeds with `sbatch --array=0-19 job.sh`. Memory: the full OpSim table is a few
hundred MB per process.

## 6. Microlensing on the GPU (`jacob-hjortlund/microlensing`)

Magnification maps, critical curves/caustics and caustic-crossing maps run on NVIDIA GPUs (CUDA,
compute capability >= 8.0); microimage positions on CPUs. It is Luke Weisenbach's `microlensing` with
Jacob's packaging fix and Linux libraries rebuilt for glibc 2.17. Licence AGPL-3.0, so keep it in its
own env and use it as a separate tool (e.g. to precompute microlensing curves), not as a dependency
of this package. Cite Weisenbach (2025), MNRAS 541, 281 and 541, 3341.

On a GPU node:

```bash
nvidia-smi                              # GPU model and driver; note the compute capability (A100 = 8.0, H100 = 9.0)
module load cuda                        # if the cluster provides CUDA as a module

conda create -y -n microlensing python=3.12 pip
conda activate microlensing
git clone -b development https://github.com/jacob-hjortlund/microlensing.git ../microlensing
pip install -e ../microlensing          # uses the precompiled libraries in microlensing/lib

python - <<'PY'
from microlensing.IPM.ipm import IPM
ipm = IPM(verbose=1, kappa_tot=0.4, shear=0.4, kappa_star=0.2,
          half_length_y1=25, half_length_y2=25, num_pixels_y1=1000, num_pixels_y2=1000)
ipm.random_seed = 0
ipm.run()
print("magnification map OK")
PY
```

If the precompiled libraries fail to load (glibc/CUDA mismatch), compile them: CUDA 12.x and a C++20
compiler (the authors used GCC 12), then from `../microlensing` run `source compile` (it targets
`sm_80`; edit `-arch`/`-code` in `compile` for other GPUs, e.g. `compute_90`/`sm_90` for H100) and
reinstall with `pip install -e .`. The repository's `examples/` notebooks (`ipm_example.ipynb`,
`lightcurves/supernovae.ipynb`) are the next things to try.

`cupy` (`pip install cupy-cuda12x` in the `microlensing` env) does the source-profile convolutions on
the GPU.

### Building the microlensing library

The simulation never imports the microlensing package; it reads a library file. Build it once per
grid (`config/microlensing_library.toml`), on GPUs:

```bash
python simulations/scripts/make_microlensing_library.py --list | head -1   # number of (kappa, gamma, kappa_*/kappa) cells
mkdir -p logs
sbatch simulations/scripts/submit_microlensing_library.sh                  # 40 H100 tasks; resubmit to resume
python simulations/scripts/make_microlensing_library.py --combine           # -> data/microlensing/library.npz
```

Then set `[microlensing] enabled = true` in `config/lensed_snia_slsim.toml`. Each image then records
`microlensing.kappa`, `gamma`, `kappa_star`, `cell` and `rate` and `lensed.ml_track`, so its
microlensing curve can be regenerated from the library. The design is in [TODO.md](TODO.md) (section 2).

## 7. Regenerating the SLSim lens table (optional)

Only needed for more lenses or different cuts; the table in `data/lens_population/` is ready to use.

```bash
conda create -y -n slsim python=3.12 pip
conda activate slsim
git clone --depth 1 https://github.com/LSST-strong-lensing/slsim.git ../slsim-repo   # NOT a folder named "slsim"
pip install -r ../slsim-repo/requirements.txt sncosmo
pip install --no-deps -e ../slsim-repo      # editable, so SLSim finds its data/ folder

python simulations/scripts/make_slsim_lens_table.py --n-real 300 --area 0.1 --workers 16 --z-s-max 1.5 --seed0 2000 \
    --out data/lens_population/slsim_gg_lenses_zA2.csv
conda activate jolteon
python simulations/scripts/combine_lens_tables.py data/lens_population/slsim_gg_lenses_zA.csv data/lens_population/slsim_gg_lenses_zA2.csv \
    --out data/lens_population/slsim_lensed_snia_rates.csv
python simulations/scripts/compare_z_populations.py
```

Use a new `--seed0` for each extra run of a stratum. Notes: SLSim's `setup.py` does not install its
requirements (hence the `-r`); `sncosmo` is missing from them; a clone folder named plain `slsim` next
to where Python starts shadows the package, hence `slsim-repo`. Generation takes ~10 s per realization
per worker.
