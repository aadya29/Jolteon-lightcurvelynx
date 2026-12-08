# To do

Working list for the lensed SN Ia simulations. Background, decisions and test results are in
[simulations/DESIGN_NOTES.md](simulations/DESIGN_NOTES.md). Last updated 2026-12-01.

## Next time: peak-stamp dataset and Simformer

Background in `simformer/NOTES.md` on the `lensed-sn-pipeline` branch. Every shard keeps its `lightcurves.pkl`,
so changes to selection or images need only `run_images.py --mode peak` again, not a new simulation.

- [x] **Rubin-alert selection** (2026-12-01; `run_images.py --mode alert`, `imaging.alert_stamps`;
      `MODE=alert` in `simulations/scripts/submit_peak_stamps.sh`). The first visit whose difference image has a
      >= 5 sigma PSF matched-filter detection within 1 FWHM of an SN image (blends give one detection),
      searched in time order. Kept: that visit's science/template/difference, plus each other band's first
      visit within 5 days after it. Output: `alert_metadata.parquet` and `alert_stamps.npz` per shard,
      next to the peak-mode files. The light curves start at -10 rest-frame days, so the earliest
      detections of nearby SNe are cut there.
- [x] **Realistic unlensed hosts** (2026-12-01): `data/host_population/skypy_sn_hosts.csv`
      (`simulations/scripts/make_slsim_lens_table.py --hosts`; 8 x 0.1 deg^2 SkyPy realizations, 160,000 rows
      resampled ∝ M*^0.74, 61,156 distinct galaxies). Same galaxy model and shape conventions as the
      lensed hosts; drawn within |dz| < 0.05 and moved to the SN's redshift (`imaging.catalogue_host`;
      `[imaging.host] catalogue` in `config/snia_bayesn_volumetric.toml`). The SN offset now follows each
      host's own Sersic index, for both classes.
- [x] **Lensed hosts from the catalogue too** (2026-12-01): `[imaging.host] catalogue` in
      `config/lensed_snia_slsim.toml` -> `data/host_population/skypy_sn_hosts_z1.6.csv` (same seeds and
      model, to z = 1.6 because lensed z_s reach 1.5; 240,000 rows, 100,073 distinct galaxies), drawn at
      z_s. The SLSim lens galaxy is kept. Previously 1,528 table hosts were repeated across ~500k systems.
- [ ] **Lens-table weights still carry the old host's M*^0.74 factor** (`w_rate` in
      `make_slsim_lens_table.py`). The factor is independent of the lens, so the drawn lens population is
      unbiased, but it lowers the effective sample size. At the next re-simulation, drop the per-row host
      factor (use its mean at z_s).
- [ ] **Retrain and check the shortcut** on the alert dataset: lensed-vs-unlensed AUC, and a run on
      difference channels only (no templates). `prepare --selection alert` is ready (2026-12-01): crop
      centred on the alert's detection position (`det_x`, `det_y`), 5 scalars per band (present,
      seeing, log10 sigma_sky, is_trigger, days_after_trigger -> 30), and the model reads the scalar count
      from the data (`n_scalars`). Smoke-tested on 8 shards.
- [ ] **Model size versus the size of one data sample.** Compare each variant's parameter count with what
      a single sample holds: 12 x 32 x 32 = 12,288 pixels plus 30 scalars (alert selection), of which only
      the bands present are non-zero (~1-3 of 6 per alert, so ~2-6k numbers), and with the training set
      (~1.2M samples). Known so far: encoders at width 256 have 0.14M (ViT), 1.2M (CNN) and 2.9M (ResNet)
      parameters; the whole proof-of-concept model (CNN) had 6.2M. Check for over-parameterisation
      (train/validation gap, the N head's overfitting), and whether a smaller width or depth matches the
      results.
- [ ] **Faster training** (2026-12-07): the GPU is the limit (97% busy on the RTX PRO 6000, data already on the
      card), so a bigger batch alone buys nothing. Add flags to `train_simformer.py` (defaults unchanged):
      `--compile` (`torch.compile`) + fused AdamW, for faster steps; `--ema` (weight average); `--schedule wsd`
      (warmup-stable-decay) so a run can stop at any checkpoint plus a short decay, without the full cosine budget.
      Test: 120k-step SN Ia + CC runs at lr 6e-4 and 1e-3 (now 3e-4, batch 512), compared with the existing 120k and 480k
      `dense_resnet` runs in `simformer/results/alert_cc/`. If 120k matches 480k, future runs take ~1/4 the time.
      Queue after the relative-mu runs. **Queued 2026-12-07** (flags added; jobs 13070348-50 after smoke 13070212;
      `compare_fast.md`). Still to do: time `--compile` on the RTX PRO 6000 against the old runs' steps/min.
- [ ] **Microlensing in the peak dataset**: build the GPU library and enable it (feature 2 below).
      "Brightest image" then has to mean the brightest observed (micro-lensed) image rather than the
      largest |macro magnification|.
- [ ] **Millilensing in the peak dataset** (feature 3 below). Until the lenses have substructure, the
      simulated delays are almost fully determined by the image positions and |mu|: given the true
      positions and |mu|, the proof of concept's delay posteriors were only 0.002 dex wide. Single-epoch
      delay constraints are optimistic until this is in.

## New features

### 1. Rubin-like photometry mode
Make the simulated photometry match what Rubin's difference-imaging data products would contain
(checked against LSE-163, the Prompt Products pages and LDM-612):
- [ ] An object exists only once it has a **detection**: an epoch at S/N >= 5 in the difference
      image (positive or negative), which creates a DIASource and an alert. Systems never detected
      are dropped (or flagged).
- [ ] After the first detection, keep **forced photometry** (DIAForcedSource) at every visit, with no
      S/N cut (low and negative fluxes kept).
- [ ] Add **precovery**: forced photometry on difference images from the 30 days before the first
      detection.
- [ ] Decide when forced photometry stops; Rubin's stopping rule was undefined last time it was
      documented (DM-15605), so make it a setting.
- [ ] Lensed systems: detection and forced photometry on the **blended** flux when the images are
      unresolved; separate DIAObjects per image only when resolved.
- [ ] Make it a config option (`[photometry] mode = "all" | "rubin"`), keeping today's behaviour
      (every epoch in the window, i.e. forced photometry on a known object) as the default.
- [ ] Note: the 5-sigma cut is not a purity cut; Rubin's requirement is 90% complete / 95% pure at
      S/N > 6, and each alert carries a spuriousness score.

### 2. Microlensing (stars in the lens galaxy)
Tool: **github.com/jacob-hjortlund/microlensing** (branch `development`): Jacob's fork of Luke
Weisenbach's `microlensing` (upstream development plus "make `microlensing.lib` a regular package"
and Linux libraries rebuilt for glibc 2.17). AGPL-3.0. Cite Weisenbach (2025), MNRAS 541, 281
(magnification maps) and MNRAS 541, 3341 (caustics, caustic crossings).
- [x] **GPU access**: Illinois Campus Cluster, H100s in `caps-gpu` (4 GPUs, 7 d) or `secondary` (4 h)
      (`simulations/scripts/submit_microlensing_library.sh`); `microlensing` conda env (CLUSTER_SETUP.md section 6).
- [x] Per SN image, the map inputs: kappa_tot and gamma from caustics, kappa_* from the row's
      `lens_M_star` spread with the lens-light Sersic profile over Sigma_crit
      (`lens_population.image_lensing_quantities`), capped at kappa_tot.
- [x] **Library** (`simulations/scripts/make_microlensing_library.py`, `config/microlensing_library.toml`): per
      (kappa, gamma, kappa_*/kappa) cell, an IPM map (Kroupa 0.08-1.5 M_sun) and 1000 tracks
      mu(r)/<mu> versus Gaussian half-light radius r in theta_*(1 M_sun). Redshifts are not a grid
      axis: they only set theta_*,src, applied at simulation time.
- [x] **Effect** (`effects.ChromaticMicrolensing`, `add_microlensing`): observer-frame effect on
      `ResolvedStrongLensModel`, sampled per image (nearest same-type cell, one random track), radius
      v_phot (phase + t_rise) (lambda_rest/lambda_ref)^radius_power / theta_*,src; `[microlensing]`
      in `config/lensed_snia_slsim.toml`. Images follow automatically (they take the light-curve fluxes).
- [ ] **Build the library** on the GPUs (2026-11-19 attempt failed after 25 cells: IPM stores kappa in float32 and
      rejected kappa_star = kappa; fixed 2026-12-07, rebuild = job 13056218, combine 13056219), then set `[microlensing] enabled = true`. First check the
      grid covers the population's (kappa, gamma, kappa_*/kappa) and the map resolution/size against
      the radii the population needs.
- [ ] **Calibrate chromaticity**: `radius_power = -0.5` is a placeholder; replace it with radii from
      SN Ia specific-intensity profiles (e.g. Goldstein et al. 2018; Huber et al. 2019), possibly
      phase-dependent (a table rather than a power law).
- [ ] Near-critical images (|mu| > 1/det_min = 25) and central maxima: the first use the nearest
      cell further from the critical curve; the second get no microlensing.

### 3. Millilensing (dark-matter subhalos and line-of-sight halos)
**On hold (2026-12-07):** user is discussing the subhalo population with an expert (millilensing is subdominant).
Decided so far: subhalos in the main lens plane first (line of sight later); network targets stay the smooth macro
model (subhalos and microlensing only perturb the observations); a ~20-shard lensed SN Ia pilot before a full run.
Found: caustics has no population generator, but `caustics.BatchedPlane(TNFW)` lenses a whole subhalo population in
one vectorised component (TNFW takes x0, y0, mass, Rs, tau, as pyHalo gives them). pyHalo 1.5.3 does not declare its
dependencies (needs colossus + lenstronomy, which would downgrade scipy 1.18 -> 1.17 in `jolteon`), so it would need
its own env and a precomputed library of realizations per lens row; the alternative is a simple in-house sampler.
- [ ] Add subhalo and line-of-sight halo populations: SLSim's `Lens.add_subhalos()` (via pyHalo) and
      `dm_subhalo_mass()` are a starting point.
- [ ] Solve with caustics multi-plane or extra NFW/TNFW lenses so the images, magnifications and time
      delays include the perturbations (flux-ratio anomalies, delay shifts).
- [ ] Check what the perturbations do to the validated SLSim-to-caustics conversion.

## Population and pipeline

- [ ] **Wojtak et al. (2019) sample**: the authors have been asked for `sample_zl_zsn_theta.npz`; when
      it arrives, point `[lens.slsim] target` at it (it is the underlying population, without N.
      Arendse's detection selection).
- [ ] **Smoother reweighted population**: effective sample is 109 of 1,528 lenses; add realizations to
      the z_s 0.1-1.5 stratum (new `--seed0`) and recombine.
- [ ] **Small Einstein radii**: SLSim's 0.5" minimum image separation leaves almost no lenses below
      theta_E ~ 0.25", which the Arendse target has (about 10%); regenerate with a lower `--min-sep`.
- [ ] **Detectability criterion** (deferred): adapt `simulations/scripts/add_detectability_weights.py` to the
      combined table; if used, the pipeline needs SLSim's own source position (fixed-position caustics
      subclass). May be superseded by the Rubin-like photometry mode.
- [x] **Many systems at once**: a system caustics cannot solve is dropped (zero images) and recorded
      (`[lens] on_failure = "drop"`; run log count + `lens_failures.json`), not fatal to the batch.
      Runtime on the full 10-yr OpSim (100 SLSim systems, caps node, 8 cores, 2026-11-17): model build
      20 s warm (15 s of it the OpSim SQL read; 203 s on the first, cold run), caustics ~0.9 s/system,
      light curves 3 s for 216 images; 0 of 100 dropped; 2.3 GB. Images: ~140 ms per visit, median
      1.7 s/system (max 109 s for 340 visits). 6 of 100 systems had no epochs at all.
- [ ] **Absolute lensed-SN rate**: check against the literature (pilot values are on SLSim's
      rate-constant scale).

## Images

- [x] **Galaxy colours (u band)**: the SLSim table now has u from the same SkyPy kcorrect SEDs as
      g r i z y (regenerated 2026-11-17, same lenses; see simulations/DESIGN_NOTES.md).
- [x] Lens/host light conventions checked on 4 OpSim systems (`simulations/results/pilots/timing_opsim/plot_check.py`):
      lens light centred on the lens, lensed host arcs pass through the SN image positions.
- [x] **PSF**: round Moffat (beta = 4.765), FWHM = seeing, for SN and galaxies (`[imaging] psf`);
      light curves use the Moffat noise footprint. Round, so the OpSim rotator angle stays unused.
- [x] **Template**: fixed PSF per band (20th percentile of the band's seeing) and a per-visit fitted
      matching kernel; stamps carry `difference` and `difference_variance`.

## Survey runs and outputs

- [ ] Run SALT2, BayeSN, core-collapse and lensed populations on the full OpSim baseline.
- [ ] Update the notebooks for OpSim (the survey-window check in the lensed notebook; add the
      Milky Way E(B-V) distribution) and re-run `inspect_snia_simulation.ipynb`.

## Housekeeping

- [x] Declare dependencies in `pyproject.toml` (caustics, sfdmap2, extinction, sncosmo, pooch, pyyaml,
      scipy) and add the README it points to.
- [ ] Unit tests for the scripts (`make_slsim_lens_table.py`, `combine_lens_tables.py`,
      `lens_population.py` reweighting).
- [x] Commit the work (`lensed-sn-pipeline`; the submodule points at `feat/caustics_strong_lens_system`).
      `data/opsim/`, `data/dustmaps/`, `data/microlensing/`, `results/` and `logs/` are git-ignored.
