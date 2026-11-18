# To do

Working list for the lensed SN Ia simulations. Background, decisions and test results are in
[DESIGN_NOTES.md](DESIGN_NOTES.md). Last updated 2026-11-17.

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
      (`scripts/submit_microlensing_library.sh`); `microlensing` conda env (CLUSTER_SETUP.md section 6).
- [x] Per SN image, the map inputs: kappa_tot and gamma from caustics, kappa_* from the row's
      `lens_M_star` spread with the lens-light Sersic profile over Sigma_crit
      (`lens_population.image_lensing_quantities`), capped at kappa_tot.
- [x] **Library** (`scripts/make_microlensing_library.py`, `config/microlensing_library.toml`): per
      (kappa, gamma, kappa_*/kappa) cell, an IPM map (Kroupa 0.08-1.5 M_sun) and 1000 tracks
      mu(r)/<mu> versus Gaussian half-light radius r in theta_*(1 M_sun). Redshifts are not a grid
      axis: they only set theta_*,src, applied at simulation time.
- [x] **Effect** (`effects.ChromaticMicrolensing`, `add_microlensing`): observer-frame effect on
      `ResolvedStrongLensModel`, sampled per image (nearest same-type cell, one random track), radius
      v_phot (phase + t_rise) (lambda_rest/lambda_ref)^radius_power / theta_*,src; `[microlensing]`
      in `config/lensed_snia_slsim.toml`. Images follow automatically (they take the light-curve fluxes).
- [ ] **Build the library** on the GPUs, then set `[microlensing] enabled = true`. First check the
      grid covers the population's (kappa, gamma, kappa_*/kappa) and the map resolution/size against
      the radii the population needs.
- [ ] **Calibrate chromaticity**: `radius_power = -0.5` is a placeholder; replace it with radii from
      SN Ia specific-intensity profiles (e.g. Goldstein et al. 2018; Huber et al. 2019), possibly
      phase-dependent (a table rather than a power law).
- [ ] Near-critical images (|mu| > 1/det_min = 25) and central maxima: the first use the nearest
      cell further from the critical curve; the second get no microlensing.

### 3. Millilensing (dark-matter subhalos and line-of-sight halos)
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
- [ ] **Detectability criterion** (deferred): adapt `scripts/add_detectability_weights.py` to the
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
      g r i z y (regenerated 2026-11-17, same lenses; see DESIGN_NOTES.md).
- [x] Lens/host light conventions checked on 4 OpSim systems (`results/timing_opsim/plot_check.py`):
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
