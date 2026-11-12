# To do

Working list for the lensed SN Ia simulations. Background, decisions and test results are in
[DESIGN_NOTES.md](DESIGN_NOTES.md). Last updated 2026-11-12.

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
- [ ] **GPU access**: map generation (IPM + FMM) is CUDA-only, compute capability >= 8.0, prebuilt
      libraries for Linux x86-64 / Windows; it cannot run on the MacBook. Decide the machine
      (cluster with an NVIDIA GPU).
- [ ] Per SN image, the map inputs: kappa_tot and shear from caustics (`lens_system.convergences`,
      `shear_1`, `shear_2`, already saved) and kappa_* (stellar fraction), e.g. from SLSim's
      `Lens.kappa_star()` or a stellar-mass-to-light model; plus the stellar mass function and
      microlens mass (sets theta_* in the source plane).
- [ ] Light curves: `Lightcurves.lightcurves.changing_source` with an expanding Gaussian or uniform
      disk (photosphere ~1e4 km/s in units of theta_*,src); wavelength-dependent radius for
      chromatic mu(t, lambda).
- [ ] Precompute a **library of mu(phase, lambda) curves** on a grid of (kappa_tot, gamma, kappa_*/kappa,
      z_l, z_s) on the GPU machine; the simulation on the Mac draws from it (keeps the AGPL code a
      separate tool rather than a dependency of this package).
- [ ] Apply per image in lightcurvelynx: a rest-frame effect on the `ResolvedStrongLensModel` image
      (multiplying the macro-magnified SED by mu(phase, lambda), as the package's sncosmo
      `ChromaticMicrolensing` effect does); sampled per image, added last (see the wrapper's notes).
- [ ] Use the same mu in the images (`imaging.py` takes the light-curve fluxes, so it follows
      automatically if applied in lightcurvelynx).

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
- [ ] **Many systems at once**: per-system caustics failures raise `RuntimeError` and would stop a
      batch; catch them per system, and measure runtime per system on OpSim.
- [ ] **Absolute lensed-SN rate**: check against the literature (pilot values are on SLSim's
      rate-constant scale).

## Images

- [ ] **Galaxy colours**: SLSim gives g r i z y magnitudes; u falls back to g. Consider SED-based
      colours, and check lens/host light conventions on a few systems visually.
- [ ] **PSF**: Gaussian with FWHM = seeing; consider a Moffat/double-Gaussian PSF and the OpSim rotator
      angle.
- [ ] **Template**: currently ideal PSF matching (galaxy model with each epoch's PSF + coadd noise);
      consider a fixed template PSF and a PSF-matching kernel.

## Survey runs and outputs

- [ ] Run SALT2, BayeSN, core-collapse and lensed populations on the full OpSim baseline.
- [ ] Update the notebooks for OpSim (the survey-window check in the lensed notebook; add the
      Milky Way E(B-V) distribution) and re-run `inspect_snia_simulation.ipynb`.

## Housekeeping

- [ ] Declare dependencies in `pyproject.toml` (caustics, sfdmap2, extinction, sncosmo, pooch, pyyaml,
      scipy) and add the README it points to.
- [ ] Unit tests for the scripts (`make_slsim_lens_table.py`, `combine_lens_tables.py`,
      `lens_population.py` reweighting).
- [ ] Commit the work (nothing is committed; the submodule now points at
      `feat/caustics_strong_lens_system`). `scripts/` and `data/lens_population/` are meant to be
      tracked; `data/opsim/`, `data/dustmaps/`, `results/` and `logs/` are git-ignored.
