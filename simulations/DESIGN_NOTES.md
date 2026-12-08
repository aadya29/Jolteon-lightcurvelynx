# Design notes: lensed SN Ia simulation with lightcurvelynx

A log of what was built, the choices made and why, and every test or check run, as of 2026-11-11.
Nothing here is committed to git yet.

**Contents**
1. [Status at a glance](#1-status-at-a-glance)
2. [Repository and environments](#2-repository-and-environments)
3. [How to run](#3-how-to-run)
4. [Design choices](#4-design-choices)
5. [Tests and checks](#5-tests-and-checks)
6. [Placeholders and known limitations](#6-placeholders-and-known-limitations)
7. [Open items](#7-open-items)

---

## 1. Status at a glance

| Area | State |
|---|---|
| Lensed SN Ia pipeline (caustics + ResolvedStrongLensModel) | Working; 1000-system run done on the **fake** survey |
| BayeSN G26x SN Ia source | Working; 1000-SN unlensed run done on the fake survey |
| SALT2 SN Ia, core-collapse | Unchanged behaviour |
| OpSim survey | Code and tests done. **Baseline downloaded and verified** (1,808,677 visits, 10.0 yr), but **no full-survey run has been done yet** |
| Milky Way dust (SFD) | Done, on by default |
| Image simulation (postage stamps) | Working; galaxy light is a **placeholder** |
| Lens population from SLSim | Table built: 1,528 lenses over 30 deg^2, z_s 0.1-1.5 (with the line-of-sight fix); the z_s > 1.5 stratum was stopped at the user's request. **Reweighted to N. Arendse's (z_l, z_s, theta_E)** (effective sample 109). SLSim detectability criterion built but deferred |
| SLSim-driven lensed SNe (`lensed_snia_slsim`) | **Works end to end** on one SN (SLSim row, caustics lens, BayeSN + OpSim light curves, caustics images with the row's galaxy light); so far run only on the pilot table |
| Notebooks | `inspect_snia_simulation` (SALT2 vs BayeSN) and `inspect_lensed_snia_simulation` written and executed |
| Tests | 21 pass |

---

## 2. Repository and environments

**Repository.** `Jolteon-lightcurvelynx/` is a clone of `aadya29/Jolteon-lightcurvelynx`. The unpacked zip it replaced was deleted at the user's request (no backup kept). `results/` from the old folder was copied across (git-ignored).

**Submodule `lightcurvelynx/`** is Jacob Hjortlund's fork (`jacob-hjortlund/lightcurvelynx`). Its `main` is a mirror of upstream `lincc-frameworks/lightcurvelynx`; the fork's own work is on branches. The submodule is now checked out on `feat/caustics_strong_lens_system` (`e73aa8c2`).

Why that branch only:

| Fork branch | Status | Decision |
|---|---|---|
| `feat/resolved_strong_lens` | already merged into `main` (PR #1030) | included via main |
| `feat/caustics_strong_lens_system` | 20 commits ahead of `main`; adds `CausticsStrongLensSystem` | **used** |
| `fix/dask-nthreads-check` | merged (#1022) | included |
| `fix/function-node-name-pickling` | merged (#1008) | included |
| `fix/preload-shared-data` | not merged, 12 commits behind `main`, edits `simulate.py` | skipped (only speeds up parallel runs) |

`CausticsStrongLensSystem` needs an unreleased `caustics` (adaptive mesh API) from `jacob-hjortlund/caustics@feat/adaptive_refactor`, which also brings in torch and caskade.

**Environment `jolteon`** (conda, Python 3.12). Contains lightcurvelynx (editable, from the submodule), the caustics branch above, this package (editable), hyrax, pytest, ipykernel, sfdmap2, nbformat and nbconvert. Jupyter kernel name: **"Python (jolteon)"**. Notebooks must use this kernel.

**Environment `slsim`** (conda, Python 3.12), separate on purpose so SLSim's dependencies (lenstronomy, jax, skypy, numpy 2.3.5) cannot disturb `jolteon`. SLSim is **not** a dependency of the simulation pipeline; it is used only to generate population tables. Install quirks:
- SLSim's `setup.py` lists only numpy/scipy/pyyaml, so the real list in `requirements.txt` had to be installed separately.
- `sncosmo` is missing from that list and was added by hand.
- Installing from the Git URL leaves out SLSim's `data/` folder (SkyPy config, line-of-sight shear tables), so it is installed **editable from a clone**.
- The clone is permanent at **`/Users/amazi/Work/slsim-repo`** (shallow, commit `1cfe300`, PR #484, 2026-11-11, 35 MB). Two things went wrong on the way: a full-history clone was already at 592 MB and still growing (SLSim's history carries large old files), so it was stopped and replaced with `--depth 1` (`git fetch --unshallow` if history is ever wanted); and a folder named plain `slsim` in `Work/` made `import slsim` resolve to an empty namespace package whenever Python started in `Work/`, hence the `-repo` suffix. `import slsim` was checked from three different working directories.

**Files not tracked by git** (see `.gitignore`): `data/opsim/` (OpSim database, ~740 MB), `data/dustmaps/` (SFD maps, 160 MB), `results/*`.

**`pyproject.toml` is unchanged.** It still declares only `lightcurvelynx` and `hyrax`; the extra packages used (caustics, sfdmap2, extinction, sncosmo, pooch, pyyaml, scipy) are not declared yet.

---

## 3. How to run

```bash
conda activate jolteon            # or use /Users/amazi/anaconda3/envs/jolteon/bin/python

python run_sim.py snia            # SALT2 SN Ia
python run_sim.py snia_bayesn     # BayeSN G26x SN Ia
python run_sim.py sn_cc           # core-collapse
python run_sim.py lensed_snia     # lensed BayeSN G26x SN Ia (n_samples = lens systems)
python run_sim.py lensed_snia_slsim   # same, with lens systems drawn from the SLSim table

python simulations/scripts/run_one_lensed_sn.py --seed 0   # one SLSim lensed SN end to end + summary.png + stamp sheets
python simulations/scripts/run_one_lensed_sn.py --min-snr 10 --min-images 2   # search draws for a bright one

python run_images.py lensed_snia --n 20      # postage stamps for the first 20 systems
python run_images.py lensed_snia --ids 3 17  # specific system ids

python -m pytest tests
```

Each class writes `results/<class>/lightcurves.pkl`; stamps go to `results/<class>/images/`. For lensed runs one row = one **image**; group with `lensed_system_id` / `lensed_image_id`.

**Run logs.** Every script (`run_sim.py`, `run_images.py`, `scripts/*.py`) writes `logs/<name>_<YYYYmmdd-HHMMSS>.log` and points `logs/<name>_latest.log` at it, so a running job can be followed with `tail -f logs/<name>_latest.log` (names: `run_sim_<class>`, `run_images_<class>`, `slsim_table_<output stem>`, `combine_<output stem>`, `e2e_seed<N>` / `e2e_bright_seed<N>`, `detectability_weights`). Each log starts with the command, the PID (stop a run with `kill <pid>`), the Python executable and git commits, then has progress lines with elapsed time and ETA (lightcurvelynx's progress bar is converted to log lines every 20 s), and ends with `DONE in ...` or `FAILED after ...` with the traceback. A killed run ends with `STOPPED by signal ...`. `logs/` is git-ignored. Implemented in `src/jolteon_lightcurvelynx/runlog.py` (standard library only, so the `slsim`-env scripts import it from `src/`).

`[survey] source` in `config/base.toml` is `"opsim"` by default. Set `source = "fake"` for the old toy survey (fast; needed until the OpSim file has fully downloaded).

---

## 4. Design choices

### 4.1 Config system
- `config/base.toml` is layered under each class config (existing behaviour).
- New: a class config may name a parent with `extends = "snia.toml"` (path relative to the config); merge order is base, parent(s), class. A child lists only what it changes. Circular chains raise an error.
- Chain used: `lensed_snia` extends `snia_bayesn` extends `snia`.
- Each class has its **own** `results_dir`. `lensed_snia.toml` sets it explicitly because it would otherwise inherit `results/snia` and overwrite the unlensed results.

### 4.2 Lensed pipeline (`models/lensed.py`)
Chain: lens priors, then `CausticsStrongLensSystem`, then `ResolvedStrongLensModel(source)`, then `simulate_lightcurves`.
- Lens: SIE + external shear (`caustics.SinglePlane`), cosmology from `[model] H0, omega_m` (70, 0.315).
- `ResolvedStrongLensModel` wraps whichever unlensed source builder is passed (currently `snia.build_model`), so lensed and unlensed runs share one SN population.
- Caustics mesh settings: `fov = 5 x Rein`, `init_res = 32`, `min_img_sep = 0.01"`, `max_images = 5`.
- **Placeholder lens priors** (uniform; to be replaced by SLSim's population): Rein 0.5-1.5", q 0.4-0.95, phi 0-pi, shear components N(0, 0.05), `z_l = f x z_s` with f ~ U(0.2, 0.7).
- `n_samples` counts lens systems; the output has one row per image. `param_cols` copy `system_id`/`image_id` to top-level columns.

### 4.3 SN Ia source: BayeSN G26x
**Why BayeSN G26x and not alternatives.** SALT2-h17 stops at 2000 A and fails at high redshift in the blue; lightcurvelynx's own `BayesnModel` is M20-only, has no wavelength-range check and no intrinsic scatter; Redback's SN models lack SN Ia UV physics. The user wanted G26 (G26x, "extended").

**Where the model comes from.** `mattgrayling/bayesn-td`, branch `refactor`, file `bayesn_td/model_files/G26x_model/BAYESN.YAML` (blob `bbff0c48`, branch tip `da05e90`, 2026-04-17). Copied to `data/bayesn/BAYESN.G26x/` with a `SOURCE.md`. Notes:
- Not in the public `bayesn-model-files` repo (only M20, T21, W22, W22x) and not listed in bayesn-td's `model_files/README.md`; **no published reference found.**
- The two variants `BAYESN0.01.YAML` / `BAYESN0.02.YAML` differ substantially from the main file and were **not** copied.
- Coverage: 2800-18500 A rest frame, phase -10 to +85 d.

**How it is wired.** The user's own `bayesncosmo` (`SN_Hope_template/bayesncosmo-main`, MIT, Stephen Thorp) is an sncosmo `Source`, so it plugs into the existing `SncosmoWrapperModel`. Only `BAYESNSource` was vendored (`src/jolteon_lightcurvelynx/bayesncosmo.py`, licence notice kept) because the original imports `bayesn` (numpyro/jax) and matplotlib without using them. Changes: PyYAML instead of ruamel, a `global_params` attribute, nothing in the SED maths.

**Population** (read from the YAML, overridable in `[model]`): theta ~ N(0,1); delta_M ~ N(0, SIGMA0=0.109); host A_V ~ Exponential(TAUA=0.316); host R_V ~ N(MUR=2.185, SIGMAR=0.664) truncated to [`rv_min`, `rv_max`] = [1.2, 6.0]. Amplitude = 10^(-0.4 (mu + delta_M)); M0 = -19.5 is inside the source. **Residual scatter (epsilon) is not sampled.**

**Host dust** uses a new `HostDustF99` effect (Fitzpatrick 1999, per-object R_V), because lightcurvelynx's `ExtinctionEffect` fixes R_V at construction.

**Wavelength coverage.** Following bayesn-td, a band is dropped for an object unless the whole passband lies inside the model's range at that redshift. Implemented by returning NaN out of range (`ConstantPadding(NaN)`), then `drop_out_of_range_epochs()` removes NaN epochs per object and recomputes `nobs`. An object left with no epochs keeps its row with `lightcurve = None`, `nobs = 0`.
Redshift limits with G26x (passbands as trimmed by lightcurvelynx): **g 0.40, r 0.92, i 1.41, z 1.86, y 2.15** (= blue passband edge / 2800 A - 1).
Rest-frame window for BayeSN runs: [-10, 85] d.

### 4.4 Survey: OpSim
- `[survey] source = "opsim"` (default) or `"fake"`. The fake survey is the original toy table (1000 daily visits from MJD 60676 at one pointing, bands cycling, near-constant conditions); kept for fast tests.
- OpSim file: **`baseline_v5.3.7_10yrs.db`** from `sims_featureScheduler_runs5.3/baseline/` (newest 10-year baseline; published 2026-10-31; 736,378,880 bytes). Downloaded on first use if missing; `[survey.opsim] years = N` keeps only the first N years.
- Download verified: exactly 736,378,880 bytes, SQLite integrity check OK, 1,808,677 visits, MJD 61208.2-64860.4 (10.00 yr). Mean single-visit 5-sigma depth by band: u 23.39, g 24.49, r 24.01, i 23.49, z 22.91, y 22.01. (The earlier provisional i-band limit of 23.9 was too deep; the weighting below uses these depths.)
- Only 14 columns are read from the database to keep memory down; the table is loaded once per process and cached.
- Objects are placed **uniformly on the sky within the footprint** (`ObsTableUniformRADECSampler`, rejection sampling against visit pointings), so this is an areal rate, not visit-weighted. `t0` ~ U(first visit, last visit). Lensed images share their source's position.
- `build_sky_and_time()` in `models/base.py` supplies `ra`, `dec`, `t0` to all builders, so every class follows the configured survey.
- Per-epoch observing conditions (`seeing, zp, sky_bg_e, exptime, nexposure, psf_footprint, maglim, rotation`) are now saved in each light curve (`OBSTABLE_SAVE_COLS`); columns a survey lacks are stored as None.

### 4.5 Milky Way dust (`effects.add_mw_dust`)
- E(B-V) from the SFD (1998) map through `sfdmap2`, with its default 0.86 rescaling (Schlafly & Finkbeiner 2011); Fitzpatrick (1999) law, R_V = 3.1, applied in the **observer frame** after redshifting (`ExtinctionEffect`, `extinction` backend). Recorded per object as `mw_dust.ebv`.
- Settings in `[mw_dust]` (enabled by default; `enabled = false` switches it off). Applied by the SALT2, BayeSN and core-collapse builders, and therefore by the lensed one.
- The map is downloaded by our own code. lightcurvelynx's `SFDMap` extracts into `sfddata-master/` but then looks in the parent folder, so it would re-download every run.
- All images of a lensed system share the E(B-V) of the source position (they are arcseconds apart).

### 4.6 Image simulation (`imaging.py`, `run_images.py`)
For every visit at which an object was observed, a 64x64-pixel stamp (12.8" at 0.2"/pixel), north up and east left, in nJy per pixel, sky-subtracted:
`science = PSF * (host + lens galaxy) + PSF * (SN images) + noise`.

- **SN flux** = each image's noise-free light-curve flux (`flux_perfect`), so magnification, delays, host dust and Milky Way dust match the light curves exactly. Positions are the saved image positions. A visit missing from one image's light curve gets zero SN flux there.
- **Lens**: rebuilt from the saved lens parameters. The host galaxy is ray-traced through it on a 5x oversampled grid; lens light follows the SIE mass (same centre, axis ratio, angle). Stamps are centred on the lens.
- **Unlensed**: stamps are centred on the **SN**, host offset from it (at low z a host spans several arcsec and an SN centred on the host could fall off the stamp; this happened in testing).
- **PSF**: Gaussian with FWHM = the visit's `seeingFwhmEff`. Point sources are integrated exactly over pixels.
- **Template**: a coadd of `[imaging] template_coadd` (default 20) visits per band: the galaxy-only model with each epoch's PSF (ideal PSF matching) plus ONE noise field per band, variance = the band's median single-visit background variance / coadd depth. Saved as `template` (with `template_sigma` per epoch); difference images are `science - template`, so they carry both noise terms, and the template noise is shared by all epochs of a band. It uses its own random stream, so science images do not change with the setting.
- **Noise**: the same terms as lightcurvelynx's `poisson_bandflux_std` (source + sky + read noise x exposures + dark current), Gaussian approximated, using each visit's zero point and sky.
- **Reproducibility**: noise and galaxy draws are seeded by `(imaging.seed, object/system id)`.
- Output per object/system: `results/<class>/images/<key>.npz` holding `science`, `variance`, `scene_model` (galaxies only), `sn_model` (SN only), per-visit MJD/filter/seeing/zp/sky, per-image SN fluxes, and JSON metadata. `science - scene_model` is an ideal difference image (noise-free template).
- Storage on the fake daily-cadence survey: about 6 MB per lensed system, 3.6 MB per unlensed SN; OpSim should be smaller.

### 4.7 Lens population: Euclid, then SLSim
**Euclid Q1** (Strong Lensing Discovery Engine; Zenodo `10.5281/zenodo.15003116`, record 15025832 v0.0.3) was examined first: 309 grade A and 267 grade B candidates, 335 with lens models (322 usable). Percentiles 5/50/95: Einstein radius 0.48/0.88/1.85", mass q 0.37/0.65/0.91, |shear| 0.035/0.12/0.30, lens VIS mag 19.4/21.4/22.8.
Why it is **not** the basis: no lens or source redshifts in the tables; the lensed sources are bright star-forming galaxies, not SN hosts; its selection is bright resolved arcs; and it is space-based NIR, a domain shift from LSST optical (the user's point, which also means the larger Euclid shears need not be matched).

**Decision: base the lens population on SLSim** (LSST DESC strong-lensing simulator; MIT licence), but use it only to **generate distributions**, not as part of the simulation pipeline. The lens-plane physics stays in caustics:

| From SLSim | Done by caustics |
|---|---|
| z_l, z_s, velocity dispersion, mass ellipticity, line-of-sight shear and convergence, lens and host light | image positions, magnifications, time delays, multiple-imaging cross-section |

SLSim facts established from its source and from running it:
- Deflectors are SkyPy red + blue galaxies with stellar mass, size, Sersic profile and light ellipticity. Velocity dispersion comes from abundance matching to the SDSS dispersion function (red galaxies) and a stellar-mass to sigma relation (all). Mass ellipticity = light ellipticity + 0.1 scatter; slope 2 (isothermal) by default; line-of-sight shear/convergence from redshift-dependent distributions with random angle.
- `draw_deflector()` is **unweighted** (raw galaxy population: median sigma ~104 km/s, median theta_E,inf ~0.31"). `LensPop.draw_population()` supplies the cross-section weighting by testing a Poisson number of background sources in an area proportional to theta_E,inf^2.
- Galaxy-galaxy `LensPop` is cheap: 0.05 deg^2 gave 30 lenses with no cuts and 5 with a 0.5" minimum image separation (blue sources, g<28), in 1.5-7 s. With **all** galaxies (red + blue, z_s 0.1-2.2, no magnitude cut) as sources: 27 lenses per 0.1 deg^2 at 0.5" (about 270 per deg^2).
- A brute-force **lensed SN Ia** population is hopeless: SLSim's SN catalogue over 0.1 deg^2 had 235 SNe Ia and `LensPop` found **0** lensed ones. My rough estimate (not measured) is thousands of deg^2 for 1000 lensed SNe.
- SLSim's own SN conventions: Ia rate from Oguri & Marshall (2010) (star formation convolved with a delay-time distribution); host chosen among galaxies within z +/- 0.05 with weight proportional to M*^0.74 (Sullivan et al. 2006).
- SLSim's `Lens` exposes `external_shear` (|gamma|), `los_linear_distortions` (kappa, gamma1, gamma2), `einstein_radius`, `deflector_velocity_dispersion()`, light-model dicts per band, and `lens_to_dataframe()`.

**Implementation.** Two scripts, outside the simulation pipeline (the pipeline never imports SLSim):

1. **`simulations/scripts/make_slsim_lens_table.py`** (run in the `slsim` env). Per realization (a fresh SkyPy catalogue of 0.1 deg^2): deflectors from SLSim's `GalaxyDeflectors`; sources are **all** SkyPy galaxies (red and blue, no magnitude cut, because a faint host can still produce a detectable SN) within a z_s range; `LensPop.draw_population` with minimum image separation 0.5" (maximum 10"). H0 = 70 and Om = 0.315 are given to SLSim's lens plane (SkyPy's catalogue keeps its own internal cosmology). Each row records: z_l, z_s, sigma_v, theta_E and theta_E,inf, light and mass ellipticity, line-of-sight kappa_ext and shear, lens and host light (g r i z y magnitude, Re, Sersic n), host stellar mass and type, the source position, up to 5 images' positions, magnifications and delays (lenstronomy, at the host centre), and the exact lenstronomy mass parameters SLSim solved (SIE theta_E, e1, e2, centre, shear, convergence). Needs host stellar mass, which SLSim's `Source` drops, so `Galaxies.draw_source` is subclassed to remember the catalogue row.
   - **SN rate weight** `w_rate`, following SLSim's own conventions: the host-hosted rate is `dN/dz(z_s) x 2 delta x M*^0.74 / sum of M*^0.74 over galaxies within z_s +/- delta` (delta = 0.05; Oguri & Marshall 2010 volumetric rate divided by (1+z); Sullivan et al. 2006 host weighting). Its absolute scale carries SLSim's rate constant; only ratios are used.
   - **Strata.** Detectable lensed SNe sit at z_s ~ 0.5-1.4, so generation is split into z_s 0.1-1.5 (many realizations) and 1.5-2.2 (few). Every row carries its run's total area (`run_area_deg2`) and z_s range, so strata combine correctly.
2. **`simulations/scripts/combine_lens_tables.py`** (either env). Combines strata into the SN-rate-weighted population: rows of one z_s range from several runs form a stratum whose area is the sum of its runs' areas (so a stratum can be extended later); it adds `stratum_area_deg2`, `rate_per_deg2_yr = w_rate / stratum_area` and `prob` (normalised, for resampling), refuses overlapping strata or runs that disagree on cosmology or minimum separation, and prints the effective sample size and weighted distributions. This is the **lens-weighted, SN-rate-weighted population of all lensed SNe Ia with images 0.5" or wider; no detectability criterion is applied** (decision: it comes later).
3. **`simulations/scripts/add_detectability_weights.py`** (run in the `jolteon` env; **optional, deferred by decision**, run after the combine step has been adapted to it). Adds the magnification-bias weight:
   - `p_det` = fraction of a Monte Carlo sample of the pipeline's own G26x SN population (theta, delta_M, host A_V and R_V as in `snia_bayesn.toml`) whose **brightest image** beats the OpSim mean 5-sigma single-visit depth in at least one LSST band, using each SN's peak magnitude from the G26x model. Bands only count where G26x fully covers them (the simulation's own rule). Host dust is evaluated at each band's effective rest wavelength.
   - `weight = w_rate x p_det`; `rate_per_deg2_yr = weight / run_area_deg2`; `prob` = normalised rate, used for resampling.
   - Why per row and not via caustics `mu_min`: SLSim draws each lens with a uniformly random source position, so a row's own magnifications already carry the magnification bias. Weighting by detectability of that very position is exact and needs no area integrals. The consequence is that, *if* these weights are applied, the pipeline must use the same source position. While detectability is deferred this does not matter: caustics' own draw (uniform inside the multiple-imaging region) has the same conditional distribution as SLSim's, so no fixed-position subclass is needed.

**SLSim to caustics conversion (validated).** Using the lenstronomy mass model SLSim solved (SIE + shear + convergence), the caustics lens is: `SIE` with `Rein = theta_E` (no scaling), `q = (1-e)/(1+e)` with `e = hypot(e1, e2)`, `phi = 0.5 atan2(e2, e1)`; `ExternalShear` with the same `gamma1, gamma2`; and a `MassSheet` with `kappa = convergence`. Lenstronomy's shear and sheet sit at the absolute origin, so in the lens-centred frame they get `x0, y0 = -centre`. The SLSim `e1_mass` from `deflector_ellipticity()` has the opposite e1 sign to the lenstronomy kwargs, so the table stores the lenstronomy values. kappa_ext is not negligible (-0.055 to +0.081 in the pilot); omitting it leaves back-trace errors up to 0.04".

**Pilot findings** (a few dozen to ~75 lenses; the production table supersedes them):
- 75 lenses over 0.4 deg^2 (about 190 per deg^2) with all galaxies as sources; 73 doubles and 2 quads. Raw median z_s 1.8: most lens pairs have faint, high-redshift sources.
- With detectability, only 6 of 75 rows had p_det > 0.01 and the effective sample was 3%. The final weight concentrated at z_s 0.5-0.8 (56%) and 1.1-1.4 (39%); sources at z_s > 1.4 carried 90% of the raw rate weight but only 4% after detectability, all from one highly magnified quad. This motivated the strata.
- Stratified pilot: z_s <= 1.5 gave 37 lenses over 0.6 deg^2, z_s > 1.5 gave 21 over 0.3 deg^2; 17 of 58 rows had p_det > 0.01 (29%, up from 8%).
- Without the detectability weight (stratified pilot): sources above z_s = 1.5 hold 77% of the probability, so that stratum needs the most realizations; the rate of all lensed SNe Ia with 0.5" images is about 8.7e-2 per deg^2 per year, so about 3% of them are detectable by the criterion, consistent with the detectable rate below.
- The combined detectable rate came out at about 2.4e-3 per deg^2 per year (relative scale of SLSim's rate constant). To my recollection that is the same order as Oguri & Marshall's LSST forecast of a few tens of lensed SNe Ia per year over ~20,000 deg^2, but I have not checked that number.

**SLSim line-of-sight bug and fix.** In `LensPop.draw_population` the line-of-sight shear and convergence are drawn once per deflector, using the redshift of the *first tested* source, and reused for the accepted one (SLSim's own TODO notes it is only consistent for a single source). When the first tested source lies in front of the lens, `get_kappa_gamma` returns exactly zero: 5 of 58 pilot rows (all z_l 0.68-1.21) and 62 of 1,561 rows in the first production run of the z_s <= 1.5 stratum had no shear and no kappa_ext, and every other row's LOS had been drawn for the wrong z_s. The generator now redraws the LOS for the accepted source, rebuilds the `Lens` and re-applies the validity cuts (`los_dropped_in_realization` counts any lens that then fails; none did in a 3-realization test). That first production run was discarded (kept in scratch only) and production restarted.

**Pipeline integration (`config/lensed_snia_slsim.toml`, class `lensed_snia_slsim`).** `lens_population.py` loads the table, adds caustics-ready columns (validated mapping above) and draws rows with a `WeightedTableSampler` (lightcurvelynx's `TableSampler` with the row index from `GivenValueSampler` over `prob`). The row's `z_s` becomes the BayeSN source redshift; `CausticsStrongLensSystem` gets an SIE + `ExternalShear` + `MassSheet` lens with every parameter (including shear and sheet centres) mapped from the row, and starting mesh `fov = max(5 theta_E, 1")`; it draws the source position itself (uniform in the multiple-imaging region), which is the same conditional distribution as SLSim's while detectability is deferred. The whole row is saved in each image's `params` under `slsim_row.*`.

**Galaxy light in images from the row.** `imaging.slsim_galaxies()` uses the row's lens and host Sersic light (g r i z y magnitudes, n, size, shape) instead of the placeholders whenever a system came from the SLSim table. Conventions (read from the lenstronomy, caustics and SLSim source): SLSim -> lenstronomy flips the sign of e1 (`ellipticity_slsim_to_lenstronomy`); lenstronomy's `R_sersic` is the geometric-mean radius (R^2 = q x'^2 + y'^2/q), caustics' `Re` is along the major axis, so `Re = R_sersic / sqrt(q)`. The SLSim table has u g r i z y since 2026-11-17: SkyPy's pipeline still runs with g r i z y (its kcorrect templates cannot give u above z ~ 4.09, and the catalogue reaches z ~ 4.8), and `make_slsim_lens_table.py` adds `mag_u` to the whole catalogue with SLSim's `ExtendedKCorrectTemplates` (zero flux below 600 A rest), which reproduces the catalogue's g to 1e-10 mag; no random numbers are drawn, so regenerating (SLSim 1cfe300b, seeds 1000-1299) gave the same 1,528 lenses (positions to 1e-12", delays to 1e-9 d; SLSim's own magnifications to 2e-4 in 4 systems). Lens u-g 1.04 median (-0.01 to 2.33), host 0.28 (0.03 to 1.87). `rebuild_lens` now also restores the shear centre and the convergence sheet.

**Target population: N. Arendse's (z_l, z_s, theta_E).** By the user's decision, drawn systems follow the joint (z_l, z_s, theta_E) of Nikki Arendse's lensed SN Ia catalogue (github.com/Nikki1510/lensed_supernova_simulator_tool, commit `bf197ac`; used with her permission per the project owner; the repository has no licence). `simulations/scripts/extract_arendse_redshifts.py` reads her `Baselinev3_0_{doubles,quads}.pkl` with an allow-list unpickler (only the pandas/numpy classes a DataFrame needs; an opcode scan found nothing else) into `data/lens_population/arendse_lensed_snia_zl_zs.csv` (10,000 rows). Her systems come from the Wojtak et al. (2019) joint sample (z_SN < 1.5, theta_E > 0.05") but she keeps only **detected** ones (peak-detectability check plus a multiplicity or magnification method), so the target carries her detection selection. Doubles and quads (5,000 each by construction) have the same distributions: z_l median 0.36 (5-95%: 0.10-0.81), z_s 0.87 (0.44-1.38), theta_E 0.57" (0.16-1.39"), corr(z_l, z_s) = 0.56. The underlying Wojtak et al. sample is not in her repository; the user has asked the authors for it (`target` can then point to it).
- **Method** (`lens_population.reweight_to_target`, `[lens.slsim] target` and `target_columns`): row probability x p_Arendse(x) / p_SLSim(x) with Gaussian KDEs, x = (z_l, z_s, log10 theta_E), theta_E matched to SLSim's SIE parameter (same lenstronomy convention as hers); rows outside her ranges get zero weight. Everything conditional on x stays SLSim's (sigma_v, mass shape, shear, lens and host light, the SN-rate weight within x).
- **Result** (`simulations/scripts/compare_z_populations.py`, figure `simulations/results/lens_population/z_comparison.png`): medians z_l 0.37, z_s 0.93, theta_E 0.58" against her 0.36, 0.87, 0.57"; effective sample 226 -> 109 of 1,528 rows. SLSim's 0.5" minimum image separation leaves almost no lenses below theta_E ~ 0.25", so her small-theta_E tail (5th percentile 0.16") cannot be reproduced.

**Approximations to remember.** The SN sits at the host centre (no offset within the host); p_det uses single-visit point-source depths, ignores Milky Way dust and lens/host light contamination, and treats dust at the band's effective wavelength; the 0.5" minimum separation is applied at SLSim's source position.

---

## 5. Tests and checks

### 5.1 Unit tests (`python -m pytest tests`: 21 pass)

| File | Tests | What they check |
|---|---|---|
| `test_config.py` | 2 | SALT2 and core-collapse configs load and layer over base |
| `test_lensed_snia.py` | 5 | `extends` chain merges in order and results dirs differ; G26x source ranges and globals; host dust dims blue more than red and leaves its input untouched; BayeSN and lensed runs drop bands outside coverage (no NaN left, no g band above z 0.41) and `lensed.t0 - source.t0 == time_delay` (fake survey) |
| `test_opsim.py` | 5 | base config points at the baseline file and URL; table loaded once and cached, time range matches visits; SALT2, BayeSN and core-collapse objects fall inside the footprint, have distinct positions, and `t0` inside the time span (uses the submodule's 100-visit test database) |
| `test_mw_dust.py` | 3 | enabled by default with Fitzpatrick R_V 3.1; simulating with and without dust leaves every other sampled parameter identical and dims r band by A/E(B-V) = 2.6 +/- 0.15; lensed images of one system share one E(B-V) |
| `test_imaging.py` | 6 | point sources conserve flux and sit at the right pixel (east is left); Sersic normalisation matches caustics numerically; rebuilt lens maps saved images back to the saved source and reproduces saved magnifications; stamps carry the light-curve flux per epoch, background-noise match to the light curves within 3%, and residual / sqrt(variance) has unit scatter (lensed and unlensed); rendering is reproducible |

### 5.2 Checks run during development (not in the test suite)

**Lensed pipeline**
- 5- and 20-system smoke runs, then the full 1000-system run (9 min): 2099 image light curves; images per system 950 doubles, 1 three-image, 49 quads; `t0 - source.t0 == time_delay` holds.
- 114 of 2099 images have no epochs; all 114 are explained by the observing window falling outside the survey (after correcting the survey end to `start + num_days - 1`; the first version of the check left 4 unexplained).
- Multiple-imaging cross-section scales as about 3.03 x Rein^2 (near pi x Rein^2 expected for this lens); delays rise with Einstein radius and with z_l / z_s (an earlier note in the notebook had the redshift direction wrong and was corrected).
- Lens and source parameter histograms match their priors; z_l < z_s for every system.

**BayeSN G26x**
- Unlensed 1000-SN run (4 s). Per-band survival matches the expected cut-offs: g kept for 551 of 1000 SNe, none above z = 0.402.
- Parameter histograms (theta, delta_M, A_V, R_V) match their input priors.
- The SALT2 `snia` path gives the same behaviour as before the changes.
- Notebook execution: both inspection notebooks run top to bottom with no errors. A first run downloaded a second set of LSST passbands into `notebooks/data/` because the passband path was relative to the working directory; fixed (now resolved from the repo root) and the stray folder deleted.

**OpSim**
- Small database: all classes run; sampled positions lie inside the footprint; `t0` within the span.
- Not yet done: any run on the full baseline (download incomplete).

**Milky Way dust**
- Simulated A/E(B-V): r 2.59 vs 2.57 expected, g 3.5-3.6 vs 3.70 expected (g differs a little because the SN spectrum weights the wide band toward its red end).
- SFD archive hash matches the one lightcurvelynx pins.

**Imaging**
- Rebuilt lens reproduces the saved image positions, `|mu|` and time delays exactly (checked on systems 0, 936, 578 before writing the code).
- caustics Sersic total flux is `q x 2 pi n Re^2 Ie e^b b^(-2n) Gamma(2n)` (numeric integration vs analytic for n = 1, q = 0.5 and n = 4, q = 0.7); normalisation in `imaging.py` accounts for the factor q.
- 100% of every SN image's flux lands inside the stamp at every epoch (both fake-survey test runs).
- A point-source fit on the image has background noise within 1.2% of the light curve's background error.
- Visual check: both SN images of a lensed system appear at their predicted positions in the difference image, with the delay visible in the light curves; lensed host magnification 3-5x.

**SLSim**
- Deflector draw (3000 deflectors) and `LensPop` runs summarised in section 4.7.
- Euclid Q1 catalogue statistics summarised in section 4.7.
- **Conversion test** (75 pilot lenses, including quads): for 48 candidate conventions (Einstein-radius scaling x position-angle sign and offset x shear signs), the SLSim image positions were back-traced through the caustics lens and compared with SLSim's saved source position. One convention matches every lens, with median error 2.4e-15", maximum 7.6e-13"; the next best has a median error of 6.5e-3" and matches 17% of lenses. With the convergence sheet removed the maximum error is 4.3e-2".
- With that convention, caustics reproduces SLSim's image magnifications (absolute values; caustics reports `|mu|`, SLSim signed) to a maximum relative difference of 9e-6, and time delays to a maximum of 2.6e-4 days.
- Pilot generator and weighting runs as described in section 4.7. The scripts have no unit tests yet.
- **Bright-system search** (`run_one_lensed_sn.py --min-snr 10 --min-images 2`, pilot table): 200 systems in 7.7 min; none reached the criteria. The brightest had one detected image (light-curve peak S/N 6.3; matched-filter S/N 4.8 in the best stamp): row 8, z_s = 0.84, z_l = 0.39, theta_E = 0.30", images 0.6" apart and blended at LSST seeing, 18 visits. The script writes per-visit contact sheets (`stamps_difference.png`, `stamps_science.png`) as well as `summary.png`.
- **End-to-end test** (`simulations/scripts/run_one_lensed_sn.py --seed 0`, pilot table, full OpSim baseline): OpSim loads in 23-39 s (1,808,677 visits); one system simulates in about 25-45 s and renders in about 1 s. The draw (row 3, a pre-fix row with zero shear) is an SN Ia at z_s = 1.30 behind a z_l = 0.70 lens (sigma_v 217 km/s, theta_E 0.50"), at RA 229.3, Dec -27.4 (MW E(B-V) 0.19), t0 near the survey start. caustics gives 2 images, |mu| = 2.69 and 0.46, delay 58.8 d; light curves have 8 and 12 epochs in i, z, y only (G26x drops g and r at that redshift), with peak S/N 1.6 and 0.9, so this SN is **not detectable**, as expected for most rate-weighted lensed SNe now that detectability is deferred. Stamps: 18 visits, galaxy light from the SLSim row (lens i about 20.9 with Re 1.22", host i about 24.1, host magnification 2.44), 100% of the SN flux in the stamps. The lens rebuilt for the images reproduces the simulated images to 5.6e-15" (positions), exactly (|mu|) and 1e-6 d (delays), including the shear centre and convergence sheet.

---

## 6. Placeholders and known limitations

- **Lens priors** in `config/lensed_snia.toml` are simple uniform ranges and carry no lensing-rate weighting. They are what SLSim's population will replace.
- **R_V bounds** (1.2-6.0) are a guess; check against the G26 paper, which has not been located.
- **No residual scatter (epsilon)** in BayeSN, so SN-to-SN variation is slightly too small.
- **G26x provenance**: unpublished in the public model repo; only the main YAML was used.
- **Galaxy light in images is a placeholder** (`[imaging.host]`, `[imaging.lens_galaxy]`): Sersic profiles, absolute r magnitude + distance modulus, fixed colours, no k-correction. The lens galaxy (r about 16-20) currently outshines the lensed host arcs. Geometry and blending are right; galaxy brightness and colour are not.
- **Instrument simplifications**: Gaussian PSF, OpSim rotator angle ignored, ideal PSF matching between template and science (the template has coadd noise, but no PSF-matching kernel).
- **Results on disk are from the fake survey.** `results/snia_bayesn` and `results/lensed_snia` predate OpSim and Milky Way dust. `results/snia` and `results/sn_cc` are the original runs. The lensed pickles predate the saved per-epoch conditions, so `run_images.py` needs a re-run of the simulation first.
- **Notebooks**: the lensed notebook's "images with no epochs" check assumes the fake survey's single window; with OpSim, seasonal gaps and uneven cadence also leave images unobserved and that cell needs rewriting. `inspect_snia_simulation.ipynb` has stale saved outputs (it was open in the editor when edited); re-run it with the "Python (jolteon)" kernel.
- **Milky Way dust** is applied to galaxy light in stamps only approximately (one effective wavelength per band).
- SLSim, lenstronomy and caustics conventions differ; the mapping used is validated for mass (section 4.7) and derived from the source code for light (Sersic size and e1 sign), but the light mapping has only been checked by eye.

---

## 7. Open items

The working to-do list, including new features (Rubin-like photometry, microlensing, millilensing), is [TODO.md](../TODO.md). The items below are kept for the record.

1. **Run SALT2, BayeSN, core-collapse and lensed on the full OpSim baseline** (the file is downloaded and verified); update the notebooks (survey-window check, add the E(B-V) distribution).
2. **Lens table.** Done for z_s 0.1-1.5 (300 realizations, 30 deg^2, `data/lens_population/slsim_lensed_snia_rates.csv`). The z_s > 1.5 stratum was stopped (it would get zero weight under the Arendse target). To smooth the reweighted distributions (effective sample 109), add realizations to this stratum with a new `--seed0` and recombine; to reach theta_E < 0.25", lower `--min-sep`.
3. **Pipeline for many systems.** `lensed_snia_slsim` works for one system. Before large runs: per-system caustics failures raise `RuntimeError` and would stop a batch (none seen yet), and the runtime per system with OpSim needs measuring.
4. **Detectability (deferred).** `add_detectability_weights.py` must be adapted to the combined table's columns before use; if its weights are applied, the pipeline must also use SLSim's source position (a fixed-position caustics subclass).
5. **Check the absolute lensed-SN rate** against the literature (the 2.4e-3 per deg^2 per year pilot value is on SLSim's rate-constant scale).
6. **Declare dependencies** in `pyproject.toml` and add a README (the file `pyproject.toml` points to does not exist).
7. **Commit the work** (nothing is committed; the submodule pointer has also moved to the new branch). `scripts/` and `data/lens_population/` are meant to be tracked.
