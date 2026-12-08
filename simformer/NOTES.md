# Lensed and unlensed SN Ia peak stamps, and Simformer inference: notes

What was simulated, what the network sees, how the network is built, and every decision made along the
way, with the reason for each. Started 2026-11-25; status as of 2026-11-26 02:00 CST. Background on the
underlying pipeline (lens population, caustics, BayeSN, OpSim, image rendering) is in
[simulations/DESIGN_NOTES.md](../simulations/DESIGN_NOTES.md); setup in [CLUSTER_SETUP.md](../CLUSTER_SETUP.md).

## 1. Goal

Infer, from a single near-peak visit per band of a transient, the number of SN images N and, per image,
its position, magnification and time delay, with calibrated posteriors (simulation-based inference).
The training set mixes strongly lensed SNe Ia (N = 2-4) with unlensed SNe Ia (N = 1), so the same
model also separates lensed from unlensed.

## 2. Simulations

### 2.1 Shared pipeline

| Component | Choice |
|---|---|
| SN Ia model | BayeSN G26x through sncosmo (`data/bayesn/BAYESN.G26x`); BayeSN's own population (theta ~ N(0,1), delta_M ~ N(0, SIGMA0), host A_V ~ Exp(TAUA), R_V truncated normal in [1.2, 6.0]); epsilon not sampled. Bands not covered at the SN's redshift (rest 2800-18500 A) are dropped. Phase range -10 to +85 rest-frame days. |
| Survey | Rubin OpSim baseline v5.3.7, 10 years, all six bands; sky position uniform over the footprint, t0 uniform over the survey. |
| Milky Way dust | SFD (1998) x 0.86, Fitzpatrick (1999), R_V = 3.1. |
| Light curves | lightcurvelynx (Jacob Hjortlund's fork, branch `feat/caustics_strong_lens_system`, commit e73aa8c2). |
| Stamps | 64 x 64 pixels at 0.2"/pixel (12.8"), north up / east left, nJy per pixel. Round Moffat PSF (beta = 4.765, FWHM = visit seeing). Noise: source + sky + read + dark. Template: noisy coadd of 20 visits per band, PSF FWHM = 20th percentile of the band's seeing. Difference = science - template convolved with a per-visit fitted matching kernel (15 x 15 pixels). |
| Microlensing | Off (the GPU library is not built yet). |

### 2.2 Lensed SNe Ia (`config/lensed_snia_slsim.toml`)

- Lens systems drawn from the SLSim galaxy-galaxy table (`data/lens_population/slsim_lensed_snia_rates.csv`)
  by SN Ia rate, reweighted to N. Arendse's (z_l, z_s, theta_E) distribution. SIE + external shear +
  convergence sheet; caustics solves the images for a source inside the multiple-imaging region.
  Unsolvable systems are dropped and logged.
- Lens and host light from the SLSim row (Sersic profiles, u-y magnitudes); the host is lensed by
  ray-tracing.
- Stamps are rendered centred on the lens.

### 2.3 Unlensed SNe Ia (`config/snia_bayesn_volumetric.toml`)

- Same BayeSN population, no lens. Redshifts follow the volumetric SN Ia rate,
  R(z) dV_c/dz / (1 + z), with R ∝ (1 + z)^1.5 up to z = 1 and ∝ (1 + z)^-0.5 beyond (PLAsTiCC-like;
  Dilday et al. 2010, Hounsell et al. 2018), on 0.01 ≤ z ≤ 1.05 (a 20,000-point grid,
  `models/snia.py: volumetric_redshift_sampler`).
- Host galaxy: placeholder Sersic (`[imaging.host]` in `config/base.toml`); stamps are rendered centred
  on the SN.
- Training targets: N = 1, |mu| = 1, no delay.

### 2.4 Selection: what is kept per system ("peak mode")

`run_images.py --mode peak`, `imaging.peak_stamps`:

1. **Brightest image** = the image with the largest |macro magnification| (with microlensing off, this
   is the image brightest at peak). Unlensed: the SN itself.
2. **Near-peak visits**: in each band, the visit where that image is brightest within ±5 rest-frame
   days of its t0 (BayeSN t0 = B-band peak), i.e. ±5(1 + z) observer-frame days.
3. **Cut**: the system passes if any selected visit has light-curve S/N ≥ 5, using the noisy flux
   (flux / fluxerr), as a detection would. The noise-free S/N is also stored (`snr_true`).
4. **Kept**: metadata for every system drawn (`metadata.parquet`, with a `passes` flag), and for passing
   systems the science, template and difference stamps of the selected visit in every band that has
   one, including bands below the cut (`peak_stamps.npz`). Each stamp also stores band, MJD,
   rest-frame phase, seeing, zero point, sky, template FWHM and noise, S/N, and the flux of every SN
   image.
5. Each stamp shows all SN images, not only the brightest.

### 2.5 Production runs

| Run | Shards | Systems per shard | Drawn | Pass rate | Passing | Output |
|---|---|---|---|---|---|---|
| Lensed, run 1 (2026-11-25) | 0-869 | 2,000 | 1,740,000 | 18.1% | 315,622 | `simulations/results/lensed_snia_slsim_peak/` |
| Lensed, run 2 (running) | 870-1424 | 2,000 | 1,110,000 | ~18% | ~200,000 expected | same |
| Unlensed (running) | 0-539 | 5,000 | 2,700,000 | ~12.4% | ~335,000 expected | `simulations/results/snia_bayesn_volumetric_peak/` |

- Seeds: lensed shard s uses seed s; unlensed shard s uses seed 1,000,000 + s. Checked: different seeds
  give disjoint draws and a repeated seed reproduces exactly.
- `global_system_id` = shard x systems-per-shard + system id, unique within each class (the two
  classes' ids overlap, so the class flag is part of the key).
- Lensed passing population (run 1): 89% doubles, 11% quads, rare triples; z_s median 0.75 (5-95%:
  0.37-1.09); median largest image separation 0.55" against ~0.8" seeing, so most are unresolved;
  99% of images within 2.3" of the lens; delays 2-130 days (5-95%), |mu| 0.004-370.
- Unlensed pilot (400 drawn, z up to 1.5): 43% have a visit within ±5 rest-frame days of peak (seasonal
  gaps, survey edges, footprint), and nothing above z = 1.0 passed; passing median z 0.61.
- Cost: lensed ~40 min per 2,000-system shard on one core (caustics dominates; ~95 min when 80 run
  per node); unlensed ~10 min per 5,000-object shard. Peak memory ~2.7 GB per shard.
- Running: `simulations/scripts/submit_peak_stamps.sh` (packs K shards per Slurm job; `SIM_CLASS`, `N_PER_SHARD`,
  `SEED_OFFSET`, `FIRST_SHARD`, `LAST_SHARD`; a shard with `metadata.parquet` is skipped, so resubmitting
  resumes).

## 3. Inputs to the network (`simformer.prepare`)

- **Crop**: 32 x 32 pixels (6.4") cut from the 64-pixel stamps, centred on the SN detection: the peak
  of the summed, Gaussian-smoothed (sigma 1.2 pixels) difference-image S/N over the system's bands,
  searched at least 8 pixels from the stamp edge. Both classes use this frame.
- **Channels**: 12 = (difference, template) x (u g r i z y), each asinh(stamp / sigma_sky) with
  sigma_sky = sqrt(sky_bg_e) x zp. Missing bands are zero.
- **Scalars**: 18 = (present, seeing, log10 sigma_sky) per band.
- **Targets theta** (15 tokens): images ordered by arrival time. Image 0: x, y, log10|mu|. Images 1-3:
  x, y, log10|mu|, log10 dt (days after image 0; floor 1e-3 d). Positions in arcsec east/north of the
  crop centre. Tokens of absent images are masked. Standardised per token with training-set
  mean and std.
- **N**: 1-4 (classes N - 1).
- **Augmentation**: random 90-degree rotations and mirror flips of the stamps with the same map applied
  to (x, y); checked in all 8 orientations against the brightest difference pixel.
- **Split**: the cache is shuffled once with a fixed seed (12345) so both classes are interleaved; the
  last n_test systems are the test set, the n_val before them validation.

## 4. Architecture (`src/jolteon_lightcurvelynx/simformer.py`)

A PyTorch re-implementation of Simformer (Gloeckler et al. 2024, "All-in-one simulation-based
inference").

- **Stamp encoder** -> 65 observation tokens (8 x 8 image tokens + 1 scalar token), width d = 256.
  Options:
  - `cnn`: three blocks of two 3x3 convolutions (32 -> 16 -> 8 pixels); 1.2M parameters.
  - `vit`: linear embedding of 4x4 patches (one convolution, kernel = stride = 4); 0.14M parameters.
  - `resnet`: two residual blocks per resolution (32, 16, 8); 2.9M parameters.
- **Parameter tokens**: value embedding + variable-id embedding + condition-flag embedding +
  noise-level embedding (Gaussian Fourier features of log sigma). Latent tokens are scaled by
  1 / sqrt(1 + sigma^2).
- **Transformer**: 6 pre-norm layers, 8 heads, over [observation tokens, parameter tokens]; outputs the
  noise on each parameter token. Absent image slots are removed via the key-padding mask.
- **Attention** options:
  - `dense`: all tokens attend to all.
  - `structured`: the paper's mask from the simulator's dependency graph (lens + source -> each image's
    parameters -> stamps). Observation tokens attend to everything; a parameter token attends to its
    own image slot and to the observation tokens, not to other images' tokens. Images still exchange
    information through the observation tokens. Checked: with one layer, moving image 2 changes image
    1's output by exactly 0 (structured) versus 0.011 (dense).
- **Diffusion**: variance-exploding, sigma from 1e-3 to 15, log-uniform in training; denoising
  score-matching loss on latent, present tokens. Sampling: reverse SDE with Euler-Maruyama, 256 steps.
- **All-in-one conditioning**: in half of the training batches a random subset (rate up to 70%) of the
  present parameter tokens is given clean, flagged as conditions. One network then gives
  p(theta_latent | stamps, theta_cond) for any split, e.g. delays given positions and |mu|.
- **N head**: a classifier on the mean-pooled observation tokens, trained jointly (loss weight 0.5).
  At inference, sample N (or take it as given) and then sample theta given N.
- **Training**: AdamW, lr 3e-4, weight decay 1e-4, 1,000-step warm-up, cosine decay, batch 512, bf16,
  gradient clipping at 1.0; the whole training set is held on the GPU.

## 5. Evaluation (`simformer/scripts/train_simformer.py evaluate`)

- Training curves; N confusion matrix and accuracy; P(true N) against image separation / seeing.
- Lensed versus unlensed: ROC from P(lensed) = 1 - P(N = 1): AUC, and TPR at FPR = 0.1% and 1%.
- Calibration on 500 lensed test systems (500 posterior samples each, true N given): empirical
  coverage against credible level for positions, log10|mu| and log10 dt; posterior median against
  truth; median 68% widths against the prior's.
- All-in-one check on 200 test doubles: width and coverage of p(dt | stamps) versus
  p(dt | stamps, true positions and |mu|).
- Example posteriors drawn on the stamps for a well-resolved, a typical and a poorly resolved system.
- Embedding space: pooled encoder features of the test set; PCA and UMAP coloured by class, N, z_s,
  separation/seeing and peak S/N; linear-probe (5-fold logistic regression) accuracy for lensed versus
  unlensed and for N.
- `compare`: one table (`compare.md`) across variants.

## 6. Results so far: proof of concept (2026-11-25, `simformer/results/poc/`)

Lensed only, 251,784 systems from 694 shards; stamps centred on the lens (before the detection crop);
CNN encoder, dense attention; 110 min (218k steps) on one RTX PRO 6000; 5,000 test systems.

| Metric | Value |
|---|---|
| N accuracy | 99.1% (doubles 4,441/4,454; quads 512/543; triples 3/3) |
| Coverage of 50% / 90% intervals | 53-55% / 92-93% (slightly conservative) |
| 68% width, first image position | ~0.10" (prior ~1.5") |
| 68% width, log10\|mu\| image 0 / image 1 | 0.06 / 0.34 dex (prior 0.33 / 1.4) |
| 68% width, log10 dt | 0.04-0.12 dex (prior 1.0-1.3) |
| dt given stamps / given stamps + true positions and \|mu\| | 0.11 / 0.002 dex |

Caveats:
- The 0.002 dex delay width given positions and |mu| shows that in these simulations the delay is
  almost fully determined by the positions and |mu|: every lens is SIE + shear + convergence, with no
  substructure. The tight delays from a single epoch partly reflect that the network has learned the
  lens model family the simulations use; there is no model mismatch yet.
- Faint images are poorly constrained: the brightest image is pinned down, but the fainter image's
  |mu| is broad and sometimes offset.
- With the lens at the stamp centre, those runs could not include unlensed SNe without a centring
  shortcut; fixed by the detection crop (section 7).

## 7. Decisions log

| # | Decision | Chosen | Alternatives considered | Why |
|---|---|---|---|---|
| 1 | Which visits to keep | Brightest image's brightest visit within the window, one per band | A single visit; all visits in a window | Keeps colour information, small output. (User.) |
| 2 | Definition of "brightest image" | Largest \|macro magnification\| | Brightest observed flux | Same thing without microlensing; independent of noise. |
| 3 | Peak window | ±5 rest-frame days of the image's t0 | ±10 days; closest visit, no window | (User.) Phase also stored, so it can be tightened later. |
| 4 | What "300k" counts | 300k systems passing S/N ≥ 5 | 300k drawn; 300k with any near-peak visit | (User.) Needed ~5.6x more draws than passes. |
| 5 | S/N used for the cut | Noisy flux / fluxerr | Noise-free S/N | What a detection would see; noise-free S/N kept too. |
| 6 | Bands kept for passing systems | Every band with a near-peak visit, including below the cut | Only bands with S/N ≥ 5 | Non-detections are information. |
| 7 | Shards and seeds | Seed = shard (lensed), 1,000,000 + shard (unlensed); pack 16-32 shards per Slurm job | One shard per job | The account runs at most 40 jobs at once. |
| 8 | SBI method | Simformer | NPE with a flow (zuko); sbi package | (User.) Arbitrary conditionals from one network. |
| 9 | Implementation | PyTorch re-implementation | mackelab's JAX repo; sbi's NPSE/FMPE | Simformer exists only as JAX research code, not in sbi (v0.27). PyTorch needed no new environment and supports image encoders. |
| 10 | Network inputs | Difference + template stamps, missing bands masked, per-band seeing and noise | Difference only; all three stamps | (User.) The template carries the lens light that constrains the lens model; science = difference + matched template is redundant. |
| 11 | Varying number of images | N classifier + Simformer given N, absent image slots masked | Fixed slots with a mask in one density; regression baseline | (User.) Clean ordering and no wasted capacity. |
| 12 | Parametrisation | Images ordered by arrival time; log10\|mu\|, log10 dt | Order by brightness; linear units | Unique labels (image 0 has dt = 0); \|mu\| spans 0.004-370 and dt 2-130+ days. |
| 13 | Crop | 32 x 32 pixels | Full 64 x 64 | 99% of images within 2.3"; 4x less memory and compute. |
| 14 | Augmentation | 8-fold rotations and flips with matching (x, y) | None | Exact symmetries (round PSF, isotropic population); verified. |
| 15 | Unlensed population | Volumetric SN Ia rate | Match the lensed z_s; keep uniform 0-0.7 | (User.) Realistic sample. Note: unlensed and lensed redshift distributions differ (passing medians ~0.61 versus 0.75). |
| 16 | Unlensed redshift cap | z ≤ 1.05 | 1.5; 1.2; 1.0 | (User.) Nothing above z = 1.0 passed in the pilot; the cap roughly halves the draws. |
| 17 | Stamp centring | Both classes cropped around the SN detection | Galaxy centre; as rendered (lens vs SN) | (User.) Rendered centring differs by class, which the network could exploit as a shortcut; detection centring is what an alert cutout does. |
| 18 | Unlensed targets | N = 1, \|mu\| = 1, no delay, position = SN offset from the detection | | (User.) |
| 19 | Posterior evaluation set | Lensed test systems only | All | \|mu\| = 1 exactly for unlensed, so rank-based coverage is degenerate; unlensed performance is measured by the N classifier and the ROC. |
| 20 | Architecture study | {dense, structured} x {cnn, vit, resnet} | Also data as joint tokens; N as a token | (User chose the mask and encoders.) The 2x3 grid separates the mask's effect from the encoder's. |
| 21 | Study budget | 120,000 steps each, batch 512, same data and split, all on L40S GPUs | Equal wall time | Every variant sees the same data; wall time is logged, since the encoders differ ~20x in size. |
| 22 | Microlensing | Off | | The library is not built yet. |
| 23 | Architecture study outcome (2026-11-30) | Dense attention + ResNet encoder | Structured mask; CNN; ViT | ResNet best on every metric; the structured mask never lowered the validation loss; the ViT patch embedding lost 4-7 points of N accuracy. See section 11. |
| 24 | Selection (2026-12-01) | First difference-image detection, Rubin-alert-like | Near-peak S/N cut (sections 2.4-2.5) | (User.) A detection-triggered sample is what Rubin delivers. |
| 25 | Detection definition | PSF matched filter on the rendered difference image, >= 5 sigma, within 1 FWHM of an SN image | Light-curve S/N per image; summed-flux S/N | (User.) Handles blends as Rubin does; galaxy subtraction residuals elsewhere don't count as the SN. |
| 26 | Stamps per alert | Triggering visit + each other band's first visit within 5 days after it | Trigger only; trigger + light-curve history | (User.) Adds colour while staying close to one alert. |
| 27 | Unlensed hosts | SkyPy catalogue from the same SLSim pipeline, resampled ∝ M*^0.74, drawn within dz < 0.05, moved to the SN's z | Reuse the 1,528 lens-table hosts | (User.) Same galaxy model as the lensed hosts, without repeating each host ~200 times. |
| 28 | SN position in the host | Follows the host's own Sersic index (both classes) | Exponential disk for all | Consistent with each host's light profile. |
| 29 | Lensed hosts | Catalogue host at z_s (same catalogue model, extended to z = 1.6); SLSim lens galaxy kept | SLSim table host | (User.) The table has 1,528 hosts repeated across ~500k systems, and the lens selection depends on the source galaxy only through z_s. |

## 8. Status (2026-11-26 02:00 CST) and how to run

- Lensed run 2: 35 jobs running (Slurm array 12751364).
- Unlensed: 520 of 540 shards done (array 12751575).
- Study chain (`simformer/scripts/submit_simformer_study.sh 12751364:12751575`), waiting on the simulations:
  prepare 12751773 -> six GPU jobs 12751774-12751779 (scavenger, L40S; these can be pre-empted and do
  not yet resume from a checkpoint) -> compare 12751780.
- Outputs: `simformer/results/study/<variant>/` (model.pt, training.png, n_classifier.png,
  calibration.png, all_in_one.png, examples.png, embedding.png, embedding.npz, summary.json) and
  `simformer/results/study/compare.md`.

```bash
# simulations (one class; packs 16 shards per job)
sbatch --array=0-34 --cpus-per-task=16 --mem=64G \
  --export=ALL,SHARDS_PER_TASK=16,FIRST_SHARD=870,LAST_SHARD=1424 simulations/scripts/submit_peak_stamps.sh
# network
python simformer/scripts/train_simformer.py prepare --shards simulations/results/lensed_snia_slsim_peak simulations/results/snia_bayesn_volumetric_peak --out simformer/results/study/data.npz
python simformer/scripts/train_simformer.py train --data simformer/results/study/data.npz --out simformer/results/study --tag structured_vit --encoder vit --attention structured --max-steps 120000
python simformer/scripts/train_simformer.py evaluate --data simformer/results/study/data.npz --out simformer/results/study --tag structured_vit
python simformer/scripts/train_simformer.py compare --out simformer/results/study --tags dense_cnn structured_cnn dense_vit structured_vit dense_resnet structured_resnet
```

Cluster notes: run anything heavy through `sbatch`. Claude's shell is inside the VS Code (code-server)
Slurm job, so `srun` from it creates steps inside that job (4 tasks) instead of a new job.

## 9. Open questions and next steps

To do next time (tracked in [TODO.md](../TODO.md), "Next time: peak-stamp dataset and Simformer"):
- S/N cut on the first light-curve point with S/N > 5, instead of near peak.
- Realistic unlensed host galaxies, matching the lensed hosts' SLSim population.
- Microlensing.
- Millilensing.

Other open questions:

- Beyond millilensing, other mass profiles, so the network cannot rely on the simulator's lens
  family; until then, single-epoch delay constraints are optimistic.
- Use multiple epochs (light curves), so delays come from timing and not only from geometry.
- Whether the unlensed and lensed redshift distributions should be matched for a fair classifier
  comparison (currently both are "natural": SN-rate-weighted lenses versus volumetric unlensed).
- Variants not yet tried: observations as joint tokens; N as a token inside the Simformer.
- Checkpoint resume for pre-emptible GPU jobs.

## 11. Architecture study results (2026-11-26, `simformer/results/study/`)

844,083 systems (516,506 lensed, 327,577 unlensed), detection-centred crops, peak-mode selection;
120,000 steps each on one L40S; 10,000 test systems.

| Variant | Val loss | N accuracy | Lensed AUC | Worst coverage error | 68% x,y | 68% log10\|mu\| image 0 | 68% log10 dt | Train time |
|---|---|---|---|---|---|---|---|---|
| dense ResNet | 0.285 | 99.37% | 1.0000 | 0.011 | 0.102" | 0.076 | 0.130 | 169 min |
| structured ResNet | 0.304 | 99.33% | 1.0000 | 0.021 | 0.103" | 0.082 | 0.139 | 176 min |
| dense CNN | 0.301 | 99.29% | 1.0000 | 0.027 | 0.105" | 0.087 | 0.144 | 113 min |
| structured CNN | 0.310 | 99.32% | 1.0000 | 0.013 | 0.104" | 0.090 | 0.142 | 119 min |
| dense ViT | 0.340 | 95.76% | 0.9987 | 0.025 | 0.125" | 0.133 | 0.206 | 78 min |
| structured ViT | 0.349 | 95.63% | 0.9987 | 0.034 | 0.123" | 0.133 | 0.207 | 84 min |

The lensed-vs-unlensed AUC of 1.0000 is almost certainly a shortcut. The classes form separate
clusters in the encoder features even for unresolved lenses (sep/seeing < 1), and a linear probe
separates them 99.6% of the time. Likely causes:
- Galaxy light in the template channels: SLSim lens galaxies and hosts versus placeholder unlensed
  hosts. This led to the catalogue hosts below.
- Different redshift distributions.
- Few distinct lensed hosts (see the lensed-host item in TODO.md).

## 12. Alert selection and catalogue hosts (2026-12-01)

- **Hosts** (`data/host_population/skypy_sn_hosts.csv`): 8 SkyPy realizations of 0.1 deg^2 (seeds
  60000+), galaxies with 0.005 < z < 1.15 resampled with replacement ∝ M*^0.74: 160,000 rows, 61,156
  distinct galaxies. Checked against the lensed hosts weighted by `prob`: at z 0.7-0.9 the median Re
  is 0.38" in both and the median log M* is 10.63 versus 10.37 (lensed effective sample ~22).
- **Lensed hosts** also come from the catalogue, drawn at z_s
  (`data/host_population/skypy_sn_hosts_z1.6.csv`: same seeds, z up to 1.6, since lensed z_s reach 1.5 and 65%
  of the draw probability is above z = 1.15; 240,000 rows, 100,073 distinct galaxies). Check on 150
  systems: every host within |dz| <= 0.05, host magnification 1.1-4.1 (5-95%), detection unchanged
  (25%). The unlensed run uses the z <= 1.15 file, which covers its z <= 1.05.
- **Alert selection** (`imaging.alert_stamps`). Test on 150 systems of one shard per class:

| | Unlensed | Lensed |
|---|---|---|
| Detected | 11% | 25% |
| Trigger S/N, median | 5.7 | 7.0 |
| Trigger rest-frame phase, 5 / 50 / 95% | -8.3 / -2.1 / +10.6 d | -9.0 / -3.7 / +23.4 d |
| Bands per alert | 1-4 (mostly 1-2) | 1-4 (mostly 1-2) |
| Time per system | 0.23 s | 0.16 s |

  The image trigger usually falls on the light curve's first S/N >= 5 point (median difference 0 d).
  Galaxy subtraction residuals reach 5-10 sigma elsewhere in about 5% of trigger stamps; they are
  recorded (`max_snr_elsewhere`) but do not trigger.
- **Run** (2026-12-01): all 1,425 lensed and 540 unlensed shards in alert mode from the saved light
  curves (arrays 12880183 lensed, with catalogue hosts; 12878866 unlensed). Result: lensed 750,911 of
  2,850,000 detected (26.3%); unlensed 475,543 of 2,700,000 (17.6%).
- **Retrain** (queued 2026-12-01; `simformer/results/alert/`): `prepare --selection alert` (crop on the
  detection, 30 scalars: present, seeing, log10 sigma_sky, is_trigger, days_after_trigger per band) ->
  dense ResNet, and the same with template channels zeroed (`--no-template`), the shortcut check; 120,000
  steps each on RTX PRO 6000 GPUs (~30 GB of stamps on the GPU) -> `compare.md`.
  Jobs: prepare 12888845, dense_resnet 12888846, dense_resnet_diffonly 12888847, compare 12888848.

## 10. Code (uncommitted as of this note)

| File | What |
|---|---|
| `run_sim.py` | `--n-samples`, `--seed`, `--out` |
| `run_images.py` | `--mode peak` (`--half-window`, `--min-snr`, `--id-offset`, `--results-dir`) |
| `src/jolteon_lightcurvelynx/imaging.py` | `brightest_epochs`, `peak_stamps` (lensed and unlensed), subset rendering |
| `src/jolteon_lightcurvelynx/models/snia.py` | `volumetric_rate_weights`, `volumetric_redshift_sampler` |
| `config/snia_bayesn_volumetric.toml` | unlensed population |
| `simulations/scripts/submit_peak_stamps.sh` | sharded simulation jobs |
| `src/jolteon_lightcurvelynx/simformer.py` | data preparation, encoders, mask, model, sampler |
| `simformer/scripts/train_simformer.py` | prepare / train / evaluate / compare |
| `simformer/scripts/submit_simformer_study.sh` | the study chain |
| `tests/test_imaging.py` | subset rendering and peak selection tests |

## 13. Core-collapse SNe (2026-12-01/02)

- **Population** (`config/sn_cc_v19_volumetric.toml`, `models/core_collapse.py`): Vincenzi et al. (2021) Baseline,
  checked against the paper's text: V19 templates *not* corrected for host dust and no extra host extinction;
  Gaussian R-band (Vega) luminosity functions from their Table 5 (II -15.97 (1.31), IIn -17.90 (0.95), IIb
  -16.69 (1.38), Ib -16.07 (1.34), Ic -16.75 (0.97), Ic-BL -16.79 (0.95), the "Ic/Ic-pec/Ic-BL" row); subtype
  fractions from Shivvers et al. (2017) Table 3 (II 0.649, IIn 0.047, IIb 0.109, Ib 0.108, Ic 0.075, Ic-BL
  0.011; from a summary of the paper, internally consistent); rate ∝ Madau & Dickinson (2014) SFR; z 0.01-1.5.
  One sncosmo source (`V19MixtureSource`) switches template per object; zero flux outside each template's phase
  range. Hosts: blue catalogue galaxies ∝ M* (user's choice; V21 uses M*^0.36 Ibc / M*^0.16 II).
- **Lensed** (`config/lensed_cc_slsim.toml`, class `lensed_cc_slsim`): SLSim table rows reweighted from the SN Ia
  rate to the CC rate at z_s (`source_rate = "cc"`, `data/lens_population/snia_rate_om10.csv`); no Arendse
  reweighting; z_s <= 1.5.
- **Bugs found in pilots**: (1) the time extrapolation invented pre-explosion light (21% of alerts); (2) the
  wrapper reads a source's phase range before setting its parameters, so per-template ranges were the previous
  object's (8% of alerts). Both fixed; pilot outputs kept in `simulations/results/pilots/cc_pilot_v1_extrapolated/`,
  `simulations/results/pilots/cc_pilot_v2_phase_range_bug/`.
- **Pilots (fixed)**: unlensed 168 / 20,000 alerts (0.84%), median z 0.37; lensed 268 / 20,000 (1.34%), median
  z_s 1.05, 31% quads. Alerts are dominated by the bright tail (IIn alert 15x as often as II).
- **Magnification-restricted source draw** (`[lens.mu_threshold]`, `DroppingCausticsStrongLensSystem(mu_req)`,
  thinning by f_mu in `simformer._prepare_shard`): implemented and working, but per system it was slower than
  the plain draw, so it is switched off (user, 2026-12-02); code kept behind the flag.
- **Full run** (2026-12-02, ~300k alerts per class): unlensed shards 4-7139 x 5,000 (array 12896542,
  seeds 3,000,000 + shard); lensed shards 10-11209 x 2,000 (array 12896543, seeds 2,000,000 + shard).
  ~49 MB per shard (45 MB light curves) -> ~0.9 TB in total, kept on scratch: results/{sn_cc_v19_volumetric,lensed_cc_slsim}_peak
  are symlinks to /scratch/aadyaa2/jolteon_results/ (10 TB quota; scratch is purged, so copy back what must be kept).
  Resubmitted after the move: unlensed 12896612, lensed 12896613 (12896542/3 cancelled). Scratch purges files
  not accessed for ~30 days (daily). Job 12896738 (after both arrays) copies alert_metadata.parquet +
  alert_stamps.npz to simulations/results/cc_alerts/<class>_peak/shard_*/ on /projects (light curves stay on scratch).
  Use those folders as prepare --shards roots.

## 14. Class balance and galaxy light profiles (2026-12-02)

- **Balanced training** (`train_simformer.py train --balance`): batches draw N = 1, N = 2 and N >= 3 equally
  (alert set: 39 / 52 / 9 %). P(N | x) is shifted back to the simulated prior in `evaluate` (`n_prob`,
  `n_group_frac` saved in the checkpoint); the uncorrected numbers are `n_accuracy_balanced_prior` /
  `n_recall_balanced_prior`. p(theta | x, N) is unaffected. Run: `simformer/results/alert/dense_resnet_balanced`.
- **Light profiles** (`[imaging.profile]`, `imaging.draw_shape`; `run_images.py --galaxy-profile`): sersic,
  bulge_disk, clumpy, real (HST/COSMOS 23.5 sample in `data/cosmos_real/`, cleaned cutouts packed in
  `pack_23.5/`), mix. Lens and host both; achromatic; centre, flux, Re and angle kept. Outputs sit beside the
  Sersic ones with a suffix (`alert_metadata_<profile>.parquet`); nothing existing is rewritten.
- **Compact-galaxy sampling bug (pre-existing), fixed 2026-12-02:** galaxies with Re below a 0.04" sub-pixel were
  point-sampled, giving ~0.5-3x their flux (~10% of hosts). `[imaging] compact_supersample = 8` is now the default.
  All CC alert files (unlensed and lensed) were re-imaged with it, overwriting the old ones (user's request;
  `REDO_TAG=supersample8` markers, jobs in `simulations/results/job_lists/cc_reimage_jobs.txt`), then copied to `simulations/results/cc_alerts/`.
  SN Ia alert/peak files made before this date still have the bug; the profile study re-renders them (suffixed).
- `imaging.py` was broken 13:46-14:08 on 2026-12-02 (draw_galaxy/mw_transmission deleted by an edit): 319 lensed
  CC shards failed at imaging (light curves intact); covered by the CC re-imaging.
- **Prepare order** is now a hash of (class, global_system_id), so the held-out tail is (nearly) the same
  systems in every profile's cache. Study: `simformer/results/profiles/<profile>/`, cross-evaluations in
  `<profile>/dense_resnet_balanced/on_<other>/`, table `simformer/results/profiles/compare.md`; job ids in
  `simulations/results/job_lists/profile_{imaging,training}_jobs.txt`.

## 15. SN Ia flux fix, Ia + CC training, COSMOS-heavy mix (2026-12-03)

- **Results of §14** (`simformer/results/alert/compare.md`, `simformer/results/profiles/compare.md`): balancing did not
  raise quad recall (728 / 856 quads called N = 4 with and without it; 113-116 called doubles), and cost N = 1 / 2
  accuracy and TPR at FPR = 1e-3 (0.971 -> 0.909), so the default stays unbalanced. Single-profile models break on
  other profiles (TPR@1e-3 down to 0.01-0.15, coverage errors up to 0.16); the mix model holds (N acc 0.94-0.96,
  TPR 0.69-0.93, coverage error <= 0.023). COSMOS ("real") is the hardest test set for every model.
- **SN Ia flux fix** (user's request, overwriting): the profile study's `alert_*_sersic` files are the default
  rendering with `compact_supersample = 8`; checked identical to a fresh default re-render on shard 100 of each
  class (`simulations/results/maintenance/verify_ia_supersample/`, job 12951882). `simulations/results/maintenance/ia_apply_supersample.sh` copies them over
  `alert_stamps.npz` / `alert_metadata.parquet` in all 1,965 SN Ia shards and marks `alert_metadata.parquet.supersample8`.
  Peak-mode files (`metadata.parquet`, `peak_stamps.npz`) still have the bug (not used since the alert switch).
  `simformer/results/alert/data.npz` and its models were built from the old (buggy) files.
- **Ia + CC** (`simformer/results/alert_cc/`): Sersic, the four alert roots (SN Ia + `simulations/results/cc_alerts/*`), default
  `dense_resnet` (unbalanced), n_test 15,000, n_val 15,000. The cache has a `cc` flag (`source.cc_subtype` column);
  CC hash keys are salted (CC ids repeat the Ia ids) and Ia keys unchanged, so the Ia systems of the held-out tail
  include the whole Ia-only held-out tail. Baseline `dense_resnet_ia_only`: same recipe on the fixed-flux Ia cache
  (`simformer/results/profiles/sersic/data.npz`, n_test 15,000, n_val 10,000). Cross-evaluations on the same systems:
  `dense_resnet/on_ia` (Ia+CC model, Ia test set) and `dense_resnet_ia_only/on_ia_cc` (Ia model facing CC);
  `evaluate` reports `by_type` (Ia / CC) on caches with `cc`. Table: `compare_ia_vs_cc.md`. Jobs: `simulations/results/job_lists/cc_training_jobs.txt`.
- **COSMOS-heavy mix** (`[imaging.profile] mix_real`: real 0.5, sersic / bulge_disk / clumpy 1/6 each; kind
  "mix_real", files `*_mix_real.*`): imaged on all SN Ia shards (SN Ia only).
- **Profile study redone unbalanced** (user, 2026-12-03): every profile (sersic, bulge_disk, clumpy, real, mix,
  mix_real) trains the original `dense_resnet` (no `--balance`; n_test 10,000, n_val 5,000) in
  `simformer/results/profiles/<profile>/dense_resnet/`, each cross-evaluated on all six caches (`on_<profile>`); table
  `simformer/results/profiles/compare_unbalanced.md`. Nothing of the balanced study is rewritten (user: don't overwrite
  previous studies): `dense_resnet_balanced/` and its table `compare.md` stay; the balanced mix_real jobs were
  cancelled before training.
- **Results (2026-12-04).** SN Ia fix: all 1,965 shards replaced and marked. Ia + CC cache: 1,837,180 systems
  (1,059,136 lensed), test 15,000 (9,996 Ia, 5,004 CC). On the same Ia test systems: Ia-only N acc 0.981, TPR@1e-3
  0.983; Ia + CC model 0.974, 0.941. On CC: the Ia-only model calls unlensed CC unlensed (N = 1 recall 0.990, so CC
  does not fake lenses) but misses lensed CC (N = 2 recall 0.655, N = 4 0.386, TPR@1e-3 0.566); the Ia + CC model
  recovers them (0.933, 0.738, 0.915). Unbalanced profile study (`compare_unbalanced.md`): same pattern as the
  balanced one, with higher in-domain numbers (sersic TPR@1e-3 0.982 vs 0.916). mix_real vs mix is a wash (on real:
  N acc 0.951 vs 0.944, TPR 0.807 vs 0.799; elsewhere within ~0.01 either way): more COSMOS weight did not help.
- **480k-step retrain** (2026-12-04): 120k-step val losses were still falling (no train/val gap; cosine LR had reached 0), so every model of this round is retrained at 480k steps, tag `dense_resnet_480k` (120k runs kept); tables `compare_ia_vs_cc_480k.md`, `compare_unbalanced_480k.md`.
  Result (2026-12-05): Ia + CC gains everywhere (N acc 0.960 -> 0.969, TPR@1e-3 0.945 -> 0.979; quads found Ia 0.88 -> 0.91,
  CC 0.74 -> 0.79; 68% widths logmu0 0.161 -> 0.126, logdt1 0.294 -> 0.246); val loss flat from ~420k, val_n flat from ~240k.
  Profile models (1.2M systems): posteriors ~15-25% narrower in-domain, N accuracy unchanged, single-profile models
  generalise worse to other profiles (overfitting their profile), mix / mix_real about unchanged off-domain with
  slightly worse calibration (max coverage error 0.037 -> 0.049); real's TPR@1e-3 0.86 -> 0.56 comes from a handful of
  unlensed systems called lensed with high confidence (13 vs 5 called quads; AUC 0.9986 -> 0.9973).

## 16. Relative magnifications and a linear-flux channel (2026-12-07)

- `train --mu-param relative` (`simformer.relative_mu`, `Simformer.token_on`): magnification tokens of images k >= 1 are
  log10 |mu_k / mu_0| (image 0 = first to arrive, as for the delays); the absolute log10 |mu_0| token is switched off
  (not attended to, trained on or sampled). Applied when the cache is loaded, so existing caches serve; the default
  (`absolute`) leaves older models unchanged. Reason: the network never sees z, so |mu_0| is degenerate with distance and
  the SN's luminosity (CC especially); flux ratios are what a cutout measures.
- `train --linear-flux`: one more input channel per band, the difference stamp linear in sky sigma, recovered as
  sinh of the stored asinh(diff / sigma) (float16: ~0.1-1%), clipped at +-1000 sigma, / 30 (`LIN_CLIP`, `LIN_SCALE`).
  asinh compresses the bright pixels that carry the flux ratios.
- Smoke test `simulations/results/maintenance/smoke_relmu/` (job 13055813): conversion checked, train/evaluate/compare run, old checkpoint
  evaluates. Runs (Ia + CC cache, 480k steps): `dense_resnet_480k_relmu`, `dense_resnet_480k_relmu_linflux`;
  table `simformer/results/alert_cc/compare_relmu.md` with `dense_resnet_480k` (absolute). The absolute model's implied
  ratio (logmu1 - logmu0 samples) on the same posterior test systems gives the like-for-like comparison.

## 17. Clumpy profile dropped (2026-12-07)

- User: drop clumpy (one clump can carry most of the clump light and look like a separate galaxy). New weight table
  `[imaging.profile] mix3` = sersic / bulge_disk / real, 1/3 each (`--galaxy-profile mix3`), the mix for future work;
  `mix` and `mix_real` keep their definitions (their files include clumpy galaxies). In `mix*`, lens and host each draw
  a profile independently; each profile has a lens version (early type) and a host version (star-forming).
- Replicable clumpy outputs removed after a re-render of shard 100 (lensed, unlensed) reproduced them exactly
  (`simulations/results/maintenance/verify_clumpy_rerender/`): the `alert_*_clumpy` files of the SN Ia shards (114 GB) and
  `simformer/results/profiles/clumpy/data.npz`. Clumpy models, cross-evaluations and tables are kept.
- **Sersic lens + COSMOS host** (2026-12-07, user): `[imaging.profile.roles] lens_sersic_host_real` fixes the profile per
  role (lens: single Sersic; host: real COSMOS late type; unlensed systems get the COSMOS host). SN Ia shards imaged
  with `PROFILE=lens_sersic_host_real` (arrays 13056168 lensed, 13056169 unlensed) -> `*_lens_sersic_host_real.*` files.
  Its host draws match the `real` profile's (same shape generator, and a Sersic lens draws nothing), so it differs
  from `real` only in the lens light. Copying the CC light curves off /scratch is deferred (user).

## 18. Microlensing and millilensing (2026-12-07)

- Targets stay the smooth macro model (SIE + shear): microlensing (and later subhalos) perturb only the observations.
- Microlensing library rebuild (kappa_star float32 fix in `make_microlensing_library.py`): 430 cells on the caps-gpu
  H100s (job 13056218), combined by 13056219 -> `data/microlensing/library.npz`. Next: a ~20-shard lensed SN Ia
  pilot with `[microlensing] enabled = true` (new simulation, since the light curves change), then all lensed SN Ia.
- Millilensing on hold (user consulting an expert); see TODO.md feature 3 for what was decided and found.
- Library built 2026-12-07 (430 cells x 1,000 tracks x 40 radii, 69 MB). <mu>_map / mu_macro median 0.989; 87 cells off by
  > 10% (0.56-1.37, mostly near-critical / high kappa: a 20 theta_* map misses the macro mean), harmless because each
  track is normalised by its own map mean. Pilot: `config/lensed_snia_slsim_micro.toml` (extends lensed_snia_slsim,
  `[microlensing] enabled = true`), shards 0-19 with the same seeds as `lensed_snia_slsim_peak` shards 0-19, alert mode,
  job 13057159 -> `simulations/results/lensed_snia_slsim_micro_peak/`. Check: same systems drawn, per-image microlensing amplitude vs
  radius and image type, alert rate and N distribution with / without microlensing.
- Pilot results (`simulations/results/microlensing_pilot/check.{py,log}`; baseline = sersic alert files, flux fix on):
  - Same systems, images, t0, z and visits in all 20 shards; every image got a library cell.
  - Per-image flux factor near peak: mean 0.995 (tracks average to 1), median 0.80, 72% dimmed, 5-95% range 0.33-2.39;
    89% shifted by > 0.1 mag. Saddles median 0.73 vs minima 0.82; wider with kappa_star / kappa. Radius at peak
    ~0.03 theta_* (point-source-like regime), so the factor barely moves with phase (median 0.78 -> 0.82 by +60 d)
    and is the same in every band: radius_power = -0.5 gives essentially no chromaticity at these radii.
  - Alerts: 9,058 pass both, 904 only with microlensing, 1,531 only without (net -5.9%). Doubles 0.245 -> 0.229,
    quads 0.566 -> 0.560. Systems passing both: trigger S/N median 7.91 -> 7.59, same trigger visit for 78%.
- **Full SN Ia run** (2026-12-07): shards 20-1424, job 13061471. **CC** (2026-12-07): `config/lensed_cc_slsim_micro.toml`
  (t_rise 12: V19 phase 0 is the peak, templates start at a median -10 (II) to -20 (Ib) rest days; else as SN Ia), same
  seeds as `lensed_cc_slsim_peak`; pilot shards 0-19 (13063710), full shards 20-11209 (13063712, afterok pilot) ->
  `simulations/results/lensed_cc_slsim_micro_peak` (symlink to /scratch, ~550 GB, purge risk). Check: `check.py lensed_cc_slsim`.
- **CC pilot** (`simulations/results/microlensing_pilot/check_cc.log`; the full run started on afterok before this check, and it passed):
  same systems; per-image factor near peak median 0.81, mean 1.005, 5-95% 0.35-2.37 (as SN Ia); radius at peak ~0.02
  theta_*; grey across u-y. Alerts: 424 both, 133 micro only, 126 no-micro only (net +1%, vs -6% for SN Ia: CC alerts
  are a ~1% tail of a steep population, so up-scattering from below the threshold balances the losses; small numbers).
- **SN Ia full run done** (last task ended 2026-12-07T18:49:29): all 1,425 shards have alert files.

## 19. Relative magnifications: results (2026-12-07)

`simformer/results/alert_cc/compare_relmu.md`; like-for-like on the same 500 posterior test systems (absolute model's
samples of logmu_k - logmu0): 68% width of log10|mu1/mu0| 0.458 (absolute) / 0.451 (relmu) / 0.449 (+linflux), 68%
coverage 0.69 / 0.70 / 0.71; quads' mu2, mu3 within noise (n = 109). Prior width 1.59. So inferring the ratio directly
does not tighten it; delays slightly narrower (logdt1 0.246 / 0.233 / 0.226). N accuracy, AUC, TPR@1e-3 unchanged
(linflux 0.974 vs 0.979-0.981). Val losses are not comparable (different token sets).

## 20. Faster training (2026-12-08)

`train --compile` (torch.compile of the loss, fused AdamW), `--ema` (weight average, saved as `model`; raw weights in
`model_raw` for resuming), `--schedule wsd` (flat lr, cosine decay over the last 20%). On the RTX PRO 6000, compile
gives ~2,050 steps/min vs ~1,340 (1.5x): 120k steps in ~58 min. Table `simformer/results/alert_cc/compare_fast.md`
(Ia + CC, absolute mu, all with compile + EMA 0.999): at 120k steps, lr 1e-3 + wsd reaches the 480k (lr 3e-4) model's
classification (N acc 0.968 vs 0.969, TPR@1e-3 0.971 vs 0.979, AUC 0.9998) with posteriors 5-8% wider (logmu0 0.134
vs 0.126, logdt1 0.265 vs 0.246; val loss 0.281 vs 0.257); lr 6e-4 cosine was worse than lr 1e-3 (0.304). The old
120k run (lr 3e-4): val loss 0.324, logdt1 0.294.
