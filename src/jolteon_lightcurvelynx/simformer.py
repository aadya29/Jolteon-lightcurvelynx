"""Simformer (Gloeckler et al. 2024, "All-in-one simulation-based inference") for lensed SN images.

PyTorch re-implementation, proof of concept. Infers the number of SN images N and, per image, its
position, magnification and time delay from the near-peak stamps of ``run_images.py --mode peak``.

- **Data** (``prepare``): lensed (SLSim) and unlensed (N = 1, |mu| = 1, no delay) shards. Per passing
  system, the difference and template stamps of each band (u g r i z y; missing bands zero, with a
  presence flag), cropped to ``CROP`` pixels around the SN detection (peak of the summed, smoothed
  difference S/N, as an alert cutout) so both classes share one frame, and scaled as
  asinh(stamp / sigma_sky); per band, presence, seeing and log sigma_sky as scalars.
- **Parameters** theta: images ordered by arrival time (image 0 first, delay 0). Per image k:
  x_k, y_k (arcsec east/north of the crop centre), log10 |mu_k|, and for k >= 1 log10 dt_k (days).
  ``N_SLOTS`` = 4 images -> ``N_THETA`` = 15 tokens; tokens of absent images are masked out of the
  attention and the loss. ``mu_param = "relative"`` (``relative_mu``): the magnification tokens of images
  k >= 1 hold log10 |mu_k / mu_0| (image 0 = first to arrive, the delay reference too) and the absolute
  log10 |mu_0| token is switched off (never attended to, trained on or sampled).
- **Model**: a CNN turns the stamps into 64 patch tokens plus one token for the scalars. Each theta
  token is value + variable-id embedding + condition-flag embedding + noise-level embedding. A
  transformer over [observation tokens, theta tokens] predicts the noise added to the latent theta
  tokens (variance-exploding diffusion, denoising score matching). During training a random subset of
  theta tokens is given clean, as conditions, so one network gives p(theta_latent | x, theta_cond)
  for any split: Simformer's "all-in-one" property. ``attention``: dense, or ``structured`` (the
  paper's mask from the dependency graph; ``structured_attention_mask``). ``encoder``: cnn, vit
  (linear 4x4 patch embedding) or resnet (``StampEncoder``).
- **N** comes from a classifier head on the pooled CNN tokens; theta is then sampled given N.
"""

from __future__ import annotations

import glob
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BANDS = "ugrizy"
CROP = 32  # pixels (0.2"/pixel -> 6.4" across); 99% of images lie within 2.3" of the lens
N_SLOTS = 4
N_THETA = 3 + 4 * (N_SLOTS - 1)  # x, y, log mu per image; log dt for images 1..3
N_CLASSES = N_SLOTS  # N = 1..4 -> class N - 1
PIXEL_SCALE = 0.2


def theta_names() -> list[str]:
    names = ["x0", "y0", "logmu0"]
    for k in range(1, N_SLOTS):
        names += [f"x{k}", f"y{k}", f"logmu{k}", f"logdt{k}"]
    return names


def token_slot() -> np.ndarray:
    """Image slot of each theta token."""
    return np.array([0, 0, 0] + [k for k in range(1, N_SLOTS) for _ in range(4)])


def token_kind() -> np.ndarray:
    """0 = x, 1 = y, 2 = log mu, 3 = log dt, per theta token."""
    return np.array([0, 1, 2] + [0, 1, 2, 3] * (N_SLOTS - 1))


MU_PARAMS = ("absolute", "relative")
# linear_flux: extra input channel per band, the difference stamp in linear units of sky sigma, recovered from the
# stored asinh(diff / sigma) as sinh(.) (float16 storage: ~0.1-1% precision), clipped and scaled to O(1-30).
LIN_CLIP, LIN_SCALE = 1000.0, 30.0


def token_active(mu_param: str = "absolute") -> np.ndarray:
    """Theta tokens the model infers: all, or (relative) all but the absolute log10 |mu_0|."""
    if mu_param not in MU_PARAMS:
        raise ValueError(f"mu_param {mu_param!r}: use one of {MU_PARAMS}")
    on = np.ones(N_THETA, bool)
    if mu_param == "relative":
        on[2] = False
    return on


def relative_mu(theta: np.ndarray, n_images: np.ndarray) -> np.ndarray:
    """Absolute -> relative magnification tokens: log10 |mu_k| - log10 |mu_0| for present images k >= 1, and
    the (inactive) log10 |mu_0| token set to 0. Positions and delays are unchanged."""
    out = np.array(theta, copy=True)
    slot, kind = token_slot(), token_kind()
    for j in np.flatnonzero((kind == 2) & (slot >= 1)):
        m = np.asarray(n_images) > slot[j]
        out[m, j] = theta[m, j] - theta[m, 2]
    out[:, 2] = 0.0
    return out


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
def _theta_from_meta(row, lensed: bool = True) -> tuple[np.ndarray, int]:
    """theta in the stamp frame (arcsec from the 64-pixel stamp centre), and N. Unlensed: one image at
    the stamp centre (unlensed stamps are rendered centred on the SN), |mu| = 1, no delay."""
    if not lensed:
        return np.zeros(N_THETA, np.float32), 1
    x = np.asarray(row["lensed_images.all_image_x"], float)
    y = np.asarray(row["lensed_images.all_image_y"], float)
    mu = np.asarray(row["lensed_images.all_macro_magnifications"], float)
    dt = np.asarray(row["lensed_images.all_time_delays"], float)
    n = int(row["lensed_images.num_images"])
    order = np.argsort(dt[:n], kind="stable")
    theta = np.zeros(N_THETA, np.float32)
    for k, i in enumerate(order[:N_SLOTS]):
        base = 0 if k == 0 else 3 + 4 * (k - 1)
        theta[base: base + 3] = x[i], y[i], np.log10(abs(mu[i]))
        if k:
            theta[base + 3] = np.log10(max(dt[i] - dt[order[0]], 1e-3))
    return theta, min(n, N_SLOTS)


STAMP = 64  # rendered stamp size (pixels)
DETECT_SMOOTH = 1.2  # pixels: Gaussian smoothing of the S/N map used to find the detection
DETECT_MARGIN = 8  # pixels: the detection is searched for at least this far from the stamp edge


def detection_crop(snr_maps: np.ndarray) -> tuple[int, int]:
    """Crop corner (lo_j, lo_i) of the CROP x CROP window centred on the SN detection: the peak of the
    summed, smoothed difference-image S/N over a system's bands, as an alert cutout would be centred."""
    import scipy.ndimage

    det = sum(scipy.ndimage.gaussian_filter(m, DETECT_SMOOTH) for m in snr_maps)
    m = DETECT_MARGIN
    j, i = np.unravel_index(np.argmax(det[m:-m, m:-m]), (STAMP - 2 * m, STAMP - 2 * m))
    clip = lambda v: int(np.clip(v + m - CROP // 2, 0, STAMP - CROP))  # noqa: E731
    return clip(j), clip(i)


SELECTIONS = ("peak", "alert")
# Per-band scalars. peak: present, seeing, log10 sigma_sky. alert: also is_trigger (the visit that raised
# the alert) and days_after_trigger (when this band's visit came, observer days; 0 for the trigger).
SCALARS_PER_BAND = {"peak": 3, "alert": 5}
EXTRA_NAMES = {"peak": ["z_s", "z_l", "theta_E", "peak_snr_max", "trigger_rest_phase"],
               "alert": ["z_s", "z_l", "theta_E", "trigger_snr", "trigger_rest_phase"]}


def _crop_at(x: float, y: float) -> tuple[int, int]:
    """Crop corner (lo_j, lo_i) of the CROP x CROP window centred on the sky offset (x east, y north)
    from the stamp centre (the pixel there lands at crop index CROP // 2)."""
    c = (STAMP - 1) / 2.0
    i, j = int(round(c - x / PIXEL_SCALE)), int(round(c + y / PIXEL_SCALE))
    clip = lambda v: int(np.clip(v - CROP // 2, 0, STAMP - CROP))  # noqa: E731
    return clip(j), clip(i)


def _prepare_shard(d, selection: str = "peak", profile: str = ""):
    """One shard's selected systems, cropped around the SN detection. Returns a dict of arrays, or None.

    Works for lensed (SLSim) and unlensed shards. ``selection``:

    - ``peak`` (``metadata.parquet`` + ``peak_stamps.npz``): the crop is centred on the peak of the summed,
      smoothed difference-image S/N (``detection_crop``).
    - ``alert`` (``alert_metadata.parquet`` + ``alert_stamps.npz``): the crop is centred on the alert's
      detection position (``det_x``, ``det_y``), as a Rubin cutout is centred on its DIASource.

    theta positions are moved to the crop frame: arcsec east/north of the crop centre (an unlensed SN
    sits near 0, lensed images are offsets from the detection)."""
    import pandas as pd

    meta_file, stamp_file = _selection_files(selection, profile)
    meta = pd.read_parquet(Path(d) / meta_file)
    meta = meta[meta["passes"]].set_index("global_system_id")
    if "lens_system.f_mu" in meta.columns:
        # Magnification-restricted source draw (lens_population.DroppingCausticsStrongLensSystem, mu_req): each
        # system stands for f_mu of a plain caustic-mode draw. Keep it with probability f_mu (seeded by its id),
        # which restores the plain-draw population exactly.
        f = meta["lens_system.f_mu"].to_numpy(float)
        u = np.array([np.random.default_rng([int(g), 9431]).random() for g in meta.index])
        meta = meta[np.nan_to_num(f, nan=1.0) > u]
    if meta.empty:
        return None
    lensed = "lensed_images.num_images" in meta.columns
    cc = "source.cc_subtype" in meta.columns  # core-collapse shard (config/*cc*.toml); else SN Ia
    with np.load(Path(d) / stamp_file) as a:
        gid, band = a["global_system_id"], a["filter"]
        diff, tmpl = a["difference"], a["template"]
        sigma = np.sqrt(a["sky_bg_e"]) * a["zp"]  # sky noise per pixel, nJy
        seeing = a["seeing"]
        if selection == "alert":
            is_trig, dt_trig, det_x, det_y = a["is_trigger"], a["days_after_trigger"], a["det_x"], a["det_y"]
    sys_ids = meta.index.to_numpy()
    row_of = {g: i for i, g in enumerate(sys_ids)}
    stamps_of = [[] for _ in sys_ids]
    for s in range(len(gid)):
        if int(gid[s]) in row_of:  # systems thinned by f_mu have stamps but no row
            stamps_of[row_of[int(gid[s])]].append(s)
    n, per = len(sys_ids), SCALARS_PER_BAND[selection]
    X = np.zeros((n, 2 * len(BANDS), CROP, CROP), np.float16)
    S = np.zeros((n, per * len(BANDS)), np.float32)
    theta = np.zeros((n, N_THETA), np.float32)
    n_img = np.zeros(n, int)
    centre = np.zeros((n, 2), np.float32)  # crop centre, arcsec (x east, y north) from the stamp centre
    slot, kind = token_slot(), token_kind()
    for i, (g, row) in enumerate(meta.iterrows()):
        ss = stamps_of[i]
        if selection == "alert":
            lo_j, lo_i = _crop_at(float(det_x[ss[0]]), float(det_y[ss[0]]))
        else:
            lo_j, lo_i = detection_crop([diff[s] / sigma[s] for s in ss])
        for s in ss:
            b = BANDS.index(str(band[s]))
            X[i, 2 * b] = np.arcsinh(diff[s, lo_j: lo_j + CROP, lo_i: lo_i + CROP] / sigma[s])
            X[i, 2 * b + 1] = np.arcsinh(tmpl[s, lo_j: lo_j + CROP, lo_i: lo_i + CROP] / sigma[s])
            S[i, per * b: per * b + 3] = 1.0, seeing[s], np.log10(sigma[s])
            if selection == "alert":
                S[i, per * b + 3: per * b + 5] = float(is_trig[s]), float(dt_trig[s])
        half = (STAMP - CROP) / 2  # crop offset of the centred window
        centre[i] = -(lo_i - half) * PIXEL_SCALE, (lo_j - half) * PIXEL_SCALE  # column -> -x (east left), row -> +y
        t, n_img[i] = _theta_from_meta(row, lensed)
        present = slot < n_img[i]
        t[(kind == 0) & present] -= centre[i, 0]
        t[(kind == 1) & present] -= centre[i, 1]
        theta[i] = t
    col = lambda c: meta[c].to_numpy(float) if c in meta.columns else np.full(n, np.nan)  # noqa: E731
    extra = np.stack([col("source.redshift"), col("lens_system.lens_z_l"), col("lens_system.sie_Rein"),
                      col("trigger_snr" if selection == "alert" else "peak_snr_max"), col("trigger_rest_phase")], axis=1)
    return {"X": X, "scalars": S, "theta": theta, "n_images": n_img, "global_system_id": sys_ids,
            "lensed": np.full(n, lensed), "cc": np.full(n, cc), "crop_centre": centre, "extra": extra}


def _selection_files(selection: str, profile: str = "") -> tuple[str, str]:
    """(metadata, stamps) file names of a selection; ``profile`` = run_images.py --galaxy-profile suffix."""
    meta, stamps = ("alert_metadata", "alert_stamps") if selection == "alert" else ("metadata", "peak_stamps")
    sfx = f"_{profile}" if profile else ""
    return f"{meta}{sfx}.parquet", f"{stamps}{sfx}.npz"


def _system_order(gid: np.ndarray, lensed: np.ndarray, cc: np.ndarray | None = None) -> np.ndarray:
    """Deterministic shuffle by a hash of (class, global_system_id): a system sits at the same relative place
    in every cache built from the same shards (e.g. other galaxy profiles), so held-out tails nearly coincide.
    CC ids repeat the SN Ia ones, so CC keys are salted; SN Ia keys are unchanged, so the SN Ia systems of an
    Ia + CC cache keep their order relative to each other (its held-out tail holds the Ia-only tail)."""
    k = (np.asarray(gid, np.uint64) << np.uint64(1)) | np.asarray(lensed, np.uint64)
    if cc is not None:
        k ^= np.asarray(cc, np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):  # splitmix64 finaliser
        k = (k ^ (k >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        k = (k ^ (k >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        k ^= k >> np.uint64(31)
    return np.argsort(k, kind="stable")


def prepare(shard_dirs: list[str], out: str | Path, workers: int = 1, selection: str = "peak", log=print,
            profile: str = "") -> dict:
    """Stack selected systems from shard folders into one cache (.npz): X (S, 12, CROP, CROP) float16,
    scalars (S, 6 x SCALARS_PER_BAND[selection]), theta (S, N_THETA), n_images (S,), global_system_id (S,),
    lensed (S,), crop_centre (S, 2), per-system extras (``extra_names``) and ``selection``."""
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    if selection not in SELECTIONS:
        raise ValueError(f"selection {selection!r}: use one of {SELECTIONS}")
    with ProcessPoolExecutor(workers) as pool:
        parts = [p for p in pool.map(partial(_prepare_shard, selection=selection, profile=profile), shard_dirs, chunksize=4)
                 if p is not None]
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # Interleave classes deterministically, so the held-out tail of the cache holds both.
    order = _system_order(data["global_system_id"], data["lensed"], data["cc"])
    data = {k: v[order] for k, v in data.items()}
    data["extra_names"] = np.array(EXTRA_NAMES[selection])
    data["selection"] = np.array(selection)
    data["profile"] = np.array(profile or "sersic")
    np.savez(out, **data)
    return data


def shard_dirs(root: str | Path, selection: str = "peak", profile: str = "") -> list[str]:
    """Shard folders finished for this selection (metadata file written last), sorted."""
    done = _selection_files(selection, profile)[0]
    return sorted(str(Path(p).parent) for p in glob.glob(str(Path(root) / "shard_*" / done)))


# --------------------------------------------------------------------------------------------
# Symmetry augmentation: rotating/flipping the stamp rotates/flips the image positions
# --------------------------------------------------------------------------------------------
def augment(X: torch.Tensor, theta: torch.Tensor, k: int, flip: bool):
    """Rotate stamps by k * 90 degrees on the sky and optionally mirror them, with the same map on (x, y).

    Stamps are ``image[j, i]`` with j north and i west (x_east = -(i - c) * scale), so a rot90 of the
    array by k (rows -> columns) rotates the sky by k * 90 deg; mirroring the columns maps x -> -x.
    """
    kind = torch.as_tensor(token_kind(), device=theta.device)
    theta = theta.clone()
    xi, yi = kind == 0, kind == 1
    for _ in range(k % 4):
        # torch.rot90(dims=(-2, -1)) sends array (j, i) -> (c - i, j)-ish: on the sky (x, y) -> (y, -x)... checked in tests
        x, y = theta[:, xi].clone(), theta[:, yi].clone()
        theta[:, xi], theta[:, yi] = -y, x
    X = torch.rot90(X, k % 4, dims=(-2, -1))
    if flip:
        X = torch.flip(X, dims=(-1,))
        theta[:, xi] = -theta[:, xi]
    return X, theta


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------
class GaussianFourier(nn.Module):
    def __init__(self, d: int, scale: float = 4.0):
        super().__init__()
        self.register_buffer("w", torch.randn(d // 2) * scale)

    def forward(self, t):
        a = t[:, None] * self.w[None] * 2 * math.pi
        return torch.cat([a.sin(), a.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, i: int, o: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(i, o, 3, stride, 1), nn.GroupNorm(8, o), nn.GELU(),
                                  nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o))
        self.skip = nn.Identity() if (i == o and stride == 1) else nn.Conv2d(i, o, 1, stride)

    def forward(self, x):
        return F.gelu(self.body(x) + self.skip(x))


ENCODERS = ("cnn", "vit", "resnet")


class StampEncoder(nn.Module):
    """(B, 12, 32, 32) stamps + (B, 18) scalars -> (B, 65, d) tokens: 8 x 8 = 64 image tokens and one
    token for the per-band scalars (presence, seeing, sky noise). ``kind``:

    - ``cnn``: three conv blocks (two 3x3 convs each), 32 -> 16 -> 8 (the proof-of-concept encoder).
    - ``vit``: a linear embedding of each 4 x 4 pixel patch (ViT-style; one conv with kernel = stride = 4),
      so all spatial reasoning happens in the transformer, as in Simformer's tokenisation.
    - ``resnet``: deeper, two residual blocks per resolution (32, 16, 8).
    """

    def __init__(self, d: int, kind: str = "cnn", in_ch: int = 2 * len(BANDS), n_scalars: int = 3 * len(BANDS)):
        super().__init__()

        def block(i, o, stride):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1), nn.GroupNorm(8, o), nn.GELU(),
                                 nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.GELU())

        if kind == "cnn":
            self.net = nn.Sequential(block(in_ch, 64, 1), block(64, 128, 2), block(128, d, 2))
        elif kind == "vit":
            self.net = nn.Sequential(nn.Conv2d(in_ch, d, 4, 4), nn.GroupNorm(1, d))
        elif kind == "resnet":
            self.net = nn.Sequential(nn.Conv2d(in_ch, 64, 3, 1, 1), ResBlock(64, 64, 1), ResBlock(64, 64, 1),
                                     ResBlock(64, 128, 2), ResBlock(128, 128, 1), ResBlock(128, d, 2), ResBlock(d, d, 1))
        else:
            raise ValueError(f"encoder {kind!r}: use one of {ENCODERS}")
        self.pos = nn.Parameter(torch.randn(1, (CROP // 4) ** 2, d) * 0.02)
        self.scalars = nn.Sequential(nn.Linear(n_scalars, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, X, scalars):
        h = self.net(X).flatten(2).transpose(1, 2) + self.pos
        return torch.cat([h, self.scalars(scalars)[:, None]], dim=1)


N_OBS_TOKENS = (CROP // 4) ** 2 + 1
ATTENTIONS = ("dense", "structured")


def structured_attention_mask() -> torch.Tensor:
    """Simformer-style attention mask from the simulator's dependency graph (True = blocked).

    Graph: lens + source -> each image's (x, y, |mu|, dt) -> the stamps. Observation tokens attend to
    everything (the stamps depend on every image); a theta token attends to the tokens of its own
    image slot and to the observation tokens, not to other images' tokens. Images still share
    information through the observation tokens (two layers), so nothing is cut off; the mask only
    removes direct image-to-image edges that the graph does not have.
    """
    L = N_OBS_TOKENS + N_THETA
    allowed = torch.zeros(L, L, dtype=torch.bool)
    allowed[:N_OBS_TOKENS, :] = True  # observations -> all
    slot = torch.as_tensor(token_slot())
    t = slice(N_OBS_TOKENS, L)
    allowed[t, :N_OBS_TOKENS] = True  # theta -> observations
    allowed[t, t] = slot[:, None] == slot[None, :]  # theta -> own image slot
    return ~allowed


class Simformer(nn.Module):
    def __init__(self, d: int = 256, depth: int = 6, heads: int = 8, sigma_min: float = 1e-3, sigma_max: float = 15.0,
                 encoder: str = "cnn", attention: str = "dense", n_scalars: int = 3 * len(BANDS),
                 mu_param: str = "absolute", linear_flux: bool = False):
        super().__init__()
        self.mu_param, self.linear_flux = mu_param, linear_flux
        # Not saved in the state dict (older checkpoints load unchanged): set from the run's mu_param.
        self.register_buffer("token_on", torch.as_tensor(token_active(mu_param)), persistent=False)
        if attention not in ATTENTIONS:
            raise ValueError(f"attention {attention!r}: use one of {ATTENTIONS}")
        self.sigma_min, self.sigma_max = sigma_min, sigma_max
        self.encoder = StampEncoder(d, encoder, in_ch=(3 if linear_flux else 2) * len(BANDS), n_scalars=n_scalars)
        self.register_buffer("attn_mask", structured_attention_mask() if attention == "structured" else None, persistent=False)
        self.value = nn.Linear(1, d)
        self.var_id = nn.Embedding(N_THETA, d)
        self.cond_flag = nn.Embedding(2, d)
        self.noise = nn.Sequential(GaussianFourier(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.eps_head = nn.Linear(d, 1)
        self.n_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_CLASSES))
        self.register_buffer("theta_mean", torch.zeros(N_THETA))
        self.register_buffer("theta_std", torch.ones(N_THETA))

    # -- pieces --------------------------------------------------------------------------------
    def encode(self, X, scalars):
        if self.linear_flux:  # flux ratios live in the bright pixels that asinh compresses: add them linearly
            lin = torch.sinh(X[:, 0::2].float()).clamp(-LIN_CLIP, LIN_CLIP) / LIN_SCALE
            X = torch.cat([X, lin.to(X.dtype)], dim=1)
        return self.encoder(X, scalars)

    def present(self, n_images):
        """Tokens that exist for each system (its N images) and that the model infers (``token_on``)."""
        return present_mask(n_images) & self.token_on[None]

    def n_logits(self, obs_tokens):
        return self.n_head(obs_tokens.mean(dim=1))

    def eps(self, obs_tokens, theta_t, sigma, cond, present):
        """Predicted noise on every theta token. theta_t: latent tokens noisy, conditioned tokens clean
        (standardized units); sigma: (B,); cond, present: (B, N_THETA) bool."""
        c_in = torch.where(cond, torch.ones_like(theta_t), 1.0 / torch.sqrt(1.0 + sigma[:, None] ** 2))
        ids = torch.arange(N_THETA, device=theta_t.device)
        h = (self.value((theta_t * c_in)[..., None]) + self.var_id(ids)[None] + self.cond_flag(cond.long())
             + self.noise(torch.log(sigma))[:, None])
        seq = torch.cat([obs_tokens, h], dim=1)
        pad = torch.cat([torch.zeros(obs_tokens.shape[:2], dtype=torch.bool, device=h.device), ~present], dim=1)
        out = self.transformer(seq, mask=self.attn_mask, src_key_padding_mask=pad)
        return self.eps_head(self.norm(out[:, obs_tokens.shape[1]:])).squeeze(-1)

    # -- training ------------------------------------------------------------------------------
    def loss(self, X, scalars, theta, n_images, p_all_latent: float = 0.5):
        """Denoising score-matching loss on latent, present tokens + cross-entropy for N."""
        B, dev = theta.shape[0], theta.device
        z = (theta - self.theta_mean) / self.theta_std
        present = self.present(n_images)
        u = torch.rand(B, device=dev)
        sigma = self.sigma_min * (self.sigma_max / self.sigma_min) ** u
        rate = torch.rand(B, 1, device=dev) * 0.7 * (torch.rand(B, 1, device=dev) > p_all_latent)
        cond = (torch.rand(B, N_THETA, device=dev) < rate) & present
        noise = torch.randn_like(z)
        z_t = torch.where(cond, z, z + sigma[:, None] * noise)
        obs = self.encode(X, scalars)
        eps_hat = self.eps(obs, z_t, sigma, cond, present)
        w = (present & ~cond).float()
        l_score = ((eps_hat - noise) ** 2 * w).sum() / w.sum().clamp(min=1.0)
        l_n = F.cross_entropy(self.n_logits(obs).float(), n_images - 1)
        return l_score, l_n

    # -- sampling ------------------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, X, scalars, n_images, n_samples: int, steps: int = 256, theta_cond=None, cond=None,
               chunk: int = 8192):
        """Posterior samples (B, n_samples, N_THETA) in physical units, given N (B,) and optionally
        conditioned tokens (theta_cond physical units, cond bool, both (B, N_THETA)). Reverse VE SDE,
        Euler-Maruyama. Tokens of absent images are NaN."""
        B, dev = X.shape[0], X.device
        obs = self.encode(X, scalars)
        present = self.present(n_images)
        if cond is None:
            cond = torch.zeros_like(present)
            theta_cond = torch.zeros(B, N_THETA, device=dev)
        cond = cond & present
        zc = (theta_cond - self.theta_mean) / self.theta_std
        rep = lambda a: a.repeat_interleave(n_samples, dim=0)  # noqa: E731
        obs_r, pres_r, cond_r, zc_r = rep(obs), rep(present), rep(cond), rep(zc)
        out = torch.empty(B * n_samples, N_THETA, device=dev)
        ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
        log_ratio = math.log(self.sigma_max / self.sigma_min)
        for s in range(0, B * n_samples, chunk):
            sl = slice(s, min(s + chunk, B * n_samples))
            m = sl.stop - sl.start
            z = torch.randn(m, N_THETA, device=dev) * self.sigma_max
            for i in range(steps):
                t, t_next = ts[i], ts[i + 1]
                sigma = self.sigma_min * (self.sigma_max / self.sigma_min) ** t
                zin = torch.where(cond_r[sl], zc_r[sl], z)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    eps = self.eps(obs_r[sl], zin, sigma.expand(m), cond_r[sl], pres_r[sl]).float()
                score = -eps / sigma
                g2 = 2.0 * sigma**2 * log_ratio
                dt = t - t_next
                z = z + g2 * score * dt
                if i < steps - 1:
                    z = z + torch.sqrt(g2 * dt) * torch.randn_like(z)
            z = torch.where(cond_r[sl], zc_r[sl], z)
            out[sl] = z * self.theta_std + self.theta_mean
        out = torch.where(pres_r, out, torch.full_like(out, float("nan")))
        return out.view(B, n_samples, N_THETA)


def present_mask(n_images: torch.Tensor) -> torch.Tensor:
    slot = torch.as_tensor(token_slot(), device=n_images.device)
    return slot[None, :] < n_images[:, None]
