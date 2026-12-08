"""Core-collapse SN model builders.

Two populations:

* ``source = "v19"`` (``config/sn_cc_v19.toml``): the Vincenzi et al. (2019) spectrophotometric
  templates (66 SNe; II, IIb, Ib, Ic, Ic-BL, IIn), host-extinction-corrected versions. Per object:
  subtype from ``[model.v19.fractions]``; a template of that subtype, uniformly; peak absolute
  magnitude ~ N(mean, sigma) of the subtype's luminosity function (rest-frame ``band``/``magsys``);
  host dust A_V ~ Exp(``host_av_tau``) with R_V = ``host_rv`` (Fitzpatrick 1999); redshift from the
  volumetric CC rate (cosmic star-formation history of Madau & Dickinson 2014) or given (lensed).
  One sncosmo source (``V19MixtureSource``) holds every template and switches on its ``template``
  parameter, so the lensed builder can wrap it like the SN Ia source.
* any other sncosmo ``source`` (e.g. ``nugent-sn2p``, ``config/sn_cc.toml``): one template, uniform z.

Unlike SN Ia, there is no analytic distance-modulus-to-amplitude relation for arbitrary sncosmo
sources; amplitudes follow sncosmo's ``Model.set_source_peakabsmag`` (flux scaled so the rest-frame
peak in ``band`` is the absolute magnitude, at the luminosity distance).
"""

import numpy as np
import sncosmo
from astropy.cosmology import FlatLambdaCDM
from lightcurvelynx.base_models import FunctionNode
from lightcurvelynx.math_nodes.given_sampler import GivenValueSampler
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc
from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel
from lightcurvelynx.utils.extrapolate import ConstantPadding, LinearDecay

from jolteon_lightcurvelynx.effects import HostDustF99, add_mw_dust
from jolteon_lightcurvelynx.models.base import build_sky_and_time

V19_SUBTYPES = ("II", "IIn", "IIb", "Ib", "Ic", "Ic-BL")


def v19_templates(corrected: bool = True) -> dict[str, list[str]]:
    """sncosmo names of the V19 templates per subtype (``-corr``: host-extinction corrected)."""
    from sncosmo.models import _SOURCES

    out = {s: [] for s in V19_SUBTYPES}
    for m in _SOURCES.get_loaders_metadata():
        name = m["name"]
        if name.startswith("v19-") and name.endswith("-corr") == corrected:
            out[m["type"].removeprefix("SN ")].append(name)
    return {s: sorted(set(v)) for s, v in out.items()}


class V19MixtureSource(sncosmo.Source):
    """sncosmo source over a fixed list of templates; parameters ``amplitude`` and ``template``.

    flux = amplitude * template_k(phase, wave) with k = int(template), and zero outside template k's
    phase range. Wavelength range: the intersection over templates (all V19: 1605-11000 A).
    """

    _param_names = ["amplitude", "template"]
    param_names_latex = ["A", "k"]

    def __init__(self, names, name="v19-mixture", version=None):
        self.name, self.version = name, version
        self.names = list(names)
        self.sources = [sncosmo.get_source(n) for n in self.names]
        self._parameters = np.array([1.0, 0.0])

    def _current(self):
        return self.sources[int(self._parameters[1])]

    # Phase range: the union over templates. lightcurvelynx asks for the range BEFORE it sets this object's
    # parameters (so a per-template range would be the previous object's); the current template's own range
    # is enforced in _flux instead, with zero flux outside it.
    def minphase(self):
        return min(s.minphase() for s in self.sources)

    def maxphase(self):
        return max(s.maxphase() for s in self.sources)

    def minwave(self):
        return max(s.minwave() for s in self.sources)

    def maxwave(self):
        return min(s.maxwave() for s in self.sources)

    def _flux(self, phase, wave):
        src = self._current()
        src.set(amplitude=1.0)
        phase = np.asarray(phase, dtype=float)
        out = self._parameters[0] * src._flux(phase, wave)
        out[(phase < src.minphase()) | (phase > src.maxphase())] = 0.0
        return out


def _template_peakmags(source: V19MixtureSource, band: str, magsys: str) -> np.ndarray:
    """Rest-frame peak magnitude of each template at amplitude 1 (sncosmo ``Source.peakmag``)."""
    out = []
    for s in source.sources:
        s.set(amplitude=1.0)
        out.append(s.peakmag(band, magsys))
    return np.array(out)


def md14_sfr(z):
    """Madau & Dickinson (2014) cosmic star-formation rate density (Msun / yr / Mpc^3)."""
    z = np.asarray(z, dtype=float)
    return 0.015 * (1 + z) ** 2.7 / (1 + ((1 + z) / 2.9) ** 5.6)


def cc_rate_weights(z, model_cfg: dict):
    """Relative number of CC SNe per unit redshift in the survey time span: SFR(z) dV_c/dz / (1 + z)
    (CC rate ∝ SFR, e.g. Strolger et al. 2015; the constant k_CC cancels)."""
    cosmo = FlatLambdaCDM(H0=model_cfg["H0"], Om0=model_cfg["omega_m"])
    return md14_sfr(z) * cosmo.differential_comoving_volume(z).value / (1 + z)


def cc_redshift_sampler(model_cfg: dict):
    z = np.linspace(model_cfg["redshift_low"], model_cfg["redshift_high"], 20000)
    return GivenValueSampler(z, weights=cc_rate_weights(z, model_cfg))


# Lookup tables are captured in closures: lightcurvelynx tiles array-valued node arguments per object.
def _template_index_func(offsets, counts):
    def f(u, subtype):
        """A template of the object's subtype, uniformly (u ~ U[0, 1))."""
        s = np.asarray(subtype, dtype=int)
        return offsets[s] + np.minimum((np.asarray(u) * counts[s]).astype(int), counts[s] - 1)
    return f


def _lf_func(means, sigmas):
    def f(subtype, z_unit):
        s = np.asarray(subtype, dtype=int)
        return means[s] + sigmas[s] * np.asarray(z_unit)
    return f


def _amplitude_func(peakmags, H0, Om0):
    cosmo = FlatLambdaCDM(H0=H0, Om0=Om0)

    def f(redshift, template, m_abs):
        dm = cosmo.distmod(np.asarray(redshift, dtype=float)).value
        return 10.0 ** (0.4 * (peakmags[np.asarray(template, dtype=int)] - np.asarray(m_abs) - dm))
    return f


def _build_v19(config: dict, redshift_sampler) -> SncosmoWrapperModel:
    model_cfg = config["model"]
    v19 = model_cfg["v19"]
    groups = v19_templates(corrected=v19.get("corrected", True))
    subtypes = [s for s in V19_SUBTYPES if v19["fractions"].get(s, 0) > 0]
    names = [n for s in subtypes for n in groups[s]]
    counts = np.array([len(groups[s]) for s in subtypes])
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    source = V19MixtureSource(names)
    peakmags = _template_peakmags(source, model_cfg["band"], model_cfg["magsys"])
    means = np.array([v19["lf_mean"][s] for s in subtypes], dtype=float)
    sigmas = np.array([v19["lf_sigma"][s] for s in subtypes], dtype=float)

    subtype = GivenValueSampler(np.arange(len(subtypes)), weights=np.array([v19["fractions"][s] for s in subtypes], float))
    template = FunctionNode(_template_index_func(offsets, counts), u=NumpyRandomFunc("uniform"), subtype=subtype)
    m_abs = FunctionNode(_lf_func(means, sigmas), subtype=subtype, z_unit=NumpyRandomFunc("normal"))
    amplitude = FunctionNode(_amplitude_func(peakmags, model_cfg["H0"], model_cfg["omega_m"]),
                             redshift=redshift_sampler, template=template, m_abs=m_abs)

    model = SncosmoWrapperModel(
        source,
        **build_sky_and_time(config),
        amplitude=amplitude,
        template=template,
        redshift=redshift_sampler,
        node_label="source",
        # Zero flux outside the current template's phase range. V19 templates start between -79 and -0.5
        # rest days (most near the estimated explosion); the old LinearDecay extrapolation invented up to
        # 50 d of pre-explosion light, and 21% of the first pilot's alerts triggered on it (2026-12-01).
        time_extrapolation=ConstantPadding(0.0),
        # Bands reaching below the templates' 1605 A rest (u above z ~ 0.9, g above z ~ 1.5) evaluate to NaN,
        # and run_simulation drops those epochs, as for BayeSN.
        wave_extrapolation=ConstantPadding(np.nan),
    )
    # Bookkeeping parameters saved with the light curves (subtype index into model.cc_subtypes; M_abs).
    model.add_parameter("cc_subtype", subtype, description="CC subtype index (model.cc_subtypes)")
    model.add_parameter("m_abs", m_abs, description="peak absolute magnitude")
    model.cc_subtypes, model.cc_templates = subtypes, names
    tau = float(v19.get("host_av_tau", 0.0))
    if tau > 0:
        model.add_effect(HostDustF99(av=NumpyRandomFunc("exponential", scale=tau), rv=float(v19.get("host_rv", 3.1))))
    return add_mw_dust(model, config)


# --------------------------------------------------------------------------------------------
# Required magnification (lensed sources): the smallest total magnification for which the SN could be
# detected at all. Used to restrict the source-plane draw (lens_population.DroppingCausticsStrongLensSystem
# with mu_req); the fraction of the multiply-imaged region it keeps is saved per system as the weight.
# --------------------------------------------------------------------------------------------
LSST_BANDS = ("u", "g", "r", "i", "z", "y")


def peak_flux_table(names, zgrid, bands=LSST_BANDS, n_phase=400):
    """[template, z, band] peak observer-frame bandflux (nJy; AB zp 31.4) of each template at amplitude 1
    (sncosmo Model, as AmplitudeFromRedshift's amplitude convention). NaN where the band leaves the template."""
    out = np.full((len(names), len(zgrid), len(bands)), np.nan)
    for t, name in enumerate(names):
        model = sncosmo.Model(source=sncosmo.get_source(name))
        model.set(amplitude=1.0, t0=0.0)
        src = model.source
        phase = np.linspace(src.minphase(), src.maxphase(), n_phase)
        for k, z in enumerate(zgrid):
            model.set(z=z)
            for b, band in enumerate(bands):
                try:
                    out[t, k, b] = np.max(model.bandflux(f"lsst{band}", phase * (1 + z), zp=31.4, zpsys="ab"))
                except ValueError:  # band outside the template's rest-frame wavelength range at this z
                    pass
    return out


def _mu_required_func(peak, zgrid, floor, safety):
    """mu_req = safety * min over bands of floor_b / (amplitude * peak_b(z)): below it, the summed flux of
    all images stays under the alert prefilter's noise-free S/N 3 in every visit, so no image can trigger."""
    logp = np.log(np.where(peak > 0, peak, np.nan))

    def f(redshift, template, amplitude):
        z = np.atleast_1d(np.asarray(redshift, float))
        t = np.atleast_1d(np.asarray(template)).astype(int)
        a = np.atleast_1d(np.asarray(amplitude, float))
        out = np.empty(len(z))
        for i in range(len(z)):
            lp = np.array([np.interp(z[i], zgrid, logp[t[i], :, b]) for b in range(logp.shape[2])])
            ratio = floor / (a[i] * np.exp(lp))
            out[i] = safety * np.nanmin(ratio) if np.isfinite(ratio).any() else np.inf
        return out[0] if np.ndim(redshift) == 0 else out
    return f


def mu_required_node(config: dict, source):
    """FunctionNode giving each system's required total magnification, from ``[lens.mu_threshold]``:
    ``snr_floor_njy`` (per band: 3 x the smallest per-visit noise of the alert prefilter over OpSim visits)
    and ``safety`` (factor < 1 on mu_req). The peak-flux table is cached next to the floor file."""
    from pathlib import Path

    from jolteon_lightcurvelynx.config import REPO_ROOT

    cfg = config["lens"]["mu_threshold"]
    floor = np.array([cfg["snr_floor_njy"][b] for b in LSST_BANDS], float)
    names = source.source.names
    zgrid = np.linspace(0.005, 1.65, 100)
    cache = REPO_ROOT / cfg.get("peak_flux_cache", "data/lens_population/v19_peak_flux.npz")
    key = "|".join(names)
    if cache.exists() and str(np.load(cache)["key"]) == key:
        peak = np.load(cache)["peak"]
    else:
        peak = peak_flux_table(names, zgrid)
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, peak=peak, zgrid=zgrid, key=np.array(key), bands=np.array(LSST_BANDS))
    return FunctionNode(_mu_required_func(peak, zgrid, floor, float(cfg.get("safety", 0.5))),
                        redshift=source.redshift, template=source.template, amplitude=source.amplitude)


class AmplitudeFromRedshift(FunctionNode):
    def __init__(self, redshift, m_abs, source_name, band="bessellb", magsys="ab", H0=73.0, Omega_m=0.3, **kwargs):
        self._band = band
        self._magsys = magsys
        self._cosmo = FlatLambdaCDM(H0=H0, Om0=Omega_m)
        self._model = sncosmo.Model(source=source_name)

        super().__init__(
            func=self._amplitude_from_redshift,
            redshift=redshift,
            m_abs=m_abs,
            **kwargs,
        )

    def _amplitude_from_redshift(self, redshift, m_abs):
        scalar_input = np.isscalar(redshift) and np.isscalar(m_abs)
        z_arr = np.atleast_1d(redshift).astype(float)
        m_arr = np.atleast_1d(m_abs).astype(float)
        if m_arr.size == 1 and z_arr.size > 1:
            m_arr = np.full_like(z_arr, m_arr[0])

        amplitude = np.empty_like(z_arr)
        for i in range(z_arr.size):
            self._model.set(z=z_arr[i])
            self._model.set_source_peakabsmag(m_arr[i], self._band, self._magsys, cosmo=self._cosmo)
            amplitude[i] = self._model.get("amplitude")

        return amplitude[0] if scalar_input else amplitude


def build_model(config: dict, redshift=None) -> SncosmoWrapperModel:
    """CC SN source. ``redshift`` overrides the configured prior (e.g. a lens system's z_s)."""
    model_cfg = config["model"]
    if redshift is not None:
        redshift_sampler = redshift
    elif model_cfg.get("redshift_dist", "uniform") == "volumetric":
        redshift_sampler = cc_redshift_sampler(model_cfg)
    else:
        redshift_sampler = NumpyRandomFunc("uniform", low=model_cfg["redshift_low"], high=model_cfg["redshift_high"])

    if model_cfg["source"] == "v19":
        return _build_v19(config, redshift_sampler)

    m_abs_func = NumpyRandomFunc("normal", loc=model_cfg["m_abs_mean"], scale=model_cfg["m_abs_std"])
    amplitude_func = AmplitudeFromRedshift(
        redshift=redshift_sampler,
        m_abs=m_abs_func,
        source_name=model_cfg["source"],
        band=model_cfg["band"],
        magsys=model_cfg["magsys"],
        H0=model_cfg["H0"],
        Omega_m=model_cfg["omega_m"],
    )
    model = SncosmoWrapperModel(
        model_cfg["source"],
        # ra, dec, t0 follow the configured survey (fixed pointing, or OpSim footprint + time span).
        **build_sky_and_time(config),
        amplitude=amplitude_func,
        redshift=redshift_sampler,
        node_label="source",
        time_extrapolation=LinearDecay(model_cfg["time_extrapolation_days"]),
    )
    return add_mw_dust(model, config)
