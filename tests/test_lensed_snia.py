import numpy as np
import pytest
from lightcurvelynx.simulate import simulate_lightcurves

from jolteon_lightcurvelynx.bayesncosmo import BAYESNSource
from jolteon_lightcurvelynx.config import REPO_ROOT, load_config
from jolteon_lightcurvelynx.effects import HostDustF99
from jolteon_lightcurvelynx.models import MODEL_BUILDERS, SIMULATE_KWARGS
from jolteon_lightcurvelynx.models.base import build_survey_info
from jolteon_lightcurvelynx.simulate import drop_out_of_range_epochs

G26X = REPO_ROOT / "data" / "bayesn" / "BAYESN.G26x" / "BAYESN.YAML"


def test_extends_chain_merges_in_order():
    config = load_config("config/lensed_snia.toml")
    assert "extends" not in config
    assert config["model"]["class"] == "lensed_snia"  # lensed_snia.toml
    assert config["model"]["source"] == "bayesn"  # snia_bayesn.toml
    assert config["model"]["alpha"] == 0.16  # snia.toml
    assert config["survey"]["name"] == "LSST"  # base.toml
    assert config["survey"]["filters"][-1] == "y"
    # Each class writes to its own results directory.
    dirs = {load_config(f"config/{c}.toml")["output"]["results_dir"] for c in ("snia", "snia_bayesn", "lensed_snia")}
    assert len(dirs) == 3


def test_g26x_source_ranges_and_globals():
    source = BAYESNSource(str(G26X))
    assert (source.minwave(), source.maxwave()) == (2800.0, 18500.0)
    assert (source.minphase(), source.maxphase()) == (-10.0, 85.0)
    assert set(source.global_params) >= {"M0", "SIGMA0", "TAUA", "MUR", "SIGMAR"}
    flux = source.flux(np.array([0.0, 20.0]), np.array([4000.0, 6000.0]))
    assert np.all(np.isfinite(flux)) and np.all(flux > 0)


def test_host_dust_dims_blue_more_than_red():
    flux = np.ones((1, 2))
    dimmed = HostDustF99(av=0.5, rv=2.5).apply(flux, wavelengths=np.array([3000.0, 9000.0]), av=0.5, rv=2.5)
    assert dimmed[0, 0] < dimmed[0, 1] < 1.0
    assert np.all(flux == 1.0)  # input untouched


@pytest.mark.parametrize("name", ["snia_bayesn", "lensed_snia"])
def test_bayesn_runs_drop_bands_outside_coverage(name):
    pytest.importorskip("caustics.lenses.func.adaptive")
    config = load_config(f"config/{name}.toml")
    config["survey"]["source"] = "fake"  # no OpSim download in tests; see test_opsim.py
    np.random.seed(0)
    model = MODEL_BUILDERS[config["model"]["class"]](config)
    lcs = simulate_lightcurves(
        model,
        4,
        build_survey_info(config),
        rest_time_window_offset=tuple(config["model"]["rest_time_window_offset"]),
        rng=np.random.default_rng(3),
        progress_bar=False,
        **SIMULATE_KWARGS.get(config["model"]["class"], {}),
    )
    kept = drop_out_of_range_epochs(lcs)
    assert not np.isnan(kept["lightcurve.flux_perfect"].to_numpy(dtype=float)).any()
    # A band is kept only if it lies fully inside 2800 A at the object's redshift (LSST g: z <~ 0.402).
    for z, lc in zip(kept["z"], kept["lightcurve"]):
        if lc is not None and z > 0.41:
            assert "g" not in set(lc["filter"])
    if name == "lensed_snia":
        assert len(lcs) >= 2 * 4 - 4  # at least one row per system, usually 2 or 4
        for params in lcs["params"]:
            assert params["lensed.t0"] - params["source.t0"] == pytest.approx(params["lensed.time_delay"])


# ---------------------------------------------------------------------------------------------
# Microlensing (effects.MicrolensingLibrary / ChromaticMicrolensing / add_microlensing)
# ---------------------------------------------------------------------------------------------
def _toy_library(path, num_tracks=4):
    """Two cells (a minimum and a saddle) whose tracks are distinct, smooth functions of radius."""
    radii = np.geomspace(0.01, 3.0, 20)
    tracks = np.arange(num_tracks)[:, None]
    minimum = 1.0 + 0.3 * (tracks + 1) * np.exp(-radii[None, :])
    saddle = 1.0 - 0.2 * (tracks + 1) / num_tracks * np.exp(-radii[None, :] / 2)
    np.savez(path, kappa=np.array([0.3, 0.7]), gamma=np.array([0.3, 0.7]), stellar_fraction=np.array([0.3, 0.3]),
             radii=radii, curves=np.stack([minimum, saddle]).astype(np.float32), meta_mass_function=np.array("toy"))
    return path


def test_image_type_from_kappa_gamma():
    from jolteon_lightcurvelynx.effects import image_type

    assert list(image_type([0.3, 0.7, 1.6], [0.3, 0.7, 0.1])) == [0, 1, 2]


def test_library_picks_same_type_cell_and_clips_radius(tmp_path):
    from jolteon_lightcurvelynx.effects import MicrolensingLibrary

    lib = MicrolensingLibrary(_toy_library(tmp_path / "lib.npz"))
    # A saddle closer (in kappa, gamma) to the minimum cell still maps to the saddle cell.
    assert list(lib.cell_for([0.35, 0.5, 0.4, 1.6], [0.25, 0.55, 0.3, 0.1], [0.1, 0.1, 0.0, 0.5])) == [0, 1, -1, -1]
    r = np.array([1e-4, 0.01, 1.0, 10.0])
    mu = lib.mu(0, 2, r)
    assert mu[0] == mu[1] == pytest.approx(lib.curves[0, 2, 0])
    assert mu[3] == pytest.approx(lib.curves[0, 2, -1])
    assert mu[2] == pytest.approx(1.0 + 0.9 * np.exp(-1.0), rel=1e-2)
    assert np.all(lib.mu(-1, 0, r) == 1.0)


def test_chromatic_microlensing_radius_and_achromatic_limit(tmp_path):
    from jolteon_lightcurvelynx.effects import ChromaticMicrolensing, MicrolensingLibrary

    lib = MicrolensingLibrary(_toy_library(tmp_path / "lib.npz"))
    flux = np.ones((3, 2))
    times = np.array([-30.0, 0.0, 40.0]) * 2.0 + 60000.0  # observer frame at z = 1
    waves = np.array([6000.0, 16000.0])  # rest 3000 and 8000 A
    kw = dict(times=times, wavelengths=waves, ml_cell=0, ml_track=1, ml_rate=0.02, t0=60000.0, redshift=1.0)

    flat = ChromaticMicrolensing(lib, 0, 1, 0.02, radius_power=0.0).apply(flux, **kw)
    assert np.allclose(flat[:, 0], flat[:, 1])  # achromatic
    assert flat[0, 0] == pytest.approx(lib.curves[0, 1, 0])  # before explosion: smallest radius
    expected = lib.mu(0, 1, np.array([0.02 * (40.0 + 18.0)]))[0]
    assert flat[2, 0] == pytest.approx(expected)

    chrom = ChromaticMicrolensing(lib, 0, 1, 0.02, radius_power=-0.5)
    r = chrom.radius(np.array([40.0]), np.array([3000.0, 8000.0]), 0.02)
    assert r[0, 0] > r[0, 1]  # bluer light from a larger photosphere
    out = chrom.apply(flux, **kw)
    assert out[2, 0] < out[2, 1]  # larger source -> closer to the mean (this minimum track decays with r)
    assert np.array_equal(chrom.apply(flux, **{**kw, "ml_cell": -1}), flux)


def test_kappa_star_matches_image_by_position_and_is_capped():
    pytest.importorskip("caustics")
    from jolteon_lightcurvelynx.lens_population import image_lensing_quantities, theta_star_src_km

    all_x = np.array([[0.9, -0.6, np.nan]])
    all_y = np.array([[0.1, -0.4, np.nan]])
    kappa_all = np.array([[0.35, 0.8, np.nan]])
    common = dict(all_image_x=np.repeat(all_x, 2, 0), all_image_y=np.repeat(all_y, 2, 0),
                  convergences=np.repeat(kappa_all, 2, 0), shear_1=np.array([[0.3, 0.0, np.nan]] * 2),
                  shear_2=np.array([[0.4, 0.6, np.nan]] * 2), z_l=0.5, z_s=1.2, light_q=0.8, light_phi=0.3,
                  light_n=4.0, light_re=1.0, H0=70.0, omega_m=0.3)
    # Images given in the opposite (arrival-time) order to the system's arrays.
    kappa, gamma, kstar = image_lensing_quantities(np.array([-0.6, 0.9]), np.array([-0.4, 0.1]), m_star=2e11, **common)
    assert kappa == pytest.approx([0.8, 0.35])
    assert gamma == pytest.approx([0.6, 0.5])
    assert np.all((kstar > 0) & (kstar <= kappa))
    huge = image_lensing_quantities(np.array([-0.6, 0.9]), np.array([-0.4, 0.1]), m_star=1e15, **common)[2]
    assert huge == pytest.approx(kappa)
    # theta_* scales as sqrt(mass); ~1e11-1e12 km for a solar-mass lens at cosmological distances.
    t1, t4 = theta_star_src_km(0.5, 1.2, 70.0, 0.3), theta_star_src_km(0.5, 1.2, 70.0, 0.3, m_msun=4.0)
    assert t4 / t1 == pytest.approx(2.0)
    assert 1e10 < t1 < 1e13


def test_microlensing_in_slsim_pipeline_multiplies_each_image_by_its_track(tmp_path):
    pytest.importorskip("caustics.lenses.func.adaptive")
    config = load_config("config/lensed_snia_slsim.toml")
    config["survey"]["source"] = "fake"
    config["microlensing"].update(enabled=True, library=str(_toy_library(tmp_path / "lib.npz")))
    np.random.seed(0)
    model = MODEL_BUILDERS[config["model"]["class"]](config)
    state = model.sample_parameters(num_samples=3, rng_info=np.random.default_rng(4))
    effect = model.obs_frame_effects[-1]
    assert type(effect).__name__ == "ChromaticMicrolensing"
    cells = np.asarray(state["microlensing"]["cell"])
    assert set(np.unique(cells)) <= {-1, 0, 1} and (cells >= 0).any()

    waves = np.array([4000.0, 7000.0, 9000.0]) * (1.0 + np.asarray(state["lensed"]["redshift"]))[0]
    for i in range(state.num_samples):
        one = state.extract_single_sample(i)
        p = model.get_local_params(one)
        times = p["t0"] + np.array([-5.0, 10.0, 30.0]) * (1.0 + p["redshift"])
        with_ml = model.evaluate_sed(times, waves, graph_state=one)
        model.obs_frame_effects.remove(effect)
        try:
            without = model.evaluate_sed(times, waves, graph_state=one)
        finally:
            model.obs_frame_effects.append(effect)
        r = effect.radius((times - p["t0"]) / (1 + p["redshift"]), waves / (1 + p["redshift"]), p["ml_rate"])
        expected = effect.library.mu(int(p["ml_cell"]), int(p["ml_track"]), r)
        ok = without > 0
        assert np.allclose(with_ml[ok] / without[ok], expected[ok], rtol=1e-6)


# ---------------------------------------------------------------------------------------------
# Lens systems caustics cannot solve are dropped, not fatal (lens_population.DroppingCausticsStrongLensSystem)
# ---------------------------------------------------------------------------------------------
def test_dropping_system_overrides_the_parents_solver_signature():
    import inspect

    from lightcurvelynx.models.caustics_lens_system import CausticsStrongLensSystem

    # The override wraps a private method of the submodule; fail loudly if its signature changes.
    params = list(inspect.signature(CausticsStrongLensSystem._solve_system).parameters)
    assert params == ["self", "lens", "values", "rng", "device", "system_index"]


@pytest.mark.parametrize("on_failure", ["drop", "raise"])
def test_a_failing_lens_system_is_dropped_and_recorded(monkeypatch, on_failure):
    pytest.importorskip("caustics.lenses.func.adaptive")
    from lightcurvelynx.models.caustics_lens_system import CausticsStrongLensSystem

    original = CausticsStrongLensSystem._solve_system

    def fail_system_1(self, lens, values, rng, device, system_index):
        if system_index == 1:
            raise RuntimeError("system 1 (test): caustics could not build a valid lens mesh")
        return original(self, lens, values, rng, device, system_index)

    monkeypatch.setattr(CausticsStrongLensSystem, "_solve_system", fail_system_1)
    config = load_config("config/lensed_snia.toml")
    config["survey"]["source"] = "fake"
    config["lens"]["on_failure"] = on_failure
    np.random.seed(0)
    model = MODEL_BUILDERS[config["model"]["class"]](config)
    run = lambda: simulate_lightcurves(  # noqa: E731
        model, 3, build_survey_info(config), rest_time_window_offset=tuple(config["model"]["rest_time_window_offset"]),
        rng=np.random.default_rng(3), progress_bar=False, **SIMULATE_KWARGS[config["model"]["class"]],
    )
    if on_failure == "raise":
        with pytest.raises(RuntimeError, match="system 1"):
            run()
        return
    with pytest.warns(UserWarning, match="Dropping lens system 1"):
        lcs = run()
    systems = {int(p["lensed.system_id"]) for p in lcs["params"]}
    assert systems == {0, 2}
    assert [f["system_index"] for f in model.lens_system.failures] == [1]
