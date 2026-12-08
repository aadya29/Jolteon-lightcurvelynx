"""Image simulation: stamps agree with the light curves they are rendered from."""

import numpy as np
import pandas as pd
import pytest

from jolteon_lightcurvelynx.config import load_config
from jolteon_lightcurvelynx.imaging import (
    build_scene,
    load_stamps,
    object_groups,
    fit_matching_kernel,
    point_sources,
    psf_noise_area,
    psf_profile,
    psf_settings,
    rebuild_lens,
    render_and_save,
    render_scene,
    sersic_ie_for_total_flux,
    sersic_unit_flux,
    survey_constants,
)
from jolteon_lightcurvelynx.simulate import run_simulation


def _simulate(name, tmp_path, n=3):
    pytest.importorskip("caustics.lenses.func.adaptive")
    config = load_config(f"config/{name}.toml")
    config["survey"]["source"] = "fake"
    config["output"]["results_dir"] = str(tmp_path / name)
    config["output"]["n_samples"] = n
    np.random.seed(5)
    return config, run_simulation(config)


@pytest.fixture(scope="module")
def lensed(tmp_path_factory):
    return _simulate("lensed_snia", tmp_path_factory.mktemp("lensed"))


@pytest.fixture(scope="module")
def unlensed(tmp_path_factory):
    return _simulate("snia_bayesn", tmp_path_factory.mktemp("unlensed"))


def test_point_sources_conserve_flux_and_center():
    img = point_sources(64, 0.2, [0.3], [-0.5], [1000.0], fwhm=0.8)
    assert img.sum() == pytest.approx(1000.0, rel=1e-6)
    j, i = np.unravel_index(np.argmax(img), img.shape)
    # east is left: x_east = +0.3" lies 1.5 pixels left of centre; y = -0.5" is 2.5 pixels down.
    assert (i, j) == (30, 29)


def test_sersic_normalisation_matches_caustics():
    h = 0.01
    xs = np.arange(-15, 15, h) + h / 2
    x, y = np.meshgrid(xs, xs)
    flux = sersic_unit_flux(x, y, x0=0.2, y0=-0.1, q=0.6, phi=0.4, n=1.0, re=0.8).sum() * h * h
    assert flux == pytest.approx(1.0, rel=2e-3)
    assert sersic_ie_for_total_flux(2.0, 1.0, 0.8, 0.6) == pytest.approx(2.0 * sersic_ie_for_total_flux(1.0, 1.0, 0.8, 0.6))


def test_rebuilt_lens_maps_images_to_saved_source(lensed):
    import caustics

    config, lcs = lensed
    for rows in object_groups(lcs):
        p = [lcs["params"].iloc[r] for r in rows]
        lens = rebuild_lens(config, p[0])
        be = caustics.backend
        x = be.as_array(np.array([q["lensed.image_x"] for q in p]), dtype=be.float64)
        y = be.as_array(np.array([q["lensed.image_y"] for q in p]), dtype=be.float64)
        bx, by = lens.raytrace(x, y)
        np.testing.assert_allclose(be.to_numpy(bx), p[0]["lensed.source_x"], atol=1e-6)
        np.testing.assert_allclose(be.to_numpy(by), p[0]["lensed.source_y"], atol=1e-6)
        np.testing.assert_allclose(np.abs(be.to_numpy(lens.magnification(x, y))), [q["lensed.macro_magnification"] for q in p], rtol=1e-6)


@pytest.mark.parametrize("which", ["lensed", "unlensed"])
def test_stamps_carry_light_curve_flux_and_noise(which, request, tmp_path):
    config, lcs = request.getfixturevalue(which)
    const = survey_constants(config)
    for rows in object_groups(lcs):
        path = render_and_save(config, lcs, rows, tmp_path)
        if path is None:
            continue
        a, meta = load_stamps(path)
        # Every image's flux is in the stamp, in the right epochs.
        # (Moffat wings put up to ~0.5% of an off-centre image's flux beyond the stamp edge.)
        np.testing.assert_allclose(a["sn_model"].sum(axis=(1, 2)), a["sn_flux"].sum(axis=1), rtol=5e-3, atol=1e-3)
        lc = lcs["lightcurve"].iloc[rows[0]]
        merged = pd.DataFrame({"mjd": a["mjd"], "filter": a["filter"], "img_flux": a["sn_flux"][:, 0]})
        if which == "lensed":  # sn_flux columns follow image_id; rows[0] may not be image 0
            k = int(lcs["params"].iloc[rows[0]]["lensed.image_id"])
            merged["img_flux"] = a["sn_flux"][:, k]
        both = merged.merge(lc[["mjd", "filter", "flux_perfect"]], on=["mjd", "filter"])
        np.testing.assert_allclose(both["img_flux"], both["flux_perfect"].astype(float), rtol=1e-5)
        # Background noise of a PSF fit (with the stamps' PSF) matches the light curve's background error
        # to ~1-3% (pixelated vs continuous PSF footprint; build_obs_table gives the light curves the
        # Moffat footprint when the stamps use a Moffat PSF).
        e = 0
        psf = point_sources(a["science"].shape[1], const["pixel_scale"], [0.0], [0.0], [1.0], a["seeing"][e],
                            psf_settings(config["imaging"]), config["imaging"]["oversample"])
        sigma_fit = np.sqrt(1.0 / np.sum(psf**2 / a["variance"][e].min()))
        row = lc[(lc["mjd"] == a["mjd"][e]) & (lc["filter"] == a["filter"][e])]
        if len(row):
            r = row.iloc[0]
            bkg = (r["sky_bg_e"] + const["read_noise"] ** 2 + const["dark_current"] * r["exptime"]) * r["psf_footprint"]
            assert sigma_fit / (np.sqrt(bkg) * r["zp"]) == pytest.approx(1.0, abs=0.03)
        # The science image is the model plus noise of the stated variance.
        resid = (a["science"] - a["scene_model"] - a["sn_model"]) / np.sqrt(a["variance"])
        assert np.std(resid) == pytest.approx(1.0, abs=0.02)
        if which == "lensed":
            assert meta["host_magnification"] > 1.0


def test_rendering_is_reproducible(lensed):
    config, lcs = lensed
    rows = object_groups(lcs)[0]
    a = render_scene(config, build_scene(config, lcs, rows))
    b = render_scene(config, build_scene(config, lcs, rows))
    np.testing.assert_array_equal(a["science"], b["science"])


def test_template_is_a_noisy_coadd_shared_within_each_band(lensed):
    config, lcs = lensed
    rows = object_groups(lcs)[0]
    a = render_scene(config, build_scene(config, lcs, rows))
    resid = a["template"] - a["template_model"]
    for band in set(a["filter"]):
        idx = np.flatnonzero(a["filter"] == band)
        # one noise field per band: identical for every epoch of that band
        np.testing.assert_allclose(resid[idx] - resid[idx[0]], 0.0, atol=1e-3)
        assert np.std(resid[idx[0]]) == pytest.approx(a["template_sigma"][idx[0]], rel=0.05)
    # deeper coadd -> proportionally less noise; science images unaffected by the template setting
    deep = dict(config, imaging=dict(config["imaging"], template_coadd=4 * config["imaging"]["template_coadd"]))
    b = render_scene(deep, build_scene(deep, lcs, rows))
    np.testing.assert_allclose(b["template_sigma"], a["template_sigma"] / 2.0, rtol=1e-6)
    np.testing.assert_array_equal(a["science"], b["science"])


def test_moffat_psf_is_normalised_with_the_requested_fwhm():
    moffat = {"model": "moffat", "beta": 4.765}
    fwhm = 0.9
    assert psf_profile(np.array((fwhm / 2) ** 2), fwhm, moffat) == pytest.approx(0.5 * psf_profile(np.array(0.0), fwhm, moffat))
    img = point_sources(64, 0.2, [0.3], [-0.5], [1000.0], fwhm=fwhm, psf=moffat, oversample=5)
    assert img.sum() == pytest.approx(1000.0, rel=1e-3)
    assert np.unravel_index(np.argmax(img), img.shape)[::-1] == (30, 29)
    # heavier wings than a Gaussian of the same FWHM
    gauss = point_sources(64, 0.2, [0.0], [0.0], [1.0], fwhm=fwhm)
    m1 = point_sources(64, 0.2, [0.0], [0.0], [1.0], fwhm=fwhm, psf=moffat)
    assert m1[32, 32 + 8] > 3 * gauss[32, 32 + 8]


def test_matching_kernel_maps_a_sharper_template_onto_the_science_psf():
    import scipy.signal

    moffat = {"model": "moffat", "beta": 4.765}
    tmpl = point_sources(64, 0.2, [0.0], [0.0], [1.0], fwhm=0.7, psf=moffat)
    sci = point_sources(64, 0.2, [0.0], [0.0], [1.0], fwhm=1.0, psf=moffat)
    k = fit_matching_kernel(tmpl, sci, half=7, regularization=1e-6)
    assert k.sum() == pytest.approx(1.0, abs=0.01)  # flux preserving
    resid = scipy.signal.convolve2d(tmpl, k, mode="same") - sci
    assert np.abs(resid).max() < 2e-3 * sci.max()
    # a science PSF sharper than the template cannot be matched as well
    sharp = point_sources(64, 0.2, [0.0], [0.0], [1.0], fwhm=0.5, psf=moffat)
    k2 = fit_matching_kernel(tmpl, sharp, half=7, regularization=1e-6)
    assert np.abs(scipy.signal.convolve2d(tmpl, k2, mode="same") - sharp).max() > 10 * np.abs(resid).max()


def test_difference_image_recovers_the_sn(lensed):
    config, lcs = lensed
    h = config["imaging"]["kernel_half_pixels"]
    for rows in object_groups(lcs):
        a = render_scene(config, build_scene(config, lcs, rows))
        inner = (slice(None), slice(h, -h), slice(h, -h))
        # galaxies cancel to within the kernel fit wherever the visit's seeing is no sharper than the template's
        ok = a["seeing"] >= a["template_fwhm"]
        if not ok.any():
            continue
        import scipy.signal

        gal_resid = np.array([a["scene_model"][e] - scipy.signal.convolve2d(a["template_model"][e], a["kernel"][e], mode="same")
                              for e in np.flatnonzero(ok)])
        assert np.abs(gal_resid[inner]).max() < 1e-2 * np.abs(a["scene_model"][ok][inner]).max() + 1e-3
        # what remains is the SN plus noise of the stated variance
        z = (a["difference"][ok] - a["sn_model"][ok])[inner] / np.sqrt(a["difference_variance"][ok][inner])
        assert np.std(z) == pytest.approx(1.0, abs=0.05)
        return
    pytest.skip("no system with a visit at or above its template seeing")


def test_noise_area_formulas_match_pixelised_psfs():
    for psf in ({"model": "gaussian", "beta": 0.0}, {"model": "moffat", "beta": 4.765}):
        img = point_sources(64, 0.2, [0.0], [0.0], [1.0], 0.8, psf, oversample=7)
        assert psf_noise_area(0.8, psf) / 0.2**2 == pytest.approx(1.0 / np.sum(img**2), rel=0.03)
    moffat = psf_noise_area(0.8, {"model": "moffat", "beta": 4.765})
    assert np.sqrt(moffat / psf_noise_area(0.8, {"model": "gaussian"})) == pytest.approx(1.154, abs=0.005)


def test_light_curve_footprint_follows_the_image_psf():
    from jolteon_lightcurvelynx.models.base import build_obs_table

    config = load_config("config/snia.toml")
    config["survey"]["source"] = "fake"
    table = build_obs_table(config)  # the fake table draws new seeing each call
    seeing = np.asarray(table["seeing"], float)
    np.testing.assert_allclose(np.asarray(table["psf_footprint"], float),
                               psf_noise_area(seeing, psf_settings(config["imaging"])) / 0.2**2, rtol=1e-6)
    config["imaging"]["psf"] = "gaussian"
    table = build_obs_table(config)
    seeing = np.asarray(table["seeing"], float)
    # lightcurvelynx's own Gaussian footprint (SMTN-002), untouched
    np.testing.assert_allclose(np.asarray(table["psf_footprint"], float), 2.266 * (seeing / 0.2) ** 2, rtol=2e-3)


def test_system_renders_when_its_first_image_has_no_epochs(lensed, tmp_path):
    # On OpSim an image can fall outside the survey while another image of its system is observed.
    config, lcs = lensed

    def observed(r):
        lc = lcs["lightcurve"].iloc[r]
        return lc is not None and len(lc) > 0

    # A system with at least two observed images (the fixture's draws are not seeded), so one is left.
    groups = [g for g in object_groups(lcs) if sum(observed(r) for r in g) >= 2]
    if not groups:
        pytest.skip("no system with two observed images in this draw")
    rows = [r for r in groups[0] if observed(r)] + [r for r in groups[0] if not observed(r)]
    lcs = lcs.copy()
    lcs.at[lcs.index[rows[0]], "lightcurve"] = None
    path = render_and_save(config, lcs, rows, tmp_path)
    assert path is not None
    a, _ = load_stamps(path)
    k = int(lcs["params"].iloc[rows[0]]["lensed.image_id"])  # sn_flux columns follow image_id
    assert np.all(a["sn_flux"][:, k] == 0.0)
    assert np.any(a["sn_flux"] != 0.0)  # the other images are still there


def test_rendering_a_subset_of_visits_matches_the_full_render(lensed):
    from jolteon_lightcurvelynx.imaging import brightest_epochs

    config, lcs = lensed
    rows = object_groups(lcs)[0]
    scene = build_scene(config, lcs, rows)
    picks = brightest_epochs(scene)
    assert len(picks) == len(set(scene.epochs["filter"].iloc[picks]))  # at most one visit per band
    full = render_scene(config, scene)
    sub = render_scene(config, scene, epochs=picks)
    for key in ("science", "template", "difference", "sn_flux", "template_fwhm"):
        np.testing.assert_array_equal(sub[key], full[key][picks])
    flux = full["sn_flux"].sum(axis=1)
    for p in picks:  # each pick is its band's brightest visit
        band = full["filter"] == full["filter"][p]
        assert flux[p] == flux[band].max()


def test_peak_stamps_pick_the_brightest_image_near_peak(lensed):
    from jolteon_lightcurvelynx.imaging import peak_stamps

    config, lcs = lensed
    for rows in object_groups(lcs):
        meta, a = peak_stamps(config, lcs, rows, half_window_rest=5.0, min_snr=0.0)
        mus = [abs(float(lcs["params"].iloc[r]["lensed.macro_magnification"])) for r in rows]
        assert meta["brightest_image_id"] == int(lcs["params"].iloc[rows[int(np.argmax(mus))]]["lensed.image_id"])
        if a is None:
            assert meta["peak_bands"] == ""
            continue
        assert len(set(a["filter"])) == len(a["filter"]) == len(meta["peak_bands"])  # one visit per band
        assert np.all(np.abs(a["rest_phase"]) <= 5.0 + 1e-9)
        assert np.all(np.isfinite(a["snr"]))  # each stamp's visit is in the image's light curve
        assert a["science"].shape == a["template"].shape == a["difference"].shape == (len(a["mjd"]), 64, 64)
        # A cut no system reaches: metadata is still returned, stamps are not.
        meta_cut, none = peak_stamps(config, lcs, rows, half_window_rest=5.0, min_snr=np.inf)
        assert none is None and not meta_cut["passes"] and meta_cut["peak_bands"] == meta["peak_bands"]


def test_alert_stamps_trigger_first_and_one_visit_per_band(lensed):
    from jolteon_lightcurvelynx.imaging import alert_stamps

    config, lcs = lensed
    detected = 0
    for rows in object_groups(lcs):
        meta, a = alert_stamps(config, lcs, rows, nsigma=5.0, other_band_days=5.0)
        if a is None:
            assert not meta["passes"]
            continue
        detected += 1
        assert meta["passes"] and a["is_trigger"][0] and not a["is_trigger"][1:].any()
        assert a["filter"][0] == meta["trigger_band"] and a["mjd"][0] == meta["trigger_mjd"]
        assert len(set(a["filter"])) == len(a["filter"])  # one visit per band
        assert np.all((a["days_after_trigger"] >= 0) & (a["days_after_trigger"] <= 5.0))
        assert a["det_snr"][0] >= 5.0 and a["det_snr"][0] == pytest.approx(meta["trigger_snr"])
        # rendering the same visits again gives the same stamps (per-visit seeding)
        _, b = alert_stamps(config, lcs, rows, nsigma=5.0, other_band_days=5.0)
        np.testing.assert_array_equal(a["difference"], b["difference"])
    if not detected:
        pytest.skip("no system detected in this draw")


def test_catalogue_host_moves_galaxy_to_the_sn_redshift():
    from astropy.cosmology import FlatLambdaCDM

    from jolteon_lightcurvelynx.config import REPO_ROOT
    from jolteon_lightcurvelynx.imaging import catalogue_host

    path = REPO_ROOT / "data/host_population/skypy_sn_hosts.csv"
    if not path.exists():
        pytest.skip("host catalogue not generated")
    cosmo = FlatLambdaCDM(H0=70, Om0=0.315)
    cfg = {"catalogue": str(path), "z_window": 0.05, "min_candidates": 20}
    g = catalogue_host(cfg, np.random.default_rng(0), 0.6, cosmo, "ugrizy", {b: 1.0 for b in "ugrizy"})
    assert abs(g.meta["z_catalogue"] - 0.6) < 0.05 and g.meta["z"] == 0.6
    assert 0 < g.q <= 1 and g.re > 0 and set(g.flux) == set("ugrizy")
    # a very low redshift falls back to the nearest catalogue galaxies, made brighter (dm < 0)
    g = catalogue_host(cfg, np.random.default_rng(0), 0.006, cosmo, "ugrizy", {b: 1.0 for b in "ugrizy"})
    assert g.meta["dm_shift"] < 0
