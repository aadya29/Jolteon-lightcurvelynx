"""Image simulation: stamps agree with the light curves they are rendered from."""

import numpy as np
import pandas as pd
import pytest

from jolteon_lightcurvelynx.config import load_config
from jolteon_lightcurvelynx.imaging import (
    build_scene,
    load_stamps,
    object_groups,
    point_sources,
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
        np.testing.assert_allclose(a["sn_model"].sum(axis=(1, 2)), a["sn_flux"].sum(axis=1), rtol=1e-4, atol=1e-3)
        lc = lcs["lightcurve"].iloc[rows[0]]
        merged = pd.DataFrame({"mjd": a["mjd"], "filter": a["filter"], "img_flux": a["sn_flux"][:, 0]})
        if which == "lensed":  # sn_flux columns follow image_id; rows[0] may not be image 0
            k = int(lcs["params"].iloc[rows[0]]["lensed.image_id"])
            merged["img_flux"] = a["sn_flux"][:, k]
        both = merged.merge(lc[["mjd", "filter", "flux_perfect"]], on=["mjd", "filter"])
        np.testing.assert_allclose(both["img_flux"], both["flux_perfect"].astype(float), rtol=1e-5)
        # Background noise of a PSF fit matches the light curve's background error to ~1-2%
        # (pixelated vs continuous Gaussian PSF footprint).
        e = 0
        psf = point_sources(a["science"].shape[1], const["pixel_scale"], [0.0], [0.0], [1.0], a["seeing"][e])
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
    resid = a["template"] - a["scene_model"]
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
