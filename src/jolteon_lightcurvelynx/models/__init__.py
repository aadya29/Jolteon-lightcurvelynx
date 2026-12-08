from jolteon_lightcurvelynx.models import core_collapse, lensed, snia

MODEL_BUILDERS = {
    "snia": snia.build_model,
    "core_collapse": core_collapse.build_model,
    "lensed_snia": lensed.build_lensed_snia,
    "lensed_snia_slsim": lensed.build_lensed_snia_slsim,
    "lensed_cc_slsim": lensed.build_lensed_cc_slsim,
}

# Extra keyword arguments for simulate_lightcurves, per class (default: none).
SIMULATE_KWARGS = {
    "lensed_snia": {"param_cols": lensed.PARAM_COLS},
    "lensed_snia_slsim": {"param_cols": lensed.PARAM_COLS},
    "lensed_cc_slsim": {"param_cols": lensed.PARAM_COLS},
}
