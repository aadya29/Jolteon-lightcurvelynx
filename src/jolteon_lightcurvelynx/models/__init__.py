from jolteon_lightcurvelynx.models import core_collapse, snia

MODEL_BUILDERS = {
    "snia": snia.build_model,
    "core_collapse": core_collapse.build_model,
}
