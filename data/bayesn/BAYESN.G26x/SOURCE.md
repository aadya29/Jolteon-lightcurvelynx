# BayeSN G26x ("G26 extended") model

- Source: https://github.com/mattgrayling/bayesn-td, branch `refactor`, commit `da05e90`
  (2026-04-17), file `bayesn_td/model_files/G26x_model/BAYESN.YAML` (git blob `bbff0c48`).
  The variants `BAYESN0.01.YAML` / `BAYESN0.02.YAML` in that directory were not copied.
- `BAYESN.YAML` is the unmodified file. The `.txt` files were generated from it for
  lightcurvelynx's `BayesnModel`, which reads `W0.txt`, `W1.txt`, `l_knots.txt`, `tau_knots.txt`.
  `L_Sigma_epsilon.txt` and `M0_sigma0_muR_sigmaR_tauA.txt` are written for completeness.
- Coverage: rest frame 2800-18500 A (L_KNOTS), phase -10 to 85 d (TAU_KNOTS).
- Globals: M0 = -19.5, sigma0 = 0.109, R_V ~ Normal(muR = 2.185, sigmaR = 0.664), tauA = 0.316.
- Not listed in bayesn-td's model_files/README.md; there is no published reference for it yet.
- Licence: bayesn-td is MIT-licensed, "Copyright (c) 2024 Matt Grayling"; this copy is redistributed
  under that licence.
