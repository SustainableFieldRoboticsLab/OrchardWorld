# Two-step checkpoint-restored evaluation of repositioning

267 complete groups from 14 new tree seeds (400000+, never used for training, selection or calibration). Each group: skip, three picks, and each reposition followed by each of the three picks, all from the same restored state. Value of a reposition = realized reward of the move + realized reward of the following pick (the robot may also skip after the move).

Second decision available after the move in 98.5% of reposition branches (otherwise the move detached the fruit or failed; its value is then the move's reward alone).

| first action | mean value [95% CI] | oracle-best share |
|---|---|---|
| skip | +0.000 [+0.000, +0.000] | 30.7% |
| pick-center | -0.060 [-0.222, +0.103] | 30.0% |
| pick-left | -0.336 [-0.468, -0.215] | 8.2% |
| pick-right | -0.404 [-0.496, -0.312] | 4.9% |
| repos-left (+best pick) | -0.009 [-0.180, +0.143] | 11.2% |
| repos-right (+best pick) | -0.010 [-0.190, +0.153] | 15.0% |
| repos-left -> center (fixed) | -0.413 [-0.674, -0.172] | |
| repos-left -> left (fixed) | -0.730 [-0.911, -0.556] | |
| repos-left -> right (fixed) | -0.765 [-0.967, -0.596] | |
| repos-right -> center (fixed) | -0.410 [-0.650, -0.195] | |
| repos-right -> left (fixed) | -0.767 [-0.968, -0.584] | |
| repos-right -> right (fixed) | -0.887 [-1.101, -0.685] | |

A reposition sequence is strictly better than every immediate pick and skip in 26.2% of groups; in those groups it adds +0.694 reward on average.

## Policies (value of the first decision, including the follow-up pick after a move)

| policy | regret vs two-step oracle [95% CI] | value | reposition % |
|---|---|---|---|
| World model (calibrated) | 0.429 [0.368, 0.491] | +0.162 | 2.0 |
| World model, no look-ahead (calibrated) | 0.430 [0.368, 0.491] | +0.161 | 0.0 |
| World model (uncalibrated) | 0.435 [0.374, 0.499] | +0.156 | 0.4 |
| World model + counterfactual data (calibrated) | 0.439 [0.388, 0.492] | +0.152 | 2.5 |
| WM without future-state objectives (calibrated) | 0.447 [0.396, 0.502] | +0.144 | 0.0 |
| GBM, two-step look-ahead (calibrated) | 0.446 [0.372, 0.516] | +0.145 | 0.0 |
| GBM, no look-ahead (calibrated) | 0.446 [0.373, 0.516] | +0.145 | 0.0 |
| Selective detector | 0.550 [0.480, 0.626] | +0.041 | 0.0 |
| Detect-and-pick | 0.651 [0.536, 0.762] | -0.060 | 0.0 |
| Always skip | 0.591 [0.511, 0.666] | +0.000 | 0.0 |

- regret World model (calibrated) − World model, no look-ahead (calibrated): -0.001 [-0.007, +0.004], p=0.6912
- regret World model (calibrated) − Detect-and-pick: -0.222 [-0.316, -0.119], p=0.0002
- regret World model (calibrated) − Selective detector: -0.121 [-0.176, -0.072], p=0.0001
- regret World model (calibrated) − GBM, two-step look-ahead (calibrated): -0.018 [-0.049, +0.018], p=0.3282
- regret GBM, two-step look-ahead (calibrated) − GBM, no look-ahead (calibrated): +0.000 [+0.000, +0.000], p=1.0000
- regret World model (calibrated) − WM without future-state objectives (calibrated): -0.019 [-0.043, +0.005], p=0.1314

## Look-ahead accuracy: predicted vs realized value of each reposition sequence

- World model (calibrated): mean predicted -0.659 vs realized -0.656; correlation 0.510; within-state concordance over the six move->pick sequences 0.637 (264 groups)
- GBM two-step (calibrated): mean predicted -0.721 vs realized -0.656; correlation 0.457; within-state concordance over the six move->pick sequences 0.616 (264 groups)
