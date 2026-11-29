# Checkpoint-restored (counterfactual) evaluation protocol

Partitions (tree-seed % 10, as for the random-action data): train: 2973 groups from 176 seeds, val: 353 groups from 22 seeds, test: 371 groups from 23 seeds.
Models using counterfactual data: only 'fullcf' (random-action training rows + counterfactual TRAIN groups; checkpoint chosen on the common validation rows; Platt and theta from the random-action validation trees). All other models never see counterfactual data.
## All six actions, one-step realized reward (as in the paper)

Test groups 371; groups with a tie for the oracle action 3 (ties broken towards skip, then the lower action index); oracle = skip in 55.5% of test groups.

| policy | regret [95% CI] | per training seed | best-action rate | skip % | reposition % |
|---|---|---|---|---|---|
| World model (uncalibrated) | 0.276 [0.233, 0.324] | 0.285/0.266/0.278 | 0.58 | 47.7 | 0.0 |
| World model (calibrated) | 0.283 [0.240, 0.330] | 0.292/0.272/0.284 | 0.57 | 51.9 | 1.6 |
| World model, no look-ahead (calibrated) | 0.276 [0.232, 0.323] | 0.287/0.267/0.275 | 0.59 | 52.4 | 0.0 |
| World model + counterfactual data (calibrated) | 0.251 [0.212, 0.294] | 0.236/0.265/0.252 | 0.69 | 66.7 | 1.7 |
| No action input (calibrated) | 0.334 [0.280, 0.390] | 0.323/0.304/0.375 | 0.46 | 48.5 | 11.4 |
| GBM, two-step look-ahead (calibrated) | 0.265 [0.229, 0.301] | 0.265 | 0.65 | 63.9 | 0.0 |
| GBM, no look-ahead (calibrated) | 0.265 [0.228, 0.302] | 0.265 | 0.65 | 63.9 | 0.0 |
| Selective detector | 0.356 [0.315, 0.403] | 0.356 | 0.60 | 73.0 | 0.0 |
| Detect-and-pick | 0.453 [0.384, 0.517] | 0.453 | 0.49 | 0.0 | 0.0 |
| Always skip | 0.400 [0.343, 0.458] | 0.400 | nan | 100.0 | 0.0 |

Paired regret differences (row minus column policy; tree-seed cluster bootstrap over test groups):
- World model (calibrated) − Detect-and-pick: -0.170 [-0.240, -0.091], p=0.0001
- World model (calibrated) − Selective detector: -0.073 [-0.118, -0.034], p=0.0001
- World model (calibrated) − Always skip: -0.117 [-0.187, -0.053], p=0.0008
- World model (uncalibrated) − Detect-and-pick: -0.176 [-0.245, -0.097], p=0.0001
- World model (uncalibrated) − Selective detector: -0.080 [-0.125, -0.038], p=0.0002
- World model (calibrated) − GBM, two-step look-ahead (calibrated): +0.018 [-0.012, +0.048], p=0.2468
- World model (calibrated) − GBM, no look-ahead (calibrated): +0.018 [-0.011, +0.049], p=0.2354
- World model (calibrated) − World model, no look-ahead (calibrated): +0.006 [+0.002, +0.012], p=0.0001
- World model + counterfactual data (calibrated) − World model (calibrated): -0.032 [-0.059, -0.006], p=0.0146
- GBM, two-step look-ahead (calibrated) − Selective detector: -0.091 [-0.146, -0.042], p=0.0001

## Picks and skip only (repositioning removed from oracle and policies)

Test groups 371; groups with a tie for the oracle action 3 (ties broken towards skip, then the lower action index); oracle = skip in 55.5% of test groups.

| policy | regret [95% CI] | per training seed | best-action rate | skip % | reposition % |
|---|---|---|---|---|---|
| World model (uncalibrated) | 0.270 [0.228, 0.315] | 0.265/0.266/0.278 | 0.65 | 52.9 | 0.0 |
| World model (calibrated) | 0.276 [0.232, 0.324] | 0.287/0.267/0.275 | 0.64 | 52.4 | 0.0 |
| World model, no look-ahead (calibrated) | 0.276 [0.233, 0.323] | 0.287/0.267/0.275 | 0.64 | 52.4 | 0.0 |
| World model + counterfactual data (calibrated) | 0.249 [0.210, 0.291] | 0.236/0.265/0.245 | 0.73 | 65.5 | 0.0 |
| No action input (calibrated) | 0.289 [0.244, 0.337] | 0.284/0.297/0.285 | 0.65 | 43.9 | 0.0 |
| GBM, two-step look-ahead (calibrated) | 0.265 [0.228, 0.301] | 0.265 | 0.71 | 63.9 | 0.0 |
| GBM, no look-ahead (calibrated) | 0.265 [0.230, 0.301] | 0.265 | 0.71 | 63.9 | 0.0 |
| Selective detector | 0.356 [0.315, 0.402] | 0.356 | 0.67 | 73.0 | 0.0 |
| Detect-and-pick | 0.453 [0.385, 0.517] | 0.453 | 0.59 | 0.0 | 0.0 |
| Always skip | 0.400 [0.341, 0.458] | 0.400 | nan | 100.0 | 0.0 |

Paired regret differences (row minus column policy; tree-seed cluster bootstrap over test groups):
- World model (calibrated) − Detect-and-pick: -0.176 [-0.247, -0.096], p=0.0001
- World model (calibrated) − Selective detector: -0.080 [-0.126, -0.039], p=0.0001
- World model (calibrated) − Always skip: -0.124 [-0.193, -0.059], p=0.0002
- World model (uncalibrated) − Detect-and-pick: -0.183 [-0.252, -0.107], p=0.0001
- World model (uncalibrated) − Selective detector: -0.087 [-0.131, -0.045], p=0.0001
- World model (calibrated) − GBM, two-step look-ahead (calibrated): +0.011 [-0.016, +0.039], p=0.4212
- World model (calibrated) − GBM, no look-ahead (calibrated): +0.011 [-0.016, +0.040], p=0.4386
- World model (calibrated) − World model, no look-ahead (calibrated): +0.000 [+0.000, +0.000], p=1.0000
- World model + counterfactual data (calibrated) − World model (calibrated): -0.028 [-0.052, -0.005], p=0.0178
- GBM, two-step look-ahead (calibrated) − Selective detector: -0.091 [-0.145, -0.042], p=0.0002

## Sensitivity to the contact definition (test groups, fixed decisions)

| definition | contact rate per executed action (center/left/right/repos-L/repos-R) | regret WM-cal | D&P | selective | GBM2 | WM-cal rank |
|---|---|---|---|---|---|---|
| 2.5 cm, >= 1 frames | 65.2/89.2/90.0/45.0/48.5 | 0.283 | 0.475 | 0.350 | 0.260 | 6 of 9 |
| 2.5 cm, >= 2 frames | 64.7/89.2/89.8/44.7/48.2 | 0.283 | 0.474 | 0.350 | 0.260 | 6 of 9 |
| 2.5 cm, >= 5 frames | 60.4/87.3/87.3/43.4/47.7 | 0.283 | 0.468 | 0.351 | 0.261 | 6 of 9 |
| 5 cm, >= 1 frames | 48.5/67.4/74.4/39.6/44.7 | 0.283 | 0.453 | 0.356 | 0.265 | 6 of 9 |
| 5 cm, >= 2 frames | 48.5/67.4/74.1/39.4/44.7 | 0.283 | 0.453 | 0.356 | 0.265 | 6 of 9 |
| 5 cm, >= 5 frames | 46.9/67.1/73.0/39.4/44.5 | 0.284 | 0.450 | 0.357 | 0.266 | 6 of 9 |
| 10 cm, >= 1 frames | 34.0/41.2/48.2/29.6/35.3 | 0.286 | 0.433 | 0.368 | 0.275 | 6 of 9 |
| 10 cm, >= 2 frames | 34.0/41.2/48.0/29.6/35.3 | 0.286 | 0.433 | 0.368 | 0.275 | 6 of 9 |
| 10 cm, >= 5 frames | 33.4/41.2/47.7/29.6/35.3 | 0.286 | 0.432 | 0.368 | 0.275 | 6 of 9 |

## Planner and evaluation under other penalty weights (theta re-selected on validation)

- default (lambda_b=0.25, lambda_k=1.0): World model + counterfactual data (calibrated) 0.251; GBM, two-step look-ahead (calibrated) 0.265; GBM, no look-ahead (calibrated) 0.265; World model (uncalibrated) 0.276; World model, no look-ahead (calibrated) 0.276; World model (calibrated) 0.283; No action input (calibrated) 0.334; Selective detector 0.356; Always skip 0.400; Detect-and-pick 0.453
- wA (lambda_b=0.5, lambda_k=2.0): World model + counterfactual data (calibrated) 0.278; World model, no look-ahead (calibrated) 0.285; World model (calibrated) 0.285; GBM, two-step look-ahead (calibrated) 0.293; GBM, no look-ahead (calibrated) 0.293; World model (uncalibrated) 0.293; No action input (calibrated) 0.355; Selective detector 0.374; Always skip 0.374; Detect-and-pick 0.823
- wB (lambda_b=0.1, lambda_k=0.5): GBM, two-step look-ahead (calibrated) 0.261; GBM, no look-ahead (calibrated) 0.261; World model (uncalibrated) 0.264; World model, no look-ahead (calibrated) 0.266; World model + counterfactual data (calibrated) 0.269; World model (calibrated) 0.275; Selective detector 0.283; Detect-and-pick 0.303; Always skip 0.461; No action input (calibrated) 0.463
