# Run-to-run variability (same controller, same 16 seeds)

## World model, calibrated: Table 5 (n=16), noise-free cell (n=16), re-run (n=16)

| run | harvest_success | contact_rate | damage_rate | skip_rate | throughput | safe_return |
|---|---|---|---|---|---|---|
| Table 5 | 56.4 [49.6, 63.4] | 37.4 [26.7, 48.5] | 21.9 [16.7, 27.2] | 64.4 [57.2, 70.5] | 0.559 [0.453, 0.668] | 0.194 [0.122, 0.270] |
| noise-free cell | 56.1 [49.1, 63.5] | 38.4 [27.7, 48.5] | 28.5 [19.0, 38.1] | 61.1 [50.6, 69.1] | 0.559 [0.461, 0.668] | 0.116 [0.008, 0.231] |
| re-run | 54.1 [45.6, 63.7] | 43.2 [31.6, 54.1] | 23.0 [16.0, 30.1] | 62.4 [52.1, 70.1] | 0.504 [0.406, 0.617] | 0.127 [0.026, 0.231] |

- Table 5 − noise-free cell: harvest_success +0.3 [-5.3, +5.8], t=+0.10, p=0.918, W p=0.820, 8/16>0; contact_rate -1.0 [-7.6, +5.9], t=-0.28, p=0.782, W p=0.826, 7/16>0; damage_rate -6.5 [-14.2, +0.6], t=-1.67, p=0.116, W p=0.140, 4/16>0; skip_rate +3.3 [-0.3, +7.4], t=+1.64, p=0.121, W p=0.112, 9/16>0; throughput +0.000 [-0.070, +0.070], t=+0.00, p=1.000, W p=0.944, 6/16>0; safe_return +0.079 [-0.021, +0.185], t=+1.45, p=0.167, W p=0.231, 10/16>0
- Table 5 − re-run: harvest_success +2.3 [-6.3, +10.4], t=+0.52, p=0.611, W p=0.632, 10/16>0; contact_rate -5.7 [-11.3, -0.1], t=-1.93, p=0.073, W p=0.050, 4/16>0; damage_rate -1.1 [-7.5, +5.9], t=-0.32, p=0.757, W p=0.501, 7/16>0; skip_rate +2.0 [-1.5, +6.0], t=+1.02, p=0.326, W p=0.464, 11/16>0; throughput +0.055 [-0.039, +0.156], t=+1.06, p=0.306, W p=0.325, 7/16>0; safe_return +0.068 [-0.001, +0.141], t=+1.77, p=0.098, W p=0.144, 10/16>0
- noise-free cell − re-run: harvest_success +2.0 [-6.2, +9.7], t=+0.46, p=0.649, W p=0.495, 9/16>0; contact_rate -4.7 [-11.4, +2.3], t=-1.31, p=0.209, W p=0.158, 5/16>0; damage_rate +5.4 [-2.3, +12.5], t=+1.39, p=0.186, W p=0.158, 10/16>0; skip_rate -1.3 [-4.8, +1.6], t=-0.76, p=0.458, W p=0.733, 7/16>0; throughput +0.055 [-0.020, +0.129], t=+1.37, p=0.191, W p=0.190, 9/16>0; safe_return -0.011 [-0.090, +0.065], t=-0.27, p=0.791, W p=0.900, 9/16>0
- within-seed run-to-run SD: harvest_success 10.776, contact_rate 9.788, damage_rate 10.947, skip_rate 5.474, throughput 0.122, safe_return 0.130

## Detect-and-pick: Table 5 (n=16), noise-free cell (n=16)

| run | harvest_success | contact_rate | damage_rate | skip_rate | throughput | safe_return |
|---|---|---|---|---|---|---|
| Table 5 | 33.1 [26.8, 40.8] | 61.6 [49.7, 71.9] | 36.2 [29.6, 42.7] | 19.7 [15.7, 23.3] | 0.832 [0.680, 0.988] | -0.678 [-0.970, -0.390] |
| noise-free cell | 32.8 [27.4, 38.9] | 60.9 [52.6, 69.0] | 32.2 [26.8, 37.7] | 21.8 [19.0, 24.3] | 0.883 [0.676, 1.109] | -0.532 [-0.805, -0.239] |

- Table 5 − noise-free cell: harvest_success +0.3 [-3.8, +4.9], t=+0.13, p=0.896, W p=0.959, 9/16>0; contact_rate +0.7 [-4.2, +4.7], t=+0.29, p=0.777, W p=0.464, 11/16>0; damage_rate +4.0 [-1.7, +9.8], t=+1.29, p=0.217, W p=0.231, 10/16>0; skip_rate -2.1 [-5.9, +1.2], t=-1.08, p=0.296, W p=0.632, 8/16>0; throughput -0.051 [-0.180, +0.066], t=-0.80, p=0.439, W p=0.581, 6/16>0; safe_return -0.146 [-0.340, +0.053], t=-1.41, p=0.179, W p=0.211, 6/16>0
- within-seed run-to-run SD: harvest_success 6.265, contact_rate 6.434, damage_rate 8.929, skip_rate 5.398, throughput 0.178, safe_return 0.301

## Per-seed mean of the three calibrated-planner runs

| harvest_success 55.6 [49.2, 62.4] | contact_rate 39.7 [29.5, 49.8] | damage_rate 24.5 [18.1, 31.1] | skip_rate 62.7 [53.5, 69.6] | throughput 0.540 [0.449, 0.637] | safe_return 0.146 [0.065, 0.234] |

- **WM-cal (3-run mean) − Detect-and-pick (Table 5)**: harvest_success +22.4 [+16.3, +28.9], t=+6.77, p=0.000, W p=0.000, 16/16>0; contact_rate -21.9 [-26.9, -16.6], t=-7.98, p=0.000, W p=0.001, 0/16>0; damage_rate -11.7 [-16.7, -6.5], t=-4.31, p=0.001, W p=0.001, 3/16>0; skip_rate +42.9 [+36.8, +48.4], t=+14.11, p=0.000, W p=0.000, 16/16>0; throughput -0.292 [-0.368, -0.221], t=-7.51, p=0.000, W p=0.000, 0/16>0; safe_return +0.823 [+0.566, +1.081], t=+6.03, p=0.000, W p=0.000, 16/16>0
- **WM-cal (3-run mean) − Reactive retry**: harvest_success +25.4 [+19.1, +32.0], t=+7.50, p=0.000, W p=0.000, 16/16>0; contact_rate -23.5 [-27.6, -19.3], t=-10.73, p=0.000, W p=0.000, 0/16>0; damage_rate -4.9 [-9.4, -0.3], t=-2.07, p=0.056, W p=0.058, 4/16>0; skip_rate +56.1 [+48.1, +62.5], t=+14.45, p=0.000, W p=0.000, 16/16>0; throughput -0.432 [-0.531, -0.339], t=-8.46, p=0.000, W p=0.000, 0/16>0; safe_return +0.838 [+0.571, +1.109], t=+5.85, p=0.000, W p=0.000, 16/16>0
- **WM-cal (3-run mean) − Selective detector**: harvest_success +13.5 [+4.9, +21.8], t=+3.00, p=0.009, W p=0.018, 14/16>0; contact_rate -5.3 [-10.0, +0.1], t=-1.97, p=0.068, W p=0.053, 4/16>0; damage_rate -4.1 [-16.8, +6.0], t=-0.68, p=0.509, W p=0.744, 7/16>0; skip_rate -6.7 [-16.6, +1.2], t=-1.41, p=0.180, W p=0.159, 6/16>0; throughput +0.170 [+0.112, +0.232], t=+5.46, p=0.000, W p=0.001, 15/16>0; safe_return +0.191 [+0.101, +0.289], t=+3.89, p=0.001, W p=0.001, 14/16>0
- **WM-cal (3-run mean) − World model, uncalibrated**: harvest_success +10.5 [+5.9, +15.3], t=+4.31, p=0.001, W p=0.000, 14/16>0; contact_rate -9.3 [-13.1, -5.5], t=-4.67, p=0.000, W p=0.002, 3/16>0; damage_rate -5.7 [-11.3, -0.5], t=-2.02, p=0.062, W p=0.093, 6/16>0; skip_rate +7.2 [+5.0, +9.5], t=+6.13, p=0.000, W p=0.000, 16/16>0; throughput -0.018 [-0.094, +0.055], t=-0.47, p=0.647, W p=0.469, 7/16>0; safe_return +0.177 [+0.112, +0.241], t=+5.17, p=0.000, W p=0.000, 14/16>0
- **WM-cal (3-run mean) − GBM, two-step look-ahead**: harvest_success -4.3 [-10.0, +1.4], t=-1.43, p=0.172, W p=0.144, 6/16>0; contact_rate +6.8 [+1.1, +13.4], t=+2.10, p=0.053, W p=0.027, 11/16>0; damage_rate -0.4 [-5.9, +5.1], t=-0.13, p=0.895, W p=0.900, 7/16>0; skip_rate -7.8 [-12.4, -3.0], t=-3.20, p=0.006, W p=0.006, 4/16>0; throughput +0.052 [-0.030, +0.129], t=+1.25, p=0.230, W p=0.233, 9/16>0; safe_return -0.045 [-0.137, +0.046], t=-0.94, p=0.363, W p=0.433, 8/16>0
- **WM-cal (3-run mean) − GBM, no look-ahead**: harvest_success -0.8 [-6.0, +4.0], t=-0.31, p=0.760, W p=0.782, 7/16>0; contact_rate -0.6 [-5.2, +3.7], t=-0.26, p=0.796, W p=0.955, 8/16>0; damage_rate -0.6 [-9.2, +7.1], t=-0.14, p=0.887, W p=0.856, 9/16>0; skip_rate -4.6 [-9.4, +0.1], t=-1.90, p=0.077, W p=0.083, 5/16>0; throughput +0.087 [+0.018, +0.155], t=+2.40, p=0.030, W p=0.032, 12/16>0; safe_return -0.006 [-0.058, +0.052], t=-0.22, p=0.830, W p=0.495, 6/16>0
- **WM-cal (3-run mean) − WM-cal, no look-ahead (gamma=0)**: harvest_success +2.9 [-3.4, +9.1], t=+0.90, p=0.383, W p=0.464, 9/16>0; contact_rate -3.7 [-6.9, -0.8], t=-2.32, p=0.035, W p=0.031, 3/16>0; damage_rate -0.8 [-3.5, +1.7], t=-0.59, p=0.561, W p=0.980, 10/16>0; skip_rate -3.1 [-5.7, -0.6], t=-2.29, p=0.037, W p=0.029, 4/16>0; throughput +0.052 [+0.001, +0.098], t=+2.08, p=0.055, W p=0.078, 13/16>0; safe_return +0.060 [-0.002, +0.125], t=+1.80, p=0.093, W p=0.130, 11/16>0
- **WM-cal (3-run mean) − WM without future-state objectives**: harvest_success -3.9 [-10.9, +2.9], t=-1.09, p=0.293, W p=0.252, 7/16>0; contact_rate +6.0 [-1.4, +13.7], t=+1.52, p=0.150, W p=0.173, 9/16>0; damage_rate +8.4 [+3.8, +13.0], t=+3.48, p=0.003, W p=0.005, 14/16>0; skip_rate -15.5 [-22.6, -10.3], t=-4.70, p=0.000, W p=0.000, 1/16>0; throughput +0.146 [+0.064, +0.221], t=+3.44, p=0.004, W p=0.010, 14/16>0; safe_return -0.051 [-0.133, +0.012], t=-1.31, p=0.209, W p=0.464, 8/16>0
