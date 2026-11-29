# Closed loop, 16 unseen seeds (nominal): new controllers

| controller | n | trunc. | harvest_success | contact_rate | damage_rate | skip_rate | repos_rate | throughput | safe_return | latency ms (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| Detect-and-pick | 16 | 1 | 33.1 [26.8, 40.7] | 61.6 [49.4, 71.8] | 36.2 [29.7, 42.7] | 19.7 [15.8, 23.3] | 0.00 [0.00, 0.00] | 0.832 [0.680, 0.988] | -0.678 [-0.977, -0.382] | nan |
| Reactive retry | 16 | 1 | 30.1 [25.0, 35.9] | 63.2 [53.3, 72.3] | 29.4 [24.2, 34.4] | 6.5 [5.1, 7.9] | 0.00 [0.00, 0.00] | 0.973 [0.805, 1.141] | -0.693 [-0.996, -0.395] | nan |
| Selective detector | 16 | 2 | 42.0 [34.3, 52.2] | 45.0 [32.2, 57.4] | 28.6 [18.3, 41.0] | 69.3 [64.3, 74.5] | 0.00 [0.00, 0.00] | 0.370 [0.301, 0.440] | -0.046 [-0.109, 0.019] | 0.0 |
| World model, calibrated | 16 | 1 | 56.4 [49.6, 63.5] | 37.4 [26.8, 48.6] | 21.9 [16.7, 27.2] | 64.4 [57.0, 70.2] | 0.81 [0.00, 1.83] | 0.559 [0.449, 0.668] | 0.194 [0.122, 0.270] | 35.6 |
| WM-cal, re-run | 16 | 1 | 54.1 [45.5, 63.6] | 43.2 [31.4, 54.1] | 23.0 [15.8, 30.4] | 62.4 [52.4, 70.1] | 0.26 [0.00, 0.78] | 0.504 [0.402, 0.613] | 0.127 [0.026, 0.229] | 66.2 |
| WM-cal, no look-ahead (gamma=0) | 16 | 1 | 52.6 [44.5, 61.1] | 43.4 [32.0, 54.0] | 25.3 [17.7, 33.0] | 65.8 [57.8, 72.8] | 0.00 [0.00, 0.00] | 0.488 [0.402, 0.574] | 0.085 [-0.025, 0.188] | 71.4 |
| WM without future-state objectives | 16 | 2 | 59.5 [49.3, 70.2] | 33.7 [21.7, 46.1] | 16.1 [9.5, 22.5] | 78.2 [74.7, 81.5] | 0.00 [0.00, 0.00] | 0.395 [0.285, 0.520] | 0.196 [0.090, 0.321] | 78.2 |
| GBM, two-step look-ahead | 16 | 1 | 59.9 [52.3, 67.0] | 32.9 [22.8, 43.1] | 24.9 [18.0, 31.9] | 70.5 [62.4, 77.2] | 0.00 [0.00, 0.00] | 0.488 [0.367, 0.605] | 0.191 [0.092, 0.282] | 9.1 |
| GBM, no look-ahead | 16 | 1 | 56.4 [49.3, 64.8] | 40.3 [30.6, 50.1] | 25.1 [14.5, 38.2] | 67.3 [55.5, 76.1] | 0.00 [0.00, 0.00] | 0.453 [0.352, 0.566] | 0.152 [0.059, 0.253] | 9.1 |

## Paired differences (16 seeds; S1 and complete-case S2)

- **World model, calibrated − Detect-and-pick** (S1): harvest_success +23.3 [+15.0, +31.6], t=+5.26, p=0.000, W p=0.000, 14/16>0; contact_rate -24.1 [-30.8, -17.5], t=-6.90, p=0.000, W p=0.001, 0/16>0; damage_rate -14.3 [-19.6, -9.3], t=-5.17, p=0.000, W p=0.000, 2/16>0; skip_rate +44.7 [+40.0, +49.6], t=+17.68, p=0.000, W p=0.000, 16/16>0; throughput -0.273 [-0.363, -0.191], t=-6.04, p=0.000, W p=0.001, 0/16>0; safe_return +0.872 [+0.583, +1.166], t=+5.64, p=0.000, W p=0.000, 15/16>0
- **World model, calibrated − Detect-and-pick** (S2): harvest_success +25.4 [+17.4, +33.2], t=+6.10, p=0.000, W p=0.000, 14/15>0; contact_rate -25.7 [-32.0, -19.7], t=-7.76, p=0.000, W p=0.000, 0/15>0; damage_rate -14.1 [-19.8, -8.6], t=-4.79, p=0.000, W p=0.000, 2/15>0; skip_rate +46.0 [+41.9, +50.8], t=+19.93, p=0.000, W p=0.000, 15/15>0; throughput -0.271 [-0.367, -0.188], t=-5.61, p=0.000, W p=0.001, 0/15>0; safe_return +0.929 [+0.635, +1.213], t=+6.06, p=0.000, W p=0.000, 14/15>0

- **World model, calibrated − Reactive retry** (S1): harvest_success +26.3 [+18.2, +34.4], t=+6.09, p=0.000, W p=0.000, 15/16>0; contact_rate -25.7 [-31.3, -20.5], t=-9.14, p=0.000, W p=0.000, 0/16>0; damage_rate -7.5 [-12.0, -2.5], t=-3.02, p=0.009, W p=0.011, 4/16>0; skip_rate +57.9 [+51.5, +63.5], t=+18.44, p=0.000, W p=0.000, 16/16>0; throughput -0.414 [-0.496, -0.328], t=-9.30, p=0.000, W p=0.000, 0/16>0; safe_return +0.887 [+0.594, +1.200], t=+5.61, p=0.000, W p=0.000, 16/16>0
- **World model, calibrated − Reactive retry** (S2): harvest_success +27.6 [+19.3, +35.8], t=+6.28, p=0.000, W p=0.000, 14/15>0; contact_rate -26.1 [-31.9, -20.3], t=-8.76, p=0.000, W p=0.000, 0/15>0; damage_rate -7.5 [-12.3, -2.3], t=-2.85, p=0.013, W p=0.018, 4/15>0; skip_rate +60.1 [+55.4, +64.5], t=+25.00, p=0.000, W p=0.000, 15/15>0; throughput -0.421 [-0.512, -0.333], t=-8.95, p=0.000, W p=0.001, 0/15>0; safe_return +0.940 [+0.644, +1.239], t=+5.90, p=0.000, W p=0.000, 15/15>0

- **World model, calibrated − Selective detector** (S1): harvest_success +14.4 [+4.2, +23.9], t=+2.73, p=0.016, W p=0.017, 14/16>0; contact_rate -7.5 [-13.4, -1.3], t=-2.31, p=0.035, W p=0.061, 3/16>0; damage_rate -6.7 [-18.0, +2.6], t=-1.24, p=0.233, W p=0.323, 6/16>0; skip_rate -4.9 [-12.9, +2.3], t=-1.22, p=0.240, W p=0.274, 6/16>0; throughput +0.188 [+0.113, +0.264], t=+4.77, p=0.000, W p=0.002, 13/16>0; safe_return +0.240 [+0.143, +0.340], t=+4.66, p=0.000, W p=0.000, 15/16>0
- **World model, calibrated − Selective detector** (S2): harvest_success +15.2 [+7.2, +22.4], t=+3.71, p=0.003, W p=0.006, 13/14>0; contact_rate -7.9 [-14.4, -0.6], t=-2.13, p=0.053, W p=0.078, 3/14>0; damage_rate -2.1 [-9.8, +5.5], t=-0.52, p=0.611, W p=0.626, 6/14>0; skip_rate -1.4 [-6.9, +4.4], t=-0.45, p=0.657, W p=0.626, 6/14>0; throughput +0.161 [+0.089, +0.237], t=+4.10, p=0.001, W p=0.004, 11/14>0; safe_return +0.216 [+0.114, +0.325], t=+3.94, p=0.002, W p=0.001, 13/14>0

- **World model, calibrated − WM-cal, re-run** (S1): harvest_success +2.3 [-6.2, +10.3], t=+0.52, p=0.611, W p=0.632, 10/16>0; contact_rate -5.7 [-11.5, -0.1], t=-1.93, p=0.073, W p=0.050, 4/16>0; damage_rate -1.1 [-7.6, +5.8], t=-0.32, p=0.757, W p=0.501, 7/16>0; skip_rate +2.0 [-1.4, +6.1], t=+1.02, p=0.326, W p=0.464, 11/16>0; throughput +0.055 [-0.039, +0.160], t=+1.06, p=0.306, W p=0.325, 7/16>0; safe_return +0.068 [-0.003, +0.140], t=+1.77, p=0.098, W p=0.144, 10/16>0
- **World model, calibrated − WM-cal, re-run** (S2): harvest_success +4.6 [-3.0, +11.9], t=+1.18, p=0.256, W p=0.330, 10/15>0; contact_rate -6.1 [-12.2, -0.3], t=-1.94, p=0.073, W p=0.050, 4/15>0; damage_rate -3.4 [-8.8, +1.9], t=-1.20, p=0.252, W p=0.233, 6/15>0; skip_rate +0.5 [-2.1, +2.9], t=+0.36, p=0.727, W p=0.720, 10/15>0; throughput +0.042 [-0.054, +0.146], t=+0.78, p=0.448, W p=0.503, 6/15>0; safe_return +0.077 [+0.003, +0.155], t=+1.94, p=0.072, W p=0.095, 10/15>0

- **World model, calibrated − WM-cal, no look-ahead (gamma=0)** (S1): harvest_success +3.8 [-2.6, +10.2], t=+1.13, p=0.277, W p=0.249, 9/16>0; contact_rate -6.0 [-11.2, -1.1], t=-2.26, p=0.039, W p=0.041, 3/16>0; damage_rate -3.4 [-8.8, +1.5], t=-1.23, p=0.238, W p=0.382, 5/16>0; skip_rate -1.4 [-3.5, +0.8], t=-1.18, p=0.257, W p=0.363, 5/16>0; throughput +0.070 [+0.004, +0.133], t=+2.09, p=0.054, W p=0.067, 9/16>0; safe_return +0.109 [+0.022, +0.208], t=+2.22, p=0.043, W p=0.074, 11/16>0
- **World model, calibrated − WM-cal, no look-ahead (gamma=0)** (S2): harvest_success +4.1 [-2.8, +10.9], t=+1.13, p=0.278, W p=0.249, 9/15>0; contact_rate -6.4 [-11.8, -1.3], t=-2.28, p=0.039, W p=0.041, 3/15>0; damage_rate -3.6 [-9.5, +1.6], t=-1.23, p=0.238, W p=0.382, 5/15>0; skip_rate -1.4 [-3.8, +0.9], t=-1.18, p=0.258, W p=0.389, 5/15>0; throughput +0.075 [+0.008, +0.142], t=+2.10, p=0.054, W p=0.067, 9/15>0; safe_return +0.116 [+0.024, +0.217], t=+2.24, p=0.042, W p=0.073, 10/15>0

- **World model, calibrated − WM without future-state objectives** (S1): harvest_success -3.1 [-11.1, +5.1], t=-0.72, p=0.485, W p=0.423, 7/16>0; contact_rate +3.8 [-4.0, +11.1], t=+0.97, p=0.348, W p=0.198, 10/16>0; damage_rate +5.9 [-0.4, +12.3], t=+1.75, p=0.101, W p=0.103, 9/16>0; skip_rate -13.7 [-18.6, -9.8], t=-5.82, p=0.000, W p=0.000, 0/16>0; throughput +0.164 [+0.062, +0.262], t=+3.09, p=0.008, W p=0.011, 12/16>0; safe_return -0.002 [-0.079, +0.062], t=-0.05, p=0.960, W p=0.706, 9/16>0
- **World model, calibrated − WM without future-state objectives** (S2): harvest_success -1.5 [-9.6, +6.7], t=-0.34, p=0.740, W p=0.572, 6/14>0; contact_rate +4.1 [-4.5, +12.3], t=+0.92, p=0.376, W p=0.221, 9/14>0; damage_rate +2.7 [-2.7, +8.2], t=+0.93, p=0.370, W p=0.315, 7/14>0; skip_rate -12.5 [-15.7, -9.8], t=-8.11, p=0.000, W p=0.000, 0/14>0; throughput +0.188 [+0.085, +0.281], t=+3.61, p=0.003, W p=0.006, 11/14>0; safe_return +0.033 [-0.023, +0.084], t=+1.14, p=0.277, W p=0.296, 9/14>0

- **World model, calibrated − GBM, two-step look-ahead** (S1): harvest_success -3.5 [-8.5, +1.6], t=-1.28, p=0.221, W p=0.281, 6/16>0; contact_rate +4.5 [-2.5, +11.6], t=+1.22, p=0.242, W p=0.281, 9/16>0; damage_rate -2.9 [-10.4, +4.1], t=-0.77, p=0.456, W p=0.570, 7/16>0; skip_rate -6.0 [-10.5, -1.7], t=-2.67, p=0.017, W p=0.023, 3/16>0; throughput +0.070 [-0.023, +0.164], t=+1.43, p=0.172, W p=0.196, 9/16>0; safe_return +0.003 [-0.095, +0.111], t=+0.06, p=0.951, W p=0.980, 8/16>0
- **World model, calibrated − GBM, two-step look-ahead** (S2): harvest_success -3.7 [-9.2, +1.5], t=-1.28, p=0.222, W p=0.303, 6/15>0; contact_rate +4.8 [-2.8, +12.3], t=+1.22, p=0.243, W p=0.303, 9/15>0; damage_rate -3.1 [-11.1, +4.3], t=-0.76, p=0.457, W p=0.599, 7/15>0; skip_rate -6.4 [-11.0, -2.0], t=-2.71, p=0.017, W p=0.022, 3/15>0; throughput +0.075 [-0.025, +0.175], t=+1.44, p=0.173, W p=0.196, 9/15>0; safe_return +0.003 [-0.102, +0.119], t=+0.06, p=0.954, W p=0.978, 7/15>0

- **World model, calibrated − GBM, no look-ahead** (S1): harvest_success +0.0 [-7.8, +7.8], t=+0.01, p=0.993, W p=0.744, 10/16>0; contact_rate -2.9 [-9.5, +4.1], t=-0.81, p=0.431, W p=0.397, 6/16>0; damage_rate -3.2 [-13.7, +6.6], t=-0.59, p=0.565, W p=0.744, 7/16>0; skip_rate -2.8 [-7.3, +2.4], t=-1.10, p=0.291, W p=0.144, 5/16>0; throughput +0.105 [-0.004, +0.199], t=+1.96, p=0.069, W p=0.086, 12/16>0; safe_return +0.042 [-0.041, +0.138], t=+0.88, p=0.394, W p=0.632, 9/16>0
- **World model, calibrated − GBM, no look-ahead** (S2): harvest_success +2.3 [-4.6, +9.0], t=+0.62, p=0.547, W p=0.421, 10/15>0; contact_rate -3.1 [-10.0, +4.2], t=-0.81, p=0.432, W p=0.397, 6/15>0; damage_rate -5.6 [-16.2, +3.6], t=-1.09, p=0.294, W p=0.454, 6/15>0; skip_rate -4.7 [-8.5, -1.1], t=-2.41, p=0.030, W p=0.035, 4/15>0; throughput +0.096 [-0.013, +0.200], t=+1.70, p=0.112, W p=0.131, 11/15>0; safe_return +0.050 [-0.044, +0.151], t=+0.98, p=0.342, W p=0.524, 9/15>0

- **GBM, two-step look-ahead − GBM, no look-ahead** (S1): harvest_success +3.5 [-6.0, +12.5], t=+0.72, p=0.481, W p=0.464, 11/16>0; contact_rate -7.4 [-13.1, -1.6], t=-2.46, p=0.027, W p=0.053, 3/16>0; damage_rate -0.2 [-11.4, +8.8], t=-0.04, p=0.966, W p=0.470, 10/16>0; skip_rate +3.2 [-1.7, +8.7], t=+1.17, p=0.261, W p=0.363, 9/16>0; throughput +0.035 [-0.055, +0.125], t=+0.75, p=0.463, W p=0.468, 9/16>0; safe_return +0.039 [-0.063, +0.142], t=+0.72, p=0.484, W p=0.597, 8/16>0
- **GBM, two-step look-ahead − GBM, no look-ahead** (S2): harvest_success +5.9 [-2.6, +14.3], t=+1.34, p=0.203, W p=0.229, 11/15>0; contact_rate -7.9 [-13.9, -1.9], t=-2.49, p=0.026, W p=0.055, 3/15>0; damage_rate -2.5 [-13.8, +5.9], t=-0.47, p=0.647, W p=0.701, 9/15>0; skip_rate +1.7 [-2.6, +6.7], t=+0.70, p=0.494, W p=0.594, 8/15>0; throughput +0.021 [-0.071, +0.108], t=+0.44, p=0.668, W p=0.673, 8/15>0; safe_return +0.047 [-0.059, +0.157], t=+0.81, p=0.430, W p=0.489, 8/15>0

- **GBM, two-step look-ahead − Selective detector** (S1): harvest_success +17.8 [+7.6, +27.1], t=+3.47, p=0.003, W p=0.009, 13/16>0; contact_rate -12.0 [-19.7, -4.7], t=-3.07, p=0.008, W p=0.013, 2/16>0; damage_rate -3.7 [-15.6, +6.9], t=-0.64, p=0.533, W p=0.460, 5/16>0; skip_rate +1.1 [-9.0, +9.8], t=+0.23, p=0.824, W p=0.632, 9/16>0; throughput +0.118 [+0.023, +0.221], t=+2.25, p=0.040, W p=0.042, 10/16>0; safe_return +0.237 [+0.117, +0.351], t=+3.86, p=0.002, W p=0.004, 12/16>0
- **GBM, two-step look-ahead − Selective detector** (S2): harvest_success +19.3 [+11.6, +26.3], t=+4.99, p=0.000, W p=0.001, 12/14>0; contact_rate -13.5 [-21.7, -5.3], t=-3.09, p=0.009, W p=0.019, 2/14>0; damage_rate +0.8 [-7.6, +9.8], t=+0.17, p=0.867, W p=0.861, 5/14>0; skip_rate +6.1 [-1.2, +13.2], t=+1.60, p=0.134, W p=0.153, 9/14>0; throughput +0.067 [-0.013, +0.147], t=+1.61, p=0.132, W p=0.140, 8/14>0; safe_return +0.211 [+0.085, +0.336], t=+3.18, p=0.007, W p=0.017, 10/14>0

- **WM without future-state objectives − GBM, no look-ahead** (S1): harvest_success +3.1 [-3.2, +10.1], t=+0.90, p=0.384, W p=0.470, 8/16>0; contact_rate -6.7 [-17.7, +3.1], t=-1.23, p=0.237, W p=0.256, 6/16>0; damage_rate -9.0 [-18.3, -2.1], t=-2.12, p=0.051, W p=0.023, 3/16>0; skip_rate +10.9 [+4.5, +20.0], t=+2.63, p=0.019, W p=0.001, 15/16>0; throughput -0.059 [-0.121, +0.012], t=-1.70, p=0.110, W p=0.069, 3/16>0; safe_return +0.044 [-0.044, +0.153], t=+0.85, p=0.410, W p=1.000, 7/16>0
- **WM without future-state objectives − GBM, no look-ahead** (S2): harvest_success +1.8 [-4.8, +8.9], t=+0.50, p=0.626, W p=0.753, 7/14>0; contact_rate -6.3 [-18.6, +4.4], t=-1.02, p=0.325, W p=0.391, 6/14>0; damage_rate -8.4 [-18.4, -1.3], t=-1.80, p=0.095, W p=0.041, 3/14>0; skip_rate +7.0 [+3.1, +11.1], t=+3.38, p=0.005, W p=0.004, 13/14>0; throughput -0.089 [-0.138, -0.040], t=-3.33, p=0.005, W p=0.009, 2/14>0; safe_return +0.003 [-0.062, +0.075], t=+0.07, p=0.944, W p=0.715, 6/14>0

- **WM-cal, no look-ahead (gamma=0) − WM without future-state objectives** (S1): harvest_success -6.9 [-14.0, +1.4], t=-1.72, p=0.106, W p=0.044, 3/16>0; contact_rate +9.8 [+3.7, +16.3], t=+2.97, p=0.010, W p=0.009, 11/16>0; damage_rate +9.2 [+3.4, +15.5], t=+2.93, p=0.010, W p=0.011, 11/16>0; skip_rate -12.4 [-18.2, -7.3], t=-4.21, p=0.001, W p=0.000, 2/16>0; throughput +0.094 [+0.004, +0.176], t=+2.05, p=0.058, W p=0.069, 10/16>0; safe_return -0.111 [-0.206, -0.029], t=-2.40, p=0.030, W p=0.044, 5/16>0
- **WM-cal, no look-ahead (gamma=0) − WM without future-state objectives** (S2): harvest_success -5.7 [-12.6, +2.6], t=-1.40, p=0.184, W p=0.075, 2/14>0; contact_rate +9.6 [+3.1, +16.8], t=+2.67, p=0.019, W p=0.015, 10/14>0; damage_rate +5.8 [+1.2, +10.5], t=+2.40, p=0.032, W p=0.034, 9/14>0; skip_rate -11.0 [-15.8, -6.6], t=-4.52, p=0.001, W p=0.001, 2/14>0; throughput +0.112 [+0.036, +0.188], t=+2.72, p=0.017, W p=0.026, 9/14>0; safe_return -0.081 [-0.160, -0.008], t=-2.03, p=0.063, W p=0.153, 5/14>0

- **WM-cal, no look-ahead (gamma=0) − GBM, no look-ahead** (S1): harvest_success -3.8 [-11.7, +4.7], t=-0.88, p=0.395, W p=0.323, 6/16>0; contact_rate +3.1 [-2.8, +8.6], t=+1.02, p=0.323, W p=0.177, 11/16>0; damage_rate +0.2 [-8.6, +8.5], t=+0.04, p=0.966, W p=0.925, 8/16>0; skip_rate -1.5 [-7.0, +4.3], t=-0.49, p=0.631, W p=0.433, 5/16>0; throughput +0.035 [-0.047, +0.121], t=+0.78, p=0.450, W p=0.418, 7/16>0; safe_return -0.067 [-0.140, +0.000], t=-1.78, p=0.095, W p=0.175, 8/16>0
- **WM-cal, no look-ahead (gamma=0) − GBM, no look-ahead** (S2): harvest_success -1.8 [-9.2, +6.2], t=-0.44, p=0.666, W p=0.524, 6/15>0; contact_rate +3.3 [-3.3, +9.1], t=+1.02, p=0.324, W p=0.177, 11/15>0; damage_rate -2.0 [-10.5, +5.5], t=-0.47, p=0.642, W p=0.600, 7/15>0; skip_rate -3.3 [-8.2, +1.8], t=-1.23, p=0.239, W p=0.208, 4/15>0; throughput +0.021 [-0.062, +0.108], t=+0.45, p=0.657, W p=0.635, 6/15>0; safe_return -0.066 [-0.144, +0.009], t=-1.65, p=0.120, W p=0.252, 8/15>0

## Penalty weights wA: lambda_b=0.5, lambda_k=2.0 (evaluation reward uses the same weights)

| controller | success | contact | damage | fpm | return (re-weighted) |
|---|---|---|---|---|---|
| WM-cal planned with weights wA | 63.6 [54.1, 73.4] | 30.7 [21.6, 39.9] | 19.6 [12.7, 27.2] | 0.277 [0.203, 0.352] | 0.011 [-0.056, 0.074] |
| Selective planned with weights wA | 0.0 [nan, nan] | 0.0 [nan, nan] | 0.0 [nan, nan] | 0.000 [0.000, 0.000] | -0.000 [-0.000, 0.000] |
| WM-cal (default planner) | 56.4 [49.6, 63.4] | 37.4 [26.8, 48.5] | 21.9 [16.7, 27.4] | 0.559 [0.449, 0.668] | -0.141 [-0.295, 0.002] |
| Selective (default) | 42.0 [34.2, 52.0] | 45.0 [32.1, 57.3] | 28.6 [18.6, 41.0] | 0.370 [0.302, 0.441] | -0.437 [-0.614, -0.263] |
| Detect-and-pick | 33.1 [26.8, 40.5] | 61.6 [49.9, 71.8] | 36.2 [29.6, 42.9] | 0.832 [0.676, 0.988] | -2.127 [-2.739, -1.496] |
| Reactive retry | 30.1 [24.9, 36.0] | 63.2 [53.2, 72.3] | 29.4 [24.2, 34.4] | 0.973 [0.809, 1.141] | -2.283 [-2.907, -1.641] |
- return: WM-cal planned with weights wA − Selective planned with weights wA: +0.011 [-0.057, +0.073], t=+0.31, p=0.761, W p=0.570, 9/16>0
- return: WM-cal planned with weights wA − WM-cal (default planner): +0.151 [+0.022, +0.298], t=+2.04, p=0.059, W p=0.065, 11/16>0
- return: WM-cal planned with weights wA − Selective (default): +0.448 [+0.293, +0.613], t=+5.28, p=0.000, W p=0.000, 15/16>0
- return: WM-cal planned with weights wA − Detect-and-pick: +2.137 [+1.532, +2.723], t=+6.77, p=0.000, W p=0.000, 16/16>0
- return: WM-cal planned with weights wA − Reactive retry: +2.293 [+1.679, +2.918], t=+7.05, p=0.000, W p=0.000, 16/16>0

## Penalty weights wB: lambda_b=0.1, lambda_k=0.5 (evaluation reward uses the same weights)

| controller | success | contact | damage | fpm | return (re-weighted) |
|---|---|---|---|---|---|
| WM-cal planned with weights wB | 49.6 [43.5, 56.4] | 49.7 [40.2, 58.0] | 27.7 [20.8, 35.4] | 0.782 [0.613, 0.950] | 0.430 [0.298, 0.579] |
| Selective planned with weights wB | 31.8 [25.7, 38.6] | 55.7 [44.0, 66.5] | 28.6 [23.4, 33.5] | 0.781 [0.645, 0.934] | 0.164 [0.010, 0.312] |
| WM-cal (default planner) | 56.4 [49.5, 63.5] | 37.4 [26.8, 48.7] | 21.9 [16.7, 27.4] | 0.559 [0.453, 0.668] | 0.372 [0.295, 0.447] |
| Selective (default) | 42.0 [34.2, 52.1] | 45.0 [32.1, 57.0] | 28.6 [18.3, 41.0] | 0.370 [0.302, 0.441] | 0.162 [0.132, 0.191] |
| Detect-and-pick | 33.1 [26.6, 40.5] | 61.6 [49.3, 71.6] | 36.2 [29.8, 42.9] | 0.832 [0.680, 0.988] | 0.092 [-0.062, 0.255] |
| Reactive retry | 30.1 [25.0, 35.9] | 63.2 [53.1, 72.3] | 29.4 [24.1, 34.4] | 0.973 [0.805, 1.141] | 0.160 [0.003, 0.311] |
- return: WM-cal planned with weights wB − Selective planned with weights wB: +0.266 [+0.105, +0.429], t=+3.09, p=0.007, W p=0.018, 10/16>0
- return: WM-cal planned with weights wB − WM-cal (default planner): +0.058 [-0.027, +0.159], t=+1.19, p=0.254, W p=0.404, 9/16>0
- return: WM-cal planned with weights wB − Selective (default): +0.268 [+0.152, +0.400], t=+4.05, p=0.001, W p=0.000, 14/16>0
- return: WM-cal planned with weights wB − Detect-and-pick: +0.339 [+0.195, +0.483], t=+4.49, p=0.000, W p=0.001, 13/16>0
- return: WM-cal planned with weights wB − Reactive retry: +0.270 [+0.131, +0.406], t=+3.72, p=0.002, W p=0.004, 13/16>0

## Contact definition: closed-loop contact rate under alternative thresholds (new runs with records)

Rows: displacement threshold (cm) x minimum contact frames; the paper's definition is 5 cm x 2 frames.

| controller | 2.5cm/1f | 2.5cm/2f | 2.5cm/5f | 5cm/1f | 5cm/2f | 5cm/5f | 10cm/1f | 10cm/2f | 10cm/5f |
|---|---|---|---|---|---|---|---|---|---|
| WM-cal, re-run | 53.4 | 53.4 | 49.1 | 43.2 | 43.2 | 41.3 | 25.2 | 25.2 | 24.3 |
| WM-cal, no look-ahead (gamma=0) | 55.2 | 55.2 | 52.4 | 43.4 | 43.4 | 41.8 | 26.8 | 26.8 | 26.1 |
| WM without future-state objectives | 44.8 | 44.4 | 42.6 | 33.7 | 33.7 | 33.7 | 22.5 | 22.5 | 22.5 |
| GBM, two-step look-ahead | 45.5 | 45.5 | 44.0 | 32.9 | 32.9 | 32.6 | 21.7 | 21.7 | 21.7 |
| GBM, no look-ahead | 53.4 | 52.0 | 48.7 | 41.1 | 40.3 | 38.6 | 27.5 | 26.7 | 25.4 |
| WM-cal wA | 43.8 | 42.1 | 40.8 | 30.7 | 30.7 | 30.7 | 19.5 | 19.5 | 19.5 |
| WM-cal wB | 62.4 | 62.2 | 59.7 | 49.9 | 49.7 | 48.5 | 32.9 | 32.7 | 32.3 |
