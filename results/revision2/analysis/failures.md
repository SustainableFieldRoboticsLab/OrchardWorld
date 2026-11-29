# Simulator failures (non-finite physics) by controller and condition

Truncated = episode stopped by the finite-state check (every 120 frames = 2 s). Stop time = simulated seconds until the stop. Decisions = completed decisions logged before the stop (the decision in progress at the stop is not logged). Denominators of all per-minute metrics = 16 robots x simulated time until the end or the stop.

## Table 5 (16 unseen seeds, nominal)

| controller / condition | episodes | truncated | seeds truncated | stop time s (median, range) | decisions before stop (median) |
|---|---|---|---|---|---|
| Detect-and-pick | 16 | 1 (6.2%) | 900009 | 12 (12-12) | 4 |
| Reactive retry | 16 | 1 (6.2%) | 900009 | 12 (12-12) | 5 |
| Selective detector | 16 | 2 (12.5%) | 900009, 900011 | 14 (12-16) | 20 |
| World model, uncalibrated | 16 | 1 (6.2%) | 900009 | 12 (12-12) | 4 |
| World model, calibrated | 16 | 1 (6.2%) | 900009 | 12 (12-12) | 4 |

## Table 7 (8 main seeds, nominal)

| controller / condition | episodes | truncated | seeds truncated | stop time s (median, range) | decisions before stop (median) |
|---|---|---|---|---|---|
| detect_and_pick | 8 | 0 (0.0%) | - | - | - |
| reactive_retry | 8 | 0 (0.0%) | - | - | - |
| wm_full | 8 | 0 (0.0%) | - | - | - |
| wm_rgbd | 8 | 0 (0.0%) | - | - | - |
| wm_rgb_state | 8 | 0 (0.0%) | - | - | - |
| wm_no_action | 8 | 0 (0.0%) | - | - | - |
| wm_full_noskip | 8 | 0 (0.0%) | - | - | - |
| wm_tdmpc | 8 | 0 (0.0%) | - | - | - |
| wm_vjepa | 8 | 0 (0.0%) | - | - | - |

## Table 8 (robustness shifts, 8 seeds per cell)

| controller / condition | episodes | truncated | seeds truncated | stop time s (median, range) | decisions before stop (median) |
|---|---|---|---|---|---|
| nominal / detect_and_pick | 8 | 2 (25.0%) | 900203, 900205 | 30 (16-44) | 37 |
| nominal / reactive_retry | 8 | 2 (25.0%) | 900203, 900205 | 26 (20-33) | 35 |
| nominal / wm_full | 8 | 2 (25.0%) | 900201, 900205 | 26 (14-38) | 49 |
| nominal / wm_vjepa | 8 | 2 (25.0%) | 900201, 900205 | 18 (12-24) | 40 |
| foliage_low / detect_and_pick | 8 | 2 (25.0%) | 900203, 900205 | 27 (16-37) | 34 |
| foliage_low / reactive_retry | 8 | 2 (25.0%) | 900201, 900205 | 16 (14-18) | 24 |
| foliage_low / wm_full | 8 | 2 (25.0%) | 900203, 900205 | 18 (14-23) | 22 |
| foliage_low / wm_vjepa | 8 | 1 (12.5%) | 900205 | 14 (14-14) | 24 |
| foliage_high / detect_and_pick | 8 | 1 (12.5%) | 900205 | 50 (50-50) | 70 |
| foliage_high / reactive_retry | 8 | 1 (12.5%) | 900205 | 12 (12-12) | 15 |
| foliage_high / wm_full | 8 | 1 (12.5%) | 900205 | 12 (12-12) | 16 |
| foliage_high / wm_vjepa | 8 | 2 (25.0%) | 900203, 900205 | 23 (16-30) | 26 |
| fruit_sparse / detect_and_pick | 8 | 2 (25.0%) | 900201, 900205 | 21 (20-22) | 32 |
| fruit_sparse / reactive_retry | 8 | 3 (37.5%) | 900201, 900203, 900205 | 30 (18-36) | 31 |
| fruit_sparse / wm_full | 8 | 1 (12.5%) | 900205 | 54 (54-54) | 65 |
| fruit_sparse / wm_vjepa | 8 | 1 (12.5%) | 900205 | 10 (10-10) | 15 |
| fruit_dense / detect_and_pick | 8 | 1 (12.5%) | 900205 | 20 (20-20) | 30 |
| fruit_dense / reactive_retry | 8 | 2 (25.0%) | 900201, 900205 | 32 (22-42) | 54 |
| fruit_dense / wm_full | 8 | 2 (25.0%) | 900203, 900205 | 14 (10-18) | 22 |
| fruit_dense / wm_vjepa | 8 | 2 (25.0%) | 900200, 900205 | 32 (20-44) | 53 |
| light_altered / detect_and_pick | 8 | 2 (25.0%) | 900201, 900205 | 15 (14-16) | 22 |
| light_altered / reactive_retry | 8 | 1 (12.5%) | 900203 | 52 (52-52) | 57 |
| light_altered / wm_full | 8 | 1 (12.5%) | 900205 | 20 (20-20) | 41 |
| light_altered / wm_vjepa | 8 | 2 (25.0%) | 900203, 900205 | 19 (18-20) | 28 |
| trees_seen / detect_and_pick | 8 | 0 (0.0%) | - | - | - |
| trees_seen / reactive_retry | 8 | 0 (0.0%) | - | - | - |
| trees_seen / wm_full | 8 | 1 (12.5%) | 100003 | 50 (50-50) | 64 |
| trees_seen / wm_vjepa | 8 | 1 (12.5%) | 100003 | 54 (54-54) | 63 |

All stress-test episodes (Table 8): 224, truncated 42 (18.8%).
Truncation by tree seed (stress tests): 100003: 2/4, 900200: 1/24, 900201: 7/24, 900203: 9/24, 900205: 23/24.
Truncation by controller (stress tests): detect_and_pick: 10/56, reactive_retry: 11/56, wm_full: 10/56, wm_vjepa: 11/56.

## Table 9 (localization noise, 16 seeds per cell)

| controller / condition | episodes | truncated | seeds truncated | stop time s (median, range) | decisions before stop (median) |
|---|---|---|---|---|---|
| clean__detect_and_pick | 16 | 2 (12.5%) | 900009, 900011 | 21 (12-30) | 28 |
| clean__wm_full_cal | 16 | 1 (6.2%) | 900009 | 12 (12-12) | 3 |
| combo__wm_full_cal | 16 | 1 (6.2%) | 900009 | 10 (10-10) | 2 |
| drop10__wm_full_cal | 16 | 2 (12.5%) | 900009, 900011 | 20 (12-28) | 35 |
| drop20__wm_full_cal | 16 | 1 (6.2%) | 900009 | 12 (12-12) | 3 |
| in05__wm_full_cal | 16 | 2 (12.5%) | 900009, 900011 | 20 (18-22) | 29 |
| in10__wm_full_cal | 16 | 1 (6.2%) | 900009 | 20 (20-20) | 18 |
| in20__wm_full_cal | 16 | 1 (6.2%) | 900009 | 12 (12-12) | 4 |
| servo05__detect_and_pick | 16 | 1 (6.2%) | 900009 | 12 (12-12) | 5 |
| servo05__wm_full_cal | 16 | 1 (6.2%) | 900009 | 10 (10-10) | 3 |
| servo10__detect_and_pick | 16 | 2 (12.5%) | 900009, 900011 | 15 (12-18) | 16 |
| servo10__wm_full_cal | 16 | 1 (6.2%) | 900009 | 12 (12-12) | 6 |
| servo20__detect_and_pick | 16 | 2 (12.5%) | 900009, 900014 | 35 (12-58) | 34 |
| servo20__wm_full_cal | 16 | 1 (6.2%) | 900009 | 20 (20-20) | 18 |

## Collection batches

342 batches; 35 stopped by non-finite physics (incl. those with zero decisions). Stop time (s): median 32, range 2-60.
- by foliage: 0.2: 5/76, 0.6: 12/99, 1.0: 11/87, 1.4: 7/80
- by apples: 20: 11/113, 35: 9/107, 50: 15/122
- stopped batches: 1549 decisions; harvest/pick 23.5%, contact 64.4%, damage 37.0%, branches broken per executed action 0.582
- other batches: 20394 decisions; harvest/pick 21.3%, contact 68.2%, damage 32.5%, branches broken per executed action 0.469

- within stopped batches, the last logged decision of each tree vs earlier decisions: damage 39.4% vs 35.9%, contact 65.3% vs 64.1% (n = 426 / 955)

## Trees re-simulated without robot actions (idle) or with always-skip

| job | status | simulated s | stop in the original runs |
|---|---|---|---|
| rv2__idle__900000__r0 | ok | 60 | - |
| rv2__idle__900009__r0 | ok | 60 | [12, 12, 12, 12, 12] |
| rv2__idle__900009__r1 | ok | 60 | [12, 12, 12, 12, 12] |
| rv2__idle__900011__r0 | ok | 60 | [16] |
| rv2__idle_collect__100008 | ok | 60 | [12] |
| rv2__idle_collect__100050 | ok | 60 | [24] |
| rv2__idle_collect__100073 | ok | 60 | [2] |
| rv2__idle_collect__100156 | ok | 60 | [20] |
| rv2__idle_collect__100201 | ok | 60 | [20] |
| rv2__idle_collect__100284 | ok | 60 | [12] |
| rv2__idle_collect__100286 | ok | 60 | [12] |
| rv2__idle_collect__100343 | ok | 60 | [10] |
| rv2__skip__900009__r0 | nan | 20 | [12, 12, 12, 12, 12] |
| rv2__skip__900011__r0 | nan | 22 | [16] |

## Sensitivity of the Table 5 comparisons to the treatment of truncated episodes

S1 as reported; S2 complete case (seeds where either compared controller was truncated are dropped); S3 full-horizon denominators (lost time counts as time without harvest); S4 = S3 + each robot of a truncated episode charged one failed pick with contact and damage.

- WM-cal − Detect-and-pick, S1 (n=16): success +23.3 [+14.9, +31.6], t=+5.26, p=0.000, W p=0.000, 14/16>0; contact -24.1 [-30.6, -17.6], t=-6.90, p=0.000, W p=0.001, 0/16>0; damage -14.3 [-19.7, -9.2], t=-5.17, p=0.000, W p=0.000, 2/16>0; safe return +0.872 [+0.579, +1.173], t=+5.64, p=0.000, W p=0.000, 15/16>0; throughput -0.273 [-0.367, -0.195], t=-6.04, p=0.000, W p=0.001, 0/16>0
- WM-cal − Detect-and-pick, S2 (n=15): success +25.4 [+17.5, +33.3], t=+6.10, p=0.000, W p=0.000, 14/15>0; contact -25.7 [-32.1, -19.5], t=-7.76, p=0.000, W p=0.000, 0/15>0; damage -14.1 [-19.8, -8.7], t=-4.79, p=0.000, W p=0.000, 2/15>0; safe return +0.929 [+0.641, +1.215], t=+6.06, p=0.000, W p=0.000, 14/15>0; throughput -0.271 [-0.371, -0.188], t=-5.61, p=0.000, W p=0.001, 0/15>0
- WM-cal − Detect-and-pick, S3 (n=16): success +23.3 [+14.7, +31.5], t=+5.26, p=0.000, W p=0.000, 14/16>0; contact -24.1 [-30.7, -17.6], t=-6.90, p=0.000, W p=0.001, 0/16>0; damage -14.3 [-19.7, -9.2], t=-5.17, p=0.000, W p=0.000, 2/16>0; safe return +0.871 [+0.581, +1.160], t=+5.63, p=0.000, W p=0.000, 15/16>0; throughput -0.258 [-0.352, -0.176], t=-5.48, p=0.000, W p=0.001, 0/16>0
- WM-cal − Detect-and-pick, S4 (n=16): success +23.5 [+15.2, +31.7], t=+5.45, p=0.000, W p=0.000, 14/16>0; contact -23.9 [-30.7, -16.8], t=-6.58, p=0.000, W p=0.000, 1/16>0; damage -13.3 [-19.0, -7.9], t=-4.60, p=0.000, W p=0.000, 2/16>0; safe return +0.871 [+0.579, +1.163], t=+5.63, p=0.000, W p=0.000, 15/16>0; throughput -0.258 [-0.352, -0.172], t=-5.48, p=0.000, W p=0.001, 0/16>0

- WM-cal − Reactive retry, S1 (n=16): success +26.3 [+18.2, +34.6], t=+6.09, p=0.000, W p=0.000, 15/16>0; contact -25.7 [-31.2, -20.5], t=-9.14, p=0.000, W p=0.000, 0/16>0; damage -7.5 [-11.9, -2.7], t=-3.02, p=0.009, W p=0.011, 4/16>0; safe return +0.887 [+0.593, +1.189], t=+5.61, p=0.000, W p=0.000, 16/16>0; throughput -0.414 [-0.500, -0.332], t=-9.30, p=0.000, W p=0.000, 0/16>0
- WM-cal − Reactive retry, S2 (n=15): success +27.6 [+19.3, +35.8], t=+6.28, p=0.000, W p=0.000, 14/15>0; contact -26.1 [-31.8, -20.6], t=-8.76, p=0.000, W p=0.000, 0/15>0; damage -7.5 [-12.3, -2.3], t=-2.85, p=0.013, W p=0.018, 4/15>0; safe return +0.940 [+0.646, +1.247], t=+5.90, p=0.000, W p=0.000, 15/15>0; throughput -0.421 [-0.512, -0.333], t=-8.95, p=0.000, W p=0.001, 0/15>0
- WM-cal − Reactive retry, S3 (n=16): success +26.3 [+18.1, +34.5], t=+6.09, p=0.000, W p=0.000, 15/16>0; contact -25.7 [-31.0, -20.5], t=-9.14, p=0.000, W p=0.000, 0/16>0; damage -7.5 [-11.9, -2.6], t=-3.02, p=0.009, W p=0.011, 4/16>0; safe return +0.882 [+0.582, +1.190], t=+5.52, p=0.000, W p=0.000, 16/16>0; throughput -0.398 [-0.488, -0.305], t=-8.07, p=0.000, W p=0.000, 0/16>0
- WM-cal − Reactive retry, S4 (n=16): success +25.6 [+17.0, +34.2], t=+5.63, p=0.000, W p=0.000, 14/16>0; contact -24.3 [-30.4, -17.8], t=-7.27, p=0.000, W p=0.000, 1/16>0; damage -6.8 [-11.4, -1.9], t=-2.66, p=0.018, W p=0.025, 5/16>0; safe return +0.882 [+0.578, +1.179], t=+5.52, p=0.000, W p=0.000, 16/16>0; throughput -0.398 [-0.492, -0.309], t=-8.07, p=0.000, W p=0.000, 0/16>0

- WM-cal − Selective detector, S1 (n=16): success +14.4 [+4.0, +24.0], t=+2.73, p=0.016, W p=0.017, 14/16>0; contact -7.5 [-13.5, -1.2], t=-2.31, p=0.035, W p=0.061, 3/16>0; damage -6.7 [-17.5, +2.8], t=-1.24, p=0.233, W p=0.323, 6/16>0; safe return +0.240 [+0.146, +0.338], t=+4.66, p=0.000, W p=0.000, 15/16>0; throughput +0.188 [+0.113, +0.264], t=+4.77, p=0.000, W p=0.002, 13/16>0
- WM-cal − Selective detector, S2 (n=14): success +15.2 [+6.9, +22.4], t=+3.71, p=0.003, W p=0.006, 13/14>0; contact -7.9 [-14.6, -0.6], t=-2.13, p=0.053, W p=0.078, 3/14>0; damage -2.1 [-9.8, +5.3], t=-0.52, p=0.611, W p=0.626, 6/14>0; safe return +0.216 [+0.115, +0.325], t=+3.94, p=0.002, W p=0.001, 13/14>0; throughput +0.161 [+0.089, +0.237], t=+4.10, p=0.001, W p=0.004, 11/14>0
- WM-cal − Selective detector, S3 (n=16): success +14.4 [+3.9, +24.0], t=+2.73, p=0.016, W p=0.017, 14/16>0; contact -7.5 [-13.4, -1.2], t=-2.31, p=0.035, W p=0.061, 3/16>0; damage -6.7 [-17.5, +2.7], t=-1.24, p=0.233, W p=0.323, 6/16>0; safe return +0.221 [+0.128, +0.323], t=+4.32, p=0.001, W p=0.000, 15/16>0; throughput +0.184 [+0.102, +0.277], t=+4.04, p=0.001, W p=0.002, 13/16>0
- WM-cal − Selective detector, S4 (n=16): success +18.5 [+8.9, +29.3], t=+3.41, p=0.004, W p=0.003, 15/16>0; contact -11.7 [-21.6, -2.9], t=-2.40, p=0.030, W p=0.034, 3/16>0; damage -6.7 [-17.4, +2.7], t=-1.24, p=0.232, W p=0.323, 6/16>0; safe return +0.301 [+0.136, +0.527], t=+2.82, p=0.013, W p=0.000, 15/16>0; throughput +0.184 [+0.102, +0.273], t=+4.04, p=0.001, W p=0.002, 13/16>0

- WM-cal − World model, uncalibrated, S1 (n=16): success +11.4 [+5.3, +17.3], t=+3.52, p=0.003, W p=0.008, 13/16>0; contact -11.6 [-17.3, -5.6], t=-3.76, p=0.002, W p=0.006, 2/16>0; damage -8.3 [-13.5, -3.0], t=-2.98, p=0.009, W p=0.011, 3/16>0; safe return +0.226 [+0.134, +0.322], t=+4.54, p=0.000, W p=0.000, 15/16>0; throughput +0.000 [-0.070, +0.066], t=+0.00, p=1.000, W p=0.918, 5/16>0
- WM-cal − World model, uncalibrated, S2 (n=15): success +12.7 [+6.7, +18.6], t=+4.02, p=0.001, W p=0.002, 13/15>0; contact -12.4 [-18.1, -6.1], t=-3.87, p=0.002, W p=0.004, 2/15>0; damage -7.7 [-13.1, -2.1], t=-2.66, p=0.019, W p=0.022, 3/15>0; safe return +0.240 [+0.148, +0.338], t=+4.71, p=0.000, W p=0.000, 14/15>0; throughput +0.021 [-0.033, +0.079], t=+0.70, p=0.494, W p=0.474, 5/15>0
- WM-cal − World model, uncalibrated, S3 (n=16): success +11.4 [+5.3, +17.3], t=+3.52, p=0.003, W p=0.008, 13/16>0; contact -11.6 [-17.3, -5.6], t=-3.76, p=0.002, W p=0.006, 2/16>0; damage -8.3 [-13.5, -2.9], t=-2.98, p=0.009, W p=0.011, 3/16>0; safe return +0.225 [+0.134, +0.322], t=+4.51, p=0.000, W p=0.000, 15/16>0; throughput +0.016 [-0.035, +0.070], t=+0.55, p=0.588, W p=0.571, 5/16>0
- WM-cal − World model, uncalibrated, S4 (n=16): success +11.6 [+5.6, +17.4], t=+3.70, p=0.002, W p=0.003, 13/16>0; contact -11.3 [-17.2, -5.1], t=-3.58, p=0.003, W p=0.005, 3/16>0; damage -7.3 [-12.5, -2.0], t=-2.64, p=0.019, W p=0.018, 3/16>0; safe return +0.225 [+0.134, +0.320], t=+4.51, p=0.000, W p=0.000, 15/16>0; throughput +0.016 [-0.035, +0.070], t=+0.55, p=0.588, W p=0.571, 5/16>0

### Means under each treatment

| controller | treatment | success | contact | damage | fpm | return |
|---|---|---|---|---|---|---|
| Detect-and-pick | S1 | 33.1 [26.7, 40.8] | 61.6 [49.6, 72.0] | 36.2 [29.5, 42.9] | 0.832 [0.676, 0.992] | -0.678 [-0.970, -0.380] |
| Detect-and-pick | S3 | 33.1 [26.8, 40.8] | 61.6 [49.9, 72.0] | 36.2 [29.4, 43.0] | 0.785 [0.617, 0.961] | -0.691 [-0.979, -0.395] |
| Detect-and-pick | S4 | 29.4 [24.7, 34.4] | 66.6 [58.3, 74.5] | 38.7 [30.4, 48.1] | 0.785 [0.617, 0.961] | -0.771 [-1.046, -0.490] |
| Reactive retry | S1 | 30.1 [25.0, 36.0] | 63.2 [53.3, 72.2] | 29.4 [24.3, 34.4] | 0.973 [0.801, 1.141] | -0.693 [-1.000, -0.395] |
| Reactive retry | S3 | 30.1 [25.1, 36.0] | 63.2 [53.2, 72.3] | 29.4 [24.3, 34.3] | 0.926 [0.734, 1.121] | -0.702 [-0.998, -0.409] |
| Reactive retry | S4 | 27.3 [23.0, 31.8] | 67.0 [58.7, 74.7] | 32.3 [24.5, 41.2] | 0.926 [0.742, 1.113] | -0.782 [-1.072, -0.500] |
| Selective detector | S1 | 42.0 [34.2, 51.7] | 45.0 [31.8, 57.1] | 28.6 [18.4, 41.2] | 0.370 [0.303, 0.441] | -0.046 [-0.110, 0.017] |
| Selective detector | S3 | 42.0 [34.2, 52.1] | 45.0 [31.9, 57.0] | 28.6 [18.3, 40.8] | 0.344 [0.262, 0.430] | -0.041 [-0.104, 0.022] |
| Selective detector | S4 | 34.4 [27.0, 41.8] | 54.4 [40.9, 67.2] | 32.1 [19.8, 46.3] | 0.344 [0.258, 0.430] | -0.201 [-0.427, -0.015] |
| World model, uncalibrated | S1 | 45.1 [38.4, 52.3] | 49.0 [38.5, 58.9] | 30.2 [22.6, 38.5] | 0.559 [0.461, 0.652] | -0.031 [-0.145, 0.076] |
| World model, uncalibrated | S3 | 45.1 [38.4, 52.7] | 49.0 [38.4, 59.0] | 30.2 [22.4, 38.3] | 0.512 [0.418, 0.602] | -0.045 [-0.151, 0.061] |
| World model, uncalibrated | S4 | 41.3 [34.8, 48.4] | 54.0 [45.4, 63.2] | 32.7 [22.9, 43.7] | 0.512 [0.414, 0.602] | -0.125 [-0.316, 0.026] |
| World model, calibrated | S1 | 56.4 [49.5, 63.4] | 37.4 [26.8, 48.8] | 21.9 [16.7, 27.4] | 0.559 [0.449, 0.668] | 0.194 [0.121, 0.270] |
| World model, calibrated | S3 | 56.4 [49.5, 63.5] | 37.4 [26.7, 48.5] | 21.9 [16.7, 27.2] | 0.527 [0.410, 0.648] | 0.180 [0.106, 0.258] |
| World model, calibrated | S4 | 52.9 [44.0, 61.2] | 42.7 [31.9, 53.9] | 25.4 [17.3, 36.4] | 0.527 [0.406, 0.648] | 0.100 [-0.111, 0.247] |
