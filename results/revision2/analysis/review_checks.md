# Additional checks reported in the revised manuscript

## Test contact rates

all executed actions 72.5%, picks 75.6%, repositions 66.0%; training 68.1%

contact by foliage (train / test): 0.2: 71.7 / 74.7, 0.6: 65.6 / 71.3, 1.0: 67.8 / 76.2, 1.4: 67.6 / 70.6

## Contact AUROC on the 1,199 test pick attempts (Table 4)

| model | mean | s.d. over training seeds |
|---|---|---|
| full | 0.750 | 0.005 |
| rgb | 0.690 | 0.003 |
| rgbd | 0.736 | 0.004 |
| rgb_state | 0.718 | 0.003 |
| no_action | 0.684 | 0.005 |
| tdmpc | 0.696 | 0.006 |
| vjepa | 0.732 | 0.011 |
| reactive | 0.537 | 0.000 |
| A1 | 0.629 | 0.000 |
| A5 | 0.713 | 0.000 |
| outcome_terms_only | 0.745 | 0.011 |

## World model (mean of 3 seeds) minus gradient-boosted trees, tree-seed cluster bootstrap over 33 test seeds

- detachment (picks): +0.050 [+0.026, +0.074], p=0.0005
- contact (picks): +0.037 [+0.011, +0.068], p=0.0060
- contact (all actions): +0.001 [-0.017, +0.020], p=0.8920

## Within-state concordance: world model versus a fixed action prior (Table 2 rates)

- success: world model 0.735, prior 0.693, difference +0.042 [-0.006, +0.091], p=0.080 (205 groups)
- contact: world model 0.729, prior 0.771, difference -0.043 [-0.120, +0.029], p=0.262 (175 groups)

## Three-model ensemble minus the per-seed mean of the three single-model runs

- harvest_success: -2.4 [-9.3, +4.2], t=-0.66, p=0.520, W p=0.782, 8/16>0
- contact_rate: -3.0 [-7.2, +1.0], t=-1.40, p=0.181, W p=0.252, 6/16>0
- throughput: +0.007 [-0.089, +0.116], t=+0.12, p=0.907, W p=0.698, 6/16>0
- safe_return: +0.049 [-0.033, +0.132], t=+1.13, p=0.276, W p=0.348, 10/16>0

## Actions in the closed-loop runs with per-decision records

| run | center | left | right | repos-L | repos-R | skip | lateral share of picks |
|---|---|---|---|---|---|---|---|
| wmcal_rep | 237 | 4 | 0 | 3 | 0 | 531 | 1.7% |
| nolook | 230 | 5 | 0 | 0 | 0 | 558 | 2.1% |
| gbm2_val | 179 | 5 | 6 | 0 | 0 | 530 | 5.8% |
| gbm1_val | 195 | 2 | 7 | 0 | 0 | 559 | 4.4% |
| nodyn | 149 | 1 | 2 | 0 | 0 | 581 | 2.0% |
| rs_wA | 1 | 0 | 0 | 0 | 0 | 773 | 0.0% |
| rs_wB | 677 | 0 | 0 | 0 | 0 | 224 | 0.0% |

## Logged and restored center picks

- logged, first decision on a fruit: n=2598, success 35.2%, contact 61.3%
- logged, later decisions: n=1928, success 26.9%, contact 66.4%
- logged, first target of a tree: n=2051, success 36.7%, contact 59.2%
- logged, later targets: n=547, success 29.6%, contact 68.9%
- restored (first center trial, 3697 groups): success 38.6%, contact 50.8%
- oracle-best lateral pick: 540 of 3697 groups; 33.9% of the 1591 groups in which the oracle acts
- harvested center picks without a detachment flag: 11 (of 1434 harvested; 11 with a collateral apple drop, 11 with zero pull on the target)

