# Offline prediction on the random-action test decisions (logged action)

Detachment and success on pick attempts; contact and damage on all executed actions. Mean over training seeds where there are three.

| model | detach AUROC / AP / Brier / ECE | success AUROC / AP / Brier / ECE | contact AUROC / AP / Brier / ECE | damage AUROC / AP / Brier / ECE |
|---|---|---|---|---|
| World model (RGB-D + state), uncal. | 0.778 / 0.870 / 0.175 / 0.050 | 0.715 / 0.469 / 0.274 / 0.351 | 0.772 / 0.886 / 0.162 / 0.048 | 0.682 / 0.524 / 0.230 / 0.137 |
| World model (RGB-D + state), cal. | 0.778 / 0.870 / 0.173 / 0.035 | 0.715 / 0.469 / 0.142 / 0.030 | 0.772 / 0.886 / 0.162 / 0.044 | 0.682 / 0.524 / 0.211 / 0.040 |
| WM without future-state objectives, cal. | 0.766 / 0.859 / 0.176 / 0.026 | 0.708 / 0.452 / 0.144 / 0.030 | 0.771 / 0.883 / 0.162 / 0.046 | 0.685 / 0.526 / 0.211 / 0.042 |
| WM without future-state objectives, uncal. | 0.766 / 0.859 / 0.177 / 0.043 | 0.708 / 0.452 / 0.281 / 0.358 | 0.771 / 0.883 / 0.163 / 0.048 | 0.685 / 0.526 / 0.226 / 0.124 |
| No action input, cal. | 0.757 / 0.855 / 0.177 / 0.034 | 0.624 / 0.279 / 0.159 / 0.021 | 0.719 / 0.859 / 0.177 / 0.044 | 0.649 / 0.499 / 0.218 / 0.037 |
| GBM (state + action), uncal. | 0.728 / 0.831 / 0.186 / 0.028 | 0.709 / 0.459 / 0.244 / 0.307 | 0.771 / 0.877 / 0.186 / 0.158 | 0.687 / 0.535 / 0.222 / 0.117 |
| GBM (state + action), cal. | 0.728 / 0.831 / 0.186 / 0.019 | 0.709 / 0.459 / 0.144 / 0.037 | 0.771 / 0.877 / 0.160 / 0.057 | 0.687 / 0.535 / 0.210 / 0.039 |

Test base rates: damage per executed action 36.2%, contact 72.5%, success per pick 20.7%.

## Two-step training pairs (consecutive non-skip decisions on the same fruit, training trees)

6216 pairs of 14602 training decisions; 2472 are a reposition followed by a pick; 2530 start with a (failed) pick.

first action -> next action: center->center 207, center->left 207, center->repos-L 118, center->repos-R 117, center->right 165, left->center 190, left->left 193, left->repos-L 129, left->repos-R 149, left->right 223, repos-L->center 424, repos-L->left 433, repos-L->repos-L 290, repos-L->repos-R 313, repos-L->right 394, repos-R->center 427, repos-R->left 413, repos-R->repos-L 298, repos-R->repos-R 313, repos-R->right 381, right->center 201, right->left 196, right->repos-L 129, right->repos-R 124, right->right 182

GBM fit: one-step 20 s, two-step 9 s on CPU; model file 4.1 MB; 6.7 ms per decision on one CPU core-set; two-step pairs 4236 (2472 after a reposition).
no-dyn seed 0: 40 epochs, best epoch 10, 10.7 min
no-dyn seed 1: 40 epochs, best epoch 13, 10.8 min
no-dyn seed 2: 40 epochs, best epoch 8, 10.8 min
paper full seed 0: best epoch 9, 10.1 min, 15.38 M params
paper full seed 1: best epoch 11, 10.5 min, 15.38 M params
paper full seed 2: best epoch 11, 10.3 min, 15.38 M params
