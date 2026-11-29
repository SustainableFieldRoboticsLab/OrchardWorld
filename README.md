# OrchardWorld-Sim

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23572538.svg)](https://doi.org/10.5281/zenodo.23572538)

Code, configuration and result files for the paper

> **OrchardWorld-Sim: Physics-Grounded Action-Conditioned World Models for Robotic Apple Harvesting in Digital Orchards**
> R. Sapkota, K. I. Roumeliotis

All results are from simulation (OrchardBench on NVIDIA Newton 1.3.0, MuJoCo-Warp 3.8.1, Warp 1.14.0; Franka FR3 on a Clearpath Ridgeback).

## Contents

| Path | What it is |
|---|---|
| `owsim/` | data collection, dataset building, world models, planner and baseline controllers, offline and closed-loop evaluation, counterfactual (checkpoint/restore) extension |
| `revision/` | action-aware baselines (E0), localization noise (E1), oracle-feature probe (E2), three-model ensemble (E3), 8-seed robustness (E5), within-state concordance (E6), effective sample size (ESS) |
| `revision2/` | gradient-boosted planner, learned-dynamics ablations, repeated closed-loop runs, threshold sweeps for comparisons at common throughput, re-planning with alternative penalty weights, simulator-failure analysis, two-step counterfactual evaluation of repositioning, and the analyses behind Tables 5-7, 11 and 14 |
| `orchardbench/` | the OrchardBench simulator package (`treesim`), Apache-2.0 |
| `assets/` | FR3 + hand URDF and meshes used by the simulator (see `assets/SOURCE.txt`, `assets/franka_emika_panda/LICENSE`) |
| `configs/` | `full.yaml` (paper run), `smoke.yaml` (short end-to-end test) |
| `scripts/` | stage runners (resumable) |
| `results/` | per-job and per-run result files and summaries |

Large binary files are on Zenodo: **DOI [10.5281/zenodo.23572538](https://doi.org/10.5281/zenodo.23572538)**.

## Data on Zenodo

| Archive | Extract at repo root to get |
|---|---|
| `orchardworld_rollouts_main_and_counterfactual.tar` | `results/collect/shards/` (randomized-action rollouts, 340 tree-generation seeds) and `results/cf/shards/` (checkpoint-restored counterfactual rollouts) |
| `orchardworld_dataset_arrays.tar` | `results/dataset/` (training arrays built from the rollouts and the decision table; rebuildable with `python -m owsim.dataset`) |
| `orchardworld_model_checkpoints.tar` | `results/runs/<variant>_s<seed>/best.pt` (world models: full, rgbd, rgb, rgb_state, no_action, tdmpc, vjepa, fullcf; seeds 0-2), `results/revision2/nodyn/root/runs/full_s<seed>/best.pt` (outcome terms only) and `results/revision2/gbm/models.pkl` (gradient-boosted trees) |
| `orchardworld_twostep_counterfactual_rollouts.tar` | `results/revision2/cf2/shards/` (two-step checkpoint-restored rollouts; arrays rebuilt with `python -m revision2.cf2 dataset`) |
| `orchardworld_prediction_dumps.tar` | `results/revision2/dumps/` (model predictions on the validation, test and counterfactual sets used by `revision2/analysis.py`; rebuilt with `python -m revision2.prep`) |

```bash
tar -xf <archive>.tar        # from the repository root
sha256sum -c SHA256SUMS.txt
```

## Setup

Requires Linux, NVIDIA GPUs (paper: 4x H100 NVL, driver 570, CUDA 12.x), `uv` and Python 3.12.

```bash
bash setup.sh
source env.sh
python -m owsim.check
```

`requirements.txt` pins the physics stack (Newton 1.3.0, MuJoCo 3.8.1, MuJoCo-Warp 3.8.1, Warp 1.14.0 CUDA-12 build), PyTorch and scikit-learn.

## Reproducing the experiments

All runners are resumable: finished stages are skipped, so after an interruption run the same command again. Run them inside `tmux` or `nohup`.

```bash
bash scripts/run_all.sh full            # collect -> dataset -> train -> offline -> closed loop (about 9-10 h on 4 GPUs)
bash scripts/run_phase2.sh full         # TD-MPC2-style model and frozen V-JEPA 2 features
bash scripts/run_extras.sh              # Platt calibration, selective detector
bash scripts/run_theta_sweep.sh         # skip-threshold sweep (8 seeds)
bash scripts/run_seeds16.sh             # 16 unseen seeds
bash scripts/run_counterfactual.sh full # checkpoint/restore counterfactual extension
bash revision/run_revision.sh all       # E0, ESS, E6, E2, E3, E1, E5
bash revision2/run_all.sh smoke         # short test of every revision2 code path (writes results/revision2_smoke/)
bash revision2/run_all.sh start         # revision2 experiments in tmux, GPUs from OW_RV2_GPUS (default "0 1"), about 6-8 h
python -m revision2.analysis all        # Tables 5-7, 11, 14 and the comparisons at common throughput
python -m revision2.review_checks       # further checks reported in the paper
bash scripts/run_all.sh smoke           # quick end-to-end test, writes results_smoke/
```

To skip data generation, extract the Zenodo archives and start from the `train` stage.
GPU physics is not bit-reproducible: repeated closed-loop runs of the same controller on the same seeds differ (the paper reports three runs of the main planner).
`revision/e1_noise.py` refuses to run if `owsim/decision_picker.py` differs from the audited version (MD5 check).

## Where the paper's numbers are

| Paper | Files |
|---|---|
| Tables 1-3 (detector, dataset, terminal events) | computed from the decision table and arrays (`orchardworld_dataset_arrays.tar`); run metadata in `results/collect/`, `results/stages/` |
| Table 4 (offline prediction) | `results/offline/`, `results/runs/*/`, `results/revision/e0_baselines/`, `e2_oracle/`, `e3_ensemble/`, `results/revision2/analysis/offline.*`; pick-only contact AUROC and the world-model versus gradient-boosted bootstrap in `results/revision2/analysis/review_checks.*` |
| Table 5 (closed loop, 16 seeds) | `results/seeds16/`, `results/revision2/analysis/table5.*`, `replicates.*`; truncation treatments S1-S4 in `failures.*` |
| Table 6, Fig. 6 (common throughput) | `results/revision2/analysis/matched.*`, `results/seeds16/`, `results/revision2/jobs/` |
| Table 7 (gradient-boosted planner, ablations, repeated runs) | `results/revision2/analysis/closed.*`, `replicates.*`, `results/revision2/jobs/`, `results/revision2/records/` |
| Table 8 (ablation) | `results/control/jobs/` (`main__nominal__*`), `results/report/summary.md` |
| Table 9 (robustness) | `results/revision/e5_robustness/`, `results/control/jobs/` (`shift__*`) |
| Table 10 (localization noise) | `results/revision/e1_noise/` |
| Table 11, Fig. 8 (counterfactual) | `results/cf/`, `results/revision/e6_within_state/`, `results/revision2/analysis/cf.*`, `cf2.*`, `review_checks.*` |
| Table 14 (simulator failures) | `results/revision2/analysis/failures.*` |

Each closed-loop job is one JSON file with its metrics; `summary.md`, `stats.json` and the files in `results/revision2/analysis/` aggregate them (bootstrap intervals over tree seeds, paired tests, Holm correction). `results/revision2/records/` holds the per-decision records of the revision2 closed-loop runs.

## Notes

- The scripts that typeset the paper's tables and draw its figures are not part of this repository; the numbers they used are in the result files listed above.
- Everything reported is simulation-only; the code does not control a physical robot.
- Not included here: the E2 oracle-probe dataset and models (`python -m revision.e2_oracle build` recreates them) and the counterfactual dataset arrays (`python -m owsim.counterfactual dataset` and `python -m revision2.cf2 dataset` recreate them from the shards).
