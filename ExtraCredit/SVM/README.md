# Extra credit: SVM against TrafficSliver

RBF-kernel SVM on the split traffic, from an untuned baseline to a grid search and a final test. See the [Extra credit README](../README.md) for the dataset, preprocessing, split and scenarios, and the [main project README](../../README.md) for the overall project.

Notebook: [`SVM_extra_credit_tuning.ipynb`](SVM_extra_credit_tuning.ipynb) (saved with its outputs).

## Setup

| Item | Value |
|---|---|
| Scenario | `A_split_pooled`: every non-empty `split` file is one instance (the attacker sees one path). The other scenarios were not run with SVM |
| Features | the 104 features from `preprocess_cells.py`, no extra feature engineering |
| Pipeline | `StandardScaler` → `SVC(kernel="rbf")` |
| Split | same as `baseline_extra.py`: by visit, stratified 80:20, `random_state = 42` |
| Binary score | `decision_function`, threshold 0 |
| Training size | closed-world: all 69,608 instances. Open-world binary and multi-class: capped at about 40,000 (39,978 of 137,645), whole visits kept together |
| Test size | closed-world 17,430, open-world 34,440 |

## Hyperparameter search

- `C` in {0.1, 1, 10, 100}, `gamma = multiplier / 104` with the multiplier in {0.03, 0.1, 0.3, 1} (16 combinations).
- 14,995 closed-world training instances (3,275 visits), 3-fold `StratifiedGroupKFold` grouped by visit, scored by accuracy. The test set is not used.
- One setting is chosen and used for all three tasks.

| Setting | `C` | `gamma` | CV accuracy |
|---|---|---|---|
| Baseline | 10 | `"scale"` | – |
| **Selected** | **100** | **0.3 / 104 ≈ 0.0029** | **0.0565 ± 0.0012** |

The selected `C` is the largest value in the grid, so larger values were not tried. At this setting the mean training accuracy is 0.405 against 0.057 in CV, a large gap.

## Results (test set)

LR and RF are the untuned models from [`../results/baseline_extra_results.csv`](../results/baseline_extra_results.csv).

### Closed-world (95 sites, random guess = 0.0105)

| Model | Training instances | Accuracy |
|---|---|---|
| Logistic Regression | 69,608 | 0.0652 |
| Random Forest | 69,608 | 0.0950 |
| SVM baseline | 69,608 | 0.0870 |
| SVM tuned | 69,608 | 0.0915 |

Tuned minus baseline: +0.0045, 95 % interval +0.0017 to +0.0073 (bootstrap over visits).

### Open-world, binary

| Model | Training instances | TPR | FPR | Precision | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 137,645 | 0.5913 | 0.4841 | 0.5558 | 0.5888 | 0.5983 |
| Random Forest | 137,645 | 0.6329 | 0.4216 | 0.6060 | 0.6589 | 0.6690 |
| SVM baseline | 39,978 | 0.7055 | 0.5590 | 0.5639 | 0.6021 | 0.5926 |
| SVM tuned | 39,978 | 0.6995 | 0.5499 | 0.5659 | 0.6029 | 0.5922 |

### Open-world, multi-class

| Model | Training instances | TPR | FPR | Precision | Accuracy |
|---|---|---|---|---|---|
| Logistic Regression | 137,645 | 0.0033 | 0.0049 | 0.1927 | 0.4932 |
| Random Forest | 137,645 | 0.0156 | 0.0101 | 0.2568 | 0.4968 |
| SVM baseline | 39,978 | 0.0045 | 0.0094 | 0.1455 | 0.4915 |
| SVM tuned | 39,978 | 0.0043 | 0.0089 | 0.1491 | 0.4917 |

About half of the test instances are unmonitored, so multi-class accuracy near 0.5 mostly reflects predicting "unmonitored". Read TPR, FPR and precision instead.

## Findings

- **Tuning changed little.** Closed-world accuracy rises by 0.45 points and open-binary ROC-AUC by less than 0.001.
- **The split traffic remains hard for this attack.** Closed-world accuracy stays below 0.1, and the multi-class model identifies fewer than 1 % of monitored instances.

## How to run

Prepare `../DataSet/cache/cells_full_skip0.npz` first (step 1 in the [Extra credit README](../README.md#how-to-run)).

- **Google Colab (used for the reported results):** Python 3.13.18, numpy 2.4.6, scikit-learn 1.6.1. Set `COLAB_EXTRA_DIR` in the settings cell to your copy of the `ExtraCredit` folder, then run all cells.
- **Local:** the notebook finds `ExtraCredit/` from the repository root, `ExtraCredit/` or this folder. Skip the cell that only contains `drive.mount(...)` (just before the grid-search heat map), which works on Colab only. Local execution has not been tested.

Set `QUICK = True` to check that the code runs on a small subset; do not report those numbers.

The notebook writes `svm_*.csv` and `svm_outputs_*.npz` to `../results/`, a heat map to `../figures/`, and predictions and models to `../DataSet/cache/svm_runs/`. These files are not included in this repository.

Time in the saved run (2 parallel workers): the grid search took 41 minutes; each test-set fit and prediction took 14 to 34 minutes per task.

## Limitations

- The open-world SVMs are trained on less than a third of the instances used by LR and RF, so those rows are not a like-for-like comparison.
- Tuning used a subset of the closed-world training data and accuracy only, so it may not be optimal for the full data or the open-world tasks.
- The best `C` is on the edge of the grid.
- The split is by visit, not by page: other visits of the same page appear in the training set.
- The open-binary threshold 0 is not matched to a target FPR; compare models with ROC-AUC and PR-AUC as well.
