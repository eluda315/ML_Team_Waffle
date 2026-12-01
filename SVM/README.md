# SVM: Website Fingerprinting

RBF-kernel SVM for the Team Waffle website-fingerprinting project (closed-world, open-world binary, open-world multi-class). See the [root README](../README.md) for the task definition, dataset, environment and the shared preprocessing.

## Final model

| Item | Value |
|---|---|
| Model | `StandardScaler` + `SVC(kernel="rbf")`, `class_weight=None` |
| Hyperparameters | `C = 100`, `gamma = 0.3 / n_features` |
| Features (set **S3**, 174) | 70 hand-crafted features (the 104 shared features without the `cumul` group) + 104 CUMUL features (Panchenko et al., NDSS 2016: 4 summary values + 100 interpolated points of the cumulative curve) |
| Preprocessing | first 41 packets of every trace removed (`SKIP_PREFIX = 41`), same as the shared baseline |
| Split | same as the baseline: stratified 80:20, `random_state = 42`; both the `random` split and the strict `url` split (2 of 10 subpages per site held out) |

**Why these choices** (details in the notebooks listed below):

- **RBF kernel.** On the shared baseline, RBF clearly beat the linear SVM (closed-world accuracy 0.831 vs 0.662 on the random split), which indicates non-linear class boundaries.
- **C and gamma.** Chosen by 3-fold *URL-grouped* cross-validation inside the training set (visits to the same URL stay in the same fold), using closed-world accuracy. The test set is not used for tuning. Grids: `C` in {1, 10, 100, 1000} and `gamma_mult` in {0.1, 0.3, 1, 3}.
- **Feature set S3.** S3 had the highest CV accuracy (0.529 ± 0.015), but S0 (0.524) and S1 (0.519) are within one standard deviation of it, so the three are not statistically distinguishable. S3 was fixed as the final set **before** looking at test results; S0 is reported only for comparison.
- **CUMUL features alone are weak for this SVM.** The CUMUL-only set (S2) reached only 0.450 CV accuracy even after tuning (its best setting sits on the edge of the grid, so it may improve with a wider grid).

## Notebooks

Each notebook is self-contained (the shared data loader, feature extraction, split and evaluation functions are repeated in cells 1–5). Run them in this order; later notebooks reuse the cache and CSV files of earlier ones if they exist in the same working directory, and recompute them otherwise.

| Step | Notebook | What it does |
|---|---|---|
| A | `SVM_baseline.ipynb` | Copy of the shared `baseline.ipynb` plus section 8-2: untuned SVM-linear (`C=1`) and SVM-rbf (`C=10`, `gamma="scale"`). Same split and metrics as Logistic Regression / Random Forest. |
| B | `SVM_mon_unmon_diagnosis.ipynb` | Diagnosis of why monitored and unmonitored traces are still separable after removing the first 41 packets (single-feature AUC, feature-group ablation for RF and SVM-rbf). Diagnostic only, not used for model selection. |
| C | `SVM_closed_group_ablation.ipynb` | Closed-world feature-group ablation (`drop` / `only` for 6 groups, URL split as the decision basis). Reads the open-binary AUC changes from step B (constant `B_OPEN_DELTA_AUC` in its settings cell). |
| D | `SVM_cumul_feature_sets.ipynb` | Compares feature sets S0–S3 (and S2 with 30 interpolation points), each with a small grid search. |
| E | `SVM_svm_tuning.ipynb` | Wider `C` / `gamma` grid search with URL-grouped CV; `class_weight` comparison and operating thresholds (FPR 1 / 5 / 10 %) from out-of-fold scores. Reuses the CV results of step D if present (`E_REUSE_D`). |
| F | `SVM_final_eval.ipynb` | **Final evaluation**: validation curves, learning curves, test-set evaluation (random + url split, all three tasks, 95 % confidence intervals), operating thresholds, error analysis and the figures used in the presentation. |

The test set is evaluated once, in step F. Predictions are saved to `results/stepF_test_*.npz` and reused on re-runs, so re-running the notebook does not re-fit the final models. Delete those files or set `F_FORCE_RERUN = True` only if you intentionally want to recompute them.

## How to run

The dataset (`mon_standard.pkl`, `unmon_standard10.pkl`) is not in the repository; see [`../DataSet/README.md`](../DataSet/README.md). The reported results were produced on Google Colab (scikit-learn on CPU, 2 parallel workers). Package versions are pinned in [`../requirements.txt`](../requirements.txt).

### Google Colab (used for the reported results)

1. Put the two `.pkl` files in your Drive at `MyDrive/ML_Team_Waffle/DataSet` (the default `COLAB_DATA_DIR`). If your folder is elsewhere, change `COLAB_DATA_DIR` in the first code cell (setup).
2. Open a notebook in Colab, run all cells and allow Drive access when asked.
3. Optional: in `SVM_final_eval.ipynb`, set `F_DRIVE_SAVE_DIR` (settings cell F-0) to a Drive folder to back up the results during the run. It is `None` by default. `SVM_svm_tuning.ipynb` copies its results to `MyDrive/ML_Team_Waffle/SVM_outputs` in its last cell.

`cache/`, `results/` and `figures/` are written to the Colab session and disappear when it ends.

### Local

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.13
pip install -r requirements.txt
```

Put the `.pkl` files in `DataSet/` at the repository root and open a notebook (from the repository root or from inside `SVM/`); the notebooks look for `DataSet/` in the working directory and in its parent folder. `cache/`, `results/` and `figures/` are created in the working directory and are git-ignored.

Approximate cost on the 2-worker Colab runtime: the 12 test-set fits of step F took about 17 minutes. Steps D and E (grid search) are the slowest parts; the grids and the `*_RUN_*` flags at the top of each notebook can be reduced for a quick check.

## Results

All values are from the Colab runs saved in the notebooks (`SVM_baseline.ipynb`, `SVM_final_eval.ipynb`). Brackets are 95 % confidence intervals over test samples only; they do not include the variation caused by which 2 subpages per site were held out in the `url` split, so the real uncertainty there is larger.

### Closed-world (95 classes, accuracy)

| Model | Random split | URL split |
|---|---|---|
| Logistic Regression (baseline) | 0.6450 | – |
| Random Forest (baseline) | 0.8758 | 0.5503 |
| SVM-linear (baseline) | 0.6624 | 0.5189 |
| SVM-rbf, untuned (baseline) | 0.8311 | 0.5645 |
| **SVM-rbf, final (S3, C=100)** | **0.8371** [0.825, 0.849] | **0.5666** [0.551, 0.582] |

### Open-world, final model (S3)

| Task | Split | TPR | FPR | Precision | ROC-AUC | PR-AUC | Accuracy |
|---|---|---|---|---|---|---|---|
| Binary (threshold 0) | random | 0.9145 | 0.3835 | 0.8192 | 0.8806 | 0.9283 | – |
| Binary (threshold 0) | url | 0.8787 | 0.3770 | 0.8158 | 0.8588 | 0.9166 | – |
| Multi-class (96 classes) | random | 0.6934 | 0.0750 | 0.8637 | – | – | 0.7733 |
| Multi-class (96 classes) | url | 0.4784 | 0.0695 | 0.7439 | – | – | 0.6343 |

### Operating points (open-world binary, URL split)

The threshold is chosen on out-of-fold training scores for a target FPR and then applied to the test set.

| Target FPR | Achieved test FPR | TPR | Precision |
|---|---|---|---|
| 1 % | 0.0065 | 0.1579 | 0.9788 |
| 5 % | 0.0465 | 0.4500 | 0.9484 |
| 10 % | 0.0900 | 0.6137 | 0.9283 |

## Findings

- **Memorising pages vs. recognising sites.** Closed-world accuracy drops from 0.837 (random split) to 0.567 (url split) for the final model, and training accuracy is about 0.97 in both cases. The model recognises pages it has seen much better than unseen subpages of the same site, so the random split is optimistic. The CV accuracy on unseen URLs (0.529) is close to the url-split test accuracy (0.567), which supports using URL-grouped CV for tuning.
- **Tuning and extra features helped little.** Compared with the untuned SVM-rbf, the final model gains about 0.6 points (random) and 0.2 points (url) in closed-world accuracy, within the confidence interval of ±1.6 points. S3 and S0 are not distinguishable on the test set either. The bottleneck looks like the features / data rather than the SVM hyperparameters.
- **Errors concentrate on some sites.** On the url split, 12 of 95 sites have accuracy below 0.2 and 30 sites reach 0.8 or more. The two held-out subpages of the same site often differ a lot (mean accuracy difference 0.40), which suggests that subpages of one site produce different traffic.
- **Open-world binary FPR is high.** At the default threshold the FPR is about 0.38, and the untuned baseline and the Random Forest also show high FPR after removing the first 41 packets. The cause of the remaining difference between monitored and unmonitored traces is not verified (step B investigates candidate causes, but this README does not claim a conclusion), so binary scores should be read with care. With a stricter threshold, TPR at 5 % FPR is 0.45 on the url split.
- **Open-world multi-class.** On the url split 39 % of monitored test traces are classified as unmonitored and 13 % as another monitored site; only 48 % are identified correctly.

## Limitations

- Tuning used closed-world accuracy only, so the hyperparameters are not necessarily optimal for the open-world tasks.
- Operating thresholds come from fold models trained on 2/3 of the training data and are applied to a model trained on all of it, so the achieved FPR can differ from the target (as in the table above).
- The CUMUL implementation follows the paper but the paper does not specify the sampling axis exactly; it is computed on traces with the first 41 packets removed, so it is not identical to the original setting.
- The test set contains a larger share of monitored traces than real traffic, so precision is optimistic.
