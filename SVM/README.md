# SVM: Website Fingerprinting

RBF-kernel SVM for the Team Waffle website-fingerprinting project (closed-world, open-world binary, open-world multi-class). See the [root README](../README.md) for the task definition, dataset, environment and the shared preprocessing.

## Final model

| Item | Value |
|---|---|
| Pipeline | `QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=0)` → `StandardScaler` → `SVC(kernel="rbf")` |
| Hyperparameters | `C = 30`, `gamma = 1.0 / 104`, `class_weight=None` |
| Tasks | the same setting for closed-world, open-world binary and open-world multi-class |
| Features | the 104 shared baseline features |
| Preprocessing | first 41 packets of every trace removed (`SKIP_PREFIX = 41`); both transforms are fitted on training data only |
| Binary score | `decision_function`, default threshold 0 |
| Split | same as the baseline: stratified 80:20, `random_state = 42`; `random` split and strict `url` split (2 of 10 subpages per site held out) |

## How the final model was chosen

All cross-validation (CV) below is 3-fold **URL-grouped** CV inside the training set (visits to the same URL stay in the same fold).

| Decision | Evidence | Result |
|---|---|---|
| RBF kernel (vs linear) | untuned models compared on the **test** set (`SVM_baseline.ipynb`) | closed-world accuracy 0.831 vs 0.662 (random), 0.565 vs 0.519 (url) |
| 104 shared features (vs CUMUL sets) | closed-world CV accuracy (`SVM_cumul_feature_sets.ipynb`) | the best set (174 features) reached 0.529 ± 0.015 and the 104 features 0.523, within one standard deviation, so the team's common features are used |
| `class_weight=None` | out-of-fold comparison (`SVM_svm_tuning.ipynb`, measured on the 174-feature set) | `balanced` sharply increased the multi-class false-positive rate (about 0.64) |
| Quantile transform | open-binary out-of-fold ROC-AUC (step G) | 0.849 → 0.867, higher in all 3 folds. Features with \|skewness\| > 2 went from 34 to 2 |
| `C = 30`, `gamma = 1 / 104` | re-tuning after the transform (`SVM_quantile_tunning_final_eval.ipynb`) | see below |

**Re-tuning (step I).** The transform was first run with `C = 100` carried over from the `StandardScaler` model, and the selected `gamma` multiplier (1, where `gamma = multiplier / 104`) was at the edge of its grid. Step I searches the full grid of `C` in {30, 100, 300} and multiplier in {0.3, 1, 3, 10}. The rule fixed in advance was to replace `C = 100, multiplier = 1` only if the open-binary out-of-fold ROC-AUC is higher in all 3 folds, the mean gain is at least 0.003, and closed-world CV accuracy drops by no more than 0.01.

| Configuration | Closed-world CV accuracy | Open-binary out-of-fold ROC-AUC |
|---|---|---|
| `C = 100`, multiplier 1 (reference) | 0.5388 ± 0.0106 | 0.8666 ± 0.0099 |
| **`C = 30`, multiplier 1 (adopted)** | **0.5388 ± 0.0103** | **0.8706 ± 0.0121** |

`C = 30` passed the rule: the AUC gain is +0.0040 on average (+0.0051, +0.0012, +0.0058 per fold) and closed-world accuracy is unchanged. The gain is small compared with the spread between folds, and the best configuration lies on the lower edge of the `C` grid.

The step G notebook (the first quantile comparison) is not in the repository. Step I reproduces its quantile reference and test results; the `StandardScaler` out-of-fold AUC (0.849) and the skewness counts are quoted from the notes in `SVM_quantile_tunning_final_eval.ipynb`.

## Notebooks

The shared data loader, feature extraction, split and evaluation functions are repeated in the first cells of each notebook.

| Step | Notebook | What it does |
|---|---|---|
| A | `SVM_baseline.ipynb` | Copy of the shared `baseline.ipynb` plus section 8-2: untuned SVM-linear (`C=1`) and SVM-rbf (`C=10`, `gamma="scale"`). |
| B | `SVM_mon_unmon_diagnosis.ipynb` | Why monitored and unmonitored traces are still separable after removing the first 41 packets. Diagnostic only, not used for model selection. |
| C | `SVM_closed_group_ablation.ipynb` | Closed-world feature-group ablation. Reads the open-binary AUC changes from step B (`B_OPEN_DELTA_AUC`). |
| D | `SVM_cumul_feature_sets.ipynb` | Compares feature sets S0 (104 shared), S1 (70, without `cumul`), S2 (CUMUL only) and S3 (S1 + S2, 174). |
| E | `SVM_svm_tuning.ipynb` | Wider `C` / `gamma` grid search, `class_weight` comparison and operating thresholds. |
| I | `SVM_quantile_tunning_final_eval.ipynb` | Re-tunes `C` and `gamma` with the quantile transform (CV only for selection), evaluates the **final model** on the test set, and in its last code cell saves the test predictions / scores as 6 `.npz` files for the team comparison. |

The notebooks are saved with their outputs.

## How to run

The dataset (`mon_standard.pkl`, `unmon_standard10.pkl`) is not in the repository; see [`../DataSet/README.md`](../DataSet/README.md). The reported results were produced on Google Colab (scikit-learn on CPU, 2 parallel workers). Package versions are pinned in [`../requirements.txt`](../requirements.txt).

### Google Colab (used for the reported results)

1. Put the two `.pkl` files in your Drive at `MyDrive/ML_Team_Waffle/DataSet` (the default `COLAB_DATA_DIR`). If your folder is elsewhere, change `COLAB_DATA_DIR` in the first code cell (setup).
2. Open a notebook in Colab, run all cells and allow Drive access when asked.

`cache/`, `results/` and `figures/` are written to the Colab session and disappear when it ends.

### Local

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.13
pip install -r requirements.txt
```

Put the `.pkl` files in `DataSet/` at the repository root and open a notebook (from the repository root or from inside `SVM/`); the notebooks of steps A to E look for `DataSet/` in the working directory and in its parent folder. `cache/`, `results/` and `figures/` are created in the working directory and are git-ignored.

Steps D and E (grid search) are the slowest of steps A to E; the grids and the `*_RUN_*` flags at the top of each notebook can be reduced for a quick check.

### Notes for `SVM_quantile_tunning_final_eval.ipynb`

- Its default `COLAB_DATA_DIR` is `MyDrive/26-2/기계학습/DataSet`, which differs from the other notebooks. Change it to your own folder.
- Locally it looks only for `DataSet/` in the working directory. Run it from the repository root, or set `DATA_DIR = Path("../DataSet")`.
- It uses personal Drive paths to save and reuse results (`I_DRIVE_SAVE_DIR`, `I_REUSE_DIRS`). Set them to `None` / `[]` if you do not need them. Without cached step G results more models are trained.
- The export cell writes `SVM_{random,url}_{closed,binary,multi}.npz` to `final_npz/`, zips them as `SVM_npz.zip` and, on Colab, copies them next to `I_DRIVE_SAVE_DIR`. Keys: `te` (row index in the full data of 29,000 traces), `pred_te` (closed, multi), `score_te` (binary, `decision_function`), and `P_te`, `classes`, `D_te` (multi).
- For the multi-class task this notebook uses `predict()`, while the final comparison uses the argmax of `P_te`. The argmax of `P_te` (`SVC(probability=True)`) agrees with it on only 94.4 % (random) and 92.9 % (url) of test traces, so metrics computed from `P_te` differ.
- In the saved run (Colab, 2 workers, step G cache reused) the CV search took about 26 minutes, the test evaluation 4 minutes and the export 9 minutes.

## Results

Values are from the Colab runs saved in the notebooks, except where noted. The main table below matches the team's [final comparison](../final_comparison.ipynb). In the `url` split the intervals do not include the variation caused by which 2 subpages per site were held out.

### Final model (quantile, C = 30)

| Task | Split | TPR | FPR | Precision | ROC-AUC | Accuracy |
|---|---|---|---|---|---|---|
| Closed-world | random | – | – | – | – | 0.8426 [0.831, 0.854] |
| Closed-world | url | – | – | – | – | 0.5734 [0.558, 0.589] |
| Binary | random | 0.9287 | 0.2530 | 0.8746 | 0.926 [0.919, 0.933] | – |
| Binary | url | 0.8453 | 0.2435 | 0.8683 | 0.884 [0.875, 0.892] | – |
| Multi-class | random | 0.7611 | 0.0700 | 0.8677 | – | 0.8193 |
| Multi-class | url | 0.4918 | 0.0670 | 0.7393 | – | 0.6440 |

Binary TPR, FPR and precision are at decision score 0; PR-AUC is 0.9555 (random) and 0.9336 (url).

Multi-class values take the class with the highest probability in `P_te`. With `predict()`, as printed in `SVM_quantile_tunning_final_eval.ipynb`, they are:

| Split | TPR | FPR | Precision | Accuracy |
|---|---|---|---|---|
| random | 0.7905 | 0.0985 | 0.8517 | 0.8288 |
| url | 0.5108 | 0.1010 | 0.7005 | 0.6447 |

Open-binary TPR at a fixed FPR, read from the test ROC curve (the thresholds are therefore chosen on the test set):

| Split | FPR 1 % | FPR 5 % | FPR 10 % | FPR 20 % |
|---|---|---|---|---|
| random | 0.284 | 0.673 | 0.792 | 0.894 |
| url | 0.245 | 0.564 | 0.688 | 0.815 |

### Test-set comparison of the three SVM versions

| Metric | Split | `StandardScaler`, C = 100 | Quantile, C = 100 | Quantile, C = 30 (final) |
|---|---|---|---|---|
| Closed-world accuracy | random | 0.8297 | 0.8418 | 0.8426 |
| Closed-world accuracy | url | 0.5697 | 0.5732 | 0.5734 |
| Open-binary ROC-AUC | random | 0.889 | 0.930 | 0.926 |
| Open-binary ROC-AUC | url | 0.862 | 0.881 | 0.884 |
| Multi-class TPR / FPR (`predict()`) | random | 0.722 / 0.084 | 0.793 / 0.112 | 0.791 / 0.099 |
| Multi-class TPR / FPR (`predict()`) | url | 0.495 / 0.080 | 0.510 / 0.111 | 0.511 / 0.101 |

The quantile transform raises open-binary AUC. Changing `C` from 100 to 30 makes little difference on the test set: AUC is 0.003 lower on the random split (95 % interval of the difference -0.006 to -0.000) and 0.002 higher on the url split (-0.000 to 0.005). The Random Forest baseline remains higher in open-binary AUC (0.952 random, 0.902 url).

### Baselines (closed-world accuracy, `SVM_baseline.ipynb`)

| Model | Random split | URL split |
|---|---|---|
| Logistic Regression | 0.6450 | – |
| Random Forest | 0.8758 | 0.5503 |
| SVM-linear | 0.6624 | 0.5189 |
| SVM-rbf, untuned | 0.8311 | 0.5645 |

## Findings

- **Memorising pages vs. recognising sites.** Closed-world accuracy of the final model drops from 0.843 (random split) to 0.573 (url split). The model recognises pages it has seen much better than unseen subpages of the same site, so the random split is optimistic.
- **Tuning and extra features helped little in the closed world.** The three SVM versions in the comparison table differ by at most 1.3 points on the test set, and the feature sets compared in step D are within one standard deviation in CV.
- **The quantile transform mainly helped open-world binary detection** (comparison table above). Whether long-tailed features are the cause was not tested separately.
- **The default multi-class operating point moved.** With the final model both TPR and FPR are higher than with `StandardScaler`, so a single point does not show which one ranks better.

## Limitations

- The kernel was chosen from test-set results.
- The step G test results of the quantile model (`C = 100`) had been seen before the re-tuning of step I. Step I itself selects with CV only.
- The step I grid is coarse (3 values of `C`, 4 multipliers) and the adopted `C = 30` is on its edge, so smaller values were not tried. It uses 3 folds and a single `url` split.
- The final model is selected on open-binary AUC, so it is not necessarily optimal for the closed-world or multi-class tasks.
- The test set contains a larger share of monitored traces than real traffic, so precision is optimistic.
