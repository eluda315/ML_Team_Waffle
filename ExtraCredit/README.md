# Extra credit: Website Fingerprinting against TrafficSliver (Team Waffle)

[← Main project README](../README.md)

Machine Learning course project, extra credit ("Break WF defenses, traffic splitting").
TrafficSliver (Cadena et al., CCS 2020, as presented in the course introduction slides) splits one Tor connection over several entry paths, so an observer who sees only one path gets a fraction of the traffic. We apply the same website-fingerprinting classifiers as in the common assignment to the split traffic and measure how much the defense hurts the attack.

This folder is self-contained. The common-assignment baseline is `baseline.ipynb` at the repository root (`../baseline.ipynb`); we reuse its 104 features, split rule, metrics and models so that the numbers are comparable.

## Repository structure

```
ExtraCredit/
├── README.md
├── requirements.txt
├── baseline_extra.py          # split, models, evaluation (writes results/)
├── make_figures.py            # figures for the presentation (writes figures/)
├── DataSet/
│   ├── README.md
│   ├── preprocess_cells.py    # .cell files -> 104 features per file (writes DataSet/cache/)
│   ├── mon.zip                # not included (course data)
│   └── unmon.zip              # not included (course data)
├── SVM/                       # SVM baseline, grid search and final test (own README)
│   ├── README.md
│   └── SVM_extra_credit_tuning.ipynb
├── results/baseline_extra_results.csv
└── figures/                   # figure1_data_overview.png, figure2_baseline_results.png
```

## Dataset

Provided by the course, not included here (see `DataSet/README.md`). It is the BigEnough dataset with TrafficSliver (BWR) applied, split into 5 paths.

| Item | Value |
|---|---|
| Visits | 19,000 monitored (95 sites x 200) + 19,000 unmonitored = 38,000 |
| Files per visit | 6: `*_join.cell` and `*_split_0.cell` ... `*_split_4.cell` |
| Line format | `timestamp <TAB> direction(+1/-1) <TAB> direction*512` |
| Empty files | about 9.4% of the `split` files (a path that received no packets) |

**What `join` and `split` are (our interpretation, not stated by the course staff).** For all 38,000 visits the packet counts of the 5 `split` files add up exactly to the packet count of `join`, so we treat `join` as the traffic of all paths merged (no splitting), and each `split_k` as what an observer of path `k` sees. The timestamps of every `split` file restart at 0, so the 5 files cannot simply be merged by time.

## How to run

Use Python 3.13 and `pip install -r requirements.txt`. All steps below assume the repository folder `ExtraCredit/` as the starting point.

```bash
# 1) Preprocessing (reads the zip files directly, almost no RAM, ~1 min each)
cd DataSet
python preprocess_cells.py --mon-zip mon.zip --unmon-zip unmon.zip --tag full                    # -> cache/cells_full_skip0.npz
python preprocess_cells.py --mon-zip mon.zip --unmon-zip unmon.zip --skip-prefix 41 --tag full   # -> cache/cells_full_skip41.npz
cd ..

# 2) Baseline (about 25 minutes on the machine below; the 96-class Logistic Regression is the slowest part)
python baseline_extra.py                  # -> results/baseline_extra_results.csv

# 3) Figures
python make_figures.py                    # -> figures/*.png
```

Options: `python baseline_extra.py --scenarios B_join_skip41 --models RandomForest` runs a subset.

The SVM experiment is a separate notebook that uses the cache from step 1; see [SVM/](SVM/README.md).

## Experimental setup

### Preprocessing

- Each file is summarized into the same **104 features** as the common baseline (packet counts and ratios, timing statistics, bursts, ordering/concentration, 30-point cumulative size). The function `extract_features` is copied from `baseline.ipynb` (repository root).
- **`join`: the first 41 packets are removed** (time reset to 0 there), as in the common baseline. In `join`, the first 14 packet directions follow one fixed pattern for 67% of monitored and 0.03% of unmonitored visits, so without this step a model can tell the data source instead of the website (see Figure 1b).
- **`split`: nothing is removed.** There is no start-pattern gap in the `split` files (Figure 1b), and removing 41 packets would drop about 2,000 more short files per path.
- Files that are empty (or too short to compute features) are marked invalid and are not used.

### Split (to avoid leakage)

Visits (the 6 files of one page load) are split first: stratified 80:20 by site (unmonitored = one class), `random_state = 42`, giving 30,400 train visits and 7,600 test visits. All files of a visit are on the same side, so the 5 paths of one visit never appear in both train and test.

### Scenarios

| Scenario | Instances | Meaning |
|---|---|---|
| `A_split_pooled` (main) | every non-empty `split` file is one instance (172,085 files) | the attacker sees one path |
| `B_join_skip41` | one `join` file per visit, first 41 packets removed | reference: no splitting |
| `B_join_skip0` | `join` without removal | diagnostic only (start-pattern leakage) |
| `C_concat5` | the 5 `split` feature vectors of a visit concatenated (+5 "non-empty" flags; empty path = 0) | the attacker sees all 5 paths |

### Models and metrics

Baselines are the same as in the common assignment: Logistic Regression (standardized, `max_iter = 1000`) and Random Forest (200 trees), no hyperparameter tuning. An RBF SVM was additionally tuned for scenario A ([SVM/](SVM/README.md)). Tasks and metrics: Closed-world (95 sites, Accuracy), Open-world binary (TPR, FPR, Precision, ROC-AUC, PR-AUC), Open-world multi-class (96 labels = 95 sites + unmonitored; TPR, FPR, Precision, Accuracy).

### Environment of the LR / RF results

| Item | Value |
|---|---|
| OS | Windows 11 |
| CPU | 16 physical / 22 logical cores |
| RAM | 31.5 GB |
| Software | Python 3.13.5, numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, matplotlib 3.10.0 |

## Results

Full table: `results/baseline_extra_results.csv`. Figures: `figures/`.

### Closed-world accuracy (95 sites, random guess = 0.0105)

| Scenario | Logistic Regression | Random Forest |
|---|---|---|
| B: `join`, first 41 removed (no splitting) | 0.6026 | **0.8537** |
| A: one `split` path | 0.0652 | **0.0950** |
| C: 5 paths concatenated | 0.1492 | 0.1424 |

The course slides report 5.02 to 15.44% for TrafficSliver-Net against 98.20 to 98.75% undefended (k-NN, CUMUL, k-FP, DF). Our one-path and five-path numbers are in the same range, so the defense works against these baseline classifiers.

### Open-world (Random Forest)

| Scenario | Binary ROC-AUC | Binary TPR / FPR | Multi TPR / FPR / Precision | Multi Accuracy |
|---|---|---|---|---|
| B: `join`, first 41 removed | 0.9425 | 0.8576 / 0.1224 | 0.5903 / 0.0097 / 0.9257 | 0.7903 |
| B: `join`, not removed (diagnostic) | 0.9998 | 0.9997 / 0.0021 | 0.8532 / 0.0005 / 0.8577 | 0.9263 |
| A: one `split` path | 0.6589 | 0.6329 / 0.4216 | 0.0156 / 0.0101 / 0.2568 | 0.4968 |
| C: 5 paths concatenated | 0.7601 | 0.7079 / 0.3334 | 0.0097 / 0.0005 / 0.5692 | 0.5046 |

Logistic Regression results for all tasks are in the CSV.

### SVM on one `split` path (scenario A)

| Model | Closed accuracy | Binary ROC-AUC | Binary TPR / FPR | Multi TPR / FPR / Precision |
|---|---|---|---|---|
| Random Forest (for reference) | 0.0950 | 0.6589 | 0.6329 / 0.4216 | 0.0156 / 0.0101 / 0.2568 |
| SVM baseline (`C = 10`) | 0.0870 | 0.6021 | 0.7055 / 0.5590 | 0.0045 / 0.0094 / 0.1455 |
| SVM tuned (`C = 100`) | 0.0915 | 0.6029 | 0.6995 / 0.5499 | 0.0043 / 0.0089 / 0.1491 |

The open-world SVMs were trained on 39,978 instances and Random Forest on 137,645, so those columns are not a like-for-like comparison. Details: [SVM/README.md](SVM/README.md).

**Reading the numbers**
- Removing the first 41 packets of `join` lowers the open-world binary ROC-AUC from 0.9998 to 0.9425 but barely changes closed-world accuracy (0.8618 to 0.8537): the start pattern only helps to separate monitored from unmonitored traffic.
- For A and C the multi-class Accuracy is not informative: about half of the test files are unmonitored (49% in A, 50% in C), so predicting "unmonitored" for everything already gives about 0.5. Use TPR, FPR and Precision.
- Figure 1 (data overview) and Figure 2 (results) are in `figures/`.

## Limitations

- LR and RF are not tuned, the SVM search is small (scenario A only), and no features are designed for split traffic; the numbers are not the best possible attack.
- The random split mixes different visits of the same page into train and test. A split that holds out whole sub-pages (the `url` split of the common baseline) is **not** done here, because the mapping between the file number in `NN-XXX_*.cell` and the 10 sub-pages is not given.
- Monitored : unmonitored is 1 : 1 here (19,000 : 19,000); precision depends on this ratio. The common baseline uses a different ratio, and we have not verified whether this data comes from the same page visits as the common-assignment `.pkl` files, so the two sets of numbers should not be compared one to one.
- After removing 41 packets, `join` is still easy to separate into monitored and unmonitored (ROC-AUC 0.94); we did not verify why (trace length and duration differ between the two groups).
- `join` is interpreted by us as the merged traffic (see Dataset).
