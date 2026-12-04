# Extra credit: Random Forest against TrafficSliver

Random Forest on the split traffic, tuned by cross-validation and tested once. See the [Extra credit README](../README.md) for the dataset, preprocessing, split and scenarios.

Notebook: [`RF_extra_credit.ipynb`](RF_extra_credit.ipynb) (saved with its outputs).

## Setup

| Item | Value |
|---|---|
| Scenario | `A_split_pooled`: each non-empty `split` file is one instance (the attacker sees one of the 5 paths) |
| Features | the 104 features from `preprocess_cells.py` |
| Model | `RandomForestClassifier`, 200 trees, `random_state = 42` |
| Split | same as `baseline_extra.py`: by visit, stratified 80:20, `random_state = 42` |
| Train / test size | closed-world 69,608 / 17,430; open-world 137,645 / 34,440 |

## Tuning

- Candidates: the 5 Random Forest settings from the main project.
- 15,002 closed-world training instances, 3-fold `StratifiedGroupKFold` grouped by visit. The test set is not used.
- The best setting is used for all three tasks.

| Candidate | Changed parameter | CV accuracy |
|---|---|---|
| **RF_Depth20 (selected)** | `max_depth = 20` | **0.0639 ± 0.0009** |
| RF_Baseline | – (gini, `max_features = "sqrt"`) | 0.0603 ± 0.0011 |
| RF_Depth40 | `max_depth = 40` | 0.0599 ± 0.0020 |
| RF_Log2 | `max_features = "log2"` | 0.0551 ± 0.0020 |
| RF_Entropy | `criterion = "entropy"` | 0.0547 ± 0.0015 |

## Results (test set)

"RF untuned" is from the team baseline ([`../results/baseline_extra_results.csv`](../results/baseline_extra_results.csv)), same data and split.

| Task | Metric | RF untuned | RF tuned (RF_Depth20) | No defense (RF untuned, `join`) |
|---|---|---|---|---|
| Closed-world | Accuracy | 0.0950 | **0.1008** | 0.8537 |
| Open-world binary | ROC-AUC | 0.6589 | **0.6725** | 0.9425 |
| Open-world binary | TPR / FPR | 0.6329 / 0.4216 | 0.6884 / 0.4654 | – |
| Open-world multi | TPR / FPR | 0.0156 / 0.0101 | 0.0115 / 0.0015 | – |
| Open-world multi | Precision | 0.2568 | 0.3521 | – |

Random guess for closed-world is 1/95 ≈ 0.0105.

## Findings

- **Tuning helps a little.** Closed-world accuracy 0.0950 → 0.1008, binary ROC-AUC 0.6589 → 0.6725.
- **The defense still works.** With one split path, accuracy is about 0.10, compared with 0.85 without the defense.
- **Open-world multi-class:** fewer false alarms (FPR 0.0101 → 0.0015), but only about 1 % of monitored visits are identified.

## How to run

Google Colab, CPU runtime. Set `ZIP_DIR` (Drive folder with `mon.zip` / `unmon.zip`) and `SAVE_DIR` (output folder) in the first code cell, then run all cells. Feature extraction takes about 10 minutes the first time (saved to `SAVE_DIR` and reused), tuning about 17 minutes, and the final test about 20 minutes.

## Limitations

- Only scenario `A_split_pooled` was run.
- The setting was chosen by closed-world CV and not tuned separately for the open-world tasks.
- Tuning used about 15,000 training instances, not the full training set.
