# Random Forest Cross-Validation Experiments

Random Forest for the Team Waffle website-fingerprinting project. See the [root README](../README.md) for the task definition, dataset, environment, shared preprocessing and model comparison.

Notebook: [`RandomForest_CV_Final.ipynb`](RandomForest_CV_Final.ipynb). On Colab, set `COLAB_DATA_DIR` in the setup cell; locally, run it with the repository root as the working directory so that it finds `DataSet/`.

Test results of the settings selected here are in the [final comparison](../final_comparison.ipynb) and the [root README](../README.md#results-by-model); the prediction files are `results_npz/RF_*.npz`.

## 1. Project Scope

This report documents **only the cross-validation experiment recorded in `RandomForest_CV_Final.ipynb`**. Results from earlier experiments and separate baseline test evaluations are intentionally excluded.

The experiment compares five Random Forest configurations across two data splits and three classification tasks. Model selection is based on three-fold, URL-grouped cross-validation performed on each training split.

## 2. Dataset and Features

The notebook loads:

- 19,000 monitored traces from 95 websites
- 10,000 unmonitored traces
- 29,000 traces in total
- 104 extracted features per trace

The preprocessing used in the notebook removes the first 41 packets of each trace. The feature matrix therefore has shape `(29000, 104)`.

## 3. Classification Tasks

| Task | Training labels / classes | Primary CV metric |
|---|---|---|
| Closed-world | 95 monitored website classes | Accuracy |
| Open-world binary | Monitored = `1`, unmonitored = `-1` | Average Precision (AP) |
| Open-world multi-class | 95 monitored website classes plus unmonitored = `-1` (96 classes) | Accuracy |

For the open-world multi-class task, the unmonitored class is treated as an additional class alongside the 95 monitored websites.

## 4. Data Splits

The notebook evaluates two outer training/test split definitions:

| Split | Construction | Purpose |
|---|---|---|
| Random | Stratified 80:20 visit-level split using random state 42 | Standard visit-level split |
| URL-disjoint | Two of the ten monitored subpage URLs per website are held out for testing; the remaining eight are used for training | Evaluate generalization across monitored URLs not used for training |

For the URL-disjoint split, the unmonitored traces are split using the corresponding random 80:20 partition. The CV model-selection procedure is run separately within the training portion of each split.

## 5. Cross-Validation Design

The notebook uses:

- `StratifiedGroupKFold`
- `n_splits=3`
- `shuffle=True`
- `random_state=42`

For monitored traces, all visits belonging to the same URL ID are assigned to the same group. This prevents visits to the same monitored URL from being distributed across the training and validation folds.

Unmonitored traces do not have URL IDs in the dataset representation used by the notebook. Each unmonitored trace is therefore treated as an independent group.

Cross-validation is run independently for every combination of split and task:

- 2 data splits
- 3 classification tasks
- 5 model candidates
- 3 folds

This results in **90 model fits** in total.

### Primary metric used for selection

| Task | Selection metric | Reason for its role in this experiment |
|---|---|---|
| Closed-world | Accuracy | Measures correct website classification |
| Open-world binary | Average Precision | Evaluates the ranking of monitored traces above unmonitored traces |
| Open-world multi-class | Accuracy | Measures exact classification across all 96 classes |

Only the primary metric is used to rank candidates for each split/task combination.

## 6. Random Forest Configurations

All candidates use 200 trees and the same baseline settings except for the parameter explicitly changed in the candidate definition.

| Candidate | `criterion` | `max_features` | `max_depth` |
|---|---|---|---|
| RF_Baseline | `gini` | `sqrt` | `None` |
| RF_Entropy | `entropy` | `sqrt` | `None` |
| RF_Log2 | `gini` | `log2` | `None` |
| RF_Depth20 | `gini` | `sqrt` | `20` |
| RF_Depth40 | `gini` | `sqrt` | `40` |

Other explicitly configured parameters include `min_samples_split=2`, `min_samples_leaf=1`, `bootstrap=True`, `n_jobs=-1`, and `random_state=42`. The optional `max_features=None` candidate was disabled.

## 7. Selected Cross-Validation Results

The following table reports the selected candidate for each split/task combination. Scores are the mean and sample standard deviation across the three validation folds.

| Split | Task | Selected candidate | Primary metric | CV mean ± std |
|---|---|---|---|---:|
| Random | Closed-world | RF_Baseline | Accuracy | **49.270% ± 1.884%** |
| Random | Open-world binary | RF_Entropy | AP | **93.727% ± 0.444%** |
| Random | Open-world multi-class | RF_Baseline | Accuracy | **59.408% ± 2.390%** |
| URL-disjoint | Closed-world | RF_Depth40 | Accuracy | **49.109% ± 2.497%** |
| URL-disjoint | Open-world binary | RF_Entropy | AP | **93.828% ± 0.381%** |
| URL-disjoint | Open-world multi-class | RF_Baseline | Accuracy | **57.979% ± 0.432%** |

The selected parameter overrides are:

| Split / task | Selected candidate | Parameter override |
|---|---|---|
| Random / Closed-world | RF_Baseline | None; baseline settings |
| Random / Open-world binary | RF_Entropy | `criterion="entropy"` |
| Random / Open-world multi-class | RF_Baseline | None; baseline settings |
| URL-disjoint / Closed-world | RF_Depth40 | `max_depth=40` |
| URL-disjoint / Open-world binary | RF_Entropy | `criterion="entropy"` |
| URL-disjoint / Open-world multi-class | RF_Baseline | None; baseline settings |

## 8. Full Candidate Comparison

All values below are three-fold means ± standard deviations. The selected candidate is marked in each table.

### Random — Closed-world (Accuracy)

| Candidate | Mean ± standard deviation | Mean fit time / fold |
|---|---:|---:|
| RF_Baseline **(selected)** | 49.270% ± 1.884% | 43.4s |
| RF_Entropy | 47.223% ± 1.767% | 114.7s |
| RF_Log2 | 48.195% ± 1.771% | 29.0s |
| RF_Depth20 | 49.190% ± 1.880% | 42.0s |
| RF_Depth40 | 49.205% ± 1.762% | 43.6s |

### Random — Open-world binary (Average Precision (AP))

| Candidate | Mean ± standard deviation | Mean fit time / fold |
|---|---:|---:|
| RF_Baseline | 93.597% ± 0.538% | 37.5s |
| RF_Entropy **(selected)** | 93.727% ± 0.444% | 45.2s |
| RF_Log2 | 93.246% ± 0.630% | 24.3s |
| RF_Depth20 | 93.491% ± 0.554% | 36.2s |
| RF_Depth40 | 93.606% ± 0.526% | 37.5s |

### Random — Open-world multi-class (Accuracy)

| Candidate | Mean ± standard deviation | Mean fit time / fold |
|---|---:|---:|
| RF_Baseline **(selected)** | 59.408% ± 2.390% | 75.5s |
| RF_Entropy | 58.144% ± 2.199% | 180.8s |
| RF_Log2 | 58.395% ± 2.442% | 45.9s |
| RF_Depth20 | 59.004% ± 2.439% | 69.5s |
| RF_Depth40 | 59.392% ± 2.443% | 73.5s |

### URL-disjoint — Closed-world (Accuracy)

| Candidate | Mean ± standard deviation | Mean fit time / fold |
|---|---:|---:|
| RF_Baseline | 49.063% ± 2.512% | 42.7s |
| RF_Entropy | 46.529% ± 1.737% | 109.4s |
| RF_Log2 | 47.621% ± 2.187% | 25.4s |
| RF_Depth20 | 48.964% ± 2.317% | 41.7s |
| RF_Depth40 **(selected)** | 49.109% ± 2.497% | 41.1s |

### URL-disjoint — Open-world binary (Average Precision (AP))

| Candidate | Mean ± standard deviation | Mean fit time / fold |
|---|---:|---:|
| RF_Baseline | 93.730% ± 0.369% | 37.3s |
| RF_Entropy **(selected)** | 93.828% ± 0.381% | 44.6s |
| RF_Log2 | 93.349% ± 0.338% | 22.4s |
| RF_Depth20 | 93.637% ± 0.460% | 35.5s |
| RF_Depth40 | 93.730% ± 0.372% | 37.2s |

### URL-disjoint — Open-world multi-class (Accuracy)

| Candidate | Mean ± standard deviation | Mean fit time / fold |
|---|---:|---:|
| RF_Baseline **(selected)** | 57.979% ± 0.432% | 73.0s |
| RF_Entropy | 56.690% ± 0.117% | 173.4s |
| RF_Log2 | 57.272% ± 0.346% | 43.9s |
| RF_Depth20 | 57.504% ± 0.541% | 69.7s |
| RF_Depth40 | 57.979% ± 0.475% | 71.8s |


## 9. Results Analysis

### 9.1 Open-world binary classification has the highest CV scores

Average Precision is approximately 93.7–93.8% in both split settings. RF_Entropy is selected for both Random and URL-disjoint training splits.

The gain over RF_Baseline is small:

- Random: 93.727% versus 93.597%, an increase of about 0.130 percentage points.
- URL-disjoint: 93.828% versus 93.730%, an increase of about 0.098 percentage points.

Therefore, Entropy is the top candidate for this task in the tested search space, but the improvement over Gini is modest rather than substantial.

### 9.2 Closed-world classification is considerably more difficult under URL-grouped validation

The selected closed-world Accuracy is 49.270% for the Random split and 49.109% for the URL-disjoint split.

These values are close. This should be interpreted in the context of the CV design: **both CV procedures group monitored traces by URL ID**, so visits to the same monitored URL are not shared between a fold's training and validation subsets. Thus, even the CV run associated with the outer Random split performs URL-grouped validation inside its training data.

The similar scores do not establish that the two outer test splits have equivalent difficulty. They show that, under this common URL-grouped inner validation procedure, the selected closed-world models achieve similar average validation accuracy.

### 9.3 Open-world multi-class classification is more difficult than binary detection

The selected Open Multi Accuracy is 59.408% for Random and 57.979% for URL-disjoint CV.

Unlike binary detection, this task requires a monitored trace to be assigned to the correct website class, not merely identified as monitored. The lower accuracy relative to Open Binary AP indicates that exact website identification is a more challenging classification problem in these CV folds.

The Random Open Multi result also has a larger fold standard deviation (2.390%) than the URL-disjoint result (0.432%). This indicates greater variation among the three Random-split validation folds in this experiment. Since there are only three folds, this observation should be treated as descriptive rather than as a definitive estimate of uncertainty.

### 9.4 Entropy is not uniformly better than Gini

RF_Entropy is selected for Open Binary in both splits, but it performs worse than RF_Baseline in Closed-world and Open Multi.

For example:

- Random Closed: Entropy 47.223%, Baseline 49.270%.
- Random Open Multi: Entropy 58.144%, Baseline 59.408%.
- URL Closed: Entropy 46.529%, Baseline 49.063%.
- URL Open Multi: Entropy 56.690%, Baseline 57.979%.

The result demonstrates that the preferred split criterion depends on the prediction task. No single criterion is best across all tasks.

### 9.5 `max_features="log2"` underperforms the baseline in these runs

RF_Log2 has a lower mean primary score than RF_Baseline in all six split/task combinations. Within this limited candidate set, reducing the candidate feature count from `sqrt` to `log2` did not improve the primary CV metric.

### 9.6 Limiting tree depth produces only small changes

RF_Depth20 and RF_Depth40 generally remain close to the baseline, especially in Closed-world and Open Multi tasks. URL Closed selects Depth40, but its mean score is only about 0.046 percentage points above the baseline.

For URL Open Multi, Baseline and Depth40 have the same displayed mean score (57.979%). The saved selection chooses Baseline because the selection procedure breaks ties using lower fold standard deviation, then shorter mean fit time.

These results do not support a claim that limiting tree depth provides a substantial general improvement.

### 9.7 Entropy requires more training time in several tasks

The fold logs show that RF_Entropy is notably slower in Closed-world and Open Multi tasks. For example, its mean fit time per fold is approximately 114.7 seconds for Random Closed and 180.8 seconds for Random Open Multi, compared with 43.4 and 75.5 seconds for RF_Baseline, respectively.

Because the observed score gains from Entropy are task-specific and modest in Open Binary, training time is also relevant when considering the practical trade-off.

## 10. Limitations

1. **Only three folds:** Mean and standard deviation are calculated from three validation folds. More folds or repeated grouped CV would provide a more comprehensive view of variability.
2. **Unmonitored grouping:** Each unmonitored trace is treated as an independent group because the data representation does not provide URL IDs for unmonitored traces. Shared latent characteristics among unmonitored traces may therefore not be controlled by grouping.
3. **Limited hyperparameter search:** Only five configurations are compared, with `n_estimators=200` fixed. The selected candidate is the best among the tested configurations, not necessarily the globally optimal Random Forest.
4. **Preprocessing scope:** The first-41-packet removal is applied in dataset construction before the CV routine. The CV procedure does not re-estimate this preprocessing choice independently within each fold.
5. **CV scores are validation results:** The values in this report are cross-validation scores used for model selection. They are not final held-out test-set scores.
6. **Primary metrics differ by task:** Closed-world and Open Multi use Accuracy, while Open Binary uses Average Precision. Scores across different tasks should not be compared as if they measured exactly the same property.

## 11. Reproducibility

| Setting | Value |
|---|---|
| Random state | 42 |
| Random Forest trees | 200 |
| CV splitter | `StratifiedGroupKFold` |
| Number of folds | 3 |
| Feature count | 104 |
| Monitored traces | 19,000 |
| Unmonitored traces | 10,000 |
| Candidate configurations | 5 |
| Total CV fits | 90 |

The notebook records fold-level primary scores and fit times in its CV cell output. The selected model table is generated from the mean primary score, with ties resolved by lower standard deviation and then lower mean fit time.

## 12. Conclusion

The cross-validation experiment identifies different preferred Random Forest configurations for different prediction tasks. RF_Entropy is selected for Open Binary in both split settings, while RF_Baseline is selected for Random Closed and both Open Multi settings. RF_Depth40 is selected for URL-disjoint Closed-world classification, although its advantage over the baseline is very small.

The strongest CV scores occur in Open Binary classification, with Average Precision around 94%. Open Multi achieves approximately 58–59% Accuracy, while Closed-world grouped validation achieves approximately 49% Accuracy. The results indicate that exact website classification is more challenging than monitored-versus-unmonitored detection under the URL-grouped validation procedure.

Overall, the experiment suggests that hyperparameter effects are task-dependent and that the validation protocol is central to interpreting performance. The reported numbers should be understood strictly as three-fold grouped cross-validation results, not as final test-set performance.
