# Naive Bayes: Website Fingerprinting

Naive Bayes for the Team Waffle website-fingerprinting project (closed-world, open-world binary, open-world multi-class). See the [main project README](../README.md) for the task definition, dataset, environment and the shared preprocessing.

Author: Kyaw May Kha Mon

## Final model

| Item | Value |
|---|---|
| Model | `CategoricalNB(alpha=1.0, min_categories=10)` (alpha = 1 is Laplace smoothing) |
| Step 1 | `DropCorrelated(thr=0.95)`: remove near-duplicate features (\|correlation\| > 0.95). 104 → 54 features (closed-world), 55 (open-world) |
| Step 2 | `KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="quantile")`: cut each feature into 10 bins with the same number of training traces |
| Input | the 104 shared baseline features (first 41 packets removed). No scaling, no log transform, no PCA |
| Fitting | all steps are fitted on training data only (one sklearn `Pipeline`) |
| Tasks | the same model for closed-world, open-world binary and open-world multi-class |
| Binary threshold | 0.5 on the probability of "monitored" (not tuned) |
| Split | same as the baseline: stratified 80:20, `random_state = 42`; both the `random` split and the strict `url` split |

**How the setting was chosen** (closed-world accuracy, random / url split):

| Part of the model | Choice | Experiment | Result |
|---|---|---|---|
| Features | 54 features (near-duplicates removed) | Exp 2 | 0.5832 / 0.4513 vs 104 features 0.4426 / 0.3755 |
| Bin type | quantile bins | Exp 3 | 0.5832 / 0.4513 vs equal-width 0.5350 / 0.4176 |
| Bins or no bins | use bins | Exp 4 | 0.5832 / 0.4513 vs Gaussian NB 0.3111 / 0.2845 |

- Settings were chosen by comparing test results (no cross-validation). All differences are larger than the 95 % error margin of about ±1.6 points.
- The number of bins (10) and alpha (1) were fixed, not tuned.
- Change from the proposal: the proposal planned to use all 104 features. Exp 2 showed that removing near-duplicate features helps, so the final model uses 54.

## Notebook

`NB_experiments.ipynb` (one notebook). Sections 1–5 are the shared baseline code (data loader, feature extraction, split, evaluation functions).

| Section | What it does |
|---|---|
| 1–5 | Shared setup from the team baseline |
| 6 – Exp 1 | NB with 3 basic features (trace length, duration, incoming fraction), compared with LR / RF |
| 6 – Exp 2 | 3 vs 104 vs 54 features (near-duplicates removed) |
| 6 – Exp 3 | Equal-width vs quantile bins, bin-count checks, % monitored per duration bin |
| 6 – Exp 4 | Binned NB vs Gaussian NB (no bins), feature skewness |
| 6 – Summary | All experiments in one table and one chart |
| 7 | Final model: train once, test on all 3 tasks × 2 splits, save the `.npz` prediction files for the team |

LR / RF numbers in the comparison tables are taken from the team baseline notebook (not re-run here).

## How to run

The dataset (`mon_standard.pkl`, `unmon_standard10.pkl`) is not in the repository; see [`../DataSet/README.md`](../DataSet/README.md).

### Google Colab (used for the reported results)

1. Put the two `.pkl` files in your Drive at `MyDrive/ML_Team_Waffle/DataSet` (the default `COLAB_DATA_DIR`). If your folder is elsewhere, change `COLAB_DATA_DIR` in the first code cell.
2. Open `NB_experiments.ipynb` in Colab, select **Runtime > Run all** and allow Drive access.
3. Section 7 saves the 6 prediction files to `MyDrive/NB_final_npz`.

The prediction files from the reported run (`NaiveBayes_{random,url}_{closed,binary,multi}.npz`) are shared here (not in the repository, `.npz` is git-ignored): https://drive.google.com/drive/folders/1rBsSAbUVVmu1LdzD4nGDKiAtJ7nkquKK?usp=sharing

### Local

Not tested for this notebook (all reported results come from Colab). The notebook includes the paths for a local run:

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.13
pip install -r requirements.txt
```

Put the `.pkl` files in `DataSet/` at the repository root and open the notebook (from the repository root or from inside `NaiveBayes/`). Section 7 saves the prediction files to `results/NB_final_npz/`. `cache/`, `results/` and `figures/` are git-ignored.

Run time (Colab, 2 CPU cores, 12 GB RAM, scikit-learn 1.6.1): data loading and feature extraction about 80 s. Naive Bayes training is fast (Exp 1: under 0.2 s per task).

## Results

### Final model (54 features, quantile bins)

| Task | Split | Accuracy | TPR | FPR | Precision | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Closed-world (95 classes) | random | 0.5832 | – | – | – | – | – |
| Closed-world (95 classes) | url | 0.4513 | – | – | – | – | – |
| Binary (threshold 0.5) | random | – | 0.6889 | 0.4435 | 0.7469 | 0.6906 | 0.8127 |
| Binary (threshold 0.5) | url | – | 0.7055 | 0.4430 | 0.7516 | 0.6981 | 0.8144 |
| Multi-class (96 classes) | random | 0.3986 | 0.5832 | 0.9520 | 0.3902 | – | – |
| Multi-class (96 classes) | url | 0.3133 | 0.4487 | 0.9440 | 0.3013 | – | – |

### All experiments (closed-world accuracy)

| Setting | Random split | URL split |
|---|---|---|
| Exp 1: 3 features | 0.2963 | 0.2305 |
| Exp 2: 104 features | 0.4426 | 0.3755 |
| **Exp 2/3: 54 features, quantile (final)** | **0.5832** | **0.4513** |
| Exp 3: 54 features, equal-width | 0.5350 | 0.4176 |
| Exp 4: 54 features, Gaussian NB | 0.3111 | 0.2845 |
| Random Forest (team baseline) | 0.8758 | 0.5503 |

## Findings

- **Repeated features hurt Naive Bayes.** NB treats every feature as a separate clue. Many of the 104 features say almost the same thing (for example, 28 of the 30 cumulative-curve points were removed as near-duplicates). Removing them raised closed-world accuracy from 0.4426 to 0.5832 (random) without adding any information.
- **Quantile bins work better than equal-width bins.** With equal-width bins, the 2 fullest bins hold 81.9 % of training traces on average; with quantile bins, 34.4 %. When most traces fall into a few bins, different websites look the same to NB.
- **Bins work much better than a bell-curve model.** 38 of 54 features are strongly skewed (|skewness| > 1), so Gaussian NB fits them badly (0.3111 vs 0.5832).
- **NB drops less than RF on unseen pages.** Random → url: NB −13.2 points, RF −32.6 points. NB stays below RF on both splits.
- **NB is weak in the open world.** Binary: NB catches 68.9 % of monitored traces but also flags 44.4 % of unmonitored traces. Precision (0.7469) is only a little above the share of monitored traces in the test set (0.655). Multi-class: about 95 % of unmonitored traces are labelled as some monitored site. "Unmonitored" is thousands of different sites in one class, so NB learns only a vague pattern for it.

## Limitations

- Settings were chosen by comparing test results, not by cross-validation.
- The number of bins, alpha and the binary threshold were not tuned.
- The near-duplicate cut-off (0.95) was fixed in advance.
- The test set has a larger share of monitored traces than real traffic, so precision is optimistic.
