# Website Fingerprinting with Machine Learning (Team Waffle)

Machine Learning course project. The goal is to identify which website a user visited by analyzing only the network traffic trace (packet direction and timing).

## Tasks

| Scenario | Labels | Metrics |
|---|---|---|
| Closed-world | 95 monitored sites | Accuracy |
| Open-world, binary | monitored = `1`, unmonitored = `-1` | TPR, FPR, Precision, ROC-AUC, PR-AUC |
| Open-world, multi-class | monitored = `0`–`94`, unmonitored = `-1` | TPR, FPR, Precision, Accuracy |

## Models

Each folder has its own README with the settings, notebooks and detailed results.

| Model | Final setting (summary) | Features | How the setting was chosen | Details |
|---|---|---|---|---|
| Naive Bayes | drop near-duplicate features → 10 quantile bins → `CategoricalNB` | 54 (closed), 55 (open) | comparison of test results | [NaiveBayes/](NaiveBayes/README.md) |
| k-NN | `StandardScaler` → Manhattan, distance weights, K = 5 / 11 / 5 | 24 | cross-validation on the training set | [kNN/](kNN/README.md) |
| Random Forest | 200 trees, setting selected per split and task | 104 | URL-grouped CV on the training set | [RandomForest/](RandomForest/README.md) |
| SVM | quantile transform → `StandardScaler` → RBF, `C = 30`, `gamma = 1/104` | 104 | URL-grouped CV on the training set (kernel: test results) | [SVM/](SVM/README.md) |

K is listed as closed / open-binary / open-multi.

**Extra credit** (website fingerprinting against TrafficSliver, traffic splitting): [ExtraCredit/](ExtraCredit/README.md), including SVM tuning in [ExtraCredit/SVM/](ExtraCredit/SVM/README.md)

## Results by model

Each value is `random split / url split`. The numbers are collected from the folder READMEs and notebooks; they were not produced by a single common run, and the amount of tuning differs between models.

### Closed-world

| Model | Accuracy |
|---|---|
| Naive Bayes | 0.583 / 0.451 |
| k-NN | 0.772 / 0.499 |
| Random Forest ¹ | 0.876 / 0.550 |
| SVM | 0.843 / 0.573 |

### Open-world, binary

| Model | ROC-AUC | PR-AUC | TPR | FPR | Precision |
|---|---|---|---|---|---|
| Naive Bayes | 0.691 / 0.698 | 0.813 / 0.814 | 0.689 / 0.706 | 0.444 / 0.443 | 0.747 / 0.752 |
| k-NN | 0.884 / 0.817 | 0.930 / 0.890 | 0.953 / 0.889 | 0.523 / 0.519 | 0.776 / 0.765 |
| Random Forest ¹ | 0.952 / 0.902 | 0.973 / 0.947 | 0.959 / 0.873 | 0.277 / 0.270 | 0.868 / 0.860 |
| SVM | 0.926 / 0.884 | – | – | – | – |

TPR, FPR and precision are at each model's default threshold. "–" means not recorded in the repository.

### Open-world, multi-class

| Model | Accuracy | TPR | FPR | Precision |
|---|---|---|---|---|
| Naive Bayes | 0.399 / 0.313 | 0.583 / 0.449 | 0.952 / 0.944 | 0.390 / 0.301 |
| k-NN ² | 0.701 / 0.525 | 0.731 / 0.461 | 0.356 / 0.352 | 0.675 / 0.473 |
| Random Forest ¹ | 0.821 / 0.616 | 0.739 / 0.424 | 0.023 / 0.019 | 0.930 / 0.808 |
| SVM | 0.829 / 0.645 | 0.791 / 0.511 | 0.099 / 0.101 | 0.852 / 0.701 |

TPR counts a monitored trace as correct only if the exact site is predicted.

¹ Values of the baseline Random Forest setting (`baseline.ipynb`). Cross-validation selects this setting for random closed-world and both multi-class cases. It selects other settings for url closed-world (`max_depth=40`) and open-binary (`criterion="entropy"`), whose test results are not saved in the repository.

² Reported in the k-NN README; the saved outputs of `knn-model.ipynb` do not include these `K = 5` values.

## Repository structure

```
├── README.md
├── requirements.txt
├── baseline.ipynb      # shared preprocessing, features, split, evaluation, baseline models
├── DataSet/            # put the .pkl files here (not included)
├── NaiveBayes/
├── kNN/
├── RandomForest/
├── SVM/
└── ExtraCredit/        # traffic-splitting defense experiments (own data and requirements)
```

Running the notebooks creates `cache/` (extracted features and split indices), `figures/` and `results/`. No cache files are needed in advance.

## Dataset

The dataset is provided by the course and is not included in this repository.

| File | Content | Traces |
|---|---|---|
| `mon_standard.pkl` | 95 monitored sites, 10 subpages each, 20 visits per subpage | 19,000 |
| `unmon_standard10.pkl` | unmonitored sites | 10,000 |

## How to run

The steps below run the shared baseline. For the model notebooks, see the README in each folder.

### Option A: Google Colab (used for the reported results)

1. Upload the two `.pkl` files to a folder in your Google Drive, for example `MyDrive/ML_Team_Waffle/DataSet`.
2. Open `baseline.ipynb` in Colab.
3. In the settings cell, set `COLAB_DATA_DIR` to that folder.
4. Select **Runtime > Run all** and allow Drive access.

`cache/`, `figures/` and `results/` are written to the Colab session and are removed when the session ends.

### Option B: Local (Jupyter or VS Code)

Use Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Put the `.pkl` files in `DataSet/`, then run all cells of `baseline.ipynb` from the repository root:

```bash
jupyter notebook baseline.ipynb
```

A full run took roughly 15 to 20 minutes on Colab. Run time depends on the hardware.

## Experimental setup

### Environment of the baseline results

| Item | Value |
|---|---|
| Platform | Google Colab, CPU runtime (Linux) |
| CPU | 1 physical core, 2 logical cores |
| RAM | 12.7 GB |
| Software | Python 3.13.18, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, matplotlib 3.10.0 |

### Data processing and models

- **Preprocessing:** the first 41 packets of every trace are removed and time is reset to 0 at that point (`SKIP_PREFIX = 41`). Without this step, the start pattern alone separates monitored from unmonitored data, so a model can learn the data source instead of the website.
- **Features:** 104 features per trace (packet counts, timing statistics, packets per second, bursts, packet ordering, concentration, cumulative size).
- **Random split (main):** stratified 80:20 over all traces, `random_state = 42`. Train 23,200 / test 5,800. The closed-world task uses the monitored part (15,200 / 3,800).
- **URL split (strict):** for each monitored site, 2 of the 10 subpages are used only for testing, so the model is tested on pages it has not seen.
- **Baselines:** Logistic Regression (standardized, `max_iter=1000`) and Random Forest (200 trees).

## Baseline results

Values from the Colab run saved in `baseline.ipynb` (environment above). A local re-run on Windows with Python 3.13 and the versions in `requirements.txt` reproduced all Random Forest results; Logistic Regression differed by less than 0.002. Other platforms or library versions can give slightly different numbers.

### Random split

| Task | Model | Accuracy | TPR | FPR | Precision | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Closed | Logistic Regression | 0.6450 | | | | | |
| Closed | Random Forest | 0.8758 | | | | | |
| Open binary | Logistic Regression | | 0.8679 | 0.5190 | 0.7606 | 0.7827 | 0.8644 |
| Open binary | Random Forest | | 0.9592 | 0.2770 | 0.8681 | 0.9517 | 0.9734 |
| Open multi | Logistic Regression | 0.6152 | 0.5037 | 0.1730 | 0.6614 | | |
| Open multi | Random Forest | 0.8212 | 0.7389 | 0.0225 | 0.9301 | | |

### URL split (Random Forest)

| Task | Accuracy | TPR | FPR | Precision | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Closed | 0.5503 | | | | | |
| Open binary | | 0.8734 | 0.2700 | 0.8601 | 0.9016 | 0.9474 |
| Open multi | 0.6160 | 0.4239 | 0.0190 | 0.8079 | | |

### Limitations

- The test set contains a larger share of monitored traces than real traffic would, so precision is optimistic.
- In the random split, visits to the same URL appear in both train and test.
- The cause of the remaining difference between monitored and unmonitored data after prefix removal has not been verified.
