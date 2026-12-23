# Vodafone Music Subset — Machine Learning Project

Binary classification project predicting whether a telecom subscriber will subscribe to the **Vodafone Music** service (`target`: `1` — subscribed, `0` — not subscribed) using anonymized subscriber behavior data (`vodafone_music_subset.csv`).

## Dataset Overview

| Metric | Value | Notes |
| --- | --- | --- |
| Records | 17,500 | No exact duplicate rows |
| Features | 459 | 460 columns total (including `target`) |
| Class `0` (negative) | ~92.3% (16,160) | Did not subscribe |
| Class `1` (positive) | ~7.7% (1,340) | Subscribed |

Because of the strong class imbalance, evaluation prioritizes **ROC-AUC**, **PR-AUC**, **F1-score**, and the **precision/recall** trade-off rather than accuracy alone.

## Workflow

1. **Data Understanding** — inspection of types (`452 float64`, `8 int64`), missingness (up to ~94.8% in `service_9_flag_m3` and ~88.8% in `data_type_1_m3`), and anomalies (e.g., negative `days_exp` values).
2. **Data Cleaning** — clipped negative `days_exp` to `0`, median imputation in `df_useful`, and removal of 19 constant + 48 near-constant columns (`17,500 × 393`).
3. **EDA** — class imbalance checks, descriptive stats, histograms, target correlations (notably `lt` and `content_count_m1`–`m3`), and group comparisons.
4. **Preprocessing** — stratified 80/20 split (`14,000` train / `3,500` test), `SimpleImputer(strategy="median")`, and `StandardScaler`.
5. **Modeling & Tuning** — Logistic Regression, XGBoost, and MLPClassifier, plus unsupervised K-Means clustering on `X_train`.
6. **Evaluation** — test-set comparison across Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC.

## Model Comparison (Test Set, 3,500 rows)

| Model | Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| **XGBoost** (tuned) | 0.7980 | 0.2131 | 0.6082 | **0.3156** | **0.7931** | **0.2971** |
| **Logistic Regression** (L1, `C=0.1`, balanced) | 0.7251 | 0.1611 | **0.6157** | 0.2554 | 0.7321 | 0.1901 |
| **MLPClassifier** (tuned, `(64,)`) | 0.9166 | 0.2273 | 0.0373 | 0.0641 | 0.7030 | 0.1753 |

- **Best model:** Tuned **XGBoost** (`max_depth=3`, `learning_rate=0.03`, `n_estimators=500`, `subsample=0.8`, `colsample_bytree=0.8`, `gamma=0.3`, `scale_pos_weight`) gives the strongest ranking and minority-class balance.
- **Unsupervised exploration:** **K-Means** (`k=2`, silhouette ~`0.24`) splits training data into clusters of `3,742` and `10,258` with similar target rates (~`6.8%` vs. ~`8.0%`), useful mainly for segmentation rather than classification.

## How to Run

1. Open `VodafonProject (1).ipynb` in Google Colab.
2. Place `vodafone_music_subset.csv` at `/content/drive/MyDrive/FinalProject/vodafone_music_subset.csv` (or update `path`).
3. Mount Google Drive and run all cells.

## Known Caveats & Next Steps

- **Leakage / consistency:** Cleaning/imputation in Section 2 (`df_useful`) is separate from Section 4 preprocessing on raw `df`; moving imputation, feature filtering, and scaling inside a `Pipeline` after `train_test_split` would make experiments cleaner.
- **Threshold tuning:** Adjusting probability thresholds on XGBoost can tailor precision/recall to campaign costs.
