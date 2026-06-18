# Model Training Report

**Generated:** 2026-06-13 17:40:28

---

## 1  Dataset Summary

| Input File | Path | Shape |
|---|---|---|
| X_train | `data\splits\X_train.csv` | (800, 45) |
| X_test | `data\splits\X_test.csv` | (200, 45) |
| y_train | `data\splits\y_train.csv` | (800,) |
| y_test | `data\splits\y_test.csv` | (200,) |

Feature count: 45

---

## 2  Models Trained

1. Logistic Regression (scaled linear baseline)
2. Random Forest (bagged ensemble of decision trees)
3. XGBoost (gradient-boosted decision trees)

---

## 3  Hyperparameters

### Logistic Regression

| Parameter | Value |
|---|---|
| scaler | StandardScaler |
| model | LogisticRegression (default parameters) |

### Random Forest

| Parameter | Value |
|---|---|
| n_estimators | 300 |
| random_state | 42 |
| n_jobs | -1 |

### XGBoost

| Parameter | Value |
|---|---|
| n_estimators | 300 |
| max_depth | 6 |
| learning_rate | 0.05 |
| random_state | 42 |

---

## 4  Evaluation Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7850 | 0.7615 | 0.8300 | 0.7943 | 0.8807 |
| Random Forest | 0.8000 | 0.8191 | 0.7700 | 0.7938 | 0.8852 |
| XGBoost | 0.8200 | 0.8265 | 0.8100 | 0.8182 | 0.8920 |

---

## 5  Confusion Matrices

### Logistic Regression

| | Predicted Real | Predicted AI |
|---|---|---|
| Actual Real | 74 | 26 |
| Actual AI | 17 | 83 |

### Random Forest

| | Predicted Real | Predicted AI |
|---|---|---|
| Actual Real | 83 | 17 |
| Actual AI | 23 | 77 |

### XGBoost

| | Predicted Real | Predicted AI |
|---|---|---|
| Actual Real | 83 | 17 |
| Actual AI | 19 | 81 |

---

## 6  Feature Importance

### Random Forest — Top 10 Features

| Rank | Feature | Importance |
|---|---|---|
| 1 | `wavelet_LL_std` | 0.0489 |
| 2 | `intensity_std` | 0.0485 |
| 3 | `lbp_3` | 0.0358 |
| 4 | `wavelet_LH_mean` | 0.0357 |
| 5 | `intensity_kurtosis` | 0.0325 |
| 6 | `wavelet_LH_entropy` | 0.0318 |
| 7 | `fft_low_freq_ratio` | 0.0310 |
| 8 | `wavelet_LL_entropy` | 0.0291 |
| 9 | `wavelet_HH_energy` | 0.0282 |
| 10 | `intensity_skewness` | 0.0281 |

### XGBoost — Top 10 Features

| Rank | Feature | Importance |
|---|---|---|
| 1 | `wavelet_LL_std` | 0.0783 |
| 2 | `intensity_kurtosis` | 0.0603 |
| 3 | `fft_low_freq_ratio` | 0.0407 |
| 4 | `noise_std` | 0.0357 |
| 5 | `wavelet_LH_mean` | 0.0348 |
| 6 | `wavelet_HH_std` | 0.0322 |
| 7 | `lbp_0` | 0.0317 |
| 8 | `lbp_8` | 0.0293 |
| 9 | `lbp_1` | 0.0292 |
| 10 | `lbp_5` | 0.0289 |

---

## 7  Best Model

**Selection strategy:** models are ranked by test-set F1 score first (the most balanced measure of precision and recall on this evenly split dataset), with ROC-AUC and then accuracy used as tie-breakers.

**Selected model:** XGBoost

| Metric | Value |
|---|---|
| accuracy | 0.8200 |
| precision | 0.8265 |
| recall | 0.8100 |
| f1 | 0.8182 |
| roc_auc | 0.8920 |

---

## 8  Output Files

| File | Path |
|---|---|
| logistic_regression.joblib | `models\logistic_regression.joblib` |
| random_forest.joblib | `models\random_forest.joblib` |
| xgboost.joblib | `models\xgboost.joblib` |
| model_training_report.md | `reports\model_training_report.md` |

---

## Validation Results

| Check | Status |
|---|---|
| Training data loaded | PASS |
| Testing data loaded | PASS |
| Expected feature count (45) | PASS |
| No missing values | PASS |
| Models saved successfully | PASS |
| Metrics generated successfully | PASS |
| Feature importance extraction successful | PASS |

---

## 9  Readiness Assessment

All validation checks passed. Baseline models have been trained, evaluated on identical held-out data, and persisted successfully. The project is ready for hyperparameter tuning on the strongest candidate model, or for final model selection if performance is already satisfactory.
