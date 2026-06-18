# Model Evaluation Report

**Generated:** 2026-06-15 16:33:44

---

## 1  Overview

This report evaluates the three persisted classifiers (Logistic Regression, Random Forest, XGBoost) on the held-out test set (200 samples, 45 features). No model was retrained or tuned as part of this evaluation — all results below are computed directly from the loaded artifacts and the test split.

---

## 2  Validation Checks

### Pre-evaluation

| Check | Status |
|---|---|
| Model files exist | PASS |
| Test files exist | PASS |
| Feature count equals 45 | PASS |
| No missing values | PASS |
| All models loaded | PASS |

### Post-evaluation

| Check | Status |
|---|---|
| Prediction lengths match target length | PASS |
| Probabilities generated successfully | PASS |
| Figures generated successfully | PASS |

---

## 3  Evaluation Metrics

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7850 | 0.7615 | 0.8300 | 0.7943 | 0.8807 |
| Random Forest | 0.8000 | 0.8191 | 0.7700 | 0.7938 | 0.8852 |
| XGBoost | 0.8200 | 0.8265 | 0.8100 | 0.8182 | 0.8920 |

**Best model by F1 (ROC-AUC, accuracy as tie-breakers): XGBoost**

---

## 4  Confusion Matrices

### Logistic Regression

![Logistic Regression confusion matrix](figures/confusion_matrix_logistic.png)

| | Predicted Real | Predicted AI |
|---|---|---|
| Actual Real | 74 | 26 |
| Actual AI | 17 | 83 |

### Random Forest

![Random Forest confusion matrix](figures/confusion_matrix_rf.png)

| | Predicted Real | Predicted AI |
|---|---|---|
| Actual Real | 83 | 17 |
| Actual AI | 23 | 77 |

### XGBoost

![XGBoost confusion matrix](figures/confusion_matrix_xgb.png)

| | Predicted Real | Predicted AI |
|---|---|---|
| Actual Real | 83 | 17 |
| Actual AI | 19 | 81 |

---

## 5  ROC and Precision-Recall Curves

![ROC curves](figures/roc_curve.png)

![Precision-recall curves](figures/pr_curve.png)

---

## 6  Classification Reports

### Logistic Regression

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Real | 0.8132 | 0.7400 | 0.7749 | 100 |
| AI | 0.7615 | 0.8300 | 0.7943 | 100 |
| **Accuracy** | | | 0.7850 | |

### Random Forest

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Real | 0.7830 | 0.8300 | 0.8058 | 100 |
| AI | 0.8191 | 0.7700 | 0.7938 | 100 |
| **Accuracy** | | | 0.8000 | |

### XGBoost

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Real | 0.8137 | 0.8300 | 0.8218 | 100 |
| AI | 0.8265 | 0.8100 | 0.8182 | 100 |
| **Accuracy** | | | 0.8200 | |

---

## 7  Feature Importance

### Random Forest — Top 15 Features

![Random Forest feature importance](figures/rf_feature_importance.png)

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
| 11 | `fft_high_freq_ratio` | 0.0281 |
| 12 | `wavelet_HH_std` | 0.0273 |
| 13 | `lbp_1` | 0.0266 |
| 14 | `lbp_4` | 0.0261 |
| 15 | `lbp_6` | 0.0245 |

### XGBoost — Top 15 Features

![XGBoost feature importance](figures/xgb_feature_importance.png)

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
| 11 | `lbp_3` | 0.0268 |
| 12 | `fft_high_freq_ratio` | 0.0256 |
| 13 | `wavelet_LH_entropy` | 0.0242 |
| 14 | `lbp_6` | 0.0231 |
| 15 | `dissimilarity` | 0.0230 |

---

## 8  Error Analysis (XGBoost)

- False positives (real images predicted as AI): **17**
- False negatives (AI images predicted as real): **19**

Per-sample breakdowns are written to `reports/error_analysis/false_positives/` and `reports/error_analysis/false_negatives/` as CSV files.

### Error Rate by Category

Category-level error statistics could not be computed: the metadata file either does not contain a `category` column or its row count does not align with the test split, so per-image categories cannot be safely mapped to test rows.

---

## 9  Model Comparison Analysis

### Logistic Regression

Logistic Regression reaches an accuracy of 0.7850 and an ROC-AUC of 0.8807 despite being a purely linear model. This indicates that a meaningful share of the separation between real and AI-generated images is captured by linear combinations of the forensic features — particularly the wavelet sub-band statistics and intensity moments, which tend to shift in a roughly monotonic way between the two classes. The model's recall (0.8300) exceeds its precision (0.7615), suggesting it is biased toward predicting the AI class, likely because a linear decision boundary cannot carve out the more complex regions of feature space where real and AI images overlap (e.g. images with unusual texture or noise statistics). Without standardization (handled here via the StandardScaler step), features with larger raw magnitudes such as FFT energy terms would dominate the coefficient estimates and degrade performance further.

### Random Forest

Random Forest achieves an accuracy of 0.8000 and ROC-AUC of 0.8852 by partitioning the feature space with an ensemble of decision trees, each trained on a bootstrap sample with randomized feature subsets. This lets it model nonlinear interactions between feature families — for example, a combination of high wavelet LL standard deviation and low FFT low-frequency ratio can be captured by a small number of splits, whereas a linear model can only weight each feature independently. The bagging procedure reduces variance and tends to push precision and recall closer together (precision 0.8191 vs. recall 0.7700) compared with the linear baseline. Its main limitation is that each tree is grown independently, so the ensemble cannot correct for systematic errors made by earlier trees the way a boosted model can.

### XGBoost

XGBoost reaches the highest scores on this test set (accuracy 0.8200, F1 0.8182, ROC-AUC 0.8920) because gradient boosting builds trees sequentially, with each new tree fitting the residual errors of the previous ensemble. This lets the model focus additional capacity on the harder cases that bagged trees and linear models tend to misclassify — typically images whose forensic signature is ambiguous across several feature families at once (e.g. moderate wavelet entropy combined with intermediate noise residual statistics). The learning-rate and depth settings (0.05, depth 6) favor many small corrective steps over a few large ones, which generally improves generalization relative to a single deep tree. Its balanced precision (0.8265) and recall (0.8100) suggest the boosting process did not overfit toward either class on this split.

---

## 10  Final Assessment

### Strengths

- The dataset is perfectly class-balanced (100 real / 100 AI in the test set), so accuracy and F1 are directly comparable across models without class-weighting concerns.
- All three models exceed a ROC-AUC of 0.88, indicating the handcrafted forensic features carry real discriminative signal.
- Feature importance rankings are interpretable: wavelet sub-band statistics, intensity moments, and LBP texture codes consistently rank highly, which aligns with known forensic differences between natural camera noise and generative-model artifacts.
- Confusion matrices and per-class reports make the precision/recall trade-off for each model explicit and auditable.

### Weaknesses

- The test set is small (200 images), so metric differences of a few percentage points between models may not be statistically significant.
- No cross-validation was performed; all metrics reflect a single train/test split.
- No hyperparameter tuning was performed for any model; results reflect default or manually chosen settings.
- The detector relies solely on handcrafted forensic features and has not been tested against generative models or post-processing techniques outside the training distribution.

### Future Improvements

- Run k-fold cross-validation to obtain confidence intervals on each metric.
- Perform hyperparameter optimization (grid/random search or Bayesian optimization) for Random Forest and XGBoost.
- Apply SHAP to explain individual predictions and validate that feature importance rankings hold at the per-sample level.
- Expand the dataset with more images and a wider variety of generative sources.
- Explore a hybrid approach combining these forensic features with a CNN-based feature extractor.
