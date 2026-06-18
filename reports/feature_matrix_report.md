# Feature Matrix Report

**Generated:** 2026-06-11 15:13:20

---

## 1  Input Sources

| File | Path | Rows |
|------|------|------|
| Metadata | `data\interim\metadata.csv` | 1000 |
| Features | `data\features\features.csv` | 1000 |

---

## 2  Feature Groups

The table below lists the forensic feature groups present in this dataset and the number of features each contributes.

| Group | Features | Count |
|-------|----------|-------|
| Sharpness | `sharpness` | 1 |
| Texture — LBP | `lbp_0`, `lbp_1`, `lbp_2`, `lbp_3`, `lbp_4`, `lbp_5`, `lbp_6`, `lbp_7`, `lbp_8`, `lbp_9` | 10 |
| Texture — GLCM | `contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `ASM` | 6 |
| Frequency (FFT) | `fft_total_energy`, `fft_high_freq_ratio`, `fft_low_freq_ratio` | 3 |
| Wavelets | `wavelet_LL_mean`, `wavelet_LL_std`, `wavelet_LL_energy`, `wavelet_LL_entropy`, `wavelet_LH_mean`, `wavelet_LH_std`, `wavelet_LH_energy`, `wavelet_LH_entropy`, `wavelet_HL_mean`, `wavelet_HL_std`, `wavelet_HL_energy`, `wavelet_HL_entropy`, `wavelet_HH_mean`, `wavelet_HH_std`, `wavelet_HH_energy`, `wavelet_HH_entropy` | 16 |
| Noise Residual | `noise_mean`, `noise_std`, `noise_energy` | 3 |
| Edge | `edge_density` | 1 |
| Intensity Statistics | `intensity_mean`, `intensity_std`, `intensity_skewness`, `intensity_kurtosis`, `intensity_entropy` | 5 |

**Total features: 45**

---

## 3  Dataset Summary

| Property | Value |
|----------|-------|
| Total samples | 1000 |
| Total features | 45 |
| Feature matrix shape | `1000 × 45` |
| Target vector shape  | `1000 × 1` |
| X.csv shape | `1000 × 45` |
| y.csv shape | `1000 × 1` |

---

## 4  Label Distribution

| Class | Label | Count | Percentage |
|-------|-------|-------|------------|
| real | 0 | 500 | 50.0% |
| ai   | 1 | 500   | 50.0%  |
| **total** | — | **1000** | 100.0% |

---

## 5  Data Quality

| Check | Expected | Actual | Status |
|-------|----------|--------|--------|
| X and y row counts match | True | True | ✅ PASS |
| Duplicate image_id values | 0 | 0 | ✅ PASS |
| Missing label values | 0 | 0 | ✅ PASS |
| Missing feature values | 0 | 0 | ✅ PASS |
| Unmatched feature rows | 0 | 0 | ✅ PASS |

---

## 6  Feature Summary Statistics

Per-feature descriptive statistics across all 1 000 samples.

| Feature | Mean | Std | Min | Max |
|---------|------|-----|-----|-----|
| `sharpness` | 1452.8866 | 1859.5850 | 4.2923 | 21701.5347 |
| `lbp_0` | 0.0457 | 0.0231 | 0.0023 | 0.1308 |
| `lbp_1` | 0.0671 | 0.0241 | 0.0057 | 0.1424 |
| `lbp_2` | 0.0343 | 0.0164 | 0.0001 | 0.0736 |
| `lbp_3` | 0.0905 | 0.0229 | 0.0054 | 0.1704 |
| `lbp_4` | 0.1647 | 0.0798 | 0.0017 | 0.5122 |
| `lbp_5` | 0.1543 | 0.0556 | 0.0065 | 0.4259 |
| `lbp_6` | 0.0567 | 0.0168 | 0.0022 | 0.0905 |
| `lbp_7` | 0.0837 | 0.0191 | 0.0050 | 0.1491 |
| `lbp_8` | 0.1871 | 0.1409 | 0.0312 | 0.9449 |
| `lbp_9` | 0.1158 | 0.0421 | 0.0104 | 0.2266 |
| `contrast` | 17.1233 | 21.4679 | 0.1463 | 244.0782 |
| `dissimilarity` | 1.7878 | 1.2311 | 0.1084 | 9.3931 |
| `homogeneity` | 0.6292 | 0.1515 | 0.1824 | 0.9637 |
| `energy` | 0.1571 | 0.1284 | 0.0280 | 0.9436 |
| `correlation` | 0.9493 | 0.0506 | 0.5415 | 0.9998 |
| `ASM` | 0.0411 | 0.0942 | 0.0008 | 0.8903 |
| `fft_total_energy` | 156602947.8625 | 65172009.4911 | 26985715.6610 | 416374080.5978 |
| `fft_high_freq_ratio` | 0.3739 | 0.0847 | 0.0444 | 0.7244 |
| `fft_low_freq_ratio` | 0.6261 | 0.0847 | 0.2756 | 0.9556 |
| `wavelet_LL_mean` | 263.2898 | 81.1654 | 9.1067 | 487.8470 |
| `wavelet_LL_std` | 98.9015 | 29.4901 | 13.8234 | 194.3894 |
| `wavelet_LL_energy` | 1085721240.9388 | 554550832.1104 | 21143957.2500 | 3011862811.7500 |
| `wavelet_LL_entropy` | 3.6013 | 0.5394 | 0.4342 | 4.1248 |
| `wavelet_LH_mean` | 0.1232 | 0.3068 | -1.4566 | 1.7486 |
| `wavelet_LH_std` | 13.7005 | 7.2989 | 1.6668 | 55.7873 |
| `wavelet_LH_energy` | 3023515.5218 | 3766387.8834 | 34857.2500 | 39048231.2500 |
| `wavelet_LH_entropy` | 2.0704 | 0.6042 | 0.1671 | 3.6282 |
| `wavelet_HL_mean` | 0.0035 | 0.2206 | -1.3170 | 1.8299 |
| `wavelet_HL_std` | 12.9427 | 7.3139 | 0.8305 | 53.3500 |
| `wavelet_HL_energy` | 2772228.3438 | 3570782.4013 | 8653.5000 | 35703546.2500 |
| `wavelet_HL_entropy` | 1.9869 | 0.5783 | 0.2676 | 3.3669 |
| `wavelet_HH_mean` | 0.0003 | 0.0238 | -0.1399 | 0.2248 |
| `wavelet_HH_std` | 6.0331 | 3.7461 | 0.3897 | 32.5122 |
| `wavelet_HH_energy` | 632437.9148 | 910369.1986 | 1905.2500 | 13259584.2500 |
| `wavelet_HH_entropy` | 1.8920 | 0.5710 | 0.2670 | 3.2358 |
| `noise_mean` | -0.0004 | 0.0138 | -0.1610 | 0.1229 |
| `noise_std` | 9.3013 | 5.2587 | 0.5939 | 36.9955 |
| `noise_energy` | 5727134.0987 | 7024452.4066 | 17697.9621 | 68674307.5014 |
| `edge_density` | 0.1274 | 0.0726 | 0.0000 | 0.3603 |
| `intensity_mean` | 131.6449 | 40.5827 | 4.5534 | 243.9235 |
| `intensity_std` | 50.6573 | 14.9916 | 7.3885 | 97.4951 |
| `intensity_skewness` | -0.1929 | 1.1690 | -11.2780 | 4.7634 |
| `intensity_kurtosis` | 0.9111 | 9.6722 | -1.8974 | 174.9792 |
| `intensity_entropy` | 4.7718 | 0.6805 | 0.5076 | 5.5125 |

---

## 7  Output Files

| File | Path | Description |
|------|------|-------------|
| feature_matrix.csv | `data\processed\feature_matrix.csv` | Full dataset: image_id + features + label |
| X.csv | `data\processed\X.csv` | Feature columns only — no identifiers, no target |
| y.csv | `data\processed\y.csv` | Target column only (0 = real, 1 = ai) |
| This report | `reports\feature_matrix_report.md` | Auto-generated dataset summary |

---

## 8  Readiness Assessment

The feature matrix contains 1000 samples and 45 features with a balanced class distribution (50% real, 50% AI). There are no missing values, no duplicate records, and no label leakage in X. The dataset can be passed directly to a train/test split followed by model training. Feature scaling, if required by the chosen model, should be applied inside the training pipeline after the split — not here.
