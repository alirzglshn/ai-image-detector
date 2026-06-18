# Feature Engineering Report

**Generated:** 2026-06-11 14:17:05  
**Elapsed:** 70.9 s

---

## 1  Dataset

| Metric | Value |
|--------|-------|
| Input metadata | `data/processed/processed_metadata.csv` |
| Total images   | 1000 |
| Real images    | 500 |
| AI images      | 500 |
| Images skipped | 0 |

---

## 2  Feature Families

### 2.1  Sharpness  (`sharpness`)

**Extraction:** Variance of the Laplacian response.  
**Rationale:** Real camera lenses introduce optical blur, focus falloff, and depth-of-field; AI generators often produce uniformly sharp or uniformly smooth textures without these physical constraints. The Laplacian variance is a single-number summary of edge strength across the image.

### 2.2  Texture — Local Binary Patterns  (`lbp_0` … `lbp_9`)

**Extraction:** LBP histogram, radius=1, points=8, uniform method, binned to 10 bins.  
**Rationale:** LBP encodes local micro-texture patterns. AI-generated images exhibit subtle texture regularities arising from the generator's learned distribution, which may produce statistically different LBP histograms compared to sensor-captured scenes.

### 2.3  Texture — GLCM  (`glcm_*`)

**Extraction:** Gray-Level Co-occurrence Matrix at distance=1, angle=0°, 64 grey levels. Properties: contrast, dissimilarity, homogeneity, energy, correlation, ASM.  
**Rationale:** GLCM captures second-order spatial relationships between pixel intensities. The way spatial intensity patterns are organised differs between real photographs (governed by scene physics and sensor response) and AI images (governed by learned statistical distributions).

### 2.4  Frequency Domain  (`fft_*`)

**Extraction:** 2-D FFT magnitude spectrum. Total energy, high-frequency ratio (radius > 0.5 × max_radius), low-frequency ratio.  
**Rationale:** Generative models are known to alter the spectral distribution of images. In particular, some generators under-represent high-frequency components (oversmoothing), while others exhibit characteristic spectral peaks. The radial energy decomposition captures these differences in a compact representation.

### 2.5  Wavelets  (`wavelet_*`)

**Extraction:** Single-level Haar DWT (db1). Four subbands: LL, LH, HL, HH. Per subband: mean, std, energy, entropy → 16 features.  
**Rationale:** Wavelets provide multi-scale, multi-orientation frequency analysis. The HH (diagonal detail) subband in particular has been shown in forensic literature to discriminate real from generated images, as generators often have different diagonal high-frequency characteristics.

### 2.6  Noise Residual  (`noise_*`)

**Extraction:** Residual = image − GaussianBlur(image, kernel=5×5). Mean, std, energy of residual.  
**Rationale:** Digital cameras embed sensor noise (photon shot noise, read noise, fixed-pattern noise) into every captured image. Generative models produce images from smooth learned distributions that typically lack this structured noise floor. The noise residual is among the strongest forensic signals in 2026 literature.

### 2.7  Edges  (`edge_density`)

**Extraction:** Canny edge detector (thresholds 50/150). Fraction of pixels classified as edge.  
**Rationale:** AI generators may over- or under-represent edges depending on their architecture and training. Generators with strong smoothing priors produce lower edge density; those with sharpening artefacts produce higher density.

### 2.8  Intensity Statistics  (`intensity_*`)

**Extraction:** Grayscale histogram-based mean, std, skewness, kurtosis, Shannon entropy.  
**Rationale:** Baseline distributional descriptors. AI images sometimes have more uniform intensity histograms (lower entropy, lower kurtosis) compared to photographs of natural scenes. These features provide an interpretable baseline for model analysis.

---

## 3  Extraction Parameters

| Parameter | Value |
|-----------|-------|
| LBP radius | 1 |
| LBP points | 8 |
| LBP bins | 10 |
| GLCM distances | [1] |
| GLCM angles | [0] (0° = horizontal) |
| GLCM levels | 64 |
| Wavelet family | `db1` (Haar) |
| FFT high-freq threshold | 0.5 × max_radius |
| Noise blur kernel | (5, 5) |
| Canny threshold 1 | 50 |
| Canny threshold 2 | 150 |

---

## 4  Validation

| Check | Expected | Actual | Status |
|-------|----------|--------|--------|
| Images processed | 1000 | 1000 | ✅ PASS |
| Skipped / failed images | 0 | 0 | ✅ PASS |
| Missing feature values | 0 | 0 | ✅ PASS |
| Duplicate image_id rows | 0 | 0 | ✅ PASS |
| Feature count | ~45 | 45 | ✅ PASS |

---

## 5  Feature Summary Statistics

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

## 6  Initial Observations

- Sharpness (Laplacian variance): AI mean = 1282.3, Real mean = 1623.5. AI images showed lower variance, consistent with differences in generator smoothing vs. optical blur.
- Noise residual std: Real mean = 9.8553, AI mean = 8.7473. Real images showed higher noise residual std, consistent with camera sensor noise being absent in generated images.
- FFT high-frequency ratio: Real mean = 0.3937, AI mean = 0.3540. Real images contained a higher proportion of high-frequency energy, reflecting natural scene complexity and sensor noise contributions.
- Edge density: Real mean = 0.1250, AI mean = 0.1299. Real images had lower edge density on average.
- GLCM contrast: Real mean = 19.67, AI mean = 14.57. Real images showed higher local contrast, likely reflecting the greater textural variety present in natural photographs.
- Wavelet HH (diagonal) energy: Real mean = 766292.1, AI mean = 498583.7. Real images had higher diagonal detail energy, consistent with the richer high-frequency structure of photographs.

---

## 7  Output Locations

| Artefact | Path |
|----------|------|
| Feature matrix | `data/features/features.csv` |
| Feature summary statistics | `data/features/feature_summary_statistics.csv` |
| Feature class means | `data/features/feature_class_means.csv` |
| Distribution plots | `reports/figures/features/01_feature_distributions.png` |
| Class mean comparison | `reports/figures/features/02_class_mean_comparison.png` |
| Correlation heatmap | `reports/figures/features/03_feature_correlation_heatmap.png` |
| This report | `reports/feature_engineering_report.md` |

---

## 8  Next Step

Feature Selection and Model Development: apply variance thresholding, correlation-based pruning, and mutual information ranking to identify the most discriminative subset of features. Train and evaluate classical ML models (Logistic Regression, Random Forest, XGBoost, LightGBM, SVM) on the resulting feature matrix.
