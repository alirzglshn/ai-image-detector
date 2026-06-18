# Train/Test Split Report

**Generated:** 2026-06-13 17:06:00

---

## 1  Input Files

| File | Path | Rows |
|------|------|------|
| X | `data\processed\X.csv` | 1000 |
| y | `data\processed\y.csv` | 1000 |

---

## 2  Split Configuration

| Parameter | Value |
|-----------|-------|
| test_size | 0.2 |
| random_state | 42 |
| stratify | y |

---

## 3  Dataset Shapes

| Dataset | Shape |
|---------|-------|
| X | (1000, 45) |
| y | (1000,) |
| X_train | (800, 45) |
| X_test | (200, 45) |
| y_train | (800,) |
| y_test | (200,) |

---

## 4  Label Distribution Before Split

| Class | Count | Percentage |
|-------|-------|------------|
| real | 500 | 50.0% |
| ai | 500 | 50.0% |
| **total** | **1000** | 100.0% |

---

## 5  Label Distribution After Split

### Training

| Class | Count | Percentage |
|-------|-------|------------|
| real | 400 | 50.0% |
| ai | 400 | 50.0% |
| **total** | **800** | 100.0% |

### Testing

| Class | Count | Percentage |
|-------|-------|------------|
| real | 100 | 50.0% |
| ai | 100 | 50.0% |
| **total** | **200** | 100.0% |

---

## 6  Validation Results

| Check | Status |
|-------|--------|
| Row count preservation | ✅ PASS |
| Target count preservation | ✅ PASS |
| Feature count preservation | ✅ PASS |
| No missing values | ✅ PASS |
| Stratification preserved | ✅ PASS |
| Output files generated | ✅ PASS |

---

## 7  Output Files

| File | Path |
|------|------|
| X_train.csv | `data\splits\X_train.csv` |
| X_test.csv | `data\splits\X_test.csv` |
| y_train.csv | `data\splits\y_train.csv` |
| y_test.csv | `data\splits\y_test.csv` |

---

## 8  Readiness Assessment

All validation checks passed. The training and testing datasets preserve the original feature set, contain no missing values, and maintain the original class balance through stratified sampling. These datasets are ready for baseline model development and evaluation.
