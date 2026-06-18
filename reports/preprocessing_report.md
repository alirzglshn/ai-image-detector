# Preprocessing Report

**Generated:** 2026-06-10 14:44:51  
**Elapsed:** 100.1 s

---

## 1  Input Dataset

| Metric | Value |
|--------|-------|
| Total images in metadata | 1000 |
| Real images | 500 |
| AI images | 500 |
| Source metadata | `data/interim/metadata.csv` |

---

## 2  Processing Pipeline

Each image passed through the following steps **in order**:

| Step | Operation | Detail |
|------|-----------|--------|
| 1 | Read metadata | `data/interim/metadata.csv` is the sole source of truth |
| 2 | Load image | `PIL.Image.open()` |
| 3 | Force RGB | `image.convert("RGB")` — guarantees 3 channels |
| 4 | Centre-crop square | Crop `min(W,H) × min(W,H)` from image centre |
| 5 | Resize | `(224, 224)` with `Image.LANCZOS` resampling |
| 6 | Scale pixels | `np.float32 / 255.0` → range `[0, 1]` |
| 7 | Save as PNG | Lossless; filename preserved; uint8 on disk |

> **Note on pixel storage:**  Images are saved as uint8 PNG (lossless).  The float32 `[0, 1]` representation is recovered at load time by dividing by 255 in the dataloader — the standard practice for PyTorch / TensorFlow pipelines.  ImageNet mean/std normalisation is **not** applied here; that is model-specific and belongs to Phase 7/8.

---

## 3  Validation Results

| Check | Expected | Actual | Status |
|-------|----------|--------|--------|
| Processed images | 1000 | 1000 | ✅ PASS |
| Failed images | 0 | 0 | ✅ PASS |
| Images at 224×224 | 1000 | 1000 | ✅ PASS |
| RGB images (3 ch) | 1000 | 1000 | ✅ PASS |
| Pixels in [0, 1] | 1000 | 1000 | ✅ PASS |
| Metadata rows | 1000 | 1000 | ✅ PASS |

---

## 4  Leakage Mitigation

The EDA identified three interrelated leakage sources.  Each has been explicitly addressed:

| Leakage Source | EDA Finding | Mitigation Applied |
|----------------|-------------|--------------------|
| **Resolution** | Real: ~4.5–5.5 MP; AI: < 1 MP | All images resized to 224×224 — megapixel count is identical for every sample |
| **Width / Height** | Real: ~1920 px wide; AI: 512–1024 px | Centre-crop + resize removes absolute pixel dimensions |
| **Aspect ratio** | Real: predominantly rectangular; AI: predominantly square | Centre-crop extracts a square from every image regardless of original shape; no padding used |

> Padding / letterboxing was explicitly **avoided** because black borders encode the original aspect ratio and would reintroduce the leakage.

---

## 5  Output Locations

| Artefact | Path |
|----------|------|
| Processed real images | `data/processed/real/` |
| Processed AI images | `data/processed/ai/` |
| Processed metadata | `data/processed/processed_metadata.csv` |
| This report | `reports/preprocessing_report.md` |

---

## 6  Next Step

Phase 7 — Feature Engineering: extract forensic signals (texture, edge, frequency-domain, sharpness, noise) from the standardised 224×224 images.
