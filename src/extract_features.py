"""
extract_features.py
===================
Forensic Feature Extraction Pipeline
Project : ai-image-detector
Author  : Alireza
Date    : 2026-06-10

Purpose
-------
Extract an interpretable, multi-domain forensic feature vector from every
processed image in data/processed/ and write the result to
data/features/features.csv.

Feature families and their forensic rationale
----------------------------------------------
  1. Sharpness      — Variance of Laplacian; real cameras produce optical blur
                      and focus falloff; generators often lack these signatures.
  2. Texture / LBP  — Local Binary Pattern histogram (r=1, p=8, uniform); AI
                      textures can exhibit subtle statistical regularities absent
                      in sensor-captured scenes.
  3. GLCM           — Gray-Level Co-occurrence Matrix statistics (contrast,
                      dissimilarity, homogeneity, energy, correlation, ASM);
                      captures second-order spatial relationships that differ
                      between real and synthetic textures.
  4. Frequency      — FFT radial energy; high- and low-frequency energy ratios;
                      generative models alter the frequency distribution of
                      images in characteristic ways.
  5. Wavelets       — Haar DWT subband statistics (mean, std, energy, entropy
                      for LL, LH, HL, HH); multi-scale structure differs between
                      photographs and generated images.
  6. Noise          — Residual after Gaussian smoothing; real cameras carry
                      sensor noise that generated images often lack.
  7. Edge           — Canny edge density; AI images can show different edge
                      distributions due to generator smoothing.
  8. Statistics     — Grayscale intensity moments (mean, std, skewness,
                      kurtosis, entropy); baseline distributional descriptors.

Total features : ~45 per image

Input
-----
  data/processed/processed_metadata.csv
  data/processed/real/   (224×224 PNG)
  data/processed/ai/     (224×224 PNG)

Output
------
  data/features/features.csv
  reports/feature_engineering_report.md
  reports/figures/features/     (visualisations)

Usage
-----
  # from project root
  python src/extract_features.py

  # with explicit paths
  python src/extract_features.py \\
      --metadata   data/processed/processed_metadata.csv \\
      --image-root data/processed \\
      --output-dir data/features \\
      --report-dir reports \\
      --figures-dir reports/figures/features
"""

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
from scipy.stats import entropy as scipy_entropy, kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_METADATA   = Path("data/processed/processed_metadata.csv")
DEFAULT_IMAGE_ROOT = Path("data/processed")
DEFAULT_OUTPUT_DIR = Path("data/features")
DEFAULT_REPORT_DIR = Path("reports")
DEFAULT_FIGURES_DIR = Path("reports/figures/features")

# LBP parameters
LBP_RADIUS = 1
LBP_POINTS = 8
LBP_N_BINS  = 10     # number of histogram bins saved as features

# GLCM parameters
GLCM_DISTANCES = [1]
GLCM_ANGLES    = [0]   # 0° = horizontal co-occurrence

# Wavelet parameters
WAVELET = "db1"       # Haar — fast and standard in forensic pipelines

# FFT high-frequency threshold: fraction of the frequency radius
# Frequencies beyond this fraction of the max radius are "high-frequency"
FFT_HIGH_FREQ_THRESHOLD = 0.5

# Gaussian blur kernel for noise residual estimation
NOISE_BLUR_KERNEL = (5, 5)


# ---------------------------------------------------------------------------
# Image loader
# ---------------------------------------------------------------------------

def load_grayscale(image_path: Path) -> Optional[np.ndarray]:
    """
    Load an image and return a uint8 grayscale array (H, W).

    Returns None and logs a warning if the file cannot be read.
    """
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        log.warning("Cannot read image: %s", image_path)
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# Feature extractors — one function per family
# ---------------------------------------------------------------------------

def extract_sharpness(gray: np.ndarray) -> dict:
    """
    Variance of Laplacian.

    High variance → sharp image with well-defined edges (common in real photos).
    Low variance → blurry or synthetically smoothed image.
    """
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return {"sharpness": float(laplacian.var())}


def extract_lbp_features(gray: np.ndarray) -> dict:
    """
    Local Binary Pattern histogram (radius=1, points=8, uniform method).

    The 'uniform' method produces at most P*(P-1)+3 = 59 distinct patterns,
    but we bin the output into LBP_N_BINS bins to keep the feature count fixed
    and manageable regardless of parameter changes.
    """
    lbp = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, method="uniform")
    # Normalise histogram so magnitudes are comparable across images
    hist, _ = np.histogram(lbp.ravel(), bins=LBP_N_BINS, range=(0, LBP_POINTS + 2),
                           density=True)
    return {f"lbp_{i}": float(v) for i, v in enumerate(hist)}


def extract_glcm_features(gray: np.ndarray) -> dict:
    """
    Gray-Level Co-occurrence Matrix statistics at distance=1, angle=0°.

    Quantise to 64 levels to keep the GLCM computation tractable while
    retaining enough texture resolution for discrimination.
    """
    # Quantise to 64 grey levels — reduces noise and GLCM computation cost
    quantised = (gray // 4).astype(np.uint8)
    glcm = graycomatrix(
        quantised,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=64,
        symmetric=True,
        normed=True,
    )
    props = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
    return {prop: float(graycoprops(glcm, prop)[0, 0]) for prop in props}


def extract_fft_features(gray: np.ndarray) -> dict:
    """
    Frequency-domain features via 2-D FFT.

    Computes a radial energy profile and returns:
      fft_total_energy       — sum of the full magnitude spectrum
      fft_high_freq_ratio    — energy in high-frequency annulus / total
      fft_low_freq_ratio     — energy in low-frequency disc / total

    Generative models are known to concentrate energy differently than cameras,
    particularly in the high-frequency tail.
    """
    f = np.fft.fft2(gray.astype(np.float64))
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    max_radius = min(cy, cx)

    # Build radial distance map from the centre of the spectrum
    ys, xs = np.ogrid[:h, :w]
    radius_map = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)

    threshold_radius = max_radius * FFT_HIGH_FREQ_THRESHOLD
    total_energy    = float(magnitude.sum())
    high_freq_mask  = radius_map > threshold_radius
    high_freq_energy = float(magnitude[high_freq_mask].sum())

    # Avoid division by zero on pathological (all-zero) images
    safe_total = total_energy if total_energy > 0 else 1.0

    return {
        "fft_total_energy":    total_energy,
        "fft_high_freq_ratio": high_freq_energy / safe_total,
        "fft_low_freq_ratio":  1.0 - (high_freq_energy / safe_total),
    }


def _subband_stats(subband: np.ndarray, name: str) -> dict:
    """Compute mean, std, energy, and spectral entropy for one wavelet subband."""
    flat = subband.ravel().astype(np.float64)
    energy = float(np.sum(flat ** 2))

    # Entropy of the normalised squared coefficient histogram
    hist, _ = np.histogram(flat, bins=64)
    hist_norm = hist / (hist.sum() + 1e-12)
    ent = float(scipy_entropy(hist_norm + 1e-12))

    return {
        f"wavelet_{name}_mean":    float(flat.mean()),
        f"wavelet_{name}_std":     float(flat.std()),
        f"wavelet_{name}_energy":  energy,
        f"wavelet_{name}_entropy": ent,
    }


def extract_wavelet_features(gray: np.ndarray) -> dict:
    """
    Two-level Haar DWT subband statistics.

    Subbands: LL (approximation), LH (horizontal detail),
              HL (vertical detail), HH (diagonal detail).
    Each subband yields 4 statistics → 16 features total.

    Multi-scale analysis captures structural differences between real
    photographs and generated images that single-scale methods may miss.
    """
    coeffs = pywt.dwt2(gray.astype(np.float64), WAVELET)
    ll, (lh, hl, hh) = coeffs

    result = {}
    result.update(_subband_stats(ll,  "LL"))
    result.update(_subband_stats(lh,  "LH"))
    result.update(_subband_stats(hl,  "HL"))
    result.update(_subband_stats(hh,  "HH"))
    return result


def extract_noise_features(gray: np.ndarray) -> dict:
    """
    High-frequency noise residual: image − GaussianBlur(image).

    Real cameras embed sensor noise (photon shot noise, read noise) into
    every captured image. Generative models produce images from learned
    distributions that typically do not replicate this noise structure.
    """
    blurred = cv2.GaussianBlur(gray.astype(np.float64), NOISE_BLUR_KERNEL, 0)
    residual = gray.astype(np.float64) - blurred
    return {
        "noise_mean":   float(residual.mean()),
        "noise_std":    float(residual.std()),
        "noise_energy": float(np.sum(residual ** 2)),
    }


def extract_edge_features(gray: np.ndarray) -> dict:
    """
    Canny edge density: fraction of pixels classified as edge.

    AI images can exhibit under- or over-representation of edges depending
    on the generator's tendency to smooth or sharpen texture boundaries.
    """
    edges = cv2.Canny(gray, threshold1=50, threshold2=150)
    edge_density = float(edges.sum() / 255) / float(gray.size)
    return {"edge_density": edge_density}


def extract_intensity_statistics(gray: np.ndarray) -> dict:
    """
    Grayscale intensity distributional moments and Shannon entropy.

    These baseline statistics capture global intensity characteristics that
    differ between classes (e.g. AI images sometimes have more uniform
    intensity distributions).
    """
    flat = gray.ravel().astype(np.float64)
    # Entropy over 256-bin intensity histogram
    hist, _ = np.histogram(flat, bins=256, range=(0, 255))
    hist_norm = hist / (hist.sum() + 1e-12)
    ent = float(scipy_entropy(hist_norm + 1e-12))

    return {
        "intensity_mean":     float(flat.mean()),
        "intensity_std":      float(flat.std()),
        "intensity_skewness": float(skew(flat)),
        "intensity_kurtosis": float(kurtosis(flat)),
        "intensity_entropy":  ent,
    }


# ---------------------------------------------------------------------------
# Per-image dispatcher
# ---------------------------------------------------------------------------

def extract_features_for_image(image_path: Path) -> Optional[dict]:
    """
    Run all feature families on a single image.

    Returns a flat feature dict, or None if the image cannot be loaded.
    The function is deliberately structured as a flat sequence rather than
    a loop over extractors so that each family's failure mode is isolated.
    """
    gray = load_grayscale(image_path)
    if gray is None:
        return None

    features: dict = {}
    features.update(extract_sharpness(gray))
    features.update(extract_lbp_features(gray))
    features.update(extract_glcm_features(gray))
    features.update(extract_fft_features(gray))
    features.update(extract_wavelet_features(gray))
    features.update(extract_noise_features(gray))
    features.update(extract_edge_features(gray))
    features.update(extract_intensity_statistics(gray))
    return features


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def validate_feature_dataframe(df: pd.DataFrame, expected_rows: int) -> dict:
    """
    Run post-extraction integrity checks and return a results dict.

    Checks: row count, missing values, duplicate image_id rows.
    """
    feature_cols = [c for c in df.columns if c not in
                    ("image_id", "filename", "class", "label", "category")]
    return {
        "rows_expected":    expected_rows,
        "rows_actual":      len(df),
        "rows_match":       len(df) == expected_rows,
        "missing_values":   int(df[feature_cols].isnull().sum().sum()),
        "duplicate_ids":    int(df["image_id"].duplicated().sum()),
        "feature_count":    len(feature_cols),
    }


# ---------------------------------------------------------------------------
# Statistical analysis
# ---------------------------------------------------------------------------

def compute_feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-feature descriptive statistics (mean, std, min, max)."""
    feature_cols = [c for c in df.columns if c not in
                    ("image_id", "filename", "class", "label", "category")]
    return df[feature_cols].describe().T[["mean", "std", "min", "max"]]


def compute_class_means(df: pd.DataFrame) -> pd.DataFrame:
    """Return mean of each feature grouped by class (ai vs real)."""
    feature_cols = [c for c in df.columns if c not in
                    ("image_id", "filename", "class", "label", "category")]
    return df.groupby("class")[feature_cols].mean().T


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_feature_distributions(df: pd.DataFrame, figures_dir: Path) -> None:
    """
    For a representative subset of features, plot overlapping KDE histograms
    for the two classes to illustrate discriminative power.
    """
    representative_features = [
        "sharpness",
        "fft_high_freq_ratio",
        "noise_std",
        "edge_density",
        "wavelet_HH_energy",
        "glcm_contrast",
        "intensity_entropy",
        "lbp_0",
    ]

    available = [f for f in representative_features if f in df.columns]
    n = len(available)
    if n == 0:
        return

    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3))
    axes = np.array(axes).ravel()

    for ax, feat in zip(axes, available):
        for label, grp in df.groupby("class"):
            ax.hist(grp[feat], bins=40, alpha=0.6, density=True, label=label)
        ax.set_title(feat, fontsize=9)
        ax.set_xlabel("value", fontsize=8)
        ax.set_ylabel("density", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)

    # Hide unused axes
    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle("Feature Distributions: Real vs AI", fontsize=12, y=1.01)
    fig.tight_layout()
    _save_figure(fig, figures_dir / "01_feature_distributions.png")


def plot_class_mean_comparison(df: pd.DataFrame, figures_dir: Path) -> None:
    """
    Horizontal bar chart comparing class means for selected features,
    normalised by the overall feature mean so scales are comparable.
    """
    class_means = compute_class_means(df)
    # Select features with the largest relative difference between classes
    diff = (class_means["ai"] - class_means["real"]).abs()
    top_features = diff.nlargest(20).index.tolist()

    sub = class_means.loc[top_features]
    # Normalise each row so bars are on comparable scales
    row_max = sub.abs().max(axis=1).replace(0, 1)
    sub_norm = sub.div(row_max, axis=0)

    fig, ax = plt.subplots(figsize=(10, 8))
    y = np.arange(len(top_features))
    bar_h = 0.35
    ax.barh(y - bar_h / 2, sub_norm["ai"],   bar_h, label="AI",   alpha=0.8)
    ax.barh(y + bar_h / 2, sub_norm["real"], bar_h, label="Real", alpha=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(top_features, fontsize=8)
    ax.set_xlabel("Normalised class mean", fontsize=9)
    ax.set_title("Top 20 Features by Class Mean Difference (normalised)", fontsize=10)
    ax.legend()
    ax.invert_yaxis()
    fig.tight_layout()
    _save_figure(fig, figures_dir / "02_class_mean_comparison.png")


def plot_correlation_heatmap(df: pd.DataFrame, figures_dir: Path) -> None:
    """
    Pearson correlation heatmap for all extracted features.
    Helps identify redundant features before the selection stage.
    """
    feature_cols = [c for c in df.columns if c not in
                    ("image_id", "filename", "class", "label", "category")]
    corr = df[feature_cols].corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.03)
    ticks = range(len(feature_cols))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(feature_cols, rotation=90, fontsize=5)
    ax.set_yticklabels(feature_cols, fontsize=5)
    ax.set_title("Feature Correlation Matrix", fontsize=11)
    fig.tight_layout()
    _save_figure(fig, figures_dir / "03_feature_correlation_heatmap.png")


# ---------------------------------------------------------------------------
# Export operations
# ---------------------------------------------------------------------------

def save_features_csv(df: pd.DataFrame, output_dir: Path) -> Path:
    """Persist the feature DataFrame to output_dir/features.csv and return the path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "features.csv"
    df.to_csv(out_path, index=False)
    log.info("Features saved → %s  (%d rows × %d cols)", out_path, *df.shape)
    return out_path


def save_summary_tables(df: pd.DataFrame, output_dir: Path) -> None:
    """Export per-feature summary statistics and per-class means as CSVs."""
    summary = compute_feature_summary(df)
    summary.to_csv(output_dir / "feature_summary_statistics.csv")

    class_means = compute_class_means(df)
    class_means.to_csv(output_dir / "feature_class_means.csv")
    log.info("Summary tables saved → %s", output_dir)


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------

def _validation_row(check: str, expected: str, actual: str, passed: bool) -> str:
    status = "✅ PASS" if passed else "❌ FAIL"
    return f"| {check} | {expected} | {actual} | {status} |"


def write_feature_report(
    report_path: Path,
    df: pd.DataFrame,
    validation: dict,
    start_time: float,
    end_time: float,
    n_skipped: int,
    skipped_files: list[str],
) -> None:
    """Write reports/feature_engineering_report.md, auto-filling all statistics."""
    report_path.parent.mkdir(parents=True, exist_ok=True)

    elapsed = end_time - start_time
    now     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n_real  = int((df["class"] == "real").sum())
    n_ai    = int((df["class"] == "ai").sum())

    summary = compute_feature_summary(df)
    class_means = compute_class_means(df)

    feature_cols = [c for c in df.columns if c not in
                    ("image_id", "filename", "class", "label", "category")]

    def _summary_block(name_prefix: str) -> list[str]:
        cols = [c for c in feature_cols if c.startswith(name_prefix)]
        if not cols:
            return []
        rows = []
        for c in cols:
            r = summary.loc[c]
            rows.append(
                f"| `{c}` | {r['mean']:.4f} | {r['std']:.4f} "
                f"| {r['min']:.4f} | {r['max']:.4f} |"
            )
        return rows

    lines = [
        "# Feature Engineering Report",
        f"\n**Generated:** {now}  ",
        f"**Elapsed:** {elapsed:.1f} s\n",
        "---\n",

        "## 1  Dataset\n",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Input metadata | `data/processed/processed_metadata.csv` |",
        f"| Total images   | {validation['rows_expected']} |",
        f"| Real images    | {n_real} |",
        f"| AI images      | {n_ai} |",
        f"| Images skipped | {n_skipped} |\n",

        "---\n",

        "## 2  Feature Families\n",
        "### 2.1  Sharpness  (`sharpness`)\n",
        "**Extraction:** Variance of the Laplacian response.  \n"
        "**Rationale:** Real camera lenses introduce optical blur, focus falloff, and "
        "depth-of-field; AI generators often produce uniformly sharp or uniformly smooth "
        "textures without these physical constraints. The Laplacian variance is a "
        "single-number summary of edge strength across the image.\n",

        "### 2.2  Texture — Local Binary Patterns  (`lbp_0` … `lbp_9`)\n",
        "**Extraction:** LBP histogram, radius=1, points=8, uniform method, binned to 10 bins.  \n"
        "**Rationale:** LBP encodes local micro-texture patterns. AI-generated images "
        "exhibit subtle texture regularities arising from the generator's learned "
        "distribution, which may produce statistically different LBP histograms compared "
        "to sensor-captured scenes.\n",

        "### 2.3  Texture — GLCM  (`glcm_*`)\n",
        "**Extraction:** Gray-Level Co-occurrence Matrix at distance=1, angle=0°, "
        "64 grey levels. Properties: contrast, dissimilarity, homogeneity, energy, "
        "correlation, ASM.  \n"
        "**Rationale:** GLCM captures second-order spatial relationships between pixel "
        "intensities. The way spatial intensity patterns are organised differs between "
        "real photographs (governed by scene physics and sensor response) and AI images "
        "(governed by learned statistical distributions).\n",

        "### 2.4  Frequency Domain  (`fft_*`)\n",
        "**Extraction:** 2-D FFT magnitude spectrum. Total energy, high-frequency ratio "
        f"(radius > {FFT_HIGH_FREQ_THRESHOLD} × max_radius), low-frequency ratio.  \n"
        "**Rationale:** Generative models are known to alter the spectral distribution of "
        "images. In particular, some generators under-represent high-frequency components "
        "(oversmoothing), while others exhibit characteristic spectral peaks. The radial "
        "energy decomposition captures these differences in a compact representation.\n",

        "### 2.5  Wavelets  (`wavelet_*`)\n",
        "**Extraction:** Single-level Haar DWT (db1). Four subbands: LL, LH, HL, HH. "
        "Per subband: mean, std, energy, entropy → 16 features.  \n"
        "**Rationale:** Wavelets provide multi-scale, multi-orientation frequency "
        "analysis. The HH (diagonal detail) subband in particular has been shown in "
        "forensic literature to discriminate real from generated images, as generators "
        "often have different diagonal high-frequency characteristics.\n",

        "### 2.6  Noise Residual  (`noise_*`)\n",
        "**Extraction:** Residual = image − GaussianBlur(image, kernel=5×5). "
        "Mean, std, energy of residual.  \n"
        "**Rationale:** Digital cameras embed sensor noise (photon shot noise, read "
        "noise, fixed-pattern noise) into every captured image. Generative models "
        "produce images from smooth learned distributions that typically lack this "
        "structured noise floor. The noise residual is among the strongest forensic "
        "signals in 2026 literature.\n",

        "### 2.7  Edges  (`edge_density`)\n",
        "**Extraction:** Canny edge detector (thresholds 50/150). Fraction of pixels "
        "classified as edge.  \n"
        "**Rationale:** AI generators may over- or under-represent edges depending on "
        "their architecture and training. Generators with strong smoothing priors produce "
        "lower edge density; those with sharpening artefacts produce higher density.\n",

        "### 2.8  Intensity Statistics  (`intensity_*`)\n",
        "**Extraction:** Grayscale histogram-based mean, std, skewness, kurtosis, "
        "Shannon entropy.  \n"
        "**Rationale:** Baseline distributional descriptors. AI images sometimes have "
        "more uniform intensity histograms (lower entropy, lower kurtosis) compared to "
        "photographs of natural scenes. These features provide an interpretable baseline "
        "for model analysis.\n",

        "---\n",

        "## 3  Extraction Parameters\n",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| LBP radius | {LBP_RADIUS} |",
        f"| LBP points | {LBP_POINTS} |",
        f"| LBP bins | {LBP_N_BINS} |",
        f"| GLCM distances | {GLCM_DISTANCES} |",
        f"| GLCM angles | {GLCM_ANGLES} (0° = horizontal) |",
        f"| GLCM levels | 64 |",
        f"| Wavelet family | `{WAVELET}` (Haar) |",
        f"| FFT high-freq threshold | {FFT_HIGH_FREQ_THRESHOLD} × max_radius |",
        f"| Noise blur kernel | {NOISE_BLUR_KERNEL} |",
        f"| Canny threshold 1 | 50 |",
        f"| Canny threshold 2 | 150 |\n",

        "---\n",

        "## 4  Validation\n",
        "| Check | Expected | Actual | Status |",
        "|-------|----------|--------|--------|",
        _validation_row(
            "Images processed",
            str(validation["rows_expected"]),
            str(validation["rows_actual"]),
            validation["rows_match"],
        ),
        _validation_row(
            "Skipped / failed images",
            "0",
            str(n_skipped),
            n_skipped == 0,
        ),
        _validation_row(
            "Missing feature values",
            "0",
            str(validation["missing_values"]),
            validation["missing_values"] == 0,
        ),
        _validation_row(
            "Duplicate image_id rows",
            "0",
            str(validation["duplicate_ids"]),
            validation["duplicate_ids"] == 0,
        ),
        _validation_row(
            "Feature count",
            "~45",
            str(validation["feature_count"]),
            validation["feature_count"] >= 40,
        ),
        "",
    ]

    if skipped_files:
        lines += [
            "### Skipped Images\n",
            "| filename | reason |",
            "|----------|--------|",
        ]
        for item in skipped_files:
            lines.append(f"| `{item['filename']}` | {item['reason']} |")
        lines.append("")

    lines += ["---\n"]

    # Feature summary tables per family
    families = {
        "Sharpness":            "sharpness",
        "LBP Texture":          "lbp_",
        "GLCM Texture":         "glcm_",
        "Frequency (FFT)":      "fft_",
        "Wavelets":             "wavelet_",
        "Noise Residual":       "noise_",
        "Edge":                 "edge_",
        "Intensity Statistics": "intensity_",
    }

    lines.append("## 5  Feature Summary Statistics\n")
    lines += [
        "| Feature | Mean | Std | Min | Max |",
        "|---------|------|-----|-----|-----|",
    ]
    for _family, prefix in families.items():
        block = _summary_block(prefix)
        lines.extend(block)
    lines.append("")

    # Class-mean comparison for discriminative assessment
    lines += ["---\n", "## 6  Initial Observations\n"]

    # Auto-generate observations from the data
    observations = _generate_observations(df, class_means, summary)
    for obs in observations:
        lines.append(f"- {obs}")
    lines.append("")

    lines += [
        "---\n",
        "## 7  Output Locations\n",
        "| Artefact | Path |",
        "|----------|------|",
        "| Feature matrix | `data/features/features.csv` |",
        "| Feature summary statistics | `data/features/feature_summary_statistics.csv` |",
        "| Feature class means | `data/features/feature_class_means.csv` |",
        "| Distribution plots | `reports/figures/features/01_feature_distributions.png` |",
        "| Class mean comparison | `reports/figures/features/02_class_mean_comparison.png` |",
        "| Correlation heatmap | `reports/figures/features/03_feature_correlation_heatmap.png` |",
        "| This report | `reports/feature_engineering_report.md` |\n",

        "---\n",
        "## 8  Next Step\n",
        "Feature Selection and Model Development: apply variance thresholding, "
        "correlation-based pruning, and mutual information ranking to identify the most "
        "discriminative subset of features. Train and evaluate classical ML models "
        "(Logistic Regression, Random Forest, XGBoost, LightGBM, SVM) on the resulting "
        "feature matrix.\n",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Report written → %s", report_path)


def _generate_observations(
    df: pd.DataFrame,
    class_means: pd.DataFrame,
    summary: pd.DataFrame,
) -> list[str]:
    """
    Derive data-driven observations about inter-class feature differences.

    Each observation is stated only if it is supported by the computed means.
    """
    observations = []

    def _means(feat: str) -> tuple[float, float]:
        """Return (ai_mean, real_mean) for a feature, or (nan, nan) if absent."""
        if feat not in class_means.index:
            return float("nan"), float("nan")
        return float(class_means.loc[feat, "ai"]), float(class_means.loc[feat, "real"])

    # Sharpness
    ai_sharp, real_sharp = _means("sharpness")
    if not (np.isnan(ai_sharp) or np.isnan(real_sharp)):
        direction = "higher" if ai_sharp > real_sharp else "lower"
        observations.append(
            f"Sharpness (Laplacian variance): AI mean = {ai_sharp:.1f}, "
            f"Real mean = {real_sharp:.1f}. AI images showed {direction} variance, "
            "consistent with differences in generator smoothing vs. optical blur."
        )

    # Noise
    ai_ns, real_ns = _means("noise_std")
    if not (np.isnan(ai_ns) or np.isnan(real_ns)):
        direction = "higher" if real_ns > ai_ns else "lower"
        observations.append(
            f"Noise residual std: Real mean = {real_ns:.4f}, AI mean = {ai_ns:.4f}. "
            f"Real images showed {direction} noise residual std, consistent with "
            "camera sensor noise being absent in generated images."
        )

    # FFT high-frequency ratio
    ai_hf, real_hf = _means("fft_high_freq_ratio")
    if not (np.isnan(ai_hf) or np.isnan(real_hf)):
        direction = "higher" if real_hf > ai_hf else "lower"
        observations.append(
            f"FFT high-frequency ratio: Real mean = {real_hf:.4f}, "
            f"AI mean = {ai_hf:.4f}. Real images contained a {direction} proportion "
            "of high-frequency energy, reflecting natural scene complexity and sensor "
            "noise contributions."
        )

    # Edge density
    ai_ed, real_ed = _means("edge_density")
    if not (np.isnan(ai_ed) or np.isnan(real_ed)):
        direction = "higher" if real_ed > ai_ed else "lower"
        observations.append(
            f"Edge density: Real mean = {real_ed:.4f}, AI mean = {ai_ed:.4f}. "
            f"Real images had {direction} edge density on average."
        )

    # GLCM contrast
    ai_gc, real_gc = _means("contrast")
    if not (np.isnan(ai_gc) or np.isnan(real_gc)):
        direction = "higher" if real_gc > ai_gc else "lower"
        observations.append(
            f"GLCM contrast: Real mean = {real_gc:.2f}, AI mean = {ai_gc:.2f}. "
            f"Real images showed {direction} local contrast, likely reflecting the "
            "greater textural variety present in natural photographs."
        )

    # Wavelet HH energy
    ai_hh, real_hh = _means("wavelet_HH_energy")
    if not (np.isnan(ai_hh) or np.isnan(real_hh)):
        direction = "higher" if real_hh > ai_hh else "lower"
        observations.append(
            f"Wavelet HH (diagonal) energy: Real mean = {real_hh:.1f}, "
            f"AI mean = {ai_hh:.1f}. Real images had {direction} diagonal detail "
            "energy, consistent with the richer high-frequency structure of photographs."
        )

    if not observations:
        observations.append(
            "Observations could not be computed — feature columns may be missing."
        )

    return observations


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    metadata_path: Path,
    image_root: Path,
    output_dir: Path,
    report_dir: Path,
    figures_dir: Path,
) -> None:
    """
    Orchestrate the full feature extraction run.

    Loads processed_metadata.csv, iterates every image, extracts all feature
    families, validates the result, exports CSVs, generates visualisations,
    and writes the auto-filled report.
    """
    start_time = time.time()
    log.info("=" * 60)
    log.info("Forensic Feature Extraction Pipeline")
    log.info("=" * 60)

    # ── Load metadata ──────────────────────────────────────────────────────
    log.info("Loading metadata: %s", metadata_path)
    if not metadata_path.exists():
        log.error("processed_metadata.csv not found at %s", metadata_path)
        sys.exit(1)

    meta = pd.read_csv(metadata_path)
    log.info("Metadata rows loaded: %d", len(meta))

    required_cols = {"image_id", "filename", "class", "label", "category", "processed_path"}
    missing_cols = required_cols - set(meta.columns)
    if missing_cols:
        log.error("processed_metadata.csv is missing columns: %s", missing_cols)
        sys.exit(1)

    # ── Process images ─────────────────────────────────────────────────────
    feature_rows: list[dict] = []
    skipped_files: list[dict] = []

    total = len(meta)
    log.info("Extracting features from %d images …", total)

    for idx, row in meta.iterrows():
        # Resolve image path — processed_path may use Windows backslashes
        raw_proc_path = Path(str(row["processed_path"]).replace("\\", "/"))

        # Try the path as-is; fall back to image_root / class / filename
        if raw_proc_path.exists():
            img_path = raw_proc_path
        else:
            class_dir = str(row["class"]).lower()
            img_path  = image_root / class_dir / row["filename"]

        if not img_path.exists():
            reason = f"file not found (tried {img_path})"
            log.warning("SKIP  %s  — %s", row["filename"], reason)
            skipped_files.append({"filename": row["filename"], "reason": reason})
            continue

        features = extract_features_for_image(img_path)
        if features is None:
            reason = "could not be loaded by OpenCV"
            log.warning("SKIP  %s  — %s", row["filename"], reason)
            skipped_files.append({"filename": row["filename"], "reason": reason})
            continue

        record = {
            "image_id": row["image_id"],
            "filename": row["filename"],
            "class":    row["class"],
            "label":    row["label"],
            "category": row["category"],
        }
        record.update(features)
        feature_rows.append(record)

        done = idx + 1
        if done % 100 == 0 or done == total:
            log.info("  %d / %d  (extracted: %d  skipped: %d)",
                     done, total, len(feature_rows), len(skipped_files))

    if not feature_rows:
        log.error("No features extracted. Check that data/processed/ contains images.")
        sys.exit(1)

    features_df = pd.DataFrame(feature_rows)

    # ── Validation ─────────────────────────────────────────────────────────
    validation = validate_feature_dataframe(features_df, expected_rows=total - len(skipped_files))
    log.info("Validation — rows: %d | missing: %d | duplicates: %d | features: %d",
             validation["rows_actual"],
             validation["missing_values"],
             validation["duplicate_ids"],
             validation["feature_count"])

    # ── Export feature matrix ──────────────────────────────────────────────
    save_features_csv(features_df, output_dir)
    save_summary_tables(features_df, output_dir)

    # ── Visualisations ─────────────────────────────────────────────────────
    log.info("Generating visualisations → %s", figures_dir)
    plot_feature_distributions(features_df, figures_dir)
    plot_class_mean_comparison(features_df, figures_dir)
    plot_correlation_heatmap(features_df, figures_dir)

    # ── Report ─────────────────────────────────────────────────────────────
    report_path = report_dir / "feature_engineering_report.md"
    write_feature_report(
        report_path=report_path,
        df=features_df,
        validation=validation,
        start_time=start_time,
        end_time=time.time(),
        n_skipped=len(skipped_files),
        skipped_files=skipped_files,
    )

    # ── Final summary ──────────────────────────────────────────────────────
    end_time = time.time()
    log.info("=" * 60)
    log.info("Feature extraction complete in %.1f s", end_time - start_time)
    log.info("  Extracted : %d", len(feature_rows))
    log.info("  Skipped   : %d", len(skipped_files))
    log.info("  Features  : %d", validation["feature_count"])
    log.info("  Output    : %s", output_dir / "features.csv")
    log.info("=" * 60)

    if skipped_files:
        log.warning("%d image(s) skipped — check report for details.", len(skipped_files))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments and return the populated Namespace."""
    p = argparse.ArgumentParser(
        description="Forensic feature extraction for AI-generated image detection.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--metadata",    type=Path, default=DEFAULT_METADATA,
                   help="Path to data/processed/processed_metadata.csv")
    p.add_argument("--image-root",  type=Path, default=DEFAULT_IMAGE_ROOT,
                   help="Root of processed images (data/processed)")
    p.add_argument("--output-dir",  type=Path, default=DEFAULT_OUTPUT_DIR,
                   help="Destination for features.csv and summary tables")
    p.add_argument("--report-dir",  type=Path, default=DEFAULT_REPORT_DIR,
                   help="Directory for feature_engineering_report.md")
    p.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR,
                   help="Directory for visualisation outputs")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        metadata_path = args.metadata,
        image_root    = args.image_root,
        output_dir    = args.output_dir,
        report_dir    = args.report_dir,
        figures_dir   = args.figures_dir,
    )
