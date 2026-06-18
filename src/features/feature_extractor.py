"""Forensic feature extraction — single source of truth.

Reproduces the exact 45-feature pipeline used to train the persisted
XGBoost model: sharpness (1), LBP texture (10), GLCM texture (6), FFT
frequency (3), wavelet sub-bands (16), noise residual (3), edge density (1),
and intensity statistics (5).

The feature order below is not arbitrary — it was read directly off the
trained model's `feature_names_in_` and must never be reordered without
retraining. Both the training scripts and the API import this module so
there is exactly one place where these definitions live.
"""

from __future__ import annotations

import cv2
import numpy as np
import pywt
from scipy.stats import entropy as scipy_entropy, kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src.api import config

# LBP parameters
_LBP_RADIUS = 1
_LBP_POINTS = 8
_LBP_N_BINS = 10

# GLCM parameters
_GLCM_DISTANCES = [1]
_GLCM_ANGLES = [0]
_GLCM_LEVELS = 64
_GLCM_PROPERTIES = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "ASM",
)

# Wavelet parameters
_WAVELET = "db1"  # Haar

# FFT: fraction of the max radius beyond which energy counts as high-frequency
_FFT_HIGH_FREQ_THRESHOLD = 0.5

# Gaussian blur kernel used to estimate the noise residual
_NOISE_BLUR_KERNEL = (5, 5)

# Canonical feature order the model was trained on. Sourced from
# model.feature_names_in_ — treat this list as a contract, not a convenience.
FEATURE_ORDER: tuple[str, ...] = (
    "sharpness",
    "lbp_0", "lbp_1", "lbp_2", "lbp_3", "lbp_4",
    "lbp_5", "lbp_6", "lbp_7", "lbp_8", "lbp_9",
    "contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM",
    "fft_total_energy", "fft_high_freq_ratio", "fft_low_freq_ratio",
    "wavelet_LL_mean", "wavelet_LL_std", "wavelet_LL_energy", "wavelet_LL_entropy",
    "wavelet_LH_mean", "wavelet_LH_std", "wavelet_LH_energy", "wavelet_LH_entropy",
    "wavelet_HL_mean", "wavelet_HL_std", "wavelet_HL_energy", "wavelet_HL_entropy",
    "wavelet_HH_mean", "wavelet_HH_std", "wavelet_HH_energy", "wavelet_HH_entropy",
    "noise_mean", "noise_std", "noise_energy",
    "edge_density",
    "intensity_mean", "intensity_std", "intensity_skewness",
    "intensity_kurtosis", "intensity_entropy",
)


class FeatureValidationError(Exception):
    """Raised when the assembled feature vector fails a sanity check."""


def to_grayscale(rgb_image: np.ndarray) -> np.ndarray:
    """Convert an (H, W, 3) RGB uint8 array to a single-channel grayscale array.

    Equivalent to how the training pipeline produced grayscale input: the
    processed RGB image was saved to disk and reloaded with cv2.imread
    (BGR) before cv2.cvtColor(..., COLOR_BGR2GRAY). Converting RGB directly
    with COLOR_RGB2GRAY applies the same luma weights to the same channel
    values, so the result is identical without the round trip through disk.
    """
    return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)


def _extract_sharpness(gray: np.ndarray) -> dict[str, float]:
    """Variance of the Laplacian — a proxy for optical sharpness/blur."""
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return {"sharpness": float(laplacian.var())}


def _extract_lbp(gray: np.ndarray) -> dict[str, float]:
    """Local Binary Pattern histogram, binned to a fixed number of features."""
    lbp = local_binary_pattern(gray, _LBP_POINTS, _LBP_RADIUS, method="uniform")
    hist, _ = np.histogram(
        lbp.ravel(), bins=_LBP_N_BINS, range=(0, _LBP_POINTS + 2), density=True
    )
    return {f"lbp_{i}": float(v) for i, v in enumerate(hist)}


def _extract_glcm(gray: np.ndarray) -> dict[str, float]:
    """Gray-Level Co-occurrence Matrix statistics at distance=1, angle=0."""
    quantised = (gray // 4).astype(np.uint8)
    glcm = graycomatrix(
        quantised,
        distances=_GLCM_DISTANCES,
        angles=_GLCM_ANGLES,
        levels=_GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    return {
        prop: float(graycoprops(glcm, prop)[0, 0]) for prop in _GLCM_PROPERTIES
    }


def _extract_fft(gray: np.ndarray) -> dict[str, float]:
    """Radial FFT energy split into a low- and high-frequency ratio."""
    spectrum = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    magnitude = np.abs(spectrum)

    height, width = magnitude.shape
    centre_y, centre_x = height // 2, width // 2
    max_radius = min(centre_y, centre_x)

    ys, xs = np.ogrid[:height, :width]
    radius_map = np.sqrt((ys - centre_y) ** 2 + (xs - centre_x) ** 2)

    threshold_radius = max_radius * _FFT_HIGH_FREQ_THRESHOLD
    total_energy = float(magnitude.sum())
    high_freq_energy = float(magnitude[radius_map > threshold_radius].sum())

    safe_total = total_energy if total_energy > 0 else 1.0
    high_freq_ratio = high_freq_energy / safe_total

    return {
        "fft_total_energy": total_energy,
        "fft_high_freq_ratio": high_freq_ratio,
        "fft_low_freq_ratio": 1.0 - high_freq_ratio,
    }


def _subband_stats(subband: np.ndarray, name: str) -> dict[str, float]:
    """Mean, std, energy, and spectral entropy for one wavelet sub-band."""
    flat = subband.ravel().astype(np.float64)
    energy = float(np.sum(flat ** 2))

    hist, _ = np.histogram(flat, bins=64)
    hist_norm = hist / (hist.sum() + 1e-12)
    band_entropy = float(scipy_entropy(hist_norm + 1e-12))

    return {
        f"wavelet_{name}_mean": float(flat.mean()),
        f"wavelet_{name}_std": float(flat.std()),
        f"wavelet_{name}_energy": energy,
        f"wavelet_{name}_entropy": band_entropy,
    }


def _extract_wavelets(gray: np.ndarray) -> dict[str, float]:
    """Single-level Haar DWT sub-band statistics (LL, LH, HL, HH)."""
    ll, (lh, hl, hh) = pywt.dwt2(gray.astype(np.float64), _WAVELET)

    features: dict[str, float] = {}
    features.update(_subband_stats(ll, "LL"))
    features.update(_subband_stats(lh, "LH"))
    features.update(_subband_stats(hl, "HL"))
    features.update(_subband_stats(hh, "HH"))
    return features


def _extract_noise(gray: np.ndarray) -> dict[str, float]:
    """Residual energy left after Gaussian smoothing — a sensor-noise proxy."""
    blurred = cv2.GaussianBlur(gray.astype(np.float64), _NOISE_BLUR_KERNEL, 0)
    residual = gray.astype(np.float64) - blurred
    return {
        "noise_mean": float(residual.mean()),
        "noise_std": float(residual.std()),
        "noise_energy": float(np.sum(residual ** 2)),
    }


def _extract_edges(gray: np.ndarray) -> dict[str, float]:
    """Fraction of pixels Canny classifies as an edge."""
    edges = cv2.Canny(gray, threshold1=50, threshold2=150)
    edge_density = float(edges.sum() / 255) / float(gray.size)
    return {"edge_density": edge_density}


def _extract_intensity_statistics(gray: np.ndarray) -> dict[str, float]:
    """Grayscale intensity moments and Shannon entropy."""
    flat = gray.ravel().astype(np.float64)
    hist, _ = np.histogram(flat, bins=256, range=(0, 255))
    hist_norm = hist / (hist.sum() + 1e-12)
    intensity_entropy = float(scipy_entropy(hist_norm + 1e-12))

    return {
        "intensity_mean": float(flat.mean()),
        "intensity_std": float(flat.std()),
        "intensity_skewness": float(skew(flat)),
        "intensity_kurtosis": float(kurtosis(flat)),
        "intensity_entropy": intensity_entropy,
    }


def extract_feature_dict(rgb_image: np.ndarray) -> dict[str, float]:
    """Run every feature family on one preprocessed RGB image."""
    gray = to_grayscale(rgb_image)

    features: dict[str, float] = {}
    features.update(_extract_sharpness(gray))
    features.update(_extract_lbp(gray))
    features.update(_extract_glcm(gray))
    features.update(_extract_fft(gray))
    features.update(_extract_wavelets(gray))
    features.update(_extract_noise(gray))
    features.update(_extract_edges(gray))
    features.update(_extract_intensity_statistics(gray))
    return features


def validate_feature_vector(vector: np.ndarray) -> None:
    """Confirm shape, NaN, and infinity invariants before scoring.

    A failure here means the extraction pipeline has drifted from the
    contract the model was trained on — that is a bug, so the exception
    message is detailed enough to debug from logs.
    """
    if vector.shape != (1, config.EXPECTED_FEATURE_COUNT):
        raise FeatureValidationError(
            f"Expected feature vector shape (1, {config.EXPECTED_FEATURE_COUNT}), "
            f"got {vector.shape}."
        )
    if np.isnan(vector).any():
        raise FeatureValidationError("Feature vector contains NaN values.")
    if np.isinf(vector).any():
        raise FeatureValidationError("Feature vector contains infinite values.")


def build_feature_vector(rgb_image: np.ndarray) -> np.ndarray:
    """Extract, order, and validate the 45-feature vector for one image.

    Returns an array of shape (1, 45) with columns in FEATURE_ORDER —
    exactly the layout the persisted XGBoost model expects.
    """
    feature_dict = extract_feature_dict(rgb_image)

    missing = [name for name in FEATURE_ORDER if name not in feature_dict]
    if missing:
        raise FeatureValidationError(f"Missing expected features: {missing}")

    ordered_values = [feature_dict[name] for name in FEATURE_ORDER]
    vector = np.array(ordered_values, dtype=np.float64).reshape(1, -1)

    validate_feature_vector(vector)
    return vector


__all__ = [
    "FEATURE_ORDER",
    "FeatureValidationError",
    "to_grayscale",
    "extract_feature_dict",
    "validate_feature_vector",
    "build_feature_vector",
]
