"""Image preprocessing — single source of truth.

This module reproduces, step for step, the transformation that
`preprocess_images.py` applied to every training image:

  1. Force RGB colour space.
  2. Centre-crop the largest possible square (removes resolution /
     aspect-ratio leakage between the real and AI classes).
  3. Resize to a fixed square (224x224) using Lanczos resampling.

Anything that consumes images for this model — training scripts or the
inference API — must call through these functions rather than re-implementing
the steps, otherwise training/inference skew is just a matter of time.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.api import config


def decode_image(raw_bytes: bytes) -> Image.Image:
    """Decode raw upload bytes into a Pillow image.

    Raises the underlying Pillow/OS exceptions unchanged — callers that need
    user-facing error messages (the predictor service) are responsible for
    translating them.
    """
    image = Image.open(io.BytesIO(raw_bytes))
    image.load()  # force full decode now, so truncated files fail here
    return image


def centre_crop_square(image: Image.Image) -> Image.Image:
    """Crop the largest centred square out of an image.

    A 1920x1080 photo becomes 1080x1080; an already-square image is a no-op.
    This is what strips width, height, and aspect-ratio signal from the
    input before it ever reaches the feature extractor.
    """
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def resize_square(image: Image.Image, size: int) -> Image.Image:
    """Resize a (already square) image to size x size using Lanczos."""
    return image.resize((size, size), Image.LANCZOS)


def to_uint8_array(image: Image.Image) -> np.ndarray:
    """Convert a Pillow RGB image to an (H, W, 3) uint8 numpy array."""
    return np.array(image, dtype=np.uint8)


def preprocess_image(
    image: Image.Image,
    target_size: int = config.TARGET_IMAGE_SIZE,
) -> np.ndarray:
    """Run the full preprocessing pipeline and return an RGB uint8 array.

    Output shape is always (target_size, target_size, 3), matching exactly
    what the training pipeline persisted to disk before feature extraction.
    """
    rgb_image = image.convert("RGB")
    cropped = centre_crop_square(rgb_image)
    resized = resize_square(cropped, target_size)
    return to_uint8_array(resized)


__all__ = [
    "decode_image",
    "centre_crop_square",
    "resize_square",
    "to_uint8_array",
    "preprocess_image",
    "UnidentifiedImageError",
]
