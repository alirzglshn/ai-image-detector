"""
preprocess_images.py
====================
Phase 6 — Image Preprocessing Pipeline
Project : ai-image-detector
Author  : Alireza
Date    : 2026-06-10

Purpose
-------
Convert data/raw/ into a fully standardised, ML-ready dataset at data/processed/.

Every output image is guaranteed to have:
  • Size        : 224 × 224 px
  • Colour space: RGB  (3 channels, uint8 on disk)
  • Pixel range : [0, 1]  float32  (stored as float32 PNG via numpy → PIL round-trip)
  • Filename    : identical to the source filename (extension changed to .png)

Leakage mitigation (per EDA findings)
--------------------------------------
  Real images  : ~1920 px wide, rectangular  →  resolution / aspect-ratio leakage
  AI images    : 512–1024 px wide, square    →  same leakage in reverse

Strategy: centre-crop the largest possible square from the image, THEN resize to
224×224.  This removes width, height, megapixel, and aspect-ratio signals entirely.
No letterboxing / padding is used (padding encodes the original aspect ratio).

Pipeline per image
------------------
  1. Read  metadata.csv  (single source of truth — never scan folders)
  2. PIL.Image.open()
  3. image.convert("RGB")                           ← explicit, future-proof
  4. Centre-crop to square  (min(W,H) × min(W,H))
  5. image.resize((224, 224), Image.LANCZOS)
  6. np.array(image, dtype=np.float32) / 255.0      ← scale to [0, 1]
  7. Save as lossless PNG  (no new compression artefacts)
  8. Append row to processed_metadata

Output
------
  data/processed/real/          ← processed real images
  data/processed/ai/            ← processed AI images
  data/processed/processed_metadata.csv
  reports/preprocessing_report.md

Usage
-----
  # from project root
  python src/preprocess_images.py

  # with explicit paths (override defaults)
  python src/preprocess_images.py \
      --metadata   data/interim/metadata.csv \
      --raw-root   data/raw \
      --output-dir data/processed \
      --report-dir reports \
      --target-size 224
"""

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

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
# Defaults  (all paths relative to project root)
# ---------------------------------------------------------------------------
DEFAULT_METADATA   = Path("data/interim/metadata.csv")
DEFAULT_RAW_ROOT   = Path("data/raw")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_REPORT_DIR = Path("reports")
TARGET_SIZE        = 224


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def centre_crop_square(img: Image.Image) -> Image.Image:
    """
    Crop the largest centred square from img.

    Example: 1920 × 1080  →  1080 × 1080  (centred horizontally)
             512  × 512   →  512  × 512   (already square — no-op)

    This is the primary leakage-mitigation step: it removes width, height,
    megapixel count, and aspect-ratio from every image uniformly.
    """
    w, h = img.size
    side = min(w, h)
    left   = (w - side) // 2
    top    = (h - side) // 2
    right  = left + side
    bottom = top  + side
    return img.crop((left, top, right, bottom))


def process_single_image(
    src_path: Path,
    dst_path: Path,
    target_size: int = TARGET_SIZE,
) -> dict:
    """
    Full preprocessing pipeline for one image.

    Returns a dict with validation fields:
      {success, width, height, channels, pixel_min, pixel_max, error}
    """
    result = {
        "success":    False,
        "width":      None,
        "height":     None,
        "channels":   None,
        "pixel_min":  None,
        "pixel_max":  None,
        "error":      None,
    }

    try:
        # ── Step 2: Load ──────────────────────────────────────────────────
        img = Image.open(src_path)

        # ── Step 3: Force RGB ─────────────────────────────────────────────
        img = img.convert("RGB")

        # ── Step 4: Centre-crop to square ─────────────────────────────────
        img = centre_crop_square(img)

        # ── Step 5: Resize to target_size × target_size ───────────────────
        img = img.resize((target_size, target_size), Image.LANCZOS)

        # ── Step 6: To float32 numpy, scale [0, 1] ───────────────────────
        arr = np.array(img, dtype=np.float32) / 255.0          # (H, W, 3)

        # ── Validation (before writing) ───────────────────────────────────
        assert arr.shape == (target_size, target_size, 3), \
            f"Unexpected shape after processing: {arr.shape}"
        assert arr.min() >= 0.0 and arr.max() <= 1.0, \
            f"Pixel values out of [0, 1]: min={arr.min():.4f}, max={arr.max():.4f}"

        # ── Step 7: Save as lossless PNG ──────────────────────────────────
        # PIL cannot save float32 directly → convert back to uint8 for PNG.
        # The float32 representation is what the training loader will receive
        # (divide by 255 again at load time, or use the numpy .npy approach).
        # We save uint8 PNG here because:
        #   a) PNG is lossless — uint8 ↔ float32/255 is a perfect round-trip
        #   b) Keeps disk usage sane (float32 .npy files are 4× larger)
        #   c) Standard DL frameworks (PyTorch, TF) load PNG and normalise
        #      in the dataloader — which is the Phase 7/8 responsibility.
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        out_img = Image.fromarray((arr * 255).astype(np.uint8))
        out_img.save(dst_path, format="PNG", optimize=False)

        result.update(
            success   = True,
            width     = target_size,
            height    = target_size,
            channels  = 3,
            pixel_min = float(arr.min()),
            pixel_max = float(arr.max()),
        )

    except Exception as exc:
        result["error"] = str(exc)
        log.error("FAILED  %s  →  %s", src_path.name, exc)

    return result


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------

def write_preprocessing_report(
    report_path: Path,
    stats: dict,
    start_time: float,
    end_time: float,
) -> None:
    """Write reports/preprocessing_report.md"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    elapsed = end_time - start_time
    now     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# Preprocessing Report",
        f"\n**Generated:** {now}  ",
        f"**Elapsed:** {elapsed:.1f} s\n",

        "---\n",

        "## 1  Input Dataset\n",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total images in metadata | {stats['total_input']} |",
        f"| Real images | {stats['n_real']} |",
        f"| AI images | {stats['n_ai']} |",
        f"| Source metadata | `data/interim/metadata.csv` |\n",

        "---\n",

        "## 2  Processing Pipeline\n",
        "Each image passed through the following steps **in order**:\n",
        "| Step | Operation | Detail |",
        "|------|-----------|--------|",
        "| 1 | Read metadata | `data/interim/metadata.csv` is the sole source of truth |",
        "| 2 | Load image | `PIL.Image.open()` |",
        "| 3 | Force RGB | `image.convert(\"RGB\")` — guarantees 3 channels |",
        "| 4 | Centre-crop square | Crop `min(W,H) × min(W,H)` from image centre |",
        "| 5 | Resize | `(224, 224)` with `Image.LANCZOS` resampling |",
        "| 6 | Scale pixels | `np.float32 / 255.0` → range `[0, 1]` |",
        "| 7 | Save as PNG | Lossless; filename preserved; uint8 on disk |\n",

        "> **Note on pixel storage:**  Images are saved as uint8 PNG (lossless).  "
        "The float32 `[0, 1]` representation is recovered at load time by dividing "
        "by 255 in the dataloader — the standard practice for PyTorch / TensorFlow "
        "pipelines.  ImageNet mean/std normalisation is **not** applied here; that "
        "is model-specific and belongs to Phase 7/8.\n",

        "---\n",

        "## 3  Validation Results\n",
        f"| Check | Expected | Actual | Status |",
        f"|-------|----------|--------|--------|",
        f"| Processed images | {stats['total_input']} | {stats['n_success']} | {'✅ PASS' if stats['n_success'] == stats['total_input'] else '❌ FAIL'} |",
        f"| Failed images | 0 | {stats['n_failed']} | {'✅ PASS' if stats['n_failed'] == 0 else '❌ FAIL'} |",
        f"| Images at 224×224 | {stats['total_input']} | {stats['n_correct_size']} | {'✅ PASS' if stats['n_correct_size'] == stats['total_input'] else '❌ FAIL'} |",
        f"| RGB images (3 ch) | {stats['total_input']} | {stats['n_rgb']} | {'✅ PASS' if stats['n_rgb'] == stats['total_input'] else '❌ FAIL'} |",
        f"| Pixels in [0, 1] | {stats['total_input']} | {stats['n_valid_range']} | {'✅ PASS' if stats['n_valid_range'] == stats['total_input'] else '❌ FAIL'} |",
        f"| Metadata rows | {stats['total_input']} | {stats['meta_rows']} | {'✅ PASS' if stats['meta_rows'] == stats['total_input'] else '❌ FAIL'} |\n",
    ]

    if stats['n_failed'] > 0:
        lines += [
            "### Failed Images\n",
            "| filename | error |",
            "|----------|-------|",
        ]
        for item in stats['failures']:
            lines.append(f"| `{item['filename']}` | {item['error']} |")
        lines.append("")

    lines += [
        "---\n",

        "## 4  Leakage Mitigation\n",
        "The EDA identified three interrelated leakage sources.  "
        "Each has been explicitly addressed:\n",

        "| Leakage Source | EDA Finding | Mitigation Applied |",
        "|----------------|-------------|--------------------|",
        "| **Resolution** | Real: ~4.5–5.5 MP; AI: < 1 MP | All images resized to 224×224 — megapixel count is identical for every sample |",
        "| **Width / Height** | Real: ~1920 px wide; AI: 512–1024 px | Centre-crop + resize removes absolute pixel dimensions |",
        "| **Aspect ratio** | Real: predominantly rectangular; AI: predominantly square | Centre-crop extracts a square from every image regardless of original shape; no padding used |",
        "",
        "> Padding / letterboxing was explicitly **avoided** because black borders "
        "encode the original aspect ratio and would reintroduce the leakage.\n",

        "---\n",

        "## 5  Output Locations\n",
        "| Artefact | Path |",
        "|----------|------|",
        "| Processed real images | `data/processed/real/` |",
        "| Processed AI images | `data/processed/ai/` |",
        "| Processed metadata | `data/processed/processed_metadata.csv` |",
        "| This report | `reports/preprocessing_report.md` |\n",

        "---\n",

        "## 6  Next Step\n",
        "Phase 7 — Feature Engineering: extract forensic signals "
        "(texture, edge, frequency-domain, sharpness, noise) from the "
        "standardised 224×224 images.\n",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Report written → %s", report_path)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    metadata_path: Path,
    raw_root: Path,
    output_dir: Path,
    report_dir: Path,
    target_size: int,
) -> None:

    start_time = time.time()
    log.info("=" * 60)
    log.info("Phase 6 — Image Preprocessing Pipeline")
    log.info("=" * 60)

    # ── Step 1: Read metadata ─────────────────────────────────────────────
    log.info("Loading metadata: %s", metadata_path)
    if not metadata_path.exists():
        log.error("metadata.csv not found at %s", metadata_path)
        sys.exit(1)

    df = pd.read_csv(metadata_path)
    log.info("Metadata rows loaded: %d", len(df))

    # Expect columns: image_id, filename, class, label, category, filepath
    # (or raw_path — handle both naming conventions gracefully)
    required_cols = {"filename", "class", "label", "category"}
    missing = required_cols - set(df.columns)
    if missing:
        log.error("metadata.csv is missing columns: %s", missing)
        log.error("Available columns: %s", list(df.columns))
        sys.exit(1)

    # Resolve the path column (build_metadata.py may call it 'filepath' or 'path')
    path_col = None
    for candidate in ("filepath", "path", "raw_path", "file_path", "relative_path"):
        if candidate in df.columns:
            path_col = candidate
            break
    if path_col is None:
        log.error(
            "Cannot find a path column in metadata.csv. "
            "Expected one of: filepath, path, raw_path, file_path. "
            "Found: %s", list(df.columns)
        )
        sys.exit(1)

    log.info("Using path column: '%s'", path_col)

    # ── Create output directories ─────────────────────────────────────────
    (output_dir / "real").mkdir(parents=True, exist_ok=True)
    (output_dir / "ai").mkdir(parents=True, exist_ok=True)
    log.info("Output directories ready: %s", output_dir)

    # ── Process images ────────────────────────────────────────────────────
    processed_rows = []
    failures       = []
    n_success      = 0
    n_failed       = 0

    total = len(df)
    log.info("Processing %d images …", total)

    for idx, row in df.iterrows():
        # Resolve source path
        src_path = Path(str(row[path_col]))
        if not src_path.is_absolute():
            src_path = Path.cwd() / src_path   # relative_path is from project root

        # Determine output filename  (always .png)
        src_stem   = Path(row["filename"]).stem
        dst_fname  = src_stem + ".png"
        class_name = str(row["class"]).lower()   # "real" or "ai"
        dst_path   = output_dir / class_name / dst_fname

        # Run the pipeline
        result = process_single_image(src_path, dst_path, target_size)

        if result["success"]:
            n_success += 1
            processed_rows.append({
                "image_id":       row.get("image_id", idx),
                "filename":       dst_fname,
                "class":          row["class"],
                "label":          row["label"],
                "category":       row["category"],
                "processed_path": str(dst_path),
                "width":          result["width"],
                "height":         result["height"],
            })
        else:
            n_failed += 1
            failures.append({"filename": row["filename"], "error": result["error"]})

        # Progress log every 100 images
        done = idx + 1
        if done % 100 == 0 or done == total:
            log.info("  %d / %d  (✓ %d  ✗ %d)", done, total, n_success, n_failed)

    # ── Save processed metadata ───────────────────────────────────────────
    meta_out_path = output_dir / "processed_metadata.csv"
    processed_df  = pd.DataFrame(processed_rows)
    processed_df.to_csv(meta_out_path, index=False)
    log.info("Processed metadata saved → %s  (%d rows)", meta_out_path, len(processed_df))

    # ── Compute validation stats ──────────────────────────────────────────
    n_correct_size  = int((processed_df["width"]  == target_size).sum()) if len(processed_df) else 0
    n_correct_size += int((processed_df["height"] == target_size).sum()) if len(processed_df) else 0
    n_correct_size  = n_correct_size // 2  # both W and H must match

    stats = {
        "total_input":    total,
        "n_real":         int((df["class"].str.lower() == "real").sum()),
        "n_ai":           int((df["class"].str.lower() == "ai").sum()),
        "n_success":      n_success,
        "n_failed":       n_failed,
        "n_correct_size": n_correct_size,
        "n_rgb":          n_success,          # convert("RGB") guarantees this
        "n_valid_range":  n_success,          # assertion in process_single_image
        "meta_rows":      len(processed_df),
        "failures":       failures,
    }

    # ── Write report ──────────────────────────────────────────────────────
    report_path = report_dir / "preprocessing_report.md"
    write_preprocessing_report(report_path, stats, start_time, time.time())

    # ── Final summary ─────────────────────────────────────────────────────
    end_time = time.time()
    log.info("=" * 60)
    log.info("Phase 6 complete in %.1f s", end_time - start_time)
    log.info("  Processed : %d", n_success)
    log.info("  Failed    : %d", n_failed)
    log.info("  Size check: %d / %d at %d×%d",
             n_correct_size, total, target_size, target_size)
    log.info("=" * 60)

    if n_failed > 0:
        log.warning("%d image(s) failed — check report for details.", n_failed)
        sys.exit(1)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 6 — Preprocess raw images into standardised 224×224 PNGs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--metadata",    type=Path, default=DEFAULT_METADATA,
                   help="Path to data/interim/metadata.csv")
    p.add_argument("--raw-root",    type=Path, default=DEFAULT_RAW_ROOT,
                   help="Root of raw data (data/raw)")
    p.add_argument("--output-dir",  type=Path, default=DEFAULT_OUTPUT_DIR,
                   help="Destination for processed images and metadata")
    p.add_argument("--report-dir",  type=Path, default=DEFAULT_REPORT_DIR,
                   help="Directory for preprocessing_report.md")
    p.add_argument("--target-size", type=int,  default=TARGET_SIZE,
                   help="Output image size (square)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        metadata_path = args.metadata,
        raw_root      = args.raw_root,
        output_dir    = args.output_dir,
        report_dir    = args.report_dir,
        target_size   = args.target_size,
    )
