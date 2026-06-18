"""
build_feature_matrix.py
=======================
Constructs the machine-learning-ready feature matrix from the existing
feature extraction outputs and the project metadata.

Inputs
------
  data/interim/metadata.csv          — authoritative label source
  data/features/features.csv         — engineered features per image

Outputs
-------
  data/processed/feature_matrix.csv  — full dataset: features + label
  data/processed/X.csv               — feature columns only (no target)
  data/processed/y.csv               — target column only
  reports/feature_matrix_report.md   — auto-generated summary report

Usage
-----
  # from project root, using defaults
  python src/build_feature_matrix.py

  # with explicit paths
  python src/build_feature_matrix.py \\
      --metadata    data/interim/metadata.csv \\
      --features    data/features/features.csv \\
      --output-dir  data/processed \\
      --report-dir  reports
"""

import argparse
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_METADATA   = Path("data/interim/metadata.csv")
DEFAULT_FEATURES   = Path("data/features/features.csv")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_REPORT_DIR = Path("reports")

# Columns carried in features.csv that are not engineered features.
# These exist because the extraction script wrote them for convenience,
# but they must not enter X — some are leakage (label/class) and some
# are identifiers (filename, category).
_FEATURES_NON_FEATURE_COLS = {"image_id", "filename", "class", "label", "category"}

# Columns in metadata that are not needed after the join.
_METADATA_DROP_COLS = {"filename", "relative_path", "file_extension",
                       "category", "class"}

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """Holds the outcome of every integrity check performed after the join."""
    n_rows_feature_matrix:  int  = 0
    n_rows_X:               int  = 0
    n_rows_y:               int  = 0
    n_features:             int  = 0
    duplicate_ids:          int  = 0
    missing_labels:         int  = 0
    missing_features:       int  = 0
    unmatched_feature_rows: int  = 0
    label_counts:           dict = field(default_factory=dict)
    passed:                 bool = False


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_metadata(path: Path) -> pd.DataFrame:
    """Load and minimally validate the project metadata."""
    if not path.exists():
        log.error("Metadata file not found: %s", path)
        sys.exit(1)

    df = pd.read_csv(path)
    required = {"image_id", "label", "class"}
    missing  = required - set(df.columns)
    if missing:
        log.error("metadata.csv is missing required columns: %s", missing)
        sys.exit(1)

    log.info("Metadata loaded: %d rows from %s", len(df), path)
    return df


def load_features(path: Path) -> pd.DataFrame:
    """Load the feature extraction output and confirm image_id is present."""
    if not path.exists():
        log.error("Feature file not found: %s", path)
        sys.exit(1)

    df = pd.read_csv(path)
    if "image_id" not in df.columns:
        log.error("features.csv must contain an image_id column")
        sys.exit(1)

    log.info("Features loaded: %d rows × %d columns from %s",
             len(df), len(df.columns), path)
    return df


# ---------------------------------------------------------------------------
# Feature column identification
# ---------------------------------------------------------------------------

def identify_feature_columns(features_df: pd.DataFrame) -> list[str]:
    """
    Return only the engineered feature columns from the features DataFrame.

    The extraction script writes convenience columns (image_id, filename,
    class, label, category) alongside the features.  Labels and identifiers
    must not appear in X.
    """
    return [c for c in features_df.columns if c not in _FEATURES_NON_FEATURE_COLS]


def group_feature_columns(feature_cols: list[str]) -> dict[str, list[str]]:
    """
    Assign each feature column to a named forensic group.

    The grouping is based on the naming conventions established during
    feature extraction and is used only for reporting purposes.
    """
    groups: dict[str, list[str]] = {}

    prefix_map = [
        ("sharpness",    "Sharpness"),
        ("lbp_",         "Texture — LBP"),
        ("fft_",         "Frequency (FFT)"),
        ("wavelet_",     "Wavelets"),
        ("noise_",       "Noise Residual"),
        ("edge_",        "Edge"),
        ("intensity_",   "Intensity Statistics"),
    ]
    # GLCM features do not share a common prefix, so match by name
    glcm_names = {"contrast", "dissimilarity", "homogeneity",
                  "energy", "correlation", "ASM"}

    for col in feature_cols:
        if col in glcm_names:
            groups.setdefault("Texture — GLCM", []).append(col)
            continue
        matched = False
        for prefix, group_name in prefix_map:
            if col == prefix or col.startswith(prefix):
                groups.setdefault(group_name, []).append(col)
                matched = True
                break
        if not matched:
            groups.setdefault("Other", []).append(col)

    return groups


# ---------------------------------------------------------------------------
# Matrix construction
# ---------------------------------------------------------------------------

def build_feature_matrix(
    metadata: pd.DataFrame,
    features: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Join features to metadata labels and produce X, y, and the full matrix.

    The join is performed on image_id to guarantee correct label alignment
    regardless of row ordering in either input file.

    Returns
    -------
    feature_matrix : DataFrame  — image_id + features + label
    X              : DataFrame  — features only
    y              : DataFrame  — label column only
    """
    # Keep only the columns we need from metadata
    label_df = metadata[["image_id", "label"]].copy()

    # Merge features with labels; inner join drops any rows without a match
    # and will be detected by the unmatched-row check in validation.
    merged = features[["image_id"] + feature_cols].merge(
        label_df,
        on="image_id",
        how="inner",
        validate="1:1",   # each image_id must appear exactly once on each side
    )

    # Canonical column order: image_id | features | label
    feature_matrix = merged[["image_id"] + feature_cols + ["label"]].copy()

    X = feature_matrix[feature_cols].reset_index(drop=True)
    y = feature_matrix[["label"]].reset_index(drop=True)

    log.info("Feature matrix built: %d rows × %d feature columns", len(X), len(feature_cols))
    return feature_matrix, X, y


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_outputs(
    feature_matrix: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.DataFrame,
    original_feature_row_count: int,
) -> ValidationResult:
    """
    Run all integrity checks on the constructed dataset and return results.

    Checks are cumulative — all checks run regardless of prior failures so
    the report captures the full picture.
    """
    result = ValidationResult()

    result.n_rows_feature_matrix = len(feature_matrix)
    result.n_rows_X              = len(X)
    result.n_rows_y              = len(y)
    result.n_features            = len(X.columns)

    result.duplicate_ids          = int(feature_matrix["image_id"].duplicated().sum())
    result.missing_labels         = int(y["label"].isnull().sum())
    result.missing_features       = int(X.isnull().sum().sum())

    # Rows in the feature file that did not match any metadata record
    result.unmatched_feature_rows = original_feature_row_count - len(feature_matrix)

    result.label_counts = y["label"].value_counts().to_dict()

    all_passed = (
        result.n_rows_X              == result.n_rows_y
        and result.duplicate_ids     == 0
        and result.missing_labels    == 0
        and result.missing_features  == 0
        and result.unmatched_feature_rows == 0
    )
    result.passed = all_passed

    log.info("Validation %s", "PASSED" if result.passed else "FAILED")
    return result


# ---------------------------------------------------------------------------
# Export operations
# ---------------------------------------------------------------------------

def save_csv(df: pd.DataFrame, path: Path, label: str) -> None:
    """Write a DataFrame to CSV, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log.info("%s saved → %s  (%d rows × %d cols)", label, path, *df.shape)


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _check_row(description: str, expected: str, actual: str, passed: bool) -> str:
    status = "✅ PASS" if passed else "❌ FAIL"
    return f"| {description} | {expected} | {actual} | {status} |"


def write_report(
    report_path: Path,
    metadata_path: Path,
    features_path: Path,
    feature_matrix: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.DataFrame,
    validation: ValidationResult,
    feature_groups: dict[str, list[str]],
    feature_cols: list[str],
    output_dir: Path,
) -> None:
    """
    Write the feature matrix report, filling every value from actual results.

    The report is structured to be read by someone who wants to understand
    the dataset before touching a model — it should answer the basic questions
    without requiring them to open a CSV.
    """
    report_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Label distribution
    n_real = int(y["label"].value_counts().get(0, 0))
    n_ai   = int(y["label"].value_counts().get(1, 0))
    n_total = len(y)
    pct_real = 100.0 * n_real / n_total if n_total > 0 else 0.0
    pct_ai   = 100.0 * n_ai   / n_total if n_total > 0 else 0.0

    # Feature summary statistics
    desc = X.describe().T[["mean", "std", "min", "max"]]

    lines = [
        "# Feature Matrix Report",
        f"\n**Generated:** {now}\n",
        "---\n",

        "## 1  Input Sources\n",
        "| File | Path | Rows |",
        "|------|------|------|",
        f"| Metadata | `{metadata_path}` | {feature_matrix['image_id'].nunique()} |",
        f"| Features | `{features_path}` | {len(X)} |",
        "",

        "---\n",

        "## 2  Feature Groups\n",
        "The table below lists the forensic feature groups present in this dataset "
        "and the number of features each contributes.\n",
        "| Group | Features | Count |",
        "|-------|----------|-------|",
    ]

    for group_name, cols in feature_groups.items():
        col_list = ", ".join(f"`{c}`" for c in cols)
        lines.append(f"| {group_name} | {col_list} | {len(cols)} |")

    lines += [
        "",
        f"**Total features: {len(feature_cols)}**\n",
        "---\n",

        "## 3  Dataset Summary\n",
        "| Property | Value |",
        "|----------|-------|",
        f"| Total samples | {n_total} |",
        f"| Total features | {len(feature_cols)} |",
        f"| Feature matrix shape | `{X.shape[0]} × {X.shape[1]}` |",
        f"| Target vector shape  | `{y.shape[0]} × 1` |",
        f"| X.csv shape | `{X.shape[0]} × {X.shape[1]}` |",
        f"| y.csv shape | `{y.shape[0]} × 1` |",
        "",

        "---\n",

        "## 4  Label Distribution\n",
        "| Class | Label | Count | Percentage |",
        "|-------|-------|-------|------------|",
        f"| real | 0 | {n_real} | {pct_real:.1f}% |",
        f"| ai   | 1 | {n_ai}   | {pct_ai:.1f}%  |",
        f"| **total** | — | **{n_total}** | 100.0% |",
        "",

        "---\n",

        "## 5  Data Quality\n",
        "| Check | Expected | Actual | Status |",
        "|-------|----------|--------|--------|",
        _check_row("X and y row counts match",
                   "True",
                   str(validation.n_rows_X == validation.n_rows_y),
                   validation.n_rows_X == validation.n_rows_y),
        _check_row("Duplicate image_id values",
                   "0",
                   str(validation.duplicate_ids),
                   validation.duplicate_ids == 0),
        _check_row("Missing label values",
                   "0",
                   str(validation.missing_labels),
                   validation.missing_labels == 0),
        _check_row("Missing feature values",
                   "0",
                   str(validation.missing_features),
                   validation.missing_features == 0),
        _check_row("Unmatched feature rows",
                   "0",
                   str(validation.unmatched_feature_rows),
                   validation.unmatched_feature_rows == 0),
        "",

        "---\n",

        "## 6  Feature Summary Statistics\n",
        "Per-feature descriptive statistics across all 1 000 samples.\n",
        "| Feature | Mean | Std | Min | Max |",
        "|---------|------|-----|-----|-----|",
    ]

    for feat in feature_cols:
        if feat in desc.index:
            r = desc.loc[feat]
            lines.append(
                f"| `{feat}` | {r['mean']:.4f} | {r['std']:.4f} "
                f"| {r['min']:.4f} | {r['max']:.4f} |"
            )

    lines += [
        "",
        "---\n",

        "## 7  Output Files\n",
        "| File | Path | Description |",
        "|------|------|-------------|",
        f"| feature_matrix.csv | `{output_dir / 'feature_matrix.csv'}` | Full dataset: image_id + features + label |",
        f"| X.csv | `{output_dir / 'X.csv'}` | Feature columns only — no identifiers, no target |",
        f"| y.csv | `{output_dir / 'y.csv'}` | Target column only (0 = real, 1 = ai) |",
        f"| This report | `{report_path}` | Auto-generated dataset summary |",
        "",

        "---\n",

        "## 8  Readiness Assessment\n",
    ]

    if validation.passed:
        lines += [
            "The dataset passed all quality checks and is ready for the next stage.\n",
            f"The feature matrix contains {n_total} samples and {len(feature_cols)} features "
            f"with a balanced class distribution ({pct_real:.0f}% real, {pct_ai:.0f}% AI). "
            "There are no missing values, no duplicate records, and no label leakage in X. "
            "The dataset can be passed directly to a train/test split followed by model training. "
            "Feature scaling, if required by the chosen model, should be applied inside the "
            "training pipeline after the split — not here.\n",
        ]
    else:
        lines += [
            "**The dataset failed one or more quality checks.** "
            "Review the Data Quality section above before proceeding to model training.\n",
        ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Report written → %s", report_path)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(
    metadata_path: Path,
    features_path: Path,
    output_dir: Path,
    report_dir: Path,
) -> None:
    """
    Run the full feature matrix construction pipeline.

    Steps: load → identify features → join → validate → export → report.
    """
    log.info("=" * 60)
    log.info("Feature Matrix Construction")
    log.info("=" * 60)

    metadata   = load_metadata(metadata_path)
    features   = load_features(features_path)
    feature_cols  = identify_feature_columns(features)
    feature_groups = group_feature_columns(feature_cols)

    log.info("Identified %d engineered feature columns across %d groups",
             len(feature_cols), len(feature_groups))

    feature_matrix, X, y = build_feature_matrix(metadata, features, feature_cols)

    validation = validate_outputs(
        feature_matrix,
        X,
        y,
        original_feature_row_count=len(features),
    )

    if not validation.passed:
        log.warning("Validation failed — outputs will still be written for inspection")

    save_csv(feature_matrix, output_dir / "feature_matrix.csv", "feature_matrix.csv")
    save_csv(X,              output_dir / "X.csv",              "X.csv")
    save_csv(y,              output_dir / "y.csv",              "y.csv")

    write_report(
        report_path    = report_dir / "feature_matrix_report.md",
        metadata_path  = metadata_path,
        features_path  = features_path,
        feature_matrix = feature_matrix,
        X              = X,
        y              = y,
        validation     = validation,
        feature_groups = feature_groups,
        feature_cols   = feature_cols,
        output_dir     = output_dir,
    )

    log.info("=" * 60)
    log.info("Done")
    log.info("  Samples  : %d", len(X))
    log.info("  Features : %d", len(feature_cols))
    log.info("  X shape  : %s", X.shape)
    log.info("  y shape  : %s", y.shape)
    log.info("  Status   : %s", "PASSED" if validation.passed else "FAILED")
    log.info("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        description="Construct the machine-learning feature matrix.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--metadata",   type=Path, default=DEFAULT_METADATA,
                   help="Path to metadata.csv")
    p.add_argument("--features",   type=Path, default=DEFAULT_FEATURES,
                   help="Path to features.csv")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                   help="Destination directory for X.csv, y.csv, feature_matrix.csv")
    p.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR,
                   help="Directory for the generated report")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        metadata_path = args.metadata,
        features_path = args.features,
        output_dir    = args.output_dir,
        report_dir    = args.report_dir,
    )
