"""Create stratified train/test splits from the processed feature matrix.

Reads data/processed/X.csv and data/processed/y.csv, produces an 80/20
stratified split, writes the resulting CSVs to data/splits/, and generates
a dynamic Markdown report summarizing the split and validation results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
REPORTS_DIR = PROJECT_ROOT / "reports"

X_INPUT_PATH = PROCESSED_DIR / "X.csv"
Y_INPUT_PATH = PROCESSED_DIR / "y.csv"

TEST_SIZE = 0.20
RANDOM_STATE = 42
LABEL_NAMES = {0: "real", 1: "ai"}


@dataclass
class SplitResult:
    """Container for split outputs and the data used to validate them."""

    x: pd.DataFrame
    y: pd.Series
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    output_paths: dict[str, Path] = field(default_factory=dict)


def load_dataset(x_path: Path, y_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the feature matrix and target vector from disk."""
    if not x_path.exists():
        raise FileNotFoundError(f"Missing input file: {x_path}")
    if not y_path.exists():
        raise FileNotFoundError(f"Missing input file: {y_path}")

    x = pd.read_csv(x_path)
    y_frame = pd.read_csv(y_path)

    if y_frame.shape[1] != 1:
        raise ValueError(f"Expected a single target column in {y_path}")

    y = y_frame.iloc[:, 0]
    return x, y


def split_dataset(x: pd.DataFrame, y: pd.Series) -> SplitResult:
    """Perform a stratified 80/20 train/test split."""
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return SplitResult(
        x=x, y=y, x_train=x_train, x_test=x_test, y_train=y_train, y_test=y_test
    )


def write_split_outputs(result: SplitResult, output_dir: Path) -> dict[str, Path]:
    """Write split datasets to CSV and record their output paths."""
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "X_train": output_dir / "X_train.csv",
        "X_test": output_dir / "X_test.csv",
        "y_train": output_dir / "y_train.csv",
        "y_test": output_dir / "y_test.csv",
    }

    result.x_train.to_csv(outputs["X_train"], index=False)
    result.x_test.to_csv(outputs["X_test"], index=False)
    result.y_train.to_csv(outputs["y_train"], index=False)
    result.y_test.to_csv(outputs["y_test"], index=False)

    result.output_paths = outputs
    return outputs


def label_distribution(y: pd.Series) -> dict[str, int]:
    """Return counts per label name, defaulting to 0 for absent labels."""
    counts = y.value_counts().to_dict()
    return {name: int(counts.get(label, 0)) for label, name in LABEL_NAMES.items()}


def run_validations(result: SplitResult) -> dict[str, bool]:
    """Run all programmatic validation checks and return PASS/FAIL flags."""
    row_count_ok = len(result.x_train) + len(result.x_test) == len(result.x)
    target_count_ok = len(result.y_train) + len(result.y_test) == len(result.y)

    feature_count_ok = (
        result.x_train.shape[1] == result.x.shape[1]
        and result.x_test.shape[1] == result.x.shape[1]
    )

    no_missing_values = (
        not result.x_train.isnull().values.any()
        and not result.x_test.isnull().values.any()
        and not result.y_train.isnull().values.any()
        and not result.y_test.isnull().values.any()
    )

    
    stratification_ok = _stratification_preserved(result.y, result.y_train, result.y_test)

    files_written_ok = all(path.exists() for path in result.output_paths.values())

    return {
        "Row count preservation": row_count_ok,
        "Target count preservation": target_count_ok,
        "Feature count preservation": feature_count_ok,
        "No missing values": no_missing_values,
        "Stratification preserved": stratification_ok,
        "Output files generated": files_written_ok,
    }


def _stratification_preserved(
    y: pd.Series, y_train: pd.Series, y_test: pd.Series
) -> bool:
    """Check that each class's train/test counts match the expected split."""
    for label in y.unique():
        total = int((y == label).sum())
        expected_test = round(total * TEST_SIZE)
        expected_train = total - expected_test

        actual_train = int((y_train == label).sum())
        actual_test = int((y_test == label).sum())

        if actual_train != expected_train or actual_test != expected_test:
            return False
    return True


def build_report(result: SplitResult, validations: dict[str, bool]) -> str:
    """Assemble the Markdown report content from execution results."""
    before = label_distribution(result.y)
    train_dist = label_distribution(result.y_train)
    test_dist = label_distribution(result.y_test)

    total = len(result.y)
    train_total = len(result.y_train)
    test_total = len(result.y_test)

    sections = [
        "# Train/Test Split Report",
        "",
        f"**Generated:** {pd.Timestamp.now():%Y-%m-%d %H:%M:%S}",
        "",
        "---",
        "",
        "## 1  Input Files",
        "",
        "| File | Path | Rows |",
        "|------|------|------|",
        f"| X | `{X_INPUT_PATH.relative_to(PROJECT_ROOT)}` | {result.x.shape[0]} |",
        f"| y | `{Y_INPUT_PATH.relative_to(PROJECT_ROOT)}` | {result.y.shape[0]} |",
        "",
        "---",
        "",
        "## 2  Split Configuration",
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| test_size | {TEST_SIZE} |",
        f"| random_state | {RANDOM_STATE} |",
        "| stratify | y |",
        "",
        "---",
        "",
        "## 3  Dataset Shapes",
        "",
        "| Dataset | Shape |",
        "|---------|-------|",
        f"| X | {result.x.shape} |",
        f"| y | {result.y.shape} |",
        f"| X_train | {result.x_train.shape} |",
        f"| X_test | {result.x_test.shape} |",
        f"| y_train | {result.y_train.shape} |",
        f"| y_test | {result.y_test.shape} |",
        "",
        "---",
        "",
        "## 4  Label Distribution Before Split",
        "",
        "| Class | Count | Percentage |",
        "|-------|-------|------------|",
        f"| real | {before['real']} | {before['real'] / total:.1%} |",
        f"| ai | {before['ai']} | {before['ai'] / total:.1%} |",
        f"| **total** | **{total}** | 100.0% |",
        "",
        "---",
        "",
        "## 5  Label Distribution After Split",
        "",
        "### Training",
        "",
        "| Class | Count | Percentage |",
        "|-------|-------|------------|",
        f"| real | {train_dist['real']} | {train_dist['real'] / train_total:.1%} |",
        f"| ai | {train_dist['ai']} | {train_dist['ai'] / train_total:.1%} |",
        f"| **total** | **{train_total}** | 100.0% |",
        "",
        "### Testing",
        "",
        "| Class | Count | Percentage |",
        "|-------|-------|------------|",
        f"| real | {test_dist['real']} | {test_dist['real'] / test_total:.1%} |",
        f"| ai | {test_dist['ai']} | {test_dist['ai'] / test_total:.1%} |",
        f"| **total** | **{test_total}** | 100.0% |",
        "",
        "---",
        "",
        "## 6  Validation Results",
        "",
        "| Check | Status |",
        "|-------|--------|",
    ]

    for check_name, passed in validations.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        sections.append(f"| {check_name} | {status} |")

    sections += [
        "",
        "---",
        "",
        "## 7  Output Files",
        "",
        "| File | Path |",
        "|------|------|",
    ]
    for name, path in result.output_paths.items():
        sections.append(f"| {name}.csv | `{path.relative_to(PROJECT_ROOT)}` |")

    all_passed = all(validations.values())
    readiness = (
        "All validation checks passed. The training and testing datasets "
        "preserve the original feature set, contain no missing values, and "
        "maintain the original class balance through stratified sampling. "
        "These datasets are ready for baseline model development and "
        "evaluation."
        if all_passed
        else "One or more validation checks failed. Review the validation "
        "table above before proceeding to model development."
    )

    sections += [
        "",
        "---",
        "",
        "## 8  Readiness Assessment",
        "",
        readiness,
        "",
    ]

    return "\n".join(sections)


def write_report(content: str, report_path: Path) -> None:
    """Write the report content to disk, creating parent directories."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(content, encoding="utf-8")


def main() -> None:
    x, y = load_dataset(X_INPUT_PATH, Y_INPUT_PATH)
    result = split_dataset(x, y)
    write_split_outputs(result, SPLITS_DIR)

    validations = run_validations(result)
    report_content = build_report(result, validations)
    write_report(report_content, REPORTS_DIR / "train_test_split_report.md")

    failed_checks = [name for name, passed in validations.items() if not passed]
    if failed_checks:
        raise RuntimeError(f"Validation failed: {', '.join(failed_checks)}")

    print("Train/test split complete.")
    print(f"X_train: {result.x_train.shape}, X_test: {result.x_test.shape}")
    print(f"y_train: {result.y_train.shape}, y_test: {result.y_test.shape}")
    print(f"Report written to {REPORTS_DIR / 'train_test_split_report.md'}")


if __name__ == "__main__":
    main()
