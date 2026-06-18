"""Train baseline classifiers for AI-generated vs. real image detection.

Loads the pre-built train/test split, trains Logistic Regression, Random
Forest, and XGBoost classifiers on identical data, evaluates them with a
shared metric set, persists the trained models, and generates a dynamic
Markdown evaluation report.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

X_TRAIN_PATH = SPLITS_DIR / "X_train.csv"
X_TEST_PATH = SPLITS_DIR / "X_test.csv"
Y_TRAIN_PATH = SPLITS_DIR / "y_train.csv"
Y_TEST_PATH = SPLITS_DIR / "y_test.csv"

EXPECTED_FEATURE_COUNT = 45
TOP_N_FEATURES = 10
RANDOM_STATE = 42

# Selection strategy is documented here so the report and the code stay in
# sync: rank by F1 first (balances precision/recall on a balanced dataset),
# then ROC-AUC, then accuracy, to resolve ties deterministically.
RANKING_METRICS = ("f1", "roc_auc", "accuracy")


@dataclass
class Dataset:
    """Container for the loaded train/test split."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


@dataclass
class ModelResult:
    """Container for a trained model and its evaluation artifacts."""

    name: str
    file_name: str
    estimator: Pipeline | RandomForestClassifier | XGBClassifier
    hyperparameters: dict[str, object]
    metrics: dict[str, float]
    confusion: list[list[int]]
    feature_importance: list[tuple[str, float]] | None = None


def load_dataset(
    x_train_path: Path, x_test_path: Path, y_train_path: Path, y_test_path: Path
) -> Dataset:
    """Load the authoritative train/test split from disk."""
    for path in (x_train_path, x_test_path, y_train_path, y_test_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing required input file: {path}")

    x_train = pd.read_csv(x_train_path)
    x_test = pd.read_csv(x_test_path)
    y_train = pd.read_csv(y_train_path).iloc[:, 0]
    y_test = pd.read_csv(y_test_path).iloc[:, 0]

    return Dataset(x_train=x_train, x_test=x_test, y_train=y_train, y_test=y_test)


def validate_dataset(dataset: Dataset) -> dict[str, bool]:
    """Run pre-training validation checks on the loaded split."""
    train_loaded = len(dataset.x_train) > 0 and len(dataset.y_train) > 0
    test_loaded = len(dataset.x_test) > 0 and len(dataset.y_test) > 0

    feature_count_ok = (
        dataset.x_train.shape[1] == EXPECTED_FEATURE_COUNT
        and dataset.x_test.shape[1] == EXPECTED_FEATURE_COUNT
    )

    no_missing_values = (
        not dataset.x_train.isnull().values.any()
        and not dataset.x_test.isnull().values.any()
        and not dataset.y_train.isnull().values.any()
        and not dataset.y_test.isnull().values.any()
    )

    return {
        "Training data loaded": train_loaded,
        "Testing data loaded": test_loaded,
        "Expected feature count (45)": feature_count_ok,
        "No missing values": no_missing_values,
    }


def build_model_specs() -> dict[str, tuple[object, dict[str, object]]]:
    """Define the three baseline models and the hyperparameters to report."""
    logistic_regression = Pipeline(
        [("scaler", StandardScaler()), ("model", LogisticRegression())]
    )

    random_forest = RandomForestClassifier(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    )

    xgboost_model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        random_state=RANDOM_STATE,
    )

    return {
        "Logistic Regression": (
            logistic_regression,
            {
                "scaler": "StandardScaler",
                "model": "LogisticRegression (default parameters)",
            },
        ),
        "Random Forest": (
            random_forest,
            {"n_estimators": 300, "random_state": RANDOM_STATE, "n_jobs": -1},
        ),
        "XGBoost": (
            xgboost_model,
            {
                "n_estimators": 300,
                "max_depth": 6,
                "learning_rate": 0.05,
                "random_state": RANDOM_STATE,
            },
        ),
    }


def compute_metrics(y_true: pd.Series, y_pred, y_proba) -> dict[str, float]:
    """Compute the shared evaluation metric set for a single model."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def extract_feature_importance(
    estimator, feature_names: list[str], top_n: int = TOP_N_FEATURES
) -> list[tuple[str, float]]:
    """Return the top-N (feature, importance) pairs sorted by importance."""
    importances = estimator.feature_importances_
    if len(importances) != len(feature_names):
        raise ValueError(
            "Feature importance length does not match feature count: "
            f"{len(importances)} != {len(feature_names)}"
        )

    ranked = sorted(zip(feature_names, importances), key=lambda pair: pair[1], reverse=True)
    return ranked[:top_n]


def train_and_evaluate(
    name: str,
    file_name: str,
    estimator,
    hyperparameters: dict[str, object],
    dataset: Dataset,
    feature_names: list[str],
    supports_importance: bool,
) -> ModelResult:
    """Fit a model, evaluate it on the test set, and collect its artifacts."""
    estimator.fit(dataset.x_train, dataset.y_train)

    y_pred = estimator.predict(dataset.x_test)
    y_proba = estimator.predict_proba(dataset.x_test)[:, 1]

    metrics = compute_metrics(dataset.y_test, y_pred, y_proba)
    confusion = confusion_matrix(dataset.y_test, y_pred).tolist()

    feature_importance = None
    if supports_importance:
        feature_importance = extract_feature_importance(estimator, feature_names)

    return ModelResult(
        name=name,
        file_name=file_name,
        estimator=estimator,
        hyperparameters=hyperparameters,
        metrics=metrics,
        confusion=confusion,
        feature_importance=feature_importance,
    )


def save_model(result: ModelResult, models_dir: Path) -> Path:
    """Persist a trained model with joblib and return its output path."""
    models_dir.mkdir(parents=True, exist_ok=True)
    output_path = models_dir / result.file_name
    joblib.dump(result.estimator, output_path)
    return output_path


def select_best_model(results: list[ModelResult]) -> ModelResult:
    """Pick the strongest model using the documented ranking metrics."""
    def ranking_key(result: ModelResult) -> tuple[float, ...]:
        return tuple(result.metrics[metric] for metric in RANKING_METRICS)

    return max(results, key=ranking_key)


def format_confusion_matrix(matrix: list[list[int]]) -> str:
    """Render a 2x2 confusion matrix as a Markdown table."""
    (tn, fp), (fn, tp) = matrix
    return (
        "| | Predicted Real | Predicted AI |\n"
        "|---|---|---|\n"
        f"| Actual Real | {tn} | {fp} |\n"
        f"| Actual AI | {fn} | {tp} |"
    )


def format_feature_importance(ranked: list[tuple[str, float]]) -> str:
    """Render a top-N feature importance table as Markdown."""
    lines = ["| Rank | Feature | Importance |", "|---|---|---|"]
    for rank, (feature, importance) in enumerate(ranked, start=1):
        lines.append(f"| {rank} | `{feature}` | {importance:.4f} |")
    return "\n".join(lines)


def build_validation_section(
    pre_training: dict[str, bool], post_training: dict[str, bool]
) -> list[str]:
    """Render the validation checklist covering all pipeline stages."""
    lines = ["## Validation Results", "", "| Check | Status |", "|---|---|"]
    for check, passed in {**pre_training, **post_training}.items():
        status = "PASS" if passed else "FAIL"
        lines.append(f"| {check} | {status} |")
    return lines


def build_report(
    dataset: Dataset,
    results: list[ModelResult],
    best_model: ModelResult,
    validations: dict[str, bool],
    saved_paths: dict[str, Path],
) -> str:
    """Assemble the full Markdown training report from execution results."""
    sections: list[str] = [
        "# Model Training Report",
        "",
        f"**Generated:** {pd.Timestamp.now():%Y-%m-%d %H:%M:%S}",
        "",
        "---",
        "",
        "## 1  Dataset Summary",
        "",
        "| Input File | Path | Shape |",
        "|---|---|---|",
        f"| X_train | `{X_TRAIN_PATH.relative_to(PROJECT_ROOT)}` | {dataset.x_train.shape} |",
        f"| X_test | `{X_TEST_PATH.relative_to(PROJECT_ROOT)}` | {dataset.x_test.shape} |",
        f"| y_train | `{Y_TRAIN_PATH.relative_to(PROJECT_ROOT)}` | {dataset.y_train.shape} |",
        f"| y_test | `{Y_TEST_PATH.relative_to(PROJECT_ROOT)}` | {dataset.y_test.shape} |",
        "",
        f"Feature count: {dataset.x_train.shape[1]}",
        "",
        "---",
        "",
        "## 2  Models Trained",
        "",
        "1. Logistic Regression (scaled linear baseline)",
        "2. Random Forest (bagged ensemble of decision trees)",
        "3. XGBoost (gradient-boosted decision trees)",
        "",
        "---",
        "",
        "## 3  Hyperparameters",
        "",
    ]

    for result in results:
        sections.append(f"### {result.name}")
        sections.append("")
        sections.append("| Parameter | Value |")
        sections.append("|---|---|")
        for key, value in result.hyperparameters.items():
            sections.append(f"| {key} | {value} |")
        sections.append("")

    sections += [
        "---",
        "",
        "## 4  Evaluation Results",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        m = result.metrics
        sections.append(
            f"| {result.name} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} |"
        )

    sections += ["", "---", "", "## 5  Confusion Matrices", ""]
    for result in results:
        sections.append(f"### {result.name}")
        sections.append("")
        sections.append(format_confusion_matrix(result.confusion))
        sections.append("")

    sections += ["---", "", "## 6  Feature Importance", ""]
    for result in results:
        if result.feature_importance is None:
            continue
        sections.append(f"### {result.name} — Top {TOP_N_FEATURES} Features")
        sections.append("")
        sections.append(format_feature_importance(result.feature_importance))
        sections.append("")

    sections += [
        "---",
        "",
        "## 7  Best Model",
        "",
        "**Selection strategy:** models are ranked by test-set F1 score "
        "first (the most balanced measure of precision and recall on this "
        "evenly split dataset), with ROC-AUC and then accuracy used as "
        "tie-breakers.",
        "",
        f"**Selected model:** {best_model.name}",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        sections.append(f"| {metric} | {best_model.metrics[metric]:.4f} |")

    sections += ["", "---", "", "## 8  Output Files", "", "| File | Path |", "|---|---|"]
    for result in results:
        sections.append(f"| {result.file_name} | `{saved_paths[result.name].relative_to(PROJECT_ROOT)}` |")
    sections.append(
        f"| model_training_report.md | `{(REPORTS_DIR / 'model_training_report.md').relative_to(PROJECT_ROOT)}` |"
    )

    sections += ["", "---", ""]
    sections += build_validation_section(validations, _post_training_checks(results, saved_paths))

    all_passed = all(validations.values()) and all(
        _post_training_checks(results, saved_paths).values()
    )
    readiness = (
        "All validation checks passed. Baseline models have been trained, "
        "evaluated on identical held-out data, and persisted successfully. "
        "The project is ready for hyperparameter tuning on the strongest "
        "candidate model, or for final model selection if performance is "
        "already satisfactory."
        if all_passed
        else "One or more validation checks failed. Review the validation "
        "table above before proceeding to hyperparameter tuning or final "
        "model selection."
    )

    sections += ["", "---", "", "## 9  Readiness Assessment", "", readiness, ""]

    return "\n".join(sections)


def _post_training_checks(
    results: list[ModelResult], saved_paths: dict[str, Path]
) -> dict[str, bool]:
    """Validate post-training artifacts: saved models, metrics, importances."""
    models_saved = all(saved_paths[result.name].exists() for result in results)

    metrics_ok = all(
        all(pd.notna(value) for value in result.metrics.values()) for result in results
    )

    importance_ok = all(
        result.feature_importance is not None and len(result.feature_importance) == TOP_N_FEATURES
        for result in results
        if result.name in ("Random Forest", "XGBoost")
    )

    return {
        "Models saved successfully": models_saved,
        "Metrics generated successfully": metrics_ok,
        "Feature importance extraction successful": importance_ok,
    }


def write_report(content: str, report_path: Path) -> None:
    """Write the report content to disk, creating parent directories."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(content, encoding="utf-8")


def main() -> None:
    dataset = load_dataset(X_TRAIN_PATH, X_TEST_PATH, Y_TRAIN_PATH, Y_TEST_PATH)

    pre_training_validations = validate_dataset(dataset)
    failed_pre = [name for name, ok in pre_training_validations.items() if not ok]
    if failed_pre:
        raise RuntimeError(f"Pre-training validation failed: {', '.join(failed_pre)}")

    feature_names = list(dataset.x_train.columns)
    model_specs = build_model_specs()

    results: list[ModelResult] = []
    for name, (estimator, hyperparameters) in model_specs.items():
        file_name = name.lower().replace(" ", "_") + ".joblib"
        supports_importance = name in ("Random Forest", "XGBoost")
        result = train_and_evaluate(
            name, file_name, estimator, hyperparameters, dataset, feature_names, supports_importance
        )
        results.append(result)

    saved_paths = {result.name: save_model(result, MODELS_DIR) for result in results}

    best_model = select_best_model(results)

    report_content = build_report(
        dataset, results, best_model, pre_training_validations, saved_paths
    )
    write_report(report_content, REPORTS_DIR / "model_training_report.md")

    post_training = _post_training_checks(results, saved_paths)
    failed_post = [name for name, ok in post_training.items() if not ok]
    if failed_post:
        raise RuntimeError(f"Post-training validation failed: {', '.join(failed_post)}")

    print("Model training complete.")
    for result in results:
        print(f"{result.name}: F1={result.metrics['f1']:.4f}, ROC-AUC={result.metrics['roc_auc']:.4f}")
    print(f"Best model: {best_model.name}")
    print(f"Report written to {REPORTS_DIR / 'model_training_report.md'}")


if __name__ == "__main__":
    main()
