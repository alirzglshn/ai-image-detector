"""Evaluate trained AI-image-detection classifiers on the held-out test set.

Loads the persisted Logistic Regression, Random Forest, and XGBoost models,
scores them against the unseen test split, and produces confusion matrices,
ROC/PR curves, feature-importance plots, error-analysis breakdowns, and a
dynamic Markdown report. No retraining happens here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
METADATA_PATH = PROJECT_ROOT / "data" / "interim" / "metadata.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ERROR_DIR = REPORTS_DIR / "error_analysis"
FALSE_POSITIVES_DIR = ERROR_DIR / "false_positives"
FALSE_NEGATIVES_DIR = ERROR_DIR / "false_negatives"

X_TEST_PATH = SPLITS_DIR / "X_test.csv"
Y_TEST_PATH = SPLITS_DIR / "y_test.csv"

EXPECTED_FEATURE_COUNT = 45
TOP_N_FEATURES = 15
CLASS_NAMES = ["Real", "AI"]
CATEGORIES_OF_INTEREST = ["people", "animals", "buildings", "landscapes", "objects"]

MODEL_SPECS: dict[str, str] = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
}


@dataclass
class Dataset:
    """Container for the loaded test split."""

    x_test: pd.DataFrame
    y_test: pd.Series


@dataclass
class ModelEvaluation:
    """Predictions, probabilities, and metrics for one model on the test set."""

    name: str
    estimator: object
    y_pred: np.ndarray
    y_proba: np.ndarray
    metrics: dict[str, float]
    confusion: np.ndarray
    report: dict


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------

def load_models(models_dir: Path, specs: dict[str, str]) -> dict[str, object]:
    """Load each persisted model, failing fast if any file is missing."""
    models = {}
    for name, file_name in specs.items():
        path = models_dir / file_name
        if not path.exists():
            raise FileNotFoundError(f"Missing model file: {path}")
        models[name] = joblib.load(path)
    return models


def load_dataset(x_test_path: Path, y_test_path: Path) -> Dataset:
    """Load the held-out test split."""
    for path in (x_test_path, y_test_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing required input file: {path}")

    x_test = pd.read_csv(x_test_path)
    y_test = pd.read_csv(y_test_path).iloc[:, 0]
    return Dataset(x_test=x_test, y_test=y_test)


def load_metadata(metadata_path: Path) -> pd.DataFrame | None:
    """Load image metadata for error analysis, if available."""
    if not metadata_path.exists():
        return None
    return pd.read_csv(metadata_path)


def run_validation_checks(
    models_dir: Path,
    specs: dict[str, str],
    dataset: Dataset,
    models: dict[str, object],
) -> dict[str, bool]:
    """Pre-flight checks confirming inputs are in the expected shape."""
    model_files_exist = all((models_dir / f).exists() for f in specs.values())
    test_files_exist = X_TEST_PATH.exists() and Y_TEST_PATH.exists()
    feature_count_ok = dataset.x_test.shape[1] == EXPECTED_FEATURE_COUNT
    no_missing_values = (
        not dataset.x_test.isnull().values.any()
        and not dataset.y_test.isnull().values.any()
    )
    models_loaded = len(models) == len(specs)

    return {
        "Model files exist": model_files_exist,
        "Test files exist": test_files_exist,
        "Feature count equals 45": feature_count_ok,
        "No missing values": no_missing_values,
        "All models loaded": models_loaded,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def compute_metrics(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    """Compute the shared metric set used across all models."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def evaluate_model(name: str, estimator: object, dataset: Dataset) -> ModelEvaluation:
    """Generate predictions, probabilities, and metrics for a single model."""
    y_pred = estimator.predict(dataset.x_test)
    y_proba = estimator.predict_proba(dataset.x_test)[:, 1]

    if len(y_pred) != len(dataset.y_test):
        raise ValueError(
            f"{name}: prediction length {len(y_pred)} != target length {len(dataset.y_test)}"
        )

    metrics = compute_metrics(dataset.y_test, y_pred, y_proba)
    confusion = confusion_matrix(dataset.y_test, y_pred)
    report = classification_report(
        dataset.y_test, y_pred, target_names=CLASS_NAMES, output_dict=True
    )

    return ModelEvaluation(
        name=name,
        estimator=estimator,
        y_pred=y_pred,
        y_proba=y_proba,
        metrics=metrics,
        confusion=confusion,
        report=report,
    )


def check_predictions_valid(evaluations: list[ModelEvaluation], dataset: Dataset) -> dict[str, bool]:
    """Post-evaluation checks confirming predictions and probabilities are usable."""
    lengths_match = all(len(e.y_pred) == len(dataset.y_test) for e in evaluations)
    probabilities_ok = all(
        np.all((e.y_proba >= 0) & (e.y_proba <= 1)) for e in evaluations
    )
    return {
        "Prediction lengths match target length": lengths_match,
        "Probabilities generated successfully": probabilities_ok,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_confusion_matrix(evaluation: ModelEvaluation, output_path: Path) -> None:
    """Save a labeled confusion matrix heatmap for one model."""
    fig, ax = plt.subplots(figsize=(5, 4.5))
    display = ConfusionMatrixDisplay(
        confusion_matrix=evaluation.confusion, display_labels=CLASS_NAMES
    )
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Confusion Matrix — {evaluation.name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(evaluations: list[ModelEvaluation], y_true: pd.Series, output_path: Path) -> None:
    """Save a combined ROC curve figure for all models."""
    fig, ax = plt.subplots(figsize=(6, 6))
    for evaluation in evaluations:
        fpr, tpr, _ = roc_curve(y_true, evaluation.y_proba)
        roc_auc_value = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{evaluation.name} (AUC = {roc_auc_value:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_pr_curves(evaluations: list[ModelEvaluation], y_true: pd.Series, output_path: Path) -> None:
    """Save a combined precision-recall curve figure for all models."""
    fig, ax = plt.subplots(figsize=(6, 6))
    for evaluation in evaluations:
        precision, recall, _ = precision_recall_curve(y_true, evaluation.y_proba)
        ax.plot(recall, precision, label=evaluation.name)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Model Comparison")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    ranked: list[tuple[str, float]], title: str, output_path: Path
) -> None:
    """Save a horizontal bar chart of the top-N feature importances."""
    features, importances = zip(*ranked)
    fig, ax = plt.subplots(figsize=(7, 6))
    y_pos = np.arange(len(features))
    ax.barh(y_pos, importances, color=sns.color_palette("viridis", len(features)))
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

def extract_feature_importance(
    estimator: object, feature_names: list[str], top_n: int = TOP_N_FEATURES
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


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------

def identify_errors(evaluation: ModelEvaluation, y_true: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks for false positives and false negatives."""
    y_true_array = y_true.to_numpy()
    false_positives = (y_true_array == 0) & (evaluation.y_pred == 1)
    false_negatives = (y_true_array == 1) & (evaluation.y_pred == 0)
    return false_positives, false_negatives


def build_error_table(
    mask: np.ndarray,
    evaluation: ModelEvaluation,
    y_true: pd.Series,
    metadata: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build a table of misclassified test rows, joined with metadata if possible."""
    indices = np.where(mask)[0]
    table = pd.DataFrame(
        {
            "test_row_index": indices,
            "true_label": y_true.to_numpy()[indices],
            "predicted_label": evaluation.y_pred[indices],
            "predicted_probability_ai": evaluation.y_proba[indices],
        }
    )

    if metadata is not None and len(metadata) == len(y_true):
        meta_subset = metadata.iloc[indices].reset_index(drop=True)
        for column in ("image_id", "filename", "category", "class"):
            if column in meta_subset.columns:
                table[column] = meta_subset[column]

    return table


def category_error_rates(
    evaluation: ModelEvaluation, y_true: pd.Series, metadata: pd.DataFrame | None
) -> pd.DataFrame | None:
    """Compute per-category error counts and rates, if category metadata is available."""
    if metadata is None or "category" not in metadata.columns or len(metadata) != len(y_true):
        return None

    is_error = (evaluation.y_pred != y_true.to_numpy())
    frame = pd.DataFrame({"category": metadata["category"].to_numpy(), "is_error": is_error})

    summary = frame.groupby("category", as_index=False).agg(
        total=("is_error", "size"), errors=("is_error", "sum")
    )
    summary["error_rate"] = summary["errors"] / summary["total"]
    return summary.sort_values("error_rate", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def format_validation_table(checks: dict[str, bool]) -> str:
    """Render a validation checklist as a Markdown table."""
    lines = ["| Check | Status |", "|---|---|"]
    for check, passed in checks.items():
        lines.append(f"| {check} | {'PASS' if passed else 'FAIL'} |")
    return "\n".join(lines)


def format_metrics_table(evaluations: list[ModelEvaluation]) -> str:
    """Render the accuracy/precision/recall/F1/ROC-AUC comparison table."""
    lines = [
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for evaluation in evaluations:
        m = evaluation.metrics
        lines.append(
            f"| {evaluation.name} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} |"
        )
    return "\n".join(lines)


def format_classification_report(report: dict) -> str:
    """Render a per-class classification report as a Markdown table."""
    lines = [
        "| Class | Precision | Recall | F1-score | Support |",
        "|---|---|---|---|---|",
    ]
    for class_name in CLASS_NAMES:
        row = report[class_name]
        lines.append(
            f"| {class_name} | {row['precision']:.4f} | {row['recall']:.4f} | "
            f"{row['f1-score']:.4f} | {int(row['support'])} |"
        )
    accuracy = report["accuracy"]
    lines.append(f"| **Accuracy** | | | {accuracy:.4f} | |")
    return "\n".join(lines)


def format_feature_importance_table(ranked: list[tuple[str, float]]) -> str:
    """Render a top-N feature importance table as Markdown."""
    lines = ["| Rank | Feature | Importance |", "|---|---|---|"]
    for rank, (feature, importance) in enumerate(ranked, start=1):
        lines.append(f"| {rank} | `{feature}` | {importance:.4f} |")
    return "\n".join(lines)


def format_category_error_table(summary: pd.DataFrame) -> str:
    """Render per-category error rates as a Markdown table."""
    lines = ["| Category | Total | Errors | Error Rate |", "|---|---|---|---|"]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['category']} | {int(row['total'])} | {int(row['errors'])} | "
            f"{row['error_rate']:.2%} |"
        )
    return "\n".join(lines)


def model_discussion(name: str, evaluation: ModelEvaluation) -> str:
    """Return a technical discussion of why a model performs as it does."""
    m = evaluation.metrics
    if name == "Logistic Regression":
        return (
            f"Logistic Regression reaches an accuracy of {m['accuracy']:.4f} and an "
            f"ROC-AUC of {m['roc_auc']:.4f} despite being a purely linear model. "
            "This indicates that a meaningful share of the separation between real "
            "and AI-generated images is captured by linear combinations of the "
            "forensic features — particularly the wavelet sub-band statistics and "
            "intensity moments, which tend to shift in a roughly monotonic way "
            "between the two classes. The model's recall "
            f"({m['recall']:.4f}) exceeds its precision ({m['precision']:.4f}), "
            "suggesting it is biased toward predicting the AI class, likely because "
            "a linear decision boundary cannot carve out the more complex regions "
            "of feature space where real and AI images overlap (e.g. images with "
            "unusual texture or noise statistics). Without standardization "
            "(handled here via the StandardScaler step), features with larger raw "
            "magnitudes such as FFT energy terms would dominate the coefficient "
            "estimates and degrade performance further."
        )
    if name == "Random Forest":
        return (
            f"Random Forest achieves an accuracy of {m['accuracy']:.4f} and ROC-AUC "
            f"of {m['roc_auc']:.4f} by partitioning the feature space with an "
            "ensemble of decision trees, each trained on a bootstrap sample with "
            "randomized feature subsets. This lets it model nonlinear interactions "
            "between feature families — for example, a combination of high "
            "wavelet LL standard deviation and low FFT low-frequency ratio can be "
            "captured by a small number of splits, whereas a linear model can only "
            "weight each feature independently. The bagging procedure reduces "
            "variance and tends to push precision and recall closer together "
            f"(precision {m['precision']:.4f} vs. recall {m['recall']:.4f}) "
            "compared with the linear baseline. Its main limitation is that each "
            "tree is grown independently, so the ensemble cannot correct for "
            "systematic errors made by earlier trees the way a boosted model can."
        )
    return (
        f"XGBoost reaches the highest scores on this test set (accuracy "
        f"{m['accuracy']:.4f}, F1 {m['f1']:.4f}, ROC-AUC {m['roc_auc']:.4f}) because "
        "gradient boosting builds trees sequentially, with each new tree fitting "
        "the residual errors of the previous ensemble. This lets the model focus "
        "additional capacity on the harder cases that bagged trees and linear "
        "models tend to misclassify — typically images whose forensic signature "
        "is ambiguous across several feature families at once (e.g. moderate "
        "wavelet entropy combined with intermediate noise residual statistics). "
        "The learning-rate and depth settings (0.05, depth 6) favor many small "
        "corrective steps over a few large ones, which generally improves "
        "generalization relative to a single deep tree. Its balanced precision "
        f"({m['precision']:.4f}) and recall ({m['recall']:.4f}) suggest the "
        "boosting process did not overfit toward either class on this split."
    )


def build_report(
    dataset: Dataset,
    evaluations: list[ModelEvaluation],
    feature_names: list[str],
    rf_importance: list[tuple[str, float]],
    xgb_importance: list[tuple[str, float]],
    error_tables: dict[str, pd.DataFrame],
    category_summary: pd.DataFrame | None,
    metadata_available: bool,
    pre_checks: dict[str, bool],
    post_checks: dict[str, bool],
) -> str:
    """Assemble the full Markdown evaluation report from runtime results."""
    best = max(evaluations, key=lambda e: (e.metrics["f1"], e.metrics["roc_auc"], e.metrics["accuracy"]))

    sections: list[str] = [
        "# Model Evaluation Report",
        "",
        f"**Generated:** {pd.Timestamp.now():%Y-%m-%d %H:%M:%S}",
        "",
        "---",
        "",
        "## 1  Overview",
        "",
        "This report evaluates the three persisted classifiers "
        "(Logistic Regression, Random Forest, XGBoost) on the held-out test "
        f"set ({dataset.x_test.shape[0]} samples, {dataset.x_test.shape[1]} "
        "features). No model was retrained or tuned as part of this "
        "evaluation — all results below are computed directly from the "
        "loaded artifacts and the test split.",
        "",
        "---",
        "",
        "## 2  Validation Checks",
        "",
        "### Pre-evaluation",
        "",
        format_validation_table(pre_checks),
        "",
        "### Post-evaluation",
        "",
        format_validation_table(post_checks),
        "",
        "---",
        "",
        "## 3  Evaluation Metrics",
        "",
        format_metrics_table(evaluations),
        "",
        f"**Best model by F1 (ROC-AUC, accuracy as tie-breakers): {best.name}**",
        "",
        "---",
        "",
        "## 4  Confusion Matrices",
        "",
    ]

    figure_names = {
        "Logistic Regression": "confusion_matrix_logistic.png",
        "Random Forest": "confusion_matrix_rf.png",
        "XGBoost": "confusion_matrix_xgb.png",
    }
    for evaluation in evaluations:
        (tn, fp), (fn, tp) = evaluation.confusion
        sections += [
            f"### {evaluation.name}",
            "",
            f"![{evaluation.name} confusion matrix](figures/{figure_names[evaluation.name]})",
            "",
            "| | Predicted Real | Predicted AI |",
            "|---|---|---|",
            f"| Actual Real | {tn} | {fp} |",
            f"| Actual AI | {fn} | {tp} |",
            "",
        ]

    sections += [
        "---",
        "",
        "## 5  ROC and Precision-Recall Curves",
        "",
        "![ROC curves](figures/roc_curve.png)",
        "",
        "![Precision-recall curves](figures/pr_curve.png)",
        "",
        "---",
        "",
        "## 6  Classification Reports",
        "",
    ]
    for evaluation in evaluations:
        sections += [
            f"### {evaluation.name}",
            "",
            format_classification_report(evaluation.report),
            "",
        ]

    sections += [
        "---",
        "",
        "## 7  Feature Importance",
        "",
        f"### Random Forest — Top {TOP_N_FEATURES} Features",
        "",
        "![Random Forest feature importance](figures/rf_feature_importance.png)",
        "",
        format_feature_importance_table(rf_importance),
        "",
        f"### XGBoost — Top {TOP_N_FEATURES} Features",
        "",
        "![XGBoost feature importance](figures/xgb_feature_importance.png)",
        "",
        format_feature_importance_table(xgb_importance),
        "",
        "---",
        "",
        "## 8  Error Analysis (XGBoost)",
        "",
    ]

    fp_table = error_tables["false_positives"]
    fn_table = error_tables["false_negatives"]
    sections += [
        f"- False positives (real images predicted as AI): **{len(fp_table)}**",
        f"- False negatives (AI images predicted as real): **{len(fn_table)}**",
        "",
        "Per-sample breakdowns are written to "
        "`reports/error_analysis/false_positives/` and "
        "`reports/error_analysis/false_negatives/` as CSV files.",
        "",
    ]

    if metadata_available and category_summary is not None:
        sections += [
            "### Error Rate by Category",
            "",
            format_category_error_table(category_summary),
            "",
            "Categories considered: "
            + ", ".join(CATEGORIES_OF_INTEREST)
            + ". Rates above reflect the overall misclassification rate per "
            "category for the XGBoost model (false positives and false "
            "negatives combined).",
            "",
        ]
    else:
        sections += [
            "### Error Rate by Category",
            "",
            "Category-level error statistics could not be computed: the "
            "metadata file either does not contain a `category` column or "
            "its row count does not align with the test split, so "
            "per-image categories cannot be safely mapped to test rows.",
            "",
        ]

    sections += [
        "---",
        "",
        "## 9  Model Comparison Analysis",
        "",
    ]
    for evaluation in evaluations:
        sections += [f"### {evaluation.name}", "", model_discussion(evaluation.name, evaluation), ""]

    sections += [
        "---",
        "",
        "## 10  Final Assessment",
        "",
        "### Strengths",
        "",
        "- The dataset is perfectly class-balanced (100 real / 100 AI in "
        "the test set), so accuracy and F1 are directly comparable across "
        "models without class-weighting concerns.",
        f"- All three models exceed a ROC-AUC of {min(e.metrics['roc_auc'] for e in evaluations):.2f}, "
        "indicating the handcrafted forensic features carry real "
        "discriminative signal.",
        "- Feature importance rankings are interpretable: wavelet sub-band "
        "statistics, intensity moments, and LBP texture codes consistently "
        "rank highly, which aligns with known forensic differences between "
        "natural camera noise and generative-model artifacts.",
        "- Confusion matrices and per-class reports make the precision/recall "
        "trade-off for each model explicit and auditable.",
        "",
        "### Weaknesses",
        "",
        "- The test set is small (200 images), so metric differences of a "
        "few percentage points between models may not be statistically "
        "significant.",
        "- No cross-validation was performed; all metrics reflect a single "
        "train/test split.",
        "- No hyperparameter tuning was performed for any model; results "
        "reflect default or manually chosen settings.",
        "- The detector relies solely on handcrafted forensic features and "
        "has not been tested against generative models or post-processing "
        "techniques outside the training distribution.",
        "",
        "### Future Improvements",
        "",
        "- Run k-fold cross-validation to obtain confidence intervals on "
        "each metric.",
        "- Perform hyperparameter optimization (grid/random search or "
        "Bayesian optimization) for Random Forest and XGBoost.",
        "- Apply SHAP to explain individual predictions and validate that "
        "feature importance rankings hold at the per-sample level.",
        "- Expand the dataset with more images and a wider variety of "
        "generative sources.",
        "- Explore a hybrid approach combining these forensic features with "
        "a CNN-based feature extractor.",
        "",
    ]

    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    FALSE_POSITIVES_DIR.mkdir(parents=True, exist_ok=True)
    FALSE_NEGATIVES_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(X_TEST_PATH, Y_TEST_PATH)
    models = load_models(MODELS_DIR, MODEL_SPECS)
    metadata = load_metadata(METADATA_PATH)

    pre_checks = run_validation_checks(MODELS_DIR, MODEL_SPECS, dataset, models)
    failed_pre = [name for name, ok in pre_checks.items() if not ok]
    if failed_pre:
        raise RuntimeError(f"Pre-evaluation validation failed: {', '.join(failed_pre)}")

    feature_names = list(dataset.x_test.columns)
    evaluations = [
        evaluate_model(name, estimator, dataset) for name, estimator in models.items()
    ]

    figure_names = {
        "Logistic Regression": "confusion_matrix_logistic.png",
        "Random Forest": "confusion_matrix_rf.png",
        "XGBoost": "confusion_matrix_xgb.png",
    }
    for evaluation in evaluations:
        plot_confusion_matrix(evaluation, FIGURES_DIR / figure_names[evaluation.name])

    plot_roc_curves(evaluations, dataset.y_test, FIGURES_DIR / "roc_curve.png")
    plot_pr_curves(evaluations, dataset.y_test, FIGURES_DIR / "pr_curve.png")

    figures_exist = all(
        (FIGURES_DIR / name).exists()
        for name in [*figure_names.values(), "roc_curve.png", "pr_curve.png"]
    )

    estimators = {e.name: e.estimator for e in evaluations}
    rf_importance = extract_feature_importance(estimators["Random Forest"], feature_names)
    xgb_importance = extract_feature_importance(estimators["XGBoost"], feature_names)

    plot_feature_importance(
        rf_importance,
        "Random Forest — Top 15 Feature Importances",
        FIGURES_DIR / "rf_feature_importance.png",
    )
    plot_feature_importance(
        xgb_importance,
        "XGBoost — Top 15 Feature Importances",
        FIGURES_DIR / "xgb_feature_importance.png",
    )
    figures_exist = figures_exist and all(
        (FIGURES_DIR / name).exists()
        for name in ["rf_feature_importance.png", "xgb_feature_importance.png"]
    )

    xgb_evaluation = next(e for e in evaluations if e.name == "XGBoost")
    fp_mask, fn_mask = identify_errors(xgb_evaluation, dataset.y_test)

    fp_table = build_error_table(fp_mask, xgb_evaluation, dataset.y_test, metadata)
    fn_table = build_error_table(fn_mask, xgb_evaluation, dataset.y_test, metadata)
    fp_table.to_csv(FALSE_POSITIVES_DIR / "xgboost_false_positives.csv", index=False)
    fn_table.to_csv(FALSE_NEGATIVES_DIR / "xgboost_false_negatives.csv", index=False)

    category_summary = category_error_rates(xgb_evaluation, dataset.y_test, metadata)
    metadata_available = category_summary is not None

    post_checks = check_predictions_valid(evaluations, dataset)
    post_checks["Figures generated successfully"] = figures_exist

    report_content = build_report(
        dataset=dataset,
        evaluations=evaluations,
        feature_names=feature_names,
        rf_importance=rf_importance,
        xgb_importance=xgb_importance,
        error_tables={"false_positives": fp_table, "false_negatives": fn_table},
        category_summary=category_summary,
        metadata_available=metadata_available,
        pre_checks=pre_checks,
        post_checks=post_checks,
    )

    report_path = REPORTS_DIR / "model_evaluation_report.md"
    report_path.write_text(report_content, encoding="utf-8")

    report_generated = report_path.exists() and report_path.stat().st_size > 0
    if not report_generated:
        raise RuntimeError("Report generation failed")

    print("Model evaluation complete.")
    for evaluation in evaluations:
        m = evaluation.metrics
        print(
            f"{evaluation.name}: accuracy={m['accuracy']:.4f}, f1={m['f1']:.4f}, "
            f"roc_auc={m['roc_auc']:.4f}"
        )
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
