"""Model evaluation metrics, validation threshold tuning, cost analysis, and figures."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LOGGER = logging.getLogger(__name__)
DEFAULT_FIGURES_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"


def recall_at_min_precision(y_true: np.ndarray, y_prob: np.ndarray, min_precision: float) -> float:
    """Return the highest recall achieved while maintaining precision >= min_precision."""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    valid = precision >= min_precision
    if not np.any(valid):
        return 0.0
    return float(np.max(recall[valid]))


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    fn_cost: float,
    fp_cost: float,
) -> Dict[str, float]:
    """Compute imbalance-aware classification and business-cost metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    total_cost = float(fn * fn_cost + fp * fp_cost)
    no_detection_cost = float(np.sum(y_true_arr == 1) * fn_cost)
    net_savings = no_detection_cost - total_cost

    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1_fraud": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0)), 4),
        "recall_at_80_precision": round(recall_at_min_precision(y_true_arr, y_prob_arr, 0.80), 4),
        "recall_at_90_precision": round(recall_at_min_precision(y_true_arr, y_prob_arr, 0.90), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "expected_cost_usd": round(total_cost, 2),
        "net_savings_usd": round(net_savings, 2),
    }


def tune_threshold_on_validation(
    y_val: np.ndarray,
    y_prob_val: np.ndarray,
    fn_cost: float,
    fp_cost: float,
) -> Tuple[float, pd.DataFrame]:
    """Find probability threshold minimizing expected business cost on validation set."""
    grid = np.linspace(0.05, 0.99, 189)
    records: List[Dict[str, float]] = []
    for tau in grid:
        metrics = compute_metrics(y_val, y_prob_val, float(tau), fn_cost, fp_cost)
        records.append(
            {
                "threshold": float(tau),
                "expected_cost_usd": metrics["expected_cost_usd"],
                "net_savings_usd": metrics["net_savings_usd"],
                "f1_macro": metrics["f1_macro"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
            }
        )
    sweep_df = pd.DataFrame(records)
    best_idx = int(sweep_df["expected_cost_usd"].idxmin())
    best_tau = float(sweep_df.loc[best_idx, "threshold"])
    return best_tau, sweep_df


def plot_temporal_split(split_audit: Dict[str, object], out_path: Path) -> None:
    """Plot temporal split sizes, time ranges, and fraud rates cleanly side by side."""
    splits = ["Train\n(0–60%)", "Validation\n(60–80%)", "Test\n(80–100%)"]
    keys = ["train", "val", "test"]
    rows = [split_audit[k]["rows"] for k in keys]  # type: ignore[index]
    rates = [split_audit[k]["fraud_rate_pct"] for k in keys]  # type: ignore[index]
    frauds = [split_audit[k]["frauds"] for k in keys]  # type: ignore[index]
    ranges = [split_audit[k]["time_range_hours"] for k in keys]  # type: ignore[index]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=300)
    colors = ["#1f4e78", "#2e75b6", "#5b9bd5"]
    bars = ax1.bar(splits, rows, color=colors, width=0.52, alpha=0.92)
    ax1.set_title("Chronological Partition Sizes & Time Windows", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Transaction Count", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, max(rows) * 1.24)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, r, f, rng in zip(bars, rows, frauds, ranges):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(rows) * 0.025,
            f"{r:,} txns\n({f} frauds)\n[{rng[0]:.1f}–{rng[1]:.1f} h]",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )

    rate_bars = ax2.bar(splits, rates, color=["#a61c00", "#cc4125", "#e06666"], width=0.52, alpha=0.9)
    ax2.set_title("Fraud Prevalence Across Temporal Windows", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Fraud Prevalence (%)", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, max(rates) * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, rate in zip(rate_bars, rates):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(rates) * 0.03,
            f"{rate:.4f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_pr_and_roc_curves(
    y_test: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Plot Precision-Recall and ROC curves across baseline and candidate models."""
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=300)
    palette = {
        "Heuristic Amount Rule": ("#7f7f7f", ":"),
        "Logistic Regression (Balanced)": ("#d95f02", "--"),
        "Random Forest (Balanced)": ("#2e75b6", "-."),
        "HistGradientBoosting (Balanced)": ("#1b9e77", "-"),
    }

    for name, probs in model_probs.items():
        color, ls = palette.get(name, ("#333333", "-"))
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        ax_pr.plot(rec, prec, color=color, linestyle=ls, linewidth=2.0, label=f"{name} (AP={ap:.3f})")

        fpr, tpr, _ = roc_curve(y_test, probs)
        roc = roc_auc_score(y_test, probs)
        ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2.0, label=f"{name} (AUC={roc:.3f})")

    prevalence = float(np.mean(y_test))
    ax_pr.axhline(prevalence, color="#c00000", linestyle=":", linewidth=1.2, label=f"No-Skill Prior ({prevalence:.4f})")
    ax_pr.set_title("Precision-Recall Curve (Held-Out Test)", fontsize=10.5, fontweight="bold")
    ax_pr.set_xlabel("Recall (Fraud Detection Rate)", fontsize=9.5)
    ax_pr.set_ylabel("Precision", fontsize=9.5)
    ax_pr.set_xlim(0, 1.02)
    ax_pr.set_ylim(0, 1.05)
    ax_pr.grid(alpha=0.3, linestyle="--")
    ax_pr.legend(loc="lower left", fontsize=7.8)

    ax_roc.plot([0, 1], [0, 1], color="#c00000", linestyle=":", linewidth=1.2, label="Random (AUC=0.500)")
    ax_roc.set_title("ROC Curve (Held-Out Test)", fontsize=10.5, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate", fontsize=9.5)
    ax_roc.set_ylabel("True Positive Rate", fontsize=9.5)
    ax_roc.set_xlim(0, 1.0)
    ax_roc.set_ylim(0, 1.02)
    ax_roc.grid(alpha=0.3, linestyle="--")
    ax_roc.legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_threshold_cost_curve(sweep_df: pd.DataFrame, best_tau: float, out_path: Path) -> None:
    """Plot validation threshold sweep vs expected business cost and F1-macro."""
    fig, ax1 = plt.subplots(figsize=(7.5, 4.0), dpi=300)
    ax1.plot(sweep_df["threshold"], sweep_df["expected_cost_usd"], color="#1f4e78", linewidth=2.2, label="Expected Cost (USD)")
    ax1.axvline(best_tau, color="#c00000", linestyle="--", linewidth=1.8, label=f"Optimal $\\tau^*$ = {best_tau:.3f}")
    ax1.set_xlabel("Classification Probability Threshold ($\\tau$)", fontsize=9.5)
    ax1.set_ylabel("Expected Validation Cost (USD)", fontsize=9.5, fontweight="bold", color="#1f4e78")
    ax1.grid(alpha=0.3, linestyle="--")

    ax2 = ax1.twinx()
    ax2.plot(sweep_df["threshold"], sweep_df["f1_macro"], color="#1b9e77", linestyle="-.", linewidth=1.9, label="F1-Macro")
    ax2.set_ylabel("F1-Macro Score", fontsize=9.5, fontweight="bold", color="#1b9e77")
    ax2.set_ylim(0.4, 1.02)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right", fontsize=8.5)
    plt.title("Validation Probability Threshold Tuning vs. Expected Fraud Cost", fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_confusion_matrix_and_importance(
    y_test: np.ndarray,
    y_prob_test: np.ndarray,
    threshold: float,
    feature_names: List[str],
    importances: np.ndarray,
    out_path: Path,
) -> None:
    """Plot test confusion matrix alongside top permutation feature importances."""
    y_pred = (y_prob_test >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    fig, (ax_cm, ax_imp) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    im = ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Pred Legit (0)", "Pred Fraud (1)"], fontsize=9)
    ax_cm.set_yticklabels(["True Legit (0)", "True Fraud (1)"], fontsize=9)
    ax_cm.set_title(f"Test Confusion Matrix ($\\tau^*={threshold:.3f}$)", fontsize=10.5, fontweight="bold")
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            txt_color = "white" if val > cm.max() * 0.5 else "black"
            ax_cm.text(j, i, f"{val:,}", ha="center", va="center", color=txt_color, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    top_idx = np.argsort(importances)[-10:]
    top_names = [feature_names[i] for i in top_idx]
    top_vals = importances[top_idx]
    ax_imp.barh(top_names, top_vals, color="#2e75b6")
    ax_imp.set_title("Top-10 Feature Importances (PR-AUC Permutation)", fontsize=10.5, fontweight="bold")
    ax_imp.set_xlabel("Mean PR-AUC Drop on Permutation", fontsize=9.5)
    ax_imp.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def evaluate_saved_artifacts(artifacts_dir: Path, data_csv: Path, figures_dir: Path = DEFAULT_FIGURES_DIR) -> Dict[str, object]:
    """Re-evaluate saved artifacts on the held-out test split for standalone verification."""
    from src.data_pipeline import MODEL_FEATURES, TARGET_COLUMN, engineer_features, load_raw_data, temporal_train_val_test_split

    metadata = json.loads((artifacts_dir / "model_metadata.json").read_text())
    primary_model = joblib.load(artifacts_dir / "model_pipeline.joblib")
    baseline_model = joblib.load(artifacts_dir / "baseline_pipeline.joblib")

    raw_df = load_raw_data(data_csv)
    feat_df = engineer_features(raw_df)
    _, _, test_df, _ = temporal_train_val_test_split(feat_df)

    X_test = test_df[MODEL_FEATURES]
    y_test = test_df[TARGET_COLUMN].to_numpy()
    fn_cost = float(metadata["cost_config"]["fn_cost_usd"])
    fp_cost = float(metadata["cost_config"]["fp_cost_usd"])
    threshold = float(metadata["optimal_threshold"])

    primary_probs = primary_model.predict_proba(X_test)[:, 1]
    baseline_probs = baseline_model.predict_proba(X_test)[:, 1]

    report = {
        "primary_test_metrics": compute_metrics(y_test, primary_probs, threshold, fn_cost, fp_cost),
        "baseline_test_metrics": compute_metrics(y_test, baseline_probs, 0.50, fn_cost, fp_cost),
    }
    LOGGER.info("Standalone evaluation report: %s", json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    root = Path(__file__).resolve().parents[1]
    evaluate_saved_artifacts(root / "artifacts", root / "data" / "creditcard.csv")
