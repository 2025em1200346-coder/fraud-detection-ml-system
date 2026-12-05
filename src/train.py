"""End-to-end leak-free training, baseline comparison, threshold tuning, and artifact export."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import (  # noqa: E402
    MODEL_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
    engineer_features,
    load_raw_data,
    temporal_train_val_test_split,
)
from src.evaluate import (  # noqa: E402
    compute_metrics,
    plot_confusion_matrix_and_importance,
    plot_pr_and_roc_curves,
    plot_temporal_split,
    plot_threshold_cost_curve,
    tune_threshold_on_validation,
)
from src.fetch_data import fetch_creditcard_dataset  # noqa: E402
from src.monitoring import compute_reference_statistics  # noqa: E402

LOGGER = logging.getLogger(__name__)
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_DATA_CSV = PROJECT_ROOT / "data" / "creditcard.csv"


def heuristic_amount_score(amounts: np.ndarray, p99_train_amount: float) -> np.ndarray:
    """Simple interpretable heuristic baseline scoring scaled transaction amount."""
    clipped = np.clip(amounts, a_min=0.0, a_max=p99_train_amount * 2.0)
    return clipped / (p99_train_amount * 2.0 + 1e-9)


def train_and_export(
    data_csv: Path = DEFAULT_DATA_CSV,
    artifacts_dir: Path = ARTIFACTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    fp_cost_usd: float = 10.0,
) -> Dict[str, object]:
    """Run leak-free splitting, train baseline + candidate models, tune threshold, and export artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if not data_csv.exists():
        fetch_creditcard_dataset(output_path=data_csv)

    raw_df = load_raw_data(data_csv)
    feat_df = engineer_features(raw_df)
    train_df, val_df, test_df, split_audit = temporal_train_val_test_split(feat_df)

    X_train, y_train = train_df[MODEL_FEATURES], train_df[TARGET_COLUMN].to_numpy()
    X_val, y_val = val_df[MODEL_FEATURES], val_df[TARGET_COLUMN].to_numpy()
    X_test, y_test = test_df[MODEL_FEATURES], test_df[TARGET_COLUMN].to_numpy()

    # Leak-free cost parameter estimated strictly from training fraud transactions
    fn_cost_usd = float(round(train_df.loc[train_df[TARGET_COLUMN] == 1, "Amount"].mean(), 2))
    p99_train_amount = float(np.percentile(train_df["Amount"], 99))
    LOGGER.info("Training cost matrix: FN_cost=$%.2f (Train mean fraud amount), FP_cost=$%.2f", fn_cost_usd, fp_cost_usd)

    # 1. Baseline A: Interpretable Heuristic Rule (Amount-based)
    heur_val_prob = heuristic_amount_score(X_val["Amount"].to_numpy(), p99_train_amount)
    heur_test_prob = heuristic_amount_score(X_test["Amount"].to_numpy(), p99_train_amount)

    # 2. Baseline B: Class-Weighted Logistic Regression
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    LOGGER.info("Training LogisticRegression baseline...")
    lr_pipeline.fit(X_train, y_train)
    lr_val_prob = lr_pipeline.predict_proba(X_val)[:, 1]
    lr_test_prob = lr_pipeline.predict_proba(X_test)[:, 1]

    # 3. Candidate A: Class-Weighted Random Forest
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=14,
                    min_samples_leaf=4,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )
    LOGGER.info("Training RandomForestClassifier...")
    rf_pipeline.fit(X_train, y_train)
    rf_val_prob = rf_pipeline.predict_proba(X_val)[:, 1]
    rf_test_prob = rf_pipeline.predict_proba(X_test)[:, 1]

    # 4. Candidate B (Primary): Class-Weighted HistGradientBoostingClassifier
    hgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    min_samples_leaf=30,
                    l2_regularization=1.0,
                    class_weight="balanced",
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=15,
                    random_state=42,
                ),
            ),
        ]
    )
    LOGGER.info("Training HistGradientBoostingClassifier...")
    hgb_pipeline.fit(X_train, y_train)
    hgb_val_prob = hgb_pipeline.predict_proba(X_val)[:, 1]
    hgb_test_prob = hgb_pipeline.predict_proba(X_test)[:, 1]

    # Tune decision thresholds strictly on Validation set
    lr_tau, _ = tune_threshold_on_validation(y_val, lr_val_prob, fn_cost_usd, fp_cost_usd)
    rf_tau, rf_sweep_df = tune_threshold_on_validation(y_val, rf_val_prob, fn_cost_usd, fp_cost_usd)
    hgb_tau, hgb_sweep_df = tune_threshold_on_validation(y_val, hgb_val_prob, fn_cost_usd, fp_cost_usd)

    val_comparison = {
        "Heuristic Amount Rule": compute_metrics(y_val, heur_val_prob, 0.50, fn_cost_usd, fp_cost_usd),
        "Logistic Regression (Balanced)": compute_metrics(y_val, lr_val_prob, lr_tau, fn_cost_usd, fp_cost_usd),
        "Random Forest (Balanced)": compute_metrics(y_val, rf_val_prob, rf_tau, fn_cost_usd, fp_cost_usd),
        "HistGradientBoosting (Balanced)": compute_metrics(y_val, hgb_val_prob, hgb_tau, fn_cost_usd, fp_cost_usd),
    }
    test_comparison = {
        "Heuristic Amount Rule": compute_metrics(y_test, heur_test_prob, 0.50, fn_cost_usd, fp_cost_usd),
        "Logistic Regression (Balanced)": compute_metrics(y_test, lr_test_prob, lr_tau, fn_cost_usd, fp_cost_usd),
        "Random Forest (Balanced)": compute_metrics(y_test, rf_test_prob, rf_tau, fn_cost_usd, fp_cost_usd),
        "HistGradientBoosting (Balanced)": compute_metrics(y_test, hgb_test_prob, hgb_tau, fn_cost_usd, fp_cost_usd),
    }

    # Select best model by Validation PR-AUC
    primary_name = "HistGradientBoosting (Balanced)"
    primary_pipeline = hgb_pipeline
    primary_tau = hgb_tau
    primary_sweep_df = hgb_sweep_df
    primary_test_prob = hgb_test_prob
    if val_comparison["Random Forest (Balanced)"]["pr_auc"] > val_comparison["HistGradientBoosting (Balanced)"]["pr_auc"]:
        primary_name = "Random Forest (Balanced)"
        primary_pipeline = rf_pipeline
        primary_tau = rf_tau
        primary_sweep_df = rf_sweep_df
        primary_test_prob = rf_test_prob

    LOGGER.info("Selected primary model: %s (tau*=%.4f)", primary_name, primary_tau)

    # Permutation importance on held-out test set for interpretability
    perm = permutation_importance(
        primary_pipeline,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )

    # Save serialized artifacts
    joblib.dump(primary_pipeline, artifacts_dir / "model_pipeline.joblib", compress=3)
    joblib.dump(lr_pipeline, artifacts_dir / "baseline_pipeline.joblib", compress=3)

    reference_stats = compute_reference_statistics(
        train_df=X_train,
        train_probs=primary_pipeline.predict_proba(X_train)[:, 1],
    )
    (artifacts_dir / "reference_stats.json").write_text(json.dumps(reference_stats, indent=2))

    # Persist held-out test slice for reproducible batch CLI & benchmark verification
    test_sample_path = artifacts_dir / "test_split_holdout.csv"
    test_df.to_csv(test_sample_path, index=False)

    metadata = {
        "model_name": primary_name,
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "features": MODEL_FEATURES,
        "raw_api_features": ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"],
        "optimal_threshold": round(primary_tau, 4),
        "train_fraud_prior": round(float(y_train.mean()), 6),
        "p99_train_amount": round(p99_train_amount, 2),
        "cost_config": {
            "fn_cost_usd": fn_cost_usd,
            "fp_cost_usd": fp_cost_usd,
            "rationale": "FN cost set to Train mean fraud loss; FP cost set to $10 manual alert / cardholder friction.",
        },
        "split_audit": split_audit.to_dict(),
        "validation_metrics": val_comparison,
        "test_metrics": test_comparison,
        "top_features_pr_auc_drop": [
            {"feature": MODEL_FEATURES[idx], "importance": round(float(perm.importances_mean[idx]), 5)}
            for idx in np.argsort(perm.importances_mean)[::-1][:10]
        ],
    }
    (artifacts_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    # Generate publication-quality figures
    plot_temporal_split(split_audit.to_dict(), figures_dir / "fig1_temporal_split.png")
    plot_pr_and_roc_curves(
        y_test=y_test,
        model_probs={
            "Heuristic Amount Rule": heur_test_prob,
            "Logistic Regression (Balanced)": lr_test_prob,
            "Random Forest (Balanced)": rf_test_prob,
            "HistGradientBoosting (Balanced)": hgb_test_prob,
        },
        out_path=figures_dir / "fig2_pr_roc_curves.png",
    )
    plot_threshold_cost_curve(primary_sweep_df, primary_tau, figures_dir / "fig3_threshold_cost_curve.png")
    plot_confusion_matrix_and_importance(
        y_test=y_test,
        y_prob_test=primary_test_prob,
        threshold=primary_tau,
        feature_names=MODEL_FEATURES,
        importances=perm.importances_mean,
        out_path=figures_dir / "fig4_cm_and_importance.png",
    )

    LOGGER.info("Training & export complete. Test metrics:\n%s", json.dumps(test_comparison, indent=2))
    return metadata


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Train fraud detection models and export artifacts.")
    parser.add_argument("--data-csv", type=Path, default=DEFAULT_DATA_CSV)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    train_and_export(data_csv=args.data_csv, artifacts_dir=args.artifacts_dir, figures_dir=args.figures_dir)


if __name__ == "__main__":
    main()
