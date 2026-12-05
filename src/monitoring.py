"""Feature & prediction drift monitoring using Population Stability Index (PSI) and KS test."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LOGGER = logging.getLogger(__name__)
EPSILON = 1e-6


def compute_psi(expected_edges: List[float], expected_props: List[float], actual_values: np.ndarray) -> float:
    """Compute Population Stability Index given reference bin edges and proportions."""
    edges = np.asarray(expected_edges, dtype=float)
    edges[0] = -np.inf
    edges[-1] = np.inf
    actual_counts, _ = np.histogram(actual_values[~np.isnan(actual_values)], bins=edges)
    actual_props = actual_counts / max(int(actual_counts.sum()), 1)

    exp_p = np.clip(np.asarray(expected_props, dtype=float), EPSILON, None)
    act_p = np.clip(actual_props, EPSILON, None)
    return float(np.sum((act_p - exp_p) * np.log(act_p / exp_p)))


def compute_reference_statistics(
    train_df: pd.DataFrame,
    train_probs: np.ndarray,
    n_bins: int = 10,
    sample_size: int = 10000,
    random_state: int = 42,
) -> Dict[str, object]:
    """Extract quantile bin histograms and subsample distributions from training partition."""
    rng = np.random.default_rng(random_state)
    feature_stats: Dict[str, object] = {}

    for col in train_df.columns:
        vals = train_df[col].dropna().to_numpy(dtype=float)
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(vals, quantiles))
        if len(edges) < 3:
            edges = np.linspace(float(vals.min()), float(vals.max()) + 1e-6, 4)
        edges_for_hist = edges.copy()
        edges_for_hist[0] = -np.inf
        edges_for_hist[-1] = np.inf
        counts, _ = np.histogram(vals, bins=edges_for_hist)
        props = (counts / max(int(counts.sum()), 1)).tolist()

        sub_idx = rng.choice(len(vals), size=min(sample_size, len(vals)), replace=False)
        feature_stats[col] = {
            "bin_edges": [round(float(x), 6) for x in edges],
            "expected_props": [round(float(p), 6) for p in props],
            "ks_sample": [round(float(x), 5) for x in vals[sub_idx]],
            "mean": round(float(np.mean(vals)), 5),
            "std": round(float(np.std(vals)), 5),
        }

    prob_edges = np.linspace(0.0, 1.0, n_bins + 1)
    prob_counts, _ = np.histogram(train_probs, bins=prob_edges)
    prob_props = (prob_counts / max(int(prob_counts.sum()), 1)).tolist()
    prob_sub_idx = rng.choice(len(train_probs), size=min(sample_size, len(train_probs)), replace=False)

    return {
        "features": feature_stats,
        "prediction_score": {
            "bin_edges": [round(float(x), 6) for x in prob_edges],
            "expected_props": [round(float(p), 6) for p in prob_props],
            "ks_sample": [round(float(x), 6) for x in train_probs[prob_sub_idx]],
        },
        "thresholds": {
            "psi_warning": 0.10,
            "psi_critical": 0.25,
            "ks_alpha": 0.01,
        },
    }


def evaluate_drift(
    reference_stats: Dict[str, object],
    current_df: pd.DataFrame,
    current_probs: np.ndarray,
    monitored_features: List[str],
) -> pd.DataFrame:
    """Calculate PSI and two-sample KS statistics for monitored features and scores."""
    rows = []
    feat_refs: Dict[str, Dict[str, object]] = reference_stats["features"]  # type: ignore[assignment]

    for feat in monitored_features:
        ref = feat_refs[feat]
        actual_vals = current_df[feat].dropna().to_numpy(dtype=float)
        psi_val = compute_psi(ref["bin_edges"], ref["expected_props"], actual_vals)  # type: ignore[arg-type]
        ks_stat, ks_pval = ks_2samp(np.asarray(ref["ks_sample"], dtype=float), actual_vals)
        status = "CRITICAL" if psi_val >= 0.25 else ("WARNING" if psi_val >= 0.10 else "NOMINAL")
        rows.append(
            {
                "signal": feat,
                "psi": round(psi_val, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": float(f"{ks_pval:.2e}"),
                "status": status,
            }
        )

    pred_ref: Dict[str, object] = reference_stats["prediction_score"]  # type: ignore[assignment]
    pred_psi = compute_psi(pred_ref["bin_edges"], pred_ref["expected_props"], current_probs)  # type: ignore[arg-type]
    pred_ks, pred_pval = ks_2samp(np.asarray(pred_ref["ks_sample"], dtype=float), current_probs)
    rows.append(
        {
            "signal": "prediction_probability",
            "psi": round(pred_psi, 4),
            "ks_stat": round(float(pred_ks), 4),
            "ks_pvalue": float(f"{pred_pval:.2e}"),
            "status": "CRITICAL" if pred_psi >= 0.25 else ("WARNING" if pred_psi >= 0.10 else "NOMINAL"),
        }
    )
    return pd.DataFrame(rows)


def run_drift_simulation(artifacts_dir: Path, figures_dir: Path) -> Dict[str, object]:
    """Compare clean held-out test split vs. simulated macroeconomic shift on key features."""
    from src.data_pipeline import MODEL_FEATURES, engineer_features

    ref_stats = json.loads((artifacts_dir / "reference_stats.json").read_text())
    metadata = json.loads((artifacts_dir / "model_metadata.json").read_text())
    model = joblib.load(artifacts_dir / "model_pipeline.joblib")
    test_df = pd.read_csv(artifacts_dir / "test_split_holdout.csv")
    test_feat = engineer_features(test_df)

    top_feats = [item["feature"] for item in metadata["top_features_pr_auc_drop"][:6]]
    if "Amount" not in top_feats:
        top_feats.append("Amount")

    test_probs = model.predict_proba(test_feat[MODEL_FEATURES])[:, 1]
    clean_drift = evaluate_drift(ref_stats, test_feat[MODEL_FEATURES], test_probs, top_feats)

    # Simulate realistic production covariate shift (inflation + card-testing burst)
    rng = np.random.default_rng(42)
    shifted_df = test_feat.copy()
    shifted_df["Amount"] = shifted_df["Amount"] * 1.45 + 15.0
    shifted_df["log1p_amount"] = np.log1p(np.clip(shifted_df["Amount"], a_min=0.0, a_max=None))
    shifted_df[top_feats[0]] = shifted_df[top_feats[0]] + rng.normal(loc=-0.9, scale=0.35, size=len(shifted_df))
    shifted_probs = model.predict_proba(shifted_df[MODEL_FEATURES])[:, 1]
    shifted_drift = evaluate_drift(ref_stats, shifted_df[MODEL_FEATURES], shifted_probs, top_feats)

    # Save drift chart
    fig, ax = plt.subplots(figsize=(8.2, 4.1), dpi=300)
    x = np.arange(len(clean_drift))
    width = 0.36
    ax.bar(x - width / 2, clean_drift["psi"], width, label="Held-Out Test (Clean Temporal)", color="#2e75b6")
    ax.bar(x + width / 2, shifted_drift["psi"], width, label="Simulated Covariate Shift", color="#d95f02")
    ax.axhline(0.10, color="#bf9000", linestyle="--", linewidth=1.3, label="Warning Threshold (PSI = 0.10)")
    ax.axhline(0.25, color="#c00000", linestyle="-.", linewidth=1.5, label="Critical Retrain Threshold (PSI = 0.25)")
    ax.set_xticks(x)
    ax.set_xticklabels(clean_drift["signal"], rotation=25, ha="right", fontsize=8.5)
    ax.set_yscale("symlog", linthresh=0.5)
    ax.set_ylim(0, 7.0)
    ax.set_ylabel("Population Stability Index (PSI, symlog)", fontsize=9.5, fontweight="bold")
    ax.set_title("Operational Drift Monitoring: Held-Out Test vs. Simulated Covariate Shift", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "fig6_drift_psi.png", dpi=300)
    plt.close(fig)

    summary = {
        "clean_test_drift": clean_drift.to_dict(orient="records"),
        "simulated_shift_drift": shifted_drift.to_dict(orient="records"),
    }
    (artifacts_dir / "drift_report.json").write_text(json.dumps(summary, indent=2))
    LOGGER.info("Drift monitoring report saved to %s", artifacts_dir / "drift_report.json")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    root = Path(__file__).resolve().parents[1]
    run_drift_simulation(root / "artifacts", root / "reports" / "figures")
