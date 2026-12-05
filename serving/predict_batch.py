"""Production batch scoring CLI for unseen transaction CSV files."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import MODEL_FEATURES, PCA_FEATURES, engineer_features  # noqa: E402

LOGGER = logging.getLogger("batch_scorer")
REQUIRED_BATCH_COLUMNS = ["Time", *PCA_FEATURES, "Amount"]


def run_batch_scoring(
    input_csv: Path,
    output_csv: Path,
    artifacts_dir: Path = PROJECT_ROOT / "artifacts",
) -> dict:
    """Load serialized pipeline, score all input records vectorized, and write outputs with record IDs."""
    t_start = time.perf_counter()
    model = joblib.load(artifacts_dir / "model_pipeline.joblib")
    metadata = json.loads((artifacts_dir / "model_metadata.json").read_text())
    threshold = float(metadata["optimal_threshold"])

    df = pd.read_csv(input_csv)
    missing = set(REQUIRED_BATCH_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Batch input {input_csv} missing required columns: {sorted(missing)}")

    record_ids = (
        df["transaction_id"].astype(str)
        if "transaction_id" in df.columns
        else pd.Series([f"rec_{i:06d}" for i in range(len(df))], name="record_id")
    )

    feat_df = engineer_features(df)[MODEL_FEATURES]
    probs = model.predict_proba(feat_df)[:, 1]
    preds = (probs >= threshold).astype(int)
    tiers = np.where(probs >= threshold, "HIGH", np.where(probs >= 0.5 * threshold, "MEDIUM", "LOW"))

    out_df = pd.DataFrame(
        {
            "record_id": record_ids,
            "fraud_probability": np.round(probs, 6),
            "is_fraud": preds,
            "risk_tier": tiers,
        }
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    throughput = len(df) / elapsed
    summary = {
        "records_scored": int(len(df)),
        "flagged_fraud_count": int(preds.sum()),
        "elapsed_seconds": round(elapsed, 4),
        "throughput_records_per_sec": round(throughput, 1),
        "output_path": str(output_csv),
    }
    LOGGER.info("Batch scoring complete: %s", json.dumps(summary))
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Run vectorized batch fraud scoring.")
    parser.add_argument("--input", type=Path, required=True, help="Input CSV file path.")
    parser.add_argument("--output", type=Path, required=True, help="Output scored CSV file path.")
    parser.add_argument("--artifacts-dir", type=Path, default=PROJECT_ROOT / "artifacts")
    args = parser.parse_args()
    run_batch_scoring(args.input, args.output, args.artifacts_dir)


if __name__ == "__main__":
    main()
