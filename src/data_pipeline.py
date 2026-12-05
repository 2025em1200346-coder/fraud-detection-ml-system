"""Leak-free ingestion, row-wise feature engineering, and chronological splitting.

All preprocessing transformers (imputers, scalers) are constructed unfitted and
must be fitted strictly on the training partition before transforming validation,
test, or live inference payloads.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

LOGGER = logging.getLogger(__name__)

PCA_FEATURES: List[str] = [f"V{i}" for i in range(1, 29)]
RAW_INPUT_FEATURES: List[str] = ["Time", *PCA_FEATURES, "Amount"]
TARGET_COLUMN: str = "Class"
ENGINEERED_FEATURES: List[str] = ["log1p_amount", "hour_sin", "hour_cos"]
SCALED_FEATURES: List[str] = ["Amount", "log1p_amount"]
PASSTHROUGH_IMPUTED_FEATURES: List[str] = [*PCA_FEATURES, "hour_sin", "hour_cos"]
MODEL_FEATURES: List[str] = [*SCALED_FEATURES, *PASSTHROUGH_IMPUTED_FEATURES]


@dataclass(frozen=True)
class SplitAudit:
    """Summary statistics and leakage verification for temporal splits."""

    train_rows: int
    val_rows: int
    test_rows: int
    train_frauds: int
    val_frauds: int
    test_frauds: int
    train_time_range_hrs: Tuple[float, float]
    val_time_range_hrs: Tuple[float, float]
    test_time_range_hrs: Tuple[float, float]
    chronological_order_verified: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "train": {
                "rows": self.train_rows,
                "frauds": self.train_frauds,
                "fraud_rate_pct": round(100.0 * self.train_frauds / self.train_rows, 4),
                "time_range_hours": [round(self.train_time_range_hrs[0], 2), round(self.train_time_range_hrs[1], 2)],
            },
            "val": {
                "rows": self.val_rows,
                "frauds": self.val_frauds,
                "fraud_rate_pct": round(100.0 * self.val_frauds / self.val_rows, 4),
                "time_range_hours": [round(self.val_time_range_hrs[0], 2), round(self.val_time_range_hrs[1], 2)],
            },
            "test": {
                "rows": self.test_rows,
                "frauds": self.test_frauds,
                "fraud_rate_pct": round(100.0 * self.test_frauds / self.test_rows, 4),
                "time_range_hours": [round(self.test_time_range_hrs[0], 2), round(self.test_time_range_hrs[1], 2)],
            },
            "chronological_order_verified": self.chronological_order_verified,
        }


def load_raw_data(csv_path: Path) -> pd.DataFrame:
    """Load dataset CSV and validate required columns."""
    df = pd.read_csv(csv_path)
    required = set(RAW_INPUT_FEATURES) | {TARGET_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset at {csv_path} is missing columns: {sorted(missing)}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly row-wise engineered features without cross-row leakage.

    - ``log1p_amount``: log(1 + max(Amount, 0)) compresses heavy right tail.
    - ``hour_sin`` / ``hour_cos``: cyclical 24-hour encoding from ``Time`` (seconds),
      avoiding raw monotonic elapsed-time memorization.
    """
    out = df.copy()
    amount = pd.to_numeric(out["Amount"], errors="coerce").astype(float)
    time_sec = pd.to_numeric(out["Time"], errors="coerce").astype(float)

    out["log1p_amount"] = np.log1p(np.clip(amount, a_min=0.0, a_max=None))
    hour = (time_sec / 3600.0) % 24.0
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    return out


def temporal_train_val_test_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitAudit]:
    """Perform strict non-shuffled chronological train/val/test partitioning.

    Sorts records stably by ``Time`` ascending and slices at cumulative row
    boundaries so future transactions never leak into earlier partitions.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0")

    sorted_df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    n_total = len(sorted_df)
    train_end = int(n_total * train_frac)
    val_end = int(n_total * (train_frac + val_frac))

    train_df = sorted_df.iloc[:train_end].copy()
    val_df = sorted_df.iloc[train_end:val_end].copy()
    test_df = sorted_df.iloc[val_end:].copy()

    # Leakage invariant assertions
    if train_df["Time"].max() > val_df["Time"].min():
        raise AssertionError("Temporal leakage detected between train and validation splits.")
    if val_df["Time"].max() > test_df["Time"].min():
        raise AssertionError("Temporal leakage detected between validation and test splits.")

    audit = SplitAudit(
        train_rows=len(train_df),
        val_rows=len(val_df),
        test_rows=len(test_df),
        train_frauds=int(train_df[TARGET_COLUMN].sum()),
        val_frauds=int(val_df[TARGET_COLUMN].sum()),
        test_frauds=int(test_df[TARGET_COLUMN].sum()),
        train_time_range_hrs=(float(train_df["Time"].min() / 3600.0), float(train_df["Time"].max() / 3600.0)),
        val_time_range_hrs=(float(val_df["Time"].min() / 3600.0), float(val_df["Time"].max() / 3600.0)),
        test_time_range_hrs=(float(test_df["Time"].min() / 3600.0), float(test_df["Time"].max() / 3600.0)),
        chronological_order_verified=True,
    )
    LOGGER.info("Temporal split audit: %s", audit.to_dict())
    return train_df, val_df, test_df, audit


def build_preprocessor() -> ColumnTransformer:
    """Create an unfitted ColumnTransformer for leak-free preprocessing.

    - ``Amount`` and ``log1p_amount``: median imputation + RobustScaler (outlier-resilient).
    - ``V1``–``V28``, ``hour_sin``, ``hour_cos``: median imputation only (already PCA-scaled / bounded).
    """
    amount_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    passthrough_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("amount_scaled", amount_pipe, SCALED_FEATURES),
            ("pca_and_cyclical", passthrough_pipe, PASSTHROUGH_IMPUTED_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
