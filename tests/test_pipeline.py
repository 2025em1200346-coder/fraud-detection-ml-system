"""Unit tests for temporal splitting invariants and leak-free preprocessing."""

import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import (
    MODEL_FEATURES,
    PCA_FEATURES,
    build_preprocessor,
    engineer_features,
    temporal_train_val_test_split,
)


def _synthetic_transactions(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    # Intentionally unsorted input times to test deterministic chronological sorting
    times = rng.permutation(np.arange(n, dtype=float) * 60.0)
    data = {"Time": times, "Amount": rng.exponential(scale=80.0, size=n), "Class": np.zeros(n, dtype=int)}
    data["Class"][:5] = 1
    for feat in PCA_FEATURES:
        data[feat] = rng.normal(size=n)
    return pd.DataFrame(data)


def test_temporal_split_strictly_chronological() -> None:
    df = _synthetic_transactions(100)
    train_df, val_df, test_df, audit = temporal_train_val_test_split(df, train_frac=0.60, val_frac=0.20)
    assert len(train_df) == 60
    assert len(val_df) == 20
    assert len(test_df) == 20
    assert train_df["Time"].max() <= val_df["Time"].min()
    assert val_df["Time"].max() <= test_df["Time"].min()
    assert audit.chronological_order_verified is True


def test_preprocessor_handles_missing_and_extreme_outliers() -> None:
    df = engineer_features(_synthetic_transactions(80))
    train_df, _, test_df, _ = temporal_train_val_test_split(df)
    pre = build_preprocessor()
    pre.fit(train_df[MODEL_FEATURES])

    edge_test = test_df[MODEL_FEATURES].copy()
    edge_test.iloc[0, edge_test.columns.get_loc("V1")] = np.nan
    edge_test.iloc[1, edge_test.columns.get_loc("Amount")] = 1e7
    edge_test.iloc[1, edge_test.columns.get_loc("log1p_amount")] = np.log1p(1e7)

    transformed = pre.transform(edge_test)
    assert transformed.shape == (len(edge_test), len(MODEL_FEATURES))
    assert np.all(np.isfinite(transformed))
