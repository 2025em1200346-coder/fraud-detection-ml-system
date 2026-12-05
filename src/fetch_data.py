"""Automated data ingestion for the ULB Credit Card Fraud Detection dataset.

Downloads the open-access credit card transaction dataset (OpenML ID 1597,
284,807 transactions across 48 hours with 0.1727% positive fraud rate) into
``data/creditcard.csv`` with integrity logging.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

LOGGER = logging.getLogger(__name__)
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"
OPENML_DATA_ID = 42175


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum for reproducibility auditing."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_creditcard_dataset(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    force: bool = False,
) -> Path:
    """Fetch OpenML creditcard dataset (ID 1597) and persist as CSV.

    Parameters
    ----------
    output_path:
        Destination CSV file path.
    force:
        If True, re-download even if the file already exists locally.

    Returns
    -------
    Path
        Path to the saved CSV file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not force:
        LOGGER.info("Dataset already exists at %s (sha256=%s)", output_path, compute_sha256(output_path)[:16])
        return output_path

    LOGGER.info("Fetching OpenML dataset id=%d (creditcard)...", OPENML_DATA_ID)
    cache_dir = output_path.parent / ".openml_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(data_id=OPENML_DATA_ID, as_frame=True, parser="auto", data_home=str(cache_dir))
    df: pd.DataFrame = bunch.frame.copy()

    # OpenML stores the target column as categorical strings ('0'/'1')
    target_col = "Class"
    if target_col not in df.columns:
        raise ValueError(f"Expected target column '{target_col}' in OpenML frame; got {list(df.columns)}")
    df[target_col] = pd.to_numeric(df[target_col], errors="raise").astype(int)

    # Ensure canonical column order
    feature_cols = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]
    df = df[feature_cols]

    df.to_csv(output_path, index=False)
    checksum = compute_sha256(output_path)
    fraud_count = int(df["Class"].sum())
    LOGGER.info(
        "Saved %d rows (%d frauds, %.4f%%) to %s (sha256=%s...)",
        len(df),
        fraud_count,
        100.0 * fraud_count / len(df),
        output_path,
        checksum[:16],
    )
    return output_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Fetch ULB Credit Card Fraud dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output CSV path.")
    parser.add_argument("--force", action="store_true", help="Re-download even if CSV exists.")
    args = parser.parse_args()
    fetch_creditcard_dataset(output_path=args.output, force=args.force)


if __name__ == "__main__":
    main()
