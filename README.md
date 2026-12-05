# Mini Production ML System — Real-Time Financial Fraud Detection

End-to-end production machine learning engineering project built for **BITS Pilani WILP — MSc / Post-Graduate ML Model Engineering (Graded Assignment 1)**.

## Overview

This repository implements a leak-free, cost-sensitive credit card fraud detection system spanning chronological data ingestion, model selection and threshold calibration, decoupled FastAPI online serving with Pydantic validation and graceful fallback, vectorized batch CLI scoring, empirical latency/throughput profiling, and PSI/KS drift monitoring.

- **Dataset:** ULB Credit Card Fraud Detection (`OpenML ID 42175`, 284,807 transactions over 48 hours, 492 frauds = `0.1727%` positive class).
- **Split Strategy:** Strict non-shuffled chronological time-cutoff split (`60% Train` / `20% Validation` / `20% Test`) with explicit temporal monotonicity assertions.
- **Leakage Safeguards:** All imputation (`SimpleImputer(strategy="median")`) and scaling (`RobustScaler`) are wrapped inside a Scikit-Learn `ColumnTransformer` fitted strictly on the training partition.

## Repository Structure

```text
mini-production-ml-system/
├── README.md                  # Setup, reproduction, curl, and batch CLI guide
├── requirements.txt           # Pinned Python dependencies
├── Dockerfile                 # Optional container build for FastAPI service
├── data/                      # Dataset directory (populated via src/fetch_data.py)
├── artifacts/                 # Serialized model pipelines, metadata, and drift reference stats
├── src/
│   ├── fetch_data.py          # Automated OpenML dataset download & SHA-256 checksum
│   ├── data_pipeline.py       # Row-wise feature engineering, chronological split, ColumnTransformer
│   ├── train.py               # Baseline + candidate training, validation threshold tuning, export
│   ├── evaluate.py            # PR-AUC, ROC-AUC, F1-macro, cost-matrix evaluation & plotting
│   └── monitoring.py          # Population Stability Index (PSI) & KS drift evaluation
├── serving/
│   ├── schemas.py             # Pydantic v2 request/response/health schemas & finite validators
│   ├── app.py                 # FastAPI service (/health, /predict) with heuristic fallback
│   ├── predict_batch.py       # Vectorized batch scoring CLI
│   └── benchmark.py           # Empirical HTTP latency (p50/p95/p99) & batch throughput profiler
├── tests/
│   ├── test_schemas.py        # Schema validation & NaN/Inf/type rejection tests
│   ├── test_pipeline.py       # Temporal split ordering & outlier/missing-value pipeline tests
│   └── test_api.py            # /health, /predict, 422 error handling, and fallback resilience tests
└── reports/
    └── figures/               # Generated high-DPI diagnostic & benchmark plots
```

## Quickstart & Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 1. Fetch Dataset & Train Models

```bash
python src/fetch_data.py
python src/train.py
```

This writes serialized pipelines (`artifacts/model_pipeline.joblib`, `artifacts/baseline_pipeline.joblib`), threshold/cost metadata (`artifacts/model_metadata.json`), training drift baselines (`artifacts/reference_stats.json`), and evaluation plots under `reports/figures/`.

### 2. Run Standalone Evaluation & Drift Monitoring

```bash
python src/evaluate.py
python src/monitoring.py
```

### 3. Launch the Online FastAPI Service

```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

**Health Check:**

```bash
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
```

**Real-Time Prediction Example:**

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "tx_demo_001",
    "Time": 145000.0,
    "Amount": 149.62,
    "V1": -1.3598, "V2": -0.0728, "V3": 2.5363, "V4": 1.3782,
    "V5": -0.3383, "V6": 0.4624, "V7": 0.2396, "V8": 0.0987,
    "V9": 0.3638, "V10": 0.0908, "V11": -0.5516, "V12": -0.6178,
    "V13": -0.9914, "V14": -0.3112, "V15": 1.4682, "V16": -0.4704,
    "V17": 0.2080, "V18": 0.0258, "V19": 0.4040, "V20": 0.2514,
    "V21": -0.0183, "V22": 0.2778, "V23": -0.1105, "V24": 0.0669,
    "V25": 0.1285, "V26": -0.1891, "V27": 0.1336, "V28": -0.0211
  }' | python3 -m json.tool
```

### 4. Run Vectorized Batch Scoring CLI

```bash
python serving/predict_batch.py \
  --input artifacts/test_split_holdout.csv \
  --output artifacts/batch_predictions_holdout.csv
```

### 5. Run Empirical Latency & Throughput Benchmark

```bash
python serving/benchmark.py --sequential 500 --concurrent 400 --workers 8
```

### 6. Run Automated Test Suite

```bash
pytest -v
```

## Verification & Observed Results

- **Held-Out Test (`56,962` transactions, `75` frauds):**
  - Primary model (`Random Forest (Balanced)`, $\tau^* = 0.335$): **PR-AUC = `0.8162`**, **F1-Macro = `0.9083`**, **Precision = `0.8657`**, **Recall = `0.7733`**, **Net Savings = `$6,381.64`** (vs. Logistic Regression baseline PR-AUC `0.7567` and Heuristic Amount Rule PR-AUC `0.0014`).
- **API Latency (`serving/benchmark.py`):**
  - Sequential (`n=500`): `p50 = 16.41 ms`, `p95 = 17.22 ms`, `p99 = 25.71 ms` (`61.27 req/s`).
  - Concurrent (`8` workers, `n=400`): `p50 = 71.15 ms`, `p95 = 90.34 ms`, `p99 = 98.57 ms` (`107.99 req/s`).
- **Batch Scoring CLI (`56,962` records):** `0.264 s` (`215,747.4 records/sec`).
- **Automated Test Suite (`pytest -v`):** `11 passed in 1.12s`.

## Docker Usage (Optional)

```bash
docker build -t fraud-detection-api .
docker run --rm -p 8000:8000 fraud-detection-api
```
