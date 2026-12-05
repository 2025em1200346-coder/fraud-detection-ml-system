"""Empirical latency & throughput profiler for the FastAPI /predict endpoint and batch CLI."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import httpx
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from serving.predict_batch import run_batch_scoring  # noqa: E402
from src.data_pipeline import PCA_FEATURES  # noqa: E402

LOGGER = logging.getLogger("benchmark")


def _build_payloads(sample_df: pd.DataFrame, count: int) -> List[Dict[str, object]]:
    payloads: List[Dict[str, object]] = []
    n = len(sample_df)
    cols = ["Time", *PCA_FEATURES, "Amount"]
    for i in range(count):
        row = sample_df.iloc[i % n]
        payload: Dict[str, object] = {"transaction_id": f"bench_tx_{i:05d}"}
        for col in cols:
            payload[col] = float(row[col])
        payloads.append(payload)
    return payloads


def _wait_for_health(base_url: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{base_url}/health", timeout=2.0)
            if resp.status_code == 200 and resp.json().get("model_loaded"):
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"API server at {base_url} did not become healthy within {timeout_s}s")


def _percentile_summary(latencies_ms: List[float], elapsed_s: float) -> Dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "requests": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "throughput_rps": round(len(arr) / max(elapsed_s, 1e-6), 2),
    }


def plot_latency_distribution(seq_latencies: List[float], conc_latencies: List[float], out_path: Path) -> None:
    """Plot empirical p50/p95/p99 latency histogram for sequential and concurrent API loads."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300)

    for ax, vals, title, color in [
        (ax1, seq_latencies, "Sequential Online Requests (n=500)", "#2e75b6"),
        (ax2, conc_latencies, "Concurrent Load (8 Workers, n=400)", "#1b9e77"),
    ]:
        arr = np.asarray(vals, dtype=float)
        p50, p95, p99 = np.percentile(arr, [50, 95, 99])
        upper = float(np.percentile(arr, 99.5) * 1.15)
        ax.hist(arr[arr <= upper], bins=30, color=color, alpha=0.85, edgecolor="white")
        ax.axvline(p50, color="#1f4e78", linestyle="-", linewidth=1.8, label=f"p50 = {p50:.2f} ms")
        ax.axvline(p95, color="#bf9000", linestyle="--", linewidth=1.8, label=f"p95 = {p95:.2f} ms")
        ax.axvline(p99, color="#c00000", linestyle="-.", linewidth=1.8, label=f"p99 = {p99:.2f} ms")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("End-to-End HTTP Latency (ms)", fontsize=9)
        ax.set_ylabel("Request Count", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_benchmark(
    n_sequential: int = 500,
    n_concurrent: int = 400,
    workers: int = 8,
    port: int = 8011,
) -> Dict[str, object]:
    """Spin up local Uvicorn server, run sequential & concurrent HTTP load tests, and benchmark batch scoring."""
    artifacts_dir = PROJECT_ROOT / "artifacts"
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    test_csv = artifacts_dir / "test_split_holdout.csv"
    test_df = pd.read_csv(test_csv)

    seq_payloads = _build_payloads(test_df, n_sequential)
    conc_payloads = _build_payloads(test_df, n_concurrent)
    base_url = f"http://127.0.0.1:{port}"

    server_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "serving.app:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        _wait_for_health(base_url)

        # Warm-up 20 requests
        with httpx.Client(base_url=base_url, timeout=10.0) as client:
            for p in seq_payloads[:20]:
                r = client.post("/predict", json=p)
                r.raise_for_status()

            # Sequential benchmark
            seq_latencies: List[float] = []
            t0 = time.perf_counter()
            for p in seq_payloads:
                req_t0 = time.perf_counter_ns()
                r = client.post("/predict", json=p)
                r.raise_for_status()
                seq_latencies.append((time.perf_counter_ns() - req_t0) / 1_000_000.0)
            seq_elapsed = time.perf_counter() - t0

        # Concurrent benchmark
        def _send_one(payload: Dict[str, object]) -> float:
            with httpx.Client(base_url=base_url, timeout=10.0) as c:
                req_t0 = time.perf_counter_ns()
                resp = c.post("/predict", json=payload)
                resp.raise_for_status()
                return (time.perf_counter_ns() - req_t0) / 1_000_000.0

        t1 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            conc_latencies = list(pool.map(_send_one, conc_payloads))
        conc_elapsed = time.perf_counter() - t1
    finally:
        server_proc.terminate()
        server_proc.wait(timeout=10)

    # Batch scoring throughput benchmark on entire held-out test set
    batch_out = artifacts_dir / "batch_predictions_holdout.csv"
    batch_summary = run_batch_scoring(test_csv, batch_out, artifacts_dir)

    plot_latency_distribution(seq_latencies, conc_latencies, figures_dir / "fig5_latency_profile.png")

    report = {
        "sequential_api": _percentile_summary(seq_latencies, seq_elapsed),
        "concurrent_api": {**_percentile_summary(conc_latencies, conc_elapsed), "workers": workers},
        "batch_cli": batch_summary,
    }
    (artifacts_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2))
    LOGGER.info("Benchmark summary:\n%s", json.dumps(report, indent=2))
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Benchmark FastAPI REST endpoint and batch CLI.")
    parser.add_argument("--sequential", type=int, default=500)
    parser.add_argument("--concurrent", type=int, default=400)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args()
    run_benchmark(args.sequential, args.concurrent, args.workers, args.port)


if __name__ == "__main__":
    main()
