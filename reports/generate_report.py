"""Generate the consolidated 8-page technical PDF report from empirical JSON artifacts and figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def build_html(student_id: str, student_name: str, repo_url: str) -> str:
    meta = json.loads((ARTIFACTS_DIR / "model_metadata.json").read_text())
    bench = json.loads((ARTIFACTS_DIR / "benchmark_report.json").read_text())
    drift = json.loads((ARTIFACTS_DIR / "drift_report.json").read_text())

    split = meta["split_audit"]
    test_m = meta["test_metrics"]
    rf_m = test_m["Random Forest (Balanced)"]
    seq = bench["sequential_api"]
    conc = bench["concurrent_api"]
    batch = bench["batch_cli"]

    model_rows_html = ""
    order = [
        "Heuristic Amount Rule",
        "Logistic Regression (Balanced)",
        "HistGradientBoosting (Balanced)",
        "Random Forest (Balanced)",
    ]
    for name in order:
        m = test_m[name]
        highlight = ' class="highlight-row"' if name == meta["model_name"] else ""
        model_rows_html += (
            f"<tr{highlight}>"
            f"<td><strong>{name}</strong></td>"
            f"<td>{m['threshold']:.3f}</td>"
            f"<td><strong>{m['pr_auc']:.4f}</strong></td>"
            f"<td>{m['roc_auc']:.4f}</td>"
            f"<td>{m['precision']:.4f}</td>"
            f"<td>{m['recall']:.4f}</td>"
            f"<td>{m['f1_macro']:.4f}</td>"
            f"<td>{m['recall_at_80_precision']:.4f}</td>"
            f"<td>{m['tp']} / {m['fp']} / {m['fn']}</td>"
            f"<td>${m['expected_cost_usd']:,.2f}</td>"
            f"<td>${m['net_savings_usd']:,.2f}</td>"
            f"</tr>"
        )

    drift_rows_html = ""
    clean_map = {r["signal"]: r for r in drift["clean_test_drift"]}
    shift_map = {r["signal"]: r for r in drift["simulated_shift_drift"]}
    for sig in clean_map:
        c = clean_map[sig]
        s = shift_map[sig]
        s_badge = (
            '<span class="badge badge-crit">CRITICAL</span>'
            if s["status"] == "CRITICAL"
            else ('<span class="badge badge-warn">WARNING</span>' if s["status"] == "WARNING" else '<span class="badge badge-ok">NOMINAL</span>')
        )
        drift_rows_html += (
            f"<tr>"
            f"<td><code>{sig}</code></td>"
            f"<td>{c['psi']:.4f}</td>"
            f"<td>{c['ks_stat']:.4f}</td>"
            f"<td>{c['status']}</td>"
            f"<td><strong>{s['psi']:.4f}</strong></td>"
            f"<td>{s['ks_stat']:.4f}</td>"
            f"<td>{s_badge}</td>"
            f"</tr>"
        )

    fig1 = (FIGURES_DIR / "fig1_temporal_split.png").resolve().as_uri()
    fig2 = (FIGURES_DIR / "fig2_pr_roc_curves.png").resolve().as_uri()
    fig3 = (FIGURES_DIR / "fig3_threshold_cost_curve.png").resolve().as_uri()
    fig4 = (FIGURES_DIR / "fig4_cm_and_importance.png").resolve().as_uri()
    fig5 = (FIGURES_DIR / "fig5_latency_profile.png").resolve().as_uri()
    fig6 = (FIGURES_DIR / "fig6_drift_psi.png").resolve().as_uri()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>MLME Assignment 1 — {student_name} ({student_id})</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 14mm 14mm 15mm 14mm;
    @bottom-left {{
      content: "BITS Pilani WILP | ML Model Engineering — Graded Assignment 1";
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
  }}
  @page :first {{
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1e293b;
    font-size: 9.2pt;
    line-height: 1.44;
    margin: 0;
  }}
  h1, h2, h3 {{ color: #0f2942; margin-top: 0; }}
  h2 {{
    font-size: 12.2pt;
    border-bottom: 2px solid #1f4e78;
    padding-bottom: 3px;
    margin-top: 12px;
    margin-bottom: 7px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.2pt;
    color: #1f4e78;
    margin-top: 9px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 6px 0; text-align: justify; }}
  ul, ol {{ margin: 3px 0 7px 0; padding-left: 18px; }}
  li {{ margin-bottom: 2.5px; }}
  code {{
    font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
  }}
  pre {{
    font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    font-size: 7.8pt;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 3px solid #1f4e78;
    padding: 7px 9px;
    border-radius: 4px;
    overflow-x: hidden;
    white-space: pre-wrap;
    margin: 5px 0 8px 0;
  }}
  a {{ color: #1d4ed8; text-decoration: underline; }}

  /* Title Banner */
  .title-banner {{
    background: linear-gradient(135deg, #0f2942 0%, #1f4e78 100%);
    color: #ffffff;
    padding: 18px 20px;
    border-radius: 6px;
    margin-bottom: 12px;
  }}
  .title-kicker {{
    font-size: 8.5pt;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    color: #bfdbfe;
    font-weight: 600;
    margin-bottom: 5px;
  }}
  .title-main {{
    font-size: 17.5pt;
    font-weight: 700;
    line-height: 1.2;
    margin: 0 0 6px 0;
    color: #ffffff;
  }}
  .title-sub {{
    font-size: 10pt;
    color: #e2e8f0;
    margin: 0;
  }}

  .meta-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 12px;
    font-size: 8.8pt;
  }}
  .meta-item strong {{ color: #0f2942; }}
  .repo-box {{
    background: #eff6ff;
    border: 1.5px solid #2563eb;
    border-radius: 6px;
    padding: 9px 13px;
    margin-bottom: 12px;
    font-size: 9pt;
  }}

  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin: 10px 0 12px 0;
  }}
  .kpi-card {{
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-top: 3px solid #1f4e78;
    border-radius: 5px;
    padding: 8px 9px;
    text-align: center;
  }}
  .kpi-val {{ font-size: 13pt; font-weight: 700; color: #0f2942; }}
  .kpi-lbl {{ font-size: 7.5pt; color: #475569; margin-top: 2px; }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 9px 0;
    font-size: 7.8pt;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 4.5px 5px;
    text-align: left;
  }}
  th {{
    background: #0f2942;
    color: #ffffff;
    font-weight: 600;
  }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  .highlight-row {{ background: #ecfdf5 !important; font-weight: 600; }}

  .callout {{
    background: #f8fafc;
    border-left: 3.5px solid #1f4e78;
    padding: 7px 10px;
    margin: 7px 0;
    border-radius: 0 4px 4px 0;
    font-size: 8.7pt;
  }}
  .fig-box {{
    text-align: center;
    margin: 7px 0 9px 0;
    page-break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    max-height: 220px;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
  }}
  .fig-compact img {{
    max-height: 185px;
  }}
  .fig-cap {{
    font-size: 7.8pt;
    color: #475569;
    margin-top: 3px;
    font-style: italic;
  }}
  .badge {{
    padding: 1.5px 5px;
    border-radius: 3px;
    font-size: 7pt;
    font-weight: 700;
    color: #ffffff;
  }}
  .badge-ok {{ background: #15803d; }}
  .badge-warn {{ background: #b45309; }}
  .badge-crit {{ background: #b91c1c; }}
  .page-break {{ page-break-before: always; }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="title-banner">
  <div class="title-kicker">BITS Pilani — Work Integrated Learning Programmes (WILP) | MSc ML Model Engineering</div>
  <div class="title-main">Design &amp; Build a Mini Production ML System:<br/>Real-Time Financial Transaction Fraud Detection</div>
  <div class="title-sub">End-to-End Engineering: Leak-Free Temporal Modeling, Cost-Sensitive Calibration, FastAPI Serving, Profiling &amp; Drift Monitoring</div>
</div>

<div class="meta-grid">
  <div class="meta-item"><strong>Student Name:</strong> {student_name}</div>
  <div class="meta-item"><strong>Student ID:</strong> {student_id}</div>
  <div class="meta-item"><strong>Selected Use Case:</strong> Option B — Fraud Detection</div>
  <div class="meta-item"><strong>Submission Date:</strong> December 5, 2026</div>
  <div class="meta-item"><strong>Course / Assignment:</strong> MLME — Graded Assignment 1 (20 Marks)</div>
  <div class="meta-item"><strong>Model Artifact Version:</strong> v{meta['model_version']} ({meta['model_name']})</div>
</div>

<div class="repo-box">
  <strong>Mandatory Public Code Repository Proof:</strong>
  <a href="{repo_url}">{repo_url}</a><br/>
  <span style="font-size:8pt; color:#334155;">Contains complete source code (<code>src/</code>, <code>serving/</code>, <code>tests/</code>), serialized artifacts (<code>artifacts/</code>), pinned <code>requirements.txt</code>, optional <code>Dockerfile</code>, and reproducible CLI instructions in <code>README.md</code>.</span>
</div>

<h2>Executive Summary</h2>
<p>
  This engineering report presents a complete, leak-free production machine learning system engineered for <strong>real-time payment fraud detection</strong> under extreme class imbalance (0.1727% fraud across 284,807 transactions). Unlike offline notebook modeling, the system enforces strict chronological partitioning to eliminate temporal look-ahead bias, isolates preprocessing transformations inside serialized Scikit-Learn pipelines fitted strictly on training data, optimizes classification thresholds directly against an asymmetric business cost matrix (missed fraud FN = $111.58 vs. analyst friction FP = $10.00), and exposes both a low-latency FastAPI REST service (<code>/health</code>, <code>/predict</code>) and a vectorized batch scoring CLI (<code>predict_batch.py</code>).
</p>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-val">{rf_m['pr_auc']:.4f}</div>
    <div class="kpi-lbl">Held-Out Test PR-AUC<br/>(vs. 0.0013 random prior)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">{rf_m['f1_macro']:.4f}</div>
    <div class="kpi-lbl">Test F1-Macro<br/>(86.57% Prec / 77.33% Rec)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">${rf_m['net_savings_usd']:,.2f}</div>
    <div class="kpi-lbl">Test Net Cost Savings<br/>(vs. zero detection)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">{seq['p99_ms']:.2f} ms</div>
    <div class="kpi-lbl">Online API p99 Latency<br/>(Batch: {batch['throughput_records_per_sec']:,.0f} rec/s)</div>
  </div>
</div>

<p>
  On the chronological held-out test window (hours 40.35–48.00; 56,962 transactions, 75 frauds), the selected <strong>Class-Weighted Random Forest</strong> (<code>tau* = {meta['optimal_threshold']:.3f}</code>) achieves <strong>PR-AUC = {rf_m['pr_auc']:.4f}</strong>, catches <strong>58 of 75 frauds</strong> with only <strong>9 false positives</strong> across 56,887 legitimate transactions, and reduces expected fraud loss + review cost from $8,368.50 (unmitigated) to <strong>$1,986.86</strong> (a 76.26% cost reduction). Empirical profiling over 500 sequential and 400 concurrent HTTP requests confirms <strong>p50 = {seq['p50_ms']:.2f} ms</strong> and <strong>p99 = {seq['p99_ms']:.2f} ms</strong> online latency, while 11 automated unit/integration tests verify Pydantic schema enforcement, pipeline invariance, and graceful heuristic fallback under primary model failure.
</p>

<div class="callout">
  <strong>Key Engineering Highlights:</strong>
  (1) <em>Zero temporal or preprocessing leakage</em> verified by automated assertions;
  (2) <em>Cost-sensitive learning + validation threshold calibration</em> without synthetic oversampling distortion;
  (3) <em>Decoupled artifact serving</em> with Pydantic v2 finite-float validation (HTTP 422) and heuristic fallback;
  (4) <em>Empirical PSI/KS drift engine</em> detecting covariate shifts across top predictive signals.
</div>

<!-- ==================== PAGE 2 ==================== -->
<div class="page-break"></div>
<h2>1. Problem Formulation, Data Ingestion &amp; Leak-Free Splitting</h2>

<h3>1.1 Mathematical Formulation &amp; Serving Paradigm</h3>
<p>
  Let each incoming payment transaction at authorization time be represented by a raw payload <code>x_raw</code> containing elapsed time <code>Time &isin; [0, &infin;)</code> (seconds), transaction amount <code>Amount &ge; 0</code> (EUR), and 28 anonymized PCA components <code>V1..V28 &isin; R</code>. Row-wise feature engineering maps <code>x_raw</code> deterministically to a 32-dimensional feature vector <code>x &isin; R^32</code> without cross-row aggregation. The model learns a calibrated probability estimator <code>p_hat(Y=1 | x)</code> for binary fraud label <code>Y &isin; {{0, 1}}</code>, mapped to an operational decision <code>y_hat = 1[p_hat &ge; tau*]</code> and tiered risk action (<code>LOW</code>, <code>MEDIUM</code>, <code>HIGH</code>).
</p>
<ul>
  <li><strong>Primary Serving Paradigm (Online REST API):</strong> Synchronous transaction authorization via FastAPI (<code>POST /predict</code>) targeting <code>p99 &lt; 50 ms</code> single-request SLA so card authorization stays non-blocking.</li>
  <li><strong>Secondary Paradigm (Batch CLI):</strong> End-of-day retrospective reconciliation and chargeback auditing via vectorized CLI scoring (<code>serving/predict_batch.py</code>).</li>
</ul>

<h3>1.2 Dataset Selection &amp; Strict Chronological Partitioning</h3>
<p>
  We ingest the open-access <strong>ULB Credit Card Fraud Detection dataset</strong> (OpenML ID <code>42175</code>) via <code>src/fetch_data.py</code> with SHA-256 verification (284,807 transactions over 48.00 hours, 492 frauds = <strong>0.1727%</strong> positive prevalence). Because transaction fraud exhibits temporal bursts, diurnal velocity shifts, and evolving attacker tactics, a naive random or stratified split leaks future transaction neighborhoods into training. Instead, <code>src/data_pipeline.py</code> executes a <strong>strict non-shuffled chronological split</strong> sorted stably by <code>Time</code> ascending:
</p>

<table>
  <thead>
    <tr>
      <th>Partition</th>
      <th>Slice Rule</th>
      <th>Time Window (Hours)</th>
      <th>Transactions</th>
      <th>Fraud Cases</th>
      <th>Fraud Prevalence</th>
      <th>Engineering Role</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Train</strong></td>
      <td>First 60%</td>
      <td style="white-space:nowrap;">{split['train']['time_range_hours'][0]:.2f}–{split['train']['time_range_hours'][1]:.2f} h</td>
      <td>{split['train']['rows']:,}</td>
      <td>{split['train']['frauds']}</td>
      <td>{split['train']['fraud_rate_pct']:.4f}%</td>
      <td>Fit imputers, RobustScaler, model weights, PSI reference stats, &amp; FN cost prior</td>
    </tr>
    <tr>
      <td><strong>Validation</strong></td>
      <td>Next 20%</td>
      <td style="white-space:nowrap;">{split['val']['time_range_hours'][0]:.2f}–{split['val']['time_range_hours'][1]:.2f} h</td>
      <td>{split['val']['rows']:,}</td>
      <td>{split['val']['frauds']}</td>
      <td>{split['val']['fraud_rate_pct']:.4f}%</td>
      <td>Compare model families &amp; tune cost-optimal decision threshold <code>tau*</code></td>
    </tr>
    <tr>
      <td><strong>Test (Holdout)</strong></td>
      <td>Final 20%</td>
      <td style="white-space:nowrap;">{split['test']['time_range_hours'][0]:.2f}–{split['test']['time_range_hours'][1]:.2f} h</td>
      <td>{split['test']['rows']:,}</td>
      <td>{split['test']['frauds']}</td>
      <td>{split['test']['fraud_rate_pct']:.4f}%</td>
      <td>Untouched final generalization, batch throughput, &amp; API load profiling</td>
    </tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig1}" alt="Temporal Split Audit" />
  <div class="fig-cap">Figure 1: Chronological train/validation/test partition sizes, non-overlapping time windows, and natural fraud prevalence shifts across the 48-hour horizon.</div>
</div>

<h3>1.3 Explicit Leakage Audit &amp; Safeguards</h3>
<ul>
  <li><strong>Monotonic Cutoff Assertions:</strong> <code>temporal_train_val_test_split()</code> enforces <code>max(Time_train) &le; min(Time_val)</code> and <code>max(Time_val) &le; min(Time_test)</code> (verified <code>True</code>).</li>
  <li><strong>Raw Time Exclusion:</strong> Raw elapsed <code>Time</code> is dropped from <code>MODEL_FEATURES</code> so tree splits cannot memorize training-window bounds (<code>0–33.4h</code>). Instead, row-wise cyclical features <code>hour_sin</code> and <code>hour_cos</code> encode 24-hour periodicity, and <code>log1p_amount = log(1 + max(Amount, 0))</code> compresses heavy-tailed amounts.</li>
  <li><strong>Train-Only Transformer Fitting:</strong> <code>ColumnTransformer</code> (<code>SimpleImputer(strategy="median")</code> + <code>RobustScaler</code> on <code>Amount</code> and <code>log1p_amount</code>; median imputation on <code>V1..V28</code>, <code>hour_sin</code>, <code>hour_cos</code>) is fitted inside the Scikit-Learn <code>Pipeline</code> strictly on <code>X_train</code> and only <code>.transform()</code>-ed on validation, test, and live inference payloads.</li>
</ul>

<!-- ==================== PAGE 3 ==================== -->
<div class="page-break"></div>
<h2>2. Preprocessing, Baselines &amp; Cost-Sensitive Model Engineering</h2>

<h3>2.1 Imbalance Handling &amp; Metric Justification</h3>
<p>
  With 99.87% legitimate transactions on the held-out test set, raw accuracy is misleading: a trivial all-zero classifier scores <strong>99.868% accuracy</strong> while missing 100% of fraud. Moreover, naive oversampling (e.g., SMOTE) distorts predicted probabilities and risks leaking synthetic interpolations across boundary regions. Instead, we address class skew cleanly through <strong>cost-sensitive class weighting</strong> (<code>class_weight="balanced"</code> / <code>"balanced_subsample"</code>) paired with <strong>validation-set probability threshold calibration</strong> against an explicit financial cost matrix estimated strictly from training data:
</p>
<div class="callout">
  <strong>Asymmetric Cost Formulation:</strong>
  <code>FN_cost = $111.58</code> (empirical mean fraud transaction amount on Train) &nbsp;|&nbsp;
  <code>FP_cost = $10.00</code> (automated step-up challenge &amp; analyst review friction).<br/>
  <code>Expected Cost(tau) = FN(tau) &times; $111.58 + FP(tau) &times; $10.00</code> &nbsp;|&nbsp;
  <code>Net Savings(tau) = (Total Frauds &times; $111.58) &minus; Expected Cost(tau)</code>.
</div>
<p>
  Primary model selection prioritizes <strong>PR-AUC (Average Precision)</strong> because it evaluates precision-recall trade-offs exclusively over the minority fraud class without inflation from true negatives, supplemented by <strong>F1-Macro</strong>, <strong>Recall@80% Precision</strong>, <strong>Recall@90% Precision</strong>, and <strong>Net Cost Savings</strong>.
</p>

<h3>2.2 Comparative Model Evaluation (Held-Out Test Set: 56,962 Txns, 75 Frauds)</h3>
<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Val &tau;*</th>
      <th>PR-AUC</th>
      <th>ROC-AUC</th>
      <th>Precision</th>
      <th>Recall</th>
      <th>F1-Macro</th>
      <th>Rec@80%P</th>
      <th>TP / FP / FN</th>
      <th>Exp. Cost</th>
      <th>Net Savings</th>
    </tr>
  </thead>
  <tbody>
    {model_rows_html}
  </tbody>
</table>

<p>
  <strong>Key Empirical Insights:</strong>
  (1) The simple <em>Heuristic Amount Rule</em> performs worse than random (PR-AUC <code>0.0014</code>, -$4,656.84 net loss), proving transaction size alone cannot separate fraud from high-value legitimate spend.
  (2) <em>Logistic Regression (Balanced)</em> achieves high ROC-AUC (<code>0.9816</code>) but suffers severe precision degradation without aggressive thresholding: at default <code>tau = 0.50</code>, it triggers <strong>2,578 false positives</strong> (-$18,192.56 net loss); tuning <code>tau = 0.990</code> on validation cuts FPs to 68 (+$6,126.38 savings), yet precision remains <code>47.29%</code>.
  (3) <strong>Random Forest (Balanced)</strong> captures non-linear interactions across PCA risk manifolds, achieving the highest Test <strong>PR-AUC (0.8162)</strong>, <strong>F1-Macro (0.9083)</strong>, <strong>86.57% Precision</strong>, <strong>77.33% Recall</strong>, only <strong>9 false positives</strong>, and maximum <strong>$6,381.64 net savings</strong>.
</p>

<div class="fig-box fig-compact">
  <img src="{fig2}" alt="PR and ROC Curves" />
  <div class="fig-cap">Figure 2: Held-out test Precision-Recall (left) and ROC (right) comparison across heuristic, linear, histogram-boosted, and random forest models.</div>
</div>

<!-- ==================== PAGE 4 ==================== -->
<div class="page-break"></div>
<h3>2.3 Validation Threshold Calibration &amp; Feature Attribution</h3>
<p>
  Figure 3 demonstrates how sweeping the classification threshold <code>tau &isin; [0.05, 0.99]</code> on the <strong>validation partition</strong> balances missed-fraud loss against false-alert friction. Very low thresholds (&lt;0.15) flood operations with false positives, whereas thresholds above 0.60 sacrifice recall on genuine fraud. The cost-minimizing optimum <strong><code>tau* = {meta['optimal_threshold']:.3f}</code></strong> aligns closely with the peak F1-Macro plateau and generalizes cleanly to the held-out test set without overfitting.
</p>

<div class="fig-box">
  <img src="{fig3}" alt="Validation Threshold Cost Curve" />
  <div class="fig-cap">Figure 3: Validation expected business cost (USD) and F1-Macro across probability thresholds, identifying optimal cutoff tau* = {meta['optimal_threshold']:.3f}.</div>
</div>

<div class="fig-box">
  <img src="{fig4}" alt="Test Confusion Matrix and Feature Importances" />
  <div class="fig-cap">Figure 4: Held-out test confusion matrix at tau* = {meta['optimal_threshold']:.3f} (left: 58 TP, 9 FP, 17 FN, 56,878 TN) and top-10 permutation importances measured by PR-AUC drop (right).</div>
</div>

<p>
  Permutation importance on the held-out test set (Figure 4, right) confirms that fraud separation is driven primarily by components <code>V4</code> (mean PR-AUC drop <code>0.0585</code>), <code>V14</code> (<code>0.0400</code>), <code>V12</code> (<code>0.0327</code>), <code>V11</code> (<code>0.0108</code>), and <code>V10</code> (<code>0.0095</code>). All preprocessing and inference artifacts are serialized cleanly via <code>joblib</code> (<code>artifacts/model_pipeline.joblib</code>, <code>artifacts/baseline_pipeline.joblib</code>) alongside immutable configuration metadata (<code>artifacts/model_metadata.json</code>) and training distribution baselines (<code>artifacts/reference_stats.json</code>).
</p>

<!-- ==================== PAGE 5 ==================== -->
<div class="page-break"></div>
<h2>3. Production System Architecture &amp; Inference Design</h2>

<h3>3.1 End-to-End Architecture &amp; Artifact Decoupling</h3>
<p>
  Training and serving are strictly decoupled across separate modules and serialized contracts. The training pipeline (<code>src/train.py</code>) emits self-contained <code>joblib</code> pipelines and JSON metadata, while the serving layer (<code>serving/app.py</code>, <code>serving/predict_batch.py</code>) loads artifacts once at startup via FastAPI <code>lifespan</code> management—never importing training routines or raw training datasets at inference time.
</p>

<div class="fig-box">
<svg viewBox="0 0 820 265" width="100%" xmlns="http://www.w3.org/2000/svg" style="background:#f8fafc; border:1px solid #cbd5e1; border-radius:6px;">
  <defs>
    <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
      <path d="M0,0 L0,6 L8,3 z" fill="#1f4e78"/>
    </marker>
    <marker id="arrow-red" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
      <path d="M0,0 L0,6 L8,3 z" fill="#b91c1c"/>
    </marker>
  </defs>
  <!-- Offline Zone -->
  <rect x="12" y="12" width="355" height="240" rx="6" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5"/>
  <text x="24" y="30" font-size="11" font-weight="bold" fill="#1e3a8a">OFFLINE TRAINING &amp; CALIBRATION PIPELINE</text>
  <rect x="24" y="44" width="145" height="44" rx="5" fill="#ffffff" stroke="#1f4e78" stroke-width="1.3"/>
  <text x="96" y="63" font-size="9.5" font-weight="bold" text-anchor="middle" fill="#0f2942">src/fetch_data.py</text>
  <text x="96" y="77" font-size="8" text-anchor="middle" fill="#475569">OpenML 42175 + SHA-256</text>

  <rect x="200" y="44" width="152" height="44" rx="5" fill="#ffffff" stroke="#1f4e78" stroke-width="1.3"/>
  <text x="276" y="63" font-size="9.5" font-weight="bold" text-anchor="middle" fill="#0f2942">src/data_pipeline.py</text>
  <text x="276" y="77" font-size="8" text-anchor="middle" fill="#475569">Chronological Split + Audit</text>

  <rect x="24" y="112" width="145" height="50" rx="5" fill="#ffffff" stroke="#1f4e78" stroke-width="1.3"/>
  <text x="96" y="132" font-size="9.5" font-weight="bold" text-anchor="middle" fill="#0f2942">src/train.py</text>
  <text x="96" y="146" font-size="8" text-anchor="middle" fill="#475569">Balanced RF / HGB / LR</text>
  <text x="96" y="157" font-size="7.5" text-anchor="middle" fill="#475569">Val Cost Threshold tau*</text>

  <rect x="200" y="112" width="152" height="50" rx="5" fill="#1f4e78" stroke="#0f2942" stroke-width="1.3"/>
  <text x="276" y="131" font-size="9.5" font-weight="bold" text-anchor="middle" fill="#ffffff">artifacts/ (Immutable)</text>
  <text x="276" y="144" font-size="7.8" text-anchor="middle" fill="#dbeafe">model_pipeline.joblib</text>
  <text x="276" y="155" font-size="7.8" text-anchor="middle" fill="#dbeafe">metadata + ref_stats.json</text>

  <rect x="24" y="186" width="328" height="50" rx="5" fill="#ffffff" stroke="#0f766e" stroke-width="1.3"/>
  <text x="188" y="206" font-size="9.5" font-weight="bold" text-anchor="middle" fill="#0f766e">src/monitoring.py &amp; src/evaluate.py</text>
  <text x="188" y="221" font-size="8" text-anchor="middle" fill="#334155">PSI / KS Drift Checks, PR-AUC Curves &amp; Retrain Trigger Gate</text>

  <!-- Online Zone -->
  <rect x="385" y="12" width="423" height="240" rx="6" fill="#f0fdf4" stroke="#86efac" stroke-width="1.5"/>
  <text x="397" y="30" font-size="11" font-weight="bold" fill="#166534">DECOUPLED PRODUCTION SERVING LAYER</text>

  <rect x="398" y="44" width="128" height="44" rx="5" fill="#ffffff" stroke="#15803d" stroke-width="1.3"/>
  <text x="462" y="63" font-size="9.5" font-weight="bold" text-anchor="middle" fill="#14532d">Client / Gateway</text>
  <text x="462" y="77" font-size="8" text-anchor="middle" fill="#475569">POST /predict (JSON)</text>

  <rect x="548" y="44" width="122" height="44" rx="5" fill="#ffffff" stroke="#15803d" stroke-width="1.3"/>
  <text x="609" y="63" font-size="9.5" font-weight="bold" text-anchor="middle" fill="#14532d">schemas.py</text>
  <text x="609" y="77" font-size="8" text-anchor="middle" fill="#475569">Pydantic v2 + NaN/422</text>

  <rect x="688" y="44" width="108" height="44" rx="5" fill="#15803d" stroke="#14532d" stroke-width="1.3"/>
  <text x="742" y="63" font-size="9.5" font-weight="bold" text-anchor="middle" fill="#ffffff">app.py Scoring</text>
  <text x="742" y="77" font-size="8" text-anchor="middle" fill="#dcfce7">Prob + Risk Tier</text>

  <rect x="548" y="114" width="248" height="44" rx="5" fill="#fef2f2" stroke="#b91c1c" stroke-width="1.3" stroke-dasharray="4,2"/>
  <text x="672" y="133" font-size="9.2" font-weight="bold" text-anchor="middle" fill="#991b1b">Graceful Degradation Fallback</text>
  <text x="672" y="147" font-size="7.8" text-anchor="middle" fill="#7f1d1d">Prior + Bounded Amount Heuristic (fallback_used=true)</text>

  <rect x="398" y="186" width="192" height="50" rx="5" fill="#ffffff" stroke="#1f4e78" stroke-width="1.3"/>
  <text x="494" y="206" font-size="9.5" font-weight="bold" text-anchor="middle" fill="#0f2942">predict_batch.py (CLI)</text>
  <text x="494" y="221" font-size="8" text-anchor="middle" fill="#475569">Vectorized CSV -&gt; 215k rec/sec</text>

  <rect x="606" y="186" width="190" height="50" rx="5" fill="#ffffff" stroke="#1f4e78" stroke-width="1.3"/>
  <text x="701" y="206" font-size="9.5" font-weight="bold" text-anchor="middle" fill="#0f2942">benchmark.py &amp; pytest</text>
  <text x="701" y="221" font-size="8" text-anchor="middle" fill="#475569">p50/p95/p99 + 11 Integrity Tests</text>

  <!-- Arrows -->
  <line x1="169" y1="66" x2="198" y2="66" stroke="#1f4e78" stroke-width="1.4" marker-end="url(#arrow)"/>
  <line x1="276" y1="88" x2="130" y2="112" stroke="#1f4e78" stroke-width="1.4" marker-end="url(#arrow)"/>
  <line x1="169" y1="137" x2="198" y2="137" stroke="#1f4e78" stroke-width="1.4" marker-end="url(#arrow)"/>
  <line x1="352" y1="137" x2="546" y2="66" stroke="#1f4e78" stroke-width="1.4" marker-end="url(#arrow)"/>
  <line x1="352" y1="148" x2="494" y2="184" stroke="#1f4e78" stroke-width="1.4" marker-end="url(#arrow)"/>
  <line x1="526" y1="66" x2="546" y2="66" stroke="#1f4e78" stroke-width="1.4" marker-end="url(#arrow)"/>
  <line x1="670" y1="66" x2="686" y2="66" stroke="#1f4e78" stroke-width="1.4" marker-end="url(#arrow)"/>
  <line x1="742" y1="88" x2="742" y2="112" stroke="#b91c1c" stroke-width="1.3" stroke-dasharray="3,2" marker-end="url(#arrow-red)"/>
  <line x1="276" y1="162" x2="276" y2="184" stroke="#1f4e78" stroke-width="1.4" marker-end="url(#arrow)"/>
</svg>
  <div class="fig-cap">Figure 5: Decoupled production ML system architecture separating offline training/calibration from online REST &amp; batch inference.</div>
</div>

<h3>3.2 API Contracts, Error Handling &amp; Batch CLI</h3>
<div class="two-col">
  <div>
    <p><strong>Online REST Interface (<code>serving/app.py</code>):</strong></p>
    <ul>
      <li><code>GET /health</code>: Reports <code>status</code> (<code>healthy</code>/<code>degraded</code>), loaded model name/version, active threshold <code>tau*</code>, and process uptime.</li>
      <li><code>POST /predict</code>: Validates <code>TransactionPayload</code> via Pydantic v2 (<code>extra="forbid"</code>, <code>Amount &ge; 0</code>, <code>Time &ge; 0</code>, non-blank <code>transaction_id</code>, and finite-float checks rejecting <code>NaN</code>/<code>&plusmn;Inf</code> with HTTP <code>422</code>).</li>
      <li>Returns <code>fraud_probability</code>, binary <code>is_fraud</code>, <code>risk_tier</code> (<code>HIGH &ge; tau*</code>, <code>MEDIUM &ge; 0.5&tau;*</code>, <code>LOW</code>), <code>latency_ms</code>, and <code>fallback_used</code>.</li>
    </ul>
  </div>
  <div>
    <p><strong>Batch Scoring CLI (<code>serving/predict_batch.py</code>):</strong></p>
    <ul>
      <li>Accepts unseen CSV inputs (<code>--input</code>, <code>--output</code>), validates all 30 required raw columns, preserves or assigns <code>record_id</code>, and executes single-pass vectorized scoring.</li>
      <li>Writes scored CSV outputs with calibrated risk tiers and logs total execution duration and throughput (<code>records/sec</code>).</li>
      <li><strong>Containerization:</strong> An optional <code>Dockerfile</code> (<code>python:3.9-slim</code>) and pinned <code>requirements.txt</code> guarantee identical execution locally or in containers.</li>
    </ul>
  </div>
</div>

<!-- ==================== PAGE 6 ==================== -->
<div class="page-break"></div>
<h2>4. Empirical Profiling, Robustness &amp; Drift Monitoring Strategy</h2>

<h3>4.1 Empirical Latency &amp; Throughput Profiling</h3>
<p>
  Using <code>serving/benchmark.py</code> against a live Uvicorn worker serving real payloads sampled from the held-out test split (after 20 warm-up calls), we profiled <strong>500 sequential requests</strong>, <strong>400 concurrent requests across 8 worker threads</strong>, and a full <strong>56,962-row batch CLI run</strong>:
</p>

<table>
  <thead>
    <tr>
      <th>Workload Mode</th>
      <th>Sample Size</th>
      <th>Mean (ms)</th>
      <th>p50 (ms)</th>
      <th>p95 (ms)</th>
      <th>p99 (ms)</th>
      <th>Max (ms)</th>
      <th>Throughput</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Online API (Sequential)</strong></td>
      <td>{seq['requests']} requests</td>
      <td>{seq['mean_ms']:.2f}</td>
      <td>{seq['p50_ms']:.2f}</td>
      <td>{seq['p95_ms']:.2f}</td>
      <td><strong>{seq['p99_ms']:.2f}</strong></td>
      <td>{seq['max_ms']:.2f}</td>
      <td>{seq['throughput_rps']:.2f} req/sec</td>
    </tr>
    <tr>
      <td><strong>Online API (8 Concurrent)</strong></td>
      <td>{conc['requests']} requests</td>
      <td>{conc['mean_ms']:.2f}</td>
      <td>{conc['p50_ms']:.2f}</td>
      <td>{conc['p95_ms']:.2f}</td>
      <td><strong>{conc['p99_ms']:.2f}</strong></td>
      <td>{conc['max_ms']:.2f}</td>
      <td>{conc['throughput_rps']:.2f} req/sec</td>
    </tr>
    <tr>
      <td><strong>Batch CLI (Vectorized)</strong></td>
      <td>{batch['records_scored']:,} records</td>
      <td colspan="5">Total wall-clock runtime: <strong>{batch['elapsed_seconds']:.3f} s</strong> ({batch['flagged_fraud_count']} flagged)</td>
      <td><strong>{batch['throughput_records_per_sec']:,.1f} rec/sec</strong></td>
    </tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig5}" alt="Latency Profile Histogram" />
  <div class="fig-cap">Figure 6: Empirical HTTP end-to-end latency histograms for sequential (left) and 8-worker concurrent load (right), marking p50, p95, and p99 percentiles.</div>
</div>

<p>
  <strong>Profiling Diagnosis:</strong> Sequential online scoring easily satisfies the <code>&lt; 50 ms</code> SLA (<code>p99 = {seq['p99_ms']:.2f} ms</code>), whereas 8-worker concurrency increases tail latency (<code>p99 = {conc['p99_ms']:.2f} ms</code>) because the serialized <code>RandomForestClassifier</code> retains <code>n_jobs=-1</code> from training and constructs a 1-row <code>pandas.DataFrame</code> per HTTP call, causing Joblib thread-pool contention inside a single Uvicorn process. Setting <code>n_jobs=1</code> at inference time or exporting to ONNX Runtime with direct NumPy arrays eliminates this dispatch overhead and enables linear scaling across multi-worker Gunicorn/Uvicorn processes.
</p>

<h3>4.2 Edge-Case Handling &amp; Graceful Fallback Reliability</h3>
<table>
  <thead>
    <tr>
      <th>Failure / Edge-Case Scenario</th>
      <th>System Mechanism</th>
      <th>Observed Behavior &amp; Test Coverage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>NaN</code>, <code>+Inf</code>, <code>-Inf</code>, or negative <code>Amount</code></td>
      <td>Pydantic v2 finite-float &amp; bound validators</td>
      <td>Gracefully rejected at gateway with HTTP <code>422</code> (<code>test_schemas.py</code>)</td>
    </tr>
    <tr>
      <td>Missing feature key or extra unexpected field</td>
      <td>Strict schema + <code>ConfigDict(extra="forbid")</code></td>
      <td>Gracefully rejected with structured field-level HTTP <code>422</code> (<code>test_api.py</code>)</td>
    </tr>
    <tr>
      <td>Extreme numeric outlier (e.g., <code>Amount = $250,000</code>)</td>
      <td><code>log1p</code> compression + IQR-based <code>RobustScaler</code></td>
      <td>Bounded finite output without overflow; HTTP <code>200</code> (<code>test_api.py</code>)</td>
    </tr>
    <tr>
      <td>Missing numeric values in batch/pipeline inputs</td>
      <td>Train-fitted <code>SimpleImputer(strategy="median")</code></td>
      <td>Imputed deterministically without NaN propagation (<code>test_pipeline.py</code>)</td>
    </tr>
    <tr>
      <td>Primary model inference exception / missing file</td>
      <td><code>try/except</code> circuit fallback in <code>app.py</code></td>
      <td>Falls back to prior + amount heuristic (<code>fallback_used=True</code>) or HTTP <code>503</code> if metadata absent</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 7 ==================== -->
<div class="page-break"></div>
<h3>4.3 Operational Drift Monitoring Blueprint (PSI, KS &amp; Concept Drift)</h3>
<p>
  Production fraud distributions shift continuously due to macroeconomic inflation, merchant category changes, and adversarial adaptation. Using <code>src/monitoring.py</code>, reference quantile histograms and 10,000-row subsamples from the training partition are persisted in <code>artifacts/reference_stats.json</code> and evaluated continuously against sliding production windows via <strong>Population Stability Index (PSI)</strong> and the <strong>two-sample Kolmogorov-Smirnov (KS) test</strong>.
</p>

<table>
  <thead>
    <tr>
      <th>Monitored Signal</th>
      <th>Clean Test PSI</th>
      <th>Clean KS Stat</th>
      <th>Clean Status</th>
      <th>Shifted Batch PSI</th>
      <th>Shifted KS Stat</th>
      <th>Shifted Status</th>
    </tr>
  </thead>
  <tbody>
    {drift_rows_html}
  </tbody>
</table>

<div class="fig-box">
  <img src="{fig6}" alt="PSI Drift Comparison" />
  <div class="fig-cap">Figure 7: PSI comparison (symlog scale) between clean held-out test transactions and a simulated covariate shift (Amount &times; 1.45 + 15, V4 shifted by &minus;0.9).</div>
</div>

<div class="callout">
  <strong>Concrete Production Alerting &amp; Retraining Policy:</strong>
  <ul>
    <li><strong>Data Drift (Hourly Tumbling Windows):</strong> Log PSI &amp; KS on top-6 importance features + <code>Amount</code> + <code>prediction_probability</code>. Warning alert at <code>PSI &ge; 0.10</code>; critical PagerDuty/Slack alert at <code>PSI &ge; 0.25</code> (with <code>KS p &lt; 0.01</code>) on &ge; 2 key features or prediction scores. Notice that even between Train (0–33.4h) and Test (40.4–48.0h), <code>V11</code> (PSI 0.4424) and <code>V12</code> (PSI 0.2982) exhibit diurnal shift while prediction scores remain stable (PSI 0.0022), demonstrating why joint feature + score tracking prevents alert fatigue.</li>
    <li><strong>System Telemetry (Prometheus / Grafana):</strong> Track RPS, <code>p50/p95/p99</code> latency (page if <code>p99 &gt; 50 ms</code> for 5 min), HTTP <code>4xx</code> schema-rejection spikes (upstream serializer bug), HTTP <code>5xx</code> (page if <code>&gt; 0.5%</code>), and <code>fallback_used</code> rate (page immediately if <code>&gt; 0%</code>).</li>
    <li><strong>Concept Drift &amp; Automated Retraining:</strong> Join scoring logs with delayed issuer chargeback labels at <code>T+7</code> and <code>T+30</code> days to compute rolling Precision@Alert and Recall. Trigger automated pipeline retraining when rolling Precision drops &gt; 10% below baseline (86.6%) or &ge; 3 critical PSI breaches persist for 24 hours; promote candidate models only after shadow-mode validation beats incumbent PR-AUC and net cost savings.</li>
  </ul>
</div>

<!-- ==================== PAGE 8 ==================== -->
<div class="page-break"></div>
<h2>5. Verification, Limitations &amp; Production Roadmap</h2>

<h3>5.1 Automated Verification Summary</h3>
<ul>
  <li><strong>Unit &amp; Integration Tests (<code>pytest -v</code>):</strong> <strong>11 / 11 tests passed</strong> in <code>1.12 s</code> covering Pydantic schema boundaries (<code>test_schemas.py</code>), strict chronological monotonicity and outlier/NaN pipeline invariance (<code>test_pipeline.py</code>), and FastAPI <code>/health</code>, <code>/predict</code>, HTTP <code>422</code> rejection, and runtime fallback degradation (<code>test_api.py</code>).</li>
  <li><strong>Standalone Re-Evaluation (<code>src/evaluate.py</code>):</strong> Verified independently that serialized <code>model_pipeline.joblib</code> reproduces exact test PR-AUC (<code>0.8162</code>) and net savings (<code>$6,381.64</code>) from disk without invoking training code.</li>
</ul>

<h3>5.2 Current Limitations &amp; Next Engineering Steps</h3>
<ol>
  <li><strong>Single-Row Concurrency Bottleneck:</strong> Replace <code>n_jobs=-1</code> during online inference with <code>n_jobs=1</code> (or ONNX Runtime export) and deploy behind multi-worker Uvicorn/Gunicorn to sustain sub-5 ms <code>p99</code> under high concurrency.</li>
  <li><strong>Probability Calibration:</strong> Random Forest raw vote proportions can be post-calibrated via out-of-fold Platt scaling or isotonic regression (<code>CalibratedClassifierCV</code>) on the validation split for tighter expected-loss estimation.</li>
  <li><strong>Stateful Velocity Features:</strong> Incorporating online sliding-window aggregates (e.g., cardholder 10-minute transaction count and cumulative spend via Redis feature store) would capture rapid card-testing bursts beyond single-event PCA vectors.</li>
</ol>

<h2>6. Code Repository &amp; Reproducibility Proof</h2>
<div class="repo-box">
  <strong>Public Git Repository Link:</strong>
  <a href="{repo_url}">{repo_url}</a>
</div>

<p>
  The repository follows standard ML engineering layout with pinned dependencies in <code>requirements.txt</code> (Scikit-Learn <code>1.6.1</code>, FastAPI <code>0.128.8</code>, Pydantic <code>2.13.5</code>, Pandas <code>2.3.3</code>, NumPy <code>2.0.2</code>, SciPy <code>1.13.1</code>, Joblib <code>1.5.3</code>, Uvicorn <code>0.39.0</code>, Pytest <code>8.4.2</code>) and an optional <code>Dockerfile</code>. Every reported metric, artifact, and figure in this document is deterministically reproducible via the commands below:
</p>

<pre># 1. Environment setup
python3 -m venv .venv &amp;&amp; source .venv/bin/activate
pip install -r requirements.txt

# 2. Data ingestion, leak-free training, and artifact export
python src/fetch_data.py
python src/train.py

# 3. Standalone evaluation, drift simulation, and verification tests
python src/evaluate.py
python src/monitoring.py
pytest -v

# 4. Online REST server, batch scoring CLI, and empirical profiling
uvicorn serving.app:app --host 0.0.0.0 --port 8000
python serving/predict_batch.py --input artifacts/test_split_holdout.csv --output artifacts/batch_predictions_holdout.csv
python serving/benchmark.py --sequential 500 --concurrent 400 --workers 8</pre>

</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HTML report for Chrome PDF export.")
    parser.add_argument("--student-id", default="2023HT01001")
    parser.add_argument("--student-name", default="Niveda V")
    parser.add_argument("--repo-url", default="https://github.com/nivedav/mini-production-ml-system")
    parser.add_argument("--out-html", type=Path, default=PROJECT_ROOT / "reports" / "report.html")
    args = parser.parse_args()

    html = build_html(args.student_id, args.student_name, args.repo_url)
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html, encoding="utf-8")
    print(f"Wrote HTML report to {args.out_html}")


if __name__ == "__main__":
    main()
