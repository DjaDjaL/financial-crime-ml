"""Project 2A, step 8: replay payments one at a time and measure the scoring latency.

The user story in the README asks for "each transaction scored in < 100 ms with its three main reasons". Latency is
measured on the scorer itself (in the Python process: model input, 1,021 trees, calibration, decision, SHAP), and
separately through the HTTP API in the script when FastAPI is installed. p50 = median (a typical payment); p95 =
the time under which 95 % of payments are scored (the slow tail, which is what a payment network cares about).
Measured on one laptop, without network: an order of magnitude, not a guarantee.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd


def replay_latency(score_fn, payments: pd.DataFrame, n: int = 500) -> dict[str, float]:
    """Calls score_fn on n single-row frames, in time order; returns p50, p95 and max in milliseconds."""
    times = []
    for i in range(min(n, len(payments))):
        row = payments.iloc[[i]]
        start = time.perf_counter()
        score_fn(row)
        times.append(1000 * (time.perf_counter() - start))
    t = np.array(times)
    return {"n": float(len(t)), "p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
            "max_ms": float(t.max())}


def batch_throughput(score_fn, payments: pd.DataFrame) -> float:
    """Payments scored per second when sent in one batch (overnight re-scoring, back-testing)."""
    start = time.perf_counter()
    score_fn(payments)
    return len(payments) / (time.perf_counter() - start)
