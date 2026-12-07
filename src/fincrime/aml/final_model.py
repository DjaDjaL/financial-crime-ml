"""Project 2B, step 6: helpers for the final LightGBM (seeds, calibration, per-alert explanations).

- `sample_parquet`: the training sample (all laundering + a share of the rest) drawn with numpy from a parquet table,
  batch by batch, for any seed: no Spark needed once step 4 has written aml_features_all.parquet.
- `calibration_table`, `expected_calibration_error`, `brier`: is "10 %" really 10 %? (step-3 document, B3).
- `top_reasons`: the per-alert explanation an analyst (and later the investigation agent) reads: the features that
  pushed the score up the most, from LightGBM's own TreeSHAP values (`predict(..., pred_contrib=True)`).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from fincrime.aml.data import TARGET
from fincrime.aml.model_features import iter_parquet


def sample_parquet(path: str, columns: list[str], where: dict[str, str], neg_rate: float, seed: int,
                   batch_size: int = 500_000) -> pd.DataFrame:  # fmt: skip
    """All rows with label 1 + each other row with probability `neg_rate` (numpy generator seeded by `seed`)."""
    rng = np.random.default_rng(seed)
    cols = sorted(set(columns) | {TARGET})
    parts = []
    for b in iter_parquet(path, cols, batch_size, where):
        keep = (b[TARGET].to_numpy() == 1) | (rng.random(len(b)) < neg_rate)
        parts.append(b[keep])
    return pd.concat(parts, ignore_index=True)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error between probability and outcome (0 = perfect; lower is better)."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def calibration_table(y: np.ndarray, p: np.ndarray, edges: tuple[float, ...] = (0, 0.001, 0.01, 0.05, 0.1, 0.25,
                      0.5, 0.75, 1.0000001)) -> pd.DataFrame:  # fmt: skip
    """Rows grouped by predicted probability: count, mean predicted, observed laundering rate.

    Bins are uneven on purpose: with 0.1 % positives almost every row is below 0.1 %; what matters for alerts is the
    upper bins.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.digitize(p, edges[1:-1])
    rows = []
    for k in range(len(edges) - 1):
        m = b == k
        if m.any():
            rows.append({"bin": f"[{edges[k]:g}, {min(edges[k + 1], 1):g})", "rows": int(m.sum()),
                         "mean_predicted": p[m].mean(), "observed_rate": y[m].mean()})  # fmt: skip
    return pd.DataFrame(rows).set_index("bin")


def expected_calibration_error(y: np.ndarray, p: np.ndarray, edges: tuple[float, ...] | None = None) -> float:
    """ECE = sum over bins of (share of rows) x |mean predicted - observed rate|."""
    t = calibration_table(y, p) if edges is None else calibration_table(y, p, edges)
    w = t["rows"] / t["rows"].sum()
    return float((w * (t["mean_predicted"] - t["observed_rate"]).abs()).sum())


def top_reasons(contrib: np.ndarray, features: list[str], values: pd.DataFrame, k: int = 5) -> list[str]:
    """For each row: JSON list of the k features with the largest POSITIVE contribution (log-odds), with the value.

    `contrib` = LightGBM pred_contrib output: one column per feature + a last column for the base value (ignored).
    """
    c = np.asarray(contrib)[:, : len(features)]
    out = []
    for i in range(c.shape[0]):
        order = np.argsort(-c[i])[:k]
        reasons = []
        for j in order:
            if c[i, j] <= 0:
                break
            v = values.iloc[i][features[j]]
            v = None if pd.isna(v) else (float(v) if isinstance(v, (int, float, np.number)) else str(v))
            reasons.append({"feature": features[j], "value": v, "contribution": round(float(c[i, j]), 4)})
        out.append(json.dumps(reasons))
    return out
