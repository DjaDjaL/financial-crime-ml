"""Deterministic evaluation of agent runs against the truth (project 2B, step 7). The LLM judge comes in step 10.

The truth is in the `eval_*` columns of the alert files, read ONLY here, never by the agent.
Measures, per (model, mode):
- reliability: share of valid reports, rejected submissions (schema, invented citations, wording), errors;
- decision: accuracy, precision / recall / F1 of "escalate" against eval_is_laundering, ROC-AUC of the stated
  confidence, Wilson 95 % interval for the accuracy (a binomial interval that behaves well for small n);
- re-weighting: the test cases are drawn 50 / 50, but real alerts are 59 % laundering; precision at the real mix is
  TPR x pi / (TPR x pi + FPR x (1 - pi)) with pi the real share (recall does not depend on the mix);
- typology: on laundering cases that belong to a documented pattern, share where the agent names that pattern;
- cost: LLM calls, tool calls, tokens, estimated USD, seconds.
The "model alone" reference: escalate when the calibrated probability >= 0.5, on the same cases.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def cost_usd(usage: dict[str, int], prices: dict[str, float]) -> float:
    """List-price estimate. Cache reads are billed at ~10 % of input and cache writes at ~125 % (platform pricing);
    we use those two factors for every model, which is close enough for a budget guard."""
    inp = usage.get("input_tokens", 0) + 0.1 * usage.get("cache_read_input_tokens", 0) + 1.25 * usage.get(
        "cache_creation_input_tokens", 0)  # fmt: skip
    return (inp * prices["input"] + usage.get("output_tokens", 0) * prices["output"]) / 1e6


def decision_metrics(y: np.ndarray, pred: np.ndarray, conf: np.ndarray | None, real_share: float) -> dict[str, Any]:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    n, tp = len(y), int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    acc = (tp + tn) / n if n else float("nan")
    lo, hi = wilson(tp + tn, n)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    prec_real = rec * real_share / (rec * real_share + fpr * (1 - real_share)) if rec == rec and fpr == fpr and (
        rec * real_share + fpr * (1 - real_share)) > 0 else float("nan")  # fmt: skip
    auc = float("nan")
    if conf is not None and len(set(y)) == 2 and not np.isnan(conf).any():
        auc = roc_auc_score(y, conf)
    return {"n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": acc, "acc_ci_low": lo, "acc_ci_high": hi,
            "precision": prec, "recall": rec, "f1": f1, "precision_at_real_mix": prec_real,
            "auc_confidence": auc}  # fmt: skip


def evaluate_runs(runs: list[dict[str, Any]], labels: pd.DataFrame, alerts: pd.DataFrame,
                  prices: dict[str, dict[str, float]],
                  real_share: float) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Returns (one row per run with its scores, one summary row per (model, mode) + the model-alone reference)."""
    rows = []
    for r in runs:
        rep = r.get("report") or {}
        rows.append({
            "alert_id": r["alert_id"], "model": r["model"], "mode": r["mode"], "status": r["status"],
            "escalate": None if not rep else int(rep["recommendation"] == "escalate"),
            "confidence": rep.get("confidence"), "typology": rep.get("typology"),
            "rejected_submissions": len(r.get("report_errors", [])),
            "invented_citations": sum(any(e.startswith("citations") for e in errs)
                                      for errs in r.get("report_errors", [])),
            "untraced_numbers": len(r.get("untraced_numbers", [])),
            "tool_calls": len(r.get("tool_calls", [])), "llm_calls": r.get("llm_calls", 0),
            "input_tokens": r.get("usage", {}).get("input_tokens", 0),
            "output_tokens": r.get("usage", {}).get("output_tokens", 0),
            "cost_usd": cost_usd(r.get("usage", {}), prices.get(r["model"], {"input": 0, "output": 0})),
            "seconds": r.get("seconds", 0.0),
        })  # fmt: skip
    per = pd.DataFrame(rows).merge(labels, on="alert_id", how="left", validate="many_to_one")
    summary = []
    for (model, mode), g in per.groupby(["model", "mode"], sort=False):
        ok = g[g["status"] == "ok"]
        m = decision_metrics(ok["eval_is_laundering"], ok["escalate"], ok["confidence"].astype(float).to_numpy(),
                             real_share)  # fmt: skip
        pat = ok[(ok["eval_is_laundering"] == 1) & ok["eval_pattern_type"].notna()]
        summary.append({
            "model": model, "mode": mode, "cases": len(g), "valid_reports": len(ok) / len(g),
            "errors": int((g["status"] == "error").sum()), **m,
            "typology_hit_on_patterns": (pat["typology"] == pat["eval_pattern_type"]).mean() if len(pat) else np.nan,
            "rejected_per_case": g["rejected_submissions"].mean(),
            "invented_citation_cases": int((g["invented_citations"] > 0).sum()),
            "tool_calls": g["tool_calls"].mean(), "llm_calls": g["llm_calls"].mean(),
            "input_tokens": g["input_tokens"].mean(), "output_tokens": g["output_tokens"].mean(),
            "cost_usd_per_case": g["cost_usd"].mean(), "seconds_per_case": g["seconds"].mean(),
        })  # fmt: skip
    ref = alerts.merge(labels, on="alert_id")
    ref = ref[ref["alert_id"].isin(per["alert_id"])]
    m = decision_metrics(ref["eval_is_laundering"], (ref["probability"] >= 0.5).astype(int),
                         ref["probability"].to_numpy(), real_share)  # fmt: skip
    summary.append({"model": "LightGBM (step 6)", "mode": "probability >= 0.5", "cases": len(ref), "valid_reports": 1.0,
                    "errors": 0, **m})  # fmt: skip
    return per, pd.DataFrame(summary)
