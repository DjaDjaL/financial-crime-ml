"""Project 2A, step 8: drift monitoring. Does today's data still look like the data the model learned on?

Why monitor
-----------
A model is trained on the past. Fraudsters change methods, the bank launches products, a partner changes a data
feed: the inputs drift, and the model can degrade silently. Labels arrive late (a chargeback takes weeks), so
performance cannot be measured on the day. Monitoring therefore watches three things, from fastest to slowest:
1. Input drift (no label needed): do the columns have the same distribution as in training?
2. Output drift (no label needed): same distribution of scores, same share of reviews and blocks?
3. Performance with lagged labels: PR-AUC, precision of reviews, good customers blocked, once labels arrive.

The PSI (population stability index)
------------------------------------
Cut the reference sample (training) into 10 bins of equal size; in each bin compare the share of the reference
(e) and of the current period (a):  PSI = sum over bins of (a - e) x ln(a / e).
- 0 when the two distributions are identical; grows with the difference; symmetric in a and e.
- Industry convention (credit scoring, not a statistical law): < 0.1 stable, 0.1-0.25 moderate shift (look at it),
  > 0.25 major shift (act). These thresholds are conventions, which is why the report gives the values.
- Here two additions to the common definition: MISSING values get their own bin (in this data, a column becoming
  more often empty is itself a drift), and CATEGORICAL columns use one bin per category (no quantiles).
- Empty bins get a small floor (1e-4) so that ln(a / e) stays finite.
Limits: PSI depends on the binning, and on large samples tiny meaningless shifts can still show; it says THAT a
column moved, not whether the model got worse (that needs labels, point 3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FLOOR = 1e-4


def _shares(codes: np.ndarray, n_bins: int) -> np.ndarray:
    counts = np.bincount(codes, minlength=n_bins).astype("float64")
    return np.clip(counts / max(1, len(codes)), FLOOR, None)


def psi_column(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI of one column (numeric: quantile bins of the reference + a missing bin; categorical: one bin per value)."""
    if not pd.api.types.is_numeric_dtype(reference.dtype):  # categories, text (object or pandas "str")
        ref = reference.astype("object").where(reference.notna(), "__missing__").astype(str)
        cur = current.astype("object").where(current.notna(), "__missing__").astype(str)
        levels = pd.Index(sorted(set(ref.unique()) | set(cur.unique())))
        e = _shares(levels.get_indexer(ref), len(levels))
        a = _shares(levels.get_indexer(cur), len(levels))
    else:
        r = pd.to_numeric(reference, errors="coerce").to_numpy(dtype="float64")
        c = pd.to_numeric(current, errors="coerce").to_numpy(dtype="float64")
        known = r[~np.isnan(r)]
        inner = np.unique(np.quantile(known, np.linspace(0, 1, bins + 1))[1:-1]) if len(known) else np.array([])
        edges = np.concatenate([[-np.inf], inner, [np.inf]])  # a constant column gives a single value bin
        n = len(edges)  # n - 1 value bins + 1 missing bin

        def codes(v: np.ndarray) -> np.ndarray:
            out = np.full(len(v), n - 1)  # missing bin
            ok = ~np.isnan(v)
            out[ok] = np.clip(np.searchsorted(edges, v[ok], side="right") - 1, 0, n - 2)
            return out

        e, a = _shares(codes(r), n), _shares(codes(c), n)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_table(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """PSI and missing-share change per column, largest PSI first."""
    rows = {}
    for col in columns:
        rows[col] = {"psi": psi_column(reference[col], current[col]),
                     "missing_ref": float(reference[col].isna().mean()),
                     "missing_cur": float(current[col].isna().mean())}
    table = pd.DataFrame(rows).T.sort_values("psi", ascending=False)
    table["level"] = pd.cut(table["psi"], [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "moderate", "major"])
    return table


def daily_operations(day: np.ndarray, action: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """What the fraud team sees each day, without labels: volume, share reviewed / blocked, mean probability."""
    frame = pd.DataFrame({"day": day, "action": action, "p": p})
    out = frame.groupby("day").agg(payments=("p", "size"), mean_p=("p", "mean"))
    for a in ("review", "block"):
        out[f"{a}_share"] = frame.assign(x=frame["action"] == a).groupby("day")["x"].mean()
    return out
