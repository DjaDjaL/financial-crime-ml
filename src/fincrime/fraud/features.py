"""Project 2A, step 3: behavioural features, computed from each customer's PAST only.

What a behavioural feature is
-----------------------------
Step 1 and 2 looked at each payment alone ("is this amount large?"). Fraud is often visible only relative to the
customer's own habits ("is this amount large FOR THIS CUSTOMER?", "is this the 5th payment in an hour?", "is this
e-mail new for this card?"). These features compare a payment with the earlier payments of the same key:
- key "uid"   (card1 + addr1 + D1n, step 1): approximately one card holder;
- key "card1" (a bucket of many cards, step 1): how busy the whole bucket is.

The golden rule: STRICTLY EARLIER rows, and NO LABELS
-----------------------------------------------------
For a payment at time t, a feature may only use payments of the same key at times strictly before t.
- "Strictly": payments at the same second are not counted (at decision time we cannot know which of two
  simultaneous payments came first). Tested explicitly.
- No label (isFraud) is ever used: these features only count payments, amounts, e-mails and devices, which are
  known at payment time. They therefore need NO chargeback delay (step-1 document, B1). A feature built on past
  LABELS ("this customer already had a fraud") would need that delay; we deliberately build none.
- History crosses block boundaries on purpose: a test payment in May may use the customer's payments from March.
  That is what production would see (the payments are known, only their labels are not).
Consequence, checked by tests: computing the features on the first k rows (in time order) gives exactly the
features of those rows computed on the full table (adding future rows never changes the past).

How it is computed (vectorised, no Python loop over customers)
--------------------------------------------------------------
Rows are sorted by (key, time). Each (key, time) pair is turned into one integer v = key_code * BIG + time, with BIG
larger than the time span plus the window, so that v is sorted and different keys never mix. For each row,
`np.searchsorted` finds where its window [t - w, t) starts and ends in that sorted array; counts and sums are then
differences of cumulative sums. This handles 590 540 rows and 217 850 customers in about a second, where
`groupby().rolling()` takes minutes. A brute-force version in the tests checks the result on small data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS_SECONDS = {"1h": 3_600, "24h": 86_400, "7d": 7 * 86_400}


def window_stats(
    keys: pd.Series, t_seconds: np.ndarray, amount: np.ndarray, window_seconds: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every row: (count, sum of amount, time of the previous payment) over the rows of the SAME key whose time is
    strictly before the row's time and, if `window_seconds` is given, not older than that window.

    Returned arrays are aligned with the input rows (original order). Previous time is NaN when there is none.
    """
    codes = pd.factorize(keys.to_numpy())[0].astype(np.int64)
    if (codes < 0).any():
        raise ValueError("Keys must not be missing (step 1 builds the uid with explicit 'NA' parts).")
    t = np.asarray(t_seconds, dtype=np.int64)
    amount = np.asarray(amount, dtype=np.float64)
    t0 = t.min()
    span = int(t.max() - t0) + 1
    big = span + (window_seconds or 0) + 1

    order = np.lexsort((t, codes))  # sort by key, then time
    code_s, t_s = codes[order], t[order] - t0
    v = code_s * big + t_s
    csum = np.concatenate([[0.0], np.cumsum(amount[order])])

    right = np.searchsorted(v, v, side="left")  # first row of the same (key, time): excludes same-second rows
    if window_seconds is None:
        left = np.searchsorted(v, code_s * big, side="left")  # start of the key's block
    else:
        left = np.searchsorted(v, v - window_seconds, side="left")
    count_s = (right - left).astype(np.float64)
    sum_s = csum[right] - csum[left]

    prev_idx = right - 1
    has_prev = (prev_idx >= 0) & (code_s[np.clip(prev_idx, 0, None)] == code_s)
    prev_s = np.where(has_prev, t_s[np.clip(prev_idx, 0, None)] + t0, np.nan)

    count, total, prev = np.empty_like(count_s), np.empty_like(sum_s), np.empty_like(prev_s)
    count[order], total[order], prev[order] = count_s, sum_s, prev_s
    return count, total, prev


def past_velocity(df: pd.DataFrame, key: str, time_col: str, amount_col: str, window: str) -> pd.DataFrame:
    """Skeleton API kept: count and sum of previous payments of `key` within `window` (e.g. "24h"), current excluded.

    `time_col` is a datetime column. Now a thin wrapper around `window_stats` (same results, much faster).
    """
    seconds = (df[time_col] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    w = int(pd.Timedelta(window).total_seconds())
    count, total, _ = window_stats(df[key], seconds.to_numpy(), df[amount_col].to_numpy(), w)
    out = df[[key, time_col]].copy()
    out[f"n_{window}"] = count
    out[f"sum_{window}"] = total
    return out


def is_new_value(keys: pd.Series, values: pd.Series, t_seconds: np.ndarray) -> np.ndarray:
    """1 if `values` never appeared for this key at a strictly earlier time, 0 otherwise, NaN if the value is missing.

    Example: e-mail provider "gmail" first seen for uid u at t=100: rows of (u, gmail) at t=100 get 1, later ones 0.
    """
    frame = pd.DataFrame({"k": keys.to_numpy(), "v": values.to_numpy(), "t": np.asarray(t_seconds)})
    first_seen = frame.groupby(["k", "v"], dropna=True, sort=False)["t"].transform("min")
    new = (frame["t"] == first_seen).astype("float64")
    new[frame["v"].isna().to_numpy()] = np.nan
    return new.to_numpy(copy=True)  # writable copy (pandas copy-on-write can return read-only views)


# ---------------------------------------------------------------------------------------------------------------------
# The feature set
# ---------------------------------------------------------------------------------------------------------------------
# For each key (uid, card1):
# - n_prev_all, n_prev_1h, n_prev_24h, n_prev_7d: number of earlier payments (all time / in the last hour, day, week).
#   Velocity: card testing and cash-out bursts show up as many payments in a short time (step 2: 33 % of a customer's
#   later frauds come within a day of the first one).
# - amt_mean_prev: average amount of the earlier payments (all time); NaN if no history.
# - amt_ratio: amount / amt_mean_prev. "x10 the usual amount" is suspicious, whatever the usual level.
# - hours_since_prev: time since the previous payment of the key; NaN if none.
# For uid only (card1 groups many cards, so "new for card1" would mean little):
# - uid_new_email: purchaser e-mail domain never seen before for this customer (NaN if e-mail missing);
# - uid_new_device: DeviceInfo never seen before for this customer (NaN if missing, i.e. most rows without identity).
#   Step-4 correction: both flags are NaN when the customer has NO earlier payment. Step 3 showed that otherwise
#   every customer's first payment counted as "new", so the flag mostly meant "first payment" (and looked LESS risky).
#   Now "new" only means "a known customer changes e-mail / device".
# - uid_amt_ratio_geo (added in step 4): amount / GEOMETRIC mean of the customer's earlier amounts
#   (= exp of the mean of log amounts). One huge past payment (fraud or not) inflates the arithmetic mean and makes
#   later payments look normal; the geometric mean is much less sensitive to it (log compresses large values), and it
#   is still computed with cumulative sums. A true median would resist even better but needs sorting per customer.
# Partial uids (step 1: about 11 % of rows) can merge several customers; their features are noisier, and the model
# also receives `uid_partial` so it can learn to trust them less.

KEYS = ("uid", "card1")


def behaviour_feature_names() -> list[str]:
    names = []
    for k in KEYS:
        names += [f"{k}_n_prev_all"] + [f"{k}_n_prev_{w}" for w in WINDOWS_SECONDS]
        names += [f"{k}_amt_mean_prev", f"{k}_amt_ratio", f"{k}_hours_since_prev"]
    return names + ["uid_amt_ratio_geo", "uid_new_email", "uid_new_device"]


def build_behaviour_features(
    df: pd.DataFrame, time_col: str = "TransactionDT", amount_col: str = "TransactionAmt"
) -> pd.DataFrame:
    """All behavioural features, aligned with `df` (same index). Uses only rows of `df`, never the label."""
    t = df[time_col].to_numpy()
    amount = df[amount_col].to_numpy(dtype=np.float64)
    out = pd.DataFrame(index=df.index)
    for k in KEYS:
        keys = df[k]
        n_all, sum_all, prev_t = window_stats(keys, t, amount, None)
        out[f"{k}_n_prev_all"] = n_all
        for w_name, w_sec in WINDOWS_SECONDS.items():
            out[f"{k}_n_prev_{w_name}"] = window_stats(keys, t, amount, w_sec)[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_prev = np.where(n_all > 0, sum_all / n_all, np.nan)
        out[f"{k}_amt_mean_prev"] = mean_prev
        out[f"{k}_amt_ratio"] = amount / mean_prev
        out[f"{k}_hours_since_prev"] = (t - prev_t) / 3_600
    log_amt = np.log(amount)  # amounts are strictly positive (step-1 data contract)
    n_uid, sum_log, _ = window_stats(df["uid"], t, log_amt, None)
    with np.errstate(invalid="ignore", divide="ignore"):
        geo_mean_prev = np.where(n_uid > 0, np.exp(sum_log / n_uid), np.nan)
    out["uid_amt_ratio_geo"] = amount / geo_mean_prev
    no_history = out["uid_n_prev_all"].to_numpy() == 0
    for name, col in (("uid_new_email", "P_emaildomain"), ("uid_new_device", "DeviceInfo")):
        flag = is_new_value(df["uid"], df[col], t)
        flag[no_history] = np.nan  # first payment of a customer: "new" would mean nothing
        out[name] = flag
    return out.astype("float32")
