"""Past-only sliding windows, shared by project 2A (card fraud) and project 2B (money laundering).

Two functions, both vectorised with `np.searchsorted` (no Python loop over customers or accounts):

- `window_stats`: for every row, statistics over the EARLIER rows of the SAME key (moved here unchanged from
  `fincrime.fraud.features`, where it was written for project 2A; 2A still imports it from there).
- `window_events_at`: for every QUERY (key, time), count and sum of the EVENTS of the same key in [t - w, t).
  Events and queries can come from different columns. Project 2B needs this because the question is often about
  another role of the same account: "how much did the SENDER of this transaction RECEIVE in the last 48 hours?"
  (events = transactions keyed by receiver; query = this transaction keyed by its sender).

The window [t - w, t) excludes the query time itself: events at the same timestamp are not counted, because at
decision time we cannot know which of two simultaneous transactions came first (same rule as project 2A).

How the trick works (same as 2A): each (key, time) is turned into one integer v = key_code * BIG + time, with BIG
larger than the time span plus the window. Sorting v sorts by key then time, and different keys never overlap.
For a query, the events of its window are exactly the sorted events between positions
searchsorted(v_query - w) and searchsorted(v_query); counts and sums are differences of cumulative sums.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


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


def window_events_at(
    query_codes: np.ndarray,
    query_t: np.ndarray,
    event_codes: np.ndarray,
    event_t: np.ndarray,
    event_values: np.ndarray,
    window_seconds: int,
) -> tuple[np.ndarray, np.ndarray]:
    """(count, sum of values) of the events with the same key code as each query, at times in [t - w, t).

    Codes must be non-negative integers on a SHARED numbering (the caller factorises the keys once, e.g. account
    keys for both senders and receivers). Times are integers (seconds). Outputs are aligned with the queries.
    """
    q_code = np.asarray(query_codes, dtype=np.int64)
    e_code = np.asarray(event_codes, dtype=np.int64)
    q_t = np.asarray(query_t, dtype=np.int64)
    e_t = np.asarray(event_t, dtype=np.int64)
    if (q_code < 0).any() or (e_code < 0).any():
        raise ValueError("Key codes must be non-negative (no missing keys).")
    t0 = min(q_t.min(), e_t.min())
    big = int(max(q_t.max(), e_t.max()) - t0) + int(window_seconds) + 2
    ev = e_code * big + (e_t - t0)
    order = np.argsort(ev, kind="stable")
    ev_sorted = ev[order]
    csum = np.concatenate([[0.0], np.cumsum(np.asarray(event_values, dtype=np.float64)[order])])
    q = q_code * big + (q_t - t0)
    right = np.searchsorted(ev_sorted, q, side="left")  # events strictly before t
    left = np.searchsorted(ev_sorted, q - window_seconds, side="left")  # events at or after t - w
    return (right - left).astype(np.float64), csum[right] - csum[left]
