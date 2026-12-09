"""Past alerts with known outcomes, and the detection model's card (project 2B, step 12: learning to defer).

Two ways to tell the investigator WHERE the detection model is reliable, both built from the VALIDATION alerts only
(days 10-12, before every test case; LightGBM never trained on them):

1. `PastCaseBank`: case-based memory. For one alert, the past alerts most similar to it in the model's explanation
   space (the vector of SHAP contributions: alerts the model raised for the same reasons, with the same strength),
   and the past alerts on the same accounts, each with its outcome. An outcome is shown only if it was known
   `delay_hours` before the alert (an investigation is not closed instantly; 24 h is optimistic, see the report).
2. `build_model_card`: a short text a bank would put in the model documentation: calibration by probability band,
   which typologies the model detects poorly, and which reasons are as frequent in false alerts as in true ones.

Outputs use the words "outcome" and "typology": the label-key check of the tools (LABEL_WORDS) still applies, and
past alerts are referred to by `past_alert_id` (never `tx_id`), so they cannot be cited as evidence of THIS case.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

OUTCOME = {1: "confirmed suspicious", 0: "cleared"}


def reason_features(reasons: Any) -> list[str]:
    """Feature names of the stored top reasons (JSON text or list of dicts)."""
    r = json.loads(reasons) if isinstance(reasons, str) else list(reasons or [])
    return [x["feature"] for x in r]


class PastCaseBank:
    """Read-only memory of past alerts. Thread-safe for reading (numpy arrays only, nothing is modified)."""

    def __init__(self, bank: pd.DataFrame, vectors: pd.DataFrame, delay_hours: float = 24.0, k: int = 5,
                 same_account_limit: int = 10) -> None:  # fmt: skip
        """bank: one row per past alert (alert_id, timestamp, from_key, to_key, amount_usd, payment_format,
        probability, reasons, outcome 0/1, typology or None). vectors: alert_id + v_<feature> columns for the bank
        AND for every alert that may query it."""
        self.bank = bank.sort_values("timestamp", kind="stable").reset_index(drop=True)
        self.times = pd.to_datetime(self.bank["timestamp"]).to_numpy("datetime64[ns]")
        self.vcols = [c for c in vectors.columns if c.startswith("v_")]
        self.vec = vectors.set_index("alert_id")[self.vcols].astype("float32")
        self.bank_vec = self.vec.loc[self.bank["alert_id"]].to_numpy()
        self.y = self.bank["outcome"].to_numpy().astype(int)
        self.delay = np.timedelta64(int(delay_hours * 3600), "s")
        self.k, self.same_account_limit = k, same_account_limit
        idx: dict[str, list[int]] = {}
        for i, (a, b) in enumerate(zip(self.bank["from_key"], self.bank["to_key"], strict=True)):
            idx.setdefault(a, []).append(i)
            if b != a:
                idx.setdefault(b, []).append(i)
        self.by_account = {a: np.asarray(v) for a, v in idx.items()}  # ascending = in time order

    # ---------------------------------------------------------------------------------------------- core
    def available(self, t: Any) -> int:
        """Number of bank rows whose outcome is known at time t (strictly older than t - delay)."""
        return int(np.searchsorted(self.times, np.datetime64(pd.Timestamp(t), "ns") - self.delay, side="left"))

    def similar(self, alert_id: str, t: Any, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Indices (bank rows) and distances of the k nearest available past alerts in SHAP space."""
        n, k = self.available(t), k or self.k
        if n == 0 or alert_id not in self.vec.index:
            return np.array([], int), np.array([], float)
        q = self.vec.loc[alert_id].to_numpy()
        d = np.sqrt(((self.bank_vec[:n] - q) ** 2).sum(axis=1))
        k = min(k, n)
        i = np.argpartition(d, k - 1)[:k]
        i = i[np.argsort(d[i], kind="stable")]
        return i, d[i]

    def same_accounts(self, keys: list[str], t: Any) -> np.ndarray:
        """Bank rows (available at t) involving any of `keys`, most recent first."""
        n = self.available(t)
        rows = [r[r < n] for k in dict.fromkeys(keys) if (r := self.by_account.get(k)) is not None]
        if not rows:
            return np.array([], int)
        return np.unique(np.concatenate(rows))[::-1]

    # ---------------------------------------------------------------------------------------------- analysis
    def features(self, alert_id: str, t: Any, keys: list[str], k: int) -> dict[str, float]:
        """Numbers for the ML analysis (step 12a): base rate among the k nearest, same-account history."""
        i, _ = self.similar(alert_id, t, k)
        same = self.same_accounts(keys, t)
        return {"n_available": float(self.available(t)), "knn_rate": float(self.y[i].mean()) if len(i) else np.nan,
                "same_confirmed": float(self.y[same].sum()), "same_cleared": float(len(same) - self.y[same].sum())}

    # ---------------------------------------------------------------------------------------------- tool
    def _row(self, i: int) -> dict[str, Any]:
        r = self.bank.iloc[i]
        t = pd.Timestamp(r["timestamp"]).isoformat(sep=" ", timespec="minutes")
        out = {"past_alert_id": r["alert_id"], "time": t,
               "sender": r["from_key"], "receiver": r["to_key"], "amount_usd": round(float(r["amount_usd"]), 2),
               "format": r["payment_format"], "model_probability": round(min(float(r["probability"]), 0.99), 3),
               "model_reasons": reason_features(r["reasons"]), "outcome": OUTCOME[int(r["outcome"])]}  # fmt: skip
        if int(r["outcome"]) == 1:
            out["typology"] = r["typology"] if isinstance(r["typology"], str) and r["typology"] else "unspecified"
        return out

    def lookup(self, alert_id: str, t: Any, from_key: str, to_key: str, k: int | None = None) -> dict[str, Any]:
        """The output of the find_past_cases tool for one alert."""
        k = max(1, min(10, int(k or self.k)))
        i, d = self.similar(alert_id, t, k)
        same = self.same_accounts([from_key, to_key], t)
        known = (np.datetime64(pd.Timestamp(t), "ns") - self.delay).astype("datetime64[m]")
        similar_rows = []
        for rank, (j, dist) in enumerate(zip(i, d, strict=True), 1):
            similar_rows.append({"similarity_rank": rank, "distance": round(float(dist), 2), **self._row(int(j))})
        same_rows = []
        for j in same[: self.same_account_limit]:
            r = self._row(int(j))
            roles = [f"this {who} was the past {role}" for who, key in (("sender", from_key), ("receiver", to_key))
                     for role, col in (("sender", "sender"), ("receiver", "receiver")) if r[col] == key]  # fmt: skip
            same_rows.append({**r, "link": "; ".join(roles)})
        return {
            "outcomes_known_until": str(known).replace("T", " "),
            "past_alerts_available": self.available(t),
            "similar_past_alerts": {
                "how": "past alerts closest to this one in the model's explanation space: the model raised them for "
                       "the same reasons, with similar strength",
                "confirmed_suspicious": int(self.y[i].sum()), "cleared": int(len(i) - self.y[i].sum()),
                "alerts": similar_rows},  # fmt: skip
            "past_alerts_on_same_accounts": {
                "total": int(len(same)), "confirmed_suspicious": int(self.y[same].sum()),
                "cleared": int(len(same) - self.y[same].sum()), "alerts": same_rows},  # fmt: skip
        }


# -------------------------------------------------------------------------------------------------- model card
def band_table(y: np.ndarray, p: np.ndarray, edges: tuple[float, ...]) -> pd.DataFrame:
    """Alerts per probability band and the observed share of laundering."""
    b = np.digitize(p, edges[1:-1])
    rows = []
    for k in range(len(edges) - 1):
        m = b == k
        if m.any():
            rows.append({"band": f"{edges[k]:.2f}-{min(edges[k + 1], 1):.2f}", "alerts": int(m.sum()),
                         "mean_probability": float(p[m].mean()), "share_laundering": float(y[m].mean())})  # fmt: skip
    return pd.DataFrame(rows)


def reason_table(reasons: pd.Series, y: np.ndarray, min_share: float = 0.05) -> pd.DataFrame:
    """For each reason feature: share of true alerts and of false alerts where it is among the top reasons."""
    feats = reasons.map(reason_features)
    names = sorted({f for fs in feats for f in fs})
    y = np.asarray(y).astype(bool)
    rows = []
    for f in names:
        has = feats.map(lambda fs, f=f: f in fs).to_numpy()
        rows.append({"feature": f, "share_in_true_alerts": float(has[y].mean()),
                     "share_in_false_alerts": float(has[~y].mean())})  # fmt: skip
    t = pd.DataFrame(rows)
    t = t[(t["share_in_true_alerts"] >= min_share) | (t["share_in_false_alerts"] >= min_share)]
    t["ratio_true_false"] = t["share_in_true_alerts"] / t["share_in_false_alerts"].clip(lower=1e-3)
    return t.sort_values("share_in_true_alerts", ascending=False).reset_index(drop=True)


def build_model_card(bands: pd.DataFrame, typologies: pd.DataFrame, reasons: pd.DataFrame, precision: float,
                     n_alerts: int, period: str) -> str:  # fmt: skip
    """Model card text for the prompt (English). typologies: typology, laundering_payments, share_alerted."""
    lines = [f"MODEL CARD of the detection model (LightGBM), measured on {n_alerts:,} earlier alerts ({period}) whose "
             f"outcome is known; none of your cases is among them.",
             f"- The overall share of laundering among alerts moves with the period ({precision:.0%} in this sample) "
             "because the mix of probabilities moves; the share WITHIN a probability band is what stays stable:",
             "- Calibration (the model's probability vs the observed share of laundering among those alerts):"]
    for r in bands.itertuples():
        lines.append(f"  - probability {r.band}: {r.share_laundering:.0%} laundering ({r.alerts:,} alerts)")
    lines.append("- Typologies: share of laundering payments of each typology that the model alerts on (recall at the "
                 "alert cut-off). Low recall means the model sees only part of such patterns: an alert can be one leg "
                 "of a larger pattern, which only the flows show.")  # fmt: skip
    for r in typologies.itertuples():
        lines.append(f"  - {r.typology}: {r.share_alerted:.0%} ({r.laundering_payments:,} payments)")
    weak = reasons[(reasons["ratio_true_false"] < 1.25) & (reasons["share_in_false_alerts"] >= 0.2)]
    strong = reasons[reasons["ratio_true_false"] >= 2.0]
    if len(weak):
        lines.append("- Reasons about as frequent among FALSE alerts as among true ones (weak evidence on their own): "
                     + ", ".join(f"{r.feature} ({r.share_in_true_alerts:.0%} of true vs {r.share_in_false_alerts:.0%} "
                                 "of false alerts)" for r in weak.itertuples()))  # fmt: skip
    if len(strong):
        lines.append("- Reasons much more frequent among true alerts: "
                     + ", ".join(f"{r.feature} ({r.share_in_true_alerts:.0%} vs {r.share_in_false_alerts:.0%})"
                                 for r in strong.itertuples()))  # fmt: skip
    lines.append("Use these numbers as base rates: start from the observed share of the alert's probability band, and "
                 "move away from it only as far as the concrete evidence you found justifies.")  # fmt: skip
    return "\n".join(lines)
