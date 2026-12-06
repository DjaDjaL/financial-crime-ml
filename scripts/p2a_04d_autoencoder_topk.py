"""Project 2A, step 4d: are the FEW most anomalous payments frauds that LightGBM misses? (your idea, step-4 questions)

Run from the repository root (after steps 4 and 4b):
    uv run python scripts/p2a_04d_autoencoder_topk.py
Reads:  data/interim/ieee_clean.parquet, data/interim/p2a_04_scores.parquet (LightGBM A),
        data/interim/p2a_04b_scores.parquet (autoencoder trained on legitimate payments)
Writes: reports/p2a_04d_autoencoder_topk.txt

The question
------------
At 1 % of alerts the autoencoder was poor (2.2 % precision on test, below the 3.5 % base rate). But a much higher
threshold could behave differently: maybe the handful of MOST anomalous payments are frauds, and frauds that
LightGBM does not alert on. If so, adding "the k most anomalous payments of the month" to the review queue would
catch extra frauds for a few extra reviews.

Protocol (fixed before looking)
-------------------------------
- Decided on VALIDATION: for k = 5, 10, 20, 50, 100, 200, count the frauds among the k most anomalous payments, and
  among them the frauds LightGBM does NOT have in its own top 1 % of the same block ("extra" frauds).
- Rule adopted if, on validation, some k gives an extra-fraud rate (extra frauds / k) of at least 2 x the base
  fraud rate (about 7 %): then each extra review finds a fraud LightGBM missed twice as often as a random review
  finds a fraud. The largest such k is kept (more frauds found).
- Test: the table is shown for all k (description), but only the k chosen on validation is the measured result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fincrime.common.config import repo_path
from fincrime.common.report import TextReport
from fincrime.fraud.data import AMOUNT_COL, ID_COL, TARGET

INPUT = "data/interim/ieee_clean.parquet"
LGBM = "data/interim/p2a_04_scores.parquet"
AUTOENCODER = "data/interim/p2a_04b_scores.parquet"
KS = (5, 10, 20, 50, 100, 200)


def topk_table(block: pd.DataFrame) -> pd.DataFrame:
    y = block[TARGET].to_numpy()
    alert_lgbm = np.zeros(len(block), dtype=bool)
    alert_lgbm[np.argsort(-block["lgbm"].to_numpy(), kind="stable")[: int(np.floor(0.01 * len(block)))]] = True
    order = np.argsort(-block["autoencoder"].to_numpy(), kind="stable")
    rows = {}
    for k in KS:
        top = order[:k]
        extra = y[top].astype(bool) & ~alert_lgbm[top]
        rows[k] = {"frauds": int(y[top].sum()), "precision": y[top].mean(), "extra_frauds": int(extra.sum()),
                   "extra_rate": extra.mean(), "extra_amount_$": float(block[AMOUNT_COL].to_numpy()[top][extra].sum())}
    table = pd.DataFrame(rows).T
    table.index.name = "k"
    return table


def main() -> None:
    rep = TextReport("p2a_04d_autoencoder_topk")
    df = pd.read_parquet(repo_path(INPUT), columns=[ID_COL, TARGET, AMOUNT_COL])
    scores = (pd.read_parquet(repo_path(LGBM))
              .merge(pd.read_parquet(repo_path(AUTOENCODER)), on=[ID_COL, "block"], validate="one_to_one")
              .merge(df, on=ID_COL, validate="one_to_one"))
    chosen = None
    for block in ("valid", "test"):
        b = scores[scores["block"] == block]
        base = b[TARGET].mean()
        table = topk_table(b)
        rep.section(f"{block}: {len(b):,} payments, base fraud rate {100 * base:.2f} %")
        for line in table.to_string(float_format=lambda v: f"{v:,.3f}").splitlines():
            rep.log("  " + line)
        if block == "valid":
            ok = table.index[table["extra_rate"] >= 2 * base]
            chosen = int(ok.max()) if len(ok) else None
            rep.log(f"rule: adopt the largest k whose extra-fraud rate >= 2 x base rate ({200 * base:.1f} %) -> "
                    + (f"k = {chosen}" if chosen else "no k qualifies: the idea is NOT adopted"))
        elif chosen:
            r = table.loc[chosen]
            rep.log(f"MEASURED RESULT (k = {chosen}, chosen on validation): {int(r['extra_frauds'])} extra frauds for "
                    f"{chosen} extra reviews ({100 * r['extra_rate']:.1f} %), {r['extra_amount_$']:,.0f} $")
        else:
            rep.log("nothing adopted on validation: the test rows above are description only, not a result")
    rep.save()


if __name__ == "__main__":
    main()
