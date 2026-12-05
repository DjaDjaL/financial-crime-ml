"""Project 2A, step 7: why does the model flag a payment? SHAP values, by column and by group of columns.

What a SHAP value is
--------------------
For one payment, the model's raw score (log-odds, the sum of the trees, step 4) is split into a contribution per
column:  raw score = base value + sum over columns of SHAP(column).
- base value: the average raw score over the training data (what the model says knowing nothing about the payment);
- SHAP(column): how much knowing this column's value moved the score, averaged over all the orders in which the
  columns could be revealed (Shapley values from cooperative game theory: the fair way to share a "gain" between
  players who interact). Positive = pushes towards fraud, negative = towards legitimate.
- The sum is EXACT (additivity), which makes local explanations auditable: the contributions of one alert add up to
  its score. Tested in tests/test_fraud_explain.py and checked in the script.
For trees, TreeSHAP (Lundberg et al., 2020) computes these values exactly in polynomial time by walking each tree.
LightGBM implements it natively: booster.predict(X, pred_contrib=True). The `shap` library would give the same
numbers plus plots; the native call avoids a dependency and is what is used here.

Global view and the correlated-columns problem
---------------------------------------------
Global importance of a column = mean |SHAP| over many payments (how much it moves scores, in either direction).
Better than the step-4 gain importance in two ways: it is measured on payments the model did not train on, and it is
in an interpretable unit (log-odds). But it does NOT solve correlated columns: when V257 and V258 carry the same
information, the trees use one or the other at random, and SHAP splits the credit between them, so each looks
less important than the information they share. The fix is to GROUP columns and add up their SHAP values (additivity
makes the sum of a group's SHAP values the group's contribution). Two groupings:
- families, fixed by meaning (Vesta's C counts, D time deltas, V engineered columns, identity, e-mail, ...): what a
  business reader understands;
- correlation clusters, found in the data: columns whose rank correlation is |r| >= 0.9 on average (hierarchical
  clustering), so that near-duplicates are counted once.
Group importance = mean over payments of |sum of the group's SHAP values| (not the sum of the members' mean |SHAP|,
which would double-count members pushing in opposite directions).

Limits to state: SHAP explains the MODEL, not the world (a column can matter because of how the labels were made,
e.g. contamination); with correlated columns the split of credit inside a group is arbitrary; SHAP uses the
training data as background (tree path counts), so it describes the model as trained.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

FAMILIES = [
    ("V (Vesta engineered)", r"^V\d+$"),
    ("C (counts)", r"^C\d+$"),
    ("D (time deltas)", r"^D\d+$"),
    ("M (match flags)", r"^M\d$"),
    ("identity & device", r"^(id_\d+|has_identity|DeviceType|os_family|browser_family|device_brand)$"),
    ("e-mail", r"^[pr]_email_provider$"),
    ("card", r"^card\d$"),
    ("address & distance", r"^(addr\d|dist\d)$"),
    ("amount & time", r"^(TransactionAmt|hour|amt_has_sub_cent)$"),
    ("product", r"^ProductCD$"),
]


def family_of(column: str) -> str:
    for name, pattern in FAMILIES:
        if re.match(pattern, column):
            return name
    return "other"


def shap_values(booster, x: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """TreeSHAP contributions (n, n_columns) in log-odds, and the base value of each row (last column of LightGBM)."""
    contrib = booster.predict(x, pred_contrib=True, num_iteration=booster.best_iteration)
    return pd.DataFrame(contrib[:, :-1], columns=x.columns, index=x.index), contrib[:, -1]


def correlation_groups(x: pd.DataFrame, threshold: float = 0.9, fill: float = -999.0) -> pd.Series:
    """Cluster numeric columns whose average absolute rank correlation is >= threshold. Returns column -> group id.

    Missing values are replaced by `fill` (below every real value) before ranking: in this data missingness comes in
    blocks (whole groups of V columns are empty together), and the trees treat "missing" as a value of its own, so
    two columns that are missing on the same rows SHOULD look alike. Spearman = Pearson on ranks, computed with one
    matrix product (np.corrcoef), fast even for ~400 columns.
    """
    ranks = x.astype("float64").fillna(fill).rank().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(ranks, rowvar=False)
    corr = np.nan_to_num(np.abs(corr), nan=0.0)  # constant column: correlation undefined -> treated as 0
    np.fill_diagonal(corr, 1.0)
    dist = squareform(1.0 - corr, checks=False)
    labels = fcluster(linkage(dist, method="average"), t=1.0 - threshold, criterion="distance")
    return pd.Series(labels, index=x.columns, name="group")


def group_importance(shap: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """mean |sum of SHAP within group| per group, with its members; largest first. `groups`: column -> group name."""
    groups = groups.reindex(shap.columns)
    summed = shap.T.groupby(groups.to_numpy()).sum().T  # (n, n_groups): contribution of each group per payment
    mean_abs = summed.abs().mean()
    members = groups.groupby(groups.to_numpy()).apply(lambda s: list(s.index))
    out = pd.DataFrame({"mean_abs_shap": mean_abs, "share": mean_abs / mean_abs.sum(),
                        "n_columns": members.map(len), "members": members})
    return out.sort_values("mean_abs_shap", ascending=False)


def name_groups(groups: pd.Series, importance: pd.Series) -> pd.Series:
    """Readable name for each correlation cluster: its most important member, plus '(+k)' for the others."""
    names = {}
    for gid, members in groups.groupby(groups.to_numpy()):
        top = importance.reindex(members.index).idxmax()
        names[gid] = top if len(members) == 1 else f"{top} (+{len(members) - 1})"
    return groups.map(names)


def local_explanation(shap_row: pd.Series, values: pd.Series, top: int = 8) -> pd.DataFrame:
    """The `top` largest contributions (in absolute value) for one payment, with the column's value."""
    order = shap_row.abs().sort_values(ascending=False).index[:top]
    return pd.DataFrame({"value": values[order].astype(str).str.slice(0, 18), "shap": shap_row[order]})
