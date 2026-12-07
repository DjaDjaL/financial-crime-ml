"""Project 2B, step 3: the model side (pandas / scikit-learn / LightGBM) of the HI-Medium pipeline.

Spark builds one feature table (data/interim/medium/aml_features.parquet, partitioned by block). This module says
WHICH columns each model may use, guards against leaks, prepares the columns for each model family, scores large
parquet tables batch by batch (11 million validation + test rows never sit in memory at once), and corrects
probabilities after negative subsampling.

Feature sets (one per model, all past-only or static; no identifier, no label-derived column):
- RULE_FLAGS: the five 0/1 rules of step 2 -> logistic regression = "one learned weight per rule" (step-2 doc, B4);
- LINEAR = NUMERIC + RULE_FLAGS -> logistic regression on log-transformed, standardised numbers;
- FULL = NUMERIC + CATEGORICAL + RULE_FLAGS -> LightGBM;
- NO_ARTEFACTS = FULL without the simulator artefacts (payment format, currencies, cross-currency: step-1 doc, B3)
  -> LightGBM; the gap between FULL and NO_ARTEFACTS measures how much the model leans on the simulator's choices.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd

from fincrime.aml.data import LABEL_COLS
from fincrime.aml.rules import RULES
from fincrime.aml.spark_features import BEHAVIOUR_FEATURES
from fincrime.aml.spark_graph import GRAPH_FEATURES, GRAPH_SHARES

RULE_FLAGS = [f"rule_{r}" for r in RULES]
RULE_NUMERIC = ["out_new_receivers", "in_new_senders", "out_new_base", "in_new_base", "received_usd", "sent_usd",
                "pass_ratio", "struct_count", "reciprocal_count", "new_pair"]  # fmt: skip
STATIC_NUMERIC = ["log_amount_usd", "hour", "weekday", "same_bank", "same_entity", "self_transfer", "cross_currency"]
NUMERIC = STATIC_NUMERIC + RULE_NUMERIC + BEHAVIOUR_FEATURES
CATEGORICAL = ["payment_format", "payment_currency", "receiving_currency", "from_entity_type", "to_entity_type"]
ARTEFACTS = ["payment_format", "payment_currency", "receiving_currency", "cross_currency"]
LINEAR = NUMERIC + RULE_FLAGS
FULL = NUMERIC + CATEGORICAL + RULE_FLAGS
NO_ARTEFACTS = [c for c in FULL if c not in ARTEFACTS]
FEATURE_SETS = {"rules_only": RULE_FLAGS, "linear": LINEAR, "full": FULL, "no_artefacts": NO_ARTEFACTS}
# Step 4: + two-hop upstream graph features (fincrime.aml.spark_graph)
GRAPH = GRAPH_FEATURES + GRAPH_SHARES
FULL_GRAPH = FULL + GRAPH
NO_ARTEFACTS_GRAPH = NO_ARTEFACTS + GRAPH

# Columns kept next to the features for evaluation only (segments, bootstrap groups): never model inputs.
FORBIDDEN = set(LABEL_COLS) | {"tx_id", "from_key", "to_key", "from_entity_id", "to_entity_id", "day", "block",
                               "timestamp", "sender_laundered_in_train", "attempt_started_before",
                               "ibm_block"}  # fmt: skip


def check_no_leak(features: list[str]) -> None:
    """Raises if a feature list contains a label-derived column or an identifier (memorisation, step-1 doc B6)."""
    bad = sorted(set(features) & FORBIDDEN)
    if bad:
        raise ValueError(f"forbidden model inputs: {bad}")
    if len(set(features)) != len(features):
        raise ValueError("duplicate feature names")


def learn_categories(df: pd.DataFrame) -> dict[str, list[str]]:
    """Category levels seen in the TRAINING sample; applied unchanged to every later batch (an unseen level -> NaN)."""
    return {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL}


def to_lgbm_frame(df: pd.DataFrame, features: list[str], cats: dict[str, list[str]]) -> pd.DataFrame:
    """Columns for LightGBM: numbers as float32, categories as pandas `category` with the TRAINING levels, so that
    the integer codes LightGBM sees are identical in training and in every scoring batch."""
    out = pd.DataFrame(index=df.index)
    for c in features:
        if c in CATEGORICAL:
            out[c] = pd.Categorical(df[c].astype("string"), categories=cats[c])
        else:
            out[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    return out


def to_linear_matrix(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Numbers for the logistic regression: log(1 + x) of each column (all our numbers are >= 0; counts and amounts
    are heavy-tailed: a hub's 57,665 would otherwise dominate), NaN kept for the imputer of the pipeline."""
    x = df[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")
    return np.log1p(np.clip(x, 0, None))


def correct_probability(p: np.ndarray, neg_rate: float) -> np.ndarray:
    """Undo negative subsampling: a model trained on all positives and a share `neg_rate` of negatives sees odds
    1 / neg_rate times too high; true odds = model odds x neg_rate. Ranking is unchanged (monotone transform)."""
    p = np.clip(np.asarray(p, dtype="float64"), 1e-12, 1 - 1e-12)
    odds = p / (1 - p) * neg_rate
    return odds / (1 + odds)


def iter_parquet(path: str, columns: list[str], batch_size: int = 500_000,
                 where: dict[str, str] | None = None) -> Iterator[pd.DataFrame]:  # fmt: skip
    """Read a parquet file or folder batch by batch (pyarrow.dataset): the whole table never sits in memory.

    `where` = {column: value} keeps only matching rows (e.g. {"block": "test"} on a folder partitioned by block:
    pyarrow then reads only the matching sub-folders, "partition pruning").
    """
    import pyarrow.dataset as ds

    flt = None
    for col, val in (where or {}).items():
        cond = ds.field(col) == val
        flt = cond if flt is None else flt & cond
    data = ds.dataset(path, format="parquet", partitioning="hive")
    for batch in data.to_batches(columns=columns, filter=flt, batch_size=batch_size):
        yield batch.to_pandas()


def score_parquet(path: str, keep: list[str], scorers: dict[str, tuple[list[str], Callable[[pd.DataFrame], Any]]],
                  batch_size: int = 500_000, where: dict[str, str] | None = None) -> pd.DataFrame:  # fmt: skip
    """Score every row of a parquet table with several models, batch by batch.

    scorers = {name: (feature columns, function(batch DataFrame) -> scores)}. Returns the `keep` columns plus one
    score column per model ("score_<name>"), float32.
    """
    cols = sorted(set(keep) | {c for feats, _ in scorers.values() for c in feats})
    parts = []
    for b in iter_parquet(path, cols, batch_size, where):
        part = b[keep].copy()
        for name, (_, fn) in scorers.items():
            part[f"score_{name}"] = np.asarray(fn(b), dtype="float32")
        parts.append(part)
    return pd.concat(parts, ignore_index=True)
