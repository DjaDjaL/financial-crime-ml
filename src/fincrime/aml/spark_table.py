"""Project 2B: the model table of step 4 (rules + behaviour + two-hop graph features), keyed by tx_id.

Same assembly as section 3 of scripts/p2b_04_graph_features_spark.py, as a function, keeping tx_id so that other
models (the GNN of step 5) can be lined up with the LightGBM scores transaction by transaction.
Reads the step-4 checkpoints (aml_all_base / rules / behaviour / graph); nothing is recomputed but the joins.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fincrime.aml import model_features as mf
from fincrime.aml import spark_graph as sg
from fincrime.aml import spark_rules as sr


def model_table(spark: Any, interim: Path, rcfg: sr.RuleConfigV2) -> tuple[Any, dict[str, float]]:
    """All rows of the 28 days with tx_id, block, ibm_block and every column of mf.FULL_GRAPH; rule thresholds
    re-learned on our train block (label-free, identical to step 4)."""
    from pyspark.sql import functions as F

    base = spark.read.parquet(str(interim / "aml_all_base.parquet"))
    full = (base.join(spark.read.parquet(str(interim / "aml_all_rules.parquet")), "tx_id")
            .join(spark.read.parquet(str(interim / "aml_all_behaviour.parquet")), "tx_id")
            .join(spark.read.parquet(str(interim / "aml_all_graph.parquet")), "tx_id"))  # fmt: skip
    thr = sr.learn_thresholds(full.filter(F.col("block") == "train"), rcfg)
    table = (
        sr.add_flags(full, rcfg, thr)
        .withColumn("log_amount_usd", F.log1p("amount_usd"))
        .withColumn("weekday", ((F.col("day") + 3) % 7).cast("int"))
        .withColumn("pass_ratio", F.expr("try_divide(sent_usd, received_usd)"))
    )
    for name, expr in sg.share_columns().items():
        table = table.withColumn(name, expr)
    return table, thr


__all__ = ["model_table", "mf"]
