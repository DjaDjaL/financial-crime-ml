"""Project 2B, step 4 on HI-Medium: two-hop "upstream" graph features, past only, with PySpark.

The frontier left by step 3: laundering without a documented pattern (39 % of the test, recall 32 %) is dirty money
travelling inside ordinary-looking payments. A single transaction, or even the sender's own past, says little; what
can give it away is WHERE the money the sender just received came FROM. That is two hops:

    S --X--> A --T--> B        T = the transaction we score (A pays B at t)
                               X = an earlier payment received by A (t' < t), from S
                               hop 2 = what S itself had been doing just before X (its own past, before t')

For every transaction X we first describe its sender S at the time of X with label-free flags, all computed from
S's past only (step 2 and 3 features):
- u_new:       X is the first payment ever from S to A (new relation);
- u_collector: S had received from at least `collector_min` NEW senders in the 72 h before X (S was collecting);
- u_young:     S had been in the data for less than `young_hours` (a freshly used account);
- u_forward:   S had sent on, within +/-10 %, what it had received in the 48 h before X (pass-through, step-2 rule).
Then, in the account stream of step 2 (each transaction = an OUT event of its sender and an IN event of its receiver),
the IN events of A carry amount x flag, and windows of 72 h sum them: "how many dollars did A receive in the last
72 h from collecting / young / forwarding / new senders". Read on the OUT row of T for the sender A (up_*), and on
the IN row of T for the receiver B (r_up_*: what B had itself received before T).

Past only, two levels: the flags of X use S's past before t'; the window keeps only X with t' in [t - 72 h, t), the
current minute excluded. No label is used.
tests/test_aml_spark_graph.py checks every feature against a brute-force loop.

Why not cycles or longer paths here: cycles are already caught at 99.5 % (step 3), and path joins explode around hub
accounts (one hub has 464,121 transactions). The upstream sums cost one shuffle, like any window.
"""

from __future__ import annotations

from typing import Any

from fincrime.aml.spark_rules import HOUR, seconds_column

GRAPH_FEATURES = [
    "up_recv_usd_72h", "up_new_usd_72h", "up_collector_usd_72h", "up_young_usd_72h", "up_forward_usd_72h",
    "r_up_recv_usd_72h", "r_up_new_usd_72h", "r_up_collector_usd_72h", "r_up_forward_usd_72h",
]  # fmt: skip
GRAPH_SHARES = ["up_new_share_72h", "up_collector_share_72h", "up_forward_share_72h"]  # computed when assembling


def upstream_flags(df: Any, collector_min: int = 3, young_hours: int = 72, tolerance: float = 0.1) -> Any:
    """The four label-free 0/1 flags describing the SENDER of each transaction at that time (see module doc).

    `df` needs: new_pair, s_in_new_72h, s_age_secs (step-3 behaviour), received_usd, sent_usd (step-2 rule features,
    48 h, current transaction included in sent_usd), self_transfer.
    """
    from pyspark.sql import functions as F

    real = F.col("self_transfer") == 0
    ratio = F.expr("try_divide(sent_usd, received_usd)")
    return (
        df.withColumn("u_new", (real & (F.col("new_pair") == 1)).cast("double"))
        .withColumn("u_collector", (real & (F.col("s_in_new_72h") >= collector_min)).cast("double"))
        .withColumn("u_young", (real & (F.col("s_age_secs") < young_hours * HOUR)).cast("double"))
        .withColumn("u_forward", (real & (F.col("received_usd") > 0) & (F.abs(ratio - 1) <= tolerance)).cast("double"))
    )


def graph_features(df: Any) -> Any:
    """Two-hop upstream features for every transaction of `df`, one row per tx_id (GRAPH_FEATURES).

    `df` needs: tx_id, timestamp, from_key, to_key, amount_usd, self_transfer and the flags of `upstream_flags`.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    flags = ["u_new", "u_collector", "u_young", "u_forward"]
    base = df.select(
        "tx_id", "from_key", "to_key", seconds_column().alias("t"), *flags,
        (F.col("amount_usd") * (F.lit(1) - F.col("self_transfer"))).alias("amt"),
    )  # fmt: skip
    zero = F.lit(0.0)
    out_rows = base.select(F.col("from_key").alias("acc"), "t", "tx_id", F.lit("out").alias("role"),
                           zero.alias("v_all"), *[zero.alias(f"v_{f}") for f in flags])  # fmt: skip
    in_rows = base.select(F.col("to_key").alias("acc"), "t", "tx_id", F.lit("in").alias("role"),
                          F.col("amt").alias("v_all"),
                          *[(F.col("amt") * F.col(f)).alias(f"v_{f}") for f in flags])  # fmt: skip
    w = Window.partitionBy("acc").orderBy("t").rangeBetween(-72 * HOUR, -1)
    sums = ["v_all"] + [f"v_{f}" for f in flags]
    stream = out_rows.unionByName(in_rows)
    for c in sums:
        stream = stream.withColumn(f"w_{c}", F.coalesce(F.sum(c).over(w), F.lit(0.0)))
    names = {"v_all": "recv", "v_u_new": "new", "v_u_collector": "collector", "v_u_young": "young",
             "v_u_forward": "forward"}  # fmt: skip
    sender = stream.filter(F.col("role") == "out").select(
        "tx_id", *[F.col(f"w_{c}").alias(f"up_{names[c]}_usd_72h") for c in sums]
    )
    receiver = stream.filter(F.col("role") == "in").select(
        "tx_id", *[F.col(f"w_{c}").alias(f"r_up_{names[c]}_usd_72h") for c in sums if c != "v_u_young"]
    )
    return base.select("tx_id").join(sender, "tx_id", "left").join(receiver, "tx_id", "left")


def share_columns() -> dict[str, Any]:
    """up_*_share_72h = part of what the sender received in 72 h that came from new / collecting / forwarding senders
    (null when nothing was received: try_divide, no error in ANSI mode)."""
    from pyspark.sql import functions as F

    return {
        f"up_{k}_share_72h": F.expr(f"try_divide(up_{k}_usd_72h, up_recv_usd_72h)")
        for k in ("new", "collector", "forward")
    }
