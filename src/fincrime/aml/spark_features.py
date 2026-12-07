"""Project 2B, step 3 on HI-Medium: past-only behaviour, flow and pair features, written with PySpark.

What the step-2 rules miss (step-2 document, E5) is laundering without a documented shape: a payment that looks
ordinary on its own. What can give it away is a combination of weak hints about the accounts' recent PAST:
- the sender has just RECEIVED money (and from new senders) and is now sending it on (the label follows the money,
  step-1 section 10: pass-through accounts forward about what they received);
- the payment comes soon after the last receipt; the account is young; its activity is unusual for it;
- the pair of accounts has (or has never) traded before.
The model (LightGBM) combines dozens of such hints; a rule tests one at a time.

Same technique as the rule features (fincrime.aml.spark_rules, step-2 document C3):
- an ACCOUNT STREAM: each transaction becomes an OUT event of its sender and an IN event of its receiver;
  `Window.partitionBy(acc).orderBy(t).rangeBetween(-w, -1)` sums the past of the account in [t - w, t), the current
  minute excluded; sender features are read on the OUT row, receiver features on the IN row, joined back by tx_id;
- a PAIR STREAM keyed by "A>B" for the history of the pair in the same direction (reciprocal flows, the reverse
  direction, are already a rule feature).
Times since the last event use `F.max(...).over(rangeBetween(unboundedPreceding, -1))`: the latest earlier event.
"Never seen in the data" is left as null (NaN for LightGBM, which learns a direction for missing values; the linear
model imputes it). Every row of the input is history (burn-in days included); no label is used.

tests/test_aml_spark_features.py checks every feature against a brute-force loop on random transactions.
"""

from __future__ import annotations

from typing import Any

from fincrime.aml.spark_rules import HOUR, seconds_column

SENDER_FEATURES = [
    "s_out_cnt_24h", "s_out_cnt_168h", "s_sent_usd_168h", "s_in_cnt_24h", "s_in_cnt_72h", "s_recv_usd_24h",
    "s_recv_usd_168h", "s_in_new_72h", "s_secs_since_last_in", "s_secs_since_last_out", "s_age_secs",
]  # fmt: skip
RECEIVER_FEATURES = [
    "r_in_cnt_24h", "r_in_cnt_72h", "r_recv_usd_168h", "r_out_cnt_168h", "r_secs_since_last_in",
    "r_secs_since_last_out", "r_age_secs",
]  # fmt: skip
PAIR_FEATURES = ["pair_cnt_168h", "pair_cnt_before"]
BEHAVIOUR_FEATURES = SENDER_FEATURES + RECEIVER_FEATURES + PAIR_FEATURES


def behaviour_features(df: Any) -> Any:
    """Past-only behaviour features for every transaction of `df`, one row per tx_id (BEHAVIOUR_FEATURES).

    `df` needs: tx_id, timestamp, from_key, to_key, amount_usd, self_transfer, new_pair (new_pair comes from the
    step-2 rule features: 1 if this is the first payment from A to B). Self-transfers are not activity: they add 0
    to every count and amount (they still get features, like any row).
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    base = df.select(
        "tx_id", "from_key", "to_key", "new_pair", seconds_column().alias("t"),
        (F.lit(1) - F.col("self_transfer")).cast("double").alias("real"), "amount_usd",
    ).withColumn("amt", F.col("amount_usd") * F.col("real"))  # fmt: skip

    zero = F.lit(0.0)
    out_rows = base.select(
        F.col("from_key").alias("acc"), "t", "tx_id", F.lit("out").alias("role"),
        F.col("real").alias("is_out"), zero.alias("is_in"), F.col("amt").alias("sent"), zero.alias("recv"),
        zero.alias("new_in"),
    )  # fmt: skip
    in_rows = base.select(
        F.col("to_key").alias("acc"), "t", "tx_id", F.lit("in").alias("role"),
        zero.alias("is_out"), F.col("real").alias("is_in"), zero.alias("sent"), F.col("amt").alias("recv"),
        (F.col("new_pair") * F.col("real")).alias("new_in"),
    )  # fmt: skip
    stream = out_rows.unionByName(in_rows)

    def past(hours: int) -> Any:
        return Window.partitionBy("acc").orderBy("t").rangeBetween(-hours * HOUR, -1)

    ever_before = Window.partitionBy("acc").orderBy("t").rangeBetween(Window.unboundedPreceding, -1)
    up_to_now = Window.partitionBy("acc").orderBy("t").rangeBetween(Window.unboundedPreceding, 0)
    last_in = F.max(F.when(F.col("is_in") == 1, F.col("t"))).over(ever_before)
    last_out = F.max(F.when(F.col("is_out") == 1, F.col("t"))).over(ever_before)
    stream = (
        stream.withColumn("out_cnt_24h", F.sum("is_out").over(past(24)))
        .withColumn("out_cnt_168h", F.sum("is_out").over(past(168)))
        .withColumn("sent_usd_168h", F.sum("sent").over(past(168)))
        .withColumn("in_cnt_24h", F.sum("is_in").over(past(24)))
        .withColumn("in_cnt_72h", F.sum("is_in").over(past(72)))
        .withColumn("recv_usd_24h", F.sum("recv").over(past(24)))
        .withColumn("recv_usd_168h", F.sum("recv").over(past(168)))
        .withColumn("in_new_72h", F.sum("new_in").over(past(72)))
        .withColumn("secs_since_last_in", F.col("t") - last_in)
        .withColumn("secs_since_last_out", F.col("t") - last_out)
        .withColumn("age_secs", F.col("t") - F.min("t").over(up_to_now))
    )
    counts = ["out_cnt_24h", "out_cnt_168h", "sent_usd_168h", "in_cnt_24h", "in_cnt_72h", "recv_usd_24h",
              "recv_usd_168h", "in_new_72h"]  # fmt: skip
    stream = stream.fillna(0.0, subset=counts)  # an empty window means 0; "never" times stay null

    sender = stream.filter(F.col("role") == "out").select(
        "tx_id", *[F.col(c).alias(f"s_{c}") for c in counts],
        F.col("secs_since_last_in").alias("s_secs_since_last_in"),
        F.col("secs_since_last_out").alias("s_secs_since_last_out"), F.col("age_secs").alias("s_age_secs"),
    )  # fmt: skip
    receiver = stream.filter(F.col("role") == "in").select(
        "tx_id", F.col("in_cnt_24h").alias("r_in_cnt_24h"), F.col("in_cnt_72h").alias("r_in_cnt_72h"),
        F.col("recv_usd_168h").alias("r_recv_usd_168h"), F.col("out_cnt_168h").alias("r_out_cnt_168h"),
        F.col("secs_since_last_in").alias("r_secs_since_last_in"),
        F.col("secs_since_last_out").alias("r_secs_since_last_out"), F.col("age_secs").alias("r_age_secs"),
    )  # fmt: skip

    # pair stream, same direction: how often A has paid B before (last 7 days, and ever in the data)
    pair = base.select(F.concat_ws(">", "from_key", "to_key").alias("pair"), "t", "tx_id", "real")
    w7 = Window.partitionBy("pair").orderBy("t").rangeBetween(-168 * HOUR, -1)
    wall = Window.partitionBy("pair").orderBy("t").rangeBetween(Window.unboundedPreceding, -1)
    pair = pair.select(
        "tx_id",
        (F.coalesce(F.sum("real").over(w7), F.lit(0.0)) * F.col("real")).alias("pair_cnt_168h"),
        (F.coalesce(F.sum("real").over(wall), F.lit(0.0)) * F.col("real")).alias("pair_cnt_before"),
    )
    out = base.select("tx_id").join(sender, "tx_id", "left").join(receiver, "tx_id", "left")
    return out.join(pair, "tx_id", "left")
