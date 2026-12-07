"""Two-hop upstream graph features in PySpark (fincrime.aml.spark_graph) against a brute-force loop.

The flags describe the sender S of every earlier payment X received by A; the features sum, over the 72 hours before
the scored transaction (current minute excluded), the dollars A (and B) received through flagged payments. The loop
applies those definitions literally. Skipped where PySpark or Java is not installed.
"""

from __future__ import annotations

import os
import shutil

import numpy as np
import pandas as pd
import pytest

from fincrime.common.spark import prepare_environment, spark_settings

pytest.importorskip("pyspark")
if not (shutil.which("java") or os.environ.get("JAVA_HOME")):
    pytest.skip("Java is not installed: Spark tests skipped", allow_module_level=True)

from fincrime.aml import spark_graph as sg  # noqa: E402

T0 = pd.Timestamp("2022-09-01")
H = 3600


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    prepare_environment()
    builder = SparkSession.builder.master("local[2]").appName("tests-graph")
    for k, v in spark_settings({"driver_memory": "1g", "shuffle_partitions": 2, "local_dir": "data/spark_tmp",
                                "timezone": "UTC"}).items():  # fmt: skip
        builder = builder.config(k, v)
    session = builder.getOrCreate()
    yield session
    session.stop()


def random_inputs(n: int = 300, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    acc = np.array([f"9|A{i}" for i in range(6)])
    minute = rng.integers(0, 8 * 24 * 60, n)
    minute[: n // 10] = minute[n // 10 : 2 * (n // 10)]  # same-minute ties
    df = pd.DataFrame({
        "tx_id": np.arange(n, dtype=np.int64), "timestamp": T0 + pd.to_timedelta(minute, unit="min"),
        "from_key": acc[rng.integers(0, 6, n)], "to_key": acc[rng.integers(0, 6, n)],
        "amount_usd": rng.lognormal(6, 1, n).round(2), "new_pair": rng.integers(0, 2, n).astype(float),
        "s_in_new_72h": rng.integers(0, 6, n).astype(float), "s_age_secs": rng.integers(0, 6 * 86400, n).astype(float),
        "received_usd": np.where(rng.random(n) < 0.3, 0.0, rng.uniform(100, 1000, n)),
    })  # fmt: skip
    df["sent_usd"] = df["received_usd"] * rng.choice([0.95, 1.0, 1.5], n)
    df["self_transfer"] = (df["from_key"] == df["to_key"]).astype("int32")
    return df


def to_spark(spark, df: pd.DataFrame):
    from pyspark.sql import types as T

    num = ["amount_usd", "new_pair", "s_in_new_72h", "s_age_secs", "received_usd", "sent_usd"]
    schema = T.StructType([T.StructField("tx_id", T.LongType()), T.StructField("timestamp", T.TimestampNTZType()),
                           T.StructField("from_key", T.StringType()), T.StructField("to_key", T.StringType()),
                           *[T.StructField(c, T.DoubleType()) for c in num],
                           T.StructField("self_transfer", T.IntegerType())])  # fmt: skip
    rows = [(int(r.tx_id), r.timestamp.to_pydatetime(), r.from_key, r.to_key, *[float(getattr(r, c)) for c in num],
             int(r.self_transfer)) for r in df.itertuples(index=False)]  # fmt: skip
    return spark.createDataFrame(rows, schema=schema)


def test_graph_features_match_brute_force(spark):
    df = random_inputs()
    got = pd.DataFrame([r.asDict() for r in sg.graph_features(sg.upstream_flags(to_spark(spark, df))).collect()])
    got = got.set_index("tx_id").sort_index()

    real = df["self_transfer"].to_numpy() == 0
    flags = {
        "new": real & (df["new_pair"].to_numpy() == 1),
        "collector": real & (df["s_in_new_72h"].to_numpy() >= 3),
        "young": real & (df["s_age_secs"].to_numpy() < 72 * H),
        "forward": real & (df["received_usd"].to_numpy() > 0)
        & (np.abs(df["sent_usd"].to_numpy() / np.where(df["received_usd"] > 0, df["received_usd"], 1) - 1) <= 0.1),
    }
    amt = df["amount_usd"].to_numpy() * real
    t = ((df["timestamp"] - T0) // pd.Timedelta(seconds=1)).to_numpy()
    a, b = df["from_key"].to_numpy(), df["to_key"].to_numpy()
    for i in range(len(df)):
        win = (t >= t[i] - 72 * H) & (t < t[i])
        for who, key, prefix in (("sender", a[i], "up"), ("receiver", b[i], "r_up")):
            into = win & (b == key)  # earlier payments received by this account
            assert got.at[i, f"{prefix}_recv_usd_72h"] == pytest.approx(amt[into].sum()), (who, i)
            for f, mask in flags.items():
                if prefix == "r_up" and f == "young":
                    continue
                assert got.at[i, f"{prefix}_{f}_usd_72h"] == pytest.approx(amt[into & mask].sum()), (who, f, i)
    assert set(sg.GRAPH_FEATURES) <= set(got.columns)
