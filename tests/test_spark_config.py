"""The local Spark configuration (runs without Spark or Java installed)."""

from __future__ import annotations

from fincrime.common.spark import spark_settings


def test_spark_settings_use_naive_timestamps_and_local_temp_dir():
    s = spark_settings({"driver_memory": "2g", "shuffle_partitions": 8, "local_dir": "data/spark_tmp",
                        "timezone": "UTC"})  # fmt: skip
    assert s["spark.sql.timestampType"] == "TIMESTAMP_NTZ" and s["spark.sql.session.timeZone"] == "UTC"
    assert s["spark.sql.shuffle.partitions"] == "8" and s["spark.local.dir"].endswith("spark_tmp")
