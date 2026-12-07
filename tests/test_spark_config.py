"""The local Spark configuration, its sizing for this computer, and the step-2 configs (no Spark or Java needed)."""

from __future__ import annotations

import pytest

from fincrime.aml.spark_rules import RuleConfigV2, check_split
from fincrime.common.config import load_yaml
from fincrime.common.spark import size_for_machine, spark_settings


def test_spark_settings_use_naive_timestamps_and_local_temp_dir():
    s = spark_settings({"driver_memory": "2g", "shuffle_partitions": 8, "local_dir": "data/spark_tmp",
                        "timezone": "UTC"})  # fmt: skip
    assert s["spark.sql.timestampType"] == "TIMESTAMP_NTZ" and s["spark.sql.session.timeZone"] == "UTC"
    assert s["spark.sql.shuffle.partitions"] == "8" and s["spark.local.dir"].endswith("spark_tmp")


def test_size_for_machine_caps_memory_and_cores():
    # the 16 GB / 22-thread laptop that froze with 10g and local[*]
    out = size_for_machine({"driver_memory": "10g", "master": "local[*]"}, total_gb=15.6, cpus=22)
    assert out["driver_memory"] == "6g"  # 40 % of the RAM
    assert out["master"] == "local[8]"  # (6144 - 300) MB x 0.6 / 400 MB per task = 8.6 -> 8
    # values already below the caps are kept; unknown RAM keeps the configured memory
    assert size_for_machine({"driver_memory": "4g", "master": "local[4]"}, 64, 16)["master"] == "local[4]"
    assert size_for_machine({"driver_memory": "6g", "master": "local[8]"}, None, 22)["driver_memory"] == "6g"


def test_split_medium_is_ordered_and_rejects_overlaps():
    blocks = check_split(load_yaml("configs/split_aml_medium.yaml"))
    assert [b[0] for b in blocks] == ["burn_in", "train", "valid", "test"]
    with pytest.raises(ValueError, match="before the end"):
        check_split({"burn_in": [0, 1], "train": [2, 9], "valid": [9, 12], "test": [13, 15]})


def test_rules_medium_config_is_consistent():
    cfg = RuleConfigV2.from_dict(load_yaml("configs/rules_medium.yaml"))
    assert cfg.fan_mode == "combined" and cfg.baseline_hours > cfg.base.fan_out_hours
    with pytest.raises(ValueError, match="fan_mode"):
        RuleConfigV2.from_dict({**load_yaml("configs/rules_medium.yaml"), "fan_mode": "magic"})
