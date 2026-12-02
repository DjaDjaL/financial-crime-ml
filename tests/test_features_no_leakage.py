import pandas as pd

from fincrime.fraud.features import past_velocity


def test_velocity_uses_past_only():
    t = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00", "2026-01-01 03:00", "2026-01-03 00:00"])
    df = pd.DataFrame({"uid": ["a", "a", "a", "a"], "ts": t, "amt": [10.0, 20.0, 30.0, 40.0]})
    f = past_velocity(df, "uid", "ts", "amt", "24h")
    # recomputed by hand from strictly earlier rows within 24h
    assert f["n_24h"].tolist() == [0, 1, 2, 0]
    assert f["sum_24h"].tolist() == [0.0, 10.0, 30.0, 0.0]
