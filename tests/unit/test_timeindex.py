import pandas as pd

from tensionindex.timeindex import month_start


def test_scalar_forms_all_map_to_month_start():
    target = pd.Timestamp("2024-11-01")
    for v in ["2024-11", "2024-11-01", "2024M11", "2024-11-15", pd.Period("2024-11", freq="M"),
              pd.Timestamp("2024-11-30 13:00")]:
        assert month_start(v) == target, v


def test_series_mixed_strings():
    s = pd.Series(["2003-02", "2003-03-01", "2026-06-01"])
    out = month_start(s)
    assert str(out.dtype).startswith("datetime64")
    assert list(out.dt.strftime("%Y-%m-%d")) == ["2003-02-01", "2003-03-01", "2026-06-01"]


def test_period_series_and_datetime_index():
    p = pd.Series(pd.period_range("2020-01", "2020-03", freq="M"))
    assert list(month_start(p).dt.month) == [1, 2, 3]
    idx = pd.DatetimeIndex(["2020-01-17", "2020-02-29"])
    assert list(month_start(idx).day) == [1, 1]
