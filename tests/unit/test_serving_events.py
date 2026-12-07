import pandas as pd

from tensionindex.export.serving import refresh_event_gti


def test_event_gti_stats_come_from_current_index_and_keep_text():
    months = pd.date_range("2003-01-01", "2010-12-01", freq="MS")
    rows = [{"date": m.strftime("%Y-%m-%d"), "gti": 10.0 + (30.0 if "2009-01-01" <= m.strftime("%Y-%m-%d") <= "2009-06-01" else 0.0)}
            for m in months]
    events = [{"id": "e1", "start_date": "2009-01-01", "end_date": "2009-06-01", "gti_z": -9.0, "event_mean": -9.0,
               "pre_mean": -9.0, "gti_assessment": "stale", "why_text": "curated text"},
              {"id": "e2", "start_date": "2030-01-01", "end_date": "2030-03-01", "why_text": "future"}]
    glob = [{"date": m.strftime("%Y-%m-%d"), "gti": 50.0 if m.year == 2022 else 20.0}
            for m in pd.date_range("2018-01-01", "2024-12-01", freq="MS")]
    events.append({"id": "e3", "start_date": "2022-01-01", "end_date": "2022-12-01", "why_text": "global"})
    out = refresh_event_gti(events, {"global": glob, "africa_long_run": rows})
    e1, e2, e3 = out
    assert e1["gti_series"] == "africa_long_run" and e3["gti_series"] == "global"
    assert e3["event_mean"] == 50.0 and e3["pre_mean"] == 20.0
    assert e1["event_mean"] == 40.0 and e1["pre_mean"] == 10.0
    assert e1["gti_z"] > 1.0 and e1["gti_assessment"] == "strongly elevated"
    assert e1["why_text"] == "curated text" and e1["gti_months_covered"] == 6
    assert e2["gti_assessment"] == "outside GTI coverage" and e2["event_mean"] is None
