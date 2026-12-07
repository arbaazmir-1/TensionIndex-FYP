"""ACLED refresh: credential gate, token exchange, paging and appending (no network)."""
import pandas as pd
import pytest

from tensionindex import config
from tensionindex.data import refresh as rf


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class FakeSession:
    """Stands in for ``requests.Session``: serves one page of events per read call."""

    def __init__(self, events, *, limit, token="tok-123"):
        self.events = list(events)
        self.limit = limit
        self.token = token
        self.posts: list[tuple[str, dict]] = []
        self.gets: list[dict] = []

    def post(self, url, data=None, headers=None, timeout=None):
        self.posts.append((url, dict(data or {})))
        return FakeResponse({"access_token": self.token, "token_type": "Bearer"})

    def get(self, url, params=None, headers=None, timeout=None):
        params = dict(params or {})
        self.gets.append({"url": url, "params": params, "headers": dict(headers or {})})
        page = int(params.get("page", 1))
        lo, hi = (page - 1) * self.limit, page * self.limit
        return FakeResponse({"status": 200, "success": True, "count": len(self.events), "data": self.events[lo:hi]})


def _events(start: str, n: int) -> list[dict]:
    days = pd.date_range(start, periods=n, freq="D")
    return [{"event_date": d.strftime("%Y-%m-%d"), "country": "Nowhere", "fatalities": str(i % 3),
             "event_type": "Protests"} for i, d in enumerate(days)]


@pytest.fixture
def local_export(tmp_path):
    """A stand-in for acled_2022_2025.csv whose last event is 2025-06-17."""
    p = tmp_path / "acled_2022_2025.csv"
    pd.DataFrame({"event_date": ["2025-06-15", "2025-06-16", "2025-06-17"],
                  "country": ["A", "B", "C"], "fatalities": [0, 1, 2],
                  "event_type": ["Protests", "Riots", "Battles"]}).to_csv(p, index=False)
    return p


def test_no_credentials_skips_without_touching_the_network():
    out = rf.refresh_acled(env={}, session=None)
    assert out == {"ok": True, "skipped": rf.ACLED_SKIP_MSG}
    assert "credentials" in out["skipped"]
    assert rf.acled_credentials({}) is None


def test_credentials_from_either_environment_form():
    assert rf.acled_credentials({"ACLED_EMAIL": "a@b.c", "ACLED_PASSWORD": "pw"})["mode"] == "password"
    assert rf.acled_credentials({"ACLED_API_KEY": "k"}) == {"mode": "token", "token": "k"}
    assert rf.acled_credentials({"ACLED_EMAIL": "a@b.c"}) is None      # password missing


def test_last_acled_event_reads_every_export(local_export, tmp_path):
    other = tmp_path / "acled_2025_2026.csv"
    pd.DataFrame({"event_date": ["2025-07-01"], "country": ["D"], "fatalities": [0],
                  "event_type": ["Protests"]}).to_csv(other, index=False)
    assert rf.last_acled_event([local_export]) == pd.Timestamp("2025-06-17")
    assert rf.last_acled_event([local_export, other]) == pd.Timestamp("2025-07-01")


def test_token_exchange_uses_the_password_grant():
    s = FakeSession([], limit=3)
    assert rf.acled_token(s, "a@b.c", "pw") == "tok-123"
    url, data = s.posts[0]
    assert url == config.ACLED_TOKEN_URL
    assert data == {"username": "a@b.c", "password": "pw", "grant_type": "password", "client_id": "acled"}


def test_paging_stops_on_a_short_page():
    s = FakeSession(_events("2025-06-18", 7), limit=3)
    df = rf.fetch_acled_events(s, "tok", "2025-06-18", "2025-06-30", limit=3)
    assert len(df) == 7
    assert [g["params"]["page"] for g in s.gets] == [1, 2, 3]          # 3 + 3 + 1 then stop
    p = s.gets[0]["params"]
    assert p["event_date"] == "2025-06-18|2025-06-30" and p["_format"] == "json"
    assert p["fields"] == config.ACLED_API_FIELDS
    assert s.gets[0]["headers"]["Authorization"] == "Bearer tok"
    assert df["event_date"].dtype.kind == "M" and df["fatalities"].dtype.kind == "i"


def test_paging_stops_on_an_empty_page():
    s = FakeSession(_events("2025-06-18", 6), limit=3)
    df = rf.fetch_acled_events(s, "tok", "2025-06-18", "2025-06-30", limit=3)
    assert len(df) == 6
    assert [g["params"]["page"] for g in s.gets] == [1, 2, 3]          # third page comes back empty


def test_max_pages_is_honoured():
    s = FakeSession(_events("2025-06-18", 20), limit=2)
    df = rf.fetch_acled_events(s, "tok", "2025-06-18", "2025-07-30", limit=2, max_pages=3)
    assert len(df) == 6 and len(s.gets) == 3


def test_api_error_payload_raises():
    class Failing(FakeSession):
        def get(self, url, params=None, headers=None, timeout=None):
            return FakeResponse({"success": False, "error": [{"message": "bad key"}]})

    with pytest.raises(RuntimeError, match="ACLED API error"):
        rf.fetch_acled_events(Failing([], limit=2), "tok", "2025-06-18")


def test_refresh_appends_only_rows_newer_than_the_local_export(local_export, tmp_path):
    dest = tmp_path / "acled_2025_2026.csv"
    # the API returns two already-known days plus four new ones
    payload = _events("2025-06-16", 6)
    s = FakeSession(payload, limit=100)
    out = rf.refresh_acled(env={"ACLED_EMAIL": "a@b.c", "ACLED_PASSWORD": "pw"}, session=s,
                           files=[local_export], dest=dest)
    assert out["ok"] and out["rows_added"] == 4                        # 2025-06-18 .. 2025-06-21
    assert out["last_local_event"] == "2025-06-17"
    written = pd.read_csv(dest)
    assert list(written.columns) == list(rf.ACLED_EVENT_COLS)
    assert written["event_date"].min() == "2025-06-18" and len(written) == 4
    assert s.gets[0]["params"]["event_date"].startswith("2025-06-18|")  # asked only for new days


def test_second_refresh_merges_without_duplicating(local_export, tmp_path):
    dest = tmp_path / "acled_2025_2026.csv"
    env = {"ACLED_API_KEY": "k"}
    rf.refresh_acled(env=env, session=FakeSession(_events("2025-06-18", 3), limit=100),
                     files=[local_export], dest=dest)
    out = rf.refresh_acled(env=env, session=FakeSession(_events("2025-06-19", 4), limit=100),
                           files=[local_export, dest], dest=dest)
    written = pd.read_csv(dest)
    assert out["ok"] and out["rows_added"] == 2                        # only 2025-06-23, 2025-06-24 are new
    assert len(written) == len(written.drop_duplicates()) == 5         # 06-18 .. 06-22
    assert written["event_date"].is_monotonic_increasing
    assert dest.with_suffix(dest.suffix + ".prev").exists()            # previous file kept


def test_nothing_new_is_reported_as_skipped(local_export, tmp_path):
    s = FakeSession([], limit=100)
    out = rf.refresh_acled(env={"ACLED_API_KEY": "k"}, session=s, files=[local_export],
                           dest=tmp_path / "acled_2025_2026.csv")
    assert out["ok"] and out["skipped"].startswith("no ACLED events after 2025-06-17")
    assert not (tmp_path / "acled_2025_2026.csv").exists()


def test_dry_run_makes_no_request(local_export):
    s = FakeSession(_events("2025-06-18", 3), limit=100)
    out = rf.refresh_acled(env={"ACLED_API_KEY": "k"}, session=s, dry_run=True, files=[local_export])
    assert out == {"ok": True, "dry_run": True, "url": config.ACLED_READ_URL,
                   "since": "2025-06-18", "last_local_event": "2025-06-17"}
    assert s.gets == [] and s.posts == []


def test_refresh_reports_acled_without_credentials(monkeypatch):
    for var in ("ACLED_EMAIL", "ACLED_PASSWORD", "ACLED_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    out = rf.refresh(sources=["acled"])
    assert out["acled"] == {"ok": True, "skipped": rf.ACLED_SKIP_MSG}


def test_config_joins_the_refresh_file_only_when_present():
    files = config.acled_files()
    assert config.ACLED_BASE_FILES[0] in files
    assert (config.ACLED_REFRESH_FILE in files) == config.ACLED_REFRESH_FILE.exists()
