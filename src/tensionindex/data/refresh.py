"""``python -m tensionindex refresh-data``: download refreshed public sources into data/raw.

Rules: never overwrite a good file with a truncated one (size and schema checks), keep the
previous file as ``*.prev``, retry with backoff over HTTP/1.1 (HTTP/2 stalls were observed).
Sources needing credentials (ACLED, EM-DAT, EIA) are reported, not fetched.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Mapping

import pandas as pd

from .. import config

UA = "Mozilla/5.0 (TensionIndex data refresh)"
WB_PAGE = "https://www.worldbank.org/en/research/commodity-markets"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1=946684800&period2={end}&interval=1d"
HDX_PACKAGE = "https://data.humdata.org/api/3/action/package_show?id={pkg}"

SOURCES = {
    "pink_sheet": {"file": config.PINK_SHEET_FILE, "kind": "worldbank_monthly"},
    "fred_brent": {"file": config.FRED_BRENT_FILE, "url": FRED.format(sid="DCOILBRENTEU"), "kind": "fred"},
    "fred_gas": {"file": config.FRED_HENRY_HUB_FILE, "url": FRED.format(sid="MHHNGSP"), "kind": "fred"},
    "vix": {"file": config.VIX_FILE, "url": FRED.format(sid="VIXCLS"), "kind": "fred"},
    "gpr": {"file": config.GPR_FILE, "url": "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls", "kind": "binary"},
    "gepu": {"file": config.GEPU_FILE, "url": "https://www.policyuncertainty.com/media/Global_Policy_Uncertainty_Data.xlsx", "kind": "binary"},
    "enso": {"file": config.ENSO_FILE, "url": "https://psl.noaa.gov/data/correlation/nina34.data", "kind": "text"},
    # daily front-month futures closes for the month-end features (wheat and gas have no daily FRED series)
    "fut_wheat": {"file": config.FUT_WHEAT_FILE, "symbol": "ZW=F", "kind": "yahoo_daily"},
    "fut_ttf": {"file": config.FUT_TTF_FILE, "symbol": "TTF=F", "kind": "yahoo_daily"},
    # ACLED's public country-month aggregates (no login): extend the displayed GTI only
    "acled_hdx": {"file": config.ACLED_HDX_FILE, "package": config.ACLED_HDX_PACKAGE, "kind": "hdx_xlsx"},
}
CREDENTIALED = {"emdat": "EM-DAT login", "eia_inventories": "EIA API key",
                "rig_count": "Baker Hughes site blocks scripted downloads"}
# ACLED is handled by ``refresh_acled``: it uses the API when credentials are set and
# reports the same "skipped" result as the other credentialed sources otherwise.
ACLED_EVENT_COLS = ("event_date", "country", "fatalities", "event_type")
ACLED_SKIP_MSG = "not refreshed: needs ACLED credentials (ACLED_EMAIL + ACLED_PASSWORD, or ACLED_API_KEY)"


def _curl(url: str, dest: Path, *, timeout: int = 120, retries: int = 3) -> None:
    last = None
    for attempt in range(retries):
        try:
            subprocess.run(["curl", "-sS", "-L", "--http1.1", "-m", str(timeout), "-A", UA, "-o", str(dest), url],
                           check=True, capture_output=True)
            if dest.exists() and dest.stat().st_size > 1024:
                return
            last = RuntimeError(f"empty download ({dest.stat().st_size if dest.exists() else 0} bytes)")
        except subprocess.CalledProcessError as e:
            last = RuntimeError(e.stderr.decode(errors="ignore")[:200])
        time.sleep(2 * (attempt + 1))
    raise last or RuntimeError("download failed")


def current_pink_sheet_url() -> str:
    tmp = config.DATA_RAW / ".cmo_page.html"
    _curl(WB_PAGE, tmp, timeout=60)
    html = tmp.read_text(errors="ignore")
    tmp.unlink(missing_ok=True)
    m = re.search(r"https://thedocs\.worldbank\.org/[^\"']+CMO-Historical-Data-Monthly\.xlsx", html)
    if not m:
        raise RuntimeError("could not find the CMO-Historical-Data-Monthly.xlsx link on the World Bank page")
    return m.group(0)


def current_hdx_url(package: str) -> str:
    """The package's first resource URL from the HDX CKAN API (it changes with each upload)."""
    tmp = config.DATA_RAW / ".hdx_package.json"
    _curl(HDX_PACKAGE.format(pkg=package), tmp, timeout=60)
    meta = json.loads(tmp.read_text())
    tmp.unlink(missing_ok=True)
    return meta["result"]["resources"][0]["url"]


def yahoo_chart_to_frame(payload: dict) -> pd.DataFrame:
    """Daily closes from a Yahoo chart API response, dated in the exchange's own time zone."""
    r = payload["chart"]["result"][0]
    ts = (pd.to_datetime(r["timestamp"], unit="s").tz_localize("UTC")
          .tz_convert(r["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize())
    close = pd.Series(r["indicators"]["quote"][0]["close"], index=ts, dtype=float)
    close = close[~close.index.duplicated(keep="last")].dropna().round(4)
    return pd.DataFrame({"observation_date": close.index.strftime("%Y-%m-%d"),
                         r["meta"]["symbol"].replace("=", "_"): close.values})


def _validate(kind: str, path: Path) -> dict:
    if kind == "worldbank_monthly":
        from .prices import load_pink_sheet, pink_sheet_updated_on
        df = load_pink_sheet(path)
        return {"last_month": df["month"].max().strftime("%Y-%m"), "rows": int(len(df)), "updated_on": pink_sheet_updated_on(path)}
    if kind in ("fred", "yahoo_daily"):
        df = pd.read_csv(path)
        assert df.shape[1] == 2 and len(df) > (1000 if kind == "fred" else 500), f"unexpected {kind} CSV shape"
        return {"last_date": str(df.iloc[-1, 0]), "rows": int(len(df))}
    if kind == "binary":
        assert path.stat().st_size > 10_000, "file too small"
        pd.read_excel(path, nrows=5)
        return {"bytes": path.stat().st_size}
    if kind == "hdx_xlsx":
        from .acled import HDX_COLS
        assert path.stat().st_size > 1_000_000, "file too small"
        sheets = pd.read_excel(path, sheet_name=None, nrows=5)
        ok = [n for n, s in sheets.items() if set(HDX_COLS) <= set(s.columns)]
        assert ok, f"no sheet with columns {HDX_COLS} (sheets: {list(sheets)})"
        return {"bytes": path.stat().st_size, "sheets": ok}
    if kind == "text":
        txt = path.read_text(errors="ignore").splitlines()
        assert len(txt) > 40 and re.match(r"^\s*\d{4}", txt[1]), "unexpected NOAA format"
        return {"lines": len(txt)}
    return {}


# ---------------------------------------------------------------------------
# ACLED (API, credentials required)
# ---------------------------------------------------------------------------
def acled_credentials(env: Mapping[str, str] | None = None) -> dict | None:
    """ACLED credentials from the environment, or None when none are set.

    ``ACLED_EMAIL`` plus ``ACLED_PASSWORD`` request an OAuth token; ``ACLED_API_KEY``
    is used directly as a bearer token.
    """
    env = os.environ if env is None else env
    email = str(env.get("ACLED_EMAIL") or "").strip()
    password = str(env.get("ACLED_PASSWORD") or "").strip()
    key = str(env.get("ACLED_API_KEY") or "").strip()
    if email and password:
        return {"mode": "password", "email": email, "password": password}
    if key:
        return {"mode": "token", "token": key}
    return None


def acled_token(session, email: str, password: str, *, timeout: int = 60) -> str:
    """Exchange an ACLED account for an OAuth access token."""
    resp = session.post(config.ACLED_TOKEN_URL,
                        data={"username": email, "password": password,
                              "grant_type": "password", "client_id": "acled"},
                        headers={"Accept": "application/json"}, timeout=timeout)
    resp.raise_for_status()
    token = (resp.json() or {}).get("access_token")
    if not token:
        raise RuntimeError("ACLED token response carried no access_token")
    return str(token)


def last_acled_event(files=None) -> pd.Timestamp:
    """Latest ``event_date`` across the ACLED exports on disk."""
    files = [Path(f) for f in (files if files is not None else config.acled_files())]
    last = pd.NaT
    for f in files:
        if not f.exists():
            continue
        dates = pd.to_datetime(pd.read_csv(f, usecols=["event_date"])["event_date"], errors="coerce")
        if len(dates.dropna()):
            m = dates.max()
            last = m if pd.isna(last) else max(last, m)
    if pd.isna(last):
        raise RuntimeError("no ACLED export with an event_date column in data/raw")
    return pd.Timestamp(last).normalize()


def fetch_acled_events(session, token: str, start, end=None, *, limit: int = config.ACLED_PAGE_LIMIT,
                       max_pages: int = config.ACLED_MAX_PAGES, timeout: int = 120) -> pd.DataFrame:
    """Page through the ACLED read endpoint for events in ``[start, end]``.

    Paging stops on an empty page, on a short page (fewer rows than ``limit``) or at
    ``max_pages``. Returns the raw rows as a frame with the ACLED event columns.
    """
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize() if end is not None else pd.Timestamp.today().normalize()
    rows: list[dict] = []
    for page in range(1, max_pages + 1):
        resp = session.get(config.ACLED_READ_URL,
                           params={"_format": "json", "event_date": f"{start:%Y-%m-%d}|{end:%Y-%m-%d}",
                                   "event_date_where": "BETWEEN", "fields": config.ACLED_API_FIELDS,
                                   "limit": limit, "page": page},
                           headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                           timeout=timeout)
        resp.raise_for_status()
        payload = resp.json() or {}
        if payload.get("success") is False:
            raise RuntimeError(f"ACLED API error: {str(payload.get('error'))[:200]}")
        data = payload.get("data") or []
        rows += list(data)
        if len(data) < limit:
            break
    out = pd.DataFrame(rows, columns=list(ACLED_EVENT_COLS)) if rows else pd.DataFrame(columns=list(ACLED_EVENT_COLS))
    out = out.reindex(columns=list(ACLED_EVENT_COLS))
    out["event_date"] = pd.to_datetime(out["event_date"], errors="coerce")
    out["fatalities"] = pd.to_numeric(out["fatalities"], errors="coerce").fillna(0).astype(int)
    return out.dropna(subset=["event_date"]).reset_index(drop=True)


def append_acled_rows(new: pd.DataFrame, dest: Path = None) -> dict:
    """Merge newly fetched events into the refresh export and write it.

    Existing rows in ``dest`` are kept, duplicates on the four event columns are dropped
    and the file is sorted by event date. The previous file is copied to ``*.prev``.
    """
    dest = Path(config.ACLED_REFRESH_FILE if dest is None else dest)
    parts = []
    if dest.exists():
        old = pd.read_csv(dest)
        old["event_date"] = pd.to_datetime(old["event_date"], errors="coerce")
        parts.append(old.reindex(columns=list(ACLED_EVENT_COLS)))
    parts.append(new.reindex(columns=list(ACLED_EVENT_COLS)))
    merged = pd.concat(parts, ignore_index=True).dropna(subset=["event_date"])
    merged = merged.drop_duplicates(subset=list(ACLED_EVENT_COLS)).sort_values("event_date").reset_index(drop=True)
    if dest.exists():
        shutil.copy2(dest, dest.with_suffix(dest.suffix + ".prev"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    out = merged.copy()
    out["event_date"] = out["event_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(dest, index=False)
    return {"file": str(dest), "rows_total": int(len(merged)),
            "last_event": merged["event_date"].max().strftime("%Y-%m-%d") if len(merged) else None}


def refresh_acled(*, session=None, env: Mapping[str, str] | None = None, dry_run: bool = False,
                  files=None, dest: Path = None) -> dict:
    """Append ACLED events newer than the local exports into ``acled_2025_2026.csv``.

    Without credentials nothing is fetched and the source reports itself as skipped,
    exactly like the other credentialed sources.
    """
    creds = acled_credentials(env)
    if creds is None:
        return {"ok": True, "skipped": ACLED_SKIP_MSG}
    try:
        last = last_acled_event(files)
        start = last + pd.Timedelta(days=1)
        if dry_run:
            return {"ok": True, "dry_run": True, "url": config.ACLED_READ_URL,
                    "since": start.strftime("%Y-%m-%d"), "last_local_event": last.strftime("%Y-%m-%d")}
        if session is None:
            import requests  # local import: never needed in tests

            session = requests.Session()
        token = creds["token"] if creds["mode"] == "token" else acled_token(session, creds["email"], creds["password"])
        fetched = fetch_acled_events(session, token, start)
        new = fetched[fetched["event_date"] > last]
        if new.empty:
            return {"ok": True, "skipped": f"no ACLED events after {last:%Y-%m-%d}",
                    "last_local_event": last.strftime("%Y-%m-%d")}
        info = append_acled_rows(new, dest)
        return {"ok": True, "url": config.ACLED_READ_URL, "rows_added": int(len(new)),
                "last_local_event": last.strftime("%Y-%m-%d"), **info}
    except Exception as e:  # noqa: BLE001 - one bad source must not kill the refresh
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def refresh(sources=None, *, dry_run: bool = False, session=None) -> dict:
    results = {}
    for name, spec in SOURCES.items():
        if sources and name not in sources:
            continue
        dest: Path = spec["file"]
        tmp = dest.with_suffix(dest.suffix + ".download")
        try:
            if spec["kind"] == "worldbank_monthly":
                url = current_pink_sheet_url()
            elif spec["kind"] == "hdx_xlsx":
                url = current_hdx_url(spec["package"])
            elif spec["kind"] == "yahoo_daily":
                url = YAHOO.format(sym=spec["symbol"].replace("=", "%3D"), end=int(time.time()))
            else:
                url = spec["url"]
            if dry_run:
                results[name] = {"ok": True, "dry_run": True, "url": url}
                continue
            _curl(url, tmp)
            if spec["kind"] == "yahoo_daily":
                yahoo_chart_to_frame(json.loads(tmp.read_text())).to_csv(tmp, index=False)
            info = _validate(spec["kind"], tmp)
            if dest.exists():
                old_info = _validate(spec["kind"], dest)
                newer = str(info.get("last_month") or info.get("last_date") or "") >= str(old_info.get("last_month") or old_info.get("last_date") or "")
                if not newer:
                    tmp.unlink(missing_ok=True)
                    results[name] = {"ok": True, "skipped": "download is not newer than the current file", "current": old_info}
                    continue
                shutil.copy2(dest, dest.with_suffix(dest.suffix + ".prev"))
            shutil.move(tmp, dest)
            results[name] = {"ok": True, "url": url, **info}
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            results[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    if not sources or "acled" in sources:
        results["acled"] = refresh_acled(dry_run=dry_run, session=session)
    for name, why in CREDENTIALED.items():
        if not sources or name in sources:
            results[name] = {"ok": True, "skipped": f"not refreshed: needs {why}"}
    return results
