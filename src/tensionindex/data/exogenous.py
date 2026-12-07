"""Raw exogenous series loaders, without feature construction.

Every loader returns a month-indexed Series/DataFrame of raw levels, sorted, or
raises. The pipeline catches per-source failures and logs them.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import config
from ..timeindex import MONTH_COL, month_start


def _month_index(dates) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(month_start(pd.Series(pd.to_datetime(dates))))
    idx.name = MONTH_COL
    return idx


def load_gpr(path: Path = config.GPR_FILE) -> pd.DataFrame:
    gpr = pd.read_excel(path)
    gpr.index = _month_index(gpr["month"])
    return gpr[["GPR", "GPRT", "GPRA"]].sort_index()


GPRC_PREFIX = "GPRC_"


def load_gpr_countries(path: Path = config.GPR_FILE) -> pd.DataFrame:
    """Country-level geopolitical risk indices from the Caldara and Iacoviello export.

    The export carries one ``GPRC_<ISO3>`` column per covered country. The returned
    frame is month-indexed and its columns are the bare upper-case ISO3 codes, so a
    caller can intersect them with a wanted country set.
    """
    gpr = pd.read_excel(path)
    cols = [c for c in gpr.columns if isinstance(c, str) and c.startswith(GPRC_PREFIX)]
    if not cols:
        raise ValueError(f"no {GPRC_PREFIX}* columns in {path}")
    out = gpr[cols].apply(pd.to_numeric, errors="coerce")
    out.columns = [c[len(GPRC_PREFIX):].upper() for c in cols]
    out.index = _month_index(gpr["month"])
    return out.sort_index().dropna(how="all")


def load_emdat_groups() -> pd.DataFrame:
    """Monthly disaster counts and impacts for the commodity exposure groups.

    Thin wrapper over ``emdat.monthly_emdat_by_group`` so the group panel travels
    through the same loader plumbing (and the same vintage bookkeeping) as the other
    exogenous sources.
    """
    from .emdat import load_emdat, monthly_emdat_by_group

    return monthly_emdat_by_group(load_emdat(), config.DISASTER_EXPOSURE_GROUPS)


def load_gepu(path: Path = config.GEPU_FILE) -> pd.Series:
    g = pd.read_excel(path).dropna(subset=["Year", "Month"])
    idx = pd.to_datetime(dict(year=g["Year"].astype(int), month=g["Month"].astype(int), day=1))
    s = pd.Series(pd.to_numeric(g["GEPU_current"], errors="coerce").values, index=pd.DatetimeIndex(idx, name=MONTH_COL))
    return s.sort_index().rename("GEPU")


def load_inventories(path: Path = config.INVENTORIES_FILE) -> pd.Series:
    inv = pd.read_excel(path, sheet_name="Data 1", header=2)
    inv.columns = ["date", "stocks"]
    inv["date"] = pd.to_datetime(inv["date"])
    inv = inv.dropna(subset=["stocks"])
    m = inv.set_index("date")["stocks"].resample("MS").mean().sort_index()
    m.index.name = MONTH_COL
    return m.rename("inventories")


def load_enso_sst(path: Path = config.ENSO_FILE) -> pd.Series:
    raw = pd.read_csv(path, skiprows=1, sep=r"\s+", header=None)
    raw = raw[raw[0].astype(str).str.match(r"^\d{4}$")].copy()
    raw = raw.iloc[:, :13]
    raw.columns = ["year"] + list(range(1, 13))
    long = raw.melt(id_vars="year", var_name="mon", value_name="sst")
    long["sst"] = pd.to_numeric(long["sst"], errors="coerce")
    long = long[long["sst"] > -90]
    idx = pd.to_datetime(dict(year=long["year"].astype(int), month=long["mon"].astype(int), day=1))
    s = pd.Series(long["sst"].values, index=pd.DatetimeIndex(idx, name=MONTH_COL)).sort_index()
    return s.rename("nino34_sst")


def load_fao(path: Path = config.FAO_FILE) -> pd.DataFrame:
    fao = pd.read_excel(path, sheet_name="Indices_Monthly", header=2)
    fao = fao.rename(columns={"Food Price Index": "fpi", "Cereals": "cereals"}).dropna(subset=["Date"])
    fao.index = _month_index(fao["Date"])
    out = pd.DataFrame({"fpi": pd.to_numeric(fao["fpi"], errors="coerce"),
                        "cereals": pd.to_numeric(fao["cereals"], errors="coerce")}, index=fao.index)
    return out.sort_index()


def load_rig(path: Path = config.RIG_FILE) -> pd.Series:
    rig = pd.read_excel(path, sheet_name="WW Monthly", header=11)
    rig = rig[["Year", "Month", "Rig Count Value"]].dropna(subset=["Year", "Month"])
    rig["Rig Count Value"] = pd.to_numeric(rig["Rig Count Value"], errors="coerce")
    g = rig.groupby(["Year", "Month"], as_index=False)["Rig Count Value"].sum()
    idx = pd.to_datetime(dict(year=g["Year"].astype(int), month=g["Month"].astype(int), day=1))
    s = pd.Series(g["Rig Count Value"].values, index=pd.DatetimeIndex(idx, name=MONTH_COL)).sort_index()
    return s.rename("rig_count")


def load_vix(path: Path = config.VIX_FILE) -> pd.Series:
    vix = pd.read_csv(path)
    vix.columns = ["date", "vix"]
    vix["date"] = pd.to_datetime(vix["date"])
    vix["vix"] = pd.to_numeric(vix["vix"], errors="coerce")
    m = vix.dropna(subset=["vix"]).set_index("date")["vix"].resample("MS").mean().sort_index()
    m.index.name = MONTH_COL
    if m.index.min() > pd.Timestamp("2005-01-01"):
        raise ValueError(f"VIX history starts {m.index.min():%Y-%m} (>2005): re-download VIXCLS from FRED")
    return m.rename("vix")


LOADERS = {
    "gpr": load_gpr, "gepu": load_gepu, "inventories": load_inventories, "enso": load_enso_sst,
    "fao": load_fao, "rig": load_rig, "vix": load_vix,
    # country-level GPR and commodity disaster exposure for the extended feature blocks
    "gpr_countries": load_gpr_countries, "emdat_groups": load_emdat_groups,
}


def load_all_exogenous(*, strict: bool = False) -> tuple[dict, dict]:
    """Return ({name: series_or_frame}, {name: error_message}) for every exogenous source."""
    raw, errors = {}, {}
    for name, fn in LOADERS.items():
        try:
            raw[name] = fn()
        except Exception as e:  # noqa: BLE001 - per-source failures must not kill the run
            errors[name] = f"{type(e).__name__}: {e}"
            if strict:
                raise
    return raw, errors
