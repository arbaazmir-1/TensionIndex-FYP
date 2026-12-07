"""Project-wide constants and per-commodity specifications.

Label thresholds are defined exactly once (``CommoditySpec.labels``) so every report string is
rendered from the same numbers the code uses.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(os.environ.get("TENSIONINDEX_ROOT", Path(__file__).resolve().parents[2]))
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROC = REPO_ROOT / "data" / "processed"
OUTPUTS = REPO_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
REPORTS = OUTPUTS / "reports"
METRICS = OUTPUTS / "metrics"
PREDICTIONS = OUTPUTS / "predictions"
MODELS_DIR = REPO_ROOT / "models"
LOGS_DIR = REPO_ROOT / "logs"
EXPRESS_DATA = REPO_ROOT / "apps" / "server" / "data"
FASTAPI_SEED = REPO_ROOT / "apps" / "api" / "seed.json"


def ensure_dirs() -> None:
    for d in (DATA_PROC, FIGURES, REPORTS, METRICS, PREDICTIONS, MODELS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Reproducibility and time windows
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
SAMPLE_START = pd.Timestamp("2003-01-01")          # ACLED coverage start

TRAIN_END = pd.Timestamp("2019-12-31")             # training cut-off of the quantile label target_C
HPO_TRAIN_END = pd.Timestamp("2014-12-31")         # HPO data must not overlap any rolling test year

ROLLING_TEST_YEARS = tuple(range(2015, 2027))      # expanding-window test years (skipped when no rows)

# ARIMA
ARIMA_TRAIN_END = pd.Timestamp("2021-12-01")       # fixed structural-break holdout
ARIMA_TEST_START = pd.Timestamp("2022-01-01")
ARIMA_TEST_END = pd.Timestamp("2023-12-01")
WALKFORWARD_ORIGIN_START = pd.Timestamp("2019-01-01")
HORIZONS = (1, 3, 6, 12)
LIVE_HORIZON = 12
CI_ALPHA = 0.10                                    # 90% intervals everywhere

# Granger
GRANGER_ALPHA = 0.10
GRANGER_RETURN_LAGS = 3
GRANGER_VOL_LAGS = 6
GC_PREDICTORS = {
    "disaster_severity_score": "Disaster Severity",
    "gpr_lag1": "GPR (lag1)",
    "gepu_lag1": "GEPU (lag1)",
}
# Pre-specified secondary hypothesis (2026-10-11): the country-level geopolitical risk each market is
# exposed to, one predictor per commodity, tested as its OWN Benjamini-Hochberg family (spec
# "exposure") so it never dilutes the primary tests, and reported whatever the outcome.
GC_EXPOSURE = {
    "brent": ("gprc_gulf_lag1", "GPR Gulf producers (lag1)"),
    "wheat": ("gprc_blacksea_lag1", "GPR Black Sea (lag1)"),
    "natgas": ("gprc_rus_lag1", "GPR Russia (lag1)"),
}

# GTI
GTI_REFERENCE_WINDOW = (pd.Timestamp("2003-01-01"), pd.Timestamp("2019-12-31"))
GTI_W_CONFLICT = 0.6
GTI_W_DISASTER = 0.4
GTI_GLOBAL_START = pd.Timestamp("2018-01-01")    # ACLED covers most of the world from 2018: the global GTI starts here
GTI_GLOBAL_YEARS = (2018, 2024)                   # a country joins the global set with events in every one of these years
GTI_GLOBAL_REFERENCE_WINDOW = (pd.Timestamp("2018-01-01"), pd.Timestamp("2019-12-31"))  # fixed conflict reference: the globally covered part of 2003-2019

# Partial-month guard for daily series aggregated to monthly
MIN_TRADING_DAYS_FOR_MONTH = 15

# ---------------------------------------------------------------------------
# Commodity specifications
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LabelSpec:
    name: str
    rule: str                    # human-readable rule, rendered into reports
    threshold: float | None = None
    quantile: float | None = None
    two_sided: bool = False      # True: |monthly return| above the threshold (direction-free shock)

    def describe(self) -> str:
        side = "|monthly return|" if self.two_sided else "monthly return"
        if self.threshold is not None:
            return f"{side} > {self.threshold:.0%}"
        return f"{side} above the training-period {self.quantile:.0%} quantile"


@dataclass(frozen=True)
class CommoditySpec:
    key: str
    display: str
    frontend_key: str
    unit: str
    color: str
    price_source: str                        # "fred_daily" | "pink_sheet"
    pink_sheet_terms: tuple[str, ...]
    labels: dict[str, LabelSpec]
    primary_label: str
    seasonal_lags: bool
    extra_features: str | None               # None | "wheat_extra" | "natgas_extra"
    ro_model: str
    ro_top_k: int
    arimax_exog: tuple[str, ...]
    daily_file: str | None = None             # daily closes in data/raw for the month-end features
    feature_whitelist: tuple[str, ...] | None = None   # pre-registered model features (None: all)

    @property
    def label(self) -> LabelSpec:
        return self.labels[self.primary_label]


#: the two-sided companion of the primary label: |return| above the SAME threshold.
TWO_SIDED_LABEL = "target_abs"


def _labels(a: float, b: float, primary: str) -> dict[str, LabelSpec]:
    """The three directional labels plus ``target_abs``, the two-sided twin of ``primary``."""
    out = {
        "target_A": LabelSpec("target_A", f"return > {a}", threshold=a),
        "target_B": LabelSpec("target_B", f"return > {b}", threshold=b),
        "target_C": LabelSpec("target_C", "return > train q90", quantile=0.90),
    }
    p = out[primary]
    out[TWO_SIDED_LABEL] = LabelSpec(TWO_SIDED_LABEL, f"|return| > {p.threshold}" if p.threshold is not None
                                     else "|return| > train q90", threshold=p.threshold, quantile=p.quantile,
                                     two_sided=True)
    return out


#: month-end features from each commodity's daily closes (features.price.month_end_block). The
#: labels are monthly-AVERAGE returns, so where the price closed last month relative to last
#: month's average carries part of this month's average (Working 1960; Conlon, Cotter and
#: Eyiah-Donkor 2024). Known at the close of month t-1, so they are lagged features like any other.
MONTH_END_PREFIX = "me_"
MONTH_END_COLS = ("me_gap_last", "me_gap_last5", "me_intramonth_vol")

# Pre-registered model feature sets (written before their out-of-window scores were seen and
# chosen over the full feature list by the training-only criterion; the experiment log is in the
# notebook appendix). GEPU enters at lag 2 because a month's index is published 2-6 weeks after
# it ends; EM-DAT magnitudes and revised USDA world stocks are excluded (not known in real time).
BRENT_FEATURES = (*MONTH_END_COLS, "momentum_1m", "momentum_3m", "rolling_volatility_3m", "price_zscore",
                  "gpr_lag1", "gprt_lag1", "gprc_gulf_lag1", "gpr_spike", "vix_lag1", "gepu_lag2",
                  "inventory_chg_1m", "inventory_seasonal_surprise")
WHEAT_FEATURES = (*MONTH_END_COLS, "momentum_1m", "momentum_3m", "momentum_6m", "rolling_vol_3m", "rolling_vol_6m",
                  "price_zscore", "yoy_return", "return_lag12", "month_sin", "month_cos", "is_harvest_q",
                  "is_planting_q", "gprc_blacksea_lag1", "gprc_blacksea_zscore", "gprc_blacksea_spike",
                  "dis_wheat_count_lag1", "dis_wheat_count_roll3m", "enso_lag1", "enso_lag6", "la_nina_lag1",
                  "fao_cereals_pct1m", "fao_cereals_pct3m")

COMMODITIES: dict[str, CommoditySpec] = {
    "brent": CommoditySpec(
        key="brent", display="Brent Crude Oil", frontend_key="oil", unit="$/bbl", color="#e74c3c",
        price_source="fred_daily", pink_sheet_terms=("Crude oil, Brent",),
        labels=_labels(0.10, 0.075, "target_A"), primary_label="target_A",
        seasonal_lags=False, extra_features=None,
        ro_model="XGBoost", ro_top_k=30,
        arimax_exog=("disaster_severity_lag1", "gpr_lag1"),
        daily_file="fred_brent.csv", feature_whitelist=BRENT_FEATURES,
    ),
    "wheat": CommoditySpec(
        key="wheat", display="Wheat (US SRW)", frontend_key="wheat", unit="$/mt", color="#f39c12",
        price_source="pink_sheet", pink_sheet_terms=("Wheat, US SRW", "Wheat (US", "SRW"),
        labels=_labels(0.05, 0.03, "target_B"), primary_label="target_B",
        seasonal_lags=True, extra_features="wheat_extra",
        ro_model="HistGradBoost", ro_top_k=30,
        arimax_exog=("disaster_severity_lag1", "gepu_lag1"),
        daily_file="futures_wheat_zw_daily.csv", feature_whitelist=WHEAT_FEATURES,
    ),
    "natgas": CommoditySpec(
        key="natgas", display="Natural Gas (Europe)", frontend_key="gas", unit="$/mmbtu", color="#8e44ad",
        price_source="pink_sheet", pink_sheet_terms=("Natural gas, Europe", "Natural Gas (Europe", "Europe, TTF", "TTF"),
        labels=_labels(0.15, 0.10, "target_A"), primary_label="target_A",
        seasonal_lags=False, extra_features="natgas_extra",
        ro_model="HistGradBoost", ro_top_k=30,
        arimax_exog=("gepu_lag1", "gprt_lag1"),
        daily_file="futures_ttf_daily.csv",          # TTF from 2017-10: earlier rows stay NaN
    ),
}
COMMODITY_KEYS = tuple(COMMODITIES)
COLORS = {k: v.color for k, v in COMMODITIES.items()}


# ---------------------------------------------------------------------------
# Raw data files
# ---------------------------------------------------------------------------
ACLED_BASE_FILES = tuple(DATA_RAW / f for f in (
    "acled_2003_2014.csv", "acled_2014_2018.csv", "acled_2018_2022.csv", "acled_2022_2025.csv"))
# Written by ``refresh-data --source acled`` when ACLED credentials are set; only joined
# to the export set once it exists (see ``acled_files``).
ACLED_REFRESH_FILE = DATA_RAW / "acled_2025_2026.csv"


def acled_files() -> tuple[Path, ...]:
    """The ACLED exports to load: the four shipped files plus the refresh file when present."""
    extra = (ACLED_REFRESH_FILE,) if ACLED_REFRESH_FILE.exists() else ()
    return ACLED_BASE_FILES + extra


ACLED_FILES = acled_files()
# ACLED's public HDX country-month aggregates: only extend the displayed GTI past ACLED_FILES, never a model input.
ACLED_HDX_FILE = DATA_RAW / "acled_hdx_pv.xlsx"
ACLED_HDX_PACKAGE = "political-violence-events-and-fatalities"
GTI_ESTIMATE_WINDOW = 12      # months of event-level/HDX overlap behind each country's scaling ratio
EMDAT_FILE = DATA_RAW / "emdat.xlsx"
FRED_BRENT_FILE = DATA_RAW / "fred_brent.csv"
# Daily front-month futures closes (Yahoo Finance chart API, `refresh-data --source fut_wheat,fut_ttf`)
FUT_WHEAT_FILE = DATA_RAW / "futures_wheat_zw_daily.csv"     # CBOT SRW wheat ZW=F, from 2000-07
FUT_TTF_FILE = DATA_RAW / "futures_ttf_daily.csv"            # Dutch TTF gas TTF=F, from 2017-10
FRED_HENRY_HUB_FILE = DATA_RAW / "fred_gas.csv"
PINK_SHEET_FILE = DATA_RAW / "pink_sheet.xlsx"
GPR_FILE = DATA_RAW / "data_gpr_export.xls"
GEPU_FILE = DATA_RAW / "Global_Policy_Uncertainty_Data.xlsx"
INVENTORIES_FILE = DATA_RAW / "us_crude_oil_inventories.xls"
ENSO_FILE = DATA_RAW / "nina34data.csv"
FAO_FILE = DATA_RAW / "ffpi-data-2026-07.xlsx"
RIG_FILE = DATA_RAW / "rig_count.xlsx"
VIX_FILE = DATA_RAW / "CBOE_volatility_index.csv"
GIE_CACHE_FILE = DATA_RAW / "eu_gas_storage_cache.csv"
USDA_WHEAT_FILE = DATA_RAW / "wheat_data.xlsx"

# ACLED API, used only by `refresh-data`
ACLED_TOKEN_URL = "https://acleddata.com/oauth/token"
ACLED_READ_URL = "https://acleddata.com/api/acled/read"
ACLED_API_FIELDS = "event_date,country,fatalities,event_type"
ACLED_PAGE_LIMIT = 5000
ACLED_MAX_PAGES = 400

# ACLED countries covered continuously since 2003 (verified from the raw files), all in Africa:
# the Africa long-run GTI, the secondary series that keeps pre-2018 history.
ACLED_STABLE_COUNTRIES: tuple[str, ...] = (
    "Algeria", "Angola", "Benin", "Botswana", "Burkina Faso", "Burundi", "Cameroon",
    "Central African Republic", "Chad", "Democratic Republic of Congo", "Djibouti", "Egypt",
    "Equatorial Guinea", "Eritrea", "Ethiopia", "Gabon", "Gambia", "Ghana", "Guinea",
    "Guinea-Bissau", "Ivory Coast", "Kenya", "Liberia", "Libya", "Madagascar", "Malawi", "Mali",
    "Mauritania", "Morocco", "Mozambique", "Namibia", "Niger", "Nigeria", "Rwanda", "Senegal",
    "Sierra Leone", "Somalia", "South Africa", "Sudan", "Tanzania", "Togo", "Tunisia", "Uganda",
    "Zambia", "Zimbabwe", "eSwatini",
)

# ACLED's global country set (by ACLED region): events in every year of GTI_GLOBAL_YEARS and a first
# event by GTI_GLOBAL_START (``data.acled.stable_countries``); late starters such as the US are left out.
ACLED_GLOBAL_REGIONS: dict[str, tuple[str, ...]] = {
    "Caribbean": (
        "Antigua and Barbuda", "Bahamas", "Caribbean Netherlands", "Cuba", "Dominica",
        "Dominican Republic", "Guadeloupe", "Haiti", "Jamaica", "Martinique", "Puerto Rico",
        "Trinidad and Tobago",
    ),
    "Caucasus and Central Asia": (
        "Afghanistan", "Armenia", "Azerbaijan", "Georgia", "Kazakhstan", "Kyrgyzstan", "Tajikistan",
        "Uzbekistan",
    ),
    "Central America": (
        "Belize", "Costa Rica", "El Salvador", "Guatemala", "Honduras", "Nicaragua", "Panama",
    ),
    "East Asia": (
        "China", "Japan", "Mongolia", "North Korea", "South Korea", "Taiwan",
    ),
    "Eastern Africa": (
        "Burundi", "Djibouti", "Eritrea", "Ethiopia", "Kenya", "Madagascar", "Malawi", "Mozambique",
        "Rwanda", "Somalia", "South Sudan", "Tanzania", "Uganda",
    ),
    "Europe": (
        "Albania", "Belarus", "Bosnia and Herzegovina", "Bulgaria", "Croatia", "Cyprus", "Greece",
        "Kosovo", "Moldova", "Montenegro", "North Macedonia", "Romania", "Russia", "Serbia", "Ukraine",
    ),
    "Middle Africa": (
        "Angola", "Cameroon", "Central African Republic", "Chad", "Democratic Republic of Congo",
        "Equatorial Guinea", "Gabon", "Republic of Congo",
    ),
    "Middle East": (
        "Bahrain", "Iran", "Iraq", "Israel", "Jordan", "Kuwait", "Lebanon", "Oman", "Palestine",
        "Saudi Arabia", "Syria", "Turkey", "United Arab Emirates", "Yemen",
    ),
    "North America": (
        "Mexico",
    ),
    "Northern Africa": (
        "Algeria", "Egypt", "Libya", "Morocco", "Sudan", "Tunisia",
    ),
    "South America": (
        "Argentina", "Bolivia", "Brazil", "Chile", "Colombia", "Ecuador", "Guyana", "Paraguay", "Peru",
        "Suriname", "Uruguay", "Venezuela",
    ),
    "South Asia": (
        "Bangladesh", "India", "Nepal", "Pakistan", "Sri Lanka",
    ),
    "Southeast Asia": (
        "Cambodia", "Indonesia", "Laos", "Malaysia", "Myanmar", "Philippines", "Thailand", "Vietnam",
    ),
    "Southern Africa": (
        "Botswana", "Lesotho", "Namibia", "South Africa", "Zambia", "Zimbabwe", "eSwatini",
    ),
    "Western Africa": (
        "Benin", "Burkina Faso", "Gambia", "Ghana", "Guinea", "Guinea-Bissau", "Ivory Coast", "Liberia",
        "Mali", "Mauritania", "Niger", "Nigeria", "Senegal", "Sierra Leone", "Togo",
    ),
}
ACLED_GLOBAL_COUNTRIES: tuple[str, ...] = tuple(c for cs in ACLED_GLOBAL_REGIONS.values() for c in cs)


# ---------------------------------------------------------------------------
# Extended features: country-level GPR and commodity disaster exposure
# ---------------------------------------------------------------------------
# Caldara and Iacoviello publish one column per country (``GPRC_<ISO3>``) in
# data_gpr_export.xls. The wanted sets below are intersected with the columns the
# export actually carries; ``GPRC_FALLBACK`` supplies a stand-in when a wanted
# country is absent (the export has no Iran column, so Israel stands in for it).
GPRC_OIL_COUNTRIES = ("SAU", "RUS", "IRN")
GPRC_WHEAT_COUNTRIES = ("RUS", "UKR")
GPRC_GAS_COUNTRIES = ("RUS", "UKR", "NOR")
GPRC_FALLBACK = {"IRN": "ISR"}
# Group means (built over whichever members the export carries).
GPRC_GROUP_SETS: dict[str, tuple[str, ...]] = {
    "gulf": ("SAU", "IRN", "IRQ", "KWT", "ARE", "QAT", "EGY", "ISR", "VEN", "NGA", "LBY", "DZA"),
    "blacksea": ("RUS", "UKR"),
}

# EM-DAT disaster exposure per commodity: ISO3 producers/consumers and the disaster
# types that plausibly disrupt them. Counts stay raw (no full-sample min-max);
# the features are lags, rolling sums and rolling z-scores.
DISASTER_EXPOSURE_GROUPS: dict[str, dict] = {
    "wheat_exporters": {
        "iso": ("USA", "CAN", "AUS", "RUS", "UKR", "FRA", "DEU", "ARG", "KAZ", "IND"),
        "types": ("Drought", "Flood", "Extreme temperature", "Storm"),
    },
    "oil_gulf": {
        "iso": ("USA", "MEX", "SAU", "IRQ", "IRN", "KWT", "ARE", "NGA", "VEN", "LBY"),
        "types": ("Storm", "Flood", "Earthquake"),
    },
    "gas_europe": {
        "iso": ("DEU", "FRA", "ITA", "ESP", "NLD", "BEL", "POL", "AUT", "CZE", "SWE", "DNK",
                "NOR", "RUS", "UKR"),
        "types": ("Extreme temperature", "Storm", "Flood"),
    },
}
# Group name -> feature column prefix.
DISASTER_GROUP_PREFIX = {"wheat_exporters": "dis_wheat_", "oil_gulf": "dis_oil_", "gas_europe": "dis_gas_"}


@dataclass
class RunConfig:
    """Knobs that change how a run behaves (not what the project is)."""
    fast: bool = False                    # fewer HPO trials, smaller ARIMA grid, fewer bootstraps
    from_cache: bool = True               # reuse data/processed artefacts when upstream is unchanged
    refresh_gie: bool = False
    n_trials: int = 60
    n_boot: int = 2000
    commodities: tuple[str, ...] = COMMODITY_KEYS
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.fast:
            self.n_trials = min(self.n_trials, 10)
            self.n_boot = min(self.n_boot, 200)
