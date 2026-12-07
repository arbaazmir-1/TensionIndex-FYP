"""One shock model trained on all three commodities at once.

Each commodity gives roughly 280 months and a handful of shocks, which is very little to learn
from. Stacking the three frames on a shared feature namespace triples the rows and lets the
model learn what a shock looks like in general, with commodity one-hot columns left in so it can
still specialise. The evaluation is the same expanding window as the per-commodity models, the
alert-budget threshold is set per window AND per commodity (a Brent alert budget is not a NatGas
one), and the pooled result is reported both overall and sliced back to each commodity.

The Brent frame uses the older own-price column names, so those columns are renamed into the
wheat / NatGas namespace before the intersection is taken.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..labels import label_columns, label_series
from ..splits import Window
from .metrics import safe_pr_auc, safe_roc_auc
from .models import build_hgb_rolling
from .preprocess import fit_scaler_clip
from .rolling_origin import RollingOriginResult
from .selection import rf_topk
from .thresholds import threshold_causal_quantile

#: Brent own-price columns renamed to the wheat / NatGas spelling. ``momentum_1m/3m/6m``,
#: ``price_lag1/2/3/6`` and ``price_zscore`` already agree across the three frames.
BRENT_PRICE_ALIASES = {
    "rolling_volatility_3m": "rolling_vol_3m",
    "rolling_volatility_6m": "rolling_vol_6m",
    "price_roll3m_mean": "price_roll3m",
    "price_roll6m_mean": "price_roll6m",
    "price_roll12m_mean": "price_roll12m",
}
ONEHOT_PREFIX = "commodity_"


def map_columns(cols, aliases: dict[str, str] | None = None) -> list[str]:
    """Rename ``cols`` into the common namespace, keeping order and dropping duplicates."""
    aliases = BRENT_PRICE_ALIASES if aliases is None else aliases
    out, seen = [], set()
    for c in cols:
        m = aliases.get(c, c)
        if m not in seen:
            out.append(m)
            seen.add(m)
    return out


def common_feature_namespace(feat_cols: dict[str, list[str]], specs=None,
                             aliases: dict[str, str] | None = None) -> list[str]:
    """Columns present in every commodity after the alias mapping, in the first frame's order."""
    specs = specs or config.COMMODITIES
    mapped = {}
    for key, cols in feat_cols.items():
        drop = set(label_columns(specs[key])) if key in specs else set()
        mapped[key] = map_columns([c for c in cols if c not in drop], aliases)
    keys = list(mapped)
    shared = set(mapped[keys[0]]).intersection(*(set(mapped[k]) for k in keys[1:]))
    return [c for c in mapped[keys[0]] if c in shared]


def build_pooled_frame(frames: dict[str, pd.DataFrame], feat_cols: dict[str, list[str]], specs=None,
                       aliases: dict[str, str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Stack the commodity frames on the common namespace.

    Returns (frame with month / commodity / label / price / features, pooled feature list). The
    label is each commodity's own primary label, so one row says "was this month a shock for
    this commodity", and the one-hot columns tell the model which commodity it is looking at.
    """
    specs = specs or config.COMMODITIES
    aliases = BRENT_PRICE_ALIASES if aliases is None else aliases
    shared = common_feature_namespace(feat_cols, specs, aliases)
    keys = list(frames)
    parts = []
    for key in keys:
        spec = specs[key]
        f = frames[key]
        rename = {c: aliases[c] for c in f.columns if c in aliases and aliases[c] not in f.columns}
        g = f.rename(columns=rename)
        meta = pd.DataFrame({"month": pd.DatetimeIndex(g["month"].values), "commodity": key,
                             "label": label_series(g, spec, spec.primary_label),
                             "price": g["price"].values.astype(float)})
        feats = pd.DataFrame({c: pd.to_numeric(g[c], errors="coerce").astype(float).values for c in shared})
        onehot = pd.DataFrame({f"{ONEHOT_PREFIX}{k2}": np.full(len(g), float(key == k2)) for k2 in keys})
        parts.append(pd.concat([meta, feats, onehot], axis=1))
    out = pd.concat(parts, ignore_index=True).sort_values(["month", "commodity"]).reset_index(drop=True)
    out[shared] = out[shared].replace([np.inf, -np.inf], 0.0)
    fill = [c for c in shared if not c.startswith(config.MONTH_END_PREFIX)]     # month-end gaps stay NaN
    out[fill] = out[fill].fillna(0.0)
    return out, shared + [f"{ONEHOT_PREFIX}{k}" for k in keys]


def _slice_result(res_key: str, label_name: str, model_name: str, windows: pd.DataFrame, mask: np.ndarray,
                  probs, labels, months, wid, thrs, brs, rule: str) -> RollingOriginResult:
    return RollingOriginResult(res_key, label_name, model_name, windows, probs[mask], labels[mask],
                               pd.DatetimeIndex(np.asarray(months)[mask]), wid[mask], thrs[mask], {}, rule,
                               brs[mask])


def run_pooled(frames: dict[str, pd.DataFrame], feat_cols: dict[str, list[str]], windows: list[Window],
               params: dict, *, specs=None, model_name: str = "HistGradBoost", top_k: int = 30,
               params_source: str = "", n_boot: int = 1000, seed: int = config.RANDOM_STATE,
               verbose: bool = True) -> dict:
    """Expanding-window pooled model with per-window, per-commodity causal thresholds.

    Each window trains on every commodity's rows up to its train end and scores every
    commodity's rows in the test year. The threshold for a commodity in a window is the
    (1 - training base rate) quantile of THAT commodity's scores from the earlier windows (its
    training-row scores for the first window), so neither a test label nor a score of the window
    being scored sets it.
    """
    specs = specs or config.COMMODITIES
    frame, cols = build_pooled_frame(frames, feat_cols, specs)
    month, who = frame["month"], frame["commodity"].values
    X_all = frame[cols].values
    y_all = frame["label"].values.astype(int)
    probs, labs, months, wid, thrs, brs, keys, rows = [], [], [], [], [], [], [], []
    rule = "causal_oow_quantile_per_commodity"
    seen = {k: [] for k in frames}
    for w in windows:
        tr, te = w.masks(month)
        if te.sum() == 0 or len(np.unique(y_all[tr])) < 2:
            continue
        sc = fit_scaler_clip(X_all[tr])
        Xtr, Xte = sc.transform(X_all[tr]), sc.transform(X_all[te])
        fi = rf_topk(Xtr, y_all[tr], k=min(top_k, len(cols)), seed=seed)
        model = build_hgb_rolling(params, class_weight="balanced")
        model.fit(Xtr[:, fi], y_all[tr])
        p_te = model.predict_proba(Xte[:, fi])[:, 1]
        who_te, who_tr = who[te], who[tr]
        thr_te = np.full(len(p_te), 0.5)
        br_te = np.full(len(p_te), float(y_all[tr].mean()))
        for key in frames:
            m_te, m_tr = who_te == key, who_tr == key
            if not m_te.any() or not m_tr.any():
                continue
            br = float(y_all[tr][m_tr].mean())
            hist = np.concatenate(seen[key]) if seen[key] else model.predict_proba(Xtr[m_tr][:, fi])[:, 1]
            thr_te[m_te] = threshold_causal_quantile(hist, br)
            br_te[m_te] = br
            seen[key].append(p_te[m_te])
        probs.append(p_te); labs.append(y_all[te]); months.append(month.values[te])
        wid.append(np.full(len(p_te), w.idx)); thrs.append(thr_te); brs.append(br_te); keys.append(who_te)
        rows.append({"window": w.idx, "tag": w.tag, "train_end": str(w.train_end.date()),
                     "test": f"{w.test_start.date()} -> {w.test_end.date()}", "n_train": int(tr.sum()),
                     "train_pos": int(y_all[tr].sum()), "n_test": int(te.sum()), "n_pos": int(y_all[te].sum()),
                     "roc": safe_roc_auc(y_all[te], p_te), "pr": safe_pr_auc(y_all[te], p_te)})
    if not probs:
        raise RuntimeError("pooled model: no evaluable rolling windows")
    probs, labs = np.concatenate(probs), np.concatenate(labs)
    months = np.concatenate(months); wid = np.concatenate(wid)
    thrs, brs, keys = np.concatenate(thrs), np.concatenate(brs), np.concatenate(keys)
    wdf = pd.DataFrame(rows)
    pooled = RollingOriginResult("pooled", "primary_label", model_name, wdf, probs, labs,
                                 pd.DatetimeIndex(months), wid, thrs, {}, rule, brs)
    per_commodity = {}
    for key in frames:
        m = keys == key
        if not m.any():
            continue
        sub = _slice_result(key, specs[key].primary_label, model_name, wdf, m, probs, labs, months, wid, thrs, brs, rule)
        per_commodity[key] = sub.pooled_summary(n_boot=n_boot)
    out = {"model": model_name, "params": dict(params), "params_source": params_source,
           "n_features": len(cols), "n_features_shared": len(cols) - len(frames),
           "features": list(cols), "commodities": list(frames),
           "n_windows": int(len(wdf)), "oow_months": int(len(labs)), "oow_positives": int(labs.sum()),
           "threshold_rule": rule, "metrics": pooled.pooled_summary(n_boot=n_boot),
           "per_commodity": per_commodity, "windows": wdf.to_dict("records")}
    if verbose:
        m = out["metrics"]
        print(f"  pooled {model_name}: {out['n_windows']} windows, {out['oow_months']} OOW rows, "
              f"{out['oow_positives']} pos, {len(cols)} features, ROC={m['test_roc']:.4f} PR={m['test_pr']:.4f} "
              f"BSS={m['test_brier_skill']:.3f}")
        for key, s in per_commodity.items():
            print(f"    {key:7s} {s['oow_months']:>4} months {s['oow_positives']:>3} pos "
                  f"ROC={s['test_roc']:.4f} PR={s['test_pr']:.4f} P@k={s['test_precision_at_k']:.3f}")
    return out
