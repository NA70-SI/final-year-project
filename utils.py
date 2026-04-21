"""
utils.py
--------
Shared text normalisation, fuzzy matching, and date helpers.
Used by every other module — import from here rather than duplicating.
"""

import re
import numpy as np
import pandas as pd
from difflib import get_close_matches
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ── Text helpers ──────────────────────────────────────────

def normalize_text(x):
    if x is None:
        return None
    return str(x).strip().lower()

def canon(x):
    if x is None:
        return ""
    return re.sub(r"[^a-z0-9]+", "", normalize_text(x))

def fuzzy_match(value, candidates, cutoff=0.75):
    if value is None:
        return None
    v_raw = normalize_text(value)
    c_list = list(candidates)
    c_norm = [normalize_text(c) for c in c_list]

    m = get_close_matches(v_raw, c_norm, n=1, cutoff=cutoff)
    if m:
        return m[0]

    def _canon(s):
        return re.sub(r"[^a-z0-9]+", "", normalize_text(s))

    v_can = _canon(v_raw)
    c_can = [_canon(c) for c in c_list]
    m2 = get_close_matches(v_can, c_can, n=1, cutoff=max(0.55, cutoff - 0.15))
    if m2:
        return c_norm[c_can.index(m2[0])]

    v_tokens = set(v_raw.split())
    best, best_score = None, 0.0
    for cand in c_norm:
        cand_tokens = set(cand.split())
        overlap = len(v_tokens & cand_tokens) / max(1, len(v_tokens))
        if overlap > best_score:
            best_score, best = overlap, cand
    if best is not None and best_score >= 0.6:
        return best
    return None

def fuzzy_match_canon(value, candidates, cutoff=0.65):
    if value is None:
        return None
    v = canon(value)
    cand_canon = [canon(c) for c in candidates]
    matches = get_close_matches(v, cand_canon, n=1, cutoff=cutoff)
    if not matches:
        return None
    return candidates[cand_canon.index(matches[0])]


# ── Date helpers ──────────────────────────────────────────

def fmt_q(date):
    """Format a date as '2025 Q3'."""
    q = pd.Period(date, freq="Q")
    return f"{q.year} Q{q.quarter}"

def future_index(last_date, steps):
    """Return a DatetimeIndex for the next `steps` quarters after last_date."""
    start_next = (pd.Period(last_date, freq="Q") + 1).start_time
    return pd.date_range(start=start_next, periods=steps, freq="QS")


# ── Metrics helpers ───────────────────────────────────────

def calc_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.any() else np.nan
    return mae, rmse, mape

def backtest_result(title, y_true, y_pred):
    mae, rmse, mape = calc_metrics(y_true, y_pred)
    print(f"\n=== {title} ===  MAE={mae:.1f} | RMSE={rmse:.1f} | MAPE={mape:.1f}%")
    return {
        "title": title, "mae": mae, "rmse": rmse, "mape": mape,
        "pred": pd.Series(np.array(y_pred), index=y_true.index)
    }