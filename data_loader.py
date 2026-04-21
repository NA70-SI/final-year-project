"""
data_loader.py
--------------
Loads and preprocesses both datasets:
  - UK vehicle registration sales data  → reshape_to_timeseries()
  - US consumer review data             → load_and_process_reviews()
                                          build_quarterly_review_features_auto()
                                          build_combined_sales_reviews()
"""

import os
import numpy as np
import pandas as pd
from textblob import TextBlob
from utils import normalize_text, fuzzy_match, fuzzy_match_canon, fmt_q


# =========================================================
# SALES DATA
# =========================================================

def reshape_to_timeseries(
    df,
    body_type=None,
    make=None,
    gen_model=None,
    model=None,
    fuel=None,
    fuzzy_cutoff=0.75,
    suggest_top_n=5,
    from_year=2015,
    to_year=None
):
    """
    Filters the raw sales CSV and returns a quarterly time series.

    All filters are optional except body_type.
    - make=None     → all makes combined
    - gen_model=None → all models under chosen make
    - fuel=None     → all fuel types combined

    Returns: pd.Series with DatetimeIndex (quarterly frequency)
    """
    ts_df = df.copy()
    for col in ["BodyType", "Make", "GenModel", "Model", "Fuel"]:
        ts_df[col] = ts_df[col].astype(str).str.strip().str.lower()

    def suggest(col):
        return ts_df[col].value_counts().head(suggest_top_n).index.str.upper().tolist()

    def apply_filter(col, value, cutoff=None):
        nonlocal ts_df
        if value is None:
            return
        c = cutoff or fuzzy_cutoff
        match = fuzzy_match(value, ts_df[col].unique(), c)
        if match is None:
            raise ValueError(f"No close match for {col}='{value}'. Top options: {suggest(col)}")
        ts_df = ts_df[ts_df[col] == match]

    apply_filter("BodyType",  body_type, cutoff=0.80)
    apply_filter("Make",      make)
    apply_filter("GenModel",  gen_model, cutoff=0.60)
    apply_filter("Model",     model)
    apply_filter("Fuel",      fuel)

    if ts_df.empty:
        raise ValueError("No data after applying filters.")

    parts = []
    if body_type: parts.append(body_type.title())
    if make:      parts.append(make.upper())
    if gen_model: parts.append(gen_model.upper())
    if fuel:      parts.append(fuel.title())
    print(f"[Filter] Selection: {' | '.join(parts) if parts else 'All Vehicles'}")

    quarter_cols = []
    for c in ts_df.columns:
        if "Q" in c and c.split(" ")[0].isdigit():
            yr = int(c.split(" ")[0])
            if yr >= from_year and (to_year is None or yr <= to_year):
                quarter_cols.append(c)

    if not quarter_cols:
        raise ValueError(f"No data columns found between {from_year} and {to_year or 'latest'}.")

    long_df = ts_df.melt(
        id_vars=["BodyType", "Make", "GenModel", "Model", "Fuel"],
        value_vars=quarter_cols,
        var_name="Quarter",
        value_name="Registrations"
    )

    def parse_quarter(q):
        year, qtr = q.split(" ")
        return pd.Period(year=int(year), quarter=int(qtr[1]), freq="Q").start_time

    long_df["Quarter"] = long_df["Quarter"].apply(parse_quarter)
    ts_series = long_df.groupby("Quarter")["Registrations"].sum().sort_index()
    if ts_series.empty:
        raise ValueError("Time series is empty after filtering.")

    return ts_series.asfreq("QS")


def compute_past_statistics(ts_sales):
    """Summary statistics for the Past Statistics UI mode."""
    df = ts_sales.reset_index()
    df.columns = ["Quarter", "Registrations"]
    df["Quarter_str"] = df["Quarter"].apply(fmt_q)
    summary = {
        "total":      int(ts_sales.sum()),
        "mean":       round(float(ts_sales.mean()), 1),
        "median":     round(float(ts_sales.median()), 1),
        "max":        int(ts_sales.max()),
        "max_qtr":    fmt_q(ts_sales.idxmax()),
        "min":        int(ts_sales.min()),
        "min_qtr":    fmt_q(ts_sales.idxmin()),
        "trend":      "Increasing" if ts_sales.iloc[-1] > ts_sales.iloc[0] else "Decreasing",
        "n_quarters": len(ts_sales)
    }
    return summary, df


# =========================================================
# REVIEW DATA
# =========================================================

def _textblob_sentiment(text):
    try:
        return TextBlob(str(text)).sentiment.polarity
    except Exception:
        return 0.0

def _recency_weight(review_year, current_year=2025):
    """More recent reviews get higher weight: 1 / (years_ago + 1)."""
    return 1.0 / (max(current_year - review_year, 0) + 1)

def _rating_confidence_weight(rating):
    """Extreme ratings (1 or 5) are stronger signals than neutral (3)."""
    try:
        return abs(float(rating) - 3.0) / 2.0
    except Exception:
        return 0.5


def load_and_process_reviews(path="Review.csv", cache_path="reviews_quarterly_cache.csv"):
    """
    Processes the review CSV and returns quarterly aggregated sentiment features.

    Uses TextBlob instead of VADER (better for long-form automotive reviews),
    recency weighting (recent reviews matter more), and rating confidence
    weighting (extreme ratings carry more signal).

    Results are cached to avoid reprocessing on every run.
    Delete the cache file if switching from an older version.
    """
    if os.path.exists(cache_path):
        agg = pd.read_csv(cache_path)
        agg["Quarter"] = pd.to_datetime(agg["Quarter"])
        agg["Company"] = agg["Company"].astype(str).str.strip().str.lower()
        agg["Model"]   = agg["Model"].astype(str).str.strip().str.lower()
        return agg

    print("[Reviews] Processing reviews with TextBlob (first run — may take a moment)...")
    df = pd.read_csv(path)

    for col in ["Company", "Model"]:
        df[col] = df[col].astype(str).str.strip().str.lower()

    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), errors="coerce")
    df = df.dropna(subset=["Date"])
    df["review_year"] = df["Date"].dt.year

    df["sentiment"]   = df["Review"].fillna("").apply(_textblob_sentiment)
    df["recency_w"]   = df["review_year"].apply(_recency_weight)
    df["confidence_w"]= df["Rating"].apply(_rating_confidence_weight)
    df["combined_w"]  = df["recency_w"] * (1.0 + df["confidence_w"])
    df["weighted_sentiment"] = df["sentiment"] * df["combined_w"]
    df["Quarter"] = df["Date"].dt.to_period("Q").dt.start_time

    def weighted_avg_sentiment(group):
        total_w = group["combined_w"].sum()
        return (group["weighted_sentiment"].sum() / total_w) if total_w > 0 else 0.0

    agg_list = []
    for (company, model, quarter), group in df.groupby(["Company", "Model", "Quarter"]):
        agg_list.append({
            "Company":       company,
            "Model":         model,
            "Quarter":       quarter,
            "avg_sentiment": weighted_avg_sentiment(group),
            "raw_sentiment": group["sentiment"].mean(),
            "review_count":  len(group),
            "avg_rating":    group["Rating"].mean(),
            "sentiment_std": group["sentiment"].std(),
            "pct_positive":  (group["sentiment"] > 0.1).mean(),
            "pct_negative":  (group["sentiment"] < -0.1).mean(),
        })

    agg = pd.DataFrame(agg_list)
    agg.to_csv(cache_path, index=False)
    print(f"[Reviews] Processed {len(df)} reviews → {len(agg)} quarterly rows. Cache saved.")
    return agg


def build_quarterly_review_features_auto(reviews_agg, make, gen_model_text=None):
    """
    Matches the selected make/model against the review dataset using fuzzy matching.

    If gen_model_text is None → company-level match only (all models aggregated).
    If gen_model_text is provided → attempts model-level match, falls back to company.

    Returns: (feature DataFrame, match level string)
    """
    mk_candidates = reviews_agg["Company"].unique().tolist()
    company = fuzzy_match_canon(make, mk_candidates, cutoff=0.65)

    empty_df = pd.DataFrame(columns=[
        "avg_sentiment", "raw_sentiment", "review_count",
        "avg_rating", "sentiment_std", "pct_positive", "pct_negative"
    ]).astype(float)

    if company is None:
        print(f"[Review] No company match for '{make}'. Using zero sentiment.")
        return empty_df, "none"

    df = reviews_agg.copy()

    if gen_model_text is None:
        print(f"[Review] Company-level match for '{company}' (no model filter).")
        df = df[df["Company"] == company]
        level = "company"
    else:
        models = reviews_agg.loc[reviews_agg["Company"] == company, "Model"].unique().tolist()
        best_model = fuzzy_match(gen_model_text, models, cutoff=0.55)
        if best_model is None:
            simplified = normalize_text(gen_model_text).replace(normalize_text(make), "").strip()
            best_model = fuzzy_match(simplified, models, cutoff=0.55)

        if best_model is not None:
            print(f"[Review] Matched company='{company}', model='{best_model}'.")
            df = df[(df["Company"] == company) & (df["Model"] == best_model)]
            level = "model"
        else:
            print(f"[Review] No model match. Using company-level reviews for '{company}'.")
            df = df[df["Company"] == company]
            level = "company"

    if df.empty:
        return empty_df, "none"

    review_cols = [
        c for c in ["avg_sentiment", "raw_sentiment", "review_count",
                    "avg_rating", "sentiment_std", "pct_positive", "pct_negative"]
        if c in df.columns
    ]

    agg_funcs = {k: ("sum" if k == "review_count" else "mean")
                 for k in review_cols if k in df.columns}
    df_agg = df.groupby("Quarter")[list(agg_funcs.keys())].agg(agg_funcs)
    feat = df_agg[review_cols].sort_index().asfreq("QS")

    for col in ["avg_sentiment", "raw_sentiment", "pct_positive", "pct_negative"]:
        if col in feat:
            feat[col] = feat[col].interpolate().fillna(0.0)
    if "avg_rating" in feat:
        mean_r = feat["avg_rating"].mean()
        feat["avg_rating"] = feat["avg_rating"].interpolate().fillna(
            mean_r if not np.isnan(mean_r) else 3.0
        )
    if "sentiment_std" in feat:
        feat["sentiment_std"] = feat["sentiment_std"].fillna(0.0)
    if "review_count" in feat:
        feat["review_count"] = feat["review_count"].fillna(0)

    return feat, level


def build_combined_sales_reviews(ts_sales, df_reviews_q):
    """
    Joins the sales time series with the quarterly review features.
    Missing review quarters are filled with neutral defaults (0 sentiment).
    """
    combined = pd.concat(
        [ts_sales.rename("sales"), df_reviews_q], axis=1, sort=False
    ).asfreq("QS")

    defaults = {
        "avg_sentiment": 0.0, "raw_sentiment": 0.0,
        "review_count":  0.0, "sentiment_std":  0.0,
        "pct_positive":  0.0, "pct_negative":   0.0,
    }
    for col, default in defaults.items():
        if col not in combined:
            combined[col] = default
        combined[col] = combined[col].fillna(default)

    if "avg_rating" not in combined:
        combined["avg_rating"] = 3.0
    avg_r = combined["avg_rating"].mean()
    combined["avg_rating"] = combined["avg_rating"].fillna(
        avg_r if not np.isnan(avg_r) else 3.0
    )

    return combined.dropna(subset=["sales"])