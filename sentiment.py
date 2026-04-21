"""
sentiment.py
------------
Standalone sentiment analysis module.
Completely independent of the forecasting pipeline.

Analyses customer review sentiment and presents it as contextual
insight alongside registration data — correlation with sales,
trend over time, positive/negative breakdown, and cross-brand comparison.
"""

import numpy as np
import pandas as pd
from utils import fmt_q
from data_loader import (
    build_quarterly_review_features_auto,
    build_combined_sales_reviews,
    reshape_to_timeseries,
)


def analyse_sentiment_trends(combined, make, gen_model_text):
    """
    Full sentiment analysis for a given make/model.
    Returns a dict of insights for display in the UI or printed report.
    """
    if "avg_sentiment" not in combined.columns:
        return None

    rev = combined[combined["review_count"] > 0].copy()
    if rev.empty:
        return {"error": "No review data found for this make/model."}

    sent  = rev["avg_sentiment"]
    sales = rev["sales"]

    # Overall sentiment score and label
    overall = float(sent.mean())
    if overall > 0.15:
        label, emoji = "Positive",       "😊"
    elif overall > 0.05:
        label, emoji = "Mildly Positive", "🙂"
    elif overall > -0.05:
        label, emoji = "Neutral",         "😐"
    elif overall > -0.15:
        label, emoji = "Mildly Negative", "😕"
    else:
        label, emoji = "Negative",        "😞"

    # Trend: first half vs second half
    mid             = len(sent) // 2
    first_half_avg  = float(sent.iloc[:mid].mean())
    second_half_avg = float(sent.iloc[mid:].mean())
    trend_diff      = second_half_avg - first_half_avg
    trend = "Improving" if trend_diff > 0.05 else ("Declining" if trend_diff < -0.05 else "Stable")

    # Peak and lowest quarters
    peak_quarter = fmt_q(sent.idxmax())
    low_quarter  = fmt_q(sent.idxmin())

    # Positive / negative / neutral breakdown
    pct_pos = float(rev["pct_positive"].mean()) * 100 if "pct_positive" in rev else None
    pct_neg = float(rev["pct_negative"].mean()) * 100 if "pct_negative" in rev else None
    pct_neu = (100 - pct_pos - pct_neg) if (pct_pos is not None and pct_neg is not None) else None

    # Correlation with sales (lag 0 and lag 1)
    corr_lag0 = float(sent.corr(sales))
    corr_lag1 = (
        float(sent.iloc[:-1].reset_index(drop=True).corr(pd.Series(sales.iloc[1:].values)))
        if len(sent) > 4 else None
    )

    if abs(corr_lag0) < 0.2:
        corr_label = "Weak (sentiment has little direct link to sales)"
    elif abs(corr_lag0) < 0.5:
        direction  = "positive" if corr_lag0 > 0 else "negative"
        corr_label = f"Moderate {direction} correlation with sales"
    else:
        direction  = "positive" if corr_lag0 > 0 else "negative"
        corr_label = f"Strong {direction} correlation with sales"

    # Review volume
    total_reviews          = int(rev["review_count"].sum())
    avg_reviews_per_quarter = float(rev["review_count"].mean())
    recent_reviews         = float(rev["review_count"].tail(4).mean())
    volume_trend           = "Increasing" if recent_reviews > avg_reviews_per_quarter else "Declining"

    avg_rating = float(rev["avg_rating"].mean()) if "avg_rating" in rev else None

    return {
        "make":                      make,
        "model":                     gen_model_text,
        "quarters_with_reviews":     len(rev),
        "total_reviews":             total_reviews,
        "overall_sentiment":         round(overall, 3),
        "sentiment_label":           label,
        "sentiment_emoji":           emoji,
        "sentiment_trend":           trend,
        "first_half_avg":            round(first_half_avg, 3),
        "second_half_avg":           round(second_half_avg, 3),
        "peak_quarter":              peak_quarter,
        "peak_score":                round(float(sent.max()), 3),
        "lowest_quarter":            low_quarter,
        "lowest_score":              round(float(sent.min()), 3),
        "pct_positive":              round(pct_pos, 1) if pct_pos is not None else None,
        "pct_negative":              round(pct_neg, 1) if pct_neg is not None else None,
        "pct_neutral":               round(pct_neu, 1) if pct_neu is not None else None,
        "avg_rating":                round(avg_rating, 2) if avg_rating is not None else None,
        "corr_sentiment_sales_lag0": round(corr_lag0, 3),
        "corr_sentiment_sales_lag1": round(corr_lag1, 3) if corr_lag1 is not None else None,
        "correlation_label":         corr_label,
        "avg_reviews_per_quarter":   round(avg_reviews_per_quarter, 1),
        "review_volume_trend":       volume_trend,
        "sentiment_series":          rev[["avg_sentiment"]].copy(),
        "sales_series":              rev[["sales"]].copy(),
    }


def print_sentiment_report(insights):
    """Prints a clean standalone sentiment report for a make/model."""
    if insights is None or "error" in insights:
        print(f"  [Sentiment] {insights.get('error', 'No data') if insights else 'No data'}")
        return

    print("\n" + "=" * 65)
    print(f"  SENTIMENT ANALYSIS REPORT")
    print(f"  {insights['make']} — {insights['model']}")
    print("=" * 65)

    print(f"\n  Overall Sentiment:  {insights['sentiment_emoji']}  "
          f"{insights['sentiment_label']} ({insights['overall_sentiment']:+.3f})")
    print(f"  Sentiment Trend:    {insights['sentiment_trend']} "
          f"({insights['first_half_avg']:+.3f} → {insights['second_half_avg']:+.3f})")

    if insights["avg_rating"]:
        print(f"  Average Rating:     {insights['avg_rating']:.1f} / 5.0")

    if insights["pct_positive"] is not None:
        print(f"\n  Review Breakdown:")
        print(f"    Positive reviews:  {insights['pct_positive']:.1f}%")
        print(f"    Neutral reviews:   {insights['pct_neutral']:.1f}%")
        print(f"    Negative reviews:  {insights['pct_negative']:.1f}%")

    print(f"\n  Best Sentiment:     {insights['peak_quarter']} "
          f"(score: {insights['peak_score']:+.3f})")
    print(f"  Lowest Sentiment:   {insights['lowest_quarter']} "
          f"(score: {insights['lowest_score']:+.3f})")

    print(f"\n  Sales Correlation:  {insights['correlation_label']}")
    print(f"    Same quarter:     r = {insights['corr_sentiment_sales_lag0']:+.3f}")
    if insights["corr_sentiment_sales_lag1"] is not None:
        print(f"    Sentiment leads:  r = {insights['corr_sentiment_sales_lag1']:+.3f} "
              f"(sentiment today → sales next quarter)")

    print(f"\n  Review Coverage:    {insights['quarters_with_reviews']} quarters "
          f"({insights['total_reviews']} total reviews)")
    print(f"  Review Volume:      {insights['avg_reviews_per_quarter']:.1f} reviews/quarter "
          f"— {insights['review_volume_trend']}")

    print("\n" + "=" * 65)
    print("  NOTE: Sentiment shown as independent insight.")
    print("  Forecasting uses the best-performing model on this series.")
    print("  Sentiment provides context, not forecast adjustment.")
    print("=" * 65)


def compare_sentiment_across_makes(df_reviews_agg, makes_list, df_sales_raw,
                                    body_type="Cars", fuel=None, from_year=2015):
    """
    Compares sentiment scores across multiple makes side by side.
    Useful for the Comparison mode in the UI.
    """
    rows = []
    for make in makes_list:
        try:
            ts = reshape_to_timeseries(
                df_sales_raw, body_type=body_type,
                make=make, fuel=fuel, from_year=from_year
            )
            reviews_q, _ = build_quarterly_review_features_auto(df_reviews_agg, make=make)
            comb = build_combined_sales_reviews(ts, reviews_q)
            ins  = analyse_sentiment_trends(comb, make, make)
            if ins and "error" not in ins:
                rows.append({
                    "Make":          make,
                    "Sentiment":     ins["overall_sentiment"],
                    "Label":         ins["sentiment_label"],
                    "Trend":         ins["sentiment_trend"],
                    "Pct_Positive":  ins["pct_positive"],
                    "Pct_Negative":  ins["pct_negative"],
                    "Avg_Rating":    ins["avg_rating"],
                    "Corr_Sales":    ins["corr_sentiment_sales_lag0"],
                    "Total_Reviews": ins["total_reviews"],
                })
        except Exception as e:
            rows.append({"Make": make, "Sentiment": None, "Label": f"Error: {e}"})

    df = pd.DataFrame(rows)
    if df.empty or df["Sentiment"].isna().all():
        print("  [Comparison] No sentiment data found for any of the makes.")
        return df

    df = df.sort_values("Sentiment", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 80)
    print("  SENTIMENT COMPARISON ACROSS MAKES")
    print("=" * 80)
    print(f"  {'Make':<18} {'Score':>7} {'Label':<18} {'Trend':<12} "
          f"{'+ve%':>6} {'-ve%':>6} {'Rating':>7} {'Reviews':>8}")
    print("-" * 80)
    for _, row in df.iterrows():
        pve = f"{row['Pct_Positive']:.0f}%" if row["Pct_Positive"] else "N/A"
        nve = f"{row['Pct_Negative']:.0f}%" if row["Pct_Negative"] else "N/A"
        rat = f"{row['Avg_Rating']:.1f}"    if row["Avg_Rating"]    else "N/A"
        rev = f"{int(row['Total_Reviews'])}" if row["Total_Reviews"] else "N/A"
        scr = f"{row['Sentiment']:+.3f}"    if row["Sentiment"]     else "N/A"
        print(f"  {row['Make']:<18} {scr:>7} {str(row['Label']):<18} "
              f"{str(row['Trend']):<12} {pve:>6} {nve:>6} {rat:>7} {rev:>8}")
    print("=" * 80)
    return df