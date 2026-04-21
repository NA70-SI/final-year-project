"""
pipeline.py
-----------
The main orchestration layer that ties everything together.

Contains:
  - check_review_quality()     — evidence-based quality checker
  - print_review_impact_comparison() — side-by-side MAPE table
  - generate_forecast_table()  — produces the final forecast numbers
  - run_smart_pipeline()       — main entry point, user chooses mode
"""

import numpy as np
import pandas as pd

from utils import backtest_result, future_index, fmt_q

from models_sales import (
    backtest_naive, backtest_seasonal_naive,
    backtest_sarima, backtest_rf, backtest_xgb, backtest_xgb_direct, backtest_lstm,
    forecast_naive, forecast_seasonal_naive,
    forecast_sarima, forecast_xgb, forecast_xgb_direct, forecast_lstm,
)
from models_reviews import (
    backtest_sarimax, backtest_rf_with_reviews,
    backtest_xgb_with_reviews, backtest_xgb_direct_with_reviews, backtest_lstm_with_reviews,
    forecast_sarimax_scenarios, forecast_xgb_direct_with_reviews,
)
from sentiment import analyse_sentiment_trends, print_sentiment_report


# =========================================================
# REVIEW QUALITY CHECKER
# Checks two things before deciding whether to use reviews:
#   1. Coverage — at least 40% of quarters have reviews
#   2. MAPE improvement — did reviews actually help in backtest?
# =========================================================

def check_review_quality(combined, ts_sales, results_base, results_rev):
    """
    Returns a recommendation: "use_reviews" | "warn_reviews" | "skip_reviews"
    based on real backtest evidence, not abstract thresholds.
    """
    reasons, issues = [], []

    total_quarters = len(combined)
    rev_quarters   = int((combined["review_count"] > 0).sum())
    coverage_pct   = rev_quarters / total_quarters if total_quarters > 0 else 0

    if rev_quarters == 0:
        return {
            "recommendation": "skip_reviews",
            "reasons": ["No reviews found for this make/model. Using sales data only."]
        }

    if coverage_pct >= 0.40:
        reasons.append(
            f"✓ Coverage: {coverage_pct*100:.0f}% of quarters have reviews "
            f"({rev_quarters}/{total_quarters})"
        )
    else:
        issues.append(
            f"✗ Low coverage: only {coverage_pct*100:.0f}% of quarters have reviews "
            f"({rev_quarters}/{total_quarters})"
        )

    pairs = [
        ("SARIMA",         "SARIMAX"),
        ("RF",             "RF_reviews"),
        ("XGBoost",        "XGBoost_reviews"),
        ("XGBoost_Direct", "XGBoost_Direct_reviews"),
        ("LSTM",           "LSTM_reviews"),
    ]
    improved, worse = 0, 0
    for base_key, rev_key in pairs:
        if base_key in results_base and rev_key in results_rev:
            diff = results_rev[rev_key]["mape"] - results_base[base_key]["mape"]
            if diff < -0.05:
                improved += 1
            elif diff > 0.05:
                worse += 1

    if improved >= 2:
        reasons.append(f"✓ MAPE improvement: reviews improved {improved}/{len(pairs)} models in backtest")
    elif improved == 1:
        issues.append(f"✗ Minimal improvement: reviews only helped 1/{len(pairs)} models in backtest")
    else:
        issues.append(f"✗ No improvement: reviews made {worse}/{len(pairs)} models worse in backtest")

    recommendation = "use_reviews" if len(issues) == 0 else (
        "warn_reviews" if len(issues) == 1 else "skip_reviews"
    )
    return {
        "recommendation": recommendation,
        "reasons":        reasons + issues,
        "coverage_pct":   round(coverage_pct * 100, 1),
        "improved_count": improved,
    }


def print_review_quality_report(quality):
    rec   = quality["recommendation"]
    badge = {
        "use_reviews":  "✅ GOOD — Reviews will be used to enhance forecasting",
        "warn_reviews": "⚠️  LIMITED — Reviews shown but sales-only model recommended",
        "skip_reviews": "❌ NOT USEFUL — Falling back to sales data only",
    }[rec]

    print("\n" + "=" * 65)
    print(f"  REVIEW DATA CHECK\n  {badge}")
    print("=" * 65)
    for r in quality["reasons"]:
        print(f"  {r}")
    print("=" * 65)


def print_review_impact_comparison(results_base, results_rev):
    pairs = [
        ("SARIMA",         "SARIMAX"),
        ("RF",             "RF_reviews"),
        ("XGBoost",        "XGBoost_reviews"),
        ("XGBoost_Direct", "XGBoost_Direct_reviews"),
        ("LSTM",           "LSTM_reviews"),
    ]
    print("\n" + "=" * 75)
    print("REVIEW IMPACT COMPARISON — Does sentiment improve forecasting?")
    print("=" * 75)
    print(f"{'Model':<25} {'Without Reviews':>14} {'With Reviews':>13} {'Change':>10}")
    print(f"{'':25} {'MAPE (%)':>14} {'MAPE (%)':>13}")
    print("-" * 75)
    for base_key, rev_key in pairs:
        if base_key not in results_base or rev_key not in results_rev:
            continue
        mb   = results_base[base_key]["mape"]
        mr   = results_rev[rev_key]["mape"]
        diff = mr - mb
        tag  = "✓ improved" if diff < 0 else ("✗ worse" if diff > 0.1 else "≈ similar")
        print(f"  {base_key:<23} {mb:>12.2f}%  {mr:>11.2f}%  {diff:>+8.2f}%  {tag}")
    print("=" * 75)
    print("  ✓ improved = reviews helped   ✗ worse = added noise   ≈ similar = minimal effect")
    print("=" * 75)


# =========================================================
# FORECAST TABLE
# Generates the final quarterly prediction table for all models.
# =========================================================

def generate_forecast_table(ts_sales, steps=20, lags=4, window=8, combined=None):
    print("\n=== Generating forecast table ===")

    sarima_mean, ci_lower, ci_upper = forecast_sarima(ts_sales, steps=steps)
    xgb_rec_preds    = forecast_xgb(ts_sales,        steps=steps, lags=lags)
    xgb_direct_preds = forecast_xgb_direct(ts_sales, steps=steps)
    lstm_preds        = forecast_lstm(ts_sales,       steps=steps, window=window)
    naive_preds       = forecast_naive(ts_sales,      steps=steps)
    seas_naive_preds  = forecast_seasonal_naive(ts_sales, steps=steps)

    ensemble = (sarima_mean.values + xgb_direct_preds.values + lstm_preds.values) / 3.0

    table = pd.DataFrame({
        "Quarter":           [fmt_q(d) for d in sarima_mean.index],
        "Naive":             naive_preds.values.round(0).astype(int),
        "Seasonal_Naive":    seas_naive_preds.values.round(0).astype(int),
        "SARIMA":            sarima_mean.values.round(0).astype(int),
        "XGBoost_Recursive": xgb_rec_preds.values.round(0).astype(int),
        "XGBoost_Direct":    xgb_direct_preds.values.round(0).astype(int),
        "LSTM":              lstm_preds.values.round(0).astype(int),
        "Ensemble":          ensemble.round(0).astype(int),
        "SARIMA_CI_Lower":   ci_lower.values.round(0).astype(int),
        "SARIMA_CI_Upper":   ci_upper.values.round(0).astype(int),
    })

    if combined is not None:
        scen_df, _, _        = forecast_sarimax_scenarios(combined, steps=steps)
        xgb_dir_rev_preds    = forecast_xgb_direct_with_reviews(combined, steps=steps)
        table["SARIMAX_neutral"]      = scen_df["neutral"].values.round(0).astype(int)
        table["SARIMAX_high"]         = scen_df["high"].values.round(0).astype(int)
        table["SARIMAX_low"]          = scen_df["low"].values.round(0).astype(int)
        table["XGBoost_Direct_Reviews"] = xgb_dir_rev_preds.values.round(0).astype(int)

    table["Year"] = table["Quarter"].str.split(" ").str[0].astype(int)

    if combined is not None:
        print(f"\n{'Quarter':<10} {'SARIMA':>8} {'SARIMAX_N':>10} {'SARIMAX_H':>10} "
              f"{'SARIMAX_L':>10} {'XGB_Dir':>8} {'XGB_Dir_Rev':>12} {'LSTM':>8} {'Ensemble':>10}")
        print("-" * 105)
        for _, row in table.iterrows():
            print(f"{row['Quarter']:<10} {row['SARIMA']:>8,} {row['SARIMAX_neutral']:>10,} "
                  f"{row['SARIMAX_high']:>10,} {row['SARIMAX_low']:>10,} "
                  f"{row['XGBoost_Direct']:>8,} {row['XGBoost_Direct_Reviews']:>12,} "
                  f"{row['LSTM']:>8,} {row['Ensemble']:>10,}")
    else:
        print(f"\n{'Quarter':<10} {'Naive':>8} {'SeasNaive':>10} {'SARIMA':>8} "
              f"{'XGB_Rec':>8} {'XGB_Dir':>8} {'LSTM':>8} {'Ensemble':>10}")
        print("-" * 90)
        for _, row in table.iterrows():
            print(f"{row['Quarter']:<10} {row['Naive']:>8,} {row['Seasonal_Naive']:>10,} "
                  f"{row['SARIMA']:>8,} {row['XGBoost_Recursive']:>8,} "
                  f"{row['XGBoost_Direct']:>8,} {row['LSTM']:>8,} {row['Ensemble']:>10,}")

    print(f"\n--- Annual Totals (Ensemble) ---")
    for yr, total in table.groupby("Year")["Ensemble"].sum().items():
        print(f"  {yr}: {total:,} registrations (projected)")

    if combined is not None and "SARIMAX_neutral" in table.columns:
        print(f"\n--- Annual Totals (SARIMAX Neutral Sentiment) ---")
        for yr, total in table.groupby("Year")["SARIMAX_neutral"].sum().items():
            print(f"  {yr}: {total:,} registrations (projected)")

    return table


# =========================================================
# SMART PIPELINE
# Main entry point. User sets MODE = "original" or "with_reviews".
# =========================================================

def run_smart_pipeline(ts_sales, combined, make, gen_model_text,
                        mode="original", steps=20, test_periods=8, lags=4, window=8):
    """
    mode = "original"      → sales-only models, no reviews at all
    mode = "with_reviews"  → runs quality check, then decides automatically
                              whether to use reviews as primary or fall back
    """
    print(f"\n  Mode: {'Sales Only' if mode == 'original' else 'Sales + Reviews'}")
    print(f"  Make: {make}  |  Model: {gen_model_text}")

    # ── Sales only ────────────────────────────────────────
    if mode == "original":
        print("\n[Pipeline] Running sales-only models...")
        results_base = {
            "Naive":          backtest_naive(ts_sales, test_periods),
            "Seasonal_Naive": backtest_seasonal_naive(ts_sales, test_periods),
            "SARIMA":         backtest_sarima(ts_sales, test_periods),
            "RF":             backtest_rf(ts_sales, test_periods, lags),
            "XGBoost":        backtest_xgb(ts_sales, test_periods, lags),
            "XGBoost_Direct": backtest_xgb_direct(ts_sales, test_periods),
            "LSTM":           backtest_lstm(ts_sales, test_periods, window),
        }
        ranked = sorted(results_base.items(), key=lambda x: x[1]["mape"])
        print("\n--- Model ranking ---")
        for i, (name, res) in enumerate(ranked, 1):
            print(f"  #{i} {name}: MAPE={res['mape']:.1f}%")
        print(f"  Best model: {ranked[0][0]}")

        return {
            "mode":           "original",
            "results":        results_base,
            "best_model":     ranked[0][0],
            "forecast_table": generate_forecast_table(ts_sales, steps, lags, window, combined=None),
            "quality":        None,
            "insights":       None,
            "review_used":    False,
        }

    # ── Sales + Reviews ───────────────────────────────────
    print("\n[Pipeline] Running backtests (without reviews)...")
    results_base = {
        "Naive":          backtest_naive(ts_sales, test_periods),
        "Seasonal_Naive": backtest_seasonal_naive(ts_sales, test_periods),
        "SARIMA":         backtest_sarima(ts_sales, test_periods),
        "RF":             backtest_rf(ts_sales, test_periods, lags),
        "XGBoost":        backtest_xgb(ts_sales, test_periods, lags),
        "XGBoost_Direct": backtest_xgb_direct(ts_sales, test_periods),
        "LSTM":           backtest_lstm(ts_sales, test_periods, window),
    }

    print("\n[Pipeline] Running backtests (with reviews)...")
    results_rev = {
        "SARIMAX":                backtest_sarimax(combined, test_periods),
        "RF_reviews":             backtest_rf_with_reviews(combined, test_periods, lags),
        "XGBoost_reviews":        backtest_xgb_with_reviews(combined, test_periods, lags),
        "XGBoost_Direct_reviews": backtest_xgb_direct_with_reviews(combined, test_periods),
        "LSTM_reviews":           backtest_lstm_with_reviews(combined, test_periods, window),
    }

    quality = check_review_quality(combined, ts_sales, results_base, results_rev)
    print_review_quality_report(quality)
    print_review_impact_comparison(results_base, results_rev)
    rec = quality["recommendation"]

    all_results = {**results_base, **results_rev}
    ranked = sorted(all_results.items(), key=lambda x: x[1]["mape"])
    print("\n--- Overall model ranking ---")
    for i, (name, res) in enumerate(ranked, 1):
        tag = " ← with reviews" if name in results_rev else ""
        print(f"  #{i} {name}: MAPE={res['mape']:.1f}%  MAE={res['mae']:.1f}  RMSE={res['rmse']:.1f}{tag}")

    insights = analyse_sentiment_trends(combined, make, gen_model_text)

    if rec == "use_reviews":
        print("\n✅ Reviews are GOOD — using review-enhanced models as primary.")
        best_model     = ranked[0][0]
        forecast_table = generate_forecast_table(ts_sales, steps, lags, window, combined)
        review_used    = True
    elif rec == "warn_reviews":
        print("\n⚠️  Reviews are LIMITED — primary recommendation is SARIMA (sales only).")
        best_model     = "SARIMA"
        forecast_table = generate_forecast_table(ts_sales, steps, lags, window, combined)
        review_used    = True
    else:
        print("\n❌ Reviews NOT USEFUL — using sales-only forecasting.")
        best_model     = next((n for n, _ in ranked if n in results_base), "SARIMA")
        forecast_table = generate_forecast_table(ts_sales, steps, lags, window, combined=None)
        review_used    = False

    print_sentiment_report(insights)

    return {
        "mode":           f"with_reviews_{rec}",
        "results":        all_results,
        "best_model":     best_model,
        "forecast_table": forecast_table,
        "quality":        quality,
        "insights":       insights,
        "review_used":    review_used,
    }


# =========================================================
# FAST PIPELINE — for UI demo use
# Skips LSTM and RF (the slow models).
# Only runs SARIMA + XGBoost Direct (+ SARIMAX if reviews).
# Runs in ~15 seconds instead of 2 minutes.
# =========================================================

def run_fast_pipeline(ts_sales, combined, make, gen_model_text,
                      mode="original", steps=20, test_periods=8, lags=4):
    """
    Speed-optimised pipeline for the UI.
    Drops LSTM and RF. Keeps SARIMA, XGBoost Direct, and Ensemble.
    """
    print(f"\n  [Fast Pipeline] Mode: {'Sales Only' if mode == 'original' else 'Sales + Reviews'}")

    # Sales-only backtests (fast models only)
    results_base = {
        "Naive":          backtest_naive(ts_sales, test_periods),
        "Seasonal_Naive": backtest_seasonal_naive(ts_sales, test_periods),
        "SARIMA":         backtest_sarima(ts_sales, test_periods),
        "XGBoost_Direct": backtest_xgb_direct(ts_sales, test_periods),
    }

    if mode == "original":
        ranked = sorted(results_base.items(), key=lambda x: x[1]["mape"])
        print("\n--- Model ranking ---")
        for i, (name, res) in enumerate(ranked, 1):
            print(f"  #{i} {name}: MAPE={res['mape']:.1f}%")

        # Fast forecast table — no LSTM column
        sarima_mean, ci_lower, ci_upper = forecast_sarima(ts_sales, steps=steps)
        xgb_direct = forecast_xgb_direct(ts_sales, steps=steps)
        naive_p    = forecast_naive(ts_sales, steps=steps)
        seas_p     = forecast_seasonal_naive(ts_sales, steps=steps)
        ensemble   = (sarima_mean.values + xgb_direct.values) / 2.0

        table = pd.DataFrame({
            "Quarter":        [fmt_q(d) for d in sarima_mean.index],
            "Naive":          naive_p.values.round(0).astype(int),
            "Seasonal_Naive": seas_p.values.round(0).astype(int),
            "SARIMA":         sarima_mean.values.round(0).astype(int),
            "XGBoost_Direct": xgb_direct.values.round(0).astype(int),
            "Ensemble":       ensemble.round(0).astype(int),
            "SARIMA_CI_Lower": ci_lower.values.round(0).astype(int),
            "SARIMA_CI_Upper": ci_upper.values.round(0).astype(int),
        })
        table["Year"] = table["Quarter"].str.split(" ").str[0].astype(int)

        return {
            "mode":           "original_fast",
            "results":        results_base,
            "best_model":     ranked[0][0],
            "forecast_table": table,
            "quality":        None,
            "insights":       None,
            "review_used":    False,
        }

    # Check if reviews actually exist — review_count is 0 when no reviews matched
    has_reviews = (
        "review_count" in combined.columns
        and int(combined["review_count"].sum()) > 0
        and combined["avg_sentiment"].abs().sum() > 0.001  # not all zeros
    )

    if not has_reviews:
        print("  [Fast Pipeline] No reviews found — falling back to sales-only.")
        ranked = sorted(results_base.items(), key=lambda x: x[1]["mape"])
        sarima_mean, ci_lower, ci_upper = forecast_sarima(ts_sales, steps=steps)
        xgb_direct = forecast_xgb_direct(ts_sales, steps=steps)
        naive_p    = forecast_naive(ts_sales, steps=steps)
        seas_p     = forecast_seasonal_naive(ts_sales, steps=steps)
        ensemble   = (sarima_mean.values + xgb_direct.values) / 2.0
        table = pd.DataFrame({
            "Quarter":        [fmt_q(d) for d in sarima_mean.index],
            "Naive":          naive_p.values.round(0).astype(int),
            "Seasonal_Naive": seas_p.values.round(0).astype(int),
            "SARIMA":         sarima_mean.values.round(0).astype(int),
            "XGBoost_Direct": xgb_direct.values.round(0).astype(int),
            "Ensemble":       ensemble.round(0).astype(int),
            "SARIMA_CI_Lower": ci_lower.values.round(0).astype(int),
            "SARIMA_CI_Upper": ci_upper.values.round(0).astype(int),
        })
        table["Year"] = table["Quarter"].str.split(" ").str[0].astype(int)
        return {
            "mode":           "original_fast_no_reviews",
            "results":        results_base,
            "best_model":     ranked[0][0],
            "forecast_table": table,
            "quality":        None,
            "insights":       None,
            "review_used":    False,
        }

    # With reviews — add SARIMAX + XGBoost with reviews, wrapped safely
    results_rev = {}
    try:
        results_rev["SARIMAX"] = backtest_sarimax(combined, test_periods)
    except Exception as e:
        print(f"  [Fast Pipeline] SARIMAX backtest failed: {e}")
    try:
        results_rev["XGBoost_Direct_reviews"] = backtest_xgb_direct_with_reviews(combined, test_periods)
    except Exception as e:
        print(f"  [Fast Pipeline] XGBoost+reviews backtest failed: {e}")

    quality  = check_review_quality(combined, ts_sales, results_base, results_rev)
    print_review_quality_report(quality)
    rec      = quality["recommendation"]
    insights = analyse_sentiment_trends(combined, make, gen_model_text)

    all_results = {**results_base, **results_rev}
    ranked = sorted(all_results.items(), key=lambda x: x[1]["mape"])

    sarima_mean, ci_lower, ci_upper = forecast_sarima(ts_sales, steps=steps)
    xgb_direct = forecast_xgb_direct(ts_sales, steps=steps)
    naive_p    = forecast_naive(ts_sales, steps=steps)
    seas_p     = forecast_seasonal_naive(ts_sales, steps=steps)
    ensemble   = (sarima_mean.values + xgb_direct.values) / 2.0

    table_dict = {
        "Quarter":        [fmt_q(d) for d in sarima_mean.index],
        "Naive":          naive_p.values.round(0).astype(int),
        "Seasonal_Naive": seas_p.values.round(0).astype(int),
        "SARIMA":         sarima_mean.values.round(0).astype(int),
        "XGBoost_Direct": xgb_direct.values.round(0).astype(int),
        "Ensemble":       ensemble.round(0).astype(int),
        "SARIMA_CI_Lower": ci_lower.values.round(0).astype(int),
        "SARIMA_CI_Upper": ci_upper.values.round(0).astype(int),
    }

    # Only add review columns if they succeeded
    try:
        scen_df, _, _ = forecast_sarimax_scenarios(combined, steps=steps)
        table_dict["SARIMAX_neutral"] = scen_df["neutral"].values.round(0).astype(int)
        table_dict["SARIMAX_high"]    = scen_df["high"].values.round(0).astype(int)
        table_dict["SARIMAX_low"]     = scen_df["low"].values.round(0).astype(int)
    except Exception as e:
        print(f"  [Fast Pipeline] SARIMAX forecast failed: {e}")

    try:
        xgb_dir_rev = forecast_xgb_direct_with_reviews(combined, steps=steps)
        table_dict["XGBoost_Direct_Reviews"] = xgb_dir_rev.values.round(0).astype(int)
    except Exception as e:
        print(f"  [Fast Pipeline] XGBoost+reviews forecast failed: {e}")

    table = pd.DataFrame(table_dict)
    table["Year"] = table["Quarter"].str.split(" ").str[0].astype(int)

    best_model  = ranked[0][0]
    review_used = rec in ("use_reviews", "warn_reviews")

    return {
        "mode":           f"with_reviews_{rec}_fast",
        "results":        all_results,
        "best_model":     best_model,
        "forecast_table": table,
        "quality":        quality,
        "insights":       insights,
        "review_used":    review_used,
    }