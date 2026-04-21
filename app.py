"""
app.py
------
Streamlit UI for the Automobile Sales Forecasting System.

Run with:
    streamlit run app.py

Pages:
  Home          → choose Forecasting / Past Statistics / Comparison
  Forecasting   → filter, choose dataset, run forecast, see charts + table
  Past Stats    → filter, see historical charts + summary statistics
  Comparison    → two side-by-side filters, compare any two selections
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from data_loader import (
    reshape_to_timeseries,
    load_and_process_reviews,
    build_quarterly_review_features_auto,
    build_combined_sales_reviews,
    compute_past_statistics,
)
from pipeline import run_smart_pipeline, generate_forecast_table, run_fast_pipeline
from sentiment import analyse_sentiment_trends
from utils import fmt_q

# ── Page config ───────────────────────────────────────────
st.set_page_config(
    page_title="Auto Sales Forecasting",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Styling ───────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem; font-weight: 800;
        text-align: center; padding: 1.5rem 0 0.5rem 0;
        background: linear-gradient(90deg, #1a1a2e, #16213e, #0f3460);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .subtitle {
        text-align: center; color: #666; font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .mode-card {
        background: white; border-radius: 16px; padding: 2rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 2px solid transparent; text-align: center;
        transition: all 0.3s;
    }
    .section-header {
        font-size: 1.4rem; font-weight: 700;
        color: #1a1a2e; margin: 1.5rem 0 1rem 0;
        border-left: 4px solid #0f3460; padding-left: 0.8rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px; padding: 1.2rem; color: white;
        text-align: center;
    }
    .divider { border-top: 2px solid #f0f0f0; margin: 1.5rem 0; }
    .stButton > button {
        width: 100%; border-radius: 10px; font-weight: 600;
        padding: 0.6rem 1rem; transition: all 0.2s;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA LOADING (cached so it only runs once)
# =========================================================

@st.cache_data(show_spinner="Loading sales data...")
def load_sales_data():
    return pd.read_csv("df_VEH0120_GB.csv")

@st.cache_data(show_spinner="Processing reviews (first run takes a moment)...")
def load_review_data():
    return load_and_process_reviews("Review.csv")

@st.cache_data(show_spinner="Running forecasting models...")
def run_forecast(_ts_sales, _combined, make, model_label, mode, steps, test_periods):
    return run_smart_pipeline(
        _ts_sales, _combined,
        make=make, gen_model_text=model_label,
        mode=mode, steps=steps, test_periods=test_periods
    )


# =========================================================
# FILTER HELPERS
# =========================================================

def get_available_options(df_sales, body_type="cars", make=None, gen_model=None):
    """Returns cascading filter options based on parent selections."""
    df = df_sales.copy()
    for col in ["BodyType", "Make", "GenModel", "Model", "Fuel"]:
        df[col] = df[col].astype(str).str.strip().str.lower()

    df = df[df["BodyType"] == body_type.lower()]

    makes      = sorted(df["Make"].unique().tolist())
    gen_models = []
    fuels      = []

    if make:
        df = df[df["Make"] == make.lower()]
        gen_models = sorted(df["GenModel"].unique().tolist())

    if gen_model:
        df = df[df["GenModel"] == gen_model.lower()]

    fuels = sorted(df["Fuel"].unique().tolist())

    return (
        [m.upper() for m in makes],
        [g.upper() for g in gen_models],
        [f.upper() for f in fuels],
    )

def get_year_range(df_sales):
    """Extract min and max years available in the sales dataset."""
    quarter_cols = [c for c in df_sales.columns if "Q" in c and c.split(" ")[0].isdigit()]
    years = [int(c.split(" ")[0]) for c in quarter_cols]
    return min(years), max(years)

def build_filter_panel(df_sales, prefix="", future_years=False):
    """
    Renders filter widgets. Returns (make, gen_model, fuel, from_year, to_year).
    future_years=True  → Forecasting: only show To Year (future years).
    future_years=False → Past Stats: show From and To within dataset range.
    """
    makes, _, _ = get_available_options(df_sales)
    min_yr, max_yr = get_year_range(df_sales)

    make = st.selectbox(
        "Make *", ["— Select —"] + makes, key=f"{prefix}make"
    )
    make = None if make == "— Select —" else make

    gen_models = []
    if make:
        _, gen_models, _ = get_available_options(df_sales, make=make.lower())

    gen_model = st.selectbox(
        "Model (GenModel)", ["All"] + gen_models, key=f"{prefix}gen_model"
    )
    gen_model = None if gen_model == "All" else gen_model

    fuels = []
    if make:
        _, _, fuels = get_available_options(
            df_sales, make=make.lower(),
            gen_model=gen_model.lower() if gen_model else None
        )

    fuel = st.selectbox(
        "Fuel Type", ["All"] + fuels, key=f"{prefix}fuel"
    )
    fuel = None if fuel == "All" else fuel

    st.markdown("---")

    if future_years:
        # Forecasting: use all history for training, user picks forecast end year
        from_year  = min_yr
        to_options = list(range(max_yr + 1, max_yr + 21))
        to_year    = st.selectbox(
            "Forecast Until *", to_options, index=4, key=f"{prefix}to_year"
        )
        st.caption(f"Using {min_yr}–{max_yr} data | Forecasting up to {to_year}")
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            from_year = st.selectbox(
                "From Year *",
                list(range(min_yr, max_yr + 1)),
                index=max(0, max_yr - min_yr - 10),
                key=f"{prefix}from_year"
            )
        with col_b:
            to_options = list(range(from_year, max_yr + 1))
            to_year = st.selectbox(
                "To Year *", to_options,
                index=len(to_options) - 1,
                key=f"{prefix}to_year"
            )

    return make, gen_model, fuel, from_year, to_year


def dataset_selector(prefix=""):
    """Radio button for choosing between sales only and sales + reviews."""
    return st.radio(
        "Dataset",
        ["Sales Data Only", "Sales + Customer Reviews"],
        horizontal=True,
        key=f"{prefix}dataset_mode"
    )


# =========================================================
# CHART HELPERS
# =========================================================

def plot_forecast(ts_sales, forecast_table, title):
    fig = go.Figure()

    # Historical
    fig.add_trace(go.Scatter(
        x=ts_sales.index, y=ts_sales.values,
        name="Historical", line=dict(color="#1a1a2e", width=2.5),
        mode="lines+markers", marker=dict(size=4)
    ))

    def parse_quarter_str(q):
        year, qtr = q.split(" Q")
        return pd.Period(year=int(year), quarter=int(qtr), freq="Q").start_time

    quarters = pd.to_datetime(forecast_table["Quarter"].apply(parse_quarter_str))

    colours = {
        "SARIMA":         "#0f3460",
        "XGBoost_Direct": "#e94560",
        "LSTM":           "#533483",
        "Ensemble":       "#06a77d",
        "SARIMAX_neutral":"#f5a623",
    }

    for col, colour in colours.items():
        if col in forecast_table.columns:
            label = col.replace("_", " ").replace("neutral", "(neutral)")
            fig.add_trace(go.Scatter(
                x=quarters, y=forecast_table[col],
                name=label, line=dict(color=colour, width=2, dash="dash"),
                mode="lines"
            ))

    # CI band for SARIMA
    if "SARIMA_CI_Lower" in forecast_table.columns:
        fig.add_trace(go.Scatter(
            x=list(quarters) + list(quarters[::-1]),
            y=list(forecast_table["SARIMA_CI_Lower"]) + list(forecast_table["SARIMA_CI_Upper"][::-1]),
            fill="toself", fillcolor="rgba(15,52,96,0.1)",
            line=dict(color="rgba(255,255,255,0)"),
            name="SARIMA 95% CI", showlegend=True
        ))

    fig.add_shape(
        type="line",
        x0=str(ts_sales.index[-1].date()), x1=str(ts_sales.index[-1].date()),
        y0=0, y1=1, yref="paper",
        line=dict(color="grey", dash="dot", width=1.5)
    )
    fig.add_annotation(
        x=str(ts_sales.index[-1].date()), y=1, yref="paper",
        text="Forecast start", showarrow=False,
        font=dict(color="grey", size=11), xanchor="left"
    )

    fig.update_layout(
        title=title, height=500,
        xaxis_title="Quarter", yaxis_title="Registrations",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
        yaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
    )
    return fig


def plot_historical(ts_sales, title):
    df = ts_sales.reset_index()
    df.columns = ["Date", "Registrations"]
    df["Quarter"] = df["Date"].apply(fmt_q)
    df["Year"]    = df["Date"].dt.year
    df["Q"]       = df["Date"].apply(lambda d: pd.Period(d, freq="Q").quarter)

    fig = make_subplots(
        rows=2, cols=1, subplot_titles=("Quarterly Registrations", "Annual Totals"),
        vertical_spacing=0.15
    )

    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Registrations"],
        name="Quarterly", line=dict(color="#0f3460", width=2),
        fill="tozeroy", fillcolor="rgba(15,52,96,0.1)",
        mode="lines"
    ), row=1, col=1)

    annual = df.groupby("Year")["Registrations"].sum().reset_index()
    fig.add_trace(go.Bar(
        x=annual["Year"], y=annual["Registrations"],
        name="Annual Total", marker_color="#e94560",
        text=annual["Registrations"].apply(lambda x: f"{x:,}"),
        textposition="outside"
    ), row=2, col=1)

    fig.update_layout(
        title=title, height=650,
        showlegend=False,
        plot_bgcolor="white", paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


def plot_comparison(ts_left, ts_right, label_left, label_right, title):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=ts_left.index, y=ts_left.values,
        name=label_left, line=dict(color="#0f3460", width=2.5),
        mode="lines+markers", marker=dict(size=4)
    ))
    fig.add_trace(go.Scatter(
        x=ts_right.index, y=ts_right.values,
        name=label_right, line=dict(color="#e94560", width=2.5),
        mode="lines+markers", marker=dict(size=4)
    ))

    fig.update_layout(
        title=title, height=450,
        xaxis_title="Quarter", yaxis_title="Registrations",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
        yaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
    )
    return fig


def plot_sentiment(insights):
    if not insights or "error" in insights:
        return None

    sent_series = insights["sentiment_series"]
    sales_series = insights["sales_series"]

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=("Sentiment Score Over Time", "Sentiment vs Sales"),
        vertical_spacing=0.2
    )

    fig.add_trace(go.Scatter(
        x=sent_series.index, y=sent_series["avg_sentiment"],
        name="Sentiment", line=dict(color="#f5a623", width=2),
        fill="tozeroy", fillcolor="rgba(245,166,35,0.1)"
    ), row=1, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="grey", row=1, col=1)

    fig.add_trace(go.Scatter(
        x=sales_series["sales"], y=sent_series["avg_sentiment"],
        mode="markers", name="Correlation",
        marker=dict(color="#0f3460", size=8, opacity=0.7)
    ), row=2, col=1)

    fig.update_layout(height=500, showlegend=False,
                      plot_bgcolor="white", paper_bgcolor="white")
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


# =========================================================
# PAGE: HOME
# =========================================================

def page_home():
    st.markdown('<div class="main-title">🚗 Automobile Sales Forecasting</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">UK Vehicle Registration Analysis & Prediction System</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### What would you like to do?")
    st.markdown(" ")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="mode-card">
            <div style="font-size:3rem">📈</div>
            <h3>Forecasting</h3>
            <p style="color:#666">Predict future vehicle registrations using machine learning models</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(" ")
        if st.button("Go to Forecasting", key="btn_forecast", type="primary"):
            st.session_state.page = "forecasting"
            st.rerun()

    with col2:
        st.markdown("""
        <div class="mode-card">
            <div style="font-size:3rem">📊</div>
            <h3>Past Statistics</h3>
            <p style="color:#666">Explore historical registration trends and summary statistics</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(" ")
        if st.button("Go to Past Statistics", key="btn_past", type="primary"):
            st.session_state.page = "past_stats"
            st.rerun()

    with col3:
        st.markdown("""
        <div class="mode-card">
            <div style="font-size:3rem">⚖️</div>
            <h3>Comparison</h3>
            <p style="color:#666">Compare two different makes, models or fuel types side by side</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(" ")
        if st.button("Go to Comparison", key="btn_compare", type="primary"):
            st.session_state.page = "comparison"
            st.rerun()

    st.markdown("---")
    st.caption("Data source: UK Government Vehicle Licensing Statistics (VEH0120) · Reviews: Edmunds Consumer Dataset")


# =========================================================
# PAGE: FORECASTING
# =========================================================

def page_forecasting(df_sales, reviews_agg):
    if st.button("← Back to Home"):
        st.session_state.page = "home"
        st.rerun()

    st.markdown("## 📈 Forecasting")
    st.markdown("Select your filters and choose how many years ahead to forecast.")

    with st.sidebar:
        st.markdown("### ⚙️ Filters")
        st.caption("* = required")

        dataset_mode = dataset_selector()
        st.markdown("---")

        make, gen_model, fuel, from_year, to_year = build_filter_panel(
            df_sales, prefix="f_", future_years=True
        )

        test_periods = 8

        run_btn = st.button("🚀 Run Forecast", type="primary", disabled=(make is None))

    if make is None:
        st.info("👈 Select at least a **Make** from the sidebar to begin.")
        return

    if not run_btn and "forecast_output" not in st.session_state:
        st.info("👈 Configure your filters in the sidebar then click **Run Forecast**.")
        return

    if run_btn:
        mode = "with_reviews" if "Reviews" in dataset_mode else "original"

        with st.spinner("Loading and processing data..."):
            try:
                ts_sales = reshape_to_timeseries(
                    df_sales, body_type="Cars",
                    make=make,
                    gen_model=gen_model,
                    fuel=fuel,
                    from_year=from_year,
                    to_year=None
                )
                reviews_q, _ = build_quarterly_review_features_auto(
                    reviews_agg, make=make, gen_model_text=gen_model
                )
                combined = build_combined_sales_reviews(ts_sales, reviews_q)
            except Exception as e:
                st.error(f"Data error: {e}")
                return

        forecast_steps = (to_year - int(fmt_q(ts_sales.index[-1]).split()[0])) * 4
        forecast_steps = max(4, forecast_steps)

        with st.spinner("Running models (usually under 20 seconds)..."):
            try:
                output = run_fast_pipeline(
                    ts_sales, combined,
                    make=make,
                    gen_model_text=gen_model or f"All {make} Models",
                    mode=mode,
                    steps=forecast_steps,
                    test_periods=test_periods
                )
                st.session_state.forecast_output  = output
                st.session_state.forecast_ts      = ts_sales
                st.session_state.forecast_combined = combined
                st.session_state.forecast_make    = make
                st.session_state.forecast_model   = gen_model or f"All {make} Models"
            except Exception as e:
                st.error(f"Model error: {e}")
                return

    if "forecast_output" not in st.session_state:
        return

    output   = st.session_state.forecast_output
    ts_sales = st.session_state.forecast_ts
    combined = st.session_state.forecast_combined
    make_lbl = st.session_state.forecast_make
    mdl_lbl  = st.session_state.forecast_model

    ft = output["forecast_table"]

    # ── Summary metrics ───────────────────────────────────
    st.markdown("---")
    st.markdown(f'<div class="section-header">Results: {make_lbl} — {mdl_lbl}</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Model",    output["best_model"])
    c2.metric("Reviews Used",  "Yes" if output["review_used"] else "No")
    c3.metric("Historical Qtrs", len(ts_sales))
    c4.metric("Forecast Qtrs",   len(ft))

    # ── Forecast chart ────────────────────────────────────
    st.markdown('<div class="section-header">Forecast Chart</div>', unsafe_allow_html=True)
    fig = plot_forecast(ts_sales, ft, f"Sales Forecast — {make_lbl} {mdl_lbl}")
    st.plotly_chart(fig, use_container_width=True)

    # ── Forecast table ────────────────────────────────────
    st.markdown('<div class="section-header">Forecast Table</div>', unsafe_allow_html=True)
    display_cols = ["Quarter", "SARIMA", "XGBoost_Direct", "LSTM", "Ensemble"]
    if "SARIMAX_neutral" in ft.columns:
        display_cols += ["SARIMAX_neutral", "SARIMAX_high", "SARIMAX_low", "XGBoost_Direct_Reviews"]
    display_cols = [c for c in display_cols if c in ft.columns]

    st.dataframe(
        ft[display_cols].style.format({c: "{:,}" for c in display_cols if c != "Quarter"}),
        use_container_width=True, hide_index=True
    )

    # ── Annual totals ─────────────────────────────────────
    st.markdown('<div class="section-header">Annual Totals (Ensemble)</div>', unsafe_allow_html=True)
    annual = ft.groupby("Year")["Ensemble"].sum().reset_index()
    annual.columns = ["Year", "Projected Registrations"]
    annual["Projected Registrations"] = annual["Projected Registrations"].apply(lambda x: f"{x:,}")
    st.dataframe(annual, use_container_width=True, hide_index=True)

    # ── Model performance ─────────────────────────────────
    st.markdown('<div class="section-header">Model Performance (Backtest)</div>', unsafe_allow_html=True)
    perf_rows = []
    for name, res in output["results"].items():
        perf_rows.append({
            "Model": name,
            "MAPE (%)": round(res["mape"], 2),
            "MAE": f"{res['mae']:,.0f}",
            "RMSE": f"{res['rmse']:,.0f}",
            "With Reviews": "✓" if name in ["SARIMAX", "RF_reviews", "XGBoost_reviews",
                                              "XGBoost_Direct_reviews", "LSTM_reviews"] else ""
        })
    perf_df = pd.DataFrame(perf_rows).sort_values("MAPE (%)")
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    # ── Sentiment report ──────────────────────────────────
    if output.get("insights"):
        ins = output["insights"]
        st.markdown('<div class="section-header">Sentiment Analysis</div>', unsafe_allow_html=True)

        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Overall Sentiment", f"{ins['sentiment_emoji']} {ins['sentiment_label']}")
        sc2.metric("Sentiment Score",   f"{ins['overall_sentiment']:+.3f}")
        sc3.metric("Trend",             ins["sentiment_trend"])
        sc4.metric("Avg Rating",        f"{ins['avg_rating']:.1f} / 5.0" if ins["avg_rating"] else "N/A")

        if ins.get("pct_positive"):
            p1, p2, p3 = st.columns(3)
            p1.metric("Positive Reviews", f"{ins['pct_positive']:.1f}%")
            p2.metric("Neutral Reviews",  f"{ins['pct_neutral']:.1f}%")
            p3.metric("Negative Reviews", f"{ins['pct_negative']:.1f}%")

        sent_fig = plot_sentiment(ins)
        if sent_fig:
            st.plotly_chart(sent_fig, use_container_width=True)

    # ── Download ──────────────────────────────────────────
    st.markdown("---")
    csv = ft.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Forecast CSV", csv, "forecast.csv", "text/csv")


# =========================================================
# PAGE: PAST STATISTICS
# =========================================================

def page_past_stats(df_sales, reviews_agg):
    if st.button("← Back to Home"):
        st.session_state.page = "home"
        st.rerun()

    st.markdown("## 📊 Past Statistics")
    st.markdown("Explore historical registration data for any make, model or fuel type.")

    with st.sidebar:
        st.markdown("### ⚙️ Filters")
        st.caption("* = required")

        dataset_mode = dataset_selector(prefix="ps_")
        st.markdown("---")

        make, gen_model, fuel, from_year, to_year = build_filter_panel(
            df_sales, prefix="ps_", future_years=False
        )

        run_btn = st.button("📊 Load Statistics", type="primary", disabled=(make is None))

    if make is None:
        st.info("👈 Select at least a **Make** from the sidebar to begin.")
        return

    if not run_btn and "past_output" not in st.session_state:
        st.info("👈 Configure your filters in the sidebar then click **Load Statistics**.")
        return

    if run_btn:
        with st.spinner("Loading data..."):
            try:
                ts_sales = reshape_to_timeseries(
                    df_sales, body_type="Cars",
                    make=make, gen_model=gen_model,
                    fuel=fuel, from_year=from_year, to_year=to_year
                )
                summary, df_chart = compute_past_statistics(ts_sales)

                reviews_q, _ = build_quarterly_review_features_auto(
                    reviews_agg, make=make, gen_model_text=gen_model
                )
                combined = build_combined_sales_reviews(ts_sales, reviews_q)
                insights = None
                if "Reviews" in dataset_mode:
                    insights = analyse_sentiment_trends(
                        combined, make, gen_model or f"All {make} Models"
                    )

                st.session_state.past_output   = (summary, df_chart, ts_sales, insights)
                st.session_state.past_make     = make
                st.session_state.past_model    = gen_model or f"All {make} Models"
            except Exception as e:
                st.error(f"Data error: {e}")
                return

    if "past_output" not in st.session_state:
        return

    summary, df_chart, ts_sales, insights = st.session_state.past_output
    make_lbl = st.session_state.past_make
    mdl_lbl  = st.session_state.past_model

    st.markdown("---")
    st.markdown(f'<div class="section-header">Results: {make_lbl} — {mdl_lbl}</div>', unsafe_allow_html=True)

    # ── Summary metrics ───────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Registrations", f"{summary['total']:,}")
    c2.metric("Quarterly Average",   f"{summary['mean']:,.0f}")
    c3.metric("Peak Quarter",        summary["max_qtr"], f"{summary['max']:,}")
    c4.metric("Lowest Quarter",      summary["min_qtr"], f"{summary['min']:,}")

    col5, col6 = st.columns(2)
    col5.metric("Overall Trend", summary["trend"])
    col6.metric("Quarters Analysed", summary["n_quarters"])

    # ── Charts ────────────────────────────────────────────
    st.markdown('<div class="section-header">Registration History</div>', unsafe_allow_html=True)
    fig = plot_historical(ts_sales, f"Historical Registrations — {make_lbl} {mdl_lbl}")
    st.plotly_chart(fig, use_container_width=True)

    # ── Quarterly breakdown table ─────────────────────────
    with st.expander("📋 Full Quarterly Data"):
        st.dataframe(
            df_chart[["Quarter_str", "Registrations"]].rename(
                columns={"Quarter_str": "Quarter"}
            ).style.format({"Registrations": "{:,}"}),
            use_container_width=True, hide_index=True
        )

    # ── Sentiment ─────────────────────────────────────────
    if insights and "error" not in insights:
        st.markdown('<div class="section-header">Sentiment Analysis</div>', unsafe_allow_html=True)
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Overall Sentiment", f"{insights['sentiment_emoji']} {insights['sentiment_label']}")
        sc2.metric("Score",             f"{insights['overall_sentiment']:+.3f}")
        sc3.metric("Trend",             insights["sentiment_trend"])
        sc4.metric("Total Reviews",     f"{insights['total_reviews']:,}")

        sent_fig = plot_sentiment(insights)
        if sent_fig:
            st.plotly_chart(sent_fig, use_container_width=True)

    # ── Download ──────────────────────────────────────────
    st.markdown("---")
    csv = df_chart[["Quarter_str", "Registrations"]].to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Data CSV", csv, "past_statistics.csv", "text/csv")


# =========================================================
# PAGE: COMPARISON
# =========================================================

def page_comparison(df_sales, reviews_agg):
    if st.button("← Back to Home"):
        st.session_state.page = "home"
        st.rerun()

    st.markdown("## ⚖️ Comparison")

    # ── Sub-mode selector ─────────────────────────────────
    if "comparison_mode" not in st.session_state:
        st.markdown("### What would you like to compare?")
        st.markdown(" ")
        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown("""
            <div class="mode-card">
                <div style="font-size:2.5rem">📈</div>
                <h3>Forecast Comparison</h3>
                <p style="color:#666">Compare future predictions for two different selections</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(" ")
            if st.button("Compare Forecasts", type="primary"):
                st.session_state.comparison_mode = "forecasting"
                st.rerun()
        with cc2:
            st.markdown("""
            <div class="mode-card">
                <div style="font-size:2.5rem">📊</div>
                <h3>Past Statistics Comparison</h3>
                <p style="color:#666">Compare historical registration data side by side</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(" ")
            if st.button("Compare Past Stats", type="primary"):
                st.session_state.comparison_mode = "past_stats"
                st.rerun()
        return

    cmode = st.session_state.comparison_mode
    if st.button(f"← Back to Comparison menu"):
        del st.session_state.comparison_mode
        if "comparison_output" in st.session_state:
            del st.session_state.comparison_output
        st.rerun()

    mode_label = "Forecast" if cmode == "forecasting" else "Past Statistics"
    st.markdown(f"### {mode_label} Comparison")
    st.caption("Configure both selections below then click Run.")

    # ── Dataset selector (one for both sides) ─────────────
    with st.sidebar:
        st.markdown("### ⚙️ Dataset")
        dataset_mode = dataset_selector(prefix="cmp_")

    future = (cmode == "forecasting")

    # ── Two-column filter panels ──────────────────────────
    left_col, divider_col, right_col = st.columns([5, 0.2, 5])

    with left_col:
        st.markdown("#### 🔵 Selection A")
        make_l, gen_model_l, fuel_l, from_yr_l, to_yr_l = build_filter_panel(
            df_sales, prefix="cmp_l_", future_years=future
        )

    with divider_col:
        st.markdown("<div style='border-left:2px solid #eee; height:400px; margin:auto'></div>",
                    unsafe_allow_html=True)

    with right_col:
        st.markdown("#### 🔴 Selection B")
        make_r, gen_model_r, fuel_r, from_yr_r, to_yr_r = build_filter_panel(
            df_sales, prefix="cmp_r_", future_years=future
        )

    st.markdown("---")
    can_run = make_l is not None and make_r is not None
    run_btn = st.button("▶️ Run Comparison", type="primary", disabled=not can_run)

    if not can_run:
        st.info("Select at least a Make for both Selection A and Selection B.")
        return

    if run_btn:
        mode = "with_reviews" if "Reviews" in dataset_mode else "original"

        with st.spinner("Loading data for both selections..."):
            try:
                ts_l = reshape_to_timeseries(
                    df_sales, body_type="Cars",
                    make=make_l, gen_model=gen_model_l, fuel=fuel_l,
                    from_year=from_yr_l,
                    to_year=None if future else to_yr_l
                )
                ts_r = reshape_to_timeseries(
                    df_sales, body_type="Cars",
                    make=make_r, gen_model=gen_model_r, fuel=fuel_r,
                    from_year=from_yr_r,
                    to_year=None if future else to_yr_r
                )
                rev_l_q, _ = build_quarterly_review_features_auto(
                    reviews_agg, make=make_l, gen_model_text=gen_model_l
                )
                rev_r_q, _ = build_quarterly_review_features_auto(
                    reviews_agg, make=make_r, gen_model_text=gen_model_r
                )
                combined_l = build_combined_sales_reviews(ts_l, rev_l_q)
                combined_r = build_combined_sales_reviews(ts_r, rev_r_q)
            except Exception as e:
                st.error(f"Data error: {e}")
                return

        label_l = f"{make_l} {gen_model_l or ''} {fuel_l or ''}".strip()
        label_r = f"{make_r} {gen_model_r or ''} {fuel_r or ''}".strip()

        if cmode == "forecasting":
            with st.spinner("Running models for both selections (takes 2–4 minutes)..."):
                try:
                    steps_l = max(4, (to_yr_l - int(fmt_q(ts_l.index[-1]).split()[0])) * 4)
                    steps_r = max(4, (to_yr_r - int(fmt_q(ts_r.index[-1]).split()[0])) * 4)
                    tp_l = min(8, steps_l // 2)
                    tp_r = min(8, steps_r // 2)

                    out_l = run_smart_pipeline(
                        ts_l, combined_l, make=make_l,
                        gen_model_text=gen_model_l or f"All {make_l}",
                        mode=mode, steps=steps_l, test_periods=tp_l
                    )
                    out_r = run_smart_pipeline(
                        ts_r, combined_r, make=make_r,
                        gen_model_text=gen_model_r or f"All {make_r}",
                        mode=mode, steps=steps_r, test_periods=tp_r
                    )
                    st.session_state.comparison_output = {
                        "mode": "forecasting",
                        "ts_l": ts_l, "ts_r": ts_r,
                        "out_l": out_l, "out_r": out_r,
                        "label_l": label_l, "label_r": label_r,
                    }
                except Exception as e:
                    st.error(f"Model error: {e}")
                    return
        else:
            summary_l, df_l = compute_past_statistics(ts_l)
            summary_r, df_r = compute_past_statistics(ts_r)
            st.session_state.comparison_output = {
                "mode": "past_stats",
                "ts_l": ts_l, "ts_r": ts_r,
                "summary_l": summary_l, "summary_r": summary_r,
                "df_l": df_l, "df_r": df_r,
                "label_l": label_l, "label_r": label_r,
            }

    if "comparison_output" not in st.session_state:
        return

    co = st.session_state.comparison_output
    if co["mode"] != cmode:
        return

    st.markdown("---")
    label_l = co["label_l"]
    label_r = co["label_r"]

    # ── Forecasting comparison output ─────────────────────
    if cmode == "forecasting":
        out_l  = co["out_l"]
        out_r  = co["out_r"]
        ts_l   = co["ts_l"]
        ts_r   = co["ts_r"]

        # Overlay chart
        st.markdown('<div class="section-header">Forecast Comparison Chart</div>', unsafe_allow_html=True)
        fig = plot_comparison(ts_l, ts_r, label_l, label_r,
                              "Historical Registrations — Side by Side")
        st.plotly_chart(fig, use_container_width=True)

        # Side by side metrics
        st.markdown('<div class="section-header">Model Performance</div>', unsafe_allow_html=True)
        ml, mr = st.columns(2)

        with ml:
            st.markdown(f"**🔵 {label_l}**")
            st.metric("Best Model", out_l["best_model"])
            perf_l = [{"Model": n, "MAPE (%)": round(r["mape"], 2)}
                      for n, r in out_l["results"].items()]
            st.dataframe(pd.DataFrame(perf_l).sort_values("MAPE (%)"),
                         use_container_width=True, hide_index=True)

        with mr:
            st.markdown(f"**🔴 {label_r}**")
            st.metric("Best Model", out_r["best_model"])
            perf_r = [{"Model": n, "MAPE (%)": round(r["mape"], 2)}
                      for n, r in out_r["results"].items()]
            st.dataframe(pd.DataFrame(perf_r).sort_values("MAPE (%)"),
                         use_container_width=True, hide_index=True)

        # Forecast tables side by side
        st.markdown('<div class="section-header">Forecast Tables</div>', unsafe_allow_html=True)
        fl, fr = st.columns(2)
        with fl:
            st.markdown(f"**🔵 {label_l}**")
            cols_l = [c for c in ["Quarter", "SARIMA", "XGBoost_Direct", "LSTM", "Ensemble"]
                      if c in out_l["forecast_table"].columns]
            st.dataframe(out_l["forecast_table"][cols_l].style.format(
                {c: "{:,}" for c in cols_l if c != "Quarter"}),
                use_container_width=True, hide_index=True)
        with fr:
            st.markdown(f"**🔴 {label_r}**")
            cols_r = [c for c in ["Quarter", "SARIMA", "XGBoost_Direct", "LSTM", "Ensemble"]
                      if c in out_r["forecast_table"].columns]
            st.dataframe(out_r["forecast_table"][cols_r].style.format(
                {c: "{:,}" for c in cols_r if c != "Quarter"}),
                use_container_width=True, hide_index=True)

        # Downloads
        st.markdown("---")
        dc1, dc2 = st.columns(2)
        with dc1:
            st.download_button(
                f"⬇️ Download {label_l} Forecast",
                out_l["forecast_table"].to_csv(index=False).encode("utf-8"),
                f"forecast_A.csv", "text/csv"
            )
        with dc2:
            st.download_button(
                f"⬇️ Download {label_r} Forecast",
                out_r["forecast_table"].to_csv(index=False).encode("utf-8"),
                f"forecast_B.csv", "text/csv"
            )

    # ── Past stats comparison output ──────────────────────
    else:
        ts_l = co["ts_l"]
        ts_r = co["ts_r"]
        summary_l = co["summary_l"]
        summary_r = co["summary_r"]
        df_l = co["df_l"]
        df_r = co["df_r"]

        # Overlay chart
        st.markdown('<div class="section-header">Historical Comparison Chart</div>', unsafe_allow_html=True)
        fig = plot_comparison(ts_l, ts_r, label_l, label_r, "Registration History — Side by Side")
        st.plotly_chart(fig, use_container_width=True)

        # Side by side summary stats
        st.markdown('<div class="section-header">Summary Statistics</div>', unsafe_allow_html=True)
        ml, mr = st.columns(2)

        with ml:
            st.markdown(f"**🔵 {label_l}**")
            st.metric("Total Registrations", f"{summary_l['total']:,}")
            st.metric("Quarterly Average",   f"{summary_l['mean']:,.0f}")
            st.metric("Peak Quarter",        summary_l["max_qtr"], f"{summary_l['max']:,}")
            st.metric("Lowest Quarter",      summary_l["min_qtr"], f"{summary_l['min']:,}")
            st.metric("Overall Trend",       summary_l["trend"])

        with mr:
            st.markdown(f"**🔴 {label_r}**")
            st.metric("Total Registrations", f"{summary_r['total']:,}")
            st.metric("Quarterly Average",   f"{summary_r['mean']:,.0f}")
            st.metric("Peak Quarter",        summary_r["max_qtr"], f"{summary_r['max']:,}")
            st.metric("Lowest Quarter",      summary_r["min_qtr"], f"{summary_r['min']:,}")
            st.metric("Overall Trend",       summary_r["trend"])

        # Side by side data tables
        st.markdown('<div class="section-header">Quarterly Data</div>', unsafe_allow_html=True)
        tl, tr = st.columns(2)
        with tl:
            st.markdown(f"**🔵 {label_l}**")
            st.dataframe(
                df_l[["Quarter_str", "Registrations"]].rename(
                    columns={"Quarter_str": "Quarter"}).style.format({"Registrations": "{:,}"}),
                use_container_width=True, hide_index=True
            )
        with tr:
            st.markdown(f"**🔴 {label_r}**")
            st.dataframe(
                df_r[["Quarter_str", "Registrations"]].rename(
                    columns={"Quarter_str": "Quarter"}).style.format({"Registrations": "{:,}"}),
                use_container_width=True, hide_index=True
            )

        # Downloads
        st.markdown("---")
        dc1, dc2 = st.columns(2)
        with dc1:
            st.download_button(
                f"⬇️ Download {label_l} Data",
                df_l[["Quarter_str", "Registrations"]].to_csv(index=False).encode("utf-8"),
                "past_stats_A.csv", "text/csv"
            )
        with dc2:
            st.download_button(
                f"⬇️ Download {label_r} Data",
                df_r[["Quarter_str", "Registrations"]].to_csv(index=False).encode("utf-8"),
                "past_stats_B.csv", "text/csv"
            )


# =========================================================
# ROUTER
# =========================================================

def main():
    if "page" not in st.session_state:
        st.session_state.page = "home"

    # Load data once
    try:
        df_sales    = load_sales_data()
        reviews_agg = load_review_data()
    except FileNotFoundError as e:
        st.error(f"❌ Dataset not found: {e}\n\nMake sure both CSV files are in the same folder as app.py.")
        st.stop()

    page = st.session_state.page

    if page == "home":
        page_home()
    elif page == "forecasting":
        page_forecasting(df_sales, reviews_agg)
    elif page == "past_stats":
        page_past_stats(df_sales, reviews_agg)
    elif page == "comparison":
        page_comparison(df_sales, reviews_agg)


if __name__ == "__main__":
    main()