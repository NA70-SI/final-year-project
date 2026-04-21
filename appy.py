"""
app.py  —  AutoForecast UK · Automobile Sales Forecasting System
Run:  streamlit run app.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_loader import (
    reshape_to_timeseries, load_and_process_reviews,
    build_quarterly_review_features_auto,
    build_combined_sales_reviews, compute_past_statistics,
)
from pipeline import run_smart_pipeline, generate_forecast_table, run_fast_pipeline
from sentiment import analyse_sentiment_trends
from utils import fmt_q

st.set_page_config(
    page_title="AutoSim", page_icon="\U0001f697",
    layout="wide", initial_sidebar_state="collapsed"
)

MONTHS = ["January","February","March","April","May","June",
          "July","August","September","October","November","December"]

# ── Colour palette — matched to the dark neon car silhouette image ──────────
# Home background: deep black with neon outlines
# Inner pages: dark charcoal professional background
P_BG_HOME  = "#0A0A0F"   # near-black for home (matches image background)
P_BG_INNER = "#0F1320"   # dark navy-charcoal for inner pages
P_CARD     = "rgba(255,255,255,0.06)"  # frosted glass cards
P_CARD_SOLID = "#141B2D"  # solid card for inner page content
P_BORDER   = "rgba(255,255,255,0.10)"
P_BLUE     = "#2979FF"   # matches blue car outline in image
P_TEAL     = "#00E5CC"   # matches teal/cyan car outline
P_RED      = "#FF3D3D"   # matches red car outline
P_AMBER    = "#FF8C00"   # matches orange car outline
P_PURPLE   = "#CC44FF"   # matches purple car outline
P_YELLOW   = "#FFD600"   # matches yellow car outline
P_TEXT     = "#F0F4FF"
P_MUTED    = "#8899BB"
P_BORDER_SOLID = "#1E2A45"

# ── Home background: the neon car silhouette from Freepik (matched palette) ──
HOME_BG_URL = "https://images.unsplash.com/photo-1492144534655-ae79c964c9d7?w=1600&q=80"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
*, html, body {{ font-family: 'Inter', sans-serif !important; box-sizing: border-box; }}

/* ── HOME background ── */
.home-bg {{
    position: fixed; top: 0; left: 0; right: 0; bottom: 0; z-index: -1;
    background:
        linear-gradient(rgba(8,8,14,0.68), rgba(8,8,14,0.68)),
        url('{HOME_BG_URL}') center/cover no-repeat;
}}
/* ── INNER background ── */
.inner-bg {{
    position: fixed; top: 0; left: 0; right: 0; bottom: 0; z-index: -1;
    background: linear-gradient(150deg, #080C18 0%, #0C1428 60%, #080C18 100%);
}}
.stApp {{ background: transparent !important; }}
.block-container {{ padding-top: 1.2rem !important; max-width: 1200px; }}
header[data-testid="stHeader"] {{ background: transparent !important; }}
.stDeployButton {{ display: none; }}
section[data-testid="stSidebar"] {{ display: none; }}

/* ── AutoSim logo bar ── */
.autosim-bar {{
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 2rem;
}}
.autosim-logo {{
    display: inline-flex; align-items: center; gap: 0.6rem;
}}
.autosim-icon {{
    width: 46px; height: 46px;
    background: linear-gradient(135deg, {P_BLUE} 0%, {P_TEAL} 100%);
    border-radius: 13px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.5rem; line-height: 1;
    box-shadow: 0 0 18px rgba(41,121,255,0.55), 0 0 36px rgba(0,229,204,0.2);
}}
.autosim-wordmark {{
    display: flex; flex-direction: column; line-height: 1.1;
}}
.autosim-name {{
    font-size: 1.55rem; font-weight: 900; letter-spacing: -0.6px;
    background: linear-gradient(90deg, #FFFFFF 0%, {P_TEAL} 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
}}
.autosim-tagline {{
    font-size: 0.68rem; font-weight: 600; color: {P_MUTED};
    text-transform: uppercase; letter-spacing: 0.12em; margin: 0;
}}
.autosim-badge {{
    background: rgba(41,121,255,0.15);
    border: 1px solid rgba(41,121,255,0.35);
    color: #82AFFF;
    font-size: 0.7rem; font-weight: 700;
    padding: 0.3rem 0.85rem; border-radius: 20px;
    letter-spacing: 0.05em; white-space: nowrap;
}}

/* ── Filter card — solid, clearly visible ── */
.filter-card {{
    background: rgba(20,27,50,0.92);
    border: 1px solid rgba(41,121,255,0.25);
    border-top: 2px solid {P_BLUE};
    border-radius: 16px; padding: 1.5rem 1.8rem;
    margin-bottom: 1.8rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.04);
}}
.filter-card-title {{
    font-size: 0.7rem; font-weight: 800; color: {P_BLUE};
    text-transform: uppercase; letter-spacing: 0.12em; margin: 0 0 1.1rem 0;
}}

/* ── Section headers ── */
.sec-header {{
    font-size: 1rem; font-weight: 700; color: {P_TEXT};
    border-left: 3px solid {P_BLUE}; padding-left: 0.65rem;
    margin: 1.8rem 0 0.85rem 0;
}}

/* ── Metric cards — solid ── */
[data-testid="metric-container"] {{
    background: rgba(20,27,50,0.9) !important;
    border: 1px solid rgba(41,121,255,0.2) !important;
    border-radius: 12px !important;
    padding: 1rem 1.1rem !important;
    box-shadow: 0 2px 12px rgba(0,0,0,0.4) !important;
}}
[data-testid="metric-container"] label {{
    color: {P_MUTED} !important; font-size: 0.7rem !important;
    font-weight: 700 !important; text-transform: uppercase !important; letter-spacing: 0.07em !important;
}}
[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    color: #FFFFFF !important; font-size: 1.45rem !important; font-weight: 900 !important;
}}

/* ── Buttons ── */
.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, {P_BLUE}, #5B9EFF) !important;
    color: white !important; border: none !important;
    border-radius: 9px !important; font-weight: 700 !important;
    padding: 0.55rem 1.4rem !important; font-size: 0.9rem !important;
    box-shadow: 0 4px 16px rgba(41,121,255,0.45) !important;
    transition: all 0.2s !important; letter-spacing: 0.01em !important;
}}
.stButton > button[kind="primary"]:hover {{
    filter: brightness(1.12) !important; transform: translateY(-2px) !important;
    box-shadow: 0 7px 24px rgba(41,121,255,0.6) !important;
}}
.stButton > button[kind="secondary"] {{
    background: rgba(20,27,50,0.8) !important; color: {P_TEXT} !important;
    border: 1px solid rgba(255,255,255,0.15) !important; border-radius: 9px !important;
    font-weight: 600 !important;
}}

/* ── Selectbox ── */
.stSelectbox label {{ color: {P_MUTED} !important; font-weight: 600 !important; font-size: 0.85rem !important; }}
.stSelectbox > div > div {{
    background: rgba(12,18,36,0.9) !important;
    border: 1px solid rgba(41,121,255,0.2) !important;
    border-radius: 8px !important; color: {P_TEXT} !important;
}}
.stRadio label {{ color: {P_TEXT} !important; font-size: 0.88rem !important; }}
.stRadio > div {{
    background: rgba(20,27,50,0.6) !important;
    border-radius: 8px !important; padding: 0.3rem !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
}}
.stCaption, small {{ color: {P_MUTED} !important; }}
p, li {{ color: {P_TEXT}; }}
h1, h2, h3, h4 {{ color: {P_TEXT} !important; }}

/* ── Home feature cards — solid dark ── */
.hcard {{
    background: rgba(14,20,40,0.55);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 20px; padding: 2.2rem 1.8rem 1.8rem;
    text-align: center; height: 100%;
    transition: all 0.3s; position: relative; overflow: hidden;
    box-shadow: 0 8px 32px rgba(0,0,0,0.5);
}}
.hcard::before {{
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
    border-radius: 20px 20px 0 0;
}}
.hcard-blue::before  {{ background: linear-gradient(90deg, {P_BLUE}, {P_TEAL}); box-shadow: 0 0 12px rgba(41,121,255,0.6); }}
.hcard-teal::before  {{ background: linear-gradient(90deg, {P_TEAL}, #00FFD1); box-shadow: 0 0 12px rgba(0,229,204,0.6); }}
.hcard-amber::before {{ background: linear-gradient(90deg, {P_AMBER}, {P_YELLOW}); box-shadow: 0 0 12px rgba(255,140,0,0.6); }}
.hcard:hover {{
    background: rgba(20,30,58,0.75); transform: translateY(-6px);
    box-shadow: 0 20px 56px rgba(0,0,0,0.65);
    border-color: rgba(41,121,255,0.35);
}}
.hcard-icon {{ font-size: 3rem; display: block; margin-bottom: 1rem; }}
.hcard h3 {{ color: #FFFFFF !important; font-size: 1.22rem !important; font-weight: 800 !important; margin: 0 0 0.55rem 0 !important; }}
.hcard p  {{ color: rgba(255,255,255,0.55) !important; font-size: 0.87rem !important; line-height: 1.65 !important; margin: 0 !important; }}

/* ── Stats strip — solid ── */
.stats-row {{
    display: flex; justify-content: space-around;
    background: rgba(14,20,40,0.92);
    border: 1px solid rgba(41,121,255,0.2);
    border-radius: 16px; padding: 1.5rem 2rem; margin: 1.5rem 0;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
}}
.stat-item {{ text-align: center; }}
.stat-num  {{ display: block; color: {P_BLUE} !important; font-size: 2.1rem !important; font-weight: 900 !important; line-height: 1; letter-spacing: -1px; text-shadow: 0 0 20px rgba(41,121,255,0.5); }}
.stat-lbl  {{ display: block; color: {P_MUTED} !important; font-size: 0.67rem !important; font-weight: 700 !important; text-transform: uppercase !important; letter-spacing: 0.1em !important; margin-top: 0.25rem; }}

/* ── Comparison panels — solid ── */
.panel-a {{
    background: rgba(20,40,100,0.55); border: 1px solid rgba(41,121,255,0.4);
    border-left: 4px solid {P_BLUE};
    border-radius: 12px; padding: 0.85rem 1rem; margin-bottom: 1rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.3);
}}
.panel-b {{
    background: rgba(100,20,20,0.45); border: 1px solid rgba(255,61,61,0.35);
    border-left: 4px solid {P_RED};
    border-radius: 12px; padding: 0.85rem 1rem; margin-bottom: 1rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.3);
}}
.panel-a h4 {{ color: #82AFFF !important; margin: 0 !important; font-weight: 700 !important; }}
.panel-b h4 {{ color: #FF8080 !important; margin: 0 !important; font-weight: 700 !important; }}

/* ── DataFrames ── */
.stDataFrame {{ border-radius: 10px !important; overflow: hidden !important; border: 1px solid rgba(41,121,255,0.15) !important; }}
[data-testid="stDataFrameResizable"] {{ background: rgba(10,15,30,0.9) !important; }}

/* ── Expander ── */
.streamlit-expanderHeader {{
    color: {P_TEXT} !important; font-weight: 600 !important;
    background: rgba(14,20,40,0.85) !important; border-radius: 8px !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
}}

/* ── Alerts ── */
.stAlert {{ border-radius: 10px !important; background: rgba(14,20,40,0.85) !important; border: 1px solid rgba(41,121,255,0.2) !important; }}

/* ── HR ── */
hr {{ border-color: rgba(255,255,255,0.08); margin: 1.2rem 0; }}

/* ── Page title ── */
.page-title {{ font-size: 2rem; font-weight: 900; color: #F0F4FF; margin: 0 0 0.25rem 0; letter-spacing: -0.5px; }}
.page-sub {{ font-size: 0.92rem; color: {P_MUTED}; margin: 0 0 1.2rem 0; }}

/* ── Footer ── */
.footer {{ text-align: center; color: {P_MUTED}; font-size: 0.77rem; padding: 1.5rem 0 0.5rem; border-top: 1px solid rgba(255,255,255,0.06); margin-top: 2rem; }}
</style>
""", unsafe_allow_html=True)

# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data(show_spinner="Loading sales data…")
def load_sales_data():
    return pd.read_csv("df_VEH0120_GB.csv")

@st.cache_data(show_spinner="Processing reviews (first run takes a moment)…")
def load_review_data():
    return load_and_process_reviews("Review.csv")


# =========================================================
# LAYOUT HELPERS
# =========================================================

def nav_bar(page_name="", pill=""):
    p = f'<span class="nav-pill">{pill}</span>' if pill else ""
    st.markdown(f"""
    <div class="nav-bar">
      <div class="nav-brand">
        <div class="nav-icon">🚗</div>
        <div>
          <p class="nav-title">AutoForecast UK</p>
          <p class="nav-page">{page_name or "UK Vehicle Registration System"}</p>
        </div>
      </div>
      {p}
    </div>""", unsafe_allow_html=True)

def page_hero(title, subtitle=""):
    st.markdown(f"""
    <div class="page-hero">
      <h1>{title}</h1>
      {"<p>"+subtitle+"</p>" if subtitle else ""}
    </div>""", unsafe_allow_html=True)

def autosim_logo(page="", badge=""):
    pg = f'<span style="font-size:0.9rem;color:{P_MUTED};font-weight:500;margin-left:0.6rem;letter-spacing:0;">/ {page}</span>' if page else ""
    st.markdown(f"""
    <div style="text-align:center;margin-bottom:1.8rem;">
      <span style="font-size:3.2rem;font-weight:900;letter-spacing:-1.5px;line-height:1;">
        <span style="color:#FFFFFF;">Auto</span><span style="color:{P_TEAL};">Sim</span>
      </span>{pg}
    </div>""", unsafe_allow_html=True)

def section(title, icon=""):
    t = f"{icon}&nbsp;{title}" if icon else title
    st.markdown(f'<div class="sec-header">{t}</div>', unsafe_allow_html=True)

def back_btn(label="← Back to Home", dest="home"):
    if st.button(label, key=f"back_{dest}"):
        st.session_state.page = dest
        if dest == "home":
            for k in ["forecast_output","forecast_ts","forecast_combined",
                      "forecast_make","forecast_model",
                      "past_output","past_make","past_model",
                      "comparison_output","comparison_mode"]:
                st.session_state.pop(k, None)
        st.rerun()

def get_year_range(df_sales):
    cols  = [c for c in df_sales.columns if "Q" in c and c.split(" ")[0].isdigit()]
    years = [int(c.split(" ")[0]) for c in cols]
    return min(years), max(years)

def get_options(df_sales, make=None, gen_model=None):
    df = df_sales.copy()
    for col in ["BodyType","Make","GenModel","Model","Fuel"]:
        df[col] = df[col].astype(str).str.strip().str.lower()
    df = df[df["BodyType"] == "cars"]
    makes = sorted(df["Make"].unique())
    if make:
        df = df[df["Make"] == make.lower()]
    gen_models = sorted(df["GenModel"].unique()) if make else []
    if gen_model:
        df = df[df["GenModel"] == gen_model.lower()]
    fuels = sorted(df["Fuel"].unique())
    return [m.upper() for m in makes], [g.upper() for g in gen_models], [f.upper() for f in fuels]

def month_to_quarter(m):
    return (m - 1) // 3 + 1

def steps_from_target(last_ts_date, to_year, to_month):
    tq = month_to_quarter(to_month)
    lq = (last_ts_date.month - 1) // 3 + 1
    return max(4, (to_year*4+tq) - (last_ts_date.year*4+lq))


# =========================================================
# FILTER WIDGETS  (rendered inline on the page)
# =========================================================

def filter_vehicle(df_sales, prefix, ncols=3):
    """Make / Model / Fuel as a 3-column row."""
    makes, _, _ = get_options(df_sales)
    c1, c2, c3 = st.columns(ncols)
    with c1:
        make = st.selectbox("Make *", ["— Select —"] + makes, key=f"{prefix}make")
        make = None if make == "— Select —" else make
    with c2:
        gms = []
        if make:
            _, gms, _ = get_options(df_sales, make=make.lower())
        gm = st.selectbox("Model (GenModel)", ["All"] + gms, key=f"{prefix}gm")
        gm = None if gm == "All" else gm
    with c3:
        fuels = []
        if make:
            _, _, fuels = get_options(df_sales, make=make.lower(),
                                      gen_model=gm.lower() if gm else None)
        fuel = st.selectbox("Fuel Type", ["All"] + fuels, key=f"{prefix}fuel")
        fuel = None if fuel == "All" else fuel
    return make, gm, fuel

def filter_forecast_until(df_sales, prefix):
    """Year + optional month for forecasting."""
    _, max_yr = get_year_range(df_sales)
    future = list(range(max_yr+1, max_yr+21))
    c1, c2 = st.columns(2)
    with c1:
        to_year = st.selectbox("Forecast Until — Year *", future, index=4, key=f"{prefix}to_year")
    with c2:
        lbl = st.selectbox("Month (optional)",
                           ["— Whole year (December) —"] + MONTHS, key=f"{prefix}to_month")
        to_month = 12 if lbl.startswith("—") else MONTHS.index(lbl)+1
    st.caption(f"Using all available history up to {max_yr}  ·  Forecasting to {MONTHS[to_month-1]} {to_year}")
    return to_year, to_month

def filter_date_range(df_sales, prefix):
    """From and To year+month for past statistics."""
    min_yr, max_yr = get_year_range(df_sales)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        from_yr = st.selectbox("From Year *",
                               list(range(min_yr, max_yr+1)),
                               index=max(0, max_yr-min_yr-10),
                               key=f"{prefix}from_year")
    with c2:
        fm_lbl = st.selectbox("From Month", ["Jan (default)"]+MONTHS[1:], key=f"{prefix}from_month")
        from_mo = 1 if "default" in fm_lbl else MONTHS.index(fm_lbl)+1
    with c3:
        to_opts = list(range(from_yr, max_yr+1))
        to_yr = st.selectbox("To Year *", to_opts, index=len(to_opts)-1, key=f"{prefix}to_year")
    with c4:
        tm_lbl = st.selectbox("To Month", MONTHS[:-1]+["Dec (default)"], index=11, key=f"{prefix}to_month")
        to_mo = 12 if "default" in tm_lbl else MONTHS.index(tm_lbl)+1
    return from_yr, from_mo, to_yr, to_mo

def dataset_selector(prefix=""):
    return st.radio("Dataset", ["Sales Data Only", "Sales + Customer Reviews"],
                    horizontal=True, index=0, key=f"{prefix}ds")


# =========================================================
# CHART HELPERS
# =========================================================

def _parse_q(q):
    yr, qt = q.split(" Q")
    return pd.Period(year=int(yr), quarter=int(qt), freq="Q").start_time

CL = dict(
    plot_bgcolor=P_CARD, paper_bgcolor=P_CARD,
    font=dict(family="Inter, sans-serif", color=P_TEXT, size=12),
    xaxis=dict(showgrid=True, gridcolor="#EEF2F7", zeroline=False, linecolor=P_BORDER),
    yaxis=dict(showgrid=True, gridcolor="#EEF2F7", zeroline=False, linecolor=P_BORDER),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    margin=dict(l=60, r=30, t=70, b=50),
    hoverlabel=dict(bgcolor=P_CARD, font_size=12, bordercolor=P_BORDER),
)

def plot_forecast(ts, ft, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts.index, y=ts.values, name="Historical",
                             line=dict(color=P_TEXT, width=2.5), mode="lines+markers",
                             marker=dict(size=4)))
    quarters = pd.to_datetime(ft["Quarter"].apply(_parse_q))
    palette = {"SARIMA":P_BLUE,"XGBoost_Direct":P_BLUE,"LSTM":"#7C3AED",
               "Ensemble":P_TEAL,"SARIMAX_neutral":P_AMBER}
    dashes  = {"SARIMA":"dash","XGBoost_Direct":"dot","LSTM":"dashdot",
               "Ensemble":"solid","SARIMAX_neutral":"longdash"}
    for col, colour in palette.items():
        if col in ft.columns:
            lbl = col.replace("_"," ").replace("neutral","(neutral)")
            fig.add_trace(go.Scatter(x=quarters, y=ft[col], name=lbl,
                                     line=dict(color=colour, width=2, dash=dashes.get(col,"dash"))))
    if "SARIMA_CI_Lower" in ft.columns:
        fig.add_trace(go.Scatter(
            x=list(quarters)+list(quarters[::-1]),
            y=list(ft["SARIMA_CI_Lower"])+list(ft["SARIMA_CI_Upper"][::-1]),
            fill="toself", fillcolor="rgba(21,101,192,0.07)",
            line=dict(color="rgba(0,0,0,0)"), name="95% CI"))
    vx = str(ts.index[-1].date())
    fig.add_shape(type="line", x0=vx, x1=vx, y0=0, y1=1, yref="paper",
                  line=dict(color="#94A3B8", dash="dot", width=1.5))
    fig.add_annotation(x=vx, y=0.97, yref="paper", text=" Forecast →",
                       showarrow=False, font=dict(color="#94A3B8", size=10), xanchor="left")
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=P_BLUE, weight=700)),
                      height=490, **CL)
    return fig

def plot_historical(ts, title):
    df = ts.reset_index(); df.columns=["Date","Registrations"]; df["Year"]=df["Date"].dt.year
    fig = make_subplots(rows=2, cols=1,
                        subplot_titles=("Quarterly Registrations","Annual Totals"),
                        vertical_spacing=0.14)
    fig.add_trace(go.Scatter(x=df["Date"], y=df["Registrations"],
                             line=dict(color=P_BLUE, width=2),
                             fill="tozeroy", fillcolor="rgba(21,101,192,0.07)"), row=1, col=1)
    ann = df.groupby("Year")["Registrations"].sum().reset_index()
    fig.add_trace(go.Bar(x=ann["Year"], y=ann["Registrations"],
                         marker_color=P_BLUE, marker=dict(line=dict(width=0)),
                         text=ann["Registrations"].apply(lambda x: f"{x:,}"),
                         textposition="outside", textfont=dict(size=9, color=P_MUTED)), row=2, col=1)
    fig.update_layout(title=dict(text=title, font=dict(size=14, color=P_BLUE)),
                      height=620, showlegend=False,
                      plot_bgcolor=P_CARD, paper_bgcolor=P_CARD,
                      font=dict(family="Inter, sans-serif", color=P_TEXT),
                      margin=dict(l=60,r=30,t=60,b=50))
    fig.update_xaxes(showgrid=True, gridcolor="#EEF2F7")
    fig.update_yaxes(showgrid=True, gridcolor="#EEF2F7")
    return fig

def plot_comparison(ts_l, ts_r, lbl_l, lbl_r, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts_l.index, y=ts_l.values, name=lbl_l,
                             line=dict(color=P_BLUE, width=2.5), mode="lines+markers", marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=ts_r.index, y=ts_r.values, name=lbl_r,
                             line=dict(color=P_RED, width=2.5), mode="lines+markers", marker=dict(size=4)))
    fig.update_layout(title=dict(text=title, font=dict(size=14, color=P_BLUE)),
                      height=440, xaxis_title="Quarter", yaxis_title="Registrations", **CL)
    return fig

def plot_sentiment(insights):
    if not insights or "error" in insights: return None
    sent  = insights["sentiment_series"]
    sales = insights["sales_series"]
    fig = make_subplots(rows=2, cols=1,
                        subplot_titles=("Sentiment Score Over Time","Sentiment vs Sales"),
                        vertical_spacing=0.18)
    fig.add_trace(go.Scatter(x=sent.index, y=sent["avg_sentiment"],
                             line=dict(color=P_AMBER, width=2),
                             fill="tozeroy", fillcolor="rgba(230,81,0,0.07)"), row=1, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color=P_BORDER, row=1, col=1)
    fig.add_trace(go.Scatter(x=sales["sales"], y=sent["avg_sentiment"],
                             mode="markers", marker=dict(color=P_BLUE, size=8, opacity=0.7)), row=2, col=1)
    fig.update_layout(height=480, showlegend=False, plot_bgcolor=P_CARD, paper_bgcolor=P_CARD,
                      font=dict(family="Inter, sans-serif"))
    fig.update_xaxes(showgrid=True, gridcolor="#EEF2F7")
    fig.update_yaxes(showgrid=True, gridcolor="#EEF2F7")
    return fig


# =========================================================
# PAGE: HOME
# =========================================================

def page_home():
    st.markdown('<div class="home-bg"></div>', unsafe_allow_html=True)
    autosim_logo()

    st.markdown(f"""
    <div style="text-align:center; padding: 1rem 0 0.5rem;">
      <h1 style="font-size:2rem;font-weight:900;color:{P_TEXT};
                 letter-spacing:-0.5px;margin:0;">
        UK Vehicle Registration Forecasting
      </h1>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="stats-row">
      <div class="stat-item"><span class="stat-num">30+</span><span class="stat-lbl">Years of Data</span></div>
      <div class="stat-item"><span class="stat-num">7</span><span class="stat-lbl">ML Models</span></div>
      <div class="stat-item"><span class="stat-num">100+</span><span class="stat-lbl">Vehicle Makes</span></div>
      <div class="stat-item"><span class="stat-num">20yr</span><span class="stat-lbl">Forecast Horizon</span></div>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="large")
    cards = [
        ("📈","Forecasting",
         "Predict future registrations using SARIMA, XGBoost & Ensemble models with confidence intervals",
         "forecasting","hcard-blue"),
        ("📊","Past Statistics",
         "Explore historical trends, peak periods, seasonal patterns and year-on-year changes",
         "past_stats","hcard-teal"),
        ("⚖️","Comparison",
         "Compare any two makes, models or fuel types side by side — historical or forecast",
         "comparison","hcard-amber"),
    ]
    for col, (icon, title, desc, dest, cls) in zip([c1,c2,c3], cards):
        with col:
            st.markdown(f"""
            <div class="hcard {cls}">
              <span class="hcard-icon">{icon}</span>
              <h3>{title}</h3>
              <p>{desc}</p>
            </div>""", unsafe_allow_html=True)
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            if st.button(f"Open {title}", key=f"h_{dest}", type="primary", use_container_width=True):
                st.session_state.page = dest; st.rerun()

    st.markdown("""
    <div class="footer">
      Data: UK Government Vehicle Licensing Statistics (VEH0120) &nbsp;·&nbsp;
      Reviews: Edmunds Consumer Dataset &nbsp;·&nbsp; University of Greenwich FYP 2025
    </div>""", unsafe_allow_html=True)


# =========================================================
# PAGE: FORECASTING
# =========================================================

def page_forecasting(df_sales, reviews_agg):
    st.markdown('<div class="inner-bg"></div>', unsafe_allow_html=True)
    autosim_logo(page="Forecasting")
    back_btn()
    page_hero("📈 Sales Forecasting",
              "Select a vehicle, choose your forecast horizon and run the models.")

    # ── Filter card ──────────────────────────────────────
    st.markdown('<div class="filter-card"><p class="filter-card-title">⚙️ Configure Your Forecast</p>', unsafe_allow_html=True)
    dataset_mode = dataset_selector("f_")
    st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
    make, gen_model, fuel = filter_vehicle(df_sales, "f_")
    to_year, to_month = filter_forecast_until(df_sales, "f_")

    run_col, _ = st.columns([2, 6])
    with run_col:
        run_btn = st.button("🚀 Run Forecast", type="primary",
                            disabled=(make is None), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if make is None:
        st.info("Select at least a **Make** above to begin.")
        return
    if not run_btn and "forecast_output" not in st.session_state:
        return

    if run_btn:
        mode = "with_reviews" if "Reviews" in dataset_mode else "original"
        with st.spinner("Loading data…"):
            try:
                min_yr, _ = get_year_range(df_sales)
                ts = reshape_to_timeseries(df_sales, body_type="Cars",
                                           make=make, gen_model=gen_model,
                                           fuel=fuel, from_year=min_yr, to_year=None)
                rev_q, _ = build_quarterly_review_features_auto(
                    reviews_agg, make=make, gen_model_text=gen_model)
                combined = build_combined_sales_reviews(ts, rev_q)
            except Exception as e:
                st.error(f"Data error: {e}"); return
        fsteps = steps_from_target(ts.index[-1], to_year, to_month)
        with st.spinner("Running models… (under 20 seconds)"):
            try:
                output = run_fast_pipeline(ts, combined, make=make,
                                           gen_model_text=gen_model or f"All {make} Models",
                                           mode=mode, steps=fsteps, test_periods=8)
                st.session_state.update({
                    "forecast_output": output, "forecast_ts": ts,
                    "forecast_combined": combined,
                    "forecast_make": make,
                    "forecast_model": gen_model or f"All {make} Models",
                })
            except Exception as e:
                st.error(f"Model error: {e}"); return

    if "forecast_output" not in st.session_state:
        return

    output   = st.session_state.forecast_output
    ts       = st.session_state.forecast_ts
    make_lbl = st.session_state.forecast_make
    mdl_lbl  = st.session_state.forecast_model
    ft       = output["forecast_table"]

    st.markdown("---")
    section(f"Results — {make_lbl} · {mdl_lbl}", "📊")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Model",        output["best_model"])
    k2.metric("Reviews Used",      "✓ Yes" if output["review_used"] else "✗ No")
    k3.metric("Historical Qtrs",   len(ts))
    k4.metric("Forecast Quarters", len(ft))

    section("Forecast Chart", "📈")
    st.plotly_chart(plot_forecast(ts, ft, f"{make_lbl} — {mdl_lbl}"), use_container_width=True)

    section("Forecast Table", "📋")
    show = ["Quarter","SARIMA","XGBoost_Direct","Ensemble"]
    if "SARIMAX_neutral" in ft.columns:
        show += ["SARIMAX_neutral","SARIMAX_high","SARIMAX_low","XGBoost_Direct_Reviews"]
    show = [c for c in show if c in ft.columns]
    st.dataframe(ft[show].style.format({c:"{:,}" for c in show if c!="Quarter"}),
                 use_container_width=True, hide_index=True)

    section("Annual Totals (Ensemble)", "📅")
    ann = ft.groupby("Year")["Ensemble"].sum().reset_index()
    ann.columns = ["Year","Projected Registrations"]
    ann["Projected Registrations"] = ann["Projected Registrations"].apply(lambda x: f"{x:,}")
    st.dataframe(ann, use_container_width=True, hide_index=True)

    section("Model Performance (Backtest)", "🎯")
    perf = pd.DataFrame([{
        "Model": n, "MAPE (%)": round(r["mape"],2),
        "MAE": f"{r['mae']:,.0f}", "RMSE": f"{r['rmse']:,.0f}",
        "Uses Reviews": "✓" if "review" in n.lower() or n=="SARIMAX" else ""
    } for n,r in output["results"].items()]).sort_values("MAPE (%)")
    st.dataframe(perf, use_container_width=True, hide_index=True)

    if output.get("insights"):
        ins = output["insights"]
        section("Sentiment Analysis", "💬")
        s1,s2,s3,s4 = st.columns(4)
        s1.metric("Sentiment",  f"{ins['sentiment_emoji']} {ins['sentiment_label']}")
        s2.metric("Score",      f"{ins['overall_sentiment']:+.3f}")
        s3.metric("Trend",      ins["sentiment_trend"])
        s4.metric("Avg Rating", f"{ins['avg_rating']:.1f}/5" if ins.get("avg_rating") else "N/A")
        sf = plot_sentiment(ins)
        if sf: st.plotly_chart(sf, use_container_width=True)

    st.markdown("---")
    st.download_button("⬇️ Download Forecast CSV",
                       ft.to_csv(index=False).encode(), "forecast.csv", "text/csv")


# =========================================================
# PAGE: PAST STATISTICS
# =========================================================

def page_past_stats(df_sales, reviews_agg):
    st.markdown('<div class="inner-bg"></div>', unsafe_allow_html=True)
    autosim_logo(page="Past Statistics")
    back_btn()
    page_hero("📊 Past Statistics",
              "Explore historical registration data for any make, model or fuel type.")

    st.markdown('<div class="filter-card"><p class="filter-card-title">⚙️ Configure Your Query</p>', unsafe_allow_html=True)
    dataset_mode = dataset_selector("ps_")
    st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
    make, gen_model, fuel = filter_vehicle(df_sales, "ps_")
    from_yr, from_mo, to_yr, to_mo = filter_date_range(df_sales, "ps_")

    run_col, _ = st.columns([2, 6])
    with run_col:
        run_btn = st.button("📊 Load Statistics", type="primary",
                            disabled=(make is None), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if make is None:
        st.info("Select at least a **Make** above to begin.")
        return
    if not run_btn and "past_output" not in st.session_state:
        return

    if run_btn:
        with st.spinner("Loading data…"):
            try:
                ts = reshape_to_timeseries(df_sales, body_type="Cars",
                                           make=make, gen_model=gen_model,
                                           fuel=fuel, from_year=from_yr, to_year=to_yr)
                ts = ts[(ts.index >= pd.Timestamp(from_yr, from_mo, 1)) &
                        (ts.index <= pd.Timestamp(to_yr, to_mo, 1))]
                if ts.empty:
                    st.error("No data found for the selected filters and date range."); return
                summary, df_chart = compute_past_statistics(ts)
                rev_q, _ = build_quarterly_review_features_auto(
                    reviews_agg, make=make, gen_model_text=gen_model)
                combined = build_combined_sales_reviews(ts, rev_q)
                insights = None
                if "Reviews" in dataset_mode:
                    insights = analyse_sentiment_trends(
                        combined, make, gen_model or f"All {make} Models")
                st.session_state.update({
                    "past_output": (summary, df_chart, ts, insights),
                    "past_make": make,
                    "past_model": gen_model or f"All {make} Models",
                })
            except Exception as e:
                st.error(f"Data error: {e}"); return

    if "past_output" not in st.session_state:
        return

    summary, df_chart, ts, insights = st.session_state.past_output
    make_lbl = st.session_state.past_make
    mdl_lbl  = st.session_state.past_model

    st.markdown("---")
    section(f"Results — {make_lbl} · {mdl_lbl}", "📊")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Registrations", f"{summary['total']:,}")
    k2.metric("Quarterly Average",   f"{summary['mean']:,.0f}")
    k3.metric("Peak Quarter",        summary["max_qtr"], f"{summary['max']:,}")
    k4.metric("Lowest Quarter",      summary["min_qtr"], f"{summary['min']:,}")
    k5, k6 = st.columns(2)
    k5.metric("Overall Trend",     summary["trend"])
    k6.metric("Quarters Analysed", summary["n_quarters"])

    section("Registration History", "📈")
    st.plotly_chart(plot_historical(ts, f"{make_lbl} — {mdl_lbl}"), use_container_width=True)

    with st.expander("📋 View Full Quarterly Data"):
        st.dataframe(
            df_chart[["Quarter_str","Registrations"]].rename(
                columns={"Quarter_str":"Quarter"}).style.format({"Registrations":"{:,}"}),
            use_container_width=True, hide_index=True)

    if insights and "error" not in insights:
        section("Sentiment Analysis", "💬")
        s1,s2,s3,s4 = st.columns(4)
        s1.metric("Sentiment",     f"{insights['sentiment_emoji']} {insights['sentiment_label']}")
        s2.metric("Score",         f"{insights['overall_sentiment']:+.3f}")
        s3.metric("Trend",         insights["sentiment_trend"])
        s4.metric("Total Reviews", f"{insights['total_reviews']:,}")
        sf = plot_sentiment(insights)
        if sf: st.plotly_chart(sf, use_container_width=True)

    st.markdown("---")
    st.download_button("⬇️ Download Data CSV",
                       df_chart[["Quarter_str","Registrations"]].to_csv(index=False).encode(),
                       "past_statistics.csv", "text/csv")


# =========================================================
# PAGE: COMPARISON
# =========================================================

def page_comparison(df_sales, reviews_agg):
    st.markdown('<div class="inner-bg"></div>', unsafe_allow_html=True)
    autosim_logo(page="Comparison")
    back_btn()
    page_hero("⚖️ Comparison", "Compare two vehicle selections side by side.")

    # ── Sub-mode chooser ──────────────────────────────────
    if "comparison_mode" not in st.session_state:
        ca, cb = st.columns(2, gap="large")
        with ca:
            st.markdown("""
            <div class="hcard hcard-blue">
              <span class="hcard-icon">📈</span>
              <h3>Forecast Comparison</h3>
              <p>Compare future predictions for two different makes or models</p>
            </div>""", unsafe_allow_html=True)
            st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
            if st.button("Compare Forecasts", type="primary", use_container_width=True, key="cmp_f"):
                st.session_state.comparison_mode = "forecasting"; st.rerun()
        with cb:
            st.markdown("""
            <div class="hcard hcard-teal">
              <span class="hcard-icon">📊</span>
              <h3>Past Stats Comparison</h3>
              <p>Compare historical registration trends and statistics side by side</p>
            </div>""", unsafe_allow_html=True)
            st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
            if st.button("Compare Past Stats", type="primary", use_container_width=True, key="cmp_p"):
                st.session_state.comparison_mode = "past_stats"; st.rerun()
        return

    cmode = st.session_state.comparison_mode
    if st.button("← Back to Comparison Menu", key="cmp_menu_back"):
        for k in ["comparison_mode","comparison_output"]:
            st.session_state.pop(k, None)
        st.rerun()

    future   = (cmode == "forecasting")
    mode_lbl = "Forecast" if future else "Past Statistics"
    st.markdown(f"<p style='color:{P_MUTED};font-size:0.92rem;margin-bottom:1rem;'>"
                f"{mode_lbl} Comparison — configure both selections then click Run.</p>",
                unsafe_allow_html=True)

    # ── Dataset selector ─────────────────────────────────
    st.markdown('<div class="filter-card"><p class="filter-card-title">⚙️ Dataset</p>', unsafe_allow_html=True)
    dataset_mode = dataset_selector("cmp_")
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Two filter panels ─────────────────────────────────
    left_col, gap_col, right_col = st.columns([10, 0.3, 10])

    with left_col:
        st.markdown(f'<div class="panel-a"><h4>🔵 Selection A</h4></div>', unsafe_allow_html=True)
        make_l, gm_l, fuel_l = filter_vehicle(df_sales, "cmp_l_", ncols=3)
        if future:
            to_yr_l, to_mo_l = filter_forecast_until(df_sales, "cmp_l_")
            from_yr_l = from_mo_l = None
        else:
            from_yr_l, from_mo_l, to_yr_l, to_mo_l = filter_date_range(df_sales, "cmp_l_")

    with gap_col:
        st.markdown("<div style='border-left:1px solid #E2E8F0;height:300px;margin:0 auto;width:1px'></div>",
                    unsafe_allow_html=True)

    with right_col:
        st.markdown(f'<div class="panel-b"><h4>🔴 Selection B</h4></div>', unsafe_allow_html=True)
        make_r, gm_r, fuel_r = filter_vehicle(df_sales, "cmp_r_", ncols=3)
        if future:
            to_yr_r, to_mo_r = filter_forecast_until(df_sales, "cmp_r_")
            from_yr_r = from_mo_r = None
        else:
            from_yr_r, from_mo_r, to_yr_r, to_mo_r = filter_date_range(df_sales, "cmp_r_")

    st.markdown("---")
    can_run = make_l is not None and make_r is not None
    if not can_run:
        st.info("Select a Make for both Selection A and Selection B.")
    run_btn = st.button("▶️ Run Comparison", type="primary", disabled=not can_run)

    if run_btn and can_run:
        mode = "with_reviews" if "Reviews" in dataset_mode else "original"
        min_yr, _ = get_year_range(df_sales)
        with st.spinner("Loading data…"):
            try:
                ts_l = reshape_to_timeseries(df_sales, body_type="Cars",
                                             make=make_l, gen_model=gm_l, fuel=fuel_l,
                                             from_year=min_yr if future else from_yr_l,
                                             to_year=None if future else to_yr_l)
                ts_r = reshape_to_timeseries(df_sales, body_type="Cars",
                                             make=make_r, gen_model=gm_r, fuel=fuel_r,
                                             from_year=min_yr if future else from_yr_r,
                                             to_year=None if future else to_yr_r)
                if not future:
                    ts_l = ts_l[(ts_l.index >= pd.Timestamp(from_yr_l, from_mo_l, 1)) &
                                (ts_l.index <= pd.Timestamp(to_yr_l, to_mo_l, 1))]
                    ts_r = ts_r[(ts_r.index >= pd.Timestamp(from_yr_r, from_mo_r, 1)) &
                                (ts_r.index <= pd.Timestamp(to_yr_r, to_mo_r, 1))]
                rev_l,_ = build_quarterly_review_features_auto(reviews_agg, make=make_l, gen_model_text=gm_l)
                rev_r,_ = build_quarterly_review_features_auto(reviews_agg, make=make_r, gen_model_text=gm_r)
                comb_l = build_combined_sales_reviews(ts_l, rev_l)
                comb_r = build_combined_sales_reviews(ts_r, rev_r)
            except Exception as e:
                st.error(f"Data error: {e}"); return

        lbl_l = f"{make_l} {gm_l or ''} {fuel_l or ''}".strip()
        lbl_r = f"{make_r} {gm_r or ''} {fuel_r or ''}".strip()

        if cmode == "forecasting":
            with st.spinner("Running models for both selections (under 30 seconds)…"):
                try:
                    steps_l = steps_from_target(ts_l.index[-1], to_yr_l, to_mo_l)
                    steps_r = steps_from_target(ts_r.index[-1], to_yr_r, to_mo_r)
                    out_l = run_fast_pipeline(ts_l, comb_l, make=make_l,
                                              gen_model_text=gm_l or f"All {make_l}",
                                              mode=mode, steps=steps_l, test_periods=8)
                    out_r = run_fast_pipeline(ts_r, comb_r, make=make_r,
                                              gen_model_text=gm_r or f"All {make_r}",
                                              mode=mode, steps=steps_r, test_periods=8)
                    st.session_state.comparison_output = {
                        "mode":"forecasting","ts_l":ts_l,"ts_r":ts_r,
                        "out_l":out_l,"out_r":out_r,"lbl_l":lbl_l,"lbl_r":lbl_r}
                except Exception as e:
                    st.error(f"Model error: {e}"); return
        else:
            sum_l, df_l = compute_past_statistics(ts_l)
            sum_r, df_r = compute_past_statistics(ts_r)
            st.session_state.comparison_output = {
                "mode":"past_stats","ts_l":ts_l,"ts_r":ts_r,
                "sum_l":sum_l,"sum_r":sum_r,"df_l":df_l,"df_r":df_r,
                "lbl_l":lbl_l,"lbl_r":lbl_r}

    if "comparison_output" not in st.session_state:
        return
    co = st.session_state.comparison_output
    if co["mode"] != cmode:
        return

    lbl_l, lbl_r = co["lbl_l"], co["lbl_r"]
    st.markdown("---")

    if cmode == "forecasting":
        out_l, out_r = co["out_l"], co["out_r"]
        ts_l,  ts_r  = co["ts_l"],  co["ts_r"]

        section("Historical + Forecast Overlay", "📈")
        st.plotly_chart(plot_comparison(ts_l, ts_r, lbl_l, lbl_r,
                                        "Registration History — Side by Side"),
                        use_container_width=True)

        section("Model Performance", "🎯")
        ml, mr = st.columns(2)
        with ml:
            st.markdown(f'<div class="panel-a"><h4>🔵 {lbl_l}</h4></div>', unsafe_allow_html=True)
            st.metric("Best Model", out_l["best_model"])
            pdf_l = pd.DataFrame([{"Model":n,"MAPE (%)":round(r["mape"],2)}
                                   for n,r in out_l["results"].items()]).sort_values("MAPE (%)")
            st.dataframe(pdf_l, use_container_width=True, hide_index=True)
        with mr:
            st.markdown(f'<div class="panel-b"><h4>🔴 {lbl_r}</h4></div>', unsafe_allow_html=True)
            st.metric("Best Model", out_r["best_model"])
            pdf_r = pd.DataFrame([{"Model":n,"MAPE (%)":round(r["mape"],2)}
                                   for n,r in out_r["results"].items()]).sort_values("MAPE (%)")
            st.dataframe(pdf_r, use_container_width=True, hide_index=True)

        section("Forecast Tables", "📋")
        fl, fr = st.columns(2)
        base = ["Quarter","SARIMA","XGBoost_Direct","Ensemble"]
        with fl:
            st.markdown(f'<div class="panel-a"><h4>🔵 {lbl_l}</h4></div>', unsafe_allow_html=True)
            cl = [c for c in base if c in out_l["forecast_table"].columns]
            st.dataframe(out_l["forecast_table"][cl].style.format(
                {c:"{:,}" for c in cl if c!="Quarter"}), use_container_width=True, hide_index=True)
        with fr:
            st.markdown(f'<div class="panel-b"><h4>🔴 {lbl_r}</h4></div>', unsafe_allow_html=True)
            cr = [c for c in base if c in out_r["forecast_table"].columns]
            st.dataframe(out_r["forecast_table"][cr].style.format(
                {c:"{:,}" for c in cr if c!="Quarter"}), use_container_width=True, hide_index=True)

        st.markdown("---")
        d1, d2 = st.columns(2)
        d1.download_button(f"⬇️ Download {lbl_l}", out_l["forecast_table"].to_csv(index=False).encode(), "forecast_A.csv","text/csv")
        d2.download_button(f"⬇️ Download {lbl_r}", out_r["forecast_table"].to_csv(index=False).encode(), "forecast_B.csv","text/csv")

    else:
        ts_l,ts_r   = co["ts_l"],co["ts_r"]
        sum_l,sum_r = co["sum_l"],co["sum_r"]
        df_l,df_r   = co["df_l"],co["df_r"]

        section("Historical Comparison Chart", "📈")
        st.plotly_chart(plot_comparison(ts_l, ts_r, lbl_l, lbl_r,
                                        "Registration History — Side by Side"),
                        use_container_width=True)

        section("Summary Statistics", "📊")
        ml, mr = st.columns(2)
        with ml:
            st.markdown(f'<div class="panel-a"><h4>🔵 {lbl_l}</h4></div>', unsafe_allow_html=True)
            st.metric("Total Registrations", f"{sum_l['total']:,}")
            st.metric("Quarterly Average",   f"{sum_l['mean']:,.0f}")
            st.metric("Peak Quarter",        sum_l["max_qtr"], f"{sum_l['max']:,}")
            st.metric("Lowest Quarter",      sum_l["min_qtr"], f"{sum_l['min']:,}")
            st.metric("Overall Trend",       sum_l["trend"])
        with mr:
            st.markdown(f'<div class="panel-b"><h4>🔴 {lbl_r}</h4></div>', unsafe_allow_html=True)
            st.metric("Total Registrations", f"{sum_r['total']:,}")
            st.metric("Quarterly Average",   f"{sum_r['mean']:,.0f}")
            st.metric("Peak Quarter",        sum_r["max_qtr"], f"{sum_r['max']:,}")
            st.metric("Lowest Quarter",      sum_r["min_qtr"], f"{sum_r['min']:,}")
            st.metric("Overall Trend",       sum_r["trend"])

        section("Quarterly Data", "📋")
        tl, tr = st.columns(2)
        with tl:
            st.markdown(f'<div class="panel-a"><h4>🔵 {lbl_l}</h4></div>', unsafe_allow_html=True)
            st.dataframe(df_l[["Quarter_str","Registrations"]].rename(
                columns={"Quarter_str":"Quarter"}).style.format({"Registrations":"{:,}"}),
                use_container_width=True, hide_index=True)
        with tr:
            st.markdown(f'<div class="panel-b"><h4>🔴 {lbl_r}</h4></div>', unsafe_allow_html=True)
            st.dataframe(df_r[["Quarter_str","Registrations"]].rename(
                columns={"Quarter_str":"Quarter"}).style.format({"Registrations":"{:,}"}),
                use_container_width=True, hide_index=True)

        st.markdown("---")
        d1, d2 = st.columns(2)
        d1.download_button(f"⬇️ Download {lbl_l}", df_l[["Quarter_str","Registrations"]].to_csv(index=False).encode(), "past_A.csv","text/csv")
        d2.download_button(f"⬇️ Download {lbl_r}", df_r[["Quarter_str","Registrations"]].to_csv(index=False).encode(), "past_B.csv","text/csv")


# =========================================================
# ROUTER
# =========================================================

def main():
    if "page" not in st.session_state:
        st.session_state.page = "home"
    try:
        df_sales    = load_sales_data()
        reviews_agg = load_review_data()
    except FileNotFoundError as e:
        st.error(f"❌ Dataset not found: {e}\n\nMake sure both CSV files are in the same folder as app.py.")
        st.stop()
    p = st.session_state.page
    if   p == "home":        page_home()
    elif p == "forecasting": page_forecasting(df_sales, reviews_agg)
    elif p == "past_stats":  page_past_stats(df_sales, reviews_agg)
    elif p == "comparison":  page_comparison(df_sales, reviews_agg)

if __name__ == "__main__":
    main()