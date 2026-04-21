"""
generate_data_chapter_figures.py  — DYNAMIC VERSION
=====================================================
Run from your AutoSim project root:

    python generate_data_chapter_figures.py

Zero hardcoding. Discovers makes, fuel types, column names,
and review structure directly from your actual files.

Saves to:  report_figures/data_chapter/
"""

import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

OUT = "report_figures/data_chapter"
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import (
    reshape_to_timeseries,
    load_and_process_reviews,
    build_combined_sales_reviews,
)

plt.rcParams.update({
    "figure.facecolor": "#FAFCFF",
    "axes.facecolor":   "#FFFFFF",
    "axes.edgecolor":   "#E2E8F0",
    "axes.grid":        True,
    "grid.color":       "#E2E8F0",
    "grid.linewidth":   0.8,
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.titlesize":   13,
    "axes.titleweight": "bold",
    "axes.labelsize":   11,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "lines.linewidth":  2,
})

BLUE   = "#1D4ED8"
GREEN  = "#16A34A"
RED    = "#DC2626"
AMBER  = "#D97706"
PURPLE = "#7C3AED"
TEAL   = "#0F766E"
DARK   = "#1E293B"
LIGHT  = "#94A3B8"
PAL    = [BLUE, GREEN, RED, AMBER, PURPLE, TEAL,
          "#0891B2", "#BE185D", "#15803D", "#92400E"]

def fmt_k(x, _):
    if abs(x) >= 1000:
        return f"{x/1000:.0f}k"
    return str(int(x))

def find_col(df, candidates):
    cl = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in cl:
            return cl[c.lower()]
    return None

# ── Load datasets ─────────────────────────────────────────────
print("Loading datasets...")
df_veh = pd.read_csv("df_VEH0120_GB.csv", low_memory=False)
df_rev = load_and_process_reviews("Review.csv")
print(f"  VEH0120:  {df_veh.shape[0]:,} rows")
print(f"  Reviews:  {df_rev.shape[0]:,} reviews")

# ── Discover column names ─────────────────────────────────────
MAKE_COL   = find_col(df_veh, ["Make","make","MAKE"])
FUEL_COL   = find_col(df_veh, ["Fuel","fuel","FUEL","FuelType"])
BODY_COL   = find_col(df_veh, ["BodyType","bodytype","Body","body_type"])
REV_MAKE   = find_col(df_rev, ["make","Make","MAKE","vehicle_make"])
REV_DATE   = find_col(df_rev, ["date","Date","DATE","review_date"])
REV_POL    = find_col(df_rev, ["polarity","Polarity","sentiment","compound"])
REV_RAT    = find_col(df_rev, ["rating","Rating","stars","Stars","score"])

fuel_types  = df_veh[FUEL_COL].dropna().unique().tolist() if FUEL_COL else []
body_types  = df_veh[BODY_COL].dropna().unique().tolist() if BODY_COL else []
CARS_BODY   = next((b for b in body_types if "car" in str(b).lower()),
                   body_types[0] if body_types else None)

print(f"  Cars body: '{CARS_BODY}'  |  Fuels: {fuel_types}")

# ── Top makes by total registrations ─────────────────────────
def get_top_makes(n=6):
    try:
        q_cols = [c for c in df_veh.columns
                  if str(c).strip()[:4].isdigit()]
        if not q_cols:
            return df_veh[MAKE_COL].value_counts().head(n).index.tolist()
        return (df_veh.groupby(MAKE_COL)[q_cols]
                .sum().sum(axis=1)
                .sort_values(ascending=False)
                .head(n).index.tolist())
    except Exception:
        return df_veh[MAKE_COL].dropna().unique()[:n].tolist()

TOP_MAKES = get_top_makes(6)
print(f"  Top makes: {TOP_MAKES}")

def safe_reshape(make, gen_model=None, fuel=None, min_len=12):
    try:
        kwargs = {"body_type": CARS_BODY, "make": make}
        if gen_model:
            kwargs["gen_model"] = gen_model
        if fuel:
            kwargs["fuel"] = fuel
        s = reshape_to_timeseries(df_veh, **kwargs).dropna()
        return s if len(s) >= min_len else None
    except Exception:
        return None


def fig3_1():
    print("\nFig 3.1 — Time Series...")
    found = [(m, safe_reshape(m)) for m in TOP_MAKES]
    found = [(m, s) for m, s in found if s is not None]
    if not found:
        print("  Skipped."); return
    found.sort(key=lambda x: len(x[1]), reverse=True)
    pair = [found[0], found[min(1, len(found)-1)]]

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    fig.suptitle("Figure 3.1 — VEH0120 Registration Time Series After Reshaping",
                 fontsize=14, fontweight="bold", color=DARK, y=1.01)

    for ax, (make, s), col in zip(axes, pair, [BLUE, GREEN]):
        ax.plot(s.index, s.values, color=col, linewidth=1.8, alpha=0.9)
        ax.fill_between(s.index, s.values, alpha=0.08, color=col)
        s2020 = s[s.index.year == 2020]
        if len(s2020) > 0:
            mi, mv = s2020.idxmin(), s2020.min()
            ax.annotate("2020 COVID-19\nlockdown",
                        xy=(mi, mv),
                        xytext=(mi + pd.DateOffset(years=2), mv + s.std()*0.6),
                        arrowprops=dict(arrowstyle="->", color=RED, lw=1.5),
                        fontsize=9, color=RED,
                        bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor="#FFE4E6", edgecolor=RED, alpha=0.9))
        ax.set_title(f"{make.title()} — All Models  ({len(s)} quarters)",
                     fontsize=11, color=DARK)
        ax.set_ylabel("Registrations")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
    axes[-1].set_xlabel("Quarter")
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig3_1_timeseries.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved.")


def fig3_2():
    print("Fig 3.2 — Seasonal Decomposition...")
    from statsmodels.tsa.seasonal import seasonal_decompose
    series, chosen = None, None
    for m in TOP_MAKES:
        s = safe_reshape(m, min_len=20)
        if s is not None and (series is None or len(s) > len(series)):
            series, chosen = s, m
    if series is None:
        print("  Skipped."); return

    result = seasonal_decompose(series, model="additive", period=4)
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f"Figure 3.2 — Seasonal Decomposition: {chosen.title()}",
                 fontsize=14, fontweight="bold", color=DARK, y=1.01)

    for ax, (data, col, title, note) in zip(axes, [
        (result.observed,  BLUE,  "Original  y(t)",
         "Raw quarterly registrations"),
        (result.trend,     GREEN, "Trend  T(t)",
         "Long-run direction"),
        (result.seasonal,  AMBER, "Seasonal  S(t)",
         "Repeating Q1/Q3 peaks — plate change system"),
        (result.resid,     RED,   "Residual  R(t)",
         "Irregular variation after decomposition"),
    ]):
        ax.plot(data.index, data.values, color=col, linewidth=1.8)
        ax.fill_between(data.index, data.values, alpha=0.1, color=col)
        ax.set_ylabel(title, fontsize=10, color=col, fontweight="bold")
        ax.text(0.99, 0.92, note, transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color=LIGHT, style="italic")
        ax.axhline(0, color="#CBD5E1", linewidth=0.8, linestyle="--")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
    axes[-1].set_xlabel("Quarter")
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig3_2_decomposition.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved.")


def fig3_3():
    print("Fig 3.3 — Multi-Make Comparison...")
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.suptitle("Figure 3.3 — Quarterly Registrations: Top Vehicle Makes",
                 fontsize=13, fontweight="bold", color=DARK)
    plotted = 0
    for m, col in zip(TOP_MAKES, PAL):
        s = safe_reshape(m)
        if s is not None:
            ax.plot(s.index, s.values, color=col,
                    linewidth=1.6, alpha=0.85, label=m.title())
            plotted += 1
    if plotted == 0:
        print("  Skipped."); return
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Registrations")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
    ax.legend(fontsize=10, framealpha=0.9, loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig3_3_make_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved.")


def fig3_4():
    print("Fig 3.4 — Fuel Breakdown...")
    top_make = TOP_MAKES[0] if TOP_MAKES else None
    if not top_make:
        print("  Skipped."); return

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.suptitle(f"Figure 3.4 — Fuel Type Trends: {top_make.title()}",
                 fontsize=13, fontweight="bold", color=DARK)
    plotted = 0
    for fuel, col in zip(fuel_types, PAL):
        try:
            s = reshape_to_timeseries(
                df_veh, body_type=CARS_BODY,
                make=top_make, fuel=fuel
            ).dropna()
            if len(s) >= 8 and s.sum() > 0:
                ax.plot(s.index, s.values, color=col,
                        linewidth=1.8, label=str(fuel), alpha=0.9)
                plotted += 1
        except Exception:
            continue
    if plotted == 0:
        s = safe_reshape(top_make)
        if s is not None:
            ax.plot(s.index, s.values, color=BLUE,
                    linewidth=1.8, label="All Fuels")
            plotted = 1
    if plotted == 0:
        print("  Skipped."); return
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Registrations")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
    ax.legend(fontsize=10, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig3_4_fuel_breakdown.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved.")


def fig3_5():
    print("Fig 3.5 — Sentiment Distribution...")
    if REV_POL is None:
        print("  No polarity column — skipped."); return
    scores = df_rev[REV_POL].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Figure 3.5 — VADER Polarity Distribution",
                 fontsize=13, fontweight="bold", color=DARK)

    n_bins = 30
    counts, bin_edges = np.histogram(scores, bins=n_bins)
    bin_centres = (bin_edges[:-1] + bin_edges[1:]) / 2
    bar_colors = ["#DC2626" if bc < -0.3 else
                  "#F97316" if bc < 0.0 else
                  "#EAB308" if bc < 0.3 else
                  "#16A34A" for bc in bin_centres]

    axes[0].bar(bin_centres, counts,
                width=(bin_edges[1]-bin_edges[0])*0.9,
                color=bar_colors, edgecolor="#FFFFFF", linewidth=0.5)
    axes[0].axvline(x=0, color=DARK, linewidth=1.5,
                    linestyle="--", label="Neutral (0)")
    axes[0].axvline(x=scores.mean(), color=BLUE, linewidth=1.5,
                    linestyle="-.", label=f"Mean = {scores.mean():.3f}")
    axes[0].set_xlabel("VADER Polarity Score")
    axes[0].set_ylabel("Number of Reviews")
    axes[0].set_title("Overall Distribution")
    axes[0].legend(fontsize=9)
    axes[0].text(0.03, 0.96,
                 f"n = {len(scores):,}\nMean = {scores.mean():.3f}\n"
                 f"Median = {scores.median():.3f}\nStd = {scores.std():.3f}",
                 transform=axes[0].transAxes, va="top", fontsize=9,
                 bbox=dict(boxstyle="round", facecolor="#F8FAFC",
                           edgecolor="#CBD5E1"))

    if REV_RAT is not None:
        ratings = sorted(df_rev[REV_RAT].dropna().unique())
        groups  = [(r, df_rev[df_rev[REV_RAT]==r][REV_POL].dropna())
                   for r in ratings]
        groups  = [(r, g) for r, g in groups if len(g) > 0]
        if groups:
            labels2 = [f"{int(r)}★" for r, _ in groups]
            data2   = [g for _, g in groups]
            bp = axes[1].boxplot(data2, labels=labels2, patch_artist=True,
                                 medianprops=dict(color=DARK, linewidth=2))
            for patch, col in zip(bp["boxes"],
                                  [RED, AMBER, "#EAB308", TEAL, GREEN]):
                patch.set_facecolor(col)
                patch.set_alpha(0.6)
            axes[1].set_xlabel("Star Rating")
            axes[1].set_ylabel("VADER Polarity Score")
            axes[1].set_title("Polarity by Star Rating")
            axes[1].axhline(0, color="#CBD5E1",
                            linewidth=0.8, linestyle="--")
    else:
        axes[1].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{OUT}/fig3_5_sentiment_dist.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved.")


def fig3_6():
    print("Fig 3.6 — Review Coverage...")
    if REV_MAKE is None or REV_DATE is None:
        print("  Missing columns — skipped."); return
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.suptitle("Figure 3.6 — Quarterly Review Count by Vehicle Make",
                 fontsize=13, fontweight="bold", color=DARK)

    top_rev = df_rev[REV_MAKE].value_counts().head(6).index.tolist()
    df_copy = df_rev.copy()
    df_copy[REV_DATE] = pd.to_datetime(df_copy[REV_DATE], errors="coerce")
    df_copy = df_copy.dropna(subset=[REV_DATE])
    df_copy["Quarter"] = df_copy[REV_DATE].dt.to_period("Q")

    plotted = 0
    for make, col in zip(top_rev, PAL):
        sub = df_copy[df_copy[REV_MAKE] == make]
        if len(sub) < 5: continue
        q = sub.groupby("Quarter").size()
        q.index = q.index.to_timestamp()
        ax.plot(q.index, q.values, color=col, linewidth=1.8,
                marker="o", markersize=3, alpha=0.8, label=str(make))
        plotted += 1

    if plotted == 0:
        print("  Skipped."); return
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Number of Reviews")
    ax.legend(fontsize=9, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig3_6_review_coverage.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved.")


def fig3_7():
    print("Fig 3.7 — Sentiment vs Sales Scatter...")
    candidates = [m for m in TOP_MAKES if safe_reshape(m) is not None][:3]
    if not candidates:
        print("  Skipped."); return

    n = len(candidates)
    fig, axes = plt.subplots(1, n, figsize=(6*n, 5))
    if n == 1: axes = [axes]
    fig.suptitle("Figure 3.7 — Sentiment Score vs Quarterly Registrations",
                 fontsize=13, fontweight="bold", color=DARK)

    for ax, make, col in zip(axes, candidates, PAL):
        try:
            series = safe_reshape(make)
            if series is None:
                ax.set_visible(False); continue

            combined = build_combined_sales_reviews(
                series, df_rev, make=make, gen_model_text=""
            )
            if combined is None:
                ax.text(0.5, 0.5, "No sentiment\ndata",
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=11, color=LIGHT)
                ax.set_title(make.title()); continue

            sent_col  = next((c for c in ["avg_sentiment","sentiment",
                                           "polarity","compound"]
                              if c in combined.columns), None)
            sales_col = next((c for c in ["sales","Registrations",
                                           "registrations","count"]
                              if c in combined.columns), None)

            if sent_col is None or sales_col is None:
                ax.text(0.5, 0.5, "Columns\nnot found",
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=10, color=LIGHT)
                ax.set_title(make.title()); continue

            df_p = combined[[sales_col, sent_col]].dropna()
            df_p = df_p[df_p[sent_col] != 0]

            if len(df_p) < 5:
                ax.text(0.5, 0.5, f"Only {len(df_p)} pts",
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=10, color=LIGHT)
                ax.set_title(make.title()); continue

            sc = ax.scatter(df_p[sent_col], df_p[sales_col],
                            c=df_p.index.year, cmap="Blues",
                            s=60, edgecolors="white",
                            linewidths=0.6, zorder=5, alpha=0.85)
            plt.colorbar(sc, ax=ax, label="Year")

            z = np.polyfit(df_p[sent_col], df_p[sales_col], 1)
            xl = np.linspace(df_p[sent_col].min(),
                             df_p[sent_col].max(), 100)
            ax.plot(xl, np.poly1d(z)(xl), color=RED,
                    linewidth=1.8, linestyle="--", zorder=4)

            r = df_p[sent_col].corr(df_p[sales_col])
            ax.text(0.97, 0.96, f"r = {r:.2f}\nn = {len(df_p)}",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=10, fontweight="bold",
                    bbox=dict(boxstyle="round", facecolor="#EDE9FE",
                              edgecolor=PURPLE, alpha=0.9), color=PURPLE)

            ax.set_title(make.title(), fontsize=11, color=DARK)
            ax.set_xlabel("Avg Sentiment Score")
            ax.set_ylabel("Registrations")
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))

        except Exception as e:
            print(f"  {make} failed: {e}")
            ax.set_title(make.title())

    plt.tight_layout()
    plt.savefig(f"{OUT}/fig3_7_sentiment_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved.")


def fig3_8():
    print("Fig 3.8 — Fuzzy Matching...")
    try:
        from rapidfuzz import fuzz
    except ImportError:
        print("  rapidfuzz not installed — skipped."); return

    try:
        from utils import normalize_text
        norm = normalize_text
    except Exception:
        def norm(s): return str(s).lower().strip()

    if MAKE_COL is None or REV_MAKE is None:
        print("  Missing make columns — skipped."); return

    makes_veh = df_veh[MAKE_COL].dropna().unique().tolist()
    makes_ed  = df_rev[REV_MAKE].dropna().unique().tolist()

    scores = []
    for m in makes_veh:
        best_e = max(makes_ed,
                     key=lambda e: fuzz.token_sort_ratio(norm(m), norm(e)))
        best_s = fuzz.token_sort_ratio(norm(m), norm(best_e))
        scores.append((m, best_e, best_s))

    THRESHOLD = 70
    matched   = [s for _, _, s in scores if s >= THRESHOLD]
    unmatched = [s for _, _, s in scores if s < THRESHOLD]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Figure 3.8 — RapidFuzz Similarity Score Distribution",
                 fontsize=13, fontweight="bold", color=DARK)

    axes[0].hist(unmatched, bins=15, range=(0,100),
                 color=RED, alpha=0.8, edgecolor="white",
                 label=f"No match ({len(unmatched)} makes)")
    axes[0].hist(matched, bins=15, range=(0,100),
                 color=GREEN, alpha=0.8, edgecolor="white",
                 label=f"Matched ({len(matched)} makes)")
    axes[0].axvline(x=THRESHOLD, color=BLUE, linewidth=2.5,
                    linestyle="--", label=f"Threshold = {THRESHOLD}")
    axes[0].set_xlabel("Similarity Score")
    axes[0].set_ylabel("Number of Vehicle Makes")
    axes[0].set_title("Score Distribution")
    axes[0].legend(fontsize=9, framealpha=0.9)

    axes[1].axis("off")
    top_m = sorted([(m,e,s) for m,e,s in scores if s >= THRESHOLD],
                   key=lambda x: x[2], reverse=True)[:5]
    top_u = sorted([(m,e,s) for m,e,s in scores if s < THRESHOLD],
                   key=lambda x: x[2], reverse=True)[:2]
    rows  = [[m[:20], e[:20], str(s), "Yes"] for m,e,s in top_m]
    rows += [[m[:20], "No match", str(s), "No"] for m,e,s in top_u]

    if rows:
        t = axes[1].table(
            cellText=rows,
            colLabels=["VEH0120 Name","Edmunds Match","Score","Match"],
            loc="center", cellLoc="left"
        )
        t.auto_set_font_size(False)
        t.set_fontsize(9)
        t.scale(1, 1.9)
        for (row, col), cell in t.get_celld().items():
            if row == 0:
                cell.set_facecolor("#1E293B")
                cell.set_text_props(color="white", fontweight="bold")
            elif row <= len(top_m):
                cell.set_facecolor("#FAFFFE" if row%2==0 else "#FFFFFF")
                if col == 3:
                    cell.set_facecolor("#DCFCE7")
                    cell.set_text_props(color="#166534", fontweight="bold")
            else:
                cell.set_facecolor("#FFF8F8")
                if col == 3:
                    cell.set_facecolor("#FFE4E6")
                    cell.set_text_props(color="#7F1D1D", fontweight="bold")
            cell.set_edgecolor("#E2E8F0")
    axes[1].set_title("Example Match Results",
                      fontsize=11, color=DARK, pad=20)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig3_8_fuzzy.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved.")


def fig3_9():
    print("Fig 3.9 — Year-on-Year Growth...")
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.suptitle("Figure 3.9 — Year-on-Year Registration Growth Rate",
                 fontsize=13, fontweight="bold", color=DARK)
    plotted = 0
    for m, col in zip(TOP_MAKES[:5], PAL):
        s = safe_reshape(m, min_len=8)
        if s is None: continue
        yoy = s.pct_change(periods=4).mul(100).dropna().clip(-80, 80)
        ax.plot(yoy.index, yoy.values, color=col,
                linewidth=1.6, alpha=0.85, label=m.title())
        plotted += 1
    if plotted == 0:
        print("  Skipped."); return
    ax.axhline(0, color=DARK, linewidth=1,
               linestyle="--", alpha=0.5, label="Zero growth")
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Year-on-Year Change (%)")
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x)}%"))
    ax.legend(fontsize=10, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig3_9_yoy_growth.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved.")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("Data Chapter Figures — Fully Dynamic Version")
    print("="*60)
    fig3_1()
    fig3_2()
    fig3_3()
    fig3_4()
    fig3_5()
    fig3_6()
    fig3_7()
    fig3_8()
    fig3_9()
    print("\n" + "="*60)
    print(f"All figures saved to: {OUT}/")
    print("="*60)
    print("\nPlacement guide:")
    print("  fig3_1_timeseries.png        -> Section 3.5.1")
    print("  fig3_2_decomposition.png     -> Section 3.5.2")
    print("  fig3_3_make_comparison.png   -> Section 3.2.1")
    print("  fig3_4_fuel_breakdown.png    -> Section 3.2.1")
    print("  fig3_5_sentiment_dist.png    -> Section 3.5.3")
    print("  fig3_6_review_coverage.png   -> Section 3.2.2")
    print("  fig3_7_sentiment_scatter.png -> Section 3.5.4")
    print("  fig3_8_fuzzy.png             -> Section 3.3.3")
    print("  fig3_9_yoy_growth.png        -> Section 3.5.1")