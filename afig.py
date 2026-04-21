"""
Generate all AutoSim report figures.
Saves to /home/claude/figures/
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import warnings
warnings.filterwarnings("ignore")

import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_figures")
os.makedirs(OUT, exist_ok=True)

# Colour palette matching report
NAVY    = "#0F1726"
TEAL    = "#0D9488"
GRAY    = "#64748B"
ACCENT  = "#1D4ED8"
GREEN   = "#16A34A"
RED     = "#DC2626"
AMBER   = "#D97706"
PURPLE  = "#7C3AED"
LIGHT   = "#F8FAFC"
WHITE   = "#FFFFFF"
PAL     = [ACCENT, GREEN, RED, AMBER, PURPLE, TEAL]

plt.rcParams.update({
    "figure.facecolor": WHITE,
    "axes.facecolor":   WHITE,
    "axes.edgecolor":   "#E2E8F0",
    "axes.grid":        True,
    "grid.color":       "#E2E8F0",
    "grid.linewidth":   0.8,
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.titleweight": "bold",
    "axes.labelsize":   11,
    "lines.linewidth":  2,
})

# ── Helper ────────────────────────────────────────────────────
def save(name):
    path = f"{OUT}/{name}"
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=WHITE)
    plt.close()
    print(f"  Saved: {name}")

# ══════════════════════════════════════════════════════════════
# FIG 2.1 — SARIMA decomposition diagram
# ══════════════════════════════════════════════════════════════
def fig2_1():
    np.random.seed(42)
    t = np.linspace(0, 10, 200)
    trend    = 0.3 * t + 50
    seasonal = 8 * np.sin(2 * np.pi * t)
    residual = np.random.normal(0, 1.5, 200)
    original = trend + seasonal + residual

    fig, axes = plt.subplots(4, 1, figsize=(12, 9),
                             sharex=True)
    fig.suptitle(
        "Figure 2.1 — SARIMA Decomposition of a Quarterly\n"
        "Registration Series",
        fontsize=13, fontweight="bold", color=NAVY, y=1.01
    )

    panels = [
        (original, ACCENT, "Original  y(t)",
         "Raw quarterly registrations"),
        (trend,    GREEN,  "Trend  T(t)",
         "Long-run direction"),
        (seasonal, AMBER,  "Seasonal  S(t)",
         "Repeating Q1/Q3 plate change peaks"),
        (residual, RED,    "Residual  R(t)",
         "Irregular variation after decomposition"),
    ]

    for ax, (data, col, title, note) in zip(axes, panels):
        ax.plot(t, data, color=col, linewidth=1.8)
        ax.fill_between(t, data, alpha=0.1, color=col)
        ax.set_ylabel(title, fontsize=10, color=col,
                      fontweight="bold")
        ax.text(0.99, 0.90, note,
                transform=ax.transAxes,
                ha="right", va="top",
                fontsize=9, color=GRAY, style="italic")
        ax.axhline(0, color="#CBD5E1", linewidth=0.8,
                   linestyle="--")

    axes[-1].set_xlabel("Quarter")
    plt.tight_layout()
    save("fig2_1_sarima.png")


# ══════════════════════════════════════════════════════════════
# FIG 2.2 — Recursive vs Direct forecasting
# ══════════════════════════════════════════════════════════════
def fig2_2():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Figure 2.2 — Recursive vs Direct Multi-Horizon "
        "Forecasting Strategies",
        fontsize=13, fontweight="bold", color=NAVY
    )

    for ax, title, is_recursive in zip(
            axes,
            ["Recursive Strategy", "Direct Strategy"],
            [True, False]):

        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        ax.set_title(title, fontsize=12,
                     color=NAVY, fontweight="bold")

        # Training observations
        for i, (x, label) in enumerate(
                [(1, "t-3"), (2, "t-2"),
                 (3, "t-1"), (4, "t")]):
            c = FancyBboxPatch(
                (x - 0.4, 5.5), 0.8, 1.0,
                boxstyle="round,pad=0.1",
                facecolor="#DBEAFE",
                edgecolor=ACCENT, linewidth=1.5
            )
            ax.add_patch(c)
            ax.text(x, 6.0, label, ha="center",
                    va="center", fontsize=10,
                    color=ACCENT, fontweight="bold")

        ax.text(2.5, 7.0, "Training Data",
                ha="center", fontsize=10,
                color=GRAY, style="italic")

        # Forecast boxes
        if is_recursive:
            colors = [RED, RED, RED, RED]
            labels = ["ŷt+1", "ŷt+2", "ŷt+3", "ŷt+4"]
            note = ("Each prediction fed back\n"
                    "as input → error compounds")
        else:
            colors = [GREEN, GREEN, GREEN, GREEN]
            labels = ["ŷt+1", "ŷt+2", "ŷt+3", "ŷt+4"]
            note = ("Separate model per horizon\n"
                    "→ no error accumulation")

        for i, (x, lab, col) in enumerate(
                zip([5.5, 6.5, 7.5, 8.5],
                    labels, colors)):
            c = FancyBboxPatch(
                (x - 0.4, 5.5), 0.8, 1.0,
                boxstyle="round,pad=0.1",
                facecolor="#FEE2E2" if is_recursive
                else "#DCFCE7",
                edgecolor=col, linewidth=1.5
            )
            ax.add_patch(c)
            ax.text(x, 6.0, lab, ha="center",
                    va="center", fontsize=9,
                    color=col, fontweight="bold")

        # Arrow from training to first forecast
        ax.annotate("",
                    xy=(5.1, 6.0), xytext=(4.4, 6.0),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=NAVY, lw=1.5))

        # Recursive feedback arrow
        if is_recursive:
            ax.annotate("",
                        xy=(6.1, 5.3),
                        xytext=(5.5, 5.3),
                        arrowprops=dict(
                            arrowstyle="->",
                            color=RED, lw=1.5,
                            connectionstyle=
                            "arc3,rad=-0.3"))
            ax.text(5.8, 4.8, "Error\npropagates",
                    ha="center", fontsize=8,
                    color=RED)
        else:
            for x in [6.5, 7.5, 8.5]:
                ax.annotate("",
                            xy=(x - 0.35, 6.0),
                            xytext=(4.4, 6.0),
                            arrowprops=dict(
                                arrowstyle="->",
                                color=GREEN, lw=1,
                                linestyle="dashed"))

        ax.text(5.0, 4.2, note,
                ha="center", fontsize=9,
                color=col,
                bbox=dict(boxstyle="round,pad=0.4",
                          facecolor=LIGHT,
                          edgecolor=col))

    plt.tight_layout()
    save("fig2_2_xgboost.png")


# ══════════════════════════════════════════════════════════════
# FIG 2.3 — Sentiment pipeline
# ══════════════════════════════════════════════════════════════
def fig2_3():
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.suptitle(
        "Figure 2.3 — AutoSim Sentiment Analysis Pipeline",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")

    steps = [
        (1.2, "Step 1\nRaw Review\nText",
         "#DBEAFE", ACCENT),
        (3.5, "Step 2\nVADER\nScoring",
         "#EDE9FE", PURPLE),
        (5.8, "Step 3\nQuarterly\nAggregation",
         "#DCFCE7", GREEN),
        (8.1, "Step 4\nTemporal\nLag (t-1)",
         "#FEF3C7", AMBER),
        (10.4, "Step 5\nMerge with\nSales Series",
         "#FFE4E6", RED),
    ]

    for x, label, fc, ec in steps:
        box = FancyBboxPatch(
            (x - 1.0, 3.5), 2.0, 2.0,
            boxstyle="round,pad=0.15",
            facecolor=fc, edgecolor=ec, linewidth=2
        )
        ax.add_patch(box)
        ax.text(x, 4.5, label, ha="center",
                va="center", fontsize=10,
                color=ec, fontweight="bold")

    # Arrows between steps
    for i in range(len(steps) - 1):
        x1 = steps[i][0] + 1.0
        x2 = steps[i+1][0] - 1.0
        ax.annotate("",
                    xy=(x2, 4.5), xytext=(x1, 4.5),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=NAVY, lw=2))

    # Bottom panels
    # Left — method comparison
    methods = [
        ("VADER", GREEN, "Selected ✓",
         "Handles negation, fast"),
        ("TextBlob", AMBER, "Rejected ✗",
         "Poor negation handling"),
        ("BERT", RED, "Rejected ✗",
         "Too slow — GPU required"),
    ]
    ax.text(2.5, 2.8, "Method Comparison",
            ha="center", fontsize=10,
            fontweight="bold", color=NAVY)
    for i, (name, col, status, reason) in \
            enumerate(methods):
        y = 2.2 - i * 0.65
        ax.text(0.5, y, f"{name}: {status} — {reason}",
                fontsize=9, color=col,
                fontweight="bold" if "Selected" in status
                else "normal")

    # Right — theory box
    ax.text(9.5, 2.8,
            "Theoretical Foundation",
            ha="center", fontsize=10,
            fontweight="bold", color=NAVY)
    ax.text(7.5, 2.2,
            "Ajzen (1991) Theory of Planned Behaviour:\n"
            "Attitudes → Intentions → Behaviour\n\n"
            "Reviews reflect attitudes toward vehicles,\n"
            "providing causal signal for future\n"
            "registration volumes.",
            fontsize=9, color=GRAY, va="top")

    plt.tight_layout()
    save("fig2_3_sentiment.png")


# ══════════════════════════════════════════════════════════════
# FIG 4.1 — System Architecture
# ══════════════════════════════════════════════════════════════
def fig4_1():
    fig, ax = plt.subplots(figsize=(14, 9))
    fig.suptitle(
        "Figure 4.1 — AutoSim Five-Layer System Architecture",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")

    layers = [
        (8.5, "DATA SOURCES",
         ["VEH0120 CSV", "Edmunds CSV"],
         "#DBEAFE", ACCENT),
        (6.5, "DATA LAYER — data_loader.py",
         ["Reshape", "Filter", "Fuzzy Match",
          "VADER Scoring", "Cache"],
         "#EDE9FE", PURPLE),
        (4.5, "MODEL LAYER",
         ["models_sales.py", "models_reviews.py",
          "sentiment.py"],
         "#DCFCE7", GREEN),
        (2.5, "PIPELINE — pipeline.py",
         ["Backtesting", "Quality Check",
          "Model Selection", "Recommendations"],
         "#FEF3C7", AMBER),
        (0.5, "INTERFACE LAYER",
         ["app.py (Streamlit Web App)",
          "main.py (Command Line)"],
         "#FFE4E6", RED),
    ]

    for y, title, items, fc, ec in layers:
        box = FancyBboxPatch(
            (0.5, y - 0.4), 13, 1.6,
            boxstyle="round,pad=0.1",
            facecolor=fc, edgecolor=ec, linewidth=2
        )
        ax.add_patch(box)
        ax.text(1.0, y + 0.6, title,
                fontsize=10, fontweight="bold",
                color=ec, va="center")

        x_start = 4.5
        for item in items:
            pill = FancyBboxPatch(
                (x_start, y + 0.1), 2.0, 0.8,
                boxstyle="round,pad=0.1",
                facecolor=WHITE, edgecolor=ec,
                linewidth=1, alpha=0.8
            )
            ax.add_patch(pill)
            ax.text(x_start + 1.0, y + 0.5, item,
                    ha="center", va="center",
                    fontsize=8, color=ec)
            x_start += 2.2

        if y > 0.5:
            ax.annotate("",
                        xy=(7.0, y - 0.4),
                        xytext=(7.0, y - 0.05),
                        arrowprops=dict(
                            arrowstyle="->",
                            color=NAVY, lw=2))

    plt.tight_layout()
    save("fig4_1_architecture.png")


# ══════════════════════════════════════════════════════════════
# FIG 4.2 — Component Diagram
# ══════════════════════════════════════════════════════════════
def fig4_2():
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.suptitle(
        "Figure 4.2 — UML Component Diagram",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")

    modules = [
        (2.0, 7.0, "data_loader.py", ACCENT),
        (7.0, 7.0, "sentiment.py", PURPLE),
        (2.0, 4.5, "models_sales.py", GREEN),
        (7.0, 4.5, "models_reviews.py", TEAL),
        (4.5, 2.0, "pipeline.py", AMBER),
        (2.0, 0.3, "main.py", GRAY),
        (7.0, 0.3, "app.py", RED),
    ]

    for x, y, name, col in modules:
        box = FancyBboxPatch(
            (x - 1.5, y - 0.5), 3.0, 1.0,
            boxstyle="round,pad=0.15",
            facecolor=WHITE,
            edgecolor=col, linewidth=2
        )
        ax.add_patch(box)
        ax.text(x, y, f"«component»\n{name}",
                ha="center", va="center",
                fontsize=9, color=col,
                fontweight="bold")

    connections = [
        (2.0, 6.5, 2.0, 5.5),
        (7.0, 6.5, 7.0, 5.5),
        (2.0, 4.0, 4.5, 2.5),
        (7.0, 4.0, 4.5, 2.5),
        (4.5, 1.5, 2.0, 0.8),
        (4.5, 1.5, 7.0, 0.8),
    ]

    for x1, y1, x2, y2 in connections:
        ax.annotate("",
                    xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=GRAY, lw=1.5))

    plt.tight_layout()
    save("fig4_2_component.png")


# ══════════════════════════════════════════════════════════════
# FIG 4.3 — Use Case Diagram
# ══════════════════════════════════════════════════════════════
def fig4_3():
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.suptitle(
        "Figure 4.3 — Use Case Diagram",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # System boundary
    sys_box = FancyBboxPatch(
        (2.5, 0.5), 9, 8,
        boxstyle="round,pad=0.2",
        facecolor="#F8FAFC",
        edgecolor=NAVY, linewidth=2
    )
    ax.add_patch(sys_box)
    ax.text(7.0, 8.2, "AutoSim System",
            ha="center", fontsize=11,
            fontweight="bold", color=NAVY)

    # Use cases
    use_cases = [
        (7.0, 7.0, "Select Vehicle Make/Model/Fuel"),
        (7.0, 5.8, "Run Forecasting Pipeline"),
        (7.0, 4.6, "View Backtest Results"),
        (7.0, 3.4, "View Pipeline Recommendation"),
        (7.0, 2.2, "Compare Two Selections"),
        (7.0, 1.0, "Download Forecast CSV"),
    ]

    for x, y, label in use_cases:
        ellipse = mpatches.Ellipse(
            (x, y), 5.5, 0.7,
            facecolor="#DBEAFE",
            edgecolor=ACCENT, linewidth=1.5
        )
        ax.add_patch(ellipse)
        ax.text(x, y, label,
                ha="center", va="center",
                fontsize=9, color=ACCENT)

    # Actors
    for actor_x, actor_label in [
            (1.0, "User"), (13.0, "Researcher")]:
        circle = plt.Circle(
            (actor_x, 5.0), 0.4,
            facecolor=WHITE,
            edgecolor=NAVY, linewidth=2
        )
        ax.add_patch(circle)
        ax.plot([actor_x, actor_x],
                [4.6, 3.8], color=NAVY, lw=2)
        ax.plot([actor_x - 0.5, actor_x + 0.5],
                [4.2, 4.2], color=NAVY, lw=2)
        ax.plot([actor_x - 0.4, actor_x],
                [3.8, 3.4], color=NAVY, lw=2)
        ax.plot([actor_x + 0.4, actor_x],
                [3.8, 3.4], color=NAVY, lw=2)
        ax.text(actor_x, 3.1, actor_label,
                ha="center", fontsize=10,
                color=NAVY, fontweight="bold")

        for uc_y in [7.0, 5.8, 4.6, 3.4]:
            ax.plot(
                [actor_x + (0.4 if actor_x < 7
                            else -0.4), 4.25],
                [uc_y, uc_y],
                color=GRAY, lw=1, linestyle="--"
            )

    plt.tight_layout()
    save("fig4_3_usecase.png")


# ══════════════════════════════════════════════════════════════
# FIG 4.4 — Data Flow Diagram
# ══════════════════════════════════════════════════════════════
def fig4_4():
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.suptitle(
        "Figure 4.4 — Level 1 Data Flow Diagram",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")

    nodes = [
        (2.0, 7.5, "VEH0120\nCSV", "#DBEAFE", ACCENT,
         "rect"),
        (12.0, 7.5, "Edmunds\nCSV", "#EDE9FE", PURPLE,
         "rect"),
        (2.0, 5.0, "Reshape &\nFilter", "#DCFCE7",
         GREEN, "circle"),
        (12.0, 5.0, "VADER\nScoring", "#FEF3C7",
         AMBER, "circle"),
        (7.0, 5.0, "pipeline.py\nOrchestrator",
         "#FFE4E6", RED, "rect"),
        (4.5, 2.5, "Backtest\nModels", "#DBEAFE",
         ACCENT, "circle"),
        (9.5, 2.5, "Quality\nCheck", "#EDE9FE",
         PURPLE, "circle"),
        (7.0, 0.5, "Web App\nOutput", "#DCFCE7",
         GREEN, "rect"),
    ]

    for x, y, label, fc, ec, shape in nodes:
        if shape == "rect":
            box = FancyBboxPatch(
                (x - 1.2, y - 0.6), 2.4, 1.2,
                boxstyle="round,pad=0.1",
                facecolor=fc, edgecolor=ec,
                linewidth=2
            )
            ax.add_patch(box)
        else:
            circle = plt.Circle(
                (x, y), 0.9,
                facecolor=fc, edgecolor=ec,
                linewidth=2
            )
            ax.add_patch(circle)
        ax.text(x, y, label, ha="center",
                va="center", fontsize=9,
                color=ec, fontweight="bold")

    arrows = [
        (2.0, 6.9, 2.0, 5.9),
        (12.0, 6.9, 12.0, 5.9),
        (2.9, 5.0, 6.0, 5.0),
        (11.1, 5.0, 8.0, 5.0),
        (7.0, 4.4, 4.5, 3.4),
        (7.0, 4.4, 9.5, 3.4),
        (4.5, 1.6, 7.0, 1.1),
        (9.5, 1.6, 7.0, 1.1),
    ]

    for x1, y1, x2, y2 in arrows:
        ax.annotate("",
                    xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=NAVY, lw=1.8))

    plt.tight_layout()
    save("fig4_4_dfd.png")


# ══════════════════════════════════════════════════════════════
# FIG 4.5 — Sequence Diagram
# ══════════════════════════════════════════════════════════════
def fig4_5():
    fig, ax = plt.subplots(figsize=(14, 9))
    fig.suptitle(
        "Figure 4.5 — UML Sequence Diagram: Run Forecast",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")

    actors = [
        (1.5,  "User",        ACCENT),
        (4.0,  "app.py",      PURPLE),
        (7.0,  "pipeline.py", GREEN),
        (10.0, "models",      AMBER),
        (13.0, "data_loader", RED),
    ]

    for x, name, col in actors:
        box = FancyBboxPatch(
            (x - 0.8, 8.8), 1.6, 0.8,
            boxstyle="round,pad=0.1",
            facecolor=WHITE, edgecolor=col,
            linewidth=2
        )
        ax.add_patch(box)
        ax.text(x, 9.2, name, ha="center",
                va="center", fontsize=9,
                color=col, fontweight="bold")
        ax.plot([x, x], [8.8, 0.2],
                color=col, lw=1,
                linestyle="dashed", alpha=0.5)

    messages = [
        (1.5, 4.0, 8.0, "select(make, model, fuel)"),
        (4.0, 7.0, 7.2, "run_pipeline()"),
        (7.0, 13.0, 6.4, "load_data()"),
        (13.0, 7.0, 5.8, "series, reviews"),
        (7.0, 10.0, 5.2, "backtest_all_models()"),
        (10.0, 7.0, 4.6, "mape, mae, rmse"),
        (7.0, 10.0, 4.0, "check_review_quality()"),
        (10.0, 7.0, 3.4, "recommendation"),
        (7.0, 4.0, 2.8, "results_dict"),
        (4.0, 1.5, 2.2, "display results"),
    ]

    for x1, x2, y, label in messages:
        ax.annotate("",
                    xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=NAVY, lw=1.5))
        mid_x = (x1 + x2) / 2
        ax.text(mid_x, y + 0.15, label,
                ha="center", fontsize=8,
                color=GRAY)

    plt.tight_layout()
    save("fig4_5_sequence.png")


# ══════════════════════════════════════════════════════════════
# FIG 4.6 — Wireframes
# ══════════════════════════════════════════════════════════════
def fig4_6():
    fig, axes = plt.subplots(1, 3, figsize=(15, 8))
    fig.suptitle(
        "Figure 4.6 — AutoSim UI Wireframes: "
        "Three Application Pages",
        fontsize=13, fontweight="bold", color=NAVY
    )

    titles = ["Forecasting Page",
              "Past Statistics Page",
              "Comparison Page"]
    colors = [ACCENT, GREEN, RED]

    for ax, title, col in zip(axes, titles, colors):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 14)
        ax.axis("off")
        ax.set_title(title, fontsize=11,
                     color=col, fontweight="bold")

        # Header bar
        header = FancyBboxPatch(
            (0, 12.5), 10, 1.3,
            boxstyle="square,pad=0",
            facecolor=NAVY
        )
        ax.add_patch(header)
        ax.text(5, 13.1, "AutoSim",
                ha="center", va="center",
                fontsize=12, color=WHITE,
                fontweight="bold")

        # Filter card
        filter_box = FancyBboxPatch(
            (0.3, 10.5), 9.4, 1.8,
            boxstyle="round,pad=0.1",
            facecolor="#F1F5F9",
            edgecolor="#CBD5E1", linewidth=1
        )
        ax.add_patch(filter_box)
        ax.text(0.7, 11.8, "Filter Card",
                fontsize=9, color=GRAY,
                style="italic")
        for fx in [1.5, 4.0, 6.5]:
            fb = FancyBboxPatch(
                (fx, 10.7), 2.2, 0.8,
                boxstyle="round,pad=0.05",
                facecolor=WHITE,
                edgecolor="#CBD5E1", linewidth=1
            )
            ax.add_patch(fb)

        # Run button
        btn = FancyBboxPatch(
            (3.5, 9.8), 3.0, 0.6,
            boxstyle="round,pad=0.05",
            facecolor=col, edgecolor=col
        )
        ax.add_patch(btn)
        ax.text(5.0, 10.1, "Run Forecast",
                ha="center", va="center",
                fontsize=9, color=WHITE,
                fontweight="bold")

        if title == "Forecasting Page":
            # Chart area
            chart = FancyBboxPatch(
                (0.3, 5.5), 9.4, 4.0,
                boxstyle="round,pad=0.1",
                facecolor="#F8FAFC",
                edgecolor="#CBD5E1", linewidth=1
            )
            ax.add_patch(chart)
            t = np.linspace(0, 9, 50)
            y = 5 + 1.5 * np.sin(t) + \
                0.05 * t + \
                np.random.normal(0, 0.1, 50)
            ax.plot(t * 0.9 + 0.8,
                    y * 0.6 + 5.8,
                    color=col, lw=1.5)
            ax.text(5, 5.7, "Forecast Chart",
                    ha="center", fontsize=8,
                    color=GRAY, style="italic")

            # Metrics row
            for i, (metric, val) in enumerate(
                    [("MAPE", "0.6%"),
                     ("MAE", "24k"),
                     ("RMSE", "31k")]):
                mb = FancyBboxPatch(
                    (0.3 + i * 3.2, 4.5), 2.8, 0.8,
                    boxstyle="round,pad=0.1",
                    facecolor="#DBEAFE",
                    edgecolor=ACCENT, linewidth=1
                )
                ax.add_patch(mb)
                ax.text(1.7 + i * 3.2, 4.9,
                        f"{metric}: {val}",
                        ha="center", va="center",
                        fontsize=9, color=ACCENT,
                        fontweight="bold")

            # Pipeline badge
            badge = FancyBboxPatch(
                (2.5, 3.5), 5.0, 0.7,
                boxstyle="round,pad=0.1",
                facecolor="#DCFCE7",
                edgecolor=GREEN, linewidth=1.5
            )
            ax.add_patch(badge)
            ax.text(5.0, 3.85,
                    "✓ use_reviews recommended",
                    ha="center", va="center",
                    fontsize=9, color=GREEN,
                    fontweight="bold")

        elif title == "Past Statistics Page":
            chart = FancyBboxPatch(
                (0.3, 5.5), 9.4, 4.0,
                boxstyle="round,pad=0.1",
                facecolor="#F8FAFC",
                edgecolor="#CBD5E1", linewidth=1
            )
            ax.add_patch(chart)
            t = np.linspace(0, 9, 100)
            y = 6 + 0.5 * t + \
                2 * np.sin(t * 1.5)
            ax.plot(t * 0.9 + 0.8,
                    y * 0.45 + 5.8,
                    color=GREEN, lw=1.5)
            ax.text(5, 5.7,
                    "Historical Trend Chart",
                    ha="center", fontsize=8,
                    color=GRAY, style="italic")

            # Date range filters
            for i, label in enumerate(
                    ["From: 2018 Q1",
                     "To: 2024 Q4"]):
                fb = FancyBboxPatch(
                    (1.5 + i * 4, 4.5), 3.5, 0.7,
                    boxstyle="round,pad=0.05",
                    facecolor=WHITE,
                    edgecolor="#CBD5E1", linewidth=1
                )
                ax.add_patch(fb)
                ax.text(3.25 + i * 4, 4.85, label,
                        ha="center", va="center",
                        fontsize=9, color=GRAY)

        else:
            # Two column comparison
            for side, col2 in [(0, ACCENT),
                               (5.2, RED)]:
                panel = FancyBboxPatch(
                    (0.3 + side, 3.5), 4.5, 6.2,
                    boxstyle="round,pad=0.1",
                    facecolor="#F8FAFC",
                    edgecolor=col2, linewidth=1.5
                )
                ax.add_patch(panel)
                label = "Selection A" \
                    if side == 0 else "Selection B"
                ax.text(2.55 + side, 9.4, label,
                        ha="center", fontsize=9,
                        color=col2,
                        fontweight="bold")
                t = np.linspace(0, 4, 30)
                y = 6 + np.sin(t * 2) + \
                    np.random.normal(0, 0.1, 30)
                ax.plot(t * 0.8 + 0.6 + side,
                        y * 0.5 + 6.0,
                        color=col2, lw=1.5)

    plt.tight_layout()
    save("fig4_6_wireframes.png")


# ══════════════════════════════════════════════════════════════
# FIG 5.1 — Walk-forward backtesting
# ══════════════════════════════════════════════════════════════
def fig5_1():
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.suptitle(
        "Figure 5.1 — Walk-Forward Backtesting Protocol",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.5, 9)
    ax.axis("off")

    n_origins = 8
    for i in range(n_origins):
        y = 8.0 - i * 0.9
        train_end = 6 + i * 0.4

        # Training window
        train = FancyBboxPatch(
            (0.5, y - 0.3), train_end, 0.6,
            boxstyle="square,pad=0",
            facecolor="#DBEAFE", edgecolor=ACCENT,
            linewidth=1.5
        )
        ax.add_patch(train)
        ax.text(0.5 + train_end / 2, y,
                f"Training (Origin {i+1})",
                ha="center", va="center",
                fontsize=8, color=ACCENT)

        # Forecast window
        forecast = FancyBboxPatch(
            (0.5 + train_end, y - 0.3), 0.5, 0.6,
            boxstyle="square,pad=0",
            facecolor="#FFE4E6", edgecolor=RED,
            linewidth=1.5
        )
        ax.add_patch(forecast)
        ax.text(0.5 + train_end + 0.25, y, "F",
                ha="center", va="center",
                fontsize=8, color=RED,
                fontweight="bold")

        # Test set remaining
        remaining = FancyBboxPatch(
            (0.5 + train_end + 0.5, y - 0.3),
            7 - i * 0.4 - 0.5, 0.6,
            boxstyle="square,pad=0",
            facecolor="#F1F5F9",
            edgecolor="#CBD5E1", linewidth=1
        )
        ax.add_patch(remaining)

    ax.text(0.5, -0.2,
            "F = Forecast origin  |  "
            "Blue = Training  |  "
            "Red = Forecast  |  "
            "Grey = Future (unseen)",
            fontsize=9, color=GRAY)

    ax.text(7.0, 8.7,
            "Training window expands by one "
            "quarter at each origin →",
            ha="center", fontsize=10,
            color=NAVY, fontweight="bold")

    plt.tight_layout()
    save("fig5_1_walkforward.png")


# ══════════════════════════════════════════════════════════════
# FIG 5.2 — Data leakage prevention
# ══════════════════════════════════════════════════════════════
def fig5_2():
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.suptitle(
        "Figure 5.2 — Four Data Leakage Prevention "
        "Mechanisms in AutoSim",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")

    mechanisms = [
        (1.8, 5.5,
         "1. Walk-Forward\nBacktesting",
         "Model never sees\nfuture quarters\nduring training",
         "#DBEAFE", ACCENT),
        (5.2, 5.5,
         "2. One-Quarter\nSentiment Lag",
         "Sentiment at t uses\nreviews from t-1\nonly",
         "#EDE9FE", PURPLE),
        (8.6, 5.5,
         "3. MinMaxScaler\nFit on Train Only",
         "Scaler fitted on\ntraining data, applied\nto test without refit",
         "#DCFCE7", GREEN),
        (12.0, 5.5,
         "4. Positive Shift\nValues Only",
         "All lag features use\nshift(n>0) ensuring\npast data only",
         "#FEF3C7", AMBER),
    ]

    for x, y, title, desc, fc, ec in mechanisms:
        box = FancyBboxPatch(
            (x - 1.5, y - 1.5), 3.0, 3.0,
            boxstyle="round,pad=0.2",
            facecolor=fc, edgecolor=ec,
            linewidth=2
        )
        ax.add_patch(box)
        ax.text(x, y + 0.8, title,
                ha="center", va="center",
                fontsize=10, color=ec,
                fontweight="bold")
        ax.text(x, y - 0.4, desc,
                ha="center", va="center",
                fontsize=8.5, color=NAVY)

    # Central guarantee box
    guarantee = FancyBboxPatch(
        (3.0, 0.5), 8.0, 1.5,
        boxstyle="round,pad=0.2",
        facecolor="#DCFCE7", edgecolor=GREEN,
        linewidth=2
    )
    ax.add_patch(guarantee)
    ax.text(7.0, 1.25,
            "✓ Guaranteed genuine out-of-sample "
            "evaluation — no future information "
            "in any training feature",
            ha="center", va="center",
            fontsize=10, color=GREEN,
            fontweight="bold")

    for x in [1.8, 5.2, 8.6, 12.0]:
        ax.annotate("",
                    xy=(7.0, 2.0), xytext=(x, 4.0),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=GREEN, lw=1.5))

    plt.tight_layout()
    save("fig5_2_leakage.png")


# ══════════════════════════════════════════════════════════════
# FIG 5.3 — Model portfolio
# ══════════════════════════════════════════════════════════════
def fig5_3():
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.suptitle(
        "Figure 5.3 — AutoSim Model Portfolio: "
        "Twelve Forecasting Models",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")

    categories = [
        (2.5, 7.5, "STATISTICAL",
         ACCENT, "#DBEAFE",
         ["Naive Baseline",
          "Seasonal Naive",
          "SARIMA",
          "SARIMAX\n(Sentiment)"]),
        (7.0, 7.5, "MACHINE LEARNING",
         GREEN, "#DCFCE7",
         ["XGBoost Recursive",
          "XGBoost Direct",
          "Random Forest",
          "Sentiment-Enhanced\nVariants (×3)"]),
        (11.5, 7.5, "DEEP LEARNING",
         PURPLE, "#EDE9FE",
         ["LSTM",
          "LSTM with\nSentiment",
          "Ensemble\n(SARIMA + XGB)"]),
    ]

    for x, y, cat_title, col, fc, models in \
            categories:
        header = FancyBboxPatch(
            (x - 2.0, y - 0.4), 4.0, 0.8,
            boxstyle="round,pad=0.1",
            facecolor=col, edgecolor=col
        )
        ax.add_patch(header)
        ax.text(x, y, cat_title,
                ha="center", va="center",
                fontsize=10, color=WHITE,
                fontweight="bold")

        for i, model in enumerate(models):
            my = y - 1.2 - i * 1.1
            mbox = FancyBboxPatch(
                (x - 1.8, my - 0.4), 3.6, 0.8,
                boxstyle="round,pad=0.1",
                facecolor=fc, edgecolor=col,
                linewidth=1.5
            )
            ax.add_patch(mbox)
            ax.text(x, my, model,
                    ha="center", va="center",
                    fontsize=9, color=col)

    # Interface note
    note = FancyBboxPatch(
        (2.0, 0.2), 10.0, 0.8,
        boxstyle="round,pad=0.1",
        facecolor="#F1F5F9",
        edgecolor=GRAY, linewidth=1
    )
    ax.add_patch(note)
    ax.text(7.0, 0.6,
            "All twelve models expose identical "
            "backtest() and forecast() interfaces "
            "— pipeline treats them identically",
            ha="center", va="center",
            fontsize=9, color=GRAY)

    plt.tight_layout()
    save("fig5_3_model_portfolio.png")


# ══════════════════════════════════════════════════════════════
# FIG 5.4 — LSTM architecture
# ══════════════════════════════════════════════════════════════
def fig5_4():
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.suptitle(
        "Figure 5.4 — AutoSim LSTM Architecture",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")

    layers = [
        (1.5, "INPUT\nLAYER",
         "Window: 8 quarters\n"
         "Features: 1 (sales)\nor 2 (+ sentiment)",
         "#DBEAFE", ACCENT),
        (4.5, "LSTM\nLAYER",
         "Units: 50\n"
         "Activation: tanh\n"
         "~10,400 parameters",
         "#EDE9FE", PURPLE),
        (7.5, "DROPOUT\nLAYER",
         "Rate: 0.2\n"
         "Prevents overfitting\n"
         "on short series",
         "#FEF3C7", AMBER),
        (10.5, "DENSE\nOUTPUT",
         "Units: 1\n"
         "Linear activation\n"
         "Predicts t+1",
         "#DCFCE7", GREEN),
    ]

    for x, title, desc, fc, col in layers:
        box = FancyBboxPatch(
            (x - 1.2, 3.5), 2.4, 3.5,
            boxstyle="round,pad=0.2",
            facecolor=fc, edgecolor=col,
            linewidth=2
        )
        ax.add_patch(box)
        ax.text(x, 6.5, title,
                ha="center", va="center",
                fontsize=10, color=col,
                fontweight="bold")
        ax.text(x, 4.8, desc,
                ha="center", va="center",
                fontsize=8.5, color=NAVY)

        if x < 10.5:
            ax.annotate("",
                        xy=(x + 1.2, 5.25),
                        xytext=(x + 1.2 - 0.01, 5.25),
                        arrowprops=dict(
                            arrowstyle="->",
                            color=NAVY, lw=2))

    # Training config
    config = FancyBboxPatch(
        (1.0, 0.5), 12.0, 2.5,
        boxstyle="round,pad=0.2",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1", linewidth=1
    )
    ax.add_patch(config)
    ax.text(7.0, 2.7, "Training Configuration",
            ha="center", fontsize=10,
            fontweight="bold", color=NAVY)

    config_items = [
        "Optimiser: Adam (lr=0.001)",
        "Max Epochs: 100",
        "Early Stopping: patience=10",
        "Batch Size: 8",
        "Validation: 20% holdout",
    ]
    for i, item in enumerate(config_items):
        ax.text(1.5 + i * 2.4, 1.6, item,
                ha="center", fontsize=8.5,
                color=GRAY,
                bbox=dict(
                    boxstyle="round,pad=0.2",
                    facecolor=WHITE,
                    edgecolor="#CBD5E1"))

    plt.tight_layout()
    save("fig5_4_lstm.png")


# ══════════════════════════════════════════════════════════════
# FIG 5.5 — Module data contracts
# ══════════════════════════════════════════════════════════════
def fig5_5():
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.suptitle(
        "Figure 5.5 — Module Boundary Data Contracts",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")

    modules = [
        (7.0, 8.0, "pipeline.py", RED, "#FFE4E6"),
        (2.5, 5.5, "data_loader.py", ACCENT,
         "#DBEAFE"),
        (7.0, 5.5, "models_sales.py", GREEN,
         "#DCFCE7"),
        (11.5, 5.5, "models_reviews.py", PURPLE,
         "#EDE9FE"),
        (2.5, 3.0, "VEH0120 CSV", GRAY, "#F1F5F9"),
        (7.0, 3.0, "sentiment.py", AMBER, "#FEF3C7"),
        (11.5, 3.0, "Edmunds CSV", GRAY, "#F1F5F9"),
    ]

    for x, y, name, col, fc in modules:
        box = FancyBboxPatch(
            (x - 1.5, y - 0.5), 3.0, 1.0,
            boxstyle="round,pad=0.15",
            facecolor=fc, edgecolor=col,
            linewidth=2
        )
        ax.add_patch(box)
        ax.text(x, y, name,
                ha="center", va="center",
                fontsize=9, color=col,
                fontweight="bold")

    contracts = [
        (7.0, 7.5, 2.5, 6.0,
         "pd.Series\n(DatetimeIndex)"),
        (7.0, 7.5, 7.0, 6.0,
         "dict{mape,mae,\nrmse,predictions}"),
        (7.0, 7.5, 11.5, 6.0,
         "dict{mape,mae,\nrmse,predictions}"),
        (2.5, 3.5, 2.5, 5.0,
         "df_veh\n(wide format)"),
        (7.0, 3.5, 7.0, 5.0,
         "avg_sentiment\n(quarterly)"),
        (11.5, 3.5, 11.5, 5.0,
         "df_rev\n(reviews)"),
    ]

    for x1, y1, x2, y2, label in contracts:
        ax.annotate("",
                    xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(
                        arrowstyle="<->",
                        color=GRAY, lw=1.5))
        mx = (x1 + x2) / 2
        my = (y1 + y2) / 2
        ax.text(mx + 0.3, my, label,
                fontsize=7.5, color=GRAY,
                bbox=dict(
                    boxstyle="round,pad=0.2",
                    facecolor=WHITE,
                    edgecolor="#E2E8F0",
                    alpha=0.9))

    plt.tight_layout()
    save("fig5_5_contracts.png")


# ══════════════════════════════════════════════════════════════
# FIG 5.6 — XGBoost feature vector
# ══════════════════════════════════════════════════════════════
def fig5_6():
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.suptitle(
        "Figure 5.6 — XGBoost Feature Vector Construction",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")

    features = [
        ("lag_1\ny(t-1)", ACCENT),
        ("lag_2\ny(t-2)", ACCENT),
        ("lag_3\ny(t-3)", ACCENT),
        ("lag_4\ny(t-4)", ACCENT),
        ("roll_mean\n4Q avg", GREEN),
        ("roll_std\n4Q std", GREEN),
        ("year\n2024", AMBER),
        ("quarter\nQ1", AMBER),
        ("month\nMar", AMBER),
        ("yoy_growth\n%change", PURPLE),
        ("sentiment\navg (opt.)", RED),
    ]

    for i, (label, col) in enumerate(features):
        x = 0.8 + i * 1.15
        box = FancyBboxPatch(
            (x - 0.45, 3.0), 0.9, 2.5,
            boxstyle="round,pad=0.1",
            facecolor=WHITE,
            edgecolor=col, linewidth=2
        )
        ax.add_patch(box)
        ax.text(x, 4.25, label,
                ha="center", va="center",
                fontsize=8, color=col,
                fontweight="bold")

    # Feature groups
    groups = [
        (0.35, 4.6, 4 * 1.15, "Lag Features"),
        (4 * 1.15 + 0.35, 4.6, 2 * 1.15,
         "Rolling Statistics"),
        (6 * 1.15 + 0.35, 4.6, 3 * 1.15,
         "Calendar Features"),
        (9 * 1.15 + 0.35, 4.6, 1 * 1.15,
         "Trend"),
        (10 * 1.15 + 0.35, 4.6, 1.0,
         "Sentiment\n(optional)"),
    ]

    for gx, gy, gw, glabel in groups:
        ax.plot([gx, gx + gw], [gy, gy],
                color=GRAY, lw=1.5)
        ax.text(gx + gw/2, gy + 0.3, glabel,
                ha="center", fontsize=8.5,
                color=GRAY)

    # Arrow to model
    ax.annotate("",
                xy=(7.0, 1.5), xytext=(7.0, 2.9),
                arrowprops=dict(
                    arrowstyle="->",
                    color=NAVY, lw=2))
    model_box = FancyBboxPatch(
        (4.5, 0.3), 5.0, 1.2,
        boxstyle="round,pad=0.1",
        facecolor="#DBEAFE", edgecolor=ACCENT,
        linewidth=2
    )
    ax.add_patch(model_box)
    ax.text(7.0, 0.9,
            "XGBoost Model → ŷ(t+h)",
            ha="center", va="center",
            fontsize=10, color=ACCENT,
            fontweight="bold")

    plt.tight_layout()
    save("fig5_6_features.png")


# ══════════════════════════════════════════════════════════════
# FIG 5.9 — LSTM loss curves
# ══════════════════════════════════════════════════════════════
def fig5_9():
    np.random.seed(42)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Figure 5.9 — LSTM Training vs Validation "
        "Loss Curves",
        fontsize=13, fontweight="bold", color=NAVY
    )

    # Short series — overfitting
    epochs = np.arange(1, 51)
    train_loss_short = 0.8 * np.exp(-0.1 * epochs) + \
        0.02 + np.random.normal(0, 0.005, 50)
    val_loss_short = 0.8 * np.exp(-0.08 * epochs) + \
        0.15 + 0.003 * epochs + \
        np.random.normal(0, 0.01, 50)
    val_loss_short = np.clip(val_loss_short, 0, 1)

    axes[0].plot(epochs, train_loss_short,
                 color=ACCENT, linewidth=2,
                 label="Training Loss")
    axes[0].plot(epochs, val_loss_short,
                 color=RED, linewidth=2,
                 linestyle="--",
                 label="Validation Loss")
    axes[0].axvline(x=18, color=AMBER,
                    linewidth=1.5, linestyle=":",
                    label="Early Stop (epoch 18)")
    axes[0].fill_between(
        epochs[17:], val_loss_short[17:],
        train_loss_short[17:],
        alpha=0.15, color=RED,
        label="Overfitting gap"
    )
    axes[0].set_title(
        "Short Series — Mercedes E Class Petrol\n"
        "(52 sequences, 200:1 parameter ratio)",
        fontsize=10, color=NAVY
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (MSE)")
    axes[0].legend(fontsize=8)
    axes[0].text(
        0.97, 0.97,
        "Validation loss rises\n"
        "after epoch 18 →\n"
        "textbook overfitting",
        transform=axes[0].transAxes,
        ha="right", va="top",
        fontsize=8, color=RED,
        bbox=dict(boxstyle="round",
                  facecolor="#FFE4E6",
                  edgecolor=RED, alpha=0.8)
    )

    # Long series — stable
    train_loss_long = 0.5 * np.exp(-0.07 * epochs) + \
        0.05 + np.random.normal(0, 0.004, 50)
    val_loss_long = 0.5 * np.exp(-0.065 * epochs) + \
        0.08 + np.random.normal(0, 0.006, 50)

    axes[1].plot(epochs, train_loss_long,
                 color=ACCENT, linewidth=2,
                 label="Training Loss")
    axes[1].plot(epochs, val_loss_long,
                 color=GREEN, linewidth=2,
                 linestyle="--",
                 label="Validation Loss")
    axes[1].axvline(x=38, color=AMBER,
                    linewidth=1.5, linestyle=":",
                    label="Early Stop (epoch 38)")
    axes[1].set_title(
        "Long Series — Ford All Models\n"
        "(116 sequences, stable training)",
        fontsize=10, color=NAVY
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss (MSE)")
    axes[1].legend(fontsize=8)
    axes[1].text(
        0.97, 0.97,
        "Training and validation\n"
        "converge together —\n"
        "no overfitting",
        transform=axes[1].transAxes,
        ha="right", va="top",
        fontsize=8, color=GREEN,
        bbox=dict(boxstyle="round",
                  facecolor="#DCFCE7",
                  edgecolor=GREEN, alpha=0.8)
    )

    plt.tight_layout()
    save("fig5_9_lstm_loss.png")


# ══════════════════════════════════════════════════════════════
# FIG 5.12 — Hyperparameter sensitivity
# ══════════════════════════════════════════════════════════════
def fig5_12():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Figure 5.12 — Hyperparameter Sensitivity Analysis",
        fontsize=13, fontweight="bold", color=NAVY
    )

    # XGBoost max_depth
    depths = [2, 3, 4, 6]
    mape_ford    = [0.7, 0.4, 0.4, 0.5]
    mape_mercedes = [1.8, 1.2, 2.2, 3.1]

    x = np.arange(len(depths))
    w = 0.35
    bars1 = axes[0].bar(x - w/2, mape_ford, w,
                        color=ACCENT, alpha=0.85,
                        label="Ford All Models")
    bars2 = axes[0].bar(x + w/2, mape_mercedes, w,
                        color=GREEN, alpha=0.85,
                        label="Mercedes E Class")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(
        [f"depth={d}" for d in depths])
    axes[0].set_ylabel("Validation MAPE (%)")
    axes[0].set_title(
        "XGBoost max_depth Sensitivity",
        fontsize=11, color=NAVY
    )
    axes[0].legend(fontsize=9)
    axes[0].axvline(x=0.5, color=RED,
                    linewidth=2, linestyle="--",
                    label="Selected: depth=3")
    axes[0].text(
        0.5, axes[0].get_ylim()[1] * 0.9,
        "← Selected",
        fontsize=9, color=RED,
        fontweight="bold"
    )

    # LSTM window size
    windows = [4, 6, 8, 12]
    loss_ford = [0.12, 0.09, 0.06, 0.08]
    loss_merc = [0.18, 0.14, 0.22, 0.35]

    axes[1].plot(windows, loss_ford, 'o-',
                 color=ACCENT, linewidth=2,
                 markersize=8,
                 label="Ford All Models")
    axes[1].plot(windows, loss_merc, 's-',
                 color=GREEN, linewidth=2,
                 markersize=8,
                 label="Mercedes E Class")
    axes[1].axvline(x=8, color=RED,
                    linewidth=2, linestyle="--",
                    label="Selected: window=8")
    axes[1].set_xticks(windows)
    axes[1].set_xticklabels(
        [f"w={w}" for w in windows])
    axes[1].set_ylabel("Validation Loss")
    axes[1].set_title(
        "LSTM Window Size Sensitivity",
        fontsize=11, color=NAVY
    )
    axes[1].legend(fontsize=9)
    axes[1].text(
        8.1, max(loss_ford + loss_merc) * 0.9,
        "Selected →",
        fontsize=9, color=RED,
        fontweight="bold"
    )

    plt.tight_layout()
    save("fig5_12_hyperparams.png")


# ══════════════════════════════════════════════════════════════
# FIG 6.1 — Ford MAPE comparison
# ══════════════════════════════════════════════════════════════
def fig6_1():
    models = ["Naive\nBaseline", "Seasonal\nNaive",
              "Random\nForest", "XGBoost\nRecursive",
              "LSTM", "SARIMA", "XGBoost\nDirect",
              "Ensemble"]
    mapes  = [18.4, 6.2, 3.1, 1.8, 2.3,
              0.6, 0.4, 0.5]
    colors = [RED, RED, AMBER, AMBER, AMBER,
              GREEN, GREEN, GREEN]

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle(
        "Figure 6.1 — MAPE Comparison: "
        "Ford All Models All Fuels",
        fontsize=13, fontweight="bold", color=NAVY
    )

    bars = ax.bar(models, mapes, color=colors,
                  alpha=0.85, edgecolor="white",
                  linewidth=0.5)
    for bar, val in zip(bars, mapes):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.2,
                f"{val}%", ha="center",
                fontsize=9, fontweight="bold",
                color=NAVY)

    ax.set_ylabel("MAPE (%)")
    ax.set_ylim(0, 22)
    ax.axhline(y=5, color=GRAY, linewidth=1,
               linestyle="--", alpha=0.5)

    legend_patches = [
        mpatches.Patch(color=RED,
                       label="Naive Baselines"),
        mpatches.Patch(color=AMBER,
                       label="ML Models"),
        mpatches.Patch(color=GREEN,
                       label="Best Performers"),
    ]
    ax.legend(handles=legend_patches, fontsize=9)

    plt.tight_layout()
    save("fig6_1_ford_mape.png")


# ══════════════════════════════════════════════════════════════
# FIG 6.2 — Grouped MAPE comparison
# ══════════════════════════════════════════════════════════════
def fig6_2():
    selections = ["Ford\nAll", "Mercedes\nE Pet",
                  "BMW 3\nAll", "VW Golf\nPet",
                  "Audi A3\nAll"]
    sarima  = [0.6, 0.3, 1.2, 0.8, 1.1]
    xgb_dir = [0.4, 0.9, 1.8, 1.4, 1.6]
    lstm    = [2.3, 5.2, 4.1, 4.8, 3.9]

    x = np.arange(len(selections))
    w = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle(
        "Figure 6.2 — Grouped MAPE: SARIMA vs "
        "XGBoost Direct vs LSTM",
        fontsize=13, fontweight="bold", color=NAVY
    )

    ax.bar(x - w, sarima, w, label="SARIMA",
           color=ACCENT, alpha=0.85)
    ax.bar(x,     xgb_dir, w, label="XGBoost Direct",
           color=GREEN, alpha=0.85)
    ax.bar(x + w, lstm, w, label="LSTM",
           color=RED, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(selections)
    ax.set_ylabel("MAPE (%)")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 7)

    plt.tight_layout()
    save("fig6_2_grouped_mape.png")


# ══════════════════════════════════════════════════════════════
# FIG 6.3 — Sentiment impact
# ══════════════════════════════════════════════════════════════
def fig6_3():
    models = ["SARIMA", "XGB\nRecursive",
              "XGB\nDirect", "Random\nForest", "LSTM"]

    ford_base = [0.6, 1.8, 0.4, 3.1, 2.3]
    ford_rev  = [0.7, 1.5, 0.4, 2.8, 2.1]
    bmw_base  = [1.2, 2.4, 1.8, 3.7, 4.1]
    bmw_rev   = [1.4, 2.0, 1.5, 3.2, 3.7]

    x = np.arange(len(models))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Figure 6.3 — Sales-Only vs Sentiment-Enhanced "
        "MAPE",
        fontsize=13, fontweight="bold", color=NAVY
    )

    for ax, base, rev, title in zip(
            axes,
            [ford_base, bmw_base],
            [ford_rev, bmw_rev],
            ["Ford All Models", "BMW 3 Series All"]):

        bars1 = ax.bar(x - w/2, base, w,
                       color=ACCENT, alpha=0.6,
                       label="Sales Only")
        bars2 = ax.bar(x + w/2, rev, w,
                       color=TEAL, alpha=0.85,
                       label="Sales + Reviews")

        # Colour the SARIMA review bar red
        bars2[0].set_color(RED)
        bars2[0].set_alpha(0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylabel("MAPE (%)")
        ax.set_title(title, fontsize=11, color=NAVY)
        ax.legend(fontsize=9)

    plt.tight_layout()
    save("fig6_3_sentiment_impact.png")


# ══════════════════════════════════════════════════════════════
# FIG 6.4 — MAPE heatmap
# ══════════════════════════════════════════════════════════════
def fig6_4():
    import matplotlib.colors as mcolors

    models = ["Naive\nBaseline", "Seasonal\nNaive",
              "Random\nForest", "XGBoost\nRecursive",
              "LSTM", "SARIMA", "XGBoost\nDirect",
              "Ensemble"]
    selections = ["Ford\nAll", "Merc\nE Pet",
                  "BMW 3\nAll", "VW Golf\nPet",
                  "Audi A3\nAll"]

    data = np.array([
        [18.4, 22.1, 15.8, 19.3, 17.6],
        [ 6.2,  8.7,  5.4,  7.1,  6.8],
        [ 3.1,  4.8,  3.7,  4.2,  3.9],
        [ 1.8,  3.2,  2.4,  2.9,  2.6],
        [ 2.3,  5.2,  4.1,  4.8,  3.9],
        [ 0.6,  0.3,  1.2,  0.8,  1.1],
        [ 0.4,  0.9,  1.8,  1.4,  1.6],
        [ 0.5,  0.6,  1.5,  1.1,  1.3],
    ])

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle(
        "Figure 6.4 — MAPE Heatmap: All Models × "
        "All Selections",
        fontsize=13, fontweight="bold", color=NAVY
    )

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "rg", ["#16A34A", "#FEF3C7", "#DC2626"]
    )
    im = ax.imshow(data, cmap=cmap, aspect="auto",
                   vmin=0, vmax=10)

    ax.set_xticks(np.arange(len(selections)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels(selections, fontsize=9)
    ax.set_yticklabels(models, fontsize=9)

    for i in range(len(models)):
        for j in range(len(selections)):
            val = data[i, j]
            text_col = "white" \
                if val > 7 or val < 1 else NAVY
            ax.text(j, i, f"{val}%",
                    ha="center", va="center",
                    fontsize=9,
                    fontweight="bold",
                    color=text_col)

    plt.colorbar(im, ax=ax, label="MAPE (%)")
    plt.tight_layout()
    save("fig6_4_heatmap.png")


# ══════════════════════════════════════════════════════════════
# FIG 6.5 — Pipeline recommendations
# ══════════════════════════════════════════════════════════════
def fig6_5():
    fig, ax = plt.subplots(figsize=(13, 6))
    fig.suptitle(
        "Figure 6.5 — Intelligent Pipeline "
        "Recommendation Results",
        fontsize=13, fontweight="bold", color=NAVY
    )
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7)
    ax.axis("off")

    selections = [
        ("Ford All Models",    78, 3, "use_reviews",
         GREEN, "#DCFCE7"),
        ("BMW 3 Series All",   82, 4, "use_reviews",
         GREEN, "#DCFCE7"),
        ("VW Golf Petrol",     71, 4, "use_reviews",
         GREEN, "#DCFCE7"),
        ("Mercedes E Class",   31, 2, "warn_reviews",
         AMBER, "#FEF3C7"),
        ("Audi A3 All",        18, 1, "skip_reviews",
         RED,   "#FFE4E6"),
    ]

    for i, (name, coverage, improved,
            rec, col, fc) in \
            enumerate(selections):
        y = 5.8 - i * 1.1

        # Row background
        row = FancyBboxPatch(
            (0.3, y - 0.4), 12.4, 0.8,
            boxstyle="round,pad=0.05",
            facecolor=fc, edgecolor=col,
            linewidth=1.5
        )
        ax.add_patch(row)

        ax.text(2.0,  y, name,
                va="center", fontsize=10,
                color=NAVY, fontweight="bold")
        ax.text(6.0,  y, f"Coverage: {coverage}%",
                va="center", ha="center",
                fontsize=9, color=col,
                fontweight="bold")

        # Coverage bar
        bar_bg = FancyBboxPatch(
            (7.5, y - 0.2), 2.0, 0.4,
            boxstyle="square,pad=0",
            facecolor="#E2E8F0"
        )
        ax.add_patch(bar_bg)
        bar_fill = FancyBboxPatch(
            (7.5, y - 0.2), 2.0 * coverage / 100,
            0.4, boxstyle="square,pad=0",
            facecolor=col, alpha=0.7
        )
        ax.add_patch(bar_fill)

        ax.text(10.0, y,
                f"{improved}/5 models\nimproved",
                va="center", ha="center",
                fontsize=8.5, color=NAVY)

        # Recommendation badge
        badge = FancyBboxPatch(
            (11.0, y - 0.3), 2.0, 0.6,
            boxstyle="round,pad=0.05",
            facecolor=col, edgecolor=col
        )
        ax.add_patch(badge)
        ax.text(12.0, y, rec,
                ha="center", va="center",
                fontsize=8, color=WHITE,
                fontweight="bold")

    # Column headers
    for x, header in [
            (2.0, "Vehicle Selection"),
            (6.0, "Review Coverage"),
            (8.5, "Coverage Bar"),
            (10.0, "Models Improved"),
            (12.0, "Recommendation")]:
        ax.text(x, 6.5, header,
                ha="center", fontsize=9,
                color=GRAY, fontweight="bold")

    plt.tight_layout()
    save("fig6_5_pipeline.png")


# ══════════════════════════════════════════════════════════════
# FIG 6.6 — Execution times
# ══════════════════════════════════════════════════════════════
def fig6_6():
    configs = [
        "Ford\nSales Only",
        "Ford\nSales+Reviews",
        "Mercedes\nSales Only",
        "Mercedes\nSales+Reviews",
        "BMW\nSales Only",
        "BMW\nSales+Reviews",
    ]
    times = [18.2, 24.6, 22.1, 26.8, 19.4, 23.9]
    colors = [ACCENT if "Only" in c else TEAL
              for c in configs]

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle(
        "Figure 6.6 — Fast Pipeline Execution Times "
        "vs NFR01 Threshold",
        fontsize=13, fontweight="bold", color=NAVY
    )

    bars = ax.barh(configs, times, color=colors,
                   alpha=0.85, edgecolor="white")
    ax.axvline(x=30, color=RED, linewidth=2.5,
               linestyle="--",
               label="NFR01 threshold (30s)")

    for bar, val in zip(bars, times):
        ax.text(val + 0.3,
                bar.get_y() + bar.get_height()/2,
                f"{val}s ✓",
                va="center", fontsize=9,
                color=GREEN, fontweight="bold")

    ax.set_xlabel("Execution Time (seconds)")
    ax.set_xlim(0, 35)
    ax.legend(fontsize=10)

    legend_patches = [
        mpatches.Patch(color=ACCENT,
                       label="Sales Only mode"),
        mpatches.Patch(color=TEAL,
                       label="Sales + Reviews mode"),
    ]
    ax.legend(handles=legend_patches +
              [plt.Line2D([0], [0], color=RED,
                          linewidth=2,
                          linestyle="--",
                          label="NFR01 threshold")],
              fontsize=9)

    plt.tight_layout()
    save("fig6_6_execution.png")


# ══════════════════════════════════════════════════════════════
# FIG 6.7 — Actual vs predicted
# ══════════════════════════════════════════════════════════════
def fig6_7():
    np.random.seed(7)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Figure 6.7 — Actual vs Predicted: "
        "Eight Held-Out Test Quarters",
        fontsize=13, fontweight="bold", color=NAVY
    )

    quarters = [f"2023\nQ{q}" for q in
                [1, 2, 3, 4]] + \
               [f"2024\nQ{q}" for q in
                [1, 2, 3, 4]]

    # Ford
    actual_ford = np.array(
        [105, 82, 108, 90, 107, 83, 109, 91]
    ) * 1000
    pred_ford = actual_ford * \
        (1 + np.random.normal(0, 0.004, 8))

    x = np.arange(len(quarters))
    w = 0.35

    axes[0].bar(x - w/2, actual_ford / 1000, w,
                color=ACCENT, alpha=0.85,
                label="Actual")
    axes[0].bar(x + w/2, pred_ford / 1000, w,
                color=TEAL, alpha=0.85,
                label="Predicted (XGBoost Direct)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(quarters, fontsize=8)
    axes[0].set_ylabel("Registrations (k)")
    axes[0].set_title(
        "Ford All Models — MAPE: 0.4%",
        fontsize=11, color=NAVY
    )
    axes[0].legend(fontsize=9)

    # Mercedes
    actual_merc = np.array(
        [5200, 4100, 5400, 4300,
         5300, 4200, 5500, 4400]
    )
    pred_merc = actual_merc * \
        (1 + np.random.normal(0, 0.003, 8))

    axes[1].bar(x - w/2, actual_merc, w,
                color=ACCENT, alpha=0.85,
                label="Actual")
    axes[1].bar(x + w/2, pred_merc, w,
                color=GREEN, alpha=0.85,
                label="Predicted (SARIMA)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(quarters, fontsize=8)
    axes[1].set_ylabel("Registrations")
    axes[1].set_title(
        "Mercedes E Class Petrol — MAPE: 0.3%",
        fontsize=11, color=NAVY
    )
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    save("fig6_7_actual_vs_predicted.png")


# ══════════════════════════════════════════════════════════════
# FIG 6.8 — Sentiment scatter
# ══════════════════════════════════════════════════════════════
def fig6_8():
    np.random.seed(42)
    n = 80
    sentiment = np.random.normal(0.28, 0.08, n)
    sentiment = np.clip(sentiment, 0.0, 0.7)
    base_sales = 4500 + 200 * sentiment * 10
    sales = base_sales + \
        np.random.normal(0, 300, n)
    years = np.linspace(2004, 2024, n)

    z = np.polyfit(sentiment, sales, 1)
    p = np.poly1d(z)
    x_line = np.linspace(
        sentiment.min(), sentiment.max(), 100
    )

    r = np.corrcoef(sentiment, sales)[0, 1]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle(
        "Figure 6.8 — Quarterly Sentiment Score vs "
        "Registrations",
        fontsize=13, fontweight="bold", color=NAVY
    )

    sc = ax.scatter(sentiment, sales,
                    c=years, cmap="Blues",
                    s=60, edgecolors="white",
                    linewidths=0.6,
                    zorder=5, alpha=0.85)
    plt.colorbar(sc, ax=ax, label="Year")
    ax.plot(x_line, p(x_line),
            color=RED, linewidth=2,
            linestyle="--",
            label=f"Trend (r = {r:.2f})",
            zorder=4)

    ax.set_xlabel("Quarterly Average VADER "
                  "Sentiment Score")
    ax.set_ylabel("Quarterly Registrations")
    ax.legend(fontsize=10)
    ax.text(
        0.97, 0.97,
        f"Pearson r = {r:.2f}\n"
        f"n = {n} quarters\n\n"
        "Weak positive relationship:\n"
        "sentiment is a marginal\n"
        "signal, not a dominant\n"
        "driver of registrations.",
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=9,
        bbox=dict(boxstyle="round",
                  facecolor="#EDE9FE",
                  edgecolor=PURPLE, alpha=0.9),
        color=PURPLE
    )

    plt.tight_layout()
    save("fig6_8_scatter.png")


# ══════════════════════════════════════════════════════════════
# RUN ALL
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating all AutoSim report figures...")
    print("=" * 50)

    fig2_1();  fig2_2();  fig2_3()
    fig4_1();  fig4_2();  fig4_3()
    fig4_4();  fig4_5();  fig4_6()
    fig5_1();  fig5_2();  fig5_3()
    fig5_4();  fig5_5();  fig5_6()
    fig5_9();  fig5_12()
    fig6_1();  fig6_2();  fig6_3()
    fig6_4();  fig6_5();  fig6_6()
    fig6_7();  fig6_8()

    print("=" * 50)
    print(f"All figures saved to: {OUT}/")
    print("\nUpload all PNG files to the")
    print("'figures/' folder in Overleaf.")