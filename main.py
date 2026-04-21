"""
main.py
-------
AutoSim — UK Vehicle Registration Forecasting System

Run this file with the IDE Run button to launch the web application.
The app will open automatically in your browser at http://localhost:8501

Project structure:
  main.py           ← you are here — Run this to start the app
  appy.py           ← Streamlit application (all pages and UI)
  utils.py          ← shared helpers (fuzzy match, metrics, date utils)
  data_loader.py    ← loads and preprocesses sales + review data
  models_sales.py   ← all sales-only models (SARIMA, RF, XGBoost, LSTM)
  models_reviews.py ← review-enhanced models (SARIMAX, RF+, XGBoost+, LSTM+)
  sentiment.py      ← standalone sentiment analysis module
  pipeline.py       ← orchestrates everything (quality check, smart pipeline)

Required data files (place in the same folder as main.py):
  df_VEH0120_GB.csv   ← UK vehicle registration data from DVLA/DfT
  Review.csv          ← Edmunds consumer review dataset
"""

import subprocess
import sys
import os


def run_app():
    """Launch the AutoSim Streamlit application."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    app_file = os.path.join(base_dir, "appy.py")

    # ── Verify app file exists ────────────────────────────
    if not os.path.exists(app_file):
        print("ERROR: appy.py not found in the same folder as main.py.")
        print(f"Expected location: {app_file}")
        sys.exit(1)

    # ── Warn if data files are missing ───────────────────
    required_files = ["df_VEH0120_GB.csv", "Review.csv"]
    missing = [f for f in required_files
               if not os.path.exists(os.path.join(base_dir, f))]
    if missing:
        print("WARNING: The following data files were not found:")
        for f in missing:
            print(f"  - {f}")
        print("The app will start but will display an error until these files are present.\n")

    # ── Launch ────────────────────────────────────────────
    print("=" * 55)
    print("  AutoSim — UK Vehicle Registration Forecasting")
    print("  Starting web application...")
    print("  Open your browser at: http://localhost:8501")
    print("  Press Ctrl+C in this terminal to stop the server")
    print("=" * 55)

    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run", app_file,
            "--server.headless=false",
            "--server.port=8501",
            "--browser.gatherUsageStats=false",
        ],
        check=True
    )


if __name__ == "__main__":
    run_app()