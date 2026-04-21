"""
models_reviews.py
-----------------
Review-enhanced versions of the forecasting models.
Each model here takes the combined sales+reviews DataFrame
and adds sentiment features alongside the standard lag and time features.

Models included:
  - SARIMAX               (SARIMA with sentiment as exogenous variable)
  - Random Forest + Reviews
  - XGBoost Recursive + Reviews
  - XGBoost Direct Multi-Horizon + Reviews  (no recursive drift)
  - LSTM Multivariate + Reviews
"""

import numpy as np
import pandas as pd
import warnings

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

from utils import backtest_result, future_index
from models_sales import _find_best_sarima_order

# Sentiment feature columns pulled from the combined DataFrame
REVIEW_FEAT_COLS = [
    "avg_sentiment", "review_count", "avg_rating",
    "pct_positive", "pct_negative"
]

def _get_review_feats(combined):
    """Return whichever review columns are present in the combined DataFrame."""
    return [c for c in REVIEW_FEAT_COLS if c in combined.columns]


# =========================================================
# SARIMAX
# Extends SARIMA by adding avg_sentiment as an exogenous variable.
# For future forecasting, presents three sentiment scenarios
# (neutral / high / low) since future sentiment is unknown.
# =========================================================

def _prepare_exog(combined, col="avg_sentiment"):
    """
    Returns exog aligned to combined index, same length as sales.
    Ensures no size mismatch even when review coverage is sparse.
    """
    sales = combined["sales"]
    exog  = combined[col].reindex(sales.index).ffill().fillna(0.0)
    return exog

def backtest_sarimax(combined, test_periods=8, exog_col="avg_sentiment"):
    """
    Trains on sales + sentiment, evaluates on held-out test period
    using ACTUAL historical sentiment — no data leakage.
    """
    sales      = combined["sales"].dropna()
    exog       = _prepare_exog(combined, exog_col).reindex(sales.index).fillna(0.0)

    # Guard: need enough data
    if len(sales) <= test_periods + 4:
        raise ValueError(f"Not enough data for SARIMAX backtest (have {len(sales)}, need >{test_periods+4})")

    train_sales = sales.iloc[:-test_periods]
    test_sales  = sales.iloc[-test_periods:]
    train_exog  = exog.iloc[:-test_periods].values.reshape(-1, 1)
    test_exog   = exog.iloc[-test_periods:].values.reshape(-1, 1)

    # Ensure sizes match exactly
    assert len(train_exog) == len(train_sales), "train exog/endog mismatch"
    assert len(test_exog)  == test_periods,     "test exog length mismatch"

    fit, order, seas, aic = _find_best_sarima_order(
        train_sales, exog=train_exog
    )
    print(f"  [SARIMAX] Best order: {order}, seasonal: {seas}, AIC: {aic:.1f}")
    pred = fit.get_forecast(steps=test_periods, exog=test_exog).predicted_mean
    return backtest_result("SARIMAX (sales + sentiment)", test_sales, pred.values)

def forecast_sarimax_scenarios(combined, steps=20, exog_col="avg_sentiment", delta=0.1):
    """
    Produces three future forecasts under different sentiment assumptions:
      neutral → sentiment stays at recent average
      high    → sentiment improves by delta
      low     → sentiment declines by delta
    """
    sales = combined["sales"].dropna()
    exog  = _prepare_exog(combined, exog_col).reindex(sales.index).fillna(0.0)

    # Ensure exact alignment before fitting
    exog_vals = exog.values.reshape(-1, 1)
    assert len(exog_vals) == len(sales), f"exog/endog mismatch: {len(exog_vals)} vs {len(sales)}"

    fit, order, seas, aic = _find_best_sarima_order(
        sales, exog=exog_vals
    )
    print(f"  [SARIMAX forecast] order: {order}, seasonal: {seas}, AIC: {aic:.1f}")

    future_idx = future_index(sales.index[-1], steps)
    base_sent  = float(exog.tail(4).mean())
    scenarios  = {
        "neutral": np.full(steps, base_sent),
        "high":    np.full(steps, np.clip(base_sent + delta, -1, 1)),
        "low":     np.full(steps, np.clip(base_sent - delta, -1, 1)),
    }

    results, ci_dict = {}, {}
    for name, fut_exog in scenarios.items():
        fc = fit.get_forecast(steps=steps, exog=fut_exog.reshape(-1, 1))
        results[name] = pd.Series(fc.predicted_mean.values, index=future_idx)
        ci = fc.conf_int(alpha=0.05)
        ci.index = future_idx
        ci_dict[name] = ci

    print(f"  [SARIMAX] Scenarios: neutral={base_sent:.3f}, "
          f"high={np.clip(base_sent+delta,-1,1):.3f}, "
          f"low={np.clip(base_sent-delta,-1,1):.3f}")
    return pd.DataFrame(results), ci_dict, base_sent


# =========================================================
# RANDOM FOREST + REVIEWS
# =========================================================

def backtest_rf_with_reviews(combined, test_periods=8, lags=4):
    rev_feats = _get_review_feats(combined)
    df = pd.DataFrame({"y": combined["sales"]})
    for i in range(1, lags + 1):
        df[f"lag_{i}"] = df["y"].shift(i)
    for col in rev_feats:
        df[col] = combined[col].values
    df = df.dropna()

    feat_cols   = [c for c in df.columns if c != "y"]
    train, test = df.iloc[:-test_periods], df.iloc[-test_periods:]
    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(train[feat_cols], train["y"])
    return backtest_result("RF (lags + reviews)", test["y"], model.predict(test[feat_cols]))


# =========================================================
# XGBOOST RECURSIVE + REVIEWS
# =========================================================

def _create_xgb_features_with_reviews(combined, lags=4):
    rev_feats = _get_review_feats(combined)
    df = combined[["sales"] + rev_feats].copy().rename(columns={"sales": "y"})
    for i in range(1, lags + 1):
        df[f"lag_{i}"] = df["y"].shift(i)
    df["t"]       = np.arange(len(df))
    df["year"]    = combined.index.year
    df["quarter"] = combined.index.quarter
    return df.dropna()

def backtest_xgb_with_reviews(combined, test_periods=8, lags=4):
    df        = _create_xgb_features_with_reviews(combined, lags)
    feat_cols = [c for c in df.columns if c != "y"]
    train, test = df.iloc[:-test_periods], df.iloc[-test_periods:]
    model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                         subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
    model.fit(train[feat_cols], train["y"])
    return backtest_result("XGBoost (lags + time + reviews)",
                           test["y"], model.predict(test[feat_cols]))


# =========================================================
# XGBOOST DIRECT MULTI-HORIZON + REVIEWS
# Same direct (no-drift) approach as models_sales.py but
# with review features added at each horizon's training step.
# For future quarters, last known sentiment values are carried forward.
# =========================================================

def _create_direct_features_with_reviews(combined, lags=8):
    rev_feats = _get_review_feats(combined)
    df = pd.DataFrame({"y": combined["sales"]})
    for i in range(1, lags + 1):
        df[f"lag_{i}"] = df["y"].shift(i)
    df["t"]       = np.arange(len(df))
    df["year"]    = combined.index.year
    df["quarter"] = combined.index.quarter
    for col in rev_feats:
        df[col] = combined[col].values
    return df.dropna()

def backtest_xgb_direct_with_reviews(combined, test_periods=8, lags=8):
    df_feat    = _create_direct_features_with_reviews(combined, lags)
    feat_cols  = [c for c in df_feat.columns if c != "y"]
    n          = len(df_feat)
    test_start = n - test_periods
    preds      = np.zeros(test_periods)

    for h in range(1, test_periods + 1):
        target_idx  = np.arange(lags + h - 1, n - (test_periods - h))
        feature_idx = target_idx - (h - 1)
        if len(target_idx) < 5:
            preds[h - 1] = float(combined["sales"].iloc[-(test_periods - h + 1)])
            continue
        model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                             subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
        model.fit(df_feat[feat_cols].iloc[feature_idx].values,
                  df_feat["y"].iloc[target_idx].values)
        preds[h - 1] = float(model.predict(
            df_feat[feat_cols].iloc[test_start - 1].values.reshape(1, -1))[0])

    test_idx = combined.index[-test_periods:]
    return backtest_result(
        "XGBoost Direct + Reviews",
        pd.Series(combined["sales"].values[-test_periods:], index=test_idx),
        preds
    )

def forecast_xgb_direct_with_reviews(combined, steps=20, lags=8):
    """
    Future review values are unknown — last known sentiment is carried forward,
    the same neutral assumption used by SARIMAX neutral scenario.
    """
    df_feat    = _create_direct_features_with_reviews(combined, lags)
    feat_cols  = [c for c in df_feat.columns if c != "y"]
    n          = len(df_feat)
    future_idx = future_index(combined.index[-1], steps)
    preds      = []

    for h in range(1, steps + 1):
        max_feat_row = n - h
        if max_feat_row < 5:
            preds.append(float(combined["sales"].iloc[-1]))
            continue
        X_train = df_feat[feat_cols].iloc[:max_feat_row].values
        y_train = df_feat["y"].iloc[h - 1 : max_feat_row + h - 1].values
        min_len = min(len(X_train), len(y_train))
        model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                             subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
        model.fit(X_train[:min_len], y_train[:min_len])
        preds.append(float(model.predict(
            df_feat[feat_cols].iloc[-1].values.reshape(1, -1))[0]))

    return pd.Series(preds, index=future_idx, name="xgb_direct_reviews_forecast")


# =========================================================
# LSTM MULTIVARIATE + REVIEWS
# Feeds sequences of (sales + review features) into the LSTM
# rather than sales alone. The model learns temporal patterns
# across all signals simultaneously.
# =========================================================

def backtest_lstm_with_reviews(combined, test_periods=8, window=8, epochs=100, batch_size=4):
    feat_cols = ["sales"] + _get_review_feats(combined)
    df        = combined[feat_cols].copy().asfreq("QS").dropna(subset=["sales"])

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df.values)

    X, y = [], []
    for i in range(window, len(scaled)):
        X.append(scaled[i - window:i, :])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)

    X_tr, X_te = X[:-test_periods], X[-test_periods:]
    y_tr, y_te = y[:-test_periods], y[-test_periods:]

    model = Sequential([Input(shape=(window, X.shape[2])),
                        LSTM(64, activation="tanh", return_sequences=True),
                        Dropout(0.2),
                        LSTM(32, activation="tanh"),
                        Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_tr, y_tr, epochs=epochs, batch_size=batch_size, verbose=0,
              validation_split=0.15,
              callbacks=[EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)])

    pred_sc = model.predict(X_te, verbose=0).flatten()

    dummy_pred = np.zeros((len(pred_sc), scaled.shape[1]))
    dummy_pred[:, 0] = pred_sc
    pred = scaler.inverse_transform(dummy_pred)[:, 0]

    dummy_true = np.zeros((len(y_te), scaled.shape[1]))
    dummy_true[:, 0] = y_te
    y_true = scaler.inverse_transform(dummy_true)[:, 0]

    idx = combined.index[-test_periods:]
    return backtest_result("LSTM (multivariate + reviews)", pd.Series(y_true, index=idx), pred)