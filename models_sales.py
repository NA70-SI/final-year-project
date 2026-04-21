"""
models_sales.py
---------------
All forecasting models that use SALES DATA ONLY.
No review features here — this is the baseline forecasting layer.

Models included:
  - Naive Baseline
  - Seasonal Naive Baseline
  - SARIMA  (statistical — consistently best performer)
  - Random Forest  (tree-based, lag bug fixed)
  - XGBoost Recursive  (tree-based with time features, flat-line bug fixed)
  - XGBoost Direct Multi-Horizon  (no recursive drift — academically stronger)
  - LSTM  (deep learning, val_loss early stopping fixed)
  - Ensemble  (average of SARIMA + XGBoost Direct + LSTM)
"""

import warnings
import numpy as np
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

from utils import backtest_result, future_index


# =========================================================
# BASELINES
# Simple benchmarks — any real model must beat these.
# =========================================================

def backtest_naive(ts_sales, test_periods=8):
    """Predict next quarter = last known quarter (flat line)."""
    test    = ts_sales.iloc[-test_periods:]
    history = list(ts_sales.iloc[:-test_periods].values)
    preds   = []
    for _ in range(test_periods):
        preds.append(history[-1])
        history.append(history[-1])
    return backtest_result("Naive Baseline", test, preds)

def backtest_seasonal_naive(ts_sales, test_periods=8, period=4):
    """Predict next quarter = same quarter one year ago."""
    test  = ts_sales.iloc[-test_periods:]
    preds = []
    for i in range(test_periods):
        pos = len(ts_sales) - test_periods + i
        src = pos - period
        preds.append(float(ts_sales.iloc[src]) if src >= 0 else float(ts_sales.iloc[0]))
    return backtest_result("Seasonal Naive (same quarter last year)", test, preds)

def forecast_naive(ts_sales, steps=20):
    last_val = float(ts_sales.iloc[-1])
    return pd.Series([last_val] * steps,
                     index=future_index(ts_sales.index[-1], steps),
                     name="naive_forecast")

def forecast_seasonal_naive(ts_sales, steps=20, period=4):
    idx   = future_index(ts_sales.index[-1], steps)
    n     = len(ts_sales)
    preds = [float(ts_sales.iloc[n - period + (i % period)]) for i in range(steps)]
    return pd.Series(preds, index=idx, name="seasonal_naive_forecast")


# =========================================================
# SARIMA
# Statistical model — grid search selects best parameters by AIC.
# =========================================================

_SARIMA_CANDIDATE_ORDERS = [
    ((1, 1, 1), (1, 1, 1, 4)),
    ((0, 1, 1), (0, 1, 1, 4)),
    ((1, 1, 0), (1, 1, 0, 4)),
    ((2, 1, 1), (1, 1, 1, 4)),
    ((1, 1, 2), (0, 1, 1, 4)),
    ((0, 1, 1), (1, 1, 0, 4)),
]

def _find_best_sarima_order(train_series, exog=None):
    """Grid search over candidate SARIMA orders, returns best fit by AIC."""
    best_aic, best_fit = np.inf, None
    best_order, best_seas = (1, 1, 1), (1, 1, 1, 4)

    for order, seas_order in _SARIMA_CANDIDATE_ORDERS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = SARIMAX(
                    train_series, exog=exog,
                    order=order, seasonal_order=seas_order,
                    enforce_stationarity=False, enforce_invertibility=False
                )
                fit = m.fit(disp=False)
                if fit.aic < best_aic:
                    best_aic, best_fit = fit.aic, fit
                    best_order, best_seas = order, seas_order
        except Exception:
            continue

    if best_fit is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = SARIMAX(train_series, exog=exog,
                        order=(1,1,1), seasonal_order=(1,1,1,4),
                        enforce_stationarity=False, enforce_invertibility=False)
            best_fit = m.fit(disp=False)
            best_order, best_seas = (1,1,1), (1,1,1,4)
            best_aic = best_fit.aic

    return best_fit, best_order, best_seas, best_aic

def fit_best_sarima(train_series):
    fit, order, seas, aic = _find_best_sarima_order(train_series)
    print(f"  [SARIMA]  Best order: {order}, seasonal: {seas}, AIC: {aic:.1f}")
    return fit, order, seas

def backtest_sarima(ts_sales, test_periods=8):
    train = ts_sales.iloc[:-test_periods]
    test  = ts_sales.iloc[-test_periods:]
    fit, _, _ = fit_best_sarima(train)
    pred = fit.get_forecast(steps=test_periods).predicted_mean
    return backtest_result("SARIMA (sales only)", test, pred.values)

def forecast_sarima(ts_sales, steps=20):
    """Full-history SARIMA forecast with 95% confidence interval."""
    fit, _, _ = fit_best_sarima(ts_sales)
    fc  = fit.get_forecast(steps=steps)
    idx = future_index(ts_sales.index[-1], steps)
    mean = fc.predicted_mean
    ci   = fc.conf_int(alpha=0.05)
    mean.index = idx
    ci.index   = idx
    return mean, ci.iloc[:, 0], ci.iloc[:, 1]


# =========================================================
# RANDOM FOREST
# Lag bug fixed: lag_1 = most recent quarter (was reversed).
# =========================================================

def _create_lag_features(series, lags=4):
    df = pd.DataFrame({"y": series})
    for i in range(1, lags + 1):
        df[f"lag_{i}"] = df["y"].shift(i)
    return df.dropna()

def backtest_rf(ts_sales, test_periods=8, lags=4):
    df_feat = _create_lag_features(ts_sales, lags)
    train, test = df_feat.iloc[:-test_periods], df_feat.iloc[-test_periods:]
    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(train.drop(columns="y"), train["y"])
    return backtest_result("Random Forest (lag-fixed)",
                           test["y"], model.predict(test.drop(columns="y")))

def forecast_rf(ts_sales, steps=20, lags=4):
    df_feat = _create_lag_features(ts_sales, lags)
    model   = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(df_feat.drop(columns="y"), df_feat["y"])
    history = list(ts_sales.values.astype(float))
    preds   = []
    for _ in range(steps):
        x    = np.array([history[-(i)] for i in range(1, lags + 1)]).reshape(1, -1)
        yhat = float(model.predict(x)[0])
        preds.append(yhat)
        history.append(yhat)
    return pd.Series(preds, index=future_index(ts_sales.index[-1], steps), name="rf_forecast")


# =========================================================
# XGBOOST RECURSIVE
# Flat-line bug fixed by adding time-based features (trend, year, quarter).
# =========================================================

def _create_xgb_features(ts_sales, lags=4):
    df = pd.DataFrame({"y": ts_sales})
    for i in range(1, lags + 1):
        df[f"lag_{i}"] = df["y"].shift(i)
    df["t"]       = np.arange(len(df))
    df["year"]    = ts_sales.index.year
    df["quarter"] = ts_sales.index.quarter
    return df.dropna()

def backtest_xgb(ts_sales, test_periods=8, lags=4):
    df_feat   = _create_xgb_features(ts_sales, lags)
    feat_cols = [c for c in df_feat.columns if c != "y"]
    train, test = df_feat.iloc[:-test_periods], df_feat.iloc[-test_periods:]
    model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                         subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
    model.fit(train[feat_cols], train["y"])
    return backtest_result("XGBoost (lags + time features)",
                           test["y"], model.predict(test[feat_cols]))

def forecast_xgb(ts_sales, steps=20, lags=4):
    df_feat   = _create_xgb_features(ts_sales, lags)
    feat_cols = [c for c in df_feat.columns if c != "y"]
    model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                         subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
    model.fit(df_feat[feat_cols], df_feat["y"])

    history    = list(ts_sales.values.astype(float))
    last_t     = int(df_feat["t"].iloc[-1])
    future_idx = future_index(ts_sales.index[-1], steps)
    preds      = []

    for i, dt in enumerate(future_idx):
        x = np.array(
            [history[-(j)] for j in range(1, lags + 1)] +
            [last_t + i + 1, dt.year, pd.Period(dt, freq="Q").quarter]
        ).reshape(1, -1)
        yhat = float(model.predict(x)[0])
        preds.append(yhat)
        history.append(yhat)

    return pd.Series(preds, index=future_idx, name="xgb_forecast")


# =========================================================
# XGBOOST DIRECT MULTI-HORIZON
# Trains one separate model per future horizon (h=1..steps).
# No recursive feeding — errors never compound over 20 quarters.
# =========================================================

def _create_direct_features(ts_sales, lags=8):
    """Uses 8 lags (vs 4 for recursive) — more context needed for long horizons."""
    df = pd.DataFrame({"y": ts_sales})
    for i in range(1, lags + 1):
        df[f"lag_{i}"] = df["y"].shift(i)
    df["t"]       = np.arange(len(df))
    df["year"]    = ts_sales.index.year
    df["quarter"] = ts_sales.index.quarter
    return df.dropna()

def backtest_xgb_direct(ts_sales, test_periods=8, lags=8):
    df_feat    = _create_direct_features(ts_sales, lags)
    feat_cols  = [c for c in df_feat.columns if c != "y"]
    n          = len(df_feat)
    test_start = n - test_periods
    preds      = np.zeros(test_periods)

    for h in range(1, test_periods + 1):
        target_idx  = np.arange(lags + h - 1, n - (test_periods - h))
        feature_idx = target_idx - (h - 1)
        if len(target_idx) < 5:
            preds[h - 1] = float(ts_sales.iloc[-(test_periods - h + 1)])
            continue
        model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                             subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
        model.fit(df_feat[feat_cols].iloc[feature_idx].values,
                  df_feat["y"].iloc[target_idx].values)
        preds[h - 1] = float(model.predict(
            df_feat[feat_cols].iloc[test_start - 1].values.reshape(1, -1))[0])

    test_idx = ts_sales.index[-test_periods:]
    return backtest_result("XGBoost Direct Multi-Horizon",
                           pd.Series(ts_sales.values[-test_periods:], index=test_idx), preds)

def forecast_xgb_direct(ts_sales, steps=20, lags=8):
    df_feat    = _create_direct_features(ts_sales, lags)
    feat_cols  = [c for c in df_feat.columns if c != "y"]
    n          = len(df_feat)
    future_idx = future_index(ts_sales.index[-1], steps)
    preds      = []

    for h in range(1, steps + 1):
        max_feat_row = n - h
        if max_feat_row < 5:
            preds.append(float(ts_sales.iloc[-1]))
            continue
        X_train = df_feat[feat_cols].iloc[:max_feat_row].values
        y_train = df_feat["y"].iloc[h - 1 : max_feat_row + h - 1].values
        min_len = min(len(X_train), len(y_train))
        model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                             subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
        model.fit(X_train[:min_len], y_train[:min_len])
        preds.append(float(model.predict(
            df_feat[feat_cols].iloc[-1].values.reshape(1, -1))[0]))

    return pd.Series(preds, index=future_idx, name="xgb_direct_forecast")


# =========================================================
# LSTM
# Fixes over original:
#   - window increased from 4 to 8 quarters
#   - monitors val_loss not train_loss for early stopping
#   - Dropout added for regularisation
# =========================================================

def _make_sequences(values, window):
    X, y = [], []
    for i in range(window, len(values)):
        X.append(values[i - window:i])
        y.append(values[i])
    return np.array(X), np.array(y)

def backtest_lstm(ts_sales, test_periods=8, window=8, epochs=100, batch_size=4):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(ts_sales.values.reshape(-1, 1)).flatten()
    X, y   = _make_sequences(scaled, window)
    X_tr, X_te = X[:-test_periods].reshape(-1, window, 1), X[-test_periods:].reshape(-1, window, 1)
    y_tr, y_te = y[:-test_periods], y[-test_periods:]

    model = Sequential([Input(shape=(window, 1)),
                        LSTM(64, activation="tanh", return_sequences=True),
                        Dropout(0.2),
                        LSTM(32, activation="tanh"),
                        Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_tr, y_tr, epochs=epochs, batch_size=batch_size, verbose=0,
              validation_split=0.15,
              callbacks=[EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)])

    pred  = scaler.inverse_transform(model.predict(X_te, verbose=0).reshape(-1, 1)).flatten()
    y_true = scaler.inverse_transform(y_te.reshape(-1, 1)).flatten()
    idx   = ts_sales.index[-test_periods:]
    return backtest_result("LSTM (window=8, val_loss ES)", pd.Series(y_true, index=idx), pred)

def forecast_lstm(ts_sales, steps=20, window=8, epochs=100, batch_size=4):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(ts_sales.values.reshape(-1, 1)).flatten()
    X, y   = _make_sequences(scaled, window)

    model = Sequential([Input(shape=(window, 1)),
                        LSTM(64, activation="tanh", return_sequences=True),
                        Dropout(0.2),
                        LSTM(32, activation="tanh"),
                        Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X.reshape(-1, window, 1), y, epochs=epochs, batch_size=batch_size, verbose=0,
              validation_split=0.15,
              callbacks=[EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)])

    history  = list(scaled)
    preds_sc = []
    for _ in range(steps):
        x_in = np.array(history[-window:]).reshape(1, window, 1)
        yhat = float(model.predict(x_in, verbose=0)[0, 0])
        preds_sc.append(yhat)
        history.append(yhat)

    preds = scaler.inverse_transform(np.array(preds_sc).reshape(-1, 1)).flatten()
    return pd.Series(preds, index=future_index(ts_sales.index[-1], steps), name="lstm_forecast")