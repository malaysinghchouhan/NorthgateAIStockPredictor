"""Classical ML models: Linear/Ridge, RandomForest, XGBoost, SVR."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False


def make_models(random_state=42):
    models = {
        "linear": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=random_state, n_jobs=-1),
        "svr": SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale"),
    }
    if XGB_AVAILABLE:
        models["xgboost"] = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=random_state, n_jobs=-1)
    return models


def directional_accuracy(y_true, y_pred):
    # compare sign of change vs previous actual? Use sign of predicted vs actual returns proxy: sign(pred - prev) vs sign(true - prev)
    # Here we approximate: sign of prediction error direction relative to last observed? 
    # Simpler: % days where sign(y_pred - y_prev) == sign(y_true - y_prev). Need y_prev. Fallback: sign(y_pred) vs sign(y_true) for returns.
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    # if targets are prices, convert to direction via diff
    if np.all(yp >= 0) and np.all(yt >= 0) and np.mean(yp) > 1:
        # prices: direction = sign(diff)
        true_dir = np.sign(np.diff(yt))
        pred_dir = np.sign(np.diff(yp))
        return float(np.mean(true_dir == pred_dir)) if len(true_dir) else 0.0
    else:
        return float(np.mean(np.sign(yt) == np.sign(yp)))


def evaluate_predictions(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100)
    r2 = float(r2_score(y_true, y_pred))
    da = directional_accuracy(y_true, y_pred)
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2, "dir_acc": da}


def cv_timeseries(X, y, model, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    metrics_list = []
    for tr_idx, te_idx in tscv.split(X):
        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]
        scaler = StandardScaler().fit(Xtr)
        m = model.__class__(**model.get_params()) if hasattr(model, "get_params") else model
        try:
            m.fit(scaler.transform(Xtr), ytr)
        except Exception:
            m = model
            m.fit(scaler.transform(Xtr), ytr)
        pred = m.predict(scaler.transform(Xte))
        metrics_list.append(evaluate_predictions(yte, pred))
    # average
    avg = {}
    for k in metrics_list[0]:
        avg[k] = float(np.mean([m[k] for m in metrics_list]))
    return avg


def train_and_evaluate(X, y, test_size=0.15, val_size=0.15, random_state=42):
    """Chronological split; returns dict model_name -> {model, scaler, metrics, pred_test}."""
    n = len(X)
    test_n = int(n * test_size)
    val_n = int(n * val_size)
    train_n = n - test_n - val_n
    X_train, y_train = X[:train_n], y[:train_n]
    X_val, y_val = X[train_n:train_n+val_n], y[train_n:train_n+val_n]
    X_test, y_test = X[train_n+val_n:], y[train_n+val_n:]

    scaler = StandardScaler().fit(X_train)
    Xtr_s = scaler.transform(X_train)
    Xval_s = scaler.transform(X_val)
    Xte_s = scaler.transform(X_test)

    models = make_models(random_state)
    results = {}
    for name, m in models.items():
        try:
            m.fit(Xtr_s, y_train)
            # val metrics
            val_pred = m.predict(Xval_s)
            test_pred = m.predict(Xte_s)
            results[name] = {
                "model": m,
                "scaler": scaler,
                "val_metrics": evaluate_predictions(y_val, val_pred),
                "test_metrics": evaluate_predictions(y_test, test_pred),
                "test_pred": test_pred,
                "y_test": y_test,
            }
        except Exception as e:
            results[name] = {"error": str(e)}
    return results, (X_train, y_train, X_val, y_val, X_test, y_test, scaler)


def naive_baseline(y_test, y_prev):
    # random walk: pred = previous value
    # y_prev: last train value repeated? We'll compute from y series: pred[t] = y[t-1]
    return y_prev
