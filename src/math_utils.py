"""Financial mathematics from scratch + verification helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd


def simple_return(prices):
    return prices.pct_change()


def log_return(prices):
    return np.log(prices).diff()


def annualize_return(daily_mean, periods=252):
    return daily_mean * periods


def annualize_vol(daily_std, periods=252):
    return daily_std * np.sqrt(periods)


def covariance_matrix(returns: pd.DataFrame):
    return returns.cov()


def correlation_matrix(returns: pd.DataFrame):
    return returns.corr()


def beta(asset_returns, market_returns):
    cov = np.cov(asset_returns, market_returns)[0, 1]
    var_m = np.var(market_returns)
    return cov / (var_m + 1e-12)


def sharpe_ratio(returns, rf=0.0, periods=252):
    r = returns.mean() * periods
    v = returns.std() * np.sqrt(periods)
    return (r - rf) / (v + 1e-12)


def sortino_ratio(returns, rf=0.0, periods=252):
    downside = returns[returns < 0]
    dd = downside.std() * np.sqrt(periods) if len(downside) else 1e-12
    r = returns.mean() * periods
    return (r - rf) / (dd + 1e-12)


def max_drawdown(equity_curve):
    peak = equity_curve.cummax()
    dd = equity_curve / peak - 1
    return float(dd.min())


def calmar_ratio(returns, periods=252):
    ann = returns.mean() * periods
    mdd = max_drawdown((1 + returns).cumprod())
    return ann / (abs(mdd) + 1e-12)


def var_historical(returns, alpha=0.05):
    return float(np.quantile(returns.dropna(), alpha))


def var_parametric(returns, alpha=0.05):
    from scipy import stats
    mu = returns.mean()
    sd = returns.std()
    return float(stats.norm.ppf(alpha, loc=mu, scale=sd))


def gd_linear_regression(X, y, lr=1e-2, epochs=2000):
    """Manual gradient descent linear regression. Returns w, b."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(epochs):
        yhat = X @ w + b
        err = yhat - y
        grad_w = (2.0 / n) * (X.T @ err)
        grad_b = (2.0 / n) * err.sum()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def verify_gd(X, y):
    from sklearn.linear_model import LinearRegression
    w, b = gd_linear_regression(X, y)
    lr = LinearRegression().fit(X, y)
    return {"gd_w": w, "ols_w": lr.coef_, "max_diff": float(np.max(np.abs(w - lr.coef_)))}
