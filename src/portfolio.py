"""Portfolio optimization: MPT, efficient frontier, Monte Carlo, backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def ledoit_wolf_cov(returns: pd.DataFrame) -> np.ndarray:
    lw = LedoitWolf().fit(returns.values)
    return lw.covariance_


def optimize_portfolio(returns: pd.DataFrame, expected_returns=None, risk_free=0.04, target="sharpe", cap=0.30):
    if expected_returns is None:
        mu = returns.mean().values * 252
    else:
        mu = np.asarray(expected_returns) * 252 if np.mean(expected_returns) < 1 else np.asarray(expected_returns)
    # ensure annualized scale
    if mu.mean() < 0.5:
        mu = mu  # already maybe daily? assume annualized if large; keep
    # We'll treat mu as annualized returns (if from historical means use *252)
    # Recompute cleanly:
    mu = returns.mean().values * 252 if expected_returns is None else np.asarray(expected_returns).ravel()
    if mu.max() < 1 and expected_returns is not None:
        # assume daily, annualize
        mu = mu * 252
    S = ledoit_wolf_cov(returns) * 252
    n = len(mu)
    def neg_sharpe(w):
        r = w @ mu
        v = np.sqrt(w @ S @ w)
        return -(r - risk_free) / (v + 1e-9)

    def port_vol(w):
        return np.sqrt(w @ S @ w)

    def neg_ret(w):
        return -(w @ mu)

    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bnds = tuple((0, cap) for _ in range(n))
    x0 = np.ones(n) / n

    if target == "sharpe":
        fun = neg_sharpe
    elif target == "min_vol":
        fun = port_vol
    elif target == "max_return":
        fun = neg_ret
    else:
        fun = neg_sharpe

    res = minimize(fun, x0, method="SLSQP", bounds=bnds, constraints=cons, options={"maxiter": 1000})
    w = res.x
    w = np.clip(w, 0, cap)
    s = w.sum()
    if s > 0:
        w = w / s
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ S @ w))
    sharpe = (ret - risk_free) / (vol + 1e-9)
    return {
        "weights": dict(zip(returns.columns, [float(x) for x in w])),
        "expected_return": ret,
        "volatility": vol,
        "sharpe": float(sharpe),
    }


def efficient_frontier(returns, n_points=40, cap=0.30):
    mu = returns.mean().values * 252
    S = ledoit_wolf_cov(returns) * 252
    n = len(mu)
    target_returns = np.linspace(mu.min(), mu.max(), n_points)
    vols = []
    for tr in target_returns:
        cons = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, tr=tr: w @ mu - tr},
        )
        bnds = tuple((0, cap) for _ in range(n))
        x0 = np.ones(n) / n
        res = minimize(lambda w: np.sqrt(w @ S @ w), x0, method="SLSQP", bounds=bnds, constraints=cons, options={"maxiter": 500})
        if res.success:
            vols.append(float(np.sqrt(res.x @ S @ res.x)))
        else:
            vols.append(np.nan)
    return target_returns.tolist(), vols


def monte_carlo_portfolios(returns, n_sim=20000, cap=1.0):
    mu = returns.mean().values * 252
    S = ledoit_wolf_cov(returns) * 252
    n = len(mu)
    res = []
    for _ in range(n_sim):
        w = np.random.random(n)
        w = w / w.sum()
        if cap < 1.0 and w.max() > cap:
            continue
        r = w @ mu
        v = np.sqrt(w @ S @ w)
        res.append((v, r, (r - 0.04) / (v + 1e-9)))
    arr = np.array(res)
    return arr  # columns: vol, ret, sharpe


def portfolio_metrics(returns: pd.Series, rf=0.04):
    from src.math_utils import sharpe_ratio, sortino_ratio, max_drawdown, calmar_ratio, beta
    equity = (1 + returns).cumprod()
    mdd = max_drawdown(equity)
    # beta vs market if provided separately; here just volatility
    vol = returns.std() * np.sqrt(252)
    ann_ret = returns.mean() * 252
    sharpe = (ann_ret - rf) / (vol + 1e-12)
    downside = returns[returns < 0]
    dd = downside.std() * np.sqrt(252) if len(downside) else 1e-12
    sortino = (ann_ret - rf) / (dd + 1e-12)
    calmar = ann_ret / (abs(mdd) + 1e-12)
    # VaR 95
    var95 = float(np.quantile(returns.dropna(), 0.05))
    return {
        "annual_return": float(ann_ret),
        "volatility": float(vol),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float(mdd),
        "calmar": float(calmar),
        "var_95": var95,
    }


def backtest_weights(returns: pd.DataFrame, weights: dict, benchmark_returns: pd.Series | None = None):
    w = np.array([weights.get(c, 0) for c in returns.columns])
    port_ret = returns.values @ w
    port_series = pd.Series(port_ret, index=returns.index)
    metrics = portfolio_metrics(port_series)
    # equal weight
    ew = np.ones(len(returns.columns)) / len(returns.columns)
    ew_ret = returns.values @ ew
    ew_metrics = portfolio_metrics(pd.Series(ew_ret, index=returns.index))
    result = {"portfolio": metrics, "equal_weight": ew_metrics}
    if benchmark_returns is not None:
        b = benchmark_returns.reindex(returns.index).dropna()
        # align
        common = port_series.index.intersection(b.index)
        result["benchmark"] = portfolio_metrics(b.loc[common])
    return result, port_series
