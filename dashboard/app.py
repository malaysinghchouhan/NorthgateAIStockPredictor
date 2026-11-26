"""Streamlit dashboard reading cached outputs."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.utils.config import UNIVERSE, BENCHMARK, RF_RATE, PROCESSED_DIR, REPORTS_DIR
from src.portfolio import compute_returns, optimize_portfolio, efficient_frontier, monte_carlo_portfolios

st.set_page_config(page_title="Northgate AI Stock Predictor", layout="wide")
st.title("Northgate AI Stock Predictor")
st.caption("AI-based stock market prediction & portfolio optimization — educational research tool, not financial advice.")

# Load cached data
@st.cache_data
def load_prices():
    p = PROCESSED_DIR / "prices.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0, parse_dates=True)
    return pd.DataFrame()

@st.cache_data
def load_returns():
    p = PROCESSED_DIR / "returns.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0, parse_dates=True)
    return pd.DataFrame()

@st.cache_data
def load_metrics():
    p = REPORTS_DIR / "metrics.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}

@st.cache_data
def load_portfolio():
    p = REPORTS_DIR / "portfolio.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}

prices = load_prices()
returns = load_returns()
metrics = load_metrics()
portfolio = load_portfolio()

tabs = st.tabs(["Overview", "Price & Prediction", "Model Comparison", "Portfolio", "Risk", "Sentiment", "Recommendations"])

# Overview
with tabs[0]:
    st.subheader("Universe snapshot")
    if not prices.empty:
        st.dataframe(prices.tail(5), use_container_width=True)
    st.metric("Tickers", len(UNIVERSE))
    if portfolio:
        st.metric("Portfolio Sharpe", round(portfolio.get("sharpe", 0), 3))
        st.metric("Portfolio Volatility", f"{portfolio.get('volatility',0)*100:.2f}%")

# Price & Prediction
with tabs[1]:
    ticker = st.selectbox("Ticker", UNIVERSE, key="price_ticker")
    if not prices.empty and ticker in prices.columns:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=prices.index, y=prices[ticker], name="Price"))
        if ticker in metrics and "ml" in metrics[ticker]:
            pass
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    if ticker in metrics:
        m = metrics[ticker]
        st.write("Best ML model:", min(m.get("ml", {}), key=lambda k: m["ml"][k].get("rmse", 1e9)) if m.get("ml") else "n/a")
        st.json(m.get("ml", {}))

# Model Comparison
with tabs[2]:
    st.subheader("Eight-model comparison (test set)")
    rows = []
    for tk, m in metrics.items():
        for grp in ["ml", "dl"]:
            for name, mm in m.get(grp, {}).items():
                if isinstance(mm, dict) and "rmse" in mm:
                    rows.append({"ticker": tk, "group": grp, "model": name, **mm})
    if rows:
        dfm = pd.DataFrame(rows)
        st.dataframe(dfm, use_container_width=True)
        # aggregate average by model
        agg = dfm.groupby("model")[["rmse", "mae", "mape", "r2", "dir_acc"]].mean().reset_index()
        st.bar_chart(agg.set_index("model")["rmse"])
    st.write("Naive baseline example:")
    if metrics:
        first = list(metrics.values())[0]
        st.json(first.get("naive", {}))

# Portfolio
with tabs[3]:
    st.subheader("Efficient Frontier & Weights")
    if portfolio:
        wdf = pd.DataFrame(list(portfolio["weights"].items()), columns=["ticker", "weight"])
        st.dataframe(wdf, use_container_width=True)
        st.bar_chart(wdf.set_index("ticker"))
        ef = portfolio.get("efficient_frontier", {})
        if ef:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ef["volatility"], y=ef["returns"], mode="lines", name="Efficient Frontier"))
            fig.update_layout(xaxis_title="Volatility", yaxis_title="Return")
            st.plotly_chart(fig, use_container_width=True)
        st.json({k: v for k, v in portfolio.items() if k not in ("efficient_frontier", "monte_carlo", "weights")})

# Risk
with tabs[4]:
    st.subheader("Risk metrics")
    if portfolio and "backtest" in portfolio:
        st.json(portfolio["backtest"])
    if not returns.empty:
        # correlation heatmap
        corr = returns.corr()
        fig = px.imshow(corr, text_auto=True, aspect="auto", title="Return correlation")
        st.plotly_chart(fig, use_container_width=True)

# Sentiment
with tabs[5]:
    st.subheader("Sentiment ablation (with vs without)")
    rows = []
    for tk, m in metrics.items():
        ns = m.get("sentiment_ablation")
        if ns and isinstance(ns, dict) and "rmse" in ns:
            # find rf with sentiment rmse
            rf = m.get("ml", {}).get("random_forest", {})
            rows.append({"ticker": tk, "with_sentiment_rmse": rf.get("rmse"), "without_sentiment_rmse": ns.get("rmse")})
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

# Recommendations
with tabs[6]:
    st.subheader("BUY / HOLD / SELL")
    st.info("Educational research output, not financial advice.")
    # simple: use predicted returns? Not stored; show portfolio weights as proxy
    if portfolio:
        wdf = pd.DataFrame(list(portfolio["weights"].items()), columns=["ticker", "weight"])
        wdf["action"] = wdf["weight"].apply(lambda x: "BUY" if x > 0.15 else ("HOLD" if x > 0.02 else "SELL"))
        st.dataframe(wdf, use_container_width=True)
