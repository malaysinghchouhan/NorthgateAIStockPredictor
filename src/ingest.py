"""Data ingestion from public sources (yfinance, FRED optional, news)."""
from __future__ import annotations

import os
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import requests

from src.utils.config import RAW_DIR, UNIVERSE, BENCHMARK, VIX, START_DATE, END_DATE


def _end():
    if END_DATE == "today":
        return dt.date.today().isoformat()
    return END_DATE


def fetch_prices(tickers, start=START_DATE, end=None):
    end = end or _end()
    all_syms = list(tickers) + [BENCHMARK, VIX]
    # yfinance download
    df = yf.download(all_syms, start=start, end=end, auto_adjust=False, group_by="ticker", progress=False)
    return df


def fetch_single_ohlcv(ticker, start=START_DATE, end=None):
    end = end or _end()
    t = yf.Ticker(ticker)
    df = t.history(start=start, end=end, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns=str.lower)
    # yfinance uses 'adj close' maybe
    if "adj close" not in df.columns and "adj_close" not in df.columns:
        # map
        pass
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def fetch_universe_prices():
    """Return dict ticker -> OHLCV DataFrame with adjusted close."""
    out = {}
    for tk in UNIVERSE + [BENCHMARK, VIX]:
        try:
            df = fetch_single_ohlcv(tk)
            out[tk] = df
        except Exception as e:
            out[tk] = pd.DataFrame()
    return out


def fetch_macro():
    """Fetch macro series from FRED if API key available."""
    key = os.getenv("FRED_API_KEY")
    series = {"DGS10": "dgs10", "DGS3MO": "dgs3mo", "CPIAUCSL": "cpi", "UNRATE": "unrate"}
    if not key:
        return pd.DataFrame()
    frames = {}
    for sid, name in series.items():
        try:
            url = f"https://api.stlouisfed.org/fred/series/observations?series_id={sid}&api_key={key}&file_type=json"
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            obs = r.json()["observations"]
            s = pd.DataFrame(obs)
            s["date"] = pd.to_datetime(s["date"])
            s[name] = pd.to_numeric(s["value"], errors="coerce")
            frames[name] = s.set_index("date")[name]
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    macro = pd.concat(frames, axis=1)
    return macro


def fetch_news_for_ticker(ticker, limit=100):
    try:
        t = yf.Ticker(ticker)
        items = t.news or []
    except Exception:
        items = []
    rows = []
    for it in items[:limit]:
        title = it.get("title") or it.get("headline") or ""
        pub = it.get("providerPublishTime") or it.get("publishTime")
        if pub:
            try:
                ts = pd.Timestamp(pub, unit="s")
            except Exception:
                ts = pd.Timestamp.now()
        else:
            ts = pd.Timestamp.now()
        rows.append({"timestamp": ts, "ticker": ticker, "title": title, "link": it.get("link", "")})
    return pd.DataFrame(rows)


def save_raw(data_dict):
    for name, df in data_dict.items():
        if isinstance(df, pd.DataFrame) and not df.empty:
            df.to_csv(RAW_DIR / f"{name}.csv")


def build_raw_dataset():
    prices = fetch_universe_prices()
    # Save each
    for tk, df in prices.items():
        safe = tk.replace("^", "")
        if not df.empty:
            df.to_csv(RAW_DIR / f"price_{safe}.csv")
    macro = fetch_macro()
    if not macro.empty:
        macro.to_csv(RAW_DIR / "macro.csv")
    # news
    news_frames = []
    for tk in UNIVERSE:
        nf = fetch_news_for_ticker(tk)
        if not nf.empty:
            news_frames.append(nf)
    if news_frames:
        news = pd.concat(news_frames, ignore_index=True)
        news.to_csv(RAW_DIR / "news.csv")
    return prices, macro
