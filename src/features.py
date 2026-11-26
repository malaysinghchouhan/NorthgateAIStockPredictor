"""Feature engineering (no look-ahead)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import SEQ_LEN


def add_technical(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    p = df["adj_close"] if "adj_close" in df.columns else df["close"]
    df["price"] = p
    # returns
    df["ret1"] = np.log(p).diff()
    df["ret5"] = np.log(p).diff(5)
    df["ret21"] = np.log(p).diff(21)
    df["simple_ret1"] = p.pct_change()
    # moving averages
    for w in (10, 20, 50, 200):
        df[f"sma{w}"] = p.rolling(w).mean()
        df[f"ema{w}"] = p.ewm(span=w, adjust=False).mean()
        df[f"p_sma{w}"] = p / df[f"sma{w}"]
    # RSI 14
    d = p.diff()
    up = d.clip(lower=0).rolling(14).mean()
    dn = (-d.clip(upper=0)).rolling(14).mean()
    rs = up / dn.replace(0, np.nan)
    df["rsi14"] = 100 - 100 / (1 + rs)
    # stochastic
    low14 = df["low"].rolling(14).min() if "low" in df.columns else p.rolling(14).min()
    high14 = df["high"].rolling(14).max() if "high" in df.columns else p.rolling(14).max()
    df["stoch_k"] = 100 * (p - low14) / (high14 - low14).replace(0, np.nan)
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()
    # MACD
    ema12 = p.ewm(span=12, adjust=False).mean()
    ema26 = p.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    # volatility & bands
    df["vol21"] = df["ret1"].rolling(21).std()
    df["atr14"] = _atr(df, 14)
    mid = p.rolling(20).mean()
    sd = p.rolling(20).std()
    df["bb_mid"] = mid
    df["bb_upper"] = mid + 2 * sd
    df["bb_lower"] = mid - 2 * sd
    df["bb_width"] = (4 * sd) / mid
    # volume
    if "volume" in df.columns:
        vol = df["volume"]
        df["vol_sma20"] = vol.rolling(20).mean()
        df["vol_z"] = (vol - vol.rolling(20).mean()) / vol.rolling(20).std()
        # OBV
        obv = (np.sign(df["close"].diff()) * vol).fillna(0).cumsum()
        df["obv"] = obv
    # calendar
    df["dow"] = df.index.dayofweek
    df["month"] = df.index.month
    df["turn_of_month"] = (df.index.day <= 3) | (df.index.day >= 28)
    return df


def _atr(df, n=14):
    if not all(c in df.columns for c in ["high", "low", "close"]):
        return pd.Series(np.nan, index=df.index)
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def add_market_features(df: pd.DataFrame, market_df: pd.DataFrame | None, vix_df: pd.DataFrame | None) -> pd.DataFrame:
    df = df.copy()
    if market_df is not None and not market_df.empty:
        mclose = market_df["adj_close"] if "adj_close" in market_df.columns else market_df["close"]
        mclose = mclose.reindex(df.index).ffill()
        df["market_ret1"] = np.log(mclose).diff()
        df["market_ret21"] = np.log(mclose).diff(21)
    if vix_df is not None and not vix_df.empty:
        vclose = vix_df["adj_close"] if "adj_close" in vix_df.columns else vix_df["close"]
        vclose = vclose.reindex(df.index).ffill()
        df["vix"] = vclose
        df["vix_change"] = vclose.pct_change()
    return df


def add_macro_features(df: pd.DataFrame, macro: pd.DataFrame | None) -> pd.DataFrame:
    df = df.copy()
    if macro is None or macro.empty:
        return df
    macro = macro.reindex(df.index).ffill()
    for c in macro.columns:
        df[f"macro_{c}"] = macro[c]
        df[f"macro_{c}_change"] = macro[c].pct_change()
    # yield spread if both present
    if "macro_dgs10" in df.columns and "macro_dgs3mo" in df.columns:
        df["yield_spread"] = df["macro_dgs10"] - df["macro_dgs3mo"]
    return df


def add_lagged(df: pd.DataFrame, lags=(1, 2, 3, 5)) -> pd.DataFrame:
    df = df.copy()
    p = df["price"]
    for lag in lags:
        df[f"close_lag{lag}"] = p.shift(lag)
        df[f"ret_lag{lag}"] = df["ret1"].shift(lag)
    return df


def add_sentiment_features(df: pd.DataFrame, sentiment_daily: pd.DataFrame | None) -> pd.DataFrame:
    df = df.copy()
    if sentiment_daily is None or sentiment_daily.empty:
        df["sentiment"] = 0.0
        df["sentiment_mom3"] = 0.0
        df["news_volume_spike"] = 0
        return df
    # align
    s = sentiment_daily.copy()
    if "sentiment" not in s.columns:
        s = s.rename(columns={s.columns[0]: "sentiment"})
    s.index = pd.to_datetime(s.index).tz_localize(None)
    s = s.reindex(df.index).ffill().fillna(0.0)
    df["sentiment"] = s["sentiment"].values if "sentiment" in s.columns else 0.0
    df["sentiment_mom3"] = df["sentiment"].diff(3)
    # news volume spike: use count if available
    if "count" in s.columns:
        cnt = s["count"].fillna(0)
        df["news_volume_spike"] = (cnt > cnt.rolling(20).mean() + 2 * cnt.rolling(20).std()).astype(int)
    else:
        df["news_volume_spike"] = 0
    return df


def make_panel(price_df: pd.DataFrame, ticker: str, market_df=None, vix_df=None, macro=None, sentiment_daily=None) -> pd.DataFrame:
    df = price_df.copy()
    df = add_technical(df)
    df = add_market_features(df, market_df, vix_df)
    df = add_macro_features(df, macro)
    df = add_lagged(df)
    df = add_sentiment_features(df, sentiment_daily)
    # target: next-day adjusted close
    df["target"] = df["price"].shift(-1)
    df["target_return"] = df["target"] / df["price"] - 1
    df["ticker"] = ticker
    # drop warm-up rows
    df = df.dropna(subset=["price"])
    return df


FEATURE_COLS = None


def get_feature_columns(df: pd.DataFrame) -> list:
    exclude = {"ticker", "target", "target_return", "is_outlier", "price", "open", "high", "low", "close", "adj_close", "volume"}
    # keep numeric feature columns
    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols
