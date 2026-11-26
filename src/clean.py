"""Data cleaning pipeline with quality report."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import RAW_DIR, PROCESSED_DIR, UNIVERSE, BENCHMARK, VIX


def trading_calendar(start, end):
    # business days (Mon-Fri) as proxy exchange calendar
    return pd.bdate_range(start=start, end=end)


def clean_single(df: pd.DataFrame, ticker: str, calendar: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    report = {"ticker": ticker, "rows_in": len(df)}
    if df.empty:
        return pd.DataFrame(), report

    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    # standardize columns
    colmap = {}
    for c in df.columns:
        lc = c.lower().replace(" ", "_")
        colmap[c] = lc
    df = df.rename(columns=colmap)

    # ensure required
    required = ["open", "high", "low", "close"]
    # adj close
    if "adj_close" not in df.columns:
        if "adj close" in df.columns:
            df = df.rename(columns={"adj close": "adj_close"})
        else:
            df["adj_close"] = df["close"]

    # reindex to calendar
    df = df.reindex(calendar)
    report["rows_after_reindex"] = len(df)

    # de-dup (index already unique after reindex)
    # impute short gaps: ffill limit 3 for price cols, never backfill
    price_cols = ["open", "high", "low", "close", "adj_close"]
    for c in price_cols:
        if c in df.columns:
            df[c] = df[c].ffill(limit=3)
    if "volume" in df.columns:
        df["volume"] = df["volume"].fillna(0)

    # OHLC invariant check
    if all(c in df.columns for c in ["open", "high", "low", "close"]):
        bad = (
            (df["low"] > df[["open", "close", "high"]].min(axis=1)) |
            (df["high"] < df[["open", "close", "low"]].max(axis=1)) |
            (df["low"] > df["high"])
        )
        report["invariant_violations"] = int(bad.sum())
        df.loc[bad, price_cols] = np.nan

    # outlier flag on log returns of adj close
    if "adj_close" in df.columns:
        r = np.log(df["adj_close"]).diff()
        roll_mean = r.rolling(63).mean()
        roll_std = r.rolling(63).std()
        z = (r - roll_mean) / roll_std.replace(0, np.nan)
        df["is_outlier"] = z.abs() > 5
        report["outliers_flagged"] = int(df["is_outlier"].sum())
    else:
        df["is_outlier"] = False

    # drop rows without adj close
    before = len(df)
    df = df.dropna(subset=["adj_close"])
    report["rows_dropped_no_price"] = before - len(df)
    report["rows_out"] = len(df)
    report["gaps_remaining"] = int(df["adj_close"].isna().sum())

    # missing days percentage
    report["missing_pct"] = round(100 * (1 - report["rows_out"] / len(calendar)), 2)

    return df, report


def clean_all(prices_dict, start, end):
    calendar = trading_calendar(start, end)
    cleaned = {}
    reports = []
    for tk, df in prices_dict.items():
        cdf, rep = clean_single(df, tk, calendar)
        cleaned[tk] = cdf
        reports.append(rep)
    # macro align
    macro_path = RAW_DIR / "macro.csv"
    macro = None
    if macro_path.exists():
        m = pd.read_csv(macro_path, index_col=0, parse_dates=True)
        m.index = pd.to_datetime(m.index).tz_localize(None)
        m = m.reindex(calendar).ffill()
        macro = m
    # quality report
    qreport = {"generated": pd.Timestamp.now().isoformat(), "reports": reports}
    with open(PROCESSED_DIR / "data_quality_report.json", "w") as f:
        json.dump(qreport, f, indent=2, default=str)
    return cleaned, macro, calendar
