"""Sentiment analysis: VADER baseline + optional FinBERT."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

# VADER
try:
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    _vader = SentimentIntensityAnalyzer()
    VADER_AVAILABLE = True
except Exception:
    _vader = None
    VADER_AVAILABLE = False

# FinBERT optional
FINBERT_AVAILABLE = False
_finbert = None
try:
    from transformers import pipeline
    _finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert", truncation=True)
    FINBERT_AVAILABLE = True
except Exception:
    _finbert = None
    FINBERT_AVAILABLE = False


def vader_score(text: str) -> float:
    if not VADER_AVAILABLE or not text:
        return 0.0
    try:
        return float(_vader.polarity_scores(text)["compound"])
    except Exception:
        return 0.0


def finbert_score(text: str) -> float:
    if not FINBERT_AVAILABLE or not text:
        return None
    try:
        out = _finbert(text[:512])[0]
        label = out["label"].lower()
        score = out["score"]
        m = {"positive": 1, "neutral": 0, "negative": -1}
        return float(m.get(label, 0) * score)
    except Exception:
        return None


def score_text(text: str, use_finbert: bool = False) -> float:
    if use_finbert:
        fb = finbert_score(text)
        if fb is not None:
            return fb
    return vader_score(text)


def score_headlines(news_df: pd.DataFrame, use_finbert: bool = False) -> pd.DataFrame:
    if news_df is None or news_df.empty:
        return pd.DataFrame()
    df = news_df.copy()
    df["polarity"] = df["title"].astype(str).map(lambda t: score_text(t, use_finbert=use_finbert))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    # map after-close news to next session: if time >= 16:00, shift date +1 day
    def to_session(ts):
        d = ts.date()
        if ts.hour >= 16:
            d = (ts + pd.Timedelta(days=1)).date()
        # roll weekend to Monday
        while d.weekday() >= 5:
            d = (pd.Timestamp(d) + pd.Timedelta(days=1)).date()
        return pd.Timestamp(d)
    df["session_date"] = df["timestamp"].map(to_session)
    return df


def daily_sentiment(news_df: pd.DataFrame, use_finbert: bool = False) -> pd.DataFrame:
    scored = score_headlines(news_df, use_finbert=use_finbert)
    if scored.empty:
        return pd.DataFrame()
    agg = scored.groupby(["ticker", "session_date"]).agg(
        sentiment=("polarity", "mean"),
        count=("polarity", "size"),
    ).reset_index()
    agg = agg.rename(columns={"session_date": "date"})
    return agg


def market_mood(daily_sent_all: pd.DataFrame) -> pd.DataFrame:
    if daily_sent_all.empty:
        return pd.DataFrame()
    mood = daily_sent_all.groupby("date")["sentiment"].mean().rename("market_mood")
    return mood.to_frame()


def aggregate_to_panel_index(daily_df: pd.DataFrame, ticker: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Return DataFrame aligned to index with sentiment, sentiment_mom3, count."""
    sub = daily_df[daily_df["ticker"] == ticker] if "ticker" in daily_df.columns else daily_df
    if sub.empty:
        out = pd.DataFrame(index=index)
        out["sentiment"] = 0.0
        out["count"] = 0
        return out
    sub = sub.copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.set_index("date")
    # reindex to trading index, ffill
    s = sub[["sentiment", "count"]].reindex(index).ffill().fillna({"sentiment": 0.0, "count": 0})
    s["sentiment_mom3"] = s["sentiment"].diff(3)
    return s
