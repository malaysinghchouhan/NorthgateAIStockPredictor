"""Recommendation and rebalancing engine."""
from __future__ import annotations

import numpy as np


def composite_score(forecast_return, sentiment, risk_score, w1=0.5, w2=0.2, w3=0.3):
    # normalize risk: higher risk discounts
    return w1 * forecast_return + w2 * (sentiment if sentiment is not None else 0.0) - w3 * (risk_score if risk_score is not None else 0.0)


def recommend(score, high=0.03, low=-0.03):
    if score >= high:
        action = "BUY"
    elif score <= low:
        action = "SELL"
    else:
        action = "HOLD"
    confidence = min(1.0, abs(score) / 0.1) if score != 0 else 0.0
    return {"action": action, "score": float(score), "confidence": float(confidence)}


def risk_score_from_vol(volatility):
    import math
    return 1.0 / (1.0 + math.exp(-5 * (volatility - 0.3)))


def rebalance(current_w, target_w, band=0.05):
    actions = {}
    for a in target_w:
        drift = target_w[a] - current_w.get(a, 0.0)
        if abs(drift) > band:
            actions[a] = ("INCREASE" if drift > 0 else "REDUCE", round(float(drift), 3))
    return actions


def per_asset_recommendations(predictions: dict, sentiments: dict, risks: dict):
    out = {}
    for tk in predictions:
        fr = predictions[tk]
        sent = sentiments.get(tk, 0.0)
        risk = risks.get(tk, 0.5)
        sc = composite_score(fr, sent, risk)
        out[tk] = recommend(sc)
        out[tk]["forecast_return"] = float(fr)
        out[tk]["sentiment"] = float(sent)
        out[tk]["risk"] = float(risk)
        out[tk]["composite"] = float(sc)
    return out
