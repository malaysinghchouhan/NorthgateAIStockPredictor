"""One-command training pipeline."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.utils.config import (
    UNIVERSE, BENCHMARK, VIX, START_DATE, END_DATE, TEST_SIZE, VAL_SIZE, SEQ_LEN, RF_RATE, CAP, SEED, RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR,
)
from src.ingest import build_raw_dataset, fetch_universe_prices
from src.clean import clean_all, trading_calendar
from src.features import make_panel, get_feature_columns
from src.sentiment import daily_sentiment, aggregate_to_panel_index, score_headlines
from src.models_ml import train_and_evaluate, make_models, evaluate_predictions
from src.models_dl import TF_AVAILABLE, train_dl_model, build_lstm, build_gru, build_bilstm, build_transformer, set_seeds
from src.portfolio import optimize_portfolio, efficient_frontier, monte_carlo_portfolios, backtest_weights, compute_returns
from src.math_utils import verify_gd
from src.recommend import risk_score_from_vol

import joblib
import yaml


def set_all_seeds(seed=SEED):
    np.random.seed(seed)
    try:
        import random
        random.seed(seed)
    except Exception:
        pass
    if TF_AVAILABLE:
        import tensorflow as tf
        tf.random.set_seed(seed)


def main():
    set_all_seeds()
    # 1. Ingest if needed
    prices_dict = None
    # check raw
    if not (RAW_DIR / f"price_{UNIVERSE[0]}.csv").exists():
        print("Ingesting data...")
        prices_dict, macro = build_raw_dataset()
    else:
        # load from raw
        prices_dict = {}
        for tk in UNIVERSE + [BENCHMARK, VIX]:
            safe = tk.replace("^", "")
            p = RAW_DIR / f"price_{safe}.csv"
            if p.exists():
                prices_dict[tk] = pd.read_csv(p, index_col=0, parse_dates=True)
        macro_path = RAW_DIR / "macro.csv"
        macro = pd.read_csv(macro_path, index_col=0, parse_dates=True) if macro_path.exists() else None

    # 2. Clean
    print("Cleaning...")
    cleaned, macro, calendar = clean_all(prices_dict, START_DATE, END_DATE if END_DATE != "today" else pd.Timestamp.now().date().isoformat())
    # fix end date
    if END_DATE == "today":
        end_str = pd.Timestamp.now().date().isoformat()
    else:
        end_str = END_DATE
    cleaned, macro, calendar = clean_all(prices_dict, START_DATE, end_str)

    # 3. News sentiment
    news_path = RAW_DIR / "news.csv"
    news_df = pd.read_csv(news_path) if news_path.exists() else pd.DataFrame()
    daily_sent = daily_sentiment(news_df) if not news_df.empty else pd.DataFrame()

    # market & vix cleaned
    market_df = cleaned.get(BENCHMARK, pd.DataFrame())
    vix_df = cleaned.get(VIX, pd.DataFrame())

    # 4. Build panels per ticker
    print("Building features...")
    panels = {}
    for tk in UNIVERSE:
        pdf = cleaned.get(tk, pd.DataFrame())
        if pdf.empty:
            continue
        # daily sentiment for this ticker
        sent_daily = daily_sent[daily_sent["ticker"] == tk] if (not daily_sent.empty and "ticker" in daily_sent.columns) else pd.DataFrame()
        # aggregate_to_panel_index expects daily_df with ticker col; pass full daily_sent and filter inside
        panel = make_panel(pdf, tk, market_df=market_df, vix_df=vix_df, macro=macro, sentiment_daily=daily_sent)
        panels[tk] = panel

    # Save processed panel
    all_panels = pd.concat(panels.values(), axis=0)
    all_panels.to_csv(PROCESSED_DIR / "panel.csv")

    # 5. Train per ticker? We'll train a global model on pooled features for simplicity, but evaluate per? 
    # PRD expects per-ticker forecasting. We'll train per-ticker models and aggregate metrics (average).
    # For tractability, train on first ticker? Better: train per ticker and store metrics; dashboard shows selected ticker.
    # We'll train for a representative ticker (first) plus save per-ticker panels. But models need to be per-ticker for dashboard.
    # Train per ticker, store artifacts and metrics.
    all_metrics = {}
    for tk in UNIVERSE:
        panel = panels.get(tk)
        if panel is None or panel.empty:
            continue
        print(f"Training models for {tk}...")
        feature_cols = get_feature_columns(panel)
        # drop rows with NaN in features/target
        sub = panel[feature_cols + ["target"]].dropna()
        if len(sub) < 200:
            continue
        X = sub[feature_cols].values
        y = sub["target"].values
        # ML
        ml_results, splits = train_and_evaluate(X, y, test_size=TEST_SIZE, val_size=VAL_SIZE, random_state=SEED)
        # save ml models
        for name, r in ml_results.items():
            if "model" in r:
                joblib.dump({"model": r["model"], "scaler": r["scaler"], "features": feature_cols},
                            MODELS_DIR / f"{tk}_{name}.pkl")
        # DL (only first 5 tickers to keep runtime manageable)
        dl_results = {}
        if TF_AVAILABLE and UNIVERSE.index(tk) < 5:
            X_train, y_train, X_val, y_val, X_test, y_test, scaler = splits
            builders = {
                "lstm": build_lstm,
                "gru": build_gru,
                "bilstm": build_bilstm,
                "transformer": build_transformer,
            }
            for name, builder in builders.items():
                try:
                    model, hist, pred, actual, sc, ysc = train_dl_model(
                        builder, X_train, y_train, X_val, y_val, X_test, y_test,
                        L=SEQ_LEN, epochs=4, batch_size=128, patience=2,
                    )
                    from src.models_ml import evaluate_predictions
                    # need y_test aligned with seq outputs
                    # recompute test target aligned
                    metrics = evaluate_predictions(actual, pred)
                    dl_results[name] = {"metrics": metrics, "pred": pred.tolist(), "actual": actual.tolist()}
                    model.save(MODELS_DIR / f"{tk}_{name}.keras")
                except Exception as e:
                    dl_results[name] = {"error": str(e)}
        # naive baseline metrics
        # random walk: pred_test = previous price (X_test last feature? use y_test shifted)
        # compute on test slice
        n = len(X)
        test_n = int(n * TEST_SIZE)
        val_n = int(n * VAL_SIZE)
        train_n = n - test_n - val_n
        y_test = y[train_n+val_n:]
        # naive: pred = previous actual price
        naive_pred = np.roll(y_test, 1)
        naive_pred[0] = y[train_n+val_n-1]
        naive_metrics = evaluate_predictions(y_test, naive_pred)

        # sentiment with/without experiment (using best ML model class)
        # Train random forest without sentiment features
        no_sent_cols = [c for c in feature_cols if "sentiment" not in c and "news_volume" not in c]
        if len(no_sent_cols) < len(feature_cols):
            sub_ns = panel[no_sent_cols + ["target"]].dropna()
            Xns = sub_ns[no_sent_cols].values
            yns = sub_ns["target"].values
            # align splits roughly by reusing train_and_evaluate
            ns_results, _ = train_and_evaluate(Xns, yns, test_size=TEST_SIZE, val_size=VAL_SIZE, random_state=SEED)
            # pick random_forest or first
            ns_rf = ns_results.get("random_forest", {})
            ns_metrics = ns_rf.get("test_metrics") if "test_metrics" in ns_rf else None
        else:
            ns_metrics = None

        # aggregate ML metrics summary
        ml_summary = {}
        for name, r in ml_results.items():
            if "test_metrics" in r:
                ml_summary[name] = r["test_metrics"]
        dl_summary = {}
        for name, r in dl_results.items():
            if "metrics" in r:
                dl_summary[name] = r["metrics"]

        all_metrics[tk] = {
            "features": feature_cols,
            "ml": ml_summary,
            "dl": dl_summary,
            "naive": naive_metrics,
            "sentiment_ablation": ns_metrics,
        }

    # Save metrics
    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)

    # 6. Portfolio optimization
    print("Portfolio optimization...")
    # build price matrix from cleaned
    price_matrix = pd.DataFrame({tk: cleaned[tk]["adj_close"] for tk in UNIVERSE if tk in cleaned and not cleaned[tk].empty})
    price_matrix = price_matrix.dropna()
    returns = compute_returns(price_matrix)
    opt = optimize_portfolio(returns, risk_free=RF_RATE, target="sharpe", cap=CAP)
    ef_ret, ef_vol = efficient_frontier(returns, cap=CAP)
    mc = monte_carlo_portfolios(returns, n_sim=5000, cap=CAP)
    # backtest on last 15% window
    n = len(returns)
    test_n = int(n * TEST_SIZE)
    test_returns = returns.iloc[-test_n:]
    bt, port_series = backtest_weights(test_returns, opt["weights"])
    # benchmark returns
    bench = None
    if BENCHMARK in cleaned and not cleaned[BENCHMARK].empty:
        bdf = cleaned[BENCHMARK]
        bret = bdf["adj_close"].pct_change().dropna()
        bench = bret
    bt2, _ = backtest_weights(test_returns, opt["weights"], benchmark_returns=bench) if bench is not None else (bt, port_series)
    portfolio_out = {
        "weights": opt["weights"],
        "expected_return": opt["expected_return"],
        "volatility": opt["volatility"],
        "sharpe": opt["sharpe"],
        "efficient_frontier": {"returns": ef_ret, "volatility": ef_vol},
        "monte_carlo": mc.tolist() if isinstance(mc, np.ndarray) else mc,
        "backtest": bt2,
    }
    with open(REPORTS_DIR / "portfolio.json", "w") as f:
        json.dump(portfolio_out, f, indent=2, default=str)

    # Save cleaned prices for dashboard
    price_matrix.to_csv(PROCESSED_DIR / "prices.csv")
    returns.to_csv(PROCESSED_DIR / "returns.csv")

    # math verification
    try:
        # verify GD on a small sample
        sample = panels[UNIVERSE[0]].dropna().head(200)
        fc = get_feature_columns(sample)
        Xs = sample[fc].fillna(0).values[:100]
        ys = sample["target"].values[:100]
        gd_check = verify_gd(Xs[:, :3], ys[:100])
        with open(REPORTS_DIR / "gd_check.json", "w") as f:
            json.dump({"max_diff": gd_check["max_diff"]}, f)
    except Exception as e:
        pass

    # sentiment ablation summary print
    print("Done. Metrics saved to reports/metrics.json")


if __name__ == "__main__":
    main()
