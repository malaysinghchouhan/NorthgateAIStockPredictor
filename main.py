"""Entry point for Northgate AI Stock Predictor."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import REPORTS_DIR, UNIVERSE


def main():
    parser = argparse.ArgumentParser(description="Northgate AI Stock Predictor")
    parser.add_argument("--ticker", "-t", default="AAPL", help="Stock ticker symbol")
    parser.add_argument("--show-metrics", action="store_true", help="Print cached metrics")
    args = parser.parse_args()

    ticker = args.ticker.upper()
    metrics_path = REPORTS_DIR / "metrics.json"
    if not metrics_path.exists():
        print("No cached metrics. Run `python train.py` first.")
        return 1
    metrics = json.loads(metrics_path.read_text())
    if ticker not in metrics:
        print(f"No metrics for {ticker}. Available: {list(metrics.keys())}")
        return 1
    m = metrics[ticker]
    print(f"=== {ticker} ===")
    print("ML models:")
    for name, mm in m.get("ml", {}).items():
        print(f"  {name}: RMSE={mm.get('rmse'):.4f} MAE={mm.get('mae'):.4f} R2={mm.get('r2'):.4f} DirAcc={mm.get('dir_acc'):.3f}")
    print("DL models:")
    for name, mm in m.get("dl", {}).items():
        if isinstance(mm, dict) and "rmse" in mm:
            print(f"  {name}: RMSE={mm['rmse']:.4f} MAE={mm['mae']:.4f} R2={mm['r2']:.4f} DirAcc={mm['dir_acc']:.3f}")
    print("Naive baseline:", m.get("naive"))
    print("Sentiment ablation (without sentiment):", m.get("sentiment_ablation"))
    # portfolio
    port_path = REPORTS_DIR / "portfolio.json"
    if port_path.exists():
        port = json.loads(port_path.read_text())
        print(f"Portfolio Sharpe={port.get('sharpe'):.3f} Vol={port.get('volatility'):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
