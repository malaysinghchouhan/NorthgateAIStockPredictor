# Northgate AI Stock Predictor

AI-based stock market prediction & portfolio optimization system (capstone).

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Rebuild dataset & train
```bash
python train.py
```
This ingests prices (yfinance), cleans, builds features, trains 4 ML + 4 DL models, runs sentiment ablation, optimizes portfolio, and saves outputs to `reports/` and `data/processed/`.

## Run dashboard
```bash
streamlit run dashboard/app.py
```

## CLI
```bash
python main.py --ticker AAPL
```

## Math verification
Manual gradient descent is verified against OLS (see `reports/gd_check.json`).

## Disclaimer
Educational research tool only. Not financial advice.
