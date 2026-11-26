"""EDA script (can be converted to notebook)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from scipy.stats import skew, kurtosis

from src.utils.config import PROCESSED_DIR, UNIVERSE

prices = pd.read_csv(PROCESSED_DIR / "prices.csv", index_col=0, parse_dates=True)
returns = prices.pct_change().dropna()

# ADF
for tk in [UNIVERSE[0]]:
    p = prices[tk].dropna()
    r = np.log(p).diff().dropna()
    print(tk, "price ADF p=", adfuller(p)[1], "return ADF p=", adfuller(r)[1])
    print("skew", skew(r), "kurt", kurtosis(r))

# correlation heatmap
fig, ax = plt.subplots(figsize=(10,8))
sns.heatmap(returns.corr(), annot=True, fmt=".2f", ax=ax)
plt.title("Return correlation")
fig.savefig(ROOT / "reports/figures/corr_heatmap.png")
plt.close()

# returns distribution
fig, ax = plt.subplots()
returns[UNIVERSE[0]].hist(bins=50, ax=ax, density=True)
plt.title(f"{UNIVERSE[0]} returns distribution")
fig.savefig(ROOT / "reports/figures/returns_dist.png")
plt.close()

# rolling volatility vs VIX
if "^VIX" in prices.columns or "VIX" in prices.columns:
    pass

print("EDA figures saved.")
