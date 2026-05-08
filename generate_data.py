"""
Utility script to generate a synthetic OHLCV dataset (data.csv).
Run once to produce the 10,000-row CSV used by the batch job.

Usage:
    python generate_data.py
"""

import numpy as np
import pandas as pd

SEED = 42
NUM_ROWS = 10_000

def main():
    np.random.seed(SEED)

    # Generate realistic OHLCV data using a random walk for close prices
    base_price = 100.0
    returns = np.random.normal(loc=0.0001, scale=0.02, size=NUM_ROWS)
    close = base_price * np.cumprod(1 + returns)

    # Derive open, high, low from close with small random offsets
    noise_open = np.random.uniform(-0.005, 0.005, size=NUM_ROWS)
    noise_high = np.random.uniform(0.0, 0.01, size=NUM_ROWS)
    noise_low = np.random.uniform(-0.01, 0.0, size=NUM_ROWS)

    open_price = close * (1 + noise_open)
    high = np.maximum(close, open_price) * (1 + noise_high)
    low = np.minimum(close, open_price) * (1 + noise_low)
    volume = np.random.randint(100, 100_000, size=NUM_ROWS).astype(float)

    df = pd.DataFrame({
        "open": np.round(open_price, 4),
        "high": np.round(high, 4),
        "low": np.round(low, 4),
        "close": np.round(close, 4),
        "volume": volume.astype(int),
    })

    df.to_csv("data.csv", index=False)
    print(f"Generated data.csv with {len(df)} rows.")

if __name__ == "__main__":
    main()
