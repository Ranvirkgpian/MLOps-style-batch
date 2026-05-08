#!/usr/bin/env python3
"""
MLOps Batch Job — Rolling-Mean Signal Pipeline

Loads OHLCV data, computes a rolling mean on the close column,
generates a binary signal, and writes structured metrics + logs.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    """Configure root logger to write to both file and stderr."""
    logger = logging.getLogger("mlops_batch")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Console handler (stderr so stdout stays clean for metrics JSON)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def write_metrics(path: str, metrics: dict) -> None:
    """Atomically write metrics dict to JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def build_error_metrics(version: str, message: str) -> dict:
    """Return the standard error-case metrics payload."""
    return {
        "version": version,
        "status": "error",
        "error_message": message,
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_and_validate_config(config_path: str, logger: logging.Logger) -> dict:
    """Load YAML config and validate required keys + types."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config YAML must be a mapping (dict), got " + type(cfg).__name__)

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Missing required config keys: {sorted(missing)}")

    # Type checks
    if not isinstance(cfg["seed"], int):
        raise TypeError(f"'seed' must be int, got {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {cfg['window']}")
    if not isinstance(cfg["version"], str):
        raise TypeError(f"'version' must be str, got {type(cfg['version']).__name__}")

    logger.info("Config loaded — seed=%d, window=%d, version=%s",
                cfg["seed"], cfg["window"], cfg["version"])
    return cfg


def load_and_validate_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Read CSV, validate structure and required columns."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Check file is non-empty (beyond just a header)
    if path.stat().st_size == 0:
        raise ValueError("Input file is empty (0 bytes)")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV has no data rows")

    if "close" not in df.columns:
        raise ValueError(
            f"Missing required column 'close'. Available columns: {list(df.columns)}"
        )

    # Ensure close is numeric
    if not np.issubdtype(df["close"].dtype, np.number):
        raise TypeError(f"Column 'close' must be numeric, got {df['close'].dtype}")

    logger.info("Dataset loaded — %d rows, columns: %s", len(df), list(df.columns))
    return df


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def compute_rolling_mean(close: pd.Series, window: int,
                         logger: logging.Logger) -> pd.Series:
    """
    Compute rolling mean on the close series.

    The first (window - 1) rows will be NaN because there are not enough
    preceding values to fill the window.  These rows are excluded from
    signal computation downstream.
    """
    rolling_mean = close.rolling(window=window).mean()
    nan_count = rolling_mean.isna().sum()
    logger.info("Rolling mean computed (window=%d) — %d leading NaN rows excluded",
                window, nan_count)
    return rolling_mean


def generate_signal(close: pd.Series, rolling_mean: pd.Series,
                    logger: logging.Logger) -> pd.Series:
    """
    Binary signal: 1 where close > rolling_mean, else 0.
    Rows where rolling_mean is NaN produce NaN signal (excluded from rate).
    """
    signal = (close > rolling_mean).astype(float)
    # Keep NaN where rolling_mean was NaN so they are excluded from mean
    signal[rolling_mean.isna()] = np.nan
    valid = signal.dropna()
    logger.info("Signal generated — %d valid rows, signal_rate=%.4f",
                len(valid), valid.mean())
    return signal


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps batch job: rolling-mean signal pipeline",
    )
    parser.add_argument("--input", required=True, help="Path to OHLCV CSV file")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path for metrics JSON output")
    parser.add_argument("--log-file", required=True, help="Path for log file output")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Entry point. Returns 0 on success, 1 on failure."""
    args = parse_args(argv)

    # Set up logging first so every subsequent step is captured.
    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("JOB START")
    logger.info("=" * 60)

    # Default version for error metrics if config can't be loaded
    version = "unknown"
    start_time = time.perf_counter()

    try:
        # 1. Load + validate config
        logger.info("Step 1/4: Loading configuration from '%s'", args.config)
        cfg = load_and_validate_config(args.config, logger)
        version = cfg["version"]

        # 2. Set seed for reproducibility
        np.random.seed(cfg["seed"])
        logger.info("Random seed set to %d", cfg["seed"])

        # 3. Load + validate dataset
        logger.info("Step 2/4: Loading dataset from '%s'", args.input)
        df = load_and_validate_data(args.input, logger)

        # 4. Rolling mean
        logger.info("Step 3/4: Computing rolling mean")
        rolling_mean = compute_rolling_mean(df["close"], cfg["window"], logger)

        # 5. Signal
        logger.info("Step 4/4: Generating binary signal")
        signal = generate_signal(df["close"], rolling_mean, logger)

        # 6. Compute metrics
        elapsed_ms = round((time.perf_counter() - start_time) * 1000)
        valid_signal = signal.dropna()
        signal_rate = round(float(valid_signal.mean()), 4)

        metrics = {
            "version": version,
            "rows_processed": len(df),
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": elapsed_ms,
            "seed": cfg["seed"],
            "status": "success",
        }

        logger.info("Metrics: rows_processed=%d, signal_rate=%.4f, latency_ms=%d",
                     len(df), signal_rate, elapsed_ms)

    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000)
        error_msg = str(exc)
        logger.exception("Pipeline failed: %s", error_msg)

        metrics = build_error_metrics(version, error_msg)
        metrics["latency_ms"] = elapsed_ms

        write_metrics(args.output, metrics)
        # Print error metrics to stdout for Docker
        print(json.dumps(metrics, indent=2))

        logger.info("=" * 60)
        logger.info("JOB END — status=error (%.0f ms)", elapsed_ms)
        logger.info("=" * 60)
        return 1

    # Write success metrics
    write_metrics(args.output, metrics)
    # Print to stdout (Docker requirement)
    print(json.dumps(metrics, indent=2))

    logger.info("Metrics written to '%s'", args.output)
    logger.info("=" * 60)
    logger.info("JOB END — status=success (%.0f ms)", elapsed_ms)
    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
