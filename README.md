# MLOps Batch Job — Rolling-Mean Signal Pipeline

A minimal, reproducible MLOps-style batch job that processes OHLCV market data, computes a rolling mean on the `close` column, generates a binary trading signal, and outputs structured metrics and logs.

## Project Structure

```
mlops-task/
├── run.py              # Main pipeline script
├── config.yaml         # Job configuration (seed, window, version)
├── data.csv            # 10,000-row OHLCV dataset
├── generate_data.py    # Utility to regenerate data.csv
├── requirements.txt    # Python dependencies
├── Dockerfile          # Container definition
├── metrics.json        # Sample output (from successful run)
├── run.log             # Sample log (from successful run)
└── README.md           # This file
```

## Quick Start — Local

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

### 3. Inspect outputs

```bash
cat metrics.json   # structured metrics
cat run.log        # detailed execution log
```

## Quick Start — Docker

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container will:
- Execute the pipeline with bundled `data.csv` and `config.yaml`
- Print the metrics JSON to stdout
- Exit with code 0 on success, non-zero on failure

### Extract output files from container (optional)

```bash
docker run --name mlops-run mlops-task
docker cp mlops-run:/app/metrics.json .
docker cp mlops-run:/app/run.log .
docker rm mlops-run
```

## Configuration (`config.yaml`)

| Key       | Type   | Description                                  |
|-----------|--------|----------------------------------------------|
| `seed`    | int    | Random seed for reproducibility              |
| `window`  | int    | Rolling mean window size (must be ≥ 1)       |
| `version` | string | Pipeline version tag included in metrics     |

## Pipeline Steps

1. **Load & validate config** — parse YAML, enforce required keys and types
2. **Set random seed** — `numpy.random.seed(seed)` for determinism
3. **Load & validate dataset** — read CSV, check for `close` column, non-empty
4. **Rolling mean** — `close.rolling(window).mean()`; first `window-1` rows are NaN and excluded from signal
5. **Binary signal** — `1` if `close > rolling_mean`, else `0`
6. **Emit metrics** — write JSON + print to stdout; log summary

## Error Handling

The pipeline validates inputs at every stage. On failure:
- `metrics.json` is still written with `"status": "error"` and an `error_message`
- The process exits with code 1
- All exceptions are logged with full tracebacks

Handled error cases:
- Missing input file
- Empty file / invalid CSV format
- Missing `close` column
- Invalid or missing config keys
- Non-numeric `close` values

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4956,
  "latency_ms": 31,
  "seed": 42,
  "status": "success"
}
```

## Reproducibility

The pipeline is fully deterministic:
- Random seed is set from config before any processing
- Rolling mean and signal logic are purely arithmetic (no stochastic steps)
- Running with the same `data.csv` + `config.yaml` always produces the same `signal_rate`
