FROM python:3.9-slim

LABEL maintainer="Ranvir Kumar" \
      description="MLOps batch job — rolling-mean signal pipeline"

WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and data
COPY run.py .
COPY config.yaml .
COPY data.csv .

# Default command — mirrors the required CLI
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
