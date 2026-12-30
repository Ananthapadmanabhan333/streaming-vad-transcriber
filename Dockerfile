FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY streaming_vad ./streaming_vad
COPY benchmarks ./benchmarks
COPY tests ./tests

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    pip install --no-cache-dir pytest

# Run automated tests and benchmark verification upon container run
CMD ["sh", "-c", "pytest tests -v && python3 benchmarks/run_benchmark.py"]
