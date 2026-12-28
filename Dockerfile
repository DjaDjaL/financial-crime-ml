# Project 2A, step 8: the fraud scoring API in a container.
# Build (from the repository root, after scripts/p2a_08_serve_and_monitor.py has created data/models/):
#     docker build -t fraud-scorer .
# Run:
#     docker run --rm -p 8000:8000 fraud-scorer
# Then open http://localhost:8000/docs (interactive documentation) or call http://localhost:8000/health
#
# Why a container: the image holds Python, the exact libraries, our code and the model; it runs the same way on a
# laptop, a test server or a cloud service, which removes "it works on my machine" problems.

FROM python:3.12-slim

# LightGBM needs the OpenMP runtime (libgomp), absent from the slim image
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# uv, copied from its official image (same tool as on the development machine). Step 19: a fixed version, not
# :latest (a moving tag means the build can change without any change in this repository)
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

WORKDIR /app
# dependencies first (this layer is cached as long as pyproject.toml / uv.lock do not change), then the code
COPY pyproject.toml uv.lock* README.md ./
COPY src ./src
RUN uv sync --extra serving --no-cache

# the model: the MLflow folder written by scripts/p2a_08_serve_and_monitor.py (no data, no training code needed)
COPY data/models/fraud_scorer_mlflow ./data/models/fraud_scorer_mlflow
ENV MODEL_URI=/app/data/models/fraud_scorer_mlflow

# step 19: do not run as root inside the container (a compromised process then has fewer rights)
RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uv", "run", "--no-sync", "uvicorn", "fincrime.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
