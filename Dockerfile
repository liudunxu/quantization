FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Single source of truth for deps (requirements.txt mirrors pyproject.toml).
# No `|| true`: a failed install must fail the build, not ship a broken image.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir fastapi uvicorn

COPY . .

RUN mkdir -p cache data logs models

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

EXPOSE 8000

# Render / Hugging Face Spaces inject $PORT; fall back to 8000 locally.
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT','8000'))" || exit 1

CMD python scripts/predict.py --serve --host 0.0.0.0 --port ${PORT:-8000}
