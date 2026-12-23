FROM python:3.13-slim

# libgomp1 : requis par LightGBM et XGBoost. tzdata : heure de New York.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tzdata && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# Les outils de notebook et de test ne servent pas en production.
RUN grep -vE '^(jupyter|pytest|matplotlib)' requirements.txt > prod.txt && pip install --no-cache-dir -r prod.txt

COPY . .
RUN useradd --uid 10001 --no-create-home app && mkdir -p /data && chown app /data

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    SOFR_LAB_STATE=/data SOFR_LAB_SEED=/app/data/raw PORT=8000
USER app
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=60s --timeout=10s --start-period=60s \
  CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=8)"

# Un seul processus : le fil d'actualisation vit dedans.
CMD ["sh", "-c", "exec uvicorn web.server:app --host 0.0.0.0 --port ${PORT} --workers 1"]
