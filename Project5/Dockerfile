FROM python:3.13-slim

# libgomp1 потрібна XGBoost/LightGBM (OpenMP) у slim-образі
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# повністю зафіксоване дерево залежностей; версії ML-бібліотек = ті, на яких навчено модель
COPY requirements-api.lock .
RUN pip install --no-cache-dir -r requirements-api.lock

COPY app.py features.py explain.py training.py openapi.json heart.csv ./
COPY templates/ ./templates/
COPY static/ ./static/
COPY models/ ./models/

# не запускаємо від root; /app/store — журнал експериментів, версії моделей, завантажені CSV (volume)
RUN useradd --create-home appuser && mkdir -p /app/store && chown appuser /app/store
USER appuser

EXPOSE 5000
ENV MODEL_PATH=models/disease_model.pkl \
    REGISTRY_DIR=/app/store/registry \
    UPLOADS_DIR=/app/store/uploads \
    OMP_NUM_THREADS=1 \
    NUMBA_CACHE_DIR=/tmp/numba

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')"

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "180", "app:create_app()"]
