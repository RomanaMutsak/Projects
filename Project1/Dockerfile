FROM python:3.13-slim

# libgomp1 потрібна LightGBM/XGBoost (OpenMP) у slim-образі
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# повністю зафіксоване дерево залежностей (requirements-api.lock), щоб образ збирався однаково
COPY requirements-api.lock .
RUN pip install --no-cache-dir -r requirements-api.lock

COPY app.py features.py training.py openapi.json Housing.csv ./
COPY templates/ ./templates/
COPY static/ ./static/
COPY models/ ./models/

# не запускаємо від root; /app/store — журнал експериментів, версії моделей, завантажені CSV (volume)
RUN useradd --create-home appuser && mkdir -p /app/store && chown appuser /app/store
USER appuser

EXPOSE 5000
ENV MODEL_PATH=models/house_price_model.pkl \
    REGISTRY_DIR=/app/store/registry \
    UPLOADS_DIR=/app/store/uploads

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')"

# timeout 180 с: навчання ансамблю з інтерфейсу триває кілька секунд, але з запасом для повільних машин
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "180", "app:create_app()"]
