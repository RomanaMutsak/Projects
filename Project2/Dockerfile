# Образ REST API + дашборду прогнозування попиту (з навчанням моделей з інтерфейсу)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODELS_DIR=/app/models \
    NEW_SALES_PATH=/app/store/new_sales.csv \
    REGISTRY_DIR=/app/store/registry \
    UPLOADS_DIR=/app/store/uploads

# libgomp1 потрібна LightGBM/XGBoost (OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# повністю зафіксоване дерево залежностей (requirements-api.lock), щоб образ збирався однаково
COPY requirements-api.lock .
RUN pip install -r requirements-api.lock

COPY pipeline.py app.py training.py retrain.py openapi.json ./
COPY models/ ./models/
COPY templates/ ./templates/
COPY static/ ./static/
# історія продажів потрібна для перенавчання з інтерфейсу та retrain.py
COPY data/train.csv ./data/train.csv

# непривілейований користувач; /app/store — нові продажі, журнал експериментів, версії моделей (volume)
RUN useradd --create-home appuser && mkdir -p /app/store && chown -R appuser /app/store
USER appuser

EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')" || exit 1

# 1 воркер: прогноз і фонові завдання навчання тримаються в пам'яті процесу; 4 потоки для паралельних запитів
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "120", "app:create_app()"]
