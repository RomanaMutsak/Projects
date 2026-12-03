# Проєкт 2. Прогнозування попиту в рітейлі

Система прогнозування попиту для мережі магазинів з автоматичним оновленням прогнозів та інтеграцією сезонних факторів.

- **Дані:** Store Item Demand Forecasting — 913 000 щоденних продажів 50 товарів у 10 магазинах, 2013–2017 (`data/train.csv`).
- **Модель:** гібрид **Prophet + LightGBM**. Prophet моделює тренд, тижневу й річну сезонність і свята США для продажів мережі; прогноз розподіляється на кожну пару «магазин × товар» за її часткою; LightGBM уточнює його за лагами (≥ 92 днів), ковзними середніми та календарем.
- **Якість (тестовий квартал жовтень – грудень 2017):** SMAPE 12,28% (сезонний наївний прогноз — 17,86%), WAPE 10,67%; для продажів усієї мережі SMAPE 1,28%.
- **Сервіс:** Flask REST API + інтерактивний дашборд (Chart.js), Docker.

## Структура

```
Project2/
├── demand_forecasting.ipynb   # аналіз даних, крос-валідація, порівняння моделей, навчання, збереження
├── pipeline.py                # спільні ознаки і прогноз (ноутбук, API, retrain.py)
├── app.py                     # Flask: REST API + дашборд
├── retrain.py                 # перенавчання на нових даних (для запуску за розкладом)
├── models/                    # артефакти, створені ноутбуком
│   ├── lgbm_model.txt         # LightGBM (текстовий формат — однаково читається на Windows/Linux/Docker)
│   ├── prophet_daily.csv      # прогноз Prophet для мережі до кінця 2018 року
│   ├── shares.csv             # частки рядів «магазин × товар»
│   ├── history_tail.csv.gz    # останні 550 днів продажів (для лагів)
│   ├── meta.json              # параметри, метрики, інтервали
│   └── dashboard_data.json    # дані для графіків дашборду
├── templates/index.html, static/   # дашборд (Chart.js 4.4.1 локально, без інтернету)
├── tests/test_api.py          # 21 тест (pytest)
├── Dockerfile, docker-compose.yml, .dockerignore
├── requirements.txt           # повне середовище (ноутбук)
├── requirements-api.txt       # лише для API / Docker
├── requests.http, sample_request.json   # приклади запитів
└── data/train.csv
```

## Запуск

Python 3.12 або 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

jupyter notebook demand_forecasting.ipynb   # Run All ≈ 15 хв, перезаписує models/
python app.py                               # http://localhost:5000
python -m pytest -q                         # тести
```

Модель у `models/` уже навчена, тож сайт можна запускати й без повторного запуску ноутбука.
При повторному запуску на іншому комп'ютері числа можуть трохи відрізнятися (інша версія бібліотек, процесор).

### Docker

```bash
docker compose up --build          # http://localhost:5000
# або
docker build -t demand-forecast-api .
docker run -p 5000:5000 demand-forecast-api
```

## API

| Метод | Шлях | Призначення |
|---|---|---|
| GET | `/health` | стан сервісу, остання дата даних |
| GET | `/model/info` | модель, період навчання, метрики, інтервали |
| GET | `/api/dashboard` | дані для графіків |
| POST | `/forecast` | прогноз: `{"store": 1..10 або "all", "item": 1..50 або "all", "horizon": 1..92}` |
| POST | `/data/append` | нові продажі `{"rows": [{"date","store","item","sales"}, ...]}` (усі 500 рядів за кожен день) або демо `{"simulate_days": 7}` |
| POST | `/data/reset` | прибрати додані продажі |
| POST | `/model/reload` | перечитати модель після `retrain.py` |

```bash
curl -X POST http://localhost:5000/forecast -H "Content-Type: application/json" -d @sample_request.json
```

Приклад відповіді (скорочено):

```json
{"selection": {"store": 1, "item": 1}, "horizon": 14, "start": "2018-01-01", "end": "2018-01-14",
 "dates": ["2018-01-01", "..."], "forecast": [11.7, 14.4, "..."], "low": [9.5, "..."], "high": [13.9, "..."],
 "total": 218, "total_low": 178, "total_high": 260, "last_year": {"total": 215, "...": "..."},
 "interval": {"level": 0.8, "aggregation": "item"}, "model": "Гібрид Prophet + LightGBM"}
```

## Автоматичне оновлення прогнозів

1. Нові фактичні продажі надходять через `POST /data/append` (або кнопку на дашборді) і зберігаються в `data/new_sales.csv`.
2. Сервіс одразу перераховує прогноз: лаги беруть свіжі дані, горизонт зсувається вперед.
3. Періодично (наприклад, щотижня за розкладом) `python retrain.py` перенавчає Prophet і LightGBM на всіх даних, після чого `POST /model/reload` підхоплює нову модель без перезапуску.

## Обмеження

- У датасеті немає акцій, цін і погоди, тому регресори promotion / weather_temp з прикладу програми не використовуються; свята враховуються через календар США (Prophet + ознака `is_holiday`).
- Prophet моделює продажі мережі загалом, а не кожного ряду окремо (500 моделей Prophet були б надто повільними); індивідуальні відмінності рядів враховує LightGBM.
- Інтервал прогнозу емпіричний (з похибок крос-валідації), а не ймовірнісний.
