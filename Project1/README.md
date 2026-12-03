# Проєкт 1: Прогнозування цін нерухомості

**POC-сценарій:** API та веб-дашборд для миттєвої оцінки вартості житлової нерухомості за її структурними характеристиками та розташуванням.

- **Датасет:** [Housing Price Prediction](https://www.kaggle.com/datasets/harishkumardatalab/housing-price-prediction) (`Housing.csv`, 545 будинків, ціни в ₹)
- **Моделі:** Random Forest, XGBoost, LightGBM, **ансамбль XGBoost + LightGBM** (Algorithm 1 програми) + бейзлайни
- **Сервіс:** Flask REST API + інтерактивний дашборд, Docker

## Структура
```
Project1/
├── house_price_prediction.ipynb   # EDA → ознаки → моделі → тюнінг → ансамбль → оцінка → збереження → висновки
├── features.py                    # підготовка ознак (спільна для ноутбука й API, без training/serving skew)
├── training.py                    # навчання з інтерфейсу: дані, алгоритми, валідація, журнал експериментів, версії
├── app.py                         # Flask: REST API + веб-дашборд
├── openapi.json                   # специфікація API (OpenAPI 3) — Swagger UI на /docs
├── templates/index.html, docs.html  # сторінка дашборду та Swagger UI
├── static/
│   ├── css/style.css              # стилі (світла/темна тема, адаптивність)
│   ├── js/dashboard.js            # логіка дашборду та графіки
│   ├── js/training.js, css/training.css   # вкладка «Навчання»
│   └── vendor/                    # Chart.js 4.4.1 і Swagger UI 5 (локально, працюють без інтернету)
├── models/
│   ├── house_price_model.pkl      # навчена модель + інтервал + метрики
│   ├── dashboard_data.json        # дані для графіків (створює ноутбук)
│   ├── split.json                 # індекси train/test (створює ноутбук, для відтворюваності)
│   └── registry/                  # журнал експериментів runs.jsonl і версії моделей з інтерфейсу (не в git)
├── tests/test_api.py              # 28 автотестів (unittest)
├── requests.http                  # ручне тестування в VS Code (REST Client)
├── Dockerfile, docker-compose.yml
├── requirements.txt               # повне середовище
├── requirements-api.txt           # мінімальне середовище для API / Docker
├── requirements-api.lock          # повністю зафіксоване дерево залежностей (Docker, CI)
├── sample_request.json            # приклад запиту
└── Housing.csv                    # датасет
```

## Швидкий старт

Модель уже навчена (`models/` у комплекті), тому можна одразу запускати сервіс.

**1. Середовище** (Python **3.12 або 3.13**, з папки проєкту)
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   |   source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

**2. Сервіс**
```bash
python app.py
```
Відкрийте **http://localhost:5000** у браузері.

**3. Перенавчання (за бажанням).** Відкрийте `house_price_prediction.ipynb`, оберіть kernel із `.venv` і виконайте **Run All**. Ноутбук перезапише `models/house_price_model.pkl`, `models/dashboard_data.json` і `sample_request.json`. На 2-ядерній машині це займає близько 8 хвилин (через `RandomizedSearchCV`).

**4. Навчання з інтерфейсу.** Вкладка **«Навчання»** дашборду (або `POST /train`) навчає нову модель за секунди: можна вибрати алгоритм, гіперпараметри та власний CSV, порівняти запуски в журналі експериментів і зробити будь-яку версію активною (`POST /models/activate`).

## Веб-дашборд

| Вкладка | Що показує |
|---|---|
| **Калькулятор** | Повзунки, перемикачі та готові приклади (Економ / Середній / Преміум). Прогноз **перераховується наживо** при будь-якій зміні. Показує ціну з анімацією, 80% інтервал на шкалі ринку, ціну за фт², перцентиль на ринку та графіки: *ціна vs площа* (з інтервалом), *скільки додає кожна опція*, *що, якщо змінити* (спальні, санвузли, поверхи, паркінг, меблі), *ваш будинок на ринку*. Сценарії можна зберігати й порівнювати |
| **Аналіз даних** | KPI датасету, розподіл цін, діаграма розсіювання «ціна–площа», медіанна ціна за будь-якою ознакою (вибір зі списку), кореляція ознак з ціною |
| **Якість моделі** | KPI (R², MAPE, RMSE, ±10%, покриття інтервалу), порівняння всіх моделей за обраною метрикою, «факт vs прогноз», розподіл похибок, важливість ознак (permutation або вбудована), таблиця метрик |
| **Навчання** | Вибір даних (вбудований датасет або власний CSV з перевіркою і попереднім переглядом), вибір алгоритму (Ridge, Random Forest, XGBoost, LightGBM, ансамбль) і гіперпараметрів, рання зупинка, кнопка «Навчити». Результат: метрики train / CV / тест, ознаки перенавчання, «факт vs прогноз», розподіл похибок. Кнопка «Зробити активною» перемикає модель калькулятора. Журнал експериментів з графіком порівняння всіх запусків |
| **API** | Опис ендпоінтів і консоль для живих запитів; повна документація — Swagger UI на **/docs** |

Також є світла й темна тема (кнопка в шапці), адаптивна верстка для телефону та підказки при наведенні на графіки.

## REST API

| Метод | Шлях | Опис |
|---|---|---|
| GET | `/health` | стан сервісу |
| GET | `/model/info` | назва моделі, дата навчання, метрики на тесті |
| GET | `/api/dashboard` | дані для графіків дашборду |
| GET | `/metrics` | метрики активної моделі |
| POST | `/predict/price` | прогноз + 80% інтервал |
| POST | `/predict/sensitivity` | аналіз «що, якщо»: криві залежності ціни від характеристик |
| GET | `/train/options` | алгоритми, гіперпараметри (з межами), датасети |
| POST | `/data/upload` | завантажити CSV (multipart, поле `file`) → перевірка + попередній перегляд |
| GET | `/data/preview` | попередній перегляд датасету |
| POST | `/train` | навчити модель: `{"dataset_id": "builtin", "algorithm": "lightgbm", "params": {...}, "early_stopping": true}` |
| GET | `/models` | журнал експериментів (усі запуски з метриками) і активна версія |
| GET | `/models/<run_id>` | деталі запуску |
| POST | `/models/activate` | `{"run_id": "..."}` або `{"run_id": "default"}` (модель з ноутбука) |
| GET | `/docs`, `/openapi.json` | Swagger UI та специфікація OpenAPI 3 |

**Формат запиту.** Усі 12 полів обов'язкові:
- `area`, `bedrooms`, `bathrooms`, `stories`, `parking`: числа;
- `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`: `yes`/`no`;
- `furnishingstatus`: `furnished` / `semi-furnished` / `unfurnished`.

```json
{"predicted_price": 10628003,
 "price_range": {"min": 8449620, "max": 13439602, "level": 0.8},
 "model": "Ensemble XGB+LGBM"}
```
Невалідний запит повертає `400` зі списком помилок у `details`.

## Тестування
- Автотести: `python -m unittest discover -s tests -v` (28 тестів: ознаки, валідація, усі ендпоінти, навчання з інтерфейсу, завантаження CSV, активація версій, покриття OpenAPI, сторінка, статика). Ті самі тести запускає CI (GitHub Actions) на кожен push
- Вручну: `requests.http` (розширення **REST Client**), вкладка **API** в дашборді, Postman або curl:
  ```bash
  curl -X POST http://localhost:5000/predict/price -H "Content-Type: application/json" -d @sample_request.json
  ```

## Docker
```bash
docker compose up --build
# або: docker build -t house-price-api . && docker run -p 5000:5000 house-price-api
```
Образ (`python:3.13-slim` + gunicorn, запуск не від root, healthcheck) містить API, дашборд, модель і `Housing.csv` (для навчання з інтерфейсу). Залежності ставляться з `requirements-api.lock`. Журнал експериментів і версії моделей зберігаються у volume `house-store` (`/app/store`). Ноутбук і тести в образ не потрапляють.

## Результати

| Модель | RMSE (тест) | R² | MAPE | у межах ±10% |
|---|---|---|---|---|
| **Ensemble XGB+LGBM (у продакшені)** | 1.34 млн ₹ | 0.65 | 20.2% | 35% |
| Baseline: Ridge | 1.31 млн ₹ | 0.66 | 20.3% | 27% |
| Baseline: середнє | 2.32 млн ₹ | −0.07 | 37.6% | 17% |

Ціль програми (похибка 5–7%) на цьому датасеті недосяжна: у ньому лише 545 рядків і немає локації, року побудови та стану будинку. Тому сервіс повертає чесний емпіричний 80% інтервал. Детально про це в розділі «Висновки» ноутбука.
