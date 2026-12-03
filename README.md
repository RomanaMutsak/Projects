# Проєкт з розробки системи аналізу даних

**Муцак Романа, група ФЕІ-42** · Львівський національний університет імені Івана Франка · викладач проф. Павлишенко Б. М.

Три POC-проєкти з програми курсу. Кожен — самодостатня папка: Jupyter-ноутбук (аналіз і навчання), Flask REST API
з вебдашбордом (прогноз, аналіз даних, якість моделі, **навчання моделей з інтерфейсу**, API), документація Swagger,
автотести, Docker і звіт у PDF.

| Папка | Проєкт | Задача | Фінальна модель | Ключовий результат (тест) |
|---|---|---|---|---|
| [`Project1`](Project1) | Прогнозування цін нерухомості | регресія | ансамбль XGBoost + LightGBM | MAPE 20,2%, R² 0,65 (бейзлайн «середнє»: 37,6%) |
| [`Project2`](Project2) | Прогнозування попиту в рітейлі | часові ряди | гібрид Prophet + LightGBM | SMAPE 12,28% (сезонний наївний: 17,86%); мережа 1,28% |
| [`Project5`](Project5) | Прогнозування захворювань (серце) | бінарна класифікація | LightGBM + SHAP, поріг 0,50 | ROC-AUC 0,927, чутливість 92,2% |

## Структура кожного проєкту

```
ProjectN/
├── *.ipynb                      # EDA → ознаки → моделі → валідація → тюнінг → train/CV/тест → збереження → висновки
├── features.py / pipeline.py    # спільна передобробка для навчання та інференсу
├── training.py                  # навчання з інтерфейсу, журнал експериментів, версії моделей
├── app.py                       # Flask REST API + вебдашборд
├── openapi.json                 # специфікація API → Swagger UI на /docs
├── models/                      # навчена модель, метадані, дані для графіків, split.json
├── templates/, static/          # дашборд (Chart.js) і Swagger UI — локально, без інтернету
├── tests/                       # автотести (unittest / pytest)
├── Dockerfile, docker-compose.yml, .dockerignore
├── requirements.txt             # повне середовище (ноутбук)
├── requirements-api.txt / .lock # API і Docker; .lock — повністю зафіксовані версії
├── README.md                    # опис, запуск, приклади API
└── Муцак_ФЕІ-42_ЗВІТ_ПроєктN.pdf
```

## Швидкий старт (Windows PowerShell)

```powershell
git clone https://github.com/RomanaMutsak/Projects.git
cd Projects\Project2              # або Project1, Project5
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
py app.py                          # http://localhost:5000 ; документація API — http://localhost:5000/docs
```

Docker: `docker compose up --build` у папці проєкту.

## Якість коду і CI

- Автотести: `python -m unittest discover -s tests -v` (Project1 — 28 тестів, Project5 — 21) і `python -m pytest -v` (Project2 — 26).
- GitHub Actions (`.github/workflows/ci.yml`) на кожен push і pull request запускає тести всіх трьох проєктів
  на зафіксованих версіях (`requirements-api.lock`), збирає Docker-образи і перевіряє `/health` у запущеному контейнері.
- Великі файли: найбільший — `Project2/data/train.csv` (17 МБ, < 100 МБ ліміту GitHub), моделі 0,2–1 МБ,
  тому Git LFS / DVC не потрібні. Журнал експериментів і версії моделей з інтерфейсу (`models/registry/`) у git не потрапляють.

## Робота з репозиторієм

Розробка ведеться в гілці `dev`, зміни потрапляють у `main` через злиття (merge / pull request) після проходження CI.
