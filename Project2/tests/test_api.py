"""Тести REST API та спільної логіки.  Запуск:  python -m pytest -q"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import create_app  # noqa: E402
from pipeline import HORIZON, LAGS, metrics, smape  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("srv")
    models = tmp / "models"
    shutil.copytree(ROOT / "models", models)
    app = create_app(models_dir=models, new_sales_path=tmp / "new_sales.csv",
                     registry_dir=tmp / "registry", uploads_dir=tmp / "uploads")
    app.testing = True
    return app.test_client()


# ---------------------------------------------------------------- службові ендпоінти
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["status"] == "ok"


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Прогноз попиту" in r.get_data(as_text=True)


def test_model_info(client):
    d = client.get("/model/info").get_json()
    assert d["horizon_max"] == HORIZON
    assert set(d["intervals"]) == {"item", "store", "chain"}
    for v in d["intervals"].values():
        assert v["low"] < 1 < v["high"]


def test_dashboard_json_valid(client):
    r = client.get("/api/dashboard")
    assert r.status_code == 200
    d = r.get_json()
    assert {"dataset", "models", "test", "importance", "intervals"} <= set(d)
    assert "NaN" not in r.get_data(as_text=True)


# ---------------------------------------------------------------- прогноз
def test_forecast_one_series(client):
    d = client.post("/forecast", json={"store": 1, "item": 1, "horizon": 14}).get_json()
    assert len(d["forecast"]) == 14 == len(d["dates"])
    assert all(v >= 0 for v in d["forecast"])
    assert all(lo <= f <= hi for lo, f, hi in zip(d["low"], d["forecast"], d["high"]))
    assert d["interval"]["aggregation"] == "item"


def test_forecast_chain_is_sum_of_stores(client):
    chain = client.post("/forecast", json={"store": "all", "item": "all", "horizon": 30}).get_json()
    assert chain["interval"]["aggregation"] == "chain"
    assert len(chain["by_store"]) == 10 and len(chain["by_item"]) == 50
    assert abs(sum(r["total"] for r in chain["by_store"]) - chain["total"]) <= 10


def test_forecast_reasonable_vs_last_year(client):
    d = client.post("/forecast", json={"horizon": 30}).get_json()
    ratio = d["total"] / d["last_year"]["total"]
    assert 0.8 < ratio < 1.4  # мережа зростає кілька відсотків на рік


def test_forecast_starts_after_last_date(client):
    info = client.get("/model/info").get_json()
    d = client.post("/forecast", json={"store": 3, "item": 7, "horizon": 1}).get_json()
    assert d["start"] == str((pd.Timestamp(info["data_last_date"]) + pd.Timedelta(days=1)).date())


@pytest.mark.parametrize("body", [
    {"store": 42}, {"item": 0}, {"item": "x"}, {"horizon": 0}, {"horizon": 400}, {"horizon": "30"}, {"store": True},
])
def test_forecast_validation(client, body):
    r = client.post("/forecast", json=body)
    assert r.status_code == 400
    assert r.get_json()["details"]


def test_forecast_not_json(client):
    r = client.post("/forecast", data="hello", content_type="text/plain")
    assert r.status_code == 400


# ---------------------------------------------------------------- автоматичне оновлення
def test_append_rejects_bad_rows(client):
    assert client.post("/data/append", json={"rows": []}).status_code == 400
    assert client.post("/data/append", json={"rows": [{"date": "2018-01-01"}]}).status_code == 400
    r = client.post("/data/append", json={"rows": [{"date": "2018-01-01", "store": 1, "item": 1, "sales": 5}]})
    assert r.status_code == 400 and "рядів" in r.get_json()["details"][0]
    r = client.post("/data/append", json={"rows": [{"date": "2017-06-01", "store": 1, "item": 1, "sales": 5}]})
    assert r.status_code == 400


def test_append_moves_forecast_forward_and_reset(client):
    before = client.post("/forecast", json={"store": 1, "item": 1, "horizon": 7}).get_json()
    r = client.post("/data/append", json={"simulate_days": 7, "seed": 0})
    assert r.status_code == 200
    d = r.get_json()
    assert d["added_rows"] == 7 * 500 and d["added_days"] == 7
    after = client.post("/forecast", json={"store": 1, "item": 1, "horizon": 7}).get_json()
    assert pd.Timestamp(after["start"]) == pd.Timestamp(before["start"]) + pd.Timedelta(days=7)
    assert client.get("/health").get_json()["appended_days"] == 7
    client.post("/data/reset", json={})
    again = client.post("/forecast", json={"store": 1, "item": 1, "horizon": 7}).get_json()
    assert again["start"] == before["start"] and again["forecast"] == before["forecast"]


def test_model_reload(client):
    r = client.post("/model/reload")
    assert r.status_code == 200 and r.get_json()["status"] == "reloaded"


# ---------------------------------------------------------------- спільна логіка
def test_smape_and_metrics():
    assert smape([10, 0], [10, 0]) == 0
    assert smape([0], [5]) == pytest.approx(200)
    m = metrics(np.array([10, 20]), np.array([12, 18]))
    assert m["MAE"] == pytest.approx(2) and m["Bias, %"] == pytest.approx(0)


def test_no_leakage_lags():
    assert min(LAGS) >= HORIZON


# ---------------------------------------------------------------- навчання з інтерфейсу, версії, документація
def _wait_job(client, job_id, timeout=600):
    import time
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/train/jobs/{job_id}").get_json()
        if j["status"] != "running":
            return j
        time.sleep(1)
    raise TimeoutError(job_id)


def test_train_options_and_validation(client):
    opt = client.get("/train/options").get_json()
    assert {a["key"] for a in opt["algorithms"]} == {"hybrid_lgbm", "lgbm", "hybrid_xgb", "prophet"}
    r = client.post("/train", json={"algorithm": "hybrid_lgbm", "params": {"num_leaves": 1, "foo": 2}})
    assert r.status_code == 400 and len(r.get_json()["details"]) == 2
    assert client.post("/train", json={"algorithm": "arima"}).status_code == 400


def test_train_job_activate_and_back(client):
    r = client.post("/train", json={"algorithm": "lgbm", "params": {"n_estimators": 60, "num_leaves": 15}})
    assert r.status_code == 202
    job = _wait_job(client, r.get_json()["job_id"])
    assert job["status"] == "done", job
    res = job["result"]
    assert set(res["metrics"]) == {"train", "test"} and res["metrics"]["test"]["SMAPE, %"] < 20
    assert any(x["run_id"] == res["run_id"] for x in client.get("/models").get_json()["runs"])
    act = client.post("/models/activate", json={"run_id": res["run_id"]})
    assert act.status_code == 200 and client.get("/health").get_json()["version"] == res["run_id"]
    fc = client.post("/forecast", json={"store": 1, "item": 1, "horizon": 7}).get_json()
    assert "без Prophet" in fc["model"] and all(v >= 0 for v in fc["forecast"])
    client.post("/models/activate", json={"run_id": "default"})
    assert client.get("/health").get_json()["version"] == "default"


def test_prophet_baseline_cannot_be_activated(client):
    job = _wait_job(client, client.post("/train", json={"algorithm": "prophet"}).get_json()["job_id"])
    assert job["status"] == "done"
    assert client.post("/models/activate", json={"run_id": job["result"]["run_id"]}).status_code == 400


def test_upload_sales_csv_then_append(client):
    import io
    info = client.get("/model/info").get_json()
    day = (pd.Timestamp(info["data_last_date"]) + pd.Timedelta(days=1)).date()
    rows = pd.MultiIndex.from_product([[str(day)], range(1, 11), range(1, 51)], names=["date", "store", "item"]).to_frame(index=False)
    rows["sales"] = 20
    good = rows.to_csv(index=False).encode()
    r = client.post("/data/upload", data={"file": (io.BytesIO(good), "new.csv")}, content_type="multipart/form-data")
    assert r.status_code == 200 and r.get_json()["n_rows"] == 500
    bad = rows.iloc[:10].to_csv(index=False).encode()
    r2 = client.post("/data/upload", data={"file": (io.BytesIO(bad), "bad.csv")}, content_type="multipart/form-data")
    assert r2.status_code == 400
    a = client.post("/data/append", json={"upload_id": r.get_json()["upload_id"]})
    assert a.status_code == 200 and a.get_json()["added_rows"] == 500
    client.post("/data/reset", json={})


def test_openapi_covers_all_routes(client):
    spec = client.get("/openapi.json").get_json()
    routes = {str(r).replace("<run_id>", "{run_id}").replace("<job_id>", "{job_id}")
              for r in client.application.url_map.iter_rules() if not str(r).startswith("/static") and str(r) != "/"}
    assert routes - set(spec["paths"]) == set()
    assert client.get("/docs").status_code == 200
