"""Автотести: python -m unittest discover -s tests -v   (запускати з кореня проєкту)"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from features import FEATURE_COLUMNS, engineer_features, to_binary  # noqa: E402

MODEL_PATH = os.path.join(ROOT, "models", "house_price_model.pkl")
SAMPLE_PATH = os.path.join(ROOT, "sample_request.json")

VALID = {
    "area": 7420, "bedrooms": 4, "bathrooms": 2, "stories": 3, "parking": 2,
    "mainroad": "yes", "guestroom": "no", "basement": "no",
    "hotwaterheating": "no", "airconditioning": "yes", "prefarea": "yes",
    "furnishingstatus": "furnished",
}


class TestFeatures(unittest.TestCase):
    def test_to_binary(self):
        self.assertEqual(to_binary("yes"), 1)
        self.assertEqual(to_binary("No"), 0)
        self.assertEqual(to_binary(True), 1)
        with self.assertRaises(ValueError):
            to_binary("maybe")

    def test_engineer_features_columns_and_order(self):
        X = engineer_features(pd.DataFrame([VALID]))
        self.assertEqual(list(X.columns), FEATURE_COLUMNS)
        self.assertEqual(X.shape, (1, len(FEATURE_COLUMNS)))
        self.assertEqual(X["total_rooms"].iloc[0], 6)
        self.assertEqual(X["amenities_count"].iloc[0], 2)
        self.assertEqual(X["furnishing_furnished"].iloc[0], 1)
        self.assertFalse(X.isna().any().any())

    def test_unknown_furnishing_raises(self):
        bad = dict(VALID, furnishingstatus="luxury")
        with self.assertRaises(ValueError):
            engineer_features(pd.DataFrame([bad]))

    def test_zero_bedrooms_no_division_error(self):
        X = engineer_features(pd.DataFrame([dict(VALID, bedrooms=0)]))
        self.assertTrue(pd.notna(X["area_per_bedroom"].iloc[0]))


@unittest.skipUnless(os.path.exists(MODEL_PATH), "Модель не знайдено — спершу запустіть ноутбук")
class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app import create_app
        cls.client = create_app(MODEL_PATH).test_client()

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["status"], "ok")

    def test_model_info(self):
        r = self.client.get("/model/info")
        self.assertEqual(r.status_code, 200)
        self.assertIn("metrics_test", r.get_json())

    def test_predict_ok(self):
        r = self.client.post("/predict/price", json=VALID)
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertGreater(body["predicted_price"], 0)
        rng = body["price_range"]
        self.assertLessEqual(rng["min"], body["predicted_price"])
        self.assertGreaterEqual(rng["max"], body["predicted_price"])

    @unittest.skipUnless(os.path.exists(SAMPLE_PATH), "sample_request.json відсутній")
    def test_predict_with_sample_from_dataset(self):
        with open(SAMPLE_PATH, encoding="utf-8") as f:
            sample = json.load(f)
        r = self.client.post("/predict/price", json=sample)
        self.assertEqual(r.status_code, 200)

    def test_booleans_accepted(self):
        payload = dict(VALID, mainroad=True, guestroom=False)
        self.assertEqual(self.client.post("/predict/price", json=payload).status_code, 200)

    def test_missing_field(self):
        payload = {k: v for k, v in VALID.items() if k != "area"}
        r = self.client.post("/predict/price", json=payload)
        self.assertEqual(r.status_code, 400)
        self.assertIn("details", r.get_json())

    def test_wrong_type(self):
        r = self.client.post("/predict/price", json=dict(VALID, area="велика"))
        self.assertEqual(r.status_code, 400)

    def test_out_of_range(self):
        r = self.client.post("/predict/price", json=dict(VALID, area=-5))
        self.assertEqual(r.status_code, 400)

    def test_bad_category(self):
        r = self.client.post("/predict/price", json=dict(VALID, furnishingstatus="luxury"))
        self.assertEqual(r.status_code, 400)

    def test_bad_binary(self):
        r = self.client.post("/predict/price", json=dict(VALID, mainroad="maybe"))
        self.assertEqual(r.status_code, 400)

    def test_not_json(self):
        r = self.client.post("/predict/price", data="not json", content_type="text/plain")
        self.assertEqual(r.status_code, 400)

    def test_json_array_rejected(self):
        r = self.client.post("/predict/price", json=[VALID])
        self.assertEqual(r.status_code, 400)

    # ---------- веб-інтерфейс та дашборд ----------
    def test_index_page(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/html", r.content_type)
        self.assertIn("dashboard.js", r.get_data(as_text=True))

    def test_static_assets(self):
        for path in ("/static/js/dashboard.js", "/static/css/style.css", "/static/vendor/chart.umd.min.js"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, path)
            r.close()

    def test_dashboard_data(self):
        r = self.client.get("/api/dashboard")
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        for key in ("dataset", "models", "best", "importance", "interval"):
            self.assertIn(key, body)
        self.assertEqual(len(body["best"]["actual"]), len(body["best"]["predicted"]))

    # ---------- аналіз чутливості ----------
    def test_sensitivity_ok(self):
        r = self.client.post("/predict/sensitivity", json=VALID)
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        price = self.client.post("/predict/price", json=VALID).get_json()["predicted_price"]
        self.assertEqual(body["base_price"], price)  # узгоджено з /predict/price
        self.assertEqual(len(body["area_curve"]), 40)
        self.assertEqual(len(body["toggles"]), 6)
        self.assertEqual({d["x"] for d in body["furnishing"]},
                         {"furnished", "semi-furnished", "unfurnished"})
        # точка поточного значення на кривій «що, якщо» збігається з базовим прогнозом
        bed = {d["x"]: d["y"] for d in body["discrete"]["bedrooms"]}
        self.assertEqual(bed[VALID["bedrooms"]], body["base_price"])

    def test_sensitivity_validates(self):
        r = self.client.post("/predict/sensitivity", json=dict(VALID, area="x"))
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()


class TestTrainingAndDocs(unittest.TestCase):
    """Навчання з інтерфейсу, журнал експериментів, версії моделей, документація API."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        from app import create_app
        cls.tmp = tempfile.mkdtemp()
        app = create_app(MODEL_PATH, registry_dir=os.path.join(cls.tmp, "registry"),
                         uploads_dir=os.path.join(cls.tmp, "uploads"))
        app.testing = True
        cls.client = app.test_client()

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_options_and_preview(self):
        opt = self.client.get("/train/options").get_json()
        self.assertEqual({a["key"] for a in opt["algorithms"]},
                         {"ridge", "random_forest", "xgboost", "lightgbm", "ensemble"})
        prev = self.client.get("/data/preview?dataset_id=builtin").get_json()
        self.assertEqual(prev["n_rows"], 545)

    def test_train_ridge_reproduces_notebook_baseline(self):
        r = self.client.post("/train", json={"algorithm": "ridge", "params": {"alpha": 1.0}})
        self.assertEqual(r.status_code, 200)
        m = r.get_json()["metrics"]
        self.assertEqual(set(m), {"train", "cv", "test"})
        self.assertAlmostEqual(m["test"]["RMSE"], 1_314_060, delta=5)   # як у ноутбуці

    def test_train_with_early_stopping(self):
        r = self.client.post("/train", json={"algorithm": "lightgbm", "early_stopping": True,
                                             "params": {"n_estimators": 1000}}).get_json()
        self.assertTrue(r["early_stopping"])
        self.assertLess(r["best_iteration"], 1000)

    def test_train_validation(self):
        r = self.client.post("/train", json={"algorithm": "xgboost", "params": {"max_depth": 99, "foo": 1}})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(len(r.get_json()["details"]), 2)
        self.assertEqual(self.client.post("/train", json={"algorithm": "svm"}).status_code, 400)

    def test_upload_valid_and_invalid_csv(self):
        import io
        with open(os.path.join(ROOT, "Housing.csv"), "rb") as f:
            raw = f.read()
        ok = self.client.post("/data/upload", data={"file": (io.BytesIO(raw), "my.csv")},
                              content_type="multipart/form-data")
        self.assertEqual(ok.status_code, 200)
        ds = ok.get_json()["dataset_id"]
        bad = self.client.post("/data/upload", data={"file": (io.BytesIO(b"a,b\n1,2\n"), "bad.csv")},
                               content_type="multipart/form-data")
        self.assertEqual(bad.status_code, 400)
        r = self.client.post("/train", json={"dataset_id": ds, "algorithm": "ridge"})
        self.assertEqual(r.status_code, 200)

    def test_activate_version_and_back(self):
        run = self.client.post("/train", json={"algorithm": "random_forest",
                                               "params": {"n_estimators": 50}}).get_json()
        self.client.post("/models/activate", json={"run_id": run["run_id"]})
        self.assertEqual(self.client.get("/health").get_json()["version"], run["run_id"])
        price = self.client.post("/predict/price", json=VALID).get_json()
        self.assertIn("Random Forest", price["model"])
        self.assertTrue(any(x["run_id"] == run["run_id"] for x in self.client.get("/models").get_json()["runs"]))
        self.client.post("/models/activate", json={"run_id": "default"})
        self.assertEqual(self.client.get("/health").get_json()["version"], "default")
        self.assertEqual(self.client.post("/models/activate", json={"run_id": "nope"}).status_code, 404)

    def test_openapi_covers_all_routes(self):
        spec = self.client.get("/openapi.json").get_json()
        self.assertEqual(spec["openapi"][:1], "3")
        app_routes = {str(r).replace("<run_id>", "{run_id}") for r in self.client.application.url_map.iter_rules()
                      if not str(r).startswith("/static") and str(r) != "/"}
        self.assertEqual(app_routes - set(spec["paths"]), set())
        self.assertEqual(self.client.get("/docs").status_code, 200)
