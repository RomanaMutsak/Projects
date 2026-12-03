"""Автотести: python -m unittest discover -s tests -v   (запускати з кореня проєкту)"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from features import FEATURE_COLUMNS, create_medical_features  # noqa: E402

MODEL_PATH = os.path.join(ROOT, "models", "disease_model.pkl")
SAMPLE_PATH = os.path.join(ROOT, "sample_request.json")

VALID = {
    "Age": 63, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 150, "Cholesterol": 280,
    "FastingBS": 1, "RestingECG": "ST", "MaxHR": 112, "ExerciseAngina": "Y", "Oldpeak": 2.5,
    "ST_Slope": "Flat",
}


class TestFeatures(unittest.TestCase):
    def test_columns_and_order(self):
        X = create_medical_features(pd.DataFrame([VALID]))
        self.assertEqual(list(X.columns), FEATURE_COLUMNS)

    def test_zero_cholesterol_is_missing(self):
        X = create_medical_features(pd.DataFrame([dict(VALID, Cholesterol=0)]))
        self.assertTrue(np.isnan(X["Cholesterol"].iloc[0]))
        self.assertEqual(X["chol_missing"].iloc[0], 1)
        self.assertTrue(np.isnan(X["chol_category"].iloc[0]))

    def test_categories_and_risk_score(self):
        X = create_medical_features(pd.DataFrame([VALID]))
        self.assertEqual(X["bp_category"].iloc[0], 2)       # 150 -> гіпертензія
        self.assertEqual(X["chol_category"].iloc[0], 2)     # 280 -> високий
        self.assertEqual(X["risk_score"].iloc[0], 2 + 2 + 1.5 + 1.5)
        self.assertAlmostEqual(X["hr_pct_max"].iloc[0], 112 / (220 - 63))

    def test_unknown_category_raises(self):
        with self.assertRaises(ValueError):
            create_medical_features(pd.DataFrame([dict(VALID, ChestPainType="XYZ")]))


@unittest.skipUnless(os.path.exists(MODEL_PATH), "Модель не знайдено — спершу запустіть ноутбук")
class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app import create_app
        cls.client = create_app(MODEL_PATH).test_client()

    def post(self, payload, path="/predict/risk"):
        return self.client.post(path, json=payload)

    def test_health_and_info(self):
        self.assertEqual(self.client.get("/health").get_json()["status"], "ok")
        info = self.client.get("/model/info").get_json()
        self.assertIn("threshold", info)
        self.assertIn("Чутливість", info["metrics_test"])

    def test_predict_ok_and_shap_additive(self):
        r = self.post(VALID)
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertTrue(0 <= body["probability"] <= 1)
        self.assertIn(body["risk_level"]["code"], {"low", "elevated", "high"})
        self.assertEqual(body["screening_positive"], body["probability"] >= body["threshold"])
        exp = body["explanation"]
        total = exp["base_value"] + sum(c["value"] for c in exp["contributions"])
        self.assertAlmostEqual(total, body["probability"], delta=0.01)  # SHAP: база + внески = прогноз

    def test_high_risk_profile_is_positive(self):
        self.assertTrue(self.post(VALID).get_json()["screening_positive"])

    @unittest.skipUnless(os.path.exists(SAMPLE_PATH), "sample_request.json відсутній")
    def test_sample(self):
        with open(SAMPLE_PATH, encoding="utf-8") as f:
            self.assertEqual(self.post(json.load(f)).status_code, 200)

    def test_cholesterol_null_and_missing_field(self):
        self.assertEqual(self.post(dict(VALID, Cholesterol=None)).status_code, 200)
        no_chol = {k: v for k, v in VALID.items() if k != "Cholesterol"}
        self.assertEqual(self.post(no_chol).status_code, 200)

    def test_aliases_accepted(self):
        r = self.post(dict(VALID, Sex="male", ExerciseAngina="yes", ST_Slope="flat", FastingBS=True))
        self.assertEqual(r.status_code, 200)

    def test_validation_errors(self):
        bad = [dict(VALID, Age="old"), dict(VALID, Age=150), dict(VALID, Age=40.5),
               dict(VALID, Cholesterol=5), dict(VALID, ChestPainType="XYZ"), dict(VALID, FastingBS=3),
               {k: v for k, v in VALID.items() if k != "MaxHR"}]
        for payload in bad:
            r = self.post(payload)
            self.assertEqual(r.status_code, 400, payload)
            self.assertIn("details", r.get_json())

    def test_not_json(self):
        r = self.client.post("/predict/risk", data="x", content_type="text/plain")
        self.assertEqual(r.status_code, 400)

    def test_whatif_consistent(self):
        body = self.post(VALID, "/predict/whatif").get_json()
        risk = self.post(VALID).get_json()["probability"]
        self.assertAlmostEqual(body["probability"], risk, places=4)
        slope = {d["x"]: d["y"] for d in body["categories"]["ST_Slope"]}
        self.assertAlmostEqual(slope["Flat"], risk, places=4)
        self.assertEqual(set(body["numeric"]), {"Age", "MaxHR", "RestingBP", "Cholesterol", "Oldpeak"})

    def test_dashboard_and_page(self):
        d = self.client.get("/api/dashboard").get_json()
        for key in ("dataset", "models", "best", "shap"):
            self.assertIn(key, d)
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("dashboard.js", page.get_data(as_text=True))
        for path in ("/static/js/dashboard.js", "/static/css/style.css", "/static/vendor/chart.umd.min.js"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, path)
            r.close()


if __name__ == "__main__":
    unittest.main()


class TestTrainingAndDocs(unittest.TestCase):
    """Навчання з інтерфейсу, клінічний поріг, журнал експериментів, версії моделей, документація."""

    @classmethod
    def setUpClass(cls):
        import tempfile
        from app import create_app
        cls.tmp = tempfile.mkdtemp()
        app = create_app(MODEL_PATH, registry_dir=os.path.join(cls.tmp, "registry"),
                         uploads_dir=os.path.join(cls.tmp, "uploads"))
        cls.client = app.test_client()

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_options_and_preview(self):
        opt = self.client.get("/train/options").get_json()
        self.assertEqual({a["key"] for a in opt["algorithms"]}, {"logreg", "random_forest", "xgboost", "lightgbm"})
        prev = self.client.get("/data/preview").get_json()
        self.assertEqual(prev["n_rows"], 918)
        self.assertEqual(sum(prev["target"]["counts"]["values"]), 918)

    def test_train_lightgbm_reproduces_notebook(self):
        r = self.client.post("/train", json={"algorithm": "lightgbm"})   # параметри = LightGBM (tuned)
        self.assertEqual(r.status_code, 200)
        res = r.get_json()
        self.assertAlmostEqual(res["metrics"]["test"]["ROC-AUC"], 0.927, delta=0.01)
        self.assertGreaterEqual(res["metrics"]["cv"]["Чутливість"], 0.90)   # правило вибору порогу
        self.assertEqual({c["type"] for c in res["charts"]}, {"xy", "confusion", "bar"})

    def test_early_stopping_and_validation(self):
        r = self.client.post("/train", json={"algorithm": "xgboost", "early_stopping": True,
                                             "params": {"n_estimators": 2000}}).get_json()
        self.assertLess(r["best_iteration"], 2000)
        bad = self.client.post("/train", json={"algorithm": "lightgbm", "params": {"num_leaves": 1}})
        self.assertEqual(bad.status_code, 400)

    def test_logreg_trains_but_cannot_be_activated(self):
        r = self.client.post("/train", json={"algorithm": "logreg", "params": {"C": 1.0}}).get_json()
        self.assertFalse(r["activatable"])
        self.assertEqual(self.client.post("/models/activate", json={"run_id": r["run_id"]}).status_code, 400)

    def test_activate_version_changes_predictions_and_back(self):
        run = self.client.post("/train", json={"algorithm": "random_forest", "params": {"n_estimators": 100}}).get_json()
        self.client.post("/models/activate", json={"run_id": run["run_id"]})
        res = self.client.post("/predict/risk", json=VALID).get_json()
        self.assertIn("Random Forest", res["model"])
        self.assertAlmostEqual(res["explanation"]["base_value"] + sum(c["value"] for c in res["explanation"]["contributions"]),
                               res["probability"], delta=0.01)   # SHAP працює і для нової моделі
        self.client.post("/models/activate", json={"run_id": "default"})
        self.assertEqual(self.client.get("/health").get_json()["version"], "default")

    def test_upload_csv(self):
        import io
        with open(os.path.join(ROOT, "heart.csv"), "rb") as f:
            raw = f.read()
        ok = self.client.post("/data/upload", data={"file": (io.BytesIO(raw), "patients.csv")},
                              content_type="multipart/form-data")
        self.assertEqual(ok.status_code, 200)
        bad = io.BytesIO(raw.replace(b",ASY,", b",XYZ,", 3))
        r = self.client.post("/data/upload", data={"file": (bad, "bad.csv")}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 400)

    def test_openapi_covers_all_routes(self):
        spec = self.client.get("/openapi.json").get_json()
        routes = {str(r).replace("<run_id>", "{run_id}") for r in self.client.application.url_map.iter_rules()
                  if not str(r).startswith("/static") and str(r) != "/"}
        self.assertEqual(routes - set(spec["paths"]), set())
        self.assertEqual(self.client.get("/docs").status_code, 200)
