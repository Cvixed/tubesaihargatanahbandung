"""Comprehensive automated audit & regression test suite for BumiPrice.

Covers:
1. Synthetic dataset generator invariants (`ml/generate_sample_data.py`).
2. ML pipeline invariants, data leakage checks, corrupted CSV handling,
   strict RFC 8259 JSON serialization, and exact mathematical identities
   across Multiple Linear, Polynomial (Degree 2), and Ridge (L2) models
   (`ml/train_and_evaluate.py`).
3. FastAPI backend contract, domain rules, edge cases, and OpenAI explainer
   fallback behavior (`backend/main.py`, `backend/openai_explainer.py`).
4. Frontend JS/DOM static contract & security/UX invariants (`frontend/index.html`).

Run via:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import (
    ARTIFACTS,
    BEST_MODEL_KEY,
    FEATURE_COLUMNS,
    METRICS_DATA,
    MIN_PREDICTION_FLOOR_RP,
    VALID_KECAMATAN,
    _predict_with_preprocessor_and_model,
    app,
)
from backend.openai_explainer import generate_prediction_explanation
from ml.generate_sample_data import (
    KECAMATAN_PROFILES,
    generate_bandung_property_dataset,
)
from ml.train_and_evaluate import (
    ALL_FEATURES,
    DATA_PATH,
    NUMERIC_FEATURES,
    TARGET_COL,
    build_eda_summary,
    compute_regression_metrics,
    compute_slice_metrics,
    humanize_feature_name,
    load_and_audit_data,
    train_and_evaluate,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
FRONTEND_HTML_PATH = PROJECT_ROOT / "frontend" / "index.html"


def _assert_all_numbers_finite(obj: Any, path: str = "root") -> None:
    """Recursively verify that no NaN or +/-Infinity float exists in a JSON-like object."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float {obj!r} found at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numbers_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_all_numbers_finite(item, f"{path}[{idx}]")


class TestDatasetGenerator(unittest.TestCase):
    """Invariants for ml/generate_sample_data.py and data/bandung_property.csv."""

    def test_reproducibility_and_csv_match(self) -> None:
        df1 = generate_bandung_property_dataset(n_rows=500, seed=42)
        df2 = generate_bandung_property_dataset(n_rows=500, seed=42)
        self.assertTrue(df1.equals(df2), "Generator must be deterministic for same seed.")

        self.assertTrue(DATA_PATH.exists(), f"Dataset file missing at {DATA_PATH}")
        csv_df = pd.read_csv(DATA_PATH)
        self.assertTrue(
            csv_df.equals(df1),
            "data/bandung_property.csv should match generate_bandung_property_dataset(500, 42).",
        )

    def test_minimum_row_guard(self) -> None:
        with self.assertRaises(ValueError):
            generate_bandung_property_dataset(n_rows=50, seed=42)

    def test_schema_categories_and_domain_consistency(self) -> None:
        df = pd.read_csv(DATA_PATH)
        expected_cols = [
            "kecamatan",
            "luas_tanah_m2",
            "luas_bangunan_m2",
            "kamar_tidur",
            "kamar_mandi",
            "sertifikat",
            "tipe_properti",
            "harga_rp",
        ]
        self.assertEqual(list(df.columns), expected_cols)
        self.assertGreaterEqual(len(df), 300)
        self.assertEqual(int(df.isna().sum().sum()), 0)
        self.assertEqual(set(df["kecamatan"].unique()), set(KECAMATAN_PROFILES.keys()))
        self.assertEqual(set(df["sertifikat"].unique()), {"SHM", "HGB"})
        self.assertEqual(set(df["tipe_properti"].unique()), {"Rumah", "Tanah"})

        # Tanah must strictly have zero building area and zero rooms
        tanah = df[df["tipe_properti"] == "Tanah"]
        self.assertGreater(len(tanah), 0)
        self.assertTrue((tanah["luas_bangunan_m2"] == 0).all())
        self.assertTrue((tanah["kamar_tidur"] == 0).all())
        self.assertTrue((tanah["kamar_mandi"] == 0).all())

        # Rumah must have positive building area and realistic rooms
        rumah = df[df["tipe_properti"] == "Rumah"]
        self.assertGreater(len(rumah), 0)
        self.assertTrue((rumah["luas_bangunan_m2"] > 0).all())
        self.assertTrue((rumah["kamar_tidur"] >= 2).all())
        self.assertTrue((rumah["kamar_mandi"] >= 1).all())
        self.assertTrue((rumah["kamar_mandi"] <= rumah["kamar_tidur"]).all())

        # Realistic positive prices and Dago > Bojongsoang ordering
        self.assertTrue((df["harga_rp"] >= 250_000_000).all())
        avg_dago = df.loc[df["kecamatan"] == "Dago", "harga_rp"].mean()
        avg_bojong = df.loc[df["kecamatan"] == "Bojongsoang", "harga_rp"].mean()
        self.assertGreater(avg_dago, avg_bojong)


class TestMLPipelineInvariants(unittest.TestCase):
    """Mathematical, serialization, leakage, and resilience tests for ML artifacts & pipeline."""

    def test_metrics_json_strict_rfc8259_no_nan_or_inf(self) -> None:
        metrics_path = ARTIFACTS_DIR / "metrics.json"
        raw_text = metrics_path.read_text(encoding="utf-8")

        def reject_constant(val: str) -> None:
            raise ValueError(f"Invalid JSON constant encountered: {val}")

        parsed = json.loads(raw_text, parse_constant=reject_constant)
        _assert_all_numbers_finite(parsed, "metrics.json")

        # Verify split ratio 80:20 and zero test/train count mismatch
        meta = parsed["metadata"]
        self.assertEqual(meta["train_rows"] + meta["test_rows"], meta["total_rows"])
        self.assertAlmostEqual(meta["test_rows"] / meta["total_rows"], 0.20, places=2)
        for m_key, m_data in parsed["models"].items():
            self.assertEqual(
                len(m_data["test_predictions"]),
                meta["test_rows"],
                f"{m_key} test_predictions length must equal test_rows",
            )
            self.assertGreater(m_data["test_metrics"]["r2"], 0.85)
            self.assertGreater(m_data["test_metrics"]["mape"], 0.0)
            self.assertLess(m_data["test_metrics"]["mape"], 25.0)

    def test_mathematical_identity_intercept_plus_dot_product_equals_raw_prediction(self) -> None:
        """Invariant: intercept + sum(coef_i * x_i) == raw_prediction for ALL 3 models."""
        test_samples = [
            {
                "luas_tanah_m2": 240.0,
                "luas_bangunan_m2": 220.0,
                "kamar_tidur": 4,
                "kamar_mandi": 3,
                "kecamatan": "Dago",
                "sertifikat": "SHM",
                "tipe_properti": "Rumah",
            },
            {
                "luas_tanah_m2": 200.0,
                "luas_bangunan_m2": 0.0,
                "kamar_tidur": 0,
                "kamar_mandi": 0,
                "kecamatan": "Bojongsoang",
                "sertifikat": "HGB",
                "tipe_properti": "Tanah",
            },
            {
                "luas_tanah_m2": 1000.0,
                "luas_bangunan_m2": 600.0,
                "kamar_tidur": 8,
                "kamar_mandi": 6,
                "kecamatan": "Setiabudi",
                "sertifikat": "SHM",
                "tipe_properti": "Rumah",
            },
            # Unknown categories (tests OneHotEncoder(handle_unknown='ignore'))
            {
                "luas_tanah_m2": 150.0,
                "luas_bangunan_m2": 120.0,
                "kamar_tidur": 3,
                "kamar_mandi": 2,
                "kecamatan": "KecamatanTidakDikenal",
                "sertifikat": "AJB",
                "tipe_properti": "Ruko",
            },
        ]

        for model_key, pipe in ARTIFACTS["all_models"].items():
            pre = pipe.named_steps["preprocessor"]
            reg = pipe.named_steps["regressor"]
            coefs = np.asarray(reg.coef_, dtype=float)
            intercept = float(reg.intercept_)
            feature_names = list(pre.get_feature_names_out())
            self.assertEqual(len(feature_names), len(coefs))

            for idx, sample in enumerate(test_samples):
                df = pd.DataFrame([sample], columns=FEATURE_COLUMNS)
                transformed = pre.transform(df)
                row_vec = np.asarray(transformed[0], dtype=float)

                raw_pred = float(reg.predict(transformed)[0])
                pipe_pred = float(pipe.predict(df)[0])
                manual_pred = intercept + float(np.dot(coefs, row_vec))
                sum_all_terms = intercept + sum(float(c * x) for c, x in zip(coefs, row_vec))

                self.assertTrue(math.isfinite(raw_pred))
                self.assertAlmostEqual(
                    raw_pred,
                    pipe_pred,
                    places=4,
                    msg=f"{model_key} sample {idx}: regressor.predict != pipeline.predict",
                )
                self.assertAlmostEqual(
                    manual_pred,
                    raw_pred,
                    delta=1e-3,
                    msg=f"{model_key} sample {idx}: intercept + dot(coef, x) != raw_pred",
                )
                self.assertAlmostEqual(
                    sum_all_terms,
                    raw_pred,
                    delta=1e-3,
                    msg=f"{model_key} sample {idx}: intercept + sum(coef_i*x_i) != raw_pred",
                )

    def test_best_model_separate_artifacts_match_all_models_pipeline(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "luas_tanah_m2": 180.0,
                    "luas_bangunan_m2": 160.0,
                    "kamar_tidur": 4,
                    "kamar_mandi": 3,
                    "kecamatan": "Dago",
                    "sertifikat": "SHM",
                    "tipe_properti": "Rumah",
                }
            ],
            columns=FEATURE_COLUMNS,
        )
        best_pipe = ARTIFACTS["all_models"][BEST_MODEL_KEY]
        pred_from_bundle = float(best_pipe.predict(df)[0])
        pred_from_split = float(
            ARTIFACTS["model"].predict(ARTIFACTS["preprocessor"].transform(df))[0]
        )
        self.assertAlmostEqual(pred_from_bundle, pred_from_split, delta=1e-3)

    def test_positive_reasonable_predictions_across_all_12_kecamatans(self) -> None:
        self.assertEqual(len(VALID_KECAMATAN), 12)
        for model_key, pipe in ARTIFACTS["all_models"].items():
            rumah_preds = {}
            for kec in VALID_KECAMATAN:
                df_rumah = pd.DataFrame(
                    [
                        {
                            "luas_tanah_m2": 150.0,
                            "luas_bangunan_m2": 120.0,
                            "kamar_tidur": 3,
                            "kamar_mandi": 2,
                            "kecamatan": kec,
                            "sertifikat": "SHM",
                            "tipe_properti": "Rumah",
                        }
                    ],
                    columns=FEATURE_COLUMNS,
                )
                pred_r = float(pipe.predict(df_rumah)[0])
                rumah_preds[kec] = pred_r
                self.assertGreater(
                    pred_r,
                    500_000_000,
                    f"{model_key} Rumah in {kec} should be > Rp 500 Juta, got {pred_r:,.0f}",
                )
                self.assertLess(
                    pred_r,
                    15_000_000_000,
                    f"{model_key} Rumah in {kec} should be < Rp 15 Miliar, got {pred_r:,.0f}",
                )

                df_tanah = pd.DataFrame(
                    [
                        {
                            "luas_tanah_m2": 200.0,
                            "luas_bangunan_m2": 0.0,
                            "kamar_tidur": 0,
                            "kamar_mandi": 0,
                            "kecamatan": kec,
                            "sertifikat": "SHM",
                            "tipe_properti": "Tanah",
                        }
                    ],
                    columns=FEATURE_COLUMNS,
                )
                pred_t = float(pipe.predict(df_tanah)[0])
                self.assertGreater(
                    pred_t,
                    250_000_000,
                    f"{model_key} Tanah (200m²) in {kec} should be > Rp 250 Juta, got {pred_t:,.0f}",
                )
            self.assertGreater(rumah_preds["Dago"], rumah_preds["Bojongsoang"])

    def test_humanize_feature_names_for_all_polynomial_and_categorical_features(self) -> None:
        poly_pre = ARTIFACTS["all_models"]["polynomial_regression"].named_steps["preprocessor"]
        for raw_name in poly_pre.get_feature_names_out():
            label = humanize_feature_name(raw_name)
            self.assertFalse(label.startswith("num__"), f"Unstripped prefix in {label}")
            self.assertFalse(label.startswith("cat__"), f"Unstripped prefix in {label}")
            self.assertNotIn("^2", label, f"Raw '^2' leaked in {label}")
            self.assertTrue(len(label.strip()) > 0)

    def test_compute_regression_metrics_and_slice_metrics_edge_cases(self) -> None:
        y_true = np.array([1_000_000_000.0, 2_000_000_000.0, 3_000_000_000.0])
        y_pred = np.array([1_100_000_000.0, 1_900_000_000.0, 3_000_000_000.0])
        m = compute_regression_metrics(y_true, y_pred)
        # Exact expected MAPE: mean([10%, 5%, 0%]) = 5.0%
        self.assertAlmostEqual(m["mape"], 5.0, places=4)
        self.assertAlmostEqual(m["mae"], 200_000_000.0 / 3.0, places=1)
        self.assertTrue(all(math.isfinite(v) for v in m.values()))

        # Zero-actual guard must never return NaN/Inf
        m_zero = compute_regression_metrics(np.array([0.0, 1_000_000.0]), np.array([100.0, 1_000_000.0]))
        self.assertTrue(all(math.isfinite(v) for v in m_zero.values()))

        # Slice metrics with single-row segment (n=1): rmse & mape should still be finite floats
        X_one = pd.DataFrame(
            [
                {
                    "luas_tanah_m2": 100.0,
                    "luas_bangunan_m2": 80.0,
                    "kamar_tidur": 2,
                    "kamar_mandi": 1,
                    "kecamatan": "Dago",
                    "sertifikat": "SHM",
                    "tipe_properti": "Rumah",
                }
            ]
        )
        sm = compute_slice_metrics(X_one, np.array([2_000_000_000.0]), np.array([2_200_000_000.0]))
        seg = sm["by_tipe_properti"][0]
        self.assertIsNone(seg["r2"])
        self.assertIsNotNone(seg["rmse"])
        self.assertIsNotNone(seg["mape"])
        self.assertAlmostEqual(seg["mape"], 10.0, places=4)

    def test_corrupted_csv_audit_and_training_resilience(self) -> None:
        """Corrupted rows (NaN tipe_properti, dirty whitespace, negative values, strings) must not crash training."""
        base_df = pd.read_csv(DATA_PATH).head(150).copy()
        df_corrupt = base_df.astype(object)
        df_corrupt.loc[0, "harga_rp"] = -500_000  # invalid negative price
        df_corrupt.loc[1, "luas_tanah_m2"] = 0  # invalid zero land
        df_corrupt.loc[2, "luas_bangunan_m2"] = np.nan  # missing numeric feature
        df_corrupt.loc[3, "tipe_properti"] = np.nan  # missing stratification label!
        df_corrupt.loc[4, "tipe_properti"] = " tanah "  # dirty whitespace + lowercase
        df_corrupt.loc[4, "luas_bangunan_m2"] = 99
        df_corrupt.loc[4, "kamar_tidur"] = 3
        df_corrupt.loc[5, "kecamatan"] = "  Dago  "  # dirty whitespace
        df_corrupt.loc[6, "harga_rp"] = "not_a_number"  # corrupted string in numeric column

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "corrupt.csv"
            df_corrupt.to_csv(csv_path, index=False)

            clean_df, audit = load_and_audit_data(csv_path)
            self.assertEqual(audit["dropped_invalid_rows"], 4)  # rows 0, 1, 3, 6
            self.assertEqual(set(clean_df["tipe_properti"].unique()), {"Rumah", "Tanah"})
            self.assertNotIn("  Dago  ", clean_df["kecamatan"].values)
            # Row 4 (" tanah ") must be canonicalized to "Tanah" and zeroed
            self.assertEqual(clean_df.loc[4, "tipe_properti"], "Tanah")
            self.assertEqual(float(clean_df.loc[4, "luas_bangunan_m2"]), 0.0)
            self.assertEqual(float(clean_df.loc[4, "kamar_tidur"]), 0.0)

            out = train_and_evaluate(data_path=csv_path, artifacts_dir=tmp_path / "artifacts")
            # Strict RFC 8259 serialization check
            serialized = json.dumps(out, allow_nan=False)
            self.assertIn("polynomial_regression", serialized)

    def test_eda_summary_tanah_only_is_strict_json_safe(self) -> None:
        """Zero-variance building/room columns in Tanah-only slice must not leak NaN into EDA JSON."""
        df = pd.read_csv(DATA_PATH)
        tanah_only = df[df["tipe_properti"] == "Tanah"].copy()
        eda = build_eda_summary(tanah_only, {"raw_rows": len(tanah_only)})
        # Must not raise ValueError: Out of range float values are not JSON compliant
        json.dumps(eda, allow_nan=False)
        _assert_all_numbers_finite(eda, "eda_tanah_only")


class TestBackendAPI(unittest.TestCase):
    """End-to-end API tests against backend/main.py & backend/openai_explainer.py."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app, raise_server_exceptions=False)

    def test_get_endpoints_contract(self) -> None:
        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertIn("BumiPrice", r_root.text)

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        h = r_health.json()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["best_model_key"], BEST_MODEL_KEY)
        self.assertEqual(h["dataset_rows"], 500)

        r_metrics = self.client.get("/metrics")
        self.assertEqual(r_metrics.status_code, 200)
        m = r_metrics.json()
        self.assertEqual(len(m["summary_table"]), 3)
        _assert_all_numbers_finite(m, "/metrics")

        r_eda = self.client.get("/eda-summary")
        self.assertEqual(r_eda.status_code, 200)
        eda = r_eda.json()
        self.assertEqual(len(eda["options"]["kecamatan"]), 12)
        _assert_all_numbers_finite(eda, "/eda-summary")

        for mk in [None, "multiple_linear_regression", "polynomial_regression", "ridge_regression"]:
            url = "/feature-importance" if mk is None else f"/feature-importance?model={mk}"
            r_fi = self.client.get(url)
            self.assertEqual(r_fi.status_code, 200)
            self.assertGreater(len(r_fi.json()["coefficients"]), 0)

        r_fi_bad = self.client.get("/feature-importance?model=nonexistent")
        self.assertEqual(r_fi_bad.status_code, 404)

    def test_predict_model_switching_all_3_models(self) -> None:
        base_payload = {
            "kecamatan": "Dago",
            "luas_tanah_m2": 200,
            "luas_bangunan_m2": 180,
            "kamar_tidur": 4,
            "kamar_mandi": 3,
            "sertifikat": "SHM",
            "tipe_properti": "Rumah",
        }
        seen_keys = set()
        for model_name in [
            None,
            "multiple_linear_regression",
            "polynomial_regression",
            "ridge_regression",
        ]:
            payload = {**base_payload, "model_name": model_name}
            r = self.client.post("/predict", json=payload)
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
            _assert_all_numbers_finite(body, f"/predict({model_name})")

            expected_key = model_name or BEST_MODEL_KEY
            self.assertEqual(body["active_model"]["key"], expected_key)
            seen_keys.add(body["active_model"]["key"])
            self.assertEqual(len(body["model_comparisons"]), 3)
            selected = [c for c in body["model_comparisons"] if c["is_selected"]]
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0]["model_key"], expected_key)
            self.assertAlmostEqual(
                selected[0]["predicted_price_rp"],
                body["predicted_price_rp"],
                delta=1.0,
            )

        self.assertEqual(
            seen_keys,
            {"multiple_linear_regression", "polynomial_regression", "ridge_regression"},
        )

    def test_tanah_with_nonzero_building_and_rooms_is_zeroed(self) -> None:
        dirty_tanah = {
            "kecamatan": "Dago",
            "luas_tanah_m2": 220,
            "luas_bangunan_m2": 150,
            "kamar_tidur": 4,
            "kamar_mandi": 3,
            "sertifikat": "SHM",
            "tipe_properti": "Tanah",
        }
        clean_tanah = {
            **dirty_tanah,
            "luas_bangunan_m2": 0,
            "kamar_tidur": 0,
            "kamar_mandi": 0,
        }
        r_dirty = self.client.post("/predict", json=dirty_tanah)
        r_clean = self.client.post("/predict", json=clean_tanah)
        self.assertEqual(r_dirty.status_code, 200)
        self.assertEqual(r_clean.status_code, 200)
        b_dirty = r_dirty.json()
        b_clean = r_clean.json()

        self.assertEqual(b_dirty["input"]["luas_bangunan_m2"], 0.0)
        self.assertEqual(b_dirty["input"]["kamar_tidur"], 0)
        self.assertEqual(b_dirty["input"]["kamar_mandi"], 0)
        self.assertEqual(b_dirty["predicted_price_rp"], b_clean["predicted_price_rp"])

    def test_validation_edge_cases_return_422(self) -> None:
        valid = {
            "kecamatan": "Dago",
            "luas_tanah_m2": 150,
            "luas_bangunan_m2": 120,
            "kamar_tidur": 3,
            "kamar_mandi": 2,
            "sertifikat": "SHM",
            "tipe_properti": "Rumah",
        }
        invalid_cases = [
            ("Rumah with 0 building", {**valid, "luas_bangunan_m2": 0}),
            ("Invalid kecamatan", {**valid, "kecamatan": "Wakanda"}),
            ("Zero luas_tanah", {**valid, "luas_tanah_m2": 0}),
            ("Negative luas_tanah", {**valid, "luas_tanah_m2": -10}),
            ("Excessive luas_tanah", {**valid, "luas_tanah_m2": 50_000}),
            ("Negative kamar_tidur", {**valid, "kamar_tidur": -1}),
            ("Invalid sertifikat", {**valid, "sertifikat": "Girik"}),
            ("Invalid tipe_properti", {**valid, "tipe_properti": "Apartemen"}),
            ("Invalid model_name", {**valid, "model_name": "xgboost"}),
        ]
        for label, payload in invalid_cases:
            r = self.client.post("/predict", json=payload)
            self.assertEqual(r.status_code, 422, f"{label} expected 422, got {r.status_code}: {r.text}")

        # Case-insensitive & trimmed kecamatan should succeed
        r_trim = self.client.post("/predict", json={**valid, "kecamatan": "  buah batu  "})
        self.assertEqual(r_trim.status_code, 200)
        self.assertEqual(r_trim.json()["input"]["kecamatan"], "Buah Batu")

    def test_nan_and_infinity_raw_json_return_422_never_500(self) -> None:
        for raw_json in [
            '{"kecamatan":"Dago","luas_tanah_m2":NaN,"luas_bangunan_m2":100,"kamar_tidur":2,"kamar_mandi":1,"sertifikat":"SHM","tipe_properti":"Rumah"}',
            '{"kecamatan":"Dago","luas_tanah_m2":Infinity,"luas_bangunan_m2":100,"kamar_tidur":2,"kamar_mandi":1,"sertifikat":"SHM","tipe_properti":"Rumah"}',
            '{"kecamatan":"Dago","luas_tanah_m2":100,"luas_bangunan_m2":-Infinity,"kamar_tidur":2,"kamar_mandi":1,"sertifikat":"SHM","tipe_properti":"Rumah"}',
        ]:
            r = self.client.post("/predict", content=raw_json, headers={"Content-Type": "application/json"})
            self.assertEqual(r.status_code, 422, f"Expected 422 for {raw_json}, got {r.status_code}: {r.text}")
            # Must parse cleanly as strict RFC 8259 JSON
            json.loads(r.text, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))

    def test_extreme_low_prediction_clamps_to_floor_with_warning(self) -> None:
        r = self.client.post(
            "/predict",
            json={
                "kecamatan": "Bojongsoang",
                "luas_tanah_m2": 10,
                "luas_bangunan_m2": 0,
                "kamar_tidur": 0,
                "kamar_mandi": 0,
                "sertifikat": "HGB",
                "tipe_properti": "Tanah",
            },
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["predicted_price_rp"], MIN_PREDICTION_FLOOR_RP)
        self.assertIsNotNone(body["warning"])
        self.assertGreaterEqual(body["confidence_range_rp"]["low_rp"], MIN_PREDICTION_FLOOR_RP)

    def test_explain_ai_offline_fallback_is_grounded_and_deterministic(self) -> None:
        payload = {
            "kecamatan": "Dago",
            "luas_tanah_m2": 180,
            "luas_bangunan_m2": 210,
            "kamar_tidur": 4,
            "kamar_mandi": 3,
            "sertifikat": "SHM",
            "tipe_properti": "Rumah",
            "focus_question": "Apakah wajar untuk area Dago?",
        }
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
            r_pred = self.client.post("/predict", json=payload)
            r_exp = self.client.post("/explain-ai", json=payload)

        self.assertEqual(r_pred.status_code, 200)
        self.assertEqual(r_exp.status_code, 200)
        pred_body = r_pred.json()
        exp_body = r_exp.json()
        self.assertEqual(exp_body["source"], "deterministic_academic_engine")
        self.assertEqual(exp_body["predicted_price_rp"], pred_body["predicted_price_rp"])
        self.assertEqual(exp_body["active_model_key"], pred_body["active_model"]["key"])
        self.assertGreaterEqual(len(exp_body["bullet_insights"]), 4)
        self.assertTrue(any("Apakah wajar untuk area Dago?" in b for b in exp_body["bullet_insights"]))

    # ------------------------------------------------------------------
    # Concrete Bug-Reproduction Tests (Backend) — expose proven defects
    # ------------------------------------------------------------------

    def test_bug_be1_polynomial_explanation_reconciles_with_raw_prediction(self) -> None:
        """BUG-BE-1: Polynomial model has 17 active features; truncating to top 8 without
        reporting residual/other contributions creates a ~Rp 200 Juta gap."""
        r = self.client.post(
            "/predict",
            json={
                "kecamatan": "Dago",
                "luas_tanah_m2": 240,
                "luas_bangunan_m2": 220,
                "kamar_tidur": 4,
                "kamar_mandi": 3,
                "sertifikat": "SHM",
                "tipe_properti": "Rumah",
                "model_name": "polynomial_regression",
            },
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        exp = body["explanation"]
        top_sum = exp["intercept_rp"] + sum(c["impact_rp"] for c in exp["top_contributions"])
        other_sum = float(exp.get("other_contributions_rp", 0.0))
        reconciled = top_sum + other_sum
        self.assertAlmostEqual(
            reconciled,
            body["predicted_price_rp"],
            delta=100.0,
            msg=(
                f"Explanation sum ({reconciled:,.0f}) diverges from predicted_price_rp "
                f"({body['predicted_price_rp']:,.0f}) by {body['predicted_price_rp'] - reconciled:,.0f} Rp "
                "because top_contributions[:8] drops 9 polynomial features without other_contributions_rp."
            ),
        )

    def test_bug_be2_tiny_luas_tanah_does_not_overflow_price_per_m2_to_null_or_inf(self) -> None:
        """BUG-BE-2: luas_tanah_m2=1e-305 passes gt=0, overflows predicted_rp/luas_tanah_m2 to inf,
        serializing price_per_m2_tanah_rp as null in /predict and 'Rp inf Miliar' in /explain-ai."""
        payload = {
            "kecamatan": "Dago",
            "luas_tanah_m2": 1e-305,
            "luas_bangunan_m2": 100,
            "kamar_tidur": 2,
            "kamar_mandi": 1,
            "sertifikat": "SHM",
            "tipe_properti": "Rumah",
        }
        r = self.client.post("/predict", json=payload)
        if r.status_code == 200:
            body = r.json()
            self.assertIsNotNone(
                body["price_per_m2_tanah_rp"],
                "price_per_m2_tanah_rp overflowed to inf and serialized as JSON null!",
            )
            self.assertTrue(math.isfinite(body["price_per_m2_tanah_rp"]))
        else:
            self.assertEqual(r.status_code, 422)

    def test_bug_be4_cors_must_not_pair_wildcard_with_credentials(self) -> None:
        """BUG-BE-4: allow_origins=['*'] + allow_credentials=True reflects Origin: null with credentials."""
        r = self.client.get("/health", headers={"Origin": "null"})
        acao = r.headers.get("access-control-allow-origin")
        acac = r.headers.get("access-control-allow-credentials")
        self.assertFalse(
            acao == "null" and acac == "true",
            "CORS reflects 'Origin: null' with Access-Control-Allow-Credentials: true; set allow_credentials=False.",
        )

    def test_bug_be6_openai_explainer_falls_back_on_malformed_json_structure(self) -> None:
        """BUG-BE-6: OpenAI returning valid JSON array '[]' or null bullets raises AttributeError/TypeError
        instead of falling back to deterministic_academic_engine."""
        pred = self.client.post(
            "/predict",
            json={
                "kecamatan": "Dago",
                "luas_tanah_m2": 150,
                "luas_bangunan_m2": 120,
                "kamar_tidur": 3,
                "kamar_mandi": 2,
                "sertifikat": "SHM",
                "tipe_properti": "Rumah",
            },
        ).json()

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"output_text": "[]"}
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.return_value = mock_resp

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-fake"}, clear=False):
            with patch("backend.openai_explainer.httpx.Client", return_value=mock_client):
                result = generate_prediction_explanation(pred)
                self.assertEqual(result["source"], "deterministic_academic_engine")


class TestFrontendAudit(unittest.TestCase):
    """Static DOM/JS security, contract, and UX audit of frontend/index.html."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.html = FRONTEND_HTML_PATH.read_text(encoding="utf-8")

    def test_file_vs_http_api_base_fallback_present(self) -> None:
        self.assertIn("window.location.protocol.startsWith('http')", self.html)
        self.assertIn("http://127.0.0.1:8000", self.html)

    def test_required_tabs_and_endpoints_referenced(self) -> None:
        for tab_id in ["tab-predict", "tab-evaluate", "tab-eda"]:
            self.assertIn(f'id="{tab_id}"', self.html)
        for endpoint in ["/predict", "/metrics", "/eda-summary"]:
            self.assertIn(endpoint, self.html)

    # ------------------------------------------------------------------
    # Concrete Bug-Reproduction Tests (Frontend) — expose proven defects
    # ------------------------------------------------------------------

    def test_bug_fe1_frontend_handles_fastapi_array_detail_error(self) -> None:
        """BUG-FE-1: `new Error(data.detail || ...)` turns FastAPI 422 array `detail` into '[object Object]'."""
        has_buggy_pattern = "throw new Error(data.detail || 'Validasi input gagal');" in self.html
        handles_array_or_message = (
            "Array.isArray(data.detail)" in self.html or "data.message" in self.html
        )
        self.assertFalse(
            has_buggy_pattern and not handles_array_or_message,
            "frontend/index.html:672 passes array data.detail directly to new Error(), displaying '[object Object]' on 422.",
        )

    def test_bug_fe2_frontend_escapes_api_strings_before_innerhtml(self) -> None:
        """BUG-FE-2: API strings are interpolated directly into .innerHTML without HTML escaping."""
        has_escape_helper = bool(
            re.search(r"function\s+(escapeHtml|escHtml|sanitizeHtml)\s*\(", self.html)
        )
        self.assertTrue(
            has_escape_helper,
            "frontend/index.html writes API fields into .innerHTML at 8 locations without an escapeHtml() helper.",
        )

    def test_bug_fe3_frontend_updates_luas_bangunan_min_for_rumah(self) -> None:
        """BUG-FE-3: #input-luas-bangunan keeps min='0' in Rumah mode, allowing 0 to submit and trigger 422."""
        sets_lb_min = bool(re.search(r"lb\.min\s*=", self.html)) or bool(
            re.search(r"setAttribute\(\s*['\"]min['\"]", self.html)
        )
        self.assertTrue(
            sets_lb_min,
            "setTipeProperti() does not toggle lb.min between '1' (Rumah) and '0' (Tanah).",
        )

    def test_bug_fe4_frontend_uses_explicit_plotly_resize_on_tab_switch(self) -> None:
        """BUG-FE-4: Charts are rendered inside display:none tabs; tab switch should invoke Plotly.Plots.resize()."""
        self.assertTrue(
            "Plotly.Plots.resize" in self.html,
            "Tab switch relies only on window.dispatchEvent(new Event('resize')) instead of explicit Plotly.Plots.resize().",
        )


if __name__ == "__main__":
    unittest.main()
